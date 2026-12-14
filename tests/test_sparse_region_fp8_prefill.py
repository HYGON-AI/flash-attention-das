import math

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_prefill_fp8_running_max_between_tiles(monkeypatch):
    monkeypatch.setenv("FLASH_ATTENTION_REGION_NATIVE_FP8", "1")
    from flash_attn.flash_attn_interface import fa_sparse_attention_prefill_fp8

    if not getattr(torch.cuda.get_device_properties(torch.cuda.current_device()), "gcnArchName", "").startswith("gfx938"):
        pytest.skip("requires the gfx938 native FP8 prefill path")

    rows, groups, heads, dim = 4096, 4, 64, 192
    regions, region_size = 64, 8
    device = "cuda"
    q = torch.zeros((rows, heads, dim), dtype=torch.bfloat16, device=device)
    kv = torch.zeros((regions * region_size, groups, 2, dim), dtype=torch.float8_e4m3fn, device=device)
    k, v = kv.unbind(2)
    packed = torch.full((groups, rows, 256), -1, dtype=torch.int32, device=device)
    counts = torch.zeros((groups, rows), dtype=torch.int32, device=device)

    # Ordered sample rows select the bounded MMAC layout. Row 7 exercises four full regions.
    sample_ids = (8 << 24) | torch.arange(regions, dtype=torch.int32, device=device)
    packed[:, ::rows // 4, :regions] = sample_ids
    counts[:, ::rows // 4] = regions
    row = 7
    packed[0, row, :4] = sample_ids[:4]
    counts[0, row] = 4
    next_row = row + 1
    packed[0, next_row, :64] = sample_ids[4:8].repeat(16)
    packed[0, next_row, 64:68] = sample_ids[:4]
    counts[0, next_row] = 68
    q[row:next_row + 1, :16, 0] = 1
    k[32:64, 0, 0] = -96
    k[16:32, 0, 0] = 4.5
    v[:16, 0] = 4
    v[16:32, 0] = -3

    out, lse = fa_sparse_attention_prefill_fp8(
        q, k, v, packed.flatten(0, 1), counts.flatten(), num_kv_groups=groups, region_size=region_size
    )
    # Quantizing both tiles against the second maximum would cancel the output to zero.
    ratio = math.exp(4.5 / math.sqrt(dim))
    for query_row, prior_tokens in ((row, 0), (next_row, 512)):
        mass = 16 * (1 + ratio) + prior_tokens * math.exp(-96 / math.sqrt(dim))
        expected_out = 16 * (4 - 3 * ratio) / mass
        y, z = out[query_row, :16].float(), lse[query_row, :16]
        torch.testing.assert_close(y, torch.full_like(y, expected_out), atol=0.02, rtol=0.01)
        torch.testing.assert_close(z, torch.full_like(z, math.log(mass)), atol=0.001, rtol=0.001)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_prefill_fp8_scaled_cancellation_matches_narrow_reduction(monkeypatch):
    monkeypatch.setenv("FLASH_ATTENTION_REGION_NATIVE_FP8", "1")
    from flash_attn.flash_attn_interface import fa_sparse_attention_prefill_fp8

    if not getattr(torch.cuda.get_device_properties(torch.cuda.current_device()), "gcnArchName", "").startswith("gfx938"):
        pytest.skip("requires the gfx938 native FP8 prefill path")

    rows, groups, heads, dim, slots = 4096, 4, 64, 192, 256
    q = torch.zeros((rows, heads, dim), dtype=torch.bfloat16, device="cuda")
    kv = torch.zeros((192 * 8, groups, 2, dim), dtype=torch.float8_e4m3fn, device="cuda")
    k, v = kv.unbind(2)
    v[:256, 0] = 256
    v[-256:, 0] = -256
    v[256:-256:16, 0] = 2 ** -8
    packed = torch.full((groups, rows, slots), -1, dtype=torch.int32, device="cuda")
    counts = torch.zeros((groups, rows), dtype=torch.int32, device="cuda")
    active = 192
    ids = (8 << 24) | torch.arange(active, dtype=torch.int32, device="cuda")
    packed[:, ::rows // 4, :active] = ids
    counts[:, ::rows // 4] = active
    kw = dict(num_kv_groups=groups, region_size=8, v_scale=256.0)
    out, lse = fa_sparse_attention_prefill_fp8(q, k, v, packed.flatten(0, 1), counts.flatten(), **kw)
    # With equal logits, accumulate the 16-token tile sums in FP32, as in the native path.
    # Each middle tile contributes exactly half an ulp at the accumulated positive prefix.
    values = torch.zeros(active * 8, dtype=torch.float32)
    values[:256], values[-256:], values[256:-256:16] = 256.0, -256.0, 2 ** -8
    total = torch.zeros((), dtype=torch.float32)
    for tile_sum in values.view(-1, 16).sum(dim=1):
        total += tile_sum
    expected = total.item() * kw["v_scale"] / (active * 8)
    torch.testing.assert_close(out[0, :16], torch.full_like(out[0, :16], expected), atol=0.02, rtol=0.01)
    torch.testing.assert_close(lse[0, :16], torch.full_like(lse[0, :16], math.log(active * 8)), atol=0.001, rtol=0.001)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_prefill_fp8_unordered_window_replay(monkeypatch):
    monkeypatch.setenv("FLASH_ATTENTION_REGION_NATIVE_FP8", "1")
    from flash_attn.flash_attn_interface import fa_sparse_attention_prefill_fp8

    if not getattr(torch.cuda.get_device_properties(torch.cuda.current_device()), "gcnArchName", "").startswith("gfx938"):
        pytest.skip("requires the gfx938 native FP8 prefill path")

    rows, groups, heads, dim, slots = 4100, 4, 64, 192, 256
    q = torch.zeros((rows, heads, dim), dtype=torch.bfloat16, device="cuda")
    kv = torch.zeros((2048 * 8, groups, 2, dim), dtype=torch.float8_e4m3fn, device="cuda")
    k, v = kv.unbind(2)
    packed = torch.full((groups, rows, slots), -1, dtype=torch.int32, device="cuda")
    counts = torch.zeros((groups, rows), dtype=torch.int32, device="cuda")
    # Unordered probes cover both ends of the window but neither of the two middle bands.
    probes = torch.tensor([2047, 0], dtype=torch.int32, device="cuda").repeat(32)
    packed[:, ::rows // 4, :64] = (8 << 24) | probes
    counts[:, ::rows // 4] = 64
    # Only the last query of the last group uses this band, in a short final sorting block.
    offsets = torch.arange(4, dtype=torch.int32, device="cuda")
    packed[-1, -1, :4] = (8 << 24) | (512 + offsets)
    counts[-1, -1] = 4
    v[512 * 8:516 * 8, -1] = 2
    args = q, k, v, packed.flatten(0, 1), counts.flatten()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fa_sparse_attention_prefill_fp8(*args, num_kv_groups=groups)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out, lse = fa_sparse_attention_prefill_fp8(*args, num_kv_groups=groups)
    for region, value in ((512, 2), (1024, -3), (512, 1)):
        packed[-1, -1, :4] = (8 << 24) | (region + offsets)
        v[region * 8:(region + 4) * 8, -1] = value
        graph.replay()
        y, z = out[-1, -16:], lse[-1, -16:]
        torch.testing.assert_close(y, torch.full_like(y, value), rtol=0, atol=0)
        torch.testing.assert_close(z, torch.full_like(z, math.log(32)), atol=0.001, rtol=0.001)
