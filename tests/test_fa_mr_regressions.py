"""Regression matrix for the shipped flash-attn wheel. Run pytest -v on this file.

Use -k mr345 etc. for one change. Set FLASH_ATTENTION_PRINT_HG=1 before
pytest -s to inspect HG dispatch. Timing comparisons require a baseline wheel.
"""
import math
from importlib.metadata import version

import pytest
import torch


@pytest.fixture(scope="module")
def fa():
    import flash_attn
    import flash_attn_2_cuda

    assert torch.cuda.is_available(), "A compatible accelerator is required"
    print("flash-attn", version("flash-attn"), flash_attn.__file__, flash_attn_2_cuda.__file__)
    print("torch", torch.__version__, torch.cuda.get_device_properties(0))
    return flash_attn


@pytest.fixture
def rng():
    return torch.Generator(device="cuda").manual_seed(348)


def sample(rng, *shape, dtype=torch.bfloat16):
    return torch.randn(shape, dtype=dtype, device="cuda", generator=rng)


def compare(actual, reference, label, limit=0.02):
    assert actual.shape == reference.shape
    actual, reference = actual.float(), reference.float()
    assert torch.isfinite(actual).all() and torch.isfinite(reference).all(), label
    error = actual - reference
    relative = error.norm() / reference.norm().clamp_min(1e-8)
    worst = error.abs().max()
    print(f"{label}: rel_l2={relative.item():.6g} max_abs={worst.item():.6g}")
    assert relative <= limit, label
    torch.testing.assert_close(actual, reference, atol=0.025, rtol=0.06, msg=label)


def reference(q, k, v, causal=False):
    # BSHD. FlashAttention aligns unequal-length causal masks to the lower right.
    q, k, v = [x.float().transpose(1, 2) for x in (q, k, v)]
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1))
    if causal:
        mask = torch.ones_like(scores, dtype=torch.bool).triu(1 + k.size(2) - q.size(2))
        scores = scores.masked_fill(mask, -torch.inf)
    return (scores.softmax(-1) @ v).transpose(1, 2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mr345_fake_varlen_lse(fa, dtype):
    # Exercise the registered Meta implementation, including its schema.
    q = torch.empty((20, 4, 64), device="meta", dtype=dtype)
    cu = torch.empty(3, dtype=torch.int32, device="meta")
    out, lse, _, _ = torch.ops.flash_attn2_c_op.varlen_fwd(
        q, q, q, None, cu, cu, None, None, None, None,
        13, 13, 0.0, 0.125, False, False, -1, -1, 0.0, False,
    )
    assert out.shape == q.shape and out.dtype == dtype
    assert lse.shape == (4, 20) and lse.dtype == torch.float32
    assert lse.device == q.device and lse.layout == torch.strided and lse.is_contiguous()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_mr334_mr338_d32_ragged_gradients(fa, rng, dtype, causal):
    lengths = (1, 127, 128, 129, 513)
    cu = torch.tensor([0, *lengths], device="cuda").cumsum(0, dtype=torch.int32)
    inputs = tuple(sample(rng, sum(lengths), 4, 32, dtype=dtype)[:, ::2].requires_grad_()
                   for _ in range(3))
    out = fa.flash_attn_varlen_func(*inputs, cu, cu, max(lengths), max(lengths), causal=causal)
    assert out.dtype == dtype
    grad = sample(rng, *out.shape, dtype=dtype)
    actual = torch.autograd.grad(out, inputs, grad)
    refs = [x.detach().float().requires_grad_() for x in inputs]
    pieces = zip(*(x.split(lengths) for x in refs))
    expected = torch.cat([reference(q[None], k[None], v[None], causal)[0] for q, k, v in pieces])
    compare(out, expected, "out")
    for label, result, ref in zip(("dQ", "dK", "dV"), actual,
                                  torch.autograd.grad(expected, refs, grad.float())):
        compare(result, ref, label, 0.05)


@pytest.mark.parametrize("dim", [16, 40, 72, 80])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mr326_mr342_forward_tails(fa, rng, dim, dtype):
    q = sample(rng, 1, 127, 4, dim, dtype=dtype)
    k, v = [sample(rng, 1, 129, 4, dim, dtype=dtype) for _ in range(2)]
    if dim == 16:
        q = q[:, :, ::2]
        k, v = k[:, :, ::2], v[:, :, ::2]
    out = fa.flash_attn_func(q, k, v, causal=dim == 16)
    assert out.dtype == dtype
    compare(out, reference(q, k, v, causal=dim == 16), "tail")


@pytest.mark.parametrize("dim", [*range(96, 129), *range(224, 257)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@torch.no_grad()
def test_forward_head_dim_tails(fa, rng, dim, dtype, causal):
    # Cover every input width that can reach a partial D128/D256 tile, plus
    # its neighbours. Keep the original scale when the API pads to 8.
    q, k, v = [sample(rng, 2, 261, 4, dim, dtype=dtype) for _ in range(3)]
    out = fa.flash_attn_func(q, k, v, causal=causal)
    assert out.dtype == dtype
    compare(out, reference(q, k, v, causal=causal), f"head_dim={dim}")


@pytest.mark.parametrize("dim", [104, 232])
@torch.no_grad()
def test_forward_head_dim_tail_large_grid(fa, dim):
    # Large enough to trigger the fixed-shift guard for full heads. Make the
    # score depend only on the last valid column of the partial tile.
    q = torch.zeros((2, 2048, 24, dim), dtype=torch.bfloat16, device="cuda")
    k = q.new_zeros((2, 129, 24, dim))
    v = torch.zeros_like(k)
    q[..., -1] = 1
    k[:, -1, :, -1] = 5 * math.sqrt(dim)
    v[:, -1] = 1
    out, lse, _ = fa.flash_attn_func(q, k, v, return_attn_probs=True)
    score = k[0, -1, 0, -1].float() / math.sqrt(dim)
    expected_lse = torch.logaddexp(score, score.new_tensor(math.log(k.size(1) - 1)))
    expected = (score - expected_lse).exp()
    torch.testing.assert_close(out.float(), expected.expand_as(out), rtol=0, atol=0.005)
    torch.testing.assert_close(lse, expected_lse.expand_as(lse), rtol=0, atol=1e-4)


@pytest.mark.parametrize("dim", [104, 112, 120, 232, 240, 248])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_varlen_head_dim_tail_stores(fa, rng, dim, dtype):
    # Guard each head separately so an out-of-range store cannot be hidden
    # by the next head writing its own output.
    cu = torch.tensor([0, 63, 192], dtype=torch.int32, device="cuda")
    q, k, v = [sample(rng, 192, 4, dim, dtype=dtype) for _ in range(3)]
    storage = q.new_full((192, 4, dim + 32), 42)
    out = storage[..., :dim]
    result = fa.flash_attn_varlen_func(q, k, v, cu, cu, 129, 129, causal=True, out=out)
    assert result.data_ptr() == out.data_ptr()
    assert (storage[..., dim:] == 42).all()
    for start, end in [(0, 63), (63, 192)]:
        inputs = [t[None, start:end] for t in (q, k, v)]
        compare(out[None, start:end], reference(*inputs, causal=True), f"varlen head_dim={dim}")


@pytest.mark.parametrize("dim", [104, 111, 112, 120, 232, 239, 240, 248])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("varlen", [False, True])
def test_backward_head_dim_tails(fa, rng, dim, dtype, varlen):
    inputs = [sample(rng, 2, 129, 2, dim, dtype=dtype).requires_grad_() for _ in range(3)]
    if varlen:
        cu = torch.tensor([0, 129, 258], device="cuda", dtype=torch.int32)
        out = fa.flash_attn_varlen_func(*(x.flatten(0, 1) for x in inputs), cu, cu, 129, 129, causal=True)
        out = out.view_as(inputs[0])
    else:
        out = fa.flash_attn_func(*inputs)
    grad = sample(rng, *out.shape, dtype=dtype)
    actual = torch.autograd.grad(out, inputs, grad)
    refs = [x.detach().float().requires_grad_() for x in inputs]
    expected = torch.autograd.grad(reference(*refs, causal=varlen), refs, grad.float())
    for name, result, ref in zip(("dq", "dk", "dv"), actual, expected):
        compare(result, ref, name)


@pytest.mark.parametrize("length,heads", [(8191, 16), (8192, 15), (8192, 16), (8193, 16)])
@torch.no_grad()
def test_mr346_long_key_padding(fa, rng, length, heads):
    q = sample(rng, 1, 17, heads, 64)
    k, v = [sample(rng, 1, length, heads, 64) for _ in range(2)]
    original = k.clone()
    out = fa.flash_attn_func(q, k, v)
    assert torch.equal(k, original)
    compare(out, reference(q, k, v), "long-key")


@pytest.mark.parametrize("dim,length", [(128, 8191), (128, 8192), (256, 8193)])
@pytest.mark.parametrize("varlen", [False, True], ids=["dense", "varlen"])
@torch.no_grad()
def test_mr321_mr348_score_range(fa, dim, length, varlen):
    # Include an unsaturated control alongside the fixed-shift threshold probes.
    q = torch.zeros((1, length, 4, dim), device="cuda", dtype=torch.bfloat16)
    k, v = torch.zeros_like(q), torch.zeros_like(q)
    q[..., 0] = 1
    peaks = torch.tensor([9, 58, 87, 136], device="cuda")
    k[:, -1, :, 0] = peaks * math.sqrt(dim)
    v[:, -1] = 1
    scores = k[0, -1, :, 0].float() / math.sqrt(dim)
    expected = torch.sigmoid(scores - math.log(length - 1))
    cu = torch.tensor([0, length], device="cuda", dtype=torch.int32)
    for prime in (False, True):
        if prime:
            indices = torch.ones(1 << 20, device="cuda", dtype=torch.bool).nonzero()
            torch.cuda.synchronize()
            del indices
        if varlen:
            out = fa.flash_attn_varlen_func(q[0], k[0], v[0], cu, cu, length, length)
        else:
            out = fa.flash_attn_func(q, k, v)[0]
        assert out.shape == (length, 4, dim)
        torch.testing.assert_close(out.float(), expected[None, :, None].expand_as(out),
                                   rtol=0, atol=2 ** -7)


@pytest.mark.parametrize("length", [127, 128, 129])
def test_mr341_paged_decode(fa, rng, length):
    q = sample(rng, 1, 1, 8, 128)
    k, v = [sample(rng, 4, 64, 2, 128) for _ in range(2)]
    order = [2, 0, 3, 1]
    table = torch.tensor([order], device="cuda", dtype=torch.int32)
    sizes = torch.tensor([length], device="cuda", dtype=torch.int32)
    out = fa.flash_attn_with_kvcache(q, k, v, block_table=table, cache_seqlens=sizes, causal=True)
    keys, values = [x[order].reshape(1, 256, 2, 128)[:, :length].repeat_interleave(4, dim=2)
                    for x in (k, v)]
    compare(out, reference(q, keys, values), "paged-decode")


@pytest.mark.parametrize("ratio", [4, 8])
@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
def test_mr327_mr339_mr343_mr344_sparse_pages(fa, rng, ratio, fp8):
    from flash_attn import flash_attn_interface as api

    q = sample(rng, 3, ratio, 128)
    k, v = [sample(rng, 4, 64, 1, 128) for _ in range(2)]
    indices = torch.tensor([[0, 63, 64, 64], [65, 0, -1, -1], [-1] * 4],
                           device="cuda", dtype=torch.int32)
    table = torch.tensor([[2, 0], [3, 1]], device="cuda", dtype=torch.int32)
    requests = torch.tensor([0, 1, 0], device="cuda", dtype=torch.int32)
    target = torch.full_like(q, torch.nan)
    if fp8:
        k, v = k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn)
        ks, vs = [torch.tensor([s], device="cuda") for s in (0.5, 2.0)]
        out = api.sparse_gqa_paged_attn_fp8_func(q, k, v, indices, table, requests, target, ks, vs)
        k, v = k.float() * ks, v.float() * vs
    else:
        out = api.sparse_gqa_paged_attn_func(q, k, v, indices, table, requests, target)
    assert out is target
    for row, physical in enumerate(([128, 191, 0, 0], [65, 192])):
        keys, values = [x.reshape(-1, 128)[physical].float() for x in (k, v)]
        weights = (q[row].float() @ keys.T / math.sqrt(128)).softmax(-1)
        compare(out[row], weights @ values, f"request-{row}")
    assert torch.count_nonzero(out[2]) == 0


@pytest.mark.parametrize("rows,ratio", [(511, 4), (512, 4), (1024, 8), (1025, 8)])
def test_mr344_fp8_prefill_split_density(fa, rng, rows, ratio):
    """D256 and 128 tiles trigger the mid-grid policy on 80-CU gfx936."""
    from flash_attn.flash_attn_interface import sparse_gqa_paged_attn_fp8_func

    q = sample(rng, rows, ratio, 256)
    k, v = [sample(rng, 32, 64, 1, 256).to(torch.float8_e4m3fn) for _ in range(2)]
    table = torch.arange(31, -1, -1, device="cuda", dtype=torch.int32)[None]
    requests = torch.zeros(rows, device="cuda", dtype=torch.int32)
    slots = torch.arange(2048, device="cuda", dtype=torch.int32).repeat(rows, 1)
    slots[1::2, 257:] = -1
    scale = torch.ones(1, device="cuda")
    out = sparse_gqa_paged_attn_fp8_func(
        q, k, v, slots, table, requests, k_scale=scale, v_scale=scale,
    )
    assert out.shape == q.shape and out.dtype == q.dtype
    keys, values = [x.float().flip(0).reshape(2048, 256) for x in (k, v)]
    for offset, valid in [(0, 2048), (1, 257)]:
        for start in range(offset, rows, 128):
            block = slice(start, start + 128, 2)
            scores = q[block].float() @ keys[:valid].T / 16
            compare(out[block], scores.softmax(-1) @ values[:valid], f"rows-{start}")


def test_mr332_mr335_mr340_shared_page_extension(fa, rng):
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx936"):
        pytest.skip("compact shared-page GQA4 is specific to gfx936")
    from flash_attn.flash_attn_interface import sparse_attn_func

    q = sample(rng, 1, 128, 4, 128)
    k, v = [sample(rng, 1, 256, 1, 128) for _ in range(2)]
    counts = torch.tensor([[2, 1]], device="cuda", dtype=torch.int32)
    offsets = torch.tensor([[[0, 128], [64, 192]]], device="cuda", dtype=torch.int32)
    empty = torch.empty(0, device="cuda", dtype=torch.int32)
    out, lse = sparse_attn_func(q, k, v, counts, offsets, empty, empty, return_softmax_lse=True)
    for start, positions in [(0, list(range(64)) + list(range(128, 192))), (64, list(range(64, 128)))]:
        keys, values = [x[0, positions, 0].float() for x in (k, v)]
        scores = q[0, start:start + 64].float() @ keys.T / math.sqrt(128)
        compare(out[0, start:start + 64], scores.softmax(-1) @ values, "shared-page")
        torch.testing.assert_close(lse[0, :, start:start + 64], scores.logsumexp(-1).T,
                                   rtol=0.002, atol=0.01)
