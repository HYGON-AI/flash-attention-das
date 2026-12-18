"""Cross-repository FA API tests. Run pytest -v tests/test_fa_api_gaps.py."""
import math
from importlib.metadata import version

import pytest
import torch


@pytest.fixture(scope="module")
def fa():
    import flash_attn

    assert torch.cuda.is_available(), "Run with a visible HCU"
    print(version("flash-attn"), flash_attn.__file__, torch.cuda.get_device_properties(0))
    return flash_attn


@pytest.fixture
def rand():
    generator = torch.Generator(device="cuda").manual_seed(20261214)

    def generate(*shape):
        return torch.randn(shape, generator=generator, device="cuda", dtype=torch.bfloat16)

    return generate


def ints(values):
    return torch.tensor(values, device="cuda", dtype=torch.int32)


def attention(q, k, v, causal=False):
    # THD, with bottom-right alignment for asymmetric FlashAttention sequences.
    q, k, v = (x.float().transpose(0, 1) for x in (q, k, v))
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.size(-1))
    if causal:
        hidden = torch.ones_like(scores, dtype=torch.bool).triu(1 + k.size(1) - q.size(1))
        scores = scores.masked_fill(hidden, -torch.inf)
    return (scores.softmax(-1) @ v).transpose(0, 1), scores.logsumexp(-1)


def check(out, expected):
    assert out.dtype == torch.bfloat16 and out.shape == expected.shape
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), expected, atol=0.025, rtol=0.05)
    assert (out.float() - expected).norm() <= 0.025 * expected.norm() + 1e-6


@pytest.mark.parametrize("entry,options", [
    pytest.param("hg_flash_attn_varlen_func", {}, id="hg"),
    pytest.param("vllm_flash_attn_varlen_func", {}, id="vllm_default"),
    pytest.param("vllm_flash_attn_varlen_func", {"window_size": (-1, -1)}, id="vllm_explicit"),
])
@pytest.mark.parametrize("causal", [True, False])
def test_ragged_cross_attention(fa, rand, entry, options, causal):
    q = rand(130, 4, 64)
    k, v = rand(258, 4, 64), rand(258, 4, 64)
    out = getattr(fa, entry)(
        q, k, v, cu_seqlens_q=ints([0, 1, 130]), cu_seqlens_k=ints([0, 127, 258]),
        max_seqlen_q=129, max_seqlen_k=131, causal=causal, **options,
    )
    refs = [attention(q[:1], k[:127], v[:127], causal)[0],
            attention(q[1:], k[127:], v[127:], causal)[0]]
    check(out, torch.cat(refs))


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
@pytest.mark.parametrize("valid", [1, 7, 8])
def test_sparse_region(fa, rand, phase, fp8, valid, monkeypatch):
    if fp8:
        # Keep FP8 KV storage and use BF16 math for this precision check.
        monkeypatch.setenv("FLASH_ATTENTION_REGION_NATIVE_FP8", "0")

    q = rand(3, 4, 192)
    k, v = rand(32, 1, 192), rand(32, 1, 192)
    packed = torch.full((3, 16), -1, dtype=torch.int32, device="cuda")
    packed[0, :2] = ints([(8 << 24) | 2, valid << 24])
    packed[1, 0] = (valid << 24) | 1
    options = dict(num_kv_groups=1)
    if phase == "decode":
        # Decode stores physical region in the upper word, logical token in the lower.
        packed = torch.zeros_like(packed, dtype=torch.int64)
        packed[0, 0], packed[0, 1], packed[1, 0] = 2 << 32, 8, 1 << 32
        options.update(kv_seqlens=ints([8 + valid, valid, 0]), num_splits=2)
    if fp8:
        k, v = k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn)
        options.update(k_scale=0.5, v_scale=2.0)
    entry = "fa_sparse_attention_" + phase + ("_fp8" if fp8 else "")
    out, lse = getattr(fa, entry)(q, k, v, packed, ints([2, 1, 0]), **options)
    assert out.shape == q.shape and lse.shape == q.shape[:2] and lse.dtype == torch.float32
    k = k.float() * options.get("k_scale", 1.0)
    v = v.float() * options.get("v_scale", 1.0)
    for row, slots in enumerate([list(range(16, 24)) + list(range(valid)), list(range(8, 8 + valid))]):
        expected, logsum = attention(q[row:row + 1], k[slots], v[slots])
        check(out[row], expected[0])
        torch.testing.assert_close(lse[row], logsum[:, 0], atol=0.005, rtol=0.002)
    assert torch.count_nonzero(out[2]) == 0 and torch.isneginf(lse[2]).all()


@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
@pytest.mark.parametrize("per_head", [False, True])
def test_sparse_gqa_segments(fa, rand, fp8, per_head):
    q = rand(3, 8, 256)
    k, v = rand(260, 2, 256), rand(260, 2, 256)
    slots = torch.full((3, 2, 16), -1, device="cuda", dtype=torch.int64)
    slots[0, :, :3] = ints([0, 63, 63])
    slots[1, :, :3] = ints([1, 64, 127])
    if per_head:
        slots[:2, 1, 0] = 5
    if fp8:
        k, v = k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn)
    fn = fa.sparse_gqa_attn_fp8_func if fp8 else fa.sparse_gqa_attn_func
    out = fn(q, k, v, slots if per_head else slots[:, 0], ints([0, 1, 3]),
             ints([0, 129, 260]), ints([129, 131]), k_scale=0.5, v_scale=2.0, max_seqlen_q=2)
    assert out.shape == q.shape
    k, v = k.float(), v.float()
    for row, base in enumerate([0, 129]):
        for group in range(2):
            heads = slice(4 * group, 4 * group + 4)
            selected = slots[row, group, :3] + base
            keys, values = k[selected, group], v[selected, group]
            scores = q[row, heads].float() @ keys.T / 16
            if fp8:
                scores, values = scores * 0.5, values * 2
            check(out[row, heads], scores.softmax(-1) @ values)
    assert torch.isnan(out[2]).all(), "empty leading block must yield NaN per packed GQA contract"


@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
@pytest.mark.parametrize("size", [63, 64, 65])
def test_sparse_paged_request_isolation(fa, rand, fp8, size):
    q = rand(2, 4, 256)
    k, v = rand(4, 64, 1, 256), rand(4, 64, 1, 256)
    indices = torch.arange(size, device="cuda", dtype=torch.int32).repeat(2, 1)
    table, req = ints([[3, 1], [2, 0]]), ints([0, 1])
    options = {}
    fn = fa.sparse_gqa_paged_attn_func
    if fp8:
        fn = fa.sparse_gqa_paged_attn_fp8_func
        k, v = k.to(torch.float8_e5m2), v.to(torch.float8_e5m2)
        scale = torch.ones(1, device="cuda")
        options.update(k_scale=scale, v_scale=scale)
    out = fn(q, k, v, indices, table, req, **options)
    for row, pages in enumerate(([3, 1], [2, 0])):
        keys, values = [x.float()[pages].reshape(128, 256)[:size] for x in (k, v)]
        check(out[row], (q[row].float() @ keys.T / 16).softmax(-1) @ values)


@pytest.mark.parametrize("length,dim", [(1, 128), (257, 80), (513, 64)])
@pytest.mark.parametrize("packed", ["kv", "qkv"])
def test_packed_training_gradients(fa, rand, length, dim, packed):
    # Same logical values in two public packing formats, including a one-token row.
    inputs = tuple(rand(1, length, 4, dim).requires_grad_() for _ in range(3))
    q, k, v = inputs
    if packed == "qkv":
        out = fa.flash_attn_qkvpacked_func(torch.stack(inputs, dim=2))
    else:
        out = fa.flash_attn_kvpacked_func(q, torch.stack((k, v), dim=2))
    grad = rand(*out.shape)
    actual = torch.autograd.grad(out, inputs, grad)
    refs = [x[0].detach().float().requires_grad_() for x in inputs]
    ref, _ = attention(*refs)
    check(out[0], ref)
    for result, expected in zip(actual, torch.autograd.grad(ref, refs, grad[0].float())):
        if length == 1:
            torch.testing.assert_close(result[0].float(), expected, atol=1e-5, rtol=0)
        else:
            check(result[0], expected)
