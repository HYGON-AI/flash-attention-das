"""Cross-repository FA API tests. Run pytest -v tests/test_fa_api_gaps.py."""
import math
from importlib.metadata import version
from itertools import accumulate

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



SIZE_HEAD_DIMS = (
    16, 32, 40, 48, 56, 59, 64, 72, 80, 96, 104, 111, 112, 120, 128, 160, 192,
    224, 232, 239, 240, 248, 256,
)
SIZE_SEQ_LENS = (1, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 196, 255, 256, 257, 392)
SIZE_HEADS = ((1, 1), (2, 2), (4, 4), (8, 8), (8, 4), (8, 2), (8, 1), (16, 4))
SIZE_QK_PAIRS = (
    (1, 239), (3, 799), (113, 203), (128, 217), (113, 211), (108, 256),
    (127, 512), (127, 513), (256, 512), (512, 256), (1024, 1024),
)
SIZE_RAGGED = (
    ((1, 17, 65), (1, 17, 65)),
    ((1, 31, 127), (7, 64, 129)),
    ((33, 65, 129), (31, 64, 127)),
    ((1, 63, 196), (129, 33, 392)),
)
PACKED_SIZE_PAIRS = ((1, 128), (257, 80), (513, 64)) + tuple(
    (SIZE_SEQ_LENS[i % len(SIZE_SEQ_LENS)], SIZE_HEAD_DIMS[(i * 3) % len(SIZE_HEAD_DIMS)])
    for i in range(len(SIZE_SEQ_LENS))
)


def attention_gqa(q, k, v, causal=False):
    group = q.size(1) // k.size(1)
    if group > 1:
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
    if not causal:
        return attention(q, k, v, causal=False)
    # Bottom-right causal mask; fully masked rows (q_len > k_len) produce zeros.
    qf, kf, vf = (x.float().transpose(0, 1) for x in (q, k, v))
    scores = qf @ kf.transpose(-1, -2) / math.sqrt(qf.size(-1))
    visible = torch.ones_like(scores, dtype=torch.bool).tril(kf.size(1) - qf.size(1))
    scores = scores.masked_fill(~visible, -torch.inf)
    rows = visible.any(-1, keepdim=True)
    weights = scores.masked_fill(~rows, 0).softmax(-1).masked_fill(~visible, 0)
    return (weights @ vf).transpose(0, 1), scores.logsumexp(-1)


def _ragged_size_cases():
    cases = []
    for i, (q_lengths, k_lengths) in enumerate(SIZE_RAGGED):
        hq, hkv = SIZE_HEADS[(i + 2) % len(SIZE_HEADS)]
        cases.append((
            q_lengths, k_lengths, hq, hkv,
            SIZE_HEAD_DIMS[(i * 4 + 2) % len(SIZE_HEAD_DIMS)],
        ))
    for i, (q_len, k_len) in enumerate(SIZE_QK_PAIRS):
        hq, hkv = SIZE_HEADS[i % len(SIZE_HEADS)]
        cases.append((
            (q_len,), (k_len,), hq, hkv,
            SIZE_HEAD_DIMS[(i * 5) % len(SIZE_HEAD_DIMS)],
        ))
    return tuple(cases)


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
@pytest.mark.parametrize("valid", [1, 2, 3, 7, 8])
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
@pytest.mark.parametrize("size", [1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65,
                                  127, 128, 129, 196, 255, 256])
def test_sparse_paged_request_isolation(fa, rand, fp8, size):
    q = rand(2, 4, 256)
    # Keep the two requests disjoint even when a row spans more than two pages.
    pages = [[3, 1], [2, 0]] if size <= 128 else [[3, 1, 7, 5], [2, 0, 6, 4]]
    num_pages = 2 * len(pages[0])
    k, v = rand(num_pages, 64, 1, 256), rand(num_pages, 64, 1, 256)
    indices = torch.arange(size, device="cuda", dtype=torch.int32).repeat(2, 1)
    table, req = ints(pages), ints([0, 1])
    options = {}
    fn = fa.sparse_gqa_paged_attn_func
    if fp8:
        fn = fa.sparse_gqa_paged_attn_fp8_func
        k, v = k.to(torch.float8_e5m2), v.to(torch.float8_e5m2)
        scale = torch.ones(1, device="cuda")
        options.update(k_scale=scale, v_scale=scale)
    out = fn(q, k, v, indices, table, req, **options)
    for row, row_pages in enumerate(pages):
        keys, values = [x.float()[row_pages].reshape(-1, 256)[:size] for x in (k, v)]
        check(out[row], (q[row].float() @ keys.T / 16).softmax(-1) @ values)


@pytest.mark.parametrize("length,dim", PACKED_SIZE_PAIRS)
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


# ---------------------------------------------------------------------------
# Size coverage
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("q_lengths,k_lengths,hq,hkv,dim", _ragged_size_cases())
def test_ragged_cross_attention_sizes(fa, rand, q_lengths, k_lengths, hq, hkv, dim, causal):
    total_q, total_k = sum(q_lengths), sum(k_lengths)
    q = rand(total_q, hq, dim)
    k = rand(total_k, hkv, dim)
    v = rand(total_k, hkv, dim)
    out = fa.flash_attn_varlen_func(
        q, k, v,
        cu_seqlens_q=ints([0, *accumulate(q_lengths)]),
        cu_seqlens_k=ints([0, *accumulate(k_lengths)]),
        max_seqlen_q=max(q_lengths), max_seqlen_k=max(k_lengths), causal=causal,
    )
    refs = []
    oq = ok = 0
    for lq, lk in zip(q_lengths, k_lengths):
        refs.append(attention_gqa(q[oq:oq + lq], k[ok:ok + lk], v[ok:ok + lk], causal)[0])
        oq += lq
        ok += lk
    check(out, torch.cat(refs))
