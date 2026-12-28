"""Boundary-completeness training matrix for FlashAttention.

This module complements the official NVIDIA catalog and the historical issue
regressions already present in this directory.  It targets shape transitions
that are easy to miss when every test uses a different axis independently.

Coverage in this file
---------------------
* Dense BSHD forward/backward at paired sequence boundaries from 1 through
  4097, including both ``q_len > k_len`` and ``k_len > q_len``.
* QKV-packed and KV-packed calls at short tile boundaries.
* Ragged varlen batches whose individual segments straddle the same boundaries.
* GQA and MQA ratios through 32:1 on the short boundary matrix.
* Sparse-gradient long-sequence smoke checks at 2047/2048/2049,
  4095/4096/4097 and 16383/16384/16385.

FP16 and BF16 are both exercised.  The public training API is used with its
default ``softcap=0``.  Small cases compare output and all three gradients to a
float32 reference.  Long cases use a sparse ``dOut`` and assert shape,
finiteness and input immutability so the test does not allocate an O(N^2)
reference tensor.

The matrix is intentionally boundary-focused.  It is not a claim that every
integer sequence length is individually tested.  The existing official catalog
continues to provide the complete NVIDIA parameter grid, while this module
adds the cross-axis combinations that catalog-style products do not cover.
"""

from itertools import accumulate

import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="FlashAttention size matrix requires a CUDA/HCU device"
)


DTYPES = [
    pytest.param(torch.float16, id="fp16"),
    pytest.param(torch.bfloat16, id="bf16"),
]
CAUSAL = [pytest.param(False, id="noncausal"), pytest.param(True, id="causal")]


# Adjacent values exercise the usual 1, 2, 4, 8, 16, 32, 64, 128, 256 and
# 512-sized kernel tiles.  The larger pairs cover the same transitions after
# the long-sequence scheduling path is selected.
BOUNDARY_PAIRS = [
    (1, 1), (1, 2), (2, 1), (2, 3), (3, 2),
    (7, 8), (8, 7), (15, 16), (16, 15), (31, 32), (32, 31),
    (63, 64), (64, 63), (65, 127), (127, 65), (127, 128), (128, 127),
    (129, 255), (255, 129), (255, 256), (256, 255),
    (257, 511), (511, 257), (511, 512), (512, 511),
    (1023, 1024), (1024, 1023), (1025, 2047), (2047, 1025),
    (2047, 2048), (2048, 2047), (2049, 4095), (4095, 2049),
    (4095, 4096), (4096, 4095),
]

BOUNDARY_DIMS = (16, 32, 40, 64, 96, 128, 192, 256)
HEAD_RATIOS = ((4, 4), (8, 4), (8, 2), (8, 1), (16, 4), (16, 2), (16, 1), (32, 1))


def _round_robin_dense_cases():
    """Assign each boundary pair a different width and GQA/MQA ratio."""
    cases = []
    for i, (sq, sk) in enumerate(BOUNDARY_PAIRS):
        hq, hkv = HEAD_RATIOS[i % len(HEAD_RATIOS)]
        d = BOUNDARY_DIMS[i % len(BOUNDARY_DIMS)]
        cases.append(pytest.param(sq, sk, hq, hkv, d,
                                  id=f"q{sq}-k{sk}-h{hq}x{hkv}-d{d}"))
    return cases


DENSE_CASES = _round_robin_dense_cases()

QKV_PACKED_CASES = [
    pytest.param(seq, BOUNDARY_DIMS[i % len(BOUNDARY_DIMS)],
                 id=f"s{seq}-d{BOUNDARY_DIMS[i % len(BOUNDARY_DIMS)]}")
    for i, seq in enumerate((1, 2, 3, 7, 8, 15, 16, 31, 32, 33,
                             63, 64, 65, 127, 128, 129, 255, 256, 257,
                             511, 512, 513))
]

KV_PACKED_CASES = [
    pytest.param(sq, sk, hq, hkv, d,
                 id=f"q{sq}-k{sk}-h{hq}x{hkv}-d{d}")
    for (sq, sk), (hq, hkv), d in zip(
        ((1, 2), (2, 1), (7, 8), (8, 7), (15, 16), (16, 15),
         (31, 32), (32, 31), (63, 64), (64, 63), (127, 128), (128, 127),
         (255, 256), (256, 255), (511, 512), (512, 511)),
        ((4, 4), (8, 1), (8, 2), (8, 4), (16, 1), (16, 2),
         (16, 4), (32, 1), (32, 2), (32, 4), (8, 8), (8, 1),
         (16, 16), (16, 1), (32, 8), (32, 1)),
        (16, 32, 40, 64, 96, 128, 192, 256, 16, 32, 40, 64, 96, 128, 192, 256),
    )
]

VARLEN_CASES = [
    pytest.param(qs, ks, hq, hkv, d, id=name)
    for name, qs, ks, hq, hkv, d in (
        ("singleton-boundaries", (1, 7, 8, 15, 16), (1, 8, 7, 16, 15), 8, 1, 32),
        ("tile32-boundaries", (31, 32, 33), (32, 31, 33), 8, 2, 64),
        ("tile64-boundaries", (63, 64, 65), (64, 63, 65), 16, 4, 96),
        ("tile128-boundaries", (127, 128, 129), (128, 127, 129), 8, 1, 128),
        ("mixed-short", (1, 17, 63, 129), (2, 16, 65, 127), 16, 2, 40),
        ("mixed-medium", (95, 127, 255), (96, 128, 257), 8, 4, 192),
        ("cross-1024", (1, 1023, 1024), (2, 1024, 1023), 8, 1, 256),
        ("cross-2048", (1, 2047), (2048, 2049), 4, 1, 128),
    )
]

LONG_CASES = [
    pytest.param(length, d, id=f"s{length}-d{d}")
    for length in (2047, 2048, 2049, 4095, 4096, 4097, 16383, 16384, 16385)
    for d in (64, 128)
]


def _reference(q, k, v, grad_out, *, causal):
    """Float32 reference for one dense BSHD attention call."""
    q32 = q.detach().float().requires_grad_()
    k32 = k.detach().float().requires_grad_()
    v32 = v.detach().float().requires_grad_()
    if q32.shape[2] != k32.shape[2]:
        assert q32.shape[2] % k32.shape[2] == 0
        group = q32.shape[2] // k32.shape[2]
        k_for_scores = k32.repeat_interleave(group, dim=2)
        v_for_scores = v32.repeat_interleave(group, dim=2)
    else:
        k_for_scores, v_for_scores = k32, v32
    scores = torch.einsum("bqhd,bkhd->bhqk", q32, k_for_scores) * (q.shape[-1] ** -0.5)
    no_visible = None
    if causal:
        row = torch.arange(q.shape[1], device=q.device)[:, None] + (k.shape[1] - q.shape[1])
        col = torch.arange(k.shape[1], device=q.device)[None, :]
        visible = col <= row
        scores = scores.masked_fill(~visible[None, None], float("-inf"))
        no_visible = ~visible.any(dim=-1)
        if bool(no_visible.any()):
            scores = torch.where(
                no_visible[None, None, :, None], torch.zeros_like(scores), scores
            )
    probs = torch.softmax(scores, dim=-1)
    if no_visible is not None and bool(no_visible.any()):
        probs = torch.where(no_visible[None, None, :, None], torch.zeros_like(probs), probs)
    out = torch.einsum("bhqk,bkhd->bqhd", probs, v_for_scores)
    dq, dk, dv = torch.autograd.grad(out, (q32, k32, v32), grad_out.float())
    return out.detach(), dq.detach(), dk.detach(), dv.detach()


def _assert_close(name, got, expected):
    assert got.shape == expected.shape, f"{name} shape {got.shape} != {expected.shape}"
    assert torch.isfinite(got).all(), f"{name} contains NaN/Inf"
    # Low-precision kernels can differ slightly from the float32 reference on
    # long reduction chains.  This bound is tighter than a finiteness check and
    # matches the tolerances used by the existing regression matrix.
    torch.testing.assert_close(got.float(), expected.float(), rtol=0.12, atol=0.04)


def _dense_inputs(batch, sq, sk, hq, hkv, d, dtype, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(batch, sq, hq, d, device="cuda", dtype=dtype, generator=generator)
    k = torch.randn(batch, sk, hkv, d, device="cuda", dtype=dtype, generator=generator)
    v = torch.randn(batch, sk, hkv, d, device="cuda", dtype=dtype, generator=generator)
    return q, k, v


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("causal", CAUSAL)
@pytest.mark.parametrize("sq,sk,hq,hkv,d", DENSE_CASES)
def test_size_completeness_dense_boundaries(dtype, causal, sq, sk, hq, hkv, d):
    """Numerically check dense cross-attention at paired tile boundaries."""
    from flash_attn import flash_attn_func

    q0, k0, v0 = _dense_inputs(1, sq, sk, hq, hkv, d, dtype, 61000 + sq + sk + d)
    q, k, v = (x.clone().requires_grad_() for x in (q0, k0, v0))
    out = flash_attn_func(q, k, v, causal=causal)
    assert out.shape == (1, sq, hq, d) and out.dtype == dtype
    assert torch.isfinite(out).all(), f"non-finite output at q={sq} k={sk} d={d}"
    # A float32 reference would allocate [Hq, Sq, Sk] scores.  Keep the
    # numerical reference for the small and medium cases and use selected
    # output rows for the larger boundary transitions.
    if max(sq, sk) > 1024:
        rows = sorted({0, 1, min(63, sq - 1), min(127, sq - 1), sq // 2, sq - 1})
        grad_out = torch.zeros_like(out)
        grad_out[:, rows] = torch.randn(
            1, len(rows), hq, d, device="cuda", dtype=dtype
        )
        grads = torch.autograd.grad(out, (q, k, v), grad_out)
        for name, grad in zip(("dQ", "dK", "dV"), grads):
            assert grad.shape[0] == 1 and grad.shape[-1] == d
            assert torch.isfinite(grad).all(), f"non-finite {name} at q={sq} k={sk} d={d}"
        for name, current, original in zip(("Q", "K", "V"), (q, k, v), (q0, k0, v0)):
            assert torch.equal(current, original), f"{name} input mutated"
        return
    grad_out = torch.randn_like(out)
    grads = torch.autograd.grad(out, (q, k, v), grad_out)
    ref = _reference(q0, k0, v0, grad_out, causal=causal)
    for name, got, expected in zip(("out", "dQ", "dK", "dV"), (out, *grads), ref):
        _assert_close(name, got, expected)
    for name, current, original in zip(("Q", "K", "V"), (q, k, v), (q0, k0, v0)):
        assert torch.equal(current, original), f"{name} input mutated"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("causal", CAUSAL)
@pytest.mark.parametrize("seq,d", QKV_PACKED_CASES)
def test_size_completeness_qkvpacked_boundaries(dtype, causal, seq, d):
    """Numerically check QKV-packed training at short tile boundaries."""
    from flash_attn import flash_attn_qkvpacked_func

    generator = torch.Generator(device="cuda").manual_seed(62000 + seq + d)
    qkv0 = torch.randn(1, seq, 3, 4, d, device="cuda", dtype=dtype, generator=generator)
    qkv = qkv0.clone().requires_grad_()
    out = flash_attn_qkvpacked_func(qkv, causal=causal)
    grad_out = torch.randn_like(out)
    (grad_qkv,) = torch.autograd.grad(out, (qkv,), grad_out)
    q0, k0, v0 = qkv0[:, :, 0], qkv0[:, :, 1], qkv0[:, :, 2]
    ref = _reference(q0, k0, v0, grad_out, causal=causal)
    _assert_close("out", out, ref[0])
    _assert_close("dQKV", grad_qkv, torch.stack(ref[1:], dim=2))
    assert torch.equal(qkv, qkv0), "QKV input mutated"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("causal", CAUSAL)
@pytest.mark.parametrize("sq,sk,hq,hkv,d", KV_PACKED_CASES)
def test_size_completeness_kvpacked_boundaries(dtype, causal, sq, sk, hq, hkv, d):
    """Numerically check KV-packed GQA/MQA boundaries."""
    from flash_attn import flash_attn_kvpacked_func

    q0, k0, v0 = _dense_inputs(1, sq, sk, hq, hkv, d, dtype, 63000 + sq + sk + d)
    q, k, v = (x.clone().requires_grad_() for x in (q0, k0, v0))
    kv = torch.stack((k, v), dim=2)
    out = flash_attn_kvpacked_func(q, kv, causal=causal)
    grad_out = torch.randn_like(out)
    dq, dkv = torch.autograd.grad(out, (q, kv), grad_out)
    ref = _reference(q0, k0, v0, grad_out, causal=causal)
    _assert_close("out", out, ref[0])
    _assert_close("dQ", dq, ref[1])
    _assert_close("dKV", dkv, torch.stack(ref[2:], dim=2))
    assert torch.equal(q, q0) and torch.equal(kv, torch.stack((k0, v0), dim=2))


def _varlen_reference(q, k, v, q_lengths, k_lengths, grad_out, *, causal):
    out_parts, dq_parts, dk_parts, dv_parts = [], [], [], []
    oq = ok = 0
    for lq, lk in zip(q_lengths, k_lengths):
        q_i = q[oq:oq + lq].unsqueeze(0)
        k_i = k[ok:ok + lk].unsqueeze(0)
        v_i = v[ok:ok + lk].unsqueeze(0)
        go_i = grad_out[oq:oq + lq].unsqueeze(0)
        ref = _reference(q_i, k_i, v_i, go_i, causal=causal)
        out_parts.append(ref[0].squeeze(0))
        dq_parts.append(ref[1].squeeze(0))
        dk_parts.append(ref[2].squeeze(0))
        dv_parts.append(ref[3].squeeze(0))
        oq += lq
        ok += lk
    return tuple(torch.cat(parts, dim=0) for parts in (out_parts, dq_parts, dk_parts, dv_parts))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("causal", CAUSAL)
@pytest.mark.parametrize("q_lengths,k_lengths,hq,hkv,d", VARLEN_CASES)
def test_size_completeness_varlen_boundaries(dtype, causal, q_lengths, k_lengths, hq, hkv, d):
    """Numerically check ragged varlen segments across tile boundaries."""
    from flash_attn import flash_attn_varlen_func

    total_q, total_k = sum(q_lengths), sum(k_lengths)
    generator = torch.Generator(device="cuda").manual_seed(64000 + total_q + total_k + d)
    q0 = torch.randn(total_q, hq, d, device="cuda", dtype=dtype, generator=generator)
    k0 = torch.randn(total_k, hkv, d, device="cuda", dtype=dtype, generator=generator)
    v0 = torch.randn(total_k, hkv, d, device="cuda", dtype=dtype, generator=generator)
    q, k, v = (x.clone().requires_grad_() for x in (q0, k0, v0))
    cu_q = torch.tensor([0, *accumulate(q_lengths)], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, *accumulate(k_lengths)], device="cuda", dtype=torch.int32)
    out = flash_attn_varlen_func(
        q, k, v, cu_q, cu_k, max(q_lengths), max(k_lengths), causal=causal
    )
    grad_out = torch.randn_like(out)
    grads = torch.autograd.grad(out, (q, k, v), grad_out)
    ref = _varlen_reference(q0, k0, v0, q_lengths, k_lengths, grad_out, causal=causal)
    for name, got, expected in zip(("out", "dQ", "dK", "dV"), (out, *grads), ref):
        _assert_close(name, got, expected)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("causal", CAUSAL)
@pytest.mark.parametrize("length,d", LONG_CASES)
def test_size_completeness_long_tile_boundaries(dtype, causal, length, d):
    """Check long tile transitions without constructing an O(N^2) reference."""
    from flash_attn import flash_attn_func

    generator = torch.Generator(device="cuda").manual_seed(65000 + length + d)
    q0 = torch.randn(1, length, 1, d, device="cuda", dtype=dtype, generator=generator)
    k0 = torch.randn(1, length, 1, d, device="cuda", dtype=dtype, generator=generator)
    v0 = torch.randn(1, length, 1, d, device="cuda", dtype=dtype, generator=generator)
    q, k, v = (x.clone().requires_grad_() for x in (q0, k0, v0))
    out = flash_attn_func(q, k, v, causal=causal)
    assert out.shape == q.shape and out.dtype == dtype
    assert torch.isfinite(out).all(), f"non-finite output at length={length} d={d}"
    rows = sorted({0, 1, 63, 64, 127, 128, length // 2, length - 2, length - 1})
    grad_out = torch.zeros_like(out)
    grad_out[:, rows] = torch.randn(len(rows), device="cuda", dtype=dtype).reshape(1, len(rows), 1, 1)
    grads = torch.autograd.grad(out, (q, k, v), grad_out)
    for name, grad in zip(("dQ", "dK", "dV"), grads):
        assert grad.shape == (1, length, 1, d)
        assert torch.isfinite(grad).all(), f"non-finite {name} at length={length} d={d}"
    for name, current, original in zip(("Q", "K", "V"), (q, k, v), (q0, k0, v0)):
        assert torch.equal(current, original), f"{name} input mutated"
