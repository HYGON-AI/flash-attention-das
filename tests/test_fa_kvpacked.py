# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Check packed FlashAttention gradients and dense BF16 rounding."""

import pytest
import torch


def _bf16_bits(tensor):
    assert tensor.dtype == torch.bfloat16, f"Expected BF16, got {tensor.dtype}"
    return tensor.detach().cpu().contiguous().view(torch.int16).int() & 0xFFFF


def _assert_rne_bits(path, even, odd, *, negative=False):
    sign = 0x8000 if negative else 0
    low, middle, high = (sign | bits for bits in (0x3F80, 0x3F81, 0x3F82))
    even_bits, odd_bits = _bf16_bits(even), _bf16_bits(odd)
    even_bad = (even_bits != low).sum().item()
    odd_bad = (odd_bits != high).sum().item()
    if even_bad or odd_bad:
        if even_bad == even_bits.numel() and not odd_bad and (even_bits == middle).all():
            detected = "consistent with +0x8000"
        elif not even_bad and odd_bad == odd_bits.numel() and (odd_bits == middle).all():
            detected = "consistent with truncation"
        else:
            detected = "other or mixed result"
        even_sample = even_bits[even_bits != low][:4].tolist()
        odd_sample = odd_bits[odd_bits != high][:4].tolist()
        pytest.fail(
            f"{path}: expected RNE (even={low:#06x}, odd={high:#06x}), {detected}; "
            f"even mismatch={even_bad}/{even_bits.numel()} {[hex(bits) for bits in even_sample]}, "
            f"odd mismatch={odd_bad}/{odd_bits.numel()} {[hex(bits) for bits in odd_sample]}"
        )


@pytest.mark.parametrize("path", ["fwd_o", "fwd_o_neg", "bwd_dv", "bwd_dq", "bwd_dk"])
def test_flash_attn_bf16_rounding_mode_rne(path):
    """Detect mode 0 (+0x8000) vs mode 1 (truncate) vs mode 2 (IEEE 754 RNE) via exact half-ULP ties."""
    assert torch.cuda.is_available(), "FlashAttention BF16 regression requires an accelerator"
    from flash_attn import flash_attn_func

    b, s, h, d = 2, 128, 4, 64
    if path in ("fwd_o", "fwd_o_neg"):
        q = torch.zeros((b, s, h, d), device="cuda", dtype=torch.bfloat16)
        k = torch.zeros((b, s, h, d), device="cuda", dtype=torch.bfloat16)
        v_even = torch.empty((b, s, h, d), device="cuda", dtype=torch.bfloat16)
        v_even[:, :64], v_even[:, 64:] = 1.0, 1.0 + 2.0**-7
        v_odd = torch.empty((b, s, h, d), device="cuda", dtype=torch.bfloat16)
        v_odd[:, :64], v_odd[:, 64:] = 1.0 + 2.0**-7, 1.0 + 2.0**-6
        negative = path == "fwd_o_neg"
        sign = -1 if negative else 1
        _assert_rne_bits(
            path, flash_attn_func(q, k, sign * v_even, causal=False),
            flash_attn_func(q, k, sign * v_odd, causal=False), negative=negative,
        )
    elif path == "bwd_dv":
        def run_dv(lo: float, hi: float) -> torch.Tensor:
            q = torch.zeros((b, s, h, d), device="cuda", dtype=torch.bfloat16, requires_grad=True)
            k = torch.zeros((b, s, h, d), device="cuda", dtype=torch.bfloat16, requires_grad=True)
            v = torch.zeros((b, s, h, d), device="cuda", dtype=torch.bfloat16, requires_grad=True)
            do = torch.empty((b, s, h, d), device="cuda", dtype=torch.bfloat16)
            do[:, :64], do[:, 64:] = lo, hi
            flash_attn_func(q, k, v, causal=False).backward(do)
            return v.grad
        _assert_rne_bits("BWD_dV", run_dv(1.0, 1.0 + 2.0**-7), run_dv(1.0 + 2.0**-7, 1.0 + 2.0**-6))
    elif path == "bwd_dq":
        # With uniform attention and all-one dO, this construction gives dQ = 4 * (k_pos - k_neg).
        def run_dq(k_pos: float, k_neg: float) -> torch.Tensor:
            q = torch.zeros((b, s, h, d), device="cuda", dtype=torch.bfloat16, requires_grad=True)
            k = torch.empty((b, s, h, d), device="cuda", dtype=torch.bfloat16)
            k[:, :64], k[:, 64:] = k_pos, k_neg
            k.requires_grad_(True)
            v = torch.empty((b, s, h, d), device="cuda", dtype=torch.bfloat16)
            v[:, :64], v[:, 64:] = 1.0, -1.0
            v.requires_grad_(True)
            do = torch.ones((b, s, h, d), device="cuda", dtype=torch.bfloat16)
            flash_attn_func(q, k, v, causal=False).backward(do)
            return q.grad
        _assert_rne_bits("BWD_dQ",
                         run_dq(2.0**-3, -(2.0**-3 + 2.0**-10)),
                         run_dq(2.0**-3 + 2.0**-10, -(2.0**-3 + 2.0**-9)))
    else:
        # K=0 gives uniform attention and O=0. With all-one dO and V=+/-1,
        # dK in each key half is +/-4 * (q_lo + q_hi).
        def run_dk(q_lo: float, q_hi: float) -> torch.Tensor:
            q = torch.empty((b, s, h, d), device="cuda", dtype=torch.bfloat16)
            q[:, :64], q[:, 64:] = q_lo, q_hi
            k = torch.zeros_like(q, requires_grad=True)
            v = torch.empty_like(q)
            v[:, :64], v[:, 64:] = 1.0, -1.0
            out = flash_attn_func(q, k, v, causal=False)
            return torch.autograd.grad(out, k, torch.ones_like(out))[0]

        even = run_dk(2.0**-3, 2.0**-3 + 2.0**-10)
        odd = run_dk(2.0**-3 + 2.0**-10, 2.0**-3 + 2.0**-9)
        _assert_rne_bits("BWD_dK_POS", even[:, :64], odd[:, :64])
        _assert_rne_bits("BWD_dK_NEG", even[:, 64:], odd[:, 64:], negative=True)


# (D, B, Sq, Sk, Hkv) with Hq=4. Pair padding boundaries with tile edges,
# then repeat the original cross-attention shape in all three D64 tails.
_PACKED_SHAPES = [
    (31, 2, 31, 33, 4), (32, 2, 32, 64, 2), (33, 2, 33, 31, 1),
    (39, 2, 63, 129, 1), (40, 2, 64, 128, 4), (41, 2, 65, 127, 2),
    (47, 2, 127, 65, 2), (48, 2, 128, 64, 1), (49, 2, 129, 63, 4),
    (55, 2, 255, 257, 4), (56, 2, 256, 128, 2), (57, 2, 257, 255, 1),
    (63, 2, 63, 64, 2), (64, 2, 64, 65, 1), (65, 2, 65, 63, 4),
    (72, 2, 127, 129, 1), (80, 2, 128, 129, 4), (96, 2, 129, 127, 2),
    (40, 6, 196, 392, 4), (48, 6, 196, 392, 4), (56, 6, 196, 392, 4),
]


def _packed_reference(q, k, v, causal):
    """FP32 math reference for a batch or one unpadded sequence."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    sq, sk = q.size(-3), k.size(-3)
    groups = q.size(-2) // k.size(-2)
    q, k, v = (x.transpose(-3, -2) for x in (q, k, v))
    if groups > 1:
        k, v = (x.repeat_interleave(groups, dim=-3) for x in (k, v))
    mask = None
    if causal:
        # FlashAttention anchors the diagonal at bottom right, including fully masked rows.
        mask = torch.ones(sq, sk, device=q.device, dtype=torch.bool).tril(sk - sq)
    with sdpa_kernel(SDPBackend.MATH):
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return out.transpose(-3, -2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("varlen", [False, True], ids=["dense", "varlen"])
@pytest.mark.parametrize("packed,d,b,sq,sk,hkv", [
    ("kv", d, b, sq, sk, hkv) for d, b, sq, sk, hkv in _PACKED_SHAPES
] + [
    ("qkv", d, b, sq, sq, 4) for d, b, sq, _, _ in _PACKED_SHAPES
])
def test_packed_head_dim_boundaries(d, b, sq, sk, hkv, packed, varlen, causal, dtype):
    import flash_attn as fa

    hq = 4
    gen = torch.Generator(device="cuda").manual_seed(8000 + d)
    qlens = [sq - i for i in range(b)]
    klens = [sk - i for i in range(b)]

    def rand(lengths, *dims):
        prefix = (sum(lengths),) if varlen else (b, lengths[0])
        return torch.randn(*prefix, *dims, d, generator=gen, device="cuda", dtype=dtype)

    def offsets(lengths):
        return torch.tensor([0, *lengths], device="cuda").cumsum(0, dtype=torch.int32)

    def unpack(tensors):
        if packed == "qkv":
            return tensors[0].unbind(-3)
        return tensors[0], *tensors[1].unbind(-3)

    if packed == "qkv":
        inputs = (rand(qlens, 3, hq),)
    else:
        inputs = (rand(qlens, hq), rand(klens, 2, hkv))
    # Snapshot the actual packed storage. Comparing only the pre-stack inputs
    # would miss a kernel writing dK/dV into the packed K/V views.
    snapshots = [x.clone() for x in inputs]
    for x in inputs:
        x.requires_grad_()
    if varlen and packed == "qkv":
        out = fa.flash_attn_varlen_qkvpacked_func(*inputs, offsets(qlens), sq, causal=causal)
    elif varlen:
        out = fa.flash_attn_varlen_kvpacked_func(
            *inputs, offsets(qlens), offsets(klens), sq, sk, causal=causal
        )
    elif packed == "qkv":
        out = fa.flash_attn_qkvpacked_func(*inputs, causal=causal)
    else:
        out = fa.flash_attn_kvpacked_func(*inputs, causal=causal)
    grad = rand(qlens, hq)
    actual = torch.autograd.grad(out, inputs, grad)
    for name, x, saved in zip(("Q", "K", "V"), unpack(inputs), unpack(snapshots)):
        assert torch.equal(x, saved), f"{name} modified in place"

    q, k, v = refs = [x.float().requires_grad_() for x in unpack(snapshots)]
    if varlen:
        parts = zip(q.split(qlens), k.split(klens), v.split(klens))
        expected = torch.cat([_packed_reference(qi, ki, vi, causal) for qi, ki, vi in parts])
    else:
        expected = _packed_reference(q, k, v, causal)
    expected_grads = torch.autograd.grad(expected, refs, grad.float())
    for name, got, ref in zip(
        ("out", "dQ", "dK", "dV"), (out, *unpack(actual)), (expected, *expected_grads)
    ):
        assert got.dtype == dtype and got.shape == ref.shape, name
        assert torch.isfinite(got).all() and torch.isfinite(ref).all(), name
        rel_l2 = (got.float() - ref).norm() / ref.norm().clamp_min(1e-8)
        assert rel_l2 <= 0.02, f"{name} relative L2 error {rel_l2.item():.6g}"


# ---------------------------------------------------------------------------
# Packed-KV BF16 varlen Q/K scale-drift regression (from test_flash_attn_bf16_varlen.py)
# ---------------------------------------------------------------------------

_SCALE_DRIFT_CASES = [
    pytest.param(((315,) * 8, (315,) * 8, 32, 4, 64, True), scale, 100 + i, id=f"repro-8x315-scale{scale}")
    for i, scale in enumerate((1, 3, 10, 30, 100))
] + [
    pytest.param(((113, 128), (203, 217), 8, 1, 128, True), scale, 201, id=f"ragged-mqa-scale{scale}")
    for scale in (1, 3, 10)
] + [
    pytest.param(((512, 113), (256, 203), 4, 4, 64, True), scale, 202, id=f"ragged-mha-empty-rows-scale{scale}")
    for scale in (1, 3, 10)
] + [
    pytest.param(((1024, 97), (1024, 97), 8, 2, 256, False), scale, 203, id=f"ragged-gqa-d256-scale{scale}")
    for scale in (1, 3, 10)
] + [
    pytest.param(((4096,), (4096,), 16, 2, 128, False), scale, 204, id=f"benchmark-gqa-4096-scale{scale}")
    for scale in (1, 3)
]


@pytest.mark.parametrize("shape,scale,seed", _SCALE_DRIFT_CASES)
def test_flash_attn_varlen_kvpacked_bf16_scale_drift(shape, scale, seed):
    """Guard packed-KV BF16 forward and backward against Q/K scale drift."""
    from itertools import accumulate
    from flash_attn.flash_attn_interface import flash_attn_varlen_kvpacked_func

    q_lengths, kv_lengths, q_heads, kv_heads, head_dim, causal = shape
    generator = torch.Generator().manual_seed(seed)
    q_shape = (sum(q_lengths), q_heads, head_dim)
    kv_shape = (sum(kv_lengths), kv_heads, head_dim)
    q = (torch.randn(q_shape, generator=generator) * scale).bfloat16()
    k = (torch.randn(kv_shape, generator=generator) * scale).bfloat16()
    v = torch.randn(kv_shape, generator=generator).bfloat16()
    kv = torch.stack((k, v), dim=1)
    grad = (torch.randn(q_shape, generator=generator) * 1e-3).bfloat16()

    q_dev = q.cuda().requires_grad_(True)
    kv_dev = kv.cuda().requires_grad_(True)
    cu_q = torch.tensor([0, *accumulate(q_lengths)], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, *accumulate(kv_lengths)], device="cuda", dtype=torch.int32)
    out = flash_attn_varlen_kvpacked_func(
        q_dev, kv_dev, cu_q, cu_k, max(q_lengths), max(kv_lengths),
        dropout_p=0.0, causal=causal,
    )
    dq, dkv = torch.autograd.grad(out, (q_dev, kv_dev), grad.cuda())

    long_case = max(q_lengths + kv_lengths) > 1024
    precision = {"device": "cuda", "dtype": torch.float32} if long_case else {"dtype": torch.float64}
    groups = q_heads // kv_heads
    ref_outs, ref_dqs, ref_dkvs = [], [], []
    for q_seq, kv_seq, g_seq in zip(q.split(q_lengths), kv.split(kv_lengths), grad.split(q_lengths)):
        q_seq = q_seq.to(**precision)
        kv_seq = kv_seq.to(**precision).requires_grad_(True)
        g_seq = g_seq.to(**precision)
        q_len, k_len = len(q_seq), len(kv_seq)
        keys = torch.arange(k_len, device=q_seq.device)
        dkv_acc = torch.zeros_like(kv_seq)
        chunk = 128 if long_case else q_len
        for start in range(0, q_len, chunk):
            stop = min(start + chunk, q_len)
            query = q_seq[start:stop].detach().requires_grad_(True)
            kc, vc = (t.transpose(0, 1).repeat_interleave(groups, dim=0) for t in kv_seq.unbind(dim=1))
            scores = (query.transpose(0, 1) @ kc.transpose(-2, -1)) * head_dim ** -0.5
            if causal:
                rows = torch.arange(start, stop, device=q_seq.device)
                visible = keys <= (rows + k_len - q_len)[:, None]
                scores = scores.masked_fill(~visible, float("-inf"))
                scores = scores.masked_fill(~visible.any(dim=-1, keepdim=True), 0)
                probs = scores.softmax(dim=-1).masked_fill(~visible, 0)
            else:
                probs = scores.softmax(dim=-1)
            chunk_out = (probs @ vc).transpose(0, 1)
            chunk_dq, chunk_dkv = torch.autograd.grad(chunk_out, (query, kv_seq), g_seq[start:stop])
            ref_outs.append(chunk_out.detach().float().cpu())
            ref_dqs.append(chunk_dq.float().cpu())
            dkv_acc.add_(chunk_dkv)
        ref_dkvs.append(dkv_acc.float().cpu())

    ref_out, ref_dq, ref_dkv = torch.cat(ref_outs), torch.cat(ref_dqs), torch.cat(ref_dkvs)
    failures = []
    for name, actual, expected in (
        ("out", out, ref_out), ("dQ", dq, ref_dq),
        ("dK", dkv[:, 0], ref_dkv[:, 0]), ("dV", dkv[:, 1], ref_dkv[:, 1]),
    ):
        a = actual.detach().float().cpu().flatten()
        e = expected.flatten()
        if not (torch.isfinite(a).all() and torch.isfinite(e).all()):
            failures.append(f"{name}: non-finite")
            continue
        an, en = a.norm().item(), e.norm().item()
        if name in ("dQ", "dK") and en <= 1e-4:
            if an > 1e-2:
                failures.append(f"{name}: ||actual||={an:.3e} > 1e-2")
            continue
        rel_l2 = (a - e).norm().item() / en
        ratio = an / en
        cosine = torch.nn.functional.cosine_similarity(a, e, dim=0).item()
        ok = (rel_l2 <= 0.02) if name == "out" else (rel_l2 <= 0.08 and cosine >= 0.99 and 0.9 <= ratio <= 1.1)
        if not ok:
            failures.append(f"{name}: rel_l2={rel_l2:.4f} cos={cosine:.4f} ratio={ratio:.4f}")
    assert not failures, "\n".join(failures)
