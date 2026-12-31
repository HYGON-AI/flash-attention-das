"""FlashAttention size and gradient regressions, including head_dim=48.

Run with pytest -q tests/test_fa_size_gradient_regressions.py. The low-D subset
can be selected with ``-k head_dim_boundary``. Long square and large-batch cases
check selected output rows and full gradients with sparse dOut.

The boundary matrix near the minimum public head dimension is kept separate from
the long-size matrix below. It covers ``D=(1, 7, 8, 9, 15, 16)`` for dense,
varlen, QKV-packed, and GQA/MQA training in both FP16 and BF16. Non-multiple-of-8
dimensions exercise the wrapper's padding or rounded-block path, while D=8 is
the first 8-aligned boundary case.
"""

import math

import pytest
import torch


def rel_l2(a, b, eps=1e-8):
    a = a.float()
    b = b.float()
    return float(torch.linalg.vector_norm(a - b) / (torch.linalg.vector_norm(b) + eps))


def _reference_attention(
    q, k, v, causal=False, alibi_slopes=None, window_size=(-1, -1),
    softcap=0.0, s_aux=None, ref_dtype=torch.float32,
):
    """Reference attention for BSHD inputs (q/k/v). Supports GQA, Dv != D."""
    q = q.to(ref_dtype)
    k = k.to(ref_dtype)
    v = v.to(ref_dtype)
    B, Sq, Hq, D = q.shape
    Sk = k.shape[1]
    Hkv = k.shape[2]
    group = Hq // Hkv
    if group > 1:
        k = k.repeat_interleave(group, dim=2)
        v = v.repeat_interleave(group, dim=2)
    qh = q.permute(0, 2, 1, 3)
    kh = k.permute(0, 2, 1, 3)
    vh = v.permute(0, 2, 1, 3)
    scores = qh @ kh.transpose(-1, -2) * (D ** -0.5)

    if alibi_slopes is not None:
        slopes = alibi_slopes.to(ref_dtype)
        if slopes.ndim == 1:
            slopes = slopes.unsqueeze(0).expand(B, -1)
        slopes = slopes[:, :, None, None]
        if causal:
            bias = torch.arange(-Sk + 1, 1, device=q.device, dtype=ref_dtype)[None, None, None, :] * slopes
        else:
            row = torch.arange(Sq, device=q.device, dtype=ref_dtype)[:, None]
            col = torch.arange(Sk, device=q.device, dtype=ref_dtype)[None, :]
            rel = (row + Sk - Sq - col).abs()
            bias = -slopes * rel[None, None, :, :]
        scores = scores + bias

    if softcap and softcap > 0.0:
        scores = softcap * torch.tanh(scores / softcap)

    row_pos = torch.arange(Sq, device=q.device)[:, None] + (Sk - Sq)
    col_pos = torch.arange(Sk, device=q.device)[None, :]
    mask = torch.zeros((Sq, Sk), dtype=torch.bool, device=q.device)
    if causal:
        mask |= col_pos > row_pos
    wl, wr = window_size
    if wl >= 0:
        mask |= col_pos < (row_pos - wl)
    if wr >= 0:
        mask |= col_pos > (row_pos + wr)
    scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))

    if s_aux is not None:
        aux = s_aux.to(ref_dtype).reshape(1, Hq, 1, 1).expand(B, Hq, Sq, 1)
        scores = torch.cat([scores, aux], dim=-1)

    finite_rows = torch.isfinite(scores).any(-1, keepdim=True)
    safe_scores = torch.where(finite_rows, scores, torch.zeros_like(scores))
    attn = torch.softmax(safe_scores, dim=-1)
    attn = attn.masked_fill(~finite_rows, 0.0)
    lse = safe_scores.logsumexp(-1).masked_fill(~finite_rows.squeeze(-1), float("-inf"))
    if s_aux is not None:
        attn = attn[..., :-1]
    out = (attn @ vh).permute(0, 2, 1, 3)
    return out, lse


def _reference_grads(q, k, v, go, causal=False, alibi_slopes=None,
                     window_size=(-1, -1), softcap=0.0, s_aux=None,
                     ref_dtype=torch.float32, use_cpu=False):
    if use_cpu:
        qr = q.detach().cpu().to(ref_dtype).requires_grad_()
        kr = k.detach().cpu().to(ref_dtype).requires_grad_()
        vr = v.detach().cpu().to(ref_dtype).requires_grad_()
        gor = go.detach().cpu().to(ref_dtype)
    else:
        qr = q.detach().to(ref_dtype).requires_grad_()
        kr = k.detach().to(ref_dtype).requires_grad_()
        vr = v.detach().to(ref_dtype).requires_grad_()
        gor = go.detach().to(ref_dtype)
    out, _ = _reference_attention(
        qr, kr, vr, causal=causal, alibi_slopes=alibi_slopes,
        window_size=window_size, softcap=softcap, s_aux=s_aux,
        ref_dtype=ref_dtype,
    )
    grads = torch.autograd.grad(out, (qr, kr, vr), gor)
    return out, grads


def _reference_varlen_grads(q, k, v, go, q_lengths, k_lengths, causal=False,
                            alibi_slopes=None, window_size=(-1, -1),
                            softcap=0.0, s_aux=None, ref_dtype=torch.float32):
    outs, dqs, dks, dvs = [], [], [], []
    oq = ok = 0
    for lq, lk in zip(q_lengths, k_lengths):
        qi = q[oq:oq + lq].detach().to(ref_dtype).requires_grad_()
        ki = k[ok:ok + lk].detach().to(ref_dtype).requires_grad_()
        vi = v[ok:ok + lk].detach().to(ref_dtype).requires_grad_()
        oi, _ = _reference_attention(
            qi[None], ki[None], vi[None], causal=causal,
            alibi_slopes=alibi_slopes, window_size=window_size,
            softcap=softcap, s_aux=s_aux, ref_dtype=ref_dtype,
        )
        gi = torch.autograd.grad(oi, (qi, ki, vi), go[oq:oq + lq][None].to(ref_dtype))
        outs.append(oi[0])
        dqs.append(gi[0])
        dks.append(gi[1])
        dvs.append(gi[2])
        oq += lq
        ok += lk
    return torch.cat(outs), (torch.cat(dqs), torch.cat(dks), torch.cat(dvs))


def _check_pair(name, got, ref, failures, tol, check_nonzero=True):
    assert got.shape == ref.shape, f"{name}: {got.shape} != {ref.shape}"
    if not bool(torch.isfinite(got).all()):
        failures.append(f"{name}_not_finite")
        return float("nan")
    if not bool(torch.isfinite(ref).all()):
        failures.append(f"{name}_ref_not_finite")
        return float("nan")
    got_norm = float(torch.linalg.vector_norm(got.float()))
    ref_norm = float(torch.linalg.vector_norm(ref.float()))
    if ref_norm <= 1e-6:
        # Relative error is meaningless when the reference is effectively
        # zero (e.g. seqlen=1 backward); fall back to absolute error.
        err = float((got.float() - ref.float()).abs().max()) if got.numel() else 0.0
        if not (err <= tol):
            failures.append(f"{name}_abs_err={err:.3g}")
        return err
    err = rel_l2(got, ref)
    if check_nonzero and got_norm <= max(1e-12, 1e-3 * ref_norm):
        failures.append(f"{name}_zero(norm={got_norm:.3g},ref={ref_norm:.3g})")
    if not (err <= tol):
        failures.append(f"{name}_rel_l2={err:.3g}")
    return err


def run_varlen_case(
    dtype, causal, head_dim=64, *, Hq=4, Hkv=None, Dv=None,
    q_lengths=(63, 129), k_lengths=None, seed=1234, kwargs=None,
    tol=5e-2,
):
    from flash_attn import flash_attn_varlen_func

    Hkv = Hq if Hkv is None else Hkv
    Dv = head_dim if Dv is None else Dv
    k_lengths = tuple(q_lengths) if k_lengths is None else tuple(k_lengths)
    kwargs = dict(kwargs or {})
    total_q = sum(q_lengths)
    total_k = sum(k_lengths)
    g = torch.Generator(device="cuda").manual_seed(seed)
    q0 = torch.randn(total_q, Hq, head_dim, generator=g, device="cuda", dtype=dtype)
    k0 = torch.randn(total_k, Hkv, head_dim, generator=g, device="cuda", dtype=dtype)
    v0 = torch.randn(total_k, Hkv, Dv, generator=g, device="cuda", dtype=dtype)
    q = q0.clone().requires_grad_()
    k = k0.clone().requires_grad_()
    v = v0.clone().requires_grad_()
    cu_q = torch.tensor([0, *torch.tensor(q_lengths).cumsum(0).tolist()],
                        device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, *torch.tensor(k_lengths).cumsum(0).tolist()],
                        device="cuda", dtype=torch.int32)
    out = flash_attn_varlen_func(
        q, k, v, cu_q, cu_k, max(q_lengths), max(k_lengths), causal=causal, **kwargs
    )
    go = torch.randn(out.shape, generator=g, device="cuda", dtype=out.dtype)
    grads = torch.autograd.grad(out, (q, k, v), go)

    failures = []
    if not bool(torch.isfinite(out).all()):
        failures.append("out_not_finite")
    if not torch.equal(q, q0):
        failures.append("Q_mutated")
    if not torch.equal(k, k0):
        failures.append("K_mutated")
    if not torch.equal(v, v0):
        failures.append("V_mutated")

    ref_out, ref_grads = _reference_varlen_grads(
        q0, k0, v0, go, q_lengths, k_lengths, causal=causal,
        alibi_slopes=kwargs.get("alibi_slopes"),
        window_size=kwargs.get("window_size", (-1, -1)),
        softcap=kwargs.get("softcap", 0.0),
        s_aux=kwargs.get("s_aux"),
    )
    errs = {"out": _check_pair("out", out, ref_out, failures, tol, check_nonzero=False)}
    for name, got, ref in zip(("dQ", "dK", "dV"), grads, ref_grads):
        errs[name] = _check_pair(name, got, ref, failures, tol)

    print(f"{'PASS' if not failures else 'FAIL'} varlen dtype={str(dtype).split('.')[-1]} "
          f"causal={causal} d={head_dim} Hq={Hq} Hkv={Hkv} Dv={Dv} "
          f"qlen={q_lengths} klen={k_lengths} "
          f"errs={{{', '.join(f'{k}:{v:.3g}' for k, v in errs.items())}}}"
          + ("" if not failures else " failures=" + ",".join(failures)))
    return failures, errs


ALL_HEAD_DIMS = sorted(set(
    [16, 32, 40, 48, 59, 64, 72, 80, 160, 192]
    + list(range(96, 129))
    + list(range(224, 257))
    + [104, 111, 112, 120, 232, 239, 240, 248]
))


@pytest.mark.parametrize("Hkv", [8, 4, 2, 1], ids=["mha", "gqa4", "gqa2", "mqa"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
def test_gqa_patterns_varlen(Hkv, causal, dtype):
    failures, errs = run_varlen_case(
        dtype, causal, 64, Hq=8, Hkv=Hkv, seed=7000 + Hkv
    )
    assert not failures, (
        f"Hkv={Hkv} causal={causal} dtype={dtype} "
        f"errs={errs} failures={failures}"
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
def test_mla_varlen(causal, dtype):
    with pytest.raises(
        RuntimeError,
        match="FlashAttention backward does not support QK_dim=192 and V_dim=128",
    ):
        run_varlen_case(dtype, causal, 192, Hq=2, Dv=128, seed=9000)


@pytest.mark.parametrize("packed", ["qkv", "kv"])
@pytest.mark.parametrize("varlen", [False, True], ids=["dense", "varlen"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
def test_packed_forms(packed, varlen, causal, dtype):
    from flash_attn import (
        flash_attn_kvpacked_func, flash_attn_qkvpacked_func,
        flash_attn_varlen_kvpacked_func, flash_attn_varlen_qkvpacked_func,
    )
    B, Nq, Nk, Hq, Hkv, D = 1, 63, 129, 4, 4, 64
    if packed == "kv":
        Hkv = 2
    else:
        Nk = Nq  # qkvpacked requires q/k/v to share the same sequence length
    g = torch.Generator(device="cuda").manual_seed(8000)
    q0 = torch.randn(B, Nq, Hq, D, generator=g, device="cuda", dtype=dtype)
    k0 = torch.randn(B, Nk, Hkv, D, generator=g, device="cuda", dtype=dtype)
    v0 = torch.randn(B, Nk, Hkv, D, generator=g, device="cuda", dtype=dtype)
    q = q0.clone().requires_grad_()
    k = k0.clone().requires_grad_()
    v = v0.clone().requires_grad_()

    if varlen:
        qf, kf, vf = q[0], k[0], v[0]
        cu_q = torch.tensor([0, Nq], device="cuda", dtype=torch.int32)
        cu_k = torch.tensor([0, Nk], device="cuda", dtype=torch.int32)
        if packed == "qkv":
            qkv = torch.stack([qf, kf, vf], dim=1)
            out = flash_attn_varlen_qkvpacked_func(qkv, cu_q, max(Nq, Nk), causal=causal)
        else:
            kv = torch.stack([kf, vf], dim=1)
            out = flash_attn_varlen_kvpacked_func(
                qf, kv, cu_q, cu_k, Nq, Nk, causal=causal
            )
    else:
        if packed == "qkv":
            qkv = torch.stack([q, k, v], dim=2)
            out = flash_attn_qkvpacked_func(qkv, causal=causal)
        else:
            kv = torch.stack([k, v], dim=2)
            out = flash_attn_kvpacked_func(q, kv, causal=causal)
    go = torch.randn_like(out)
    grads = torch.autograd.grad(out, (q, k, v), go)

    failures = []
    if not bool(torch.isfinite(out).all()):
        failures.append("out_not_finite")
    if varlen:
        ref_out, ref_grads = _reference_varlen_grads(
            q0[0], k0[0], v0[0], go, (Nq,), (Nk,), causal=causal
        )
        grads = tuple(grad[0] for grad in grads)
    else:
        ref_out, ref_grads = _reference_grads(q0, k0, v0, go, causal=causal)
    _check_pair("out", out, ref_out, failures, 5e-2, check_nonzero=False)
    for name, got, ref in zip(("dQ", "dK", "dV"), grads, ref_grads):
        _check_pair(name, got, ref, failures, 5e-2)
    assert not failures, (
        f"packed={packed} varlen={varlen} causal={causal} dtype={dtype} failures={failures}"
    )


# ---------------------------------------------------------------------------
# Low-dimensional public-API boundary regression.
# These cases intentionally stay short. They are separate from _size_cases()
# so that adding the legal/padded lower boundary does not multiply every long,
# large-batch, and cross-attention case by six extra head dimensions.
# ---------------------------------------------------------------------------
_HEAD_DIM_BOUNDARIES = (1, 7, 8, 9, 15, 16)
_BOUNDARY_HEAD_PAIRS = ((4, 4), (4, 2), (4, 1))  # MHA, GQA, MQA
_BOUNDARY_DENSE_SHAPE = (1, 17, 33)
_BOUNDARY_VARLEN_Q = (7, 15)
_BOUNDARY_VARLEN_K = (9, 17)


def _assert_boundary_result(tag, out, grads, ref_out, ref_grads, dtype, head_dim, causal):
    failures = []
    errors = {}
    errors["out"] = _check_pair(
        "out", out, ref_out, failures, 8e-2, check_nonzero=False
    )
    for name, got, expected in zip(("dQ", "dK", "dV"), grads, ref_grads):
        errors[name] = _check_pair(name, got, expected, failures, 1.5e-1)
    assert not failures, (
        f"{tag} dtype={dtype} d={head_dim} causal={causal} "
        f"errors={errors} failures={failures}"
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("hq,hk", _BOUNDARY_HEAD_PAIRS,
                         ids=["mha", "gqa", "mqa"])
@pytest.mark.parametrize("head_dim", _HEAD_DIM_BOUNDARIES,
                         ids=lambda d: f"d{d}")
def test_head_dim_boundary_dense_training(head_dim, hq, hk, causal, dtype):
    """Check dense FP16/BF16 forward and dQ/dK/dV at the low-D boundary."""
    from flash_attn import flash_attn_func

    b, sq, sk = _BOUNDARY_DENSE_SHAPE
    seed = 72000 + head_dim * 101 + hq * 17 + hk * 7 + int(causal)
    gen = torch.Generator(device="cuda").manual_seed(seed)

    q0 = torch.randn(b, sq, hq, head_dim, device="cuda", dtype=dtype, generator=gen)
    k0 = torch.randn(b, sk, hk, head_dim, device="cuda", dtype=dtype, generator=gen)
    v0 = torch.randn(b, sk, hk, head_dim, device="cuda", dtype=dtype, generator=gen)
    q, k, v = (x.detach().requires_grad_() for x in (q0, k0, v0))
    out = flash_attn_func(q, k, v, dropout_p=0.0, causal=causal)
    grad_out = torch.randn(out.shape, device="cuda", dtype=dtype, generator=gen)
    grads = torch.autograd.grad(out, (q, k, v), grad_out)
    ref_out, ref_grads = _reference_grads(q0, k0, v0, grad_out, causal=causal)

    assert torch.equal(q.detach(), q0)
    assert torch.equal(k.detach(), k0)
    assert torch.equal(v.detach(), v0)
    _assert_boundary_result(
        "dense", out, grads, ref_out, ref_grads, dtype, head_dim, causal
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("hq,hk", _BOUNDARY_HEAD_PAIRS,
                         ids=["mha", "gqa", "mqa"])
@pytest.mark.parametrize("head_dim", _HEAD_DIM_BOUNDARIES,
                         ids=lambda d: f"d{d}")
def test_head_dim_boundary_varlen_training(head_dim, hq, hk, causal, dtype):
    """Check separate-Q/K/V varlen training at the low-D boundary."""
    failures, errors = run_varlen_case(
        dtype,
        causal,
        head_dim,
        Hq=hq,
        Hkv=hk,
        q_lengths=_BOUNDARY_VARLEN_Q,
        k_lengths=_BOUNDARY_VARLEN_K,
        seed=73000 + head_dim * 101 + hq * 17 + hk * 7 + int(causal),
        tol=1.5e-1,
    )
    assert not failures, (
        f"varlen-boundary dtype={dtype} d={head_dim} hq={hq} hk={hk} "
        f"causal={causal} errors={errors} failures={failures}"
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("varlen", [False, True], ids=["dense", "varlen"])
@pytest.mark.parametrize("head_dim", _HEAD_DIM_BOUNDARIES,
                         ids=lambda d: f"d{d}")
def test_head_dim_boundary_qkvpacked_training(head_dim, varlen, causal, dtype):
    """Check dense and varlen QKV-packed FP16/BF16 training at low D."""
    from flash_attn import flash_attn_qkvpacked_func, flash_attn_varlen_qkvpacked_func

    h = 4
    seed = 74000 + head_dim * 101 + int(varlen) * 17 + int(causal)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    if varlen:
        lengths = _BOUNDARY_VARLEN_Q
        total = sum(lengths)
        q0 = torch.randn(total, h, head_dim, device="cuda", dtype=dtype, generator=gen)
        k0 = torch.randn(q0.shape, device="cuda", dtype=dtype, generator=gen)
        v0 = torch.randn(q0.shape, device="cuda", dtype=dtype, generator=gen)
        qkv0 = torch.stack((q0, k0, v0), dim=1)
        qkv = qkv0.detach().requires_grad_()
        cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()],
                          device="cuda", dtype=torch.int32)
        out = flash_attn_varlen_qkvpacked_func(
            qkv, cu, max(lengths), dropout_p=0.0, causal=causal
        )
        grad_out = torch.randn(out.shape, device="cuda", dtype=dtype, generator=gen)
        (dqkv,) = torch.autograd.grad(out, (qkv,), grad_out)
        ref_out, ref_grads = _reference_varlen_grads(
            q0, k0, v0, grad_out, lengths, lengths, causal=causal
        )
        ref_grad = torch.stack(ref_grads, dim=1)
        tag = "varlen-qkvpacked"
    else:
        b, s = 1, 17
        q0 = torch.randn(b, s, h, head_dim, device="cuda", dtype=dtype, generator=gen)
        k0 = torch.randn(q0.shape, device="cuda", dtype=dtype, generator=gen)
        v0 = torch.randn(q0.shape, device="cuda", dtype=dtype, generator=gen)
        qkv0 = torch.stack((q0, k0, v0), dim=2)
        qkv = qkv0.detach().requires_grad_()
        out = flash_attn_qkvpacked_func(
            qkv, dropout_p=0.0, causal=causal
        )
        grad_out = torch.randn(out.shape, device="cuda", dtype=dtype, generator=gen)
        (dqkv,) = torch.autograd.grad(out, (qkv,), grad_out)
        ref_out, ref_grads = _reference_grads(q0, k0, v0, grad_out, causal=causal)
        ref_grad = torch.stack(ref_grads, dim=2)
        tag = "dense-qkvpacked"

    assert torch.equal(qkv.detach(), qkv0)
    _assert_boundary_result(
        tag,
        out,
        tuple(dqkv[:, :, i] for i in range(3)),
        ref_out,
        tuple(ref_grad[:, :, i] for i in range(3)),
        dtype,
        head_dim,
        causal,
    )


# ---------------------------------------------------------------------------
# Size regression. Select with pytest -q tests/test_fa_size_gradient_regressions.py -k test_size_
# Each size is (B, Sq, Sk, Hq, Hkv, D). All calls use default softcap=0.
# ---------------------------------------------------------------------------
_SIZE_BATCH = (1, 2, 3, 4, 6, 7, 8, 16)
_SIZE_HEADS = ((1, 1), (2, 2), (4, 4), (8, 8), (8, 4), (8, 2), (8, 1), (16, 4))
_SIZE_SEQ = (17, 31, 32, 33, 63, 64, 65, 129)
_SIZE_ANCHORS = (16, 32, 40, 48, 56, 59, 64, 96, 111, 128, 192, 240, 256)
_SIZE_QK = (1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129,
            196, 255, 256, 257, 392)
_SIZE_RAGGED = (
    ((1, 17, 65), (1, 17, 65)),
    ((1, 31, 127), (7, 64, 129)),
    ((33, 65, 129), (31, 64, 127)),
    ((1, 63, 196), (129, 33, 392)),
)


def _size_cases():
    # Rotate independent lists so each D sees every short length, batch and
    # head pattern. Limit peak memory without constructing the full product.
    seen = set()

    def add(group, b, sq, sk, hq, hk, d):
        shape = (b, sq, sk, hq, hk, d)
        if shape not in seen:
            seen.add(shape)
            return [(group, shape)]
        return []

    for d in range(16, 257):
        for j, b in enumerate(_SIZE_BATCH):
            hq, hk = _SIZE_HEADS[(j + d) % 8]
            n = _SIZE_SEQ[(j + d // 8) % 8]
            yield from add("width", b, n, n, hq, hk, d)
    for i, sq in enumerate(_SIZE_QK):
        for j, sk in enumerate(_SIZE_QK):
            d = _SIZE_ANCHORS[(i * 3 + j) % len(_SIZE_ANCHORS)]
            hq, hk = ((4, 4), (4, 2), (4, 1))[(i + j) % 3]
            yield from add("cross", 2, sq, sk, hq, hk, d)
    for d in _SIZE_ANCHORS:
        yield from add("model", 6, 196, 392, 4, 4, d)
        for b in (32, 64, 128, 240, 384):
            yield from add("batch", b, 17, 33, 2, 2, d)
        for hq, hk in ((3, 3), (6, 2), (12, 4), (16, 16), (24, 8),
                       (32, 4), (32, 32), (64, 8)):
            yield from add("heads", 1, 63, 129, hq, hk, d)
        for n in (511, 512, 513, 1023, 1024, 1025):
            yield from add("medium", 1, n, n, 2, 2, d)
        for n in (8191, 8192, 8193):
            yield from add("longkv", 1, 17, n, 2, 2, d)
    for d in (48, 64, 128, 256):
        for n in (2047, 2048, 2049, 4095, 4096, 4097, 8191, 8192, 8193,
                  19417, 19418, 19419, 51200, 131072):
            yield from add("long", 1, n, n, 1, 1, d)
    for d in (48, 64, 128):
        for b, n in ((16, 8192), (64, 4096), (128, 2048), (240, 1024), (384, 1024)):
            yield from add("bigbatch", b, n, n, 1, 1, d)

    # Cross head grouping with batch and sequence tails without a full product.
    for d in (48, 64, 128, 192):
        for b, sq, sk, hq, hk in (
            (3, 113, 211, 6, 2), (2, 108, 256, 12, 4),
            (1, 211, 113, 6, 2), (1, 256, 108, 12, 4),
            (1, 31, 33, 24, 8), (1, 17, 65, 32, 4), (1, 7, 129, 64, 8),
            (32, 15, 17, 8, 1), (64, 7, 31, 4, 2), (128, 2, 33, 4, 1),
            (240, 1, 65, 2, 1), (384, 1, 17, 2, 1),
        ):
            yield from add("size_ext_more", b, sq, sk, hq, hk, d)

    # Short Q allows a full reference even with 128K keys.
    for d in (48, 128):
        for sk in (19417, 19418, 19419, 51200, 131072):
            yield from add("size_ext_more-longkv", 1, 7, sk, 2, 1, d)


def _size_params():
    for group, shape in _size_cases():
        b, sq, sk, hq, hk, d = shape
        label = f"{group}-b{b}-q{sq}-k{sk}-h{hq}x{hk}-d{d}"
        yield pytest.param(group, shape, id=label)


def _size_sample_reference(q, k, v, go, rows, causal):
    # Equal lengths and one head. With upstream gradients zero outside rows,
    # attention's query-row independence gives exact full dK/dV and selected
    # dQ. Keep original query positions in the causal mask.
    sq = q.size(1)
    qr = q.index_select(1, rows).float().requires_grad_()
    kr = k.float().requires_grad_()
    vr = v.float().requires_grad_()
    scores = (qr[:, :, 0] @ kr[:, :, 0].transpose(1, 2)) * (q.size(-1) ** -0.5)
    if causal:
        mask = torch.arange(sq, device=q.device)[None, :] > rows[:, None]
        scores = scores.masked_fill(mask, -math.inf)
    ref = (scores.softmax(-1) @ vr[:, :, 0]).unsqueeze(2)
    dq, dk, dv = torch.autograd.grad(ref, (qr, kr, vr), go.index_select(1, rows).float())
    return ref.detach(), torch.zeros_like(q, dtype=torch.float32).index_copy_(1, rows, dq), dk, dv


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("group,shape", list(_size_params()))
def test_size_dense(group, shape, causal, dtype):
    from flash_attn import flash_attn_func
    b, sq, sk, hq, hk, d = shape
    seed = 41000 + sum(x * m for x, m in zip(shape, (3, 5, 7, 11, 13, 17)))
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def rand(n, heads):
        return torch.randn(b, n, heads, d, device="cuda", dtype=dtype, generator=gen)

    base = rand(sq, hq), rand(sk, hk), rand(sk, hk)
    q, k, v = (x.clone().requires_grad_() for x in base)
    rows = None
    if group in ("long", "bigbatch"):
        assert sq == sk and hq == hk == 1
        indices = sorted({0, 1, 63, 64, 127, 128, 129, sq // 4, sq // 2 - 1,
                          sq // 2, sq // 2 + 1, 3 * sq // 4, sq - 2, sq - 1})
        rows = torch.tensor(indices, device="cuda", dtype=torch.long)
        go = torch.zeros_like(q).index_copy_(1, rows, rand(len(indices), hq))
    else:
        go = rand(sq, hq)
    out = flash_attn_func(q, k, v, causal=causal)
    assert out.shape == q.shape and out.dtype == dtype
    grads = torch.autograd.grad(out, (q, k, v), go)
    failures = []
    for name, x, orig in zip(("Q", "K", "V"), (q, k, v), base):
        if not torch.equal(x, orig):
            failures.append(name + "_mutated")
    if rows is None:
        ref, rg = _reference_grads(*base, go, causal=causal)
        refs = (ref, *rg)
        if causal and sq > sk:
            for name, x in (("out", out), ("dQ", grads[0])):
                if torch.count_nonzero(x[:, :sq - sk]):
                    failures.append(name + "_masked_rows_nonzero")
    else:
        if not bool(torch.isfinite(out).all()):
            failures.append("full_output_not_finite")
        refs = _size_sample_reference(*base, go, rows, causal)
        out = out.index_select(1, rows)
    errors = {}
    for name, got, expected in zip(("out", "dQ", "dK", "dV"), (out, *grads), refs):
        errors[name] = _check_pair(name, got, expected, failures, 5e-2, check_nonzero=name != "out")
    assert not failures, f"{group=} {shape=} {dtype=} {causal=} {seed=} {errors=} {failures=}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("head_dim", sorted(set(ALL_HEAD_DIMS) | {56}), ids=lambda d: f"d{d}")
@pytest.mark.parametrize("pattern", range(len(_SIZE_RAGGED)), ids=lambda i: f"ragged{i}")
def test_size_varlen(pattern, head_dim, causal, dtype):
    qs, ks = _SIZE_RAGGED[pattern]
    hk = (4, 2, 1, 4)[pattern]
    failures, errors = run_varlen_case(
        dtype, causal, head_dim, Hq=4, Hkv=hk, q_lengths=qs, k_lengths=ks,
        seed=51000 + pattern * 1000 + head_dim,
    )
    assert not failures, f"{qs=} {ks=} {head_dim=} {hk=} {causal=} {dtype=} {errors=} {failures=}"



@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("head_dim", [48, 64, 128, 192], ids=lambda d: f"d{d}")
@pytest.mark.parametrize("qs,ks,hq,hk", [
    pytest.param((15, 16, 17), (31, 32, 33), 6, 2, id="gqa-short"),
    pytest.param((63, 64, 65), (127, 128, 129), 8, 1, id="mqa-tile"),
    pytest.param((129, 128, 127), (63, 128, 129), 4, 4, id="mha-mixed"),
    pytest.param((1, 113, 108, 196), (513, 211, 256, 392), 4, 2, id="gqa-prefill"),
    pytest.param((1, 2, 7), (1023, 1024, 1025), 8, 2, id="gqa-decode"),
    pytest.param((1, 1, 1), (8191, 8192, 8193), 4, 1, id="mqa-longkv"),
])
def test_size_ext_more_varlen(qs, ks, hq, hk, head_dim, causal, dtype):
    failures, errors = run_varlen_case(
        dtype, causal, head_dim, Hq=hq, Hkv=hk, q_lengths=qs, k_lengths=ks,
        seed=61000 + sum(qs) + sum(ks) + head_dim,
    )
    assert not failures, f"{qs=} {ks=} {hq=} {hk=} {head_dim=} {causal=} {dtype=} {errors=} {failures=}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-s"]))
