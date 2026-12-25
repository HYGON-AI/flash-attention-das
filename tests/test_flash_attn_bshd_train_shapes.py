# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Pytest unit tests for newly added training-side FlashAttention (bshd mha_fwd/bwd) shapes.

Shapes collected via FLASH_ATTENTION_PRINT_PARAM=1 from:
  - dreamzero_fa_size.txt (8 shapes)
  - fa_shapes_dedup.txt   (4 shapes)

Usage:
    pytest -v -s optest/flashattn/accuracy/test_flash_attn_bshd_train_shapes.py
    pytest -v -s optest/flashattn/accuracy/test_flash_attn_bshd_train_shapes.py -k dreamzero
    pytest -v -s optest/flashattn/accuracy/test_flash_attn_bshd_train_shapes.py -k dedup
"""

import math
import pytest
import torch


# All 12 shapes use layout=bshd (is_bhsd=0), dropout_p=0.0, causal=False,
# window_size=(-1, -1), softcap=0.0, return_attn_probs=False,
# and default softmax_scale = 1 / sqrt(headdim).
TRAIN_SHAPES = [
    # --- From dreamzero_fa_size.txt (8 shapes) ---
    pytest.param(1, 50, 24, 128, id="dreamzero_b1_s50_h24_d128"),
    pytest.param(1, 100, 24, 128, id="dreamzero_b1_s100_h24_d128"),
    pytest.param(1, 124, 24, 128, id="dreamzero_b1_s124_h24_d128"),
    pytest.param(1, 257, 16, 80, id="dreamzero_b1_s257_h16_d80"),
    pytest.param(1, 550, 24, 128, id="dreamzero_b1_s550_h24_d128"),
    pytest.param(1, 1000, 24, 128, id="dreamzero_b1_s1000_h24_d128"),
    pytest.param(2, 1, 24, 128, id="dreamzero_b2_s1_h24_d128"),
    pytest.param(4, 1, 24, 128, id="dreamzero_b4_s1_h24_d128"),
    # --- From fa_shapes_dedup.txt (4 shapes) ---
    pytest.param(384, 64, 16, 80, id="dedup_b384_s64_h16_d80"),
    pytest.param(96, 513, 16, 64, id="dedup_b96_s513_h16_d64"),
    pytest.param(96, 257, 12, 64, id="dedup_b96_s257_h12_d64"),
    pytest.param(96, 256, 16, 80, id="dedup_b96_s256_h16_d80"),
]


def attention_ref_bshd(q, k, v, softmax_scale, upcast=True, reorder_ops=False):
    """Reference PyTorch attention for bshd inputs (non-causal, no dropout)."""
    dtype_og = q.dtype
    if upcast:
        q, k, v = q.float(), k.float(), v.float()

    # (b, s, h, d) -> (b, h, s, d)
    q_t = q.transpose(1, 2)
    k_t = k.transpose(1, 2)
    v_t = v.transpose(1, 2)

    if not reorder_ops:
        scores = torch.matmul(q_t, k_t.transpose(-2, -1)) * softmax_scale
    else:
        scores = torch.matmul(q_t * softmax_scale, k_t.transpose(-2, -1))

    attn = torch.softmax(scores, dim=-1, dtype=torch.float32).to(dtype=v_t.dtype)
    out = torch.matmul(attn, v_t).transpose(1, 2)
    return out.to(dtype=dtype_og)


def _compute_ref_fwd_bwd(q, k, v, grad_out, softmax_scale, upcast=True, reorder_ops=False):
    """Run reference forward + backward on detached clones to limit peak VRAM."""
    q_c = q.detach().clone().requires_grad_(True)
    k_c = k.detach().clone().requires_grad_(True)
    v_c = v.detach().clone().requires_grad_(True)
    out = attention_ref_bshd(
        q_c, k_c, v_c, softmax_scale=softmax_scale, upcast=upcast, reorder_ops=reorder_ops
    )
    dq, dk, dv = torch.autograd.grad(out, (q_c, k_c, v_c), grad_out)
    return out.detach(), dq.detach(), dk.detach(), dv.detach()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("batch_size,seqlen,nheads,headdim", TRAIN_SHAPES)
def test_flash_attn_train_shapes_fwd_bwd(batch_size, seqlen, nheads, headdim, dtype):
    assert torch.cuda.is_available(), "FlashAttention training shape test requires an accelerator"
    from flash_attn import flash_attn_func

    device = "cuda"
    torch.manual_seed(0)
    softmax_scale = 1.0 / math.sqrt(headdim)

    q = torch.randn(
        batch_size, seqlen, nheads, headdim, device=device, dtype=dtype, requires_grad=True
    )
    k = torch.randn(
        batch_size, seqlen, nheads, headdim, device=device, dtype=dtype, requires_grad=True
    )
    v = torch.randn(
        batch_size, seqlen, nheads, headdim, device=device, dtype=dtype, requires_grad=True
    )

    out = flash_attn_func(
        q,
        k,
        v,
        dropout_p=0.0,
        softmax_scale=softmax_scale,
        causal=False,
        window_size=(-1, -1),
        softcap=0.0,
        deterministic=False,
        return_attn_probs=False,
        bhsd=False,
    )

    assert out.shape == q.shape
    assert out.dtype == dtype
    assert torch.isfinite(out).all(), "FlashAttention forward output contains NaN/Inf"

    grad_out = torch.randn_like(out)
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), grad_out)

    assert torch.isfinite(dq).all(), "FlashAttention dQ contains NaN/Inf"
    assert torch.isfinite(dk).all(), "FlashAttention dK contains NaN/Inf"
    assert torch.isfinite(dv).all(), "FlashAttention dV contains NaN/Inf"

    # Compute fp32 reference and low-precision PyTorch baseline sequentially
    # to avoid holding multiple (b, h, s, s) autograd graphs in memory at once.
    out_ref, dq_ref, dk_ref, dv_ref = _compute_ref_fwd_bwd(
        q, k, v, grad_out, softmax_scale=softmax_scale, upcast=True, reorder_ops=False
    )
    out_pt, dq_pt, dk_pt, dv_pt = _compute_ref_fwd_bwd(
        q, k, v, grad_out, softmax_scale=softmax_scale, upcast=False, reorder_ops=True
    )

    out_diff = (out - out_ref).abs().max().item()
    out_pt_diff = (out_pt - out_ref).abs().max().item()
    dq_diff = (dq - dq_ref).abs().max().item()
    dq_pt_diff = (dq_pt - dq_ref).abs().max().item()
    dk_diff = (dk - dk_ref).abs().max().item()
    dk_pt_diff = (dk_pt - dk_ref).abs().max().item()
    dv_diff = (dv - dv_ref).abs().max().item()
    dv_pt_diff = (dv_pt - dv_ref).abs().max().item()

    print(
        f"\n[b={batch_size}, s={seqlen}, h={nheads}, d={headdim}, dtype={dtype}] "
        f"out_diff={out_diff:.6f} (pt={out_pt_diff:.6f}), "
        f"dq_diff={dq_diff:.6f} (pt={dq_pt_diff:.6f}), "
        f"dk_diff={dk_diff:.6f} (pt={dk_pt_diff:.6f}), "
        f"dv_diff={dv_diff:.6f} (pt={dv_pt_diff:.6f})"
    )

    # Tolerance thresholds consistent with tests/test_flash_attn.py
    assert out_diff <= 2 * out_pt_diff + 0.05, (
        f"Output max diff {out_diff} exceeds threshold {2 * out_pt_diff + 0.05}"
    )
    assert dq_diff <= 3 * dq_pt_diff + 0.1, (
        f"dQ max diff {dq_diff} exceeds threshold {3 * dq_pt_diff + 0.1}"
    )
    assert dk_diff <= 3 * dk_pt_diff + 0.1, (
        f"dK max diff {dk_diff} exceeds threshold {3 * dk_pt_diff + 0.1}"
    )
    assert dv_diff <= 3 * dv_pt_diff + 0.1, (
        f"dV max diff {dv_diff} exceeds threshold {3 * dv_pt_diff + 0.1}"
    )

# ============================================================================
# Expanded parameter-matrix tests
# Matrix focus: head_dim boundaries, seqlen boundaries, GQA/MQA, causal,
#               bshd/bhsd parity, deterministic repeat, interface errors.
# ============================================================================

_EXP_TRAIN_HEADDIMS = [
    40, 48, 56, 59, 64, 65, 67, 72, 80, 96, 97,
    128, 160, 192, 200, 224, 225, 256,
]
_EXP_TRAIN_HEADDIMS_FP16 = [40, 59, 72, 80, 96, 97, 128, 192, 256]


def _exp_attention_ref_bshd(q, k, v, softmax_scale, causal=False, upcast=True, reorder_ops=False):
    """Reference bshd attention supporting GQA/MQA and causal lower-right mask."""
    dtype_og = q.dtype
    if upcast:
        q, k, v = q.float(), k.float(), v.float()
    b, sq, hq, d = q.shape
    sk, hkv = k.shape[1], k.shape[2]
    if hkv != hq:
        rep = hq // hkv
        k = k.repeat_interleave(rep, dim=2)
        v = v.repeat_interleave(rep, dim=2)
    q_t = q.transpose(1, 2)
    k_t = k.transpose(1, 2)
    v_t = v.transpose(1, 2)
    if not reorder_ops:
        scores = torch.matmul(q_t, k_t.transpose(-2, -1)) * softmax_scale
    else:
        scores = torch.matmul(q_t * softmax_scale, k_t.transpose(-2, -1))
    attn = None
    if causal:
        mask = torch.ones(sq, sk, dtype=torch.bool, device=q.device).tril(diagonal=sk - sq)
        scores = scores.masked_fill(~mask, float("-inf"))
    attn = torch.softmax(scores, dim=-1, dtype=torch.float32)
    if causal and sq > sk:
        # Rows entirely above the diagonal are all-masked; FA documents zero output.
        empty_rows = ~torch.ones(sq, sk, dtype=torch.bool, device=q.device).tril(
            diagonal=sk - sq
        ).any(dim=-1)
        attn = attn.masked_fill(empty_rows.view(1, 1, sq, 1), 0.0)
    attn = attn.to(dtype=v_t.dtype)
    out = torch.matmul(attn, v_t).transpose(1, 2)
    return out.to(dtype=dtype_og)


def _exp_ref_fwd_bwd_bshd(q, k, v, grad_out, softmax_scale, causal, upcast, reorder_ops):
    q_c = q.detach().clone().requires_grad_(True)
    k_c = k.detach().clone().requires_grad_(True)
    v_c = v.detach().clone().requires_grad_(True)
    out = _exp_attention_ref_bshd(
        q_c, k_c, v_c, softmax_scale=softmax_scale, causal=causal,
        upcast=upcast, reorder_ops=reorder_ops,
    )
    dq, dk, dv = torch.autograd.grad(out, (q_c, k_c, v_c), grad_out)
    return out.detach(), dq.detach(), dk.detach(), dv.detach()


def _exp_check_train(b, sq, sk, hq, hkv, d, causal, dtype, seed=0, check_bwd=True):
    assert torch.cuda.is_available(), "accelerator required"
    from flash_attn import flash_attn_func

    device = "cuda"
    torch.manual_seed(seed)
    scale = 1.0 / math.sqrt(d)
    q0 = torch.randn(b, sq, hq, d, device=device, dtype=dtype)
    k0 = torch.randn(b, sk, hkv, d, device=device, dtype=dtype)
    v0 = torch.randn(b, sk, hkv, d, device=device, dtype=dtype)
    q = q0.clone().requires_grad_(True)
    k = k0.clone().requires_grad_(True)
    v = v0.clone().requires_grad_(True)

    out = flash_attn_func(
        q, k, v, dropout_p=0.0, softmax_scale=scale, causal=causal,
        window_size=(-1, -1), softcap=0.0, deterministic=False,
        return_attn_probs=False, bhsd=False,
    )
    assert out.shape == q0.shape
    assert out.dtype == dtype
    assert torch.isfinite(out).all(), (
        f"forward non-finite: b={b} sq={sq} sk={sk} hq={hq} hkv={hkv} d={d} causal={causal}"
    )

    if check_bwd:
        grad_out = torch.randn_like(out)
        dq, dk, dv = torch.autograd.grad(out, (q, k, v), grad_out)
        for name, g in (("dQ", dq), ("dK", dk), ("dV", dv)):
            assert torch.isfinite(g).all(), f"{name} non-finite: d={d} causal={causal} dtype={dtype}"
        out_ref, dq_ref, dk_ref, dv_ref = _exp_ref_fwd_bwd_bshd(
            q0, k0, v0, grad_out, scale, causal, True, False
        )
        out_pt, dq_pt, dk_pt, dv_pt = _exp_ref_fwd_bwd_bshd(
            q0, k0, v0, grad_out, scale, causal, False, True
        )
        out_diff = (out - out_ref).abs().max().item()
        out_pt_diff = (out_pt - out_ref).abs().max().item()
        dq_diff = (dq - dq_ref).abs().max().item()
        dq_pt_diff = (dq_pt - dq_ref).abs().max().item()
        dk_diff = (dk - dk_ref).abs().max().item()
        dk_pt_diff = (dk_pt - dk_ref).abs().max().item()
        dv_diff = (dv - dv_ref).abs().max().item()
        dv_pt_diff = (dv_pt - dv_ref).abs().max().item()
        assert out_diff <= 2 * out_pt_diff + 0.05, (
            f"out_diff={out_diff} threshold={2 * out_pt_diff + 0.05} d={d} sq={sq} sk={sk} causal={causal}"
        )
        for name, diff, pt_diff in (
            ("dQ", dq_diff, dq_pt_diff), ("dK", dk_diff, dk_pt_diff), ("dV", dv_diff, dv_pt_diff)
        ):
            assert diff <= 3 * pt_diff + 0.1, (
                f"{name}_diff={diff} threshold={3 * pt_diff + 0.1} d={d} sq={sq} sk={sk} "
                f"causal={causal} dtype={dtype}"
            )
    else:
        out_ref = _exp_attention_ref_bshd(q0, k0, v0, scale, causal=causal, upcast=True)
        out_pt = _exp_attention_ref_bshd(
            q0, k0, v0, scale, causal=causal, upcast=False, reorder_ops=True
        )
        out_diff = (out - out_ref).abs().max().item()
        out_pt_diff = (out_pt - out_ref).abs().max().item()
        assert out_diff <= 2 * out_pt_diff + 0.05, (
            f"out_diff={out_diff} threshold={2 * out_pt_diff + 0.05} d={d} causal={causal}"
        )


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("headdim", _EXP_TRAIN_HEADDIMS)
def test_exp_train_head_dim_matrix_bf16(headdim, causal):
    _exp_check_train(
        b=1, sq=64, sk=64, hq=4, hkv=4, d=headdim, causal=causal,
        dtype=torch.bfloat16, seed=1000 + headdim + int(causal), check_bwd=True,
    )


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("headdim", _EXP_TRAIN_HEADDIMS_FP16)
def test_exp_train_head_dim_matrix_fp16(headdim, causal):
    _exp_check_train(
        b=1, sq=64, sk=64, hq=4, hkv=4, d=headdim, causal=causal,
        dtype=torch.float16, seed=2000 + headdim + int(causal), check_bwd=True,
    )


@pytest.mark.parametrize(
    "hq,hkv,sq,sk,causal,d",
    [
        # Non-causal seqlen boundaries (sq == sk)
        (8, 2, 1, 1, False, 64),
        (8, 2, 31, 31, False, 64),
        (8, 2, 32, 32, False, 64),
        (8, 2, 33, 33, False, 64),
        (8, 2, 63, 63, False, 64),
        (8, 2, 64, 64, False, 64),
        (8, 2, 65, 65, False, 64),
        (8, 2, 127, 127, False, 64),
        (8, 2, 128, 128, False, 64),
        (8, 2, 129, 129, False, 64),
        # Causal with lower-right mask, sq <= sk so no fully-masked rows
        (8, 2, 1, 32, True, 64),
        (8, 2, 31, 31, True, 64),
        (8, 2, 32, 32, True, 64),
        (8, 2, 63, 65, True, 64),
        (8, 2, 64, 64, True, 64),
        (8, 2, 127, 129, True, 64),
        (8, 2, 128, 128, True, 64),
        (8, 2, 129, 129, True, 64),
        # MQA / GQA with non-square shapes
        (8, 1, 7, 13, True, 80),
        (8, 1, 33, 33, True, 80),
        (8, 1, 64, 129, True, 80),
        (8, 2, 65, 33, False, 80),
    ],
)
def test_exp_train_gqa_seqlen_boundaries(hq, hkv, sq, sk, causal, d):
    _exp_check_train(
        b=1, sq=sq, sk=sk, hq=hq, hkv=hkv, d=d, causal=causal,
        dtype=torch.bfloat16, seed=3000 + hq * 7 + hkv * 5 + sq * 3 + sk + d,
        check_bwd=True,
    )


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("headdim", [64, 80, 96, 192, 256])
def test_exp_train_bshd_bhsd_parity(headdim, causal):
    from flash_attn import flash_attn_func

    torch.manual_seed(4000 + headdim + int(causal))
    q = torch.randn(1, 64, 4, headdim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    out_bshd = flash_attn_func(q, k, v, causal=causal)
    out_bhsd = flash_attn_func(
        q.transpose(1, 2).contiguous(),
        k.transpose(1, 2).contiguous(),
        v.transpose(1, 2).contiguous(),
        causal=causal,
        bhsd=True,
    ).transpose(1, 2)
    assert torch.equal(out_bshd, out_bhsd), (
        f"bshd vs bhsd mismatch d={headdim} causal={causal}: "
        f"maxdiff={(out_bshd.float() - out_bhsd.float()).abs().max().item()}"
    )


@pytest.mark.parametrize("headdim", [80, 96, 128, 192, 256])
def test_exp_train_deterministic_repeat(headdim):
    from flash_attn import flash_attn_func

    torch.manual_seed(5000 + headdim)
    q0 = torch.randn(1, 65, 4, headdim, device="cuda", dtype=torch.bfloat16)
    k0 = torch.randn_like(q0)
    v0 = torch.randn_like(q0)
    grad_out = torch.randn_like(q0)
    outs, grads = [], []
    for _ in range(2):
        q = q0.clone().requires_grad_(True)
        k = k0.clone().requires_grad_(True)
        v = v0.clone().requires_grad_(True)
        out = flash_attn_func(q, k, v, causal=True, deterministic=True)
        dq, dk, dv = torch.autograd.grad(out, (q, k, v), grad_out)
        outs.append(out.detach())
        grads.append((dq.detach(), dk.detach(), dv.detach()))
    assert torch.equal(outs[0], outs[1]), f"fwd deterministic mismatch d={headdim}"
    assert all(torch.equal(a, b) for a, b in zip(grads[0], grads[1])), (
        f"bwd deterministic mismatch d={headdim}"
    )


def test_exp_train_fp32_input_contract():
    """Documented contract: q/k/v dtype must be fp16 or bf16.

    Known defect: fp32 inputs are accepted and return an fp32 tensor containing
    NaN (with run-to-run varying values) instead of raising.
    """
    from flash_attn import flash_attn_func

    torch.manual_seed(6000)
    q = torch.randn(1, 32, 4, 64, device="cuda", dtype=torch.float32)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    try:
        out = flash_attn_func(q, k, v, causal=False)
    except (RuntimeError, ValueError, AssertionError):
        return
    out_f = out.float()
    nans = int(torch.isnan(out_f).sum().item())
    assert out.dtype == torch.float32 and torch.isfinite(out_f).all(), (
        f"fp32 input is documented unsupported, but flash_attn_func returned "
        f"dtype={out.dtype} with nan={nans}/{out.numel()} instead of raising"
    )
    out_ref = _exp_attention_ref_bshd(q, k, v, 1.0 / math.sqrt(64), causal=False, upcast=True)
    assert (out - out_ref).abs().max().item() <= 2e-2


def test_exp_train_interface_errors():
    from flash_attn import flash_attn_func

    torch.manual_seed(6100)
    q = torch.randn(1, 32, 4, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    with pytest.raises(RuntimeError, match="query and key must have the same dtype"):
        flash_attn_func(q, k.half(), v)
    with pytest.raises(RuntimeError, match="Number of heads in key/value must divide"):
        flash_attn_func(
            torch.randn(1, 32, 6, 64, device="cuda", dtype=torch.bfloat16),
            torch.randn(1, 32, 4, 64, device="cuda", dtype=torch.bfloat16),
            torch.randn(1, 32, 4, 64, device="cuda", dtype=torch.bfloat16),
        )
    with pytest.raises(IndexError, match="Dimension out of range"):
        flash_attn_func(q[0], k[0], v[0])
    with pytest.raises(RuntimeError, match=r"k must have shape"):
        flash_attn_func(q, torch.randn(1, 32, 4, 48, device="cuda", dtype=torch.bfloat16), v)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-s"]))
