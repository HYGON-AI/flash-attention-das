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
