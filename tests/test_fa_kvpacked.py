# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Check dense FlashAttention BF16 rounding."""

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
