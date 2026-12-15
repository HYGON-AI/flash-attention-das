# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""FlashAttention smoke test: forward and backward on three attention shapes.

Packaged as a standalone accuracy script (not pytest) so a broken wheel is
reported in seconds instead of after the full correctness suite.  Exactly one
``[PASS]``/``[FAIL]`` marker is printed per run: runner.py counts those markers
when it builds accuracy_summary.json from non-pytest accuracy logs.
"""

import math
import sys

import torch
from flash_attn import flash_attn_func


DEVICE = "cuda"
DTYPE = torch.bfloat16

# 参考实现走 float32、被测算子走 bfloat16，容差按绝对偏差给出。
OUTPUT_TOLERANCE = 0.08
GRAD_TOLERANCE = 0.15

CASES = (
    ("mha_noncausal", dict(sq=8, sk=8, hq=4, hkv=4, d=32)),
    ("gqa_causal", dict(sq=7, sk=11, hq=4, hkv=2, d=32, causal=True)),
    ("gqa_local", dict(sq=9, sk=13, hq=4, hkv=2, d=32, window=(3, 1))),
)


def reference(q, k, v, causal=False, window=None):
    """float32 参考实现，覆盖 GQA 与 causal/local 掩码。"""
    _, sq, hq, d = q.shape
    sk = k.shape[1]
    k = k.float().repeat_interleave(hq // k.shape[2], dim=2)
    v = v.float().repeat_interleave(hq // v.shape[2], dim=2)
    scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), k) / math.sqrt(d)
    qpos = torch.arange(sq, device=q.device)[:, None]
    kpos = torch.arange(sk, device=q.device)[None, :]
    mask = torch.zeros((sq, sk), dtype=torch.bool, device=q.device)
    if causal:
        mask |= kpos > qpos + sk - sq
    if window is not None:
        left, right = window
        center = qpos + sk - sq
        mask |= (kpos < center - left) | (kpos > center + right)
    scores = scores.masked_fill(mask[None, None], float("-inf"))
    return torch.einsum(
        "bhqk,bkhd->bqhd",
        torch.softmax(scores, dim=-1),
        v,
    )


def run_case(name, sq, sk, hq, hkv, d, causal=False, window=None):
    """比对 flash_attn_func 与参考实现的前向输出和输入梯度。"""
    torch.manual_seed(1234)
    q = torch.randn(2, sq, hq, d, device=DEVICE, dtype=DTYPE, requires_grad=True)
    k = torch.randn(2, sk, hkv, d, device=DEVICE, dtype=DTYPE, requires_grad=True)
    v = torch.randn(2, sk, hkv, d, device=DEVICE, dtype=DTYPE, requires_grad=True)

    out = flash_attn_func(
        q, k, v, 0.0,
        causal=causal,
        window_size=window or (-1, -1),
    )
    ref = reference(q, k, v, causal=causal, window=window).to(DTYPE)
    output_diff = (out.float() - ref.float()).abs().max().item()

    grad = torch.randn_like(out)
    grads = torch.autograd.grad((out.float() * grad.float()).sum(), (q, k, v))
    q2 = q.detach().float().requires_grad_(True)
    k2 = k.detach().float().requires_grad_(True)
    v2 = v.detach().float().requires_grad_(True)
    ref2 = reference(q2, k2, v2, causal=causal, window=window)
    ref_grads = torch.autograd.grad((ref2 * grad.float()).sum(), (q2, k2, v2))
    grad_diff = max(
        (a.float() - b).abs().max().item()
        for a, b in zip(grads, ref_grads)
    )

    print(
        f"{name}: output_max_diff={output_diff:.6g}, "
        f"grad_max_diff={grad_diff:.6g}",
        flush=True,
    )
    assert torch.isfinite(out).all(), f"{name}: 前向输出包含非有限值"
    assert output_diff < OUTPUT_TOLERANCE, (
        f"{name}: 前向偏差 {output_diff:.6g} >= {OUTPUT_TOLERANCE}"
    )
    assert grad_diff < GRAD_TOLERANCE, (
        f"{name}: 梯度偏差 {grad_diff:.6g} >= {GRAD_TOLERANCE}"
    )


def main():
    if not torch.cuda.is_available():
        print("[FAIL] flashattn_smoke: torch.cuda 不可用", flush=True)
        return 1
    print(
        f"[flashattn] smoke HCU={torch.cuda.get_device_name(0)} "
        f"共 {len(CASES)} 个测例",
        flush=True,
    )

    failed = []
    for name, kwargs in CASES:
        try:
            run_case(name, **kwargs)
        except Exception as exc:
            failed.append(name)
            print(f"[flashattn] smoke 测例失败 {name}: {type(exc).__name__}: {exc}",
                  flush=True)

    if failed:
        print(f"[FAIL] flashattn_smoke: {'、'.join(failed)}", flush=True)
        return 1
    print("[PASS] flashattn_smoke", flush=True)
    print("FLASHATTN_SMOKE_TEST_PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
