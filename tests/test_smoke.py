# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""FlashAttention smoke test: forward and backward on small attention shapes.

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
    ("mha_d40", dict(batch=1, sq=31, sk=33, hq=2, hkv=2, d=40)),
    ("mha_d48", dict(batch=6, sq=196, sk=392, hq=4, hkv=4, d=48)),
    ("gqa_causal_d48", dict(sq=113, sk=203, hq=8, hkv=2, d=48, causal=True)),
    ("gqa_local_d56", dict(sq=63, sk=65, hq=8, hkv=4, d=56, window=(3, 1))),
    ("mha_d64", dict(batch=3, sq=129, sk=129, hq=4, hkv=4, d=64)),
    ("gqa_causal_d96", dict(sq=128, sk=217, hq=8, hkv=1, d=96, causal=True)),
    ("mha_d128", dict(batch=1, sq=512, sk=256, hq=2, hkv=2, d=128)),
    ("gqa_causal_d192", dict(sq=17, sk=129, hq=4, hkv=2, d=192, causal=True)),
    ("mha_d256", dict(batch=1, sq=64, sk=64, hq=4, hkv=4, d=256)),
    ("mha_b64_d48", dict(batch=64, sq=17, sk=33, hq=2, hkv=2, d=48)),
    ("gqa_6x2_d48", dict(batch=1, sq=113, sk=211, hq=6, hkv=2, d=48, causal=True)),
    ("gqa_12x4_d80", dict(batch=1, sq=108, sk=256, hq=12, hkv=4, d=80)),
    ("mqa_longkv_d128", dict(batch=1, sq=7, sk=8193, hq=4, hkv=1, d=128, causal=True)),
    ("mha_reverse_d160", dict(batch=1, sq=257, sk=127, hq=3, hkv=3, d=160)),
    # Probe head padding and sequence tile tails with small forward/backward cases.
    ("mha_min_d16", dict(batch=1, sq=1, sk=17, hq=1, hkv=1, d=16)),
    ("mha_d47", dict(sq=31, sk=32, hq=2, hkv=2, d=47)),
    ("gqa_d49", dict(sq=32, sk=33, hq=4, hkv=2, d=49, causal=True)),
    ("mha_d59", dict(sq=63, sk=64, hq=4, hkv=4, d=59)),
    ("gqa_d63", dict(sq=64, sk=65, hq=8, hkv=2, d=63, causal=True)),
    ("mha_d65", dict(sq=65, sk=63, hq=2, hkv=2, d=65)),
    ("gqa_local_d111", dict(sq=127, sk=129, hq=4, hkv=2, d=111, window=(3, 1))),
    ("mha_d127", dict(batch=1, sq=128, sk=128, hq=4, hkv=4, d=127)),
    ("gqa_d129", dict(batch=1, sq=129, sk=255, hq=4, hkv=1, d=129, causal=True)),
    ("mha_d191", dict(batch=1, sq=255, sk=256, hq=2, hkv=2, d=191)),
    ("gqa_d193", dict(batch=1, sq=256, sk=257, hq=4, hkv=2, d=193, causal=True)),
    ("mha_d255", dict(batch=1, sq=257, sk=255, hq=2, hkv=2, d=255)),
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


def run_case(name, sq, sk, hq, hkv, d, causal=False, window=None, batch=2):
    """比对 flash_attn_func 与参考实现的前向输出和输入梯度。"""
    torch.manual_seed(1234)
    q = torch.randn(batch, sq, hq, d, device=DEVICE, dtype=DTYPE, requires_grad=True)
    k = torch.randn(batch, sk, hkv, d, device=DEVICE, dtype=DTYPE, requires_grad=True)
    v = torch.randn(batch, sk, hkv, d, device=DEVICE, dtype=DTYPE, requires_grad=True)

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
