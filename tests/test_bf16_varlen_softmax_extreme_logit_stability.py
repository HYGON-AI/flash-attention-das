# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Pytest guard for BF16 varlen softmax overflow at extreme logits.

One key produces an extreme logit while every other score is 0, so the
expected LSE is ``peak + log1p((seq - 1) * exp(-peak))`` and the output must
stay finite and converge to V.  The probe is repeated after an unrelated
``nonzero`` allocation because the failure it catches depends on GPU
memory/allocator state; the cold run is the reference.

optest runs this file as a pytest target of the FlashAttention accuracy pool
(``BF16_REGRESSION_TESTS``); every target already runs in a fresh Python
process, so each run starts from a clean allocator state.  No model,
weights, or tensor dump are needed.

The same probes can be run directly for a manual check::

    python test_bf16_varlen_softmax_extreme_logit_stability.py --repeats 3
"""

import argparse
import math
import sys
import traceback
from importlib.metadata import PackageNotFoundError, version

TARGET_NAME = "bf16_varlen_softmax_extreme_logit_stability"

SEQ_LEN = 19_418
HEAD_DIM = 128
SAFE_KEY = 768
LARGE_KEY = 1_536

# pytest 默认参数；手工运行时可用命令行覆盖。
REPEATS = 3
PRIME_ELEMENTS = 1 << 20


def probe(label, key, device, torch, attention):
    q = torch.zeros((SEQ_LEN, 1, HEAD_DIM), device=device, dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    v = torch.ones_like(q)
    q[:, 0, 0] = 1
    k[0, 0, 0] = key
    cu = torch.tensor([0, SEQ_LEN], device=device, dtype=torch.int32)

    scale = 1 / math.sqrt(HEAD_DIM)
    output, lse, _ = attention(
        q, k, v, cu, cu, SEQ_LEN, SEQ_LEN,
        dropout_p=0.0, softmax_scale=scale, causal=False, return_attn_probs=True,
    )
    if output.shape != q.shape or lse.numel() < SEQ_LEN:
        raise RuntimeError(f"Unexpected output shapes: O={output.shape}, LSE={lse.shape}")

    # B=H=1. Ignore any implementation-specific padding after the valid queries.
    lse = lse.reshape(-1)[:SEQ_LEN]
    peak = key * scale
    expected_lse = peak + math.log1p((SEQ_LEN - 1) * math.exp(-peak))

    o_nan = output.isnan().sum().item()
    o_inf = output.isinf().sum().item()
    lse_nan = lse.isnan().sum().item()
    lse_inf = lse.isinf().sum().item()
    output_error = (output.float() - 1.0).abs().amax().item()
    lse_error = (lse.float() - expected_lse).abs().amax().item()

    ok = (
        not (o_nan or o_inf or lse_nan or lse_inf)
        and output_error <= 2 ** -7
        and lse_error <= 0.1
    )
    print(
        f"{label:24} {'OK' if ok else 'BAD'} expected_lse={expected_lse:.5f} "
        f"O NaN={o_nan} Inf={o_inf} max_error={output_error:.6g} | "
        f"LSE NaN={lse_nan} Inf={lse_inf} max_error={lse_error:.6g}",
        flush=True,
    )
    return ok


def _run_probes(repeats, prime_elements):
    """Return ``(cold_ok, large_ok, safe_ok)`` for the full probe sequence."""
    import torch
    import flash_attn
    import flash_attn_2_cuda

    if not torch.cuda.is_available():
        raise RuntimeError("A visible GPU with a compatible PyTorch and FlashAttention build is required")
    device = torch.device("cuda:0")
    try:
        build = version("flash-attn")
    except PackageNotFoundError:
        build = getattr(flash_attn, "__version__", "unknown")
    print(f"flash-attn={build} torch={torch.__version__} device={torch.cuda.get_device_name(device)}")
    print(f"package={flash_attn.__file__}")
    print(f"extension={flash_attn_2_cuda.__file__}")
    print(f"shape=({SEQ_LEN}, 1, {HEAD_DIM}) dtype=bf16 prime_elements={prime_elements}")

    with torch.no_grad():
        cold_ok = probe("cold large logit", LARGE_KEY, device, torch, flash_attn.flash_attn_varlen_func)
        large_ok = []
        safe_ok = []
        for trial in range(1, repeats + 1):
            # This independent mask has no storage or data dependency on Q, K, or V.
            mask = torch.ones(prime_elements, device=device, dtype=torch.bool)
            indices = mask.nonzero()
            torch.cuda.synchronize(device)
            del indices, mask
            large_ok.append(
                probe(f"after nonzero #{trial} large", LARGE_KEY, device, torch, flash_attn.flash_attn_varlen_func)
            )
            safe_ok.append(
                probe(f"after nonzero #{trial} safe", SAFE_KEY, device, torch, flash_attn.flash_attn_varlen_func)
            )
    return cold_ok, large_ok, safe_ok


def test_bf16_varlen_softmax_extreme_logit_stability():
    cold_ok, large_ok, safe_ok = _run_probes(REPEATS, PRIME_ELEMENTS)
    failed = []
    if not cold_ok:
        failed.append("cold large logit")
    failed.extend(f"after nonzero #{index + 1} large" for index, ok in enumerate(large_ok) if not ok)
    failed.extend(f"after nonzero #{index + 1} safe" for index, ok in enumerate(safe_ok) if not ok)
    assert not failed, (
        f"{TARGET_NAME}: {len(failed)} probe(s) failed: " + ", ".join(failed)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=REPEATS,
                        help=f"post-nonzero trials (default: {REPEATS})")
    parser.add_argument("--prime-elements", type=int, default=PRIME_ELEMENTS,
                        help=f"elements in the independent Boolean mask (default: {PRIME_ELEMENTS})")
    args = parser.parse_args()
    if args.repeats < 1 or args.prime_elements < 1:
        parser.error("--repeats and --prime-elements must be positive")

    try:
        cold_ok, large_ok, safe_ok = _run_probes(args.repeats, args.prime_elements)
    except Exception:
        traceback.print_exc()
        print(f"[FAIL] {TARGET_NAME}: test did not complete", file=sys.stderr, flush=True)
        return 2

    if not cold_ok:
        print(f"[FAIL] {TARGET_NAME}: cold reference check failed", flush=True)
        return 1
    if not all(large_ok) or not all(safe_ok):
        print(f"[FAIL] {TARGET_NAME}: post-nonzero reference failures "
              f"large={large_ok.count(False)}/{args.repeats} "
              f"safe={safe_ok.count(False)}/{args.repeats}", flush=True)
        return 1
    print(f"[PASS] {TARGET_NAME}: all tested outputs and LSEs matched the reference", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
