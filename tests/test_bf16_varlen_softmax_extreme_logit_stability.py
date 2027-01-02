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

import pytest

TARGET_NAME = "bf16_varlen_softmax_extreme_logit_stability"

SEQ_LEN = 19_418
HEAD_DIM = 128
SAFE_KEY = 768
LARGE_KEY = 1_536

# pytest 默认参数；手工运行时可用命令行覆盖。
REPEATS = 3
PRIME_ELEMENTS = 1 << 20


def probe(label, key, device, torch, attention, seq_len=SEQ_LEN, head_dim=HEAD_DIM):
    q = torch.zeros((seq_len, 1, head_dim), device=device, dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    v = torch.ones_like(q)
    q[:, 0, 0] = 1
    k[0, 0, 0] = key
    cu = torch.tensor([0, seq_len], device=device, dtype=torch.int32)

    scale = 1 / math.sqrt(head_dim)
    output, lse, _ = attention(
        q, k, v, cu, cu, seq_len, seq_len,
        dropout_p=0.0, softmax_scale=scale, causal=False, return_attn_probs=True,
    )
    if output.shape != q.shape or lse.numel() < seq_len:
        raise RuntimeError(f"Unexpected output shapes: O={output.shape}, LSE={lse.shape}")

    # B=H=1. Ignore any implementation-specific padding after the valid queries.
    lse = lse.reshape(-1)[:seq_len]
    # The input is BF16.  Use the value actually stored in the tensor rather
    # than the pre-conversion Python integer.  Around the fixed-shift boundary
    # (about 88) values such as 994 round to 992 in BF16, and comparing against
    # the unrounded value would report a false LSE failure.
    actual_key = float(k[0, 0, 0].item())
    peak = actual_key * scale
    expected_lse = peak + math.log1p((seq_len - 1) * math.exp(-peak))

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


def probe_score_distribution(
    label, key_values, device, torch, attention, *, seq_len, head_dim
):
    """Probe several score distributions around the fixed-shift boundary.

    ``probe`` exercises one dominant key.  This variant keeps the same
    constant-value invariant while placing two or more representable BF16
    scores near the dominant key.  It catches threshold code that behaves
    correctly for a single peak but loses a neighbouring reduction term.
    """
    q = torch.zeros((seq_len, 1, head_dim), device=device, dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    v = torch.ones_like(q)
    q[:, 0, 0] = 1
    for position, key in enumerate(key_values):
        if position >= seq_len:
            raise ValueError("key_values cannot exceed seq_len")
        k[position, 0, 0] = key
    cu = torch.tensor([0, seq_len], device=device, dtype=torch.int32)
    scale = 1 / math.sqrt(head_dim)
    output, lse, _ = attention(
        q, k, v, cu, cu, seq_len, seq_len,
        dropout_p=0.0, softmax_scale=scale, causal=False, return_attn_probs=True,
    )
    lse = lse.reshape(-1)[:seq_len]
    actual_keys = [float(k[position, 0, 0].item()) for position in range(len(key_values))]
    expected_scores = torch.zeros(seq_len, device=device, dtype=torch.float32)
    expected_scores[:len(actual_keys)] = torch.tensor(
        actual_keys, device=device, dtype=torch.float32
    ) * scale
    expected_lse = torch.logsumexp(expected_scores, dim=0).item()
    output_error = (output.float() - 1.0).abs().amax().item()
    lse_error = (lse.float() - expected_lse).abs().amax().item()
    ok = (
        torch.isfinite(output).all().item()
        and torch.isfinite(lse).all().item()
        and output_error <= 2 ** -7
        and lse_error <= 0.1
    )
    print(
        f"{label:36} {'OK' if ok else 'BAD'} keys={actual_keys} "
        f"expected_lse={expected_lse:.5f} O max_error={output_error:.6g} "
        f"LSE max_error={lse_error:.6g}",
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



SIZE_SEQ_LENS = (
    1, 2, 7, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257,
    511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096, 4097,
    8191, 8192, 8193, 19417, 19418, 19419,
)
SIZE_HEAD_DIMS = (16, 32, 40, 48, 56, 59, 64, 72, 80, 96, 111, 112, 128, 160, 192, 224, 240, 256)
SIZE_SHORT_SEQ_LENS = (63, 64, 65, 127, 128, 129, 511, 512, 513, 1024)
SIZE_KEYS = (0, 1, 64, 384, 768, 1536, 3072)

# Scaled-logit offsets straddle the BF16 fixed-shift boundary.  The resulting
# keys are quantized by the input tensor before the expected LSE is computed.
FIXED_SHIFT_OFFSETS = (-2.0, 0.0, 2.0)
FIXED_SHIFT_DISTRIBUTIONS = {
    "single_peak": (0,),
    "two_peak": (0, -1),
    "tail": (0, -4, -8, -16),
}


@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("seq_len", [8191, 8192, 8193, 19418])
@pytest.mark.parametrize("peak", [87.5, 88.0, 88.5])
def test_bf16_varlen_softmax_fixed_shift_threshold(head_dim, seq_len, peak):
    """Check adjacent BF16 scores around the kernel's base-2 limit of 88."""
    torch, attention = _cuda_varlen()
    device = torch.device("cuda:0")
    # The kernel compares QK * softmax_scale * log2(e) to 88. With ln(2)
    # as the scale, each exactly representable key is its own base-2 score.
    scale = math.log(2.0)
    with torch.no_grad():
        q = torch.zeros((seq_len, 1, head_dim), device=device, dtype=torch.bfloat16)
        k = torch.zeros_like(q)
        v = torch.zeros_like(q)
        q[:, 0, 0] = 1
        k[0, 0, 0] = peak
        k[-1, 0, 0] = peak - 1
        v[0] = 1
        cu = torch.tensor([0, seq_len], device=device, dtype=torch.int32)
        output, lse, _ = attention(
            q, k, v, cu, cu, seq_len, seq_len,
            dropout_p=0.0, softmax_scale=scale, causal=False, return_attn_probs=True,
        )
        # The first and last keys compete across tiles. Only the first
        # contributes to O, so a missing peak changes both O and LSE.
        assert k[0, 0, 0].item() == peak
        mass = 1.0 + 0.5 + (seq_len - 2) * 2.0 ** (-peak)
        expected_lse = peak * scale + math.log(mass)
        assert output.shape == q.shape and lse.numel() >= seq_len
        assert (output.float() - 1.0 / mass).abs().amax().item() <= 2 ** -7
        assert (lse.reshape(-1)[:seq_len].float() - expected_lse).abs().amax().item() <= 0.1


@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("seq_len", [8192, 19418])
@pytest.mark.parametrize("distribution", tuple(FIXED_SHIFT_DISTRIBUTIONS))
@pytest.mark.parametrize("offset", FIXED_SHIFT_OFFSETS)
def test_bf16_varlen_softmax_fixed_shift_score_distributions(
    head_dim, seq_len, distribution, offset
):
    """Exercise multiple BF16 score distributions around scaled score 88."""
    torch, attention = _cuda_varlen()
    device = torch.device("cuda:0")
    base_key = int(round((88.0 + offset) * math.sqrt(head_dim)))
    key_values = [base_key + delta for delta in FIXED_SHIFT_DISTRIBUTIONS[distribution]]
    with torch.no_grad():
        assert probe_score_distribution(
            f"dist={distribution} d={head_dim} s={seq_len} off={offset:+g}",
            key_values,
            device,
            torch,
            attention,
            seq_len=seq_len,
            head_dim=head_dim,
        )


def _cuda_varlen():
    import torch
    import flash_attn

    if not torch.cuda.is_available():
        raise RuntimeError("A visible GPU with a compatible PyTorch and FlashAttention build is required")
    return torch, flash_attn.flash_attn_varlen_func


@pytest.mark.parametrize("seq_len", SIZE_SEQ_LENS)
def test_bf16_varlen_softmax_extreme_logit_seq_boundaries(seq_len):
    """Extreme-logit probe on every sequence-length boundary with a rotated head_dim."""
    head_dim = SIZE_HEAD_DIMS[SIZE_SEQ_LENS.index(seq_len) % len(SIZE_HEAD_DIMS)]
    torch, attention = _cuda_varlen()
    device = torch.device("cuda:0")
    with torch.no_grad():
        large_ok = probe(
            f"seq={seq_len} d={head_dim} large", LARGE_KEY, device, torch, attention,
            seq_len=seq_len, head_dim=head_dim,
        )
        safe_ok = probe(
            f"seq={seq_len} d={head_dim} safe", SAFE_KEY, device, torch, attention,
            seq_len=seq_len, head_dim=head_dim,
        )
    assert large_ok and safe_ok, f"seq_len={seq_len} head_dim={head_dim}"


@pytest.mark.parametrize("head_dim", SIZE_HEAD_DIMS)
def test_bf16_varlen_softmax_extreme_logit_head_dims(head_dim):
    """Extreme-logit probe across head dims, including non-aligned tails."""
    seq_len = SIZE_SHORT_SEQ_LENS[SIZE_HEAD_DIMS.index(head_dim) % len(SIZE_SHORT_SEQ_LENS)]
    torch, attention = _cuda_varlen()
    device = torch.device("cuda:0")
    with torch.no_grad():
        large_ok = probe(
            f"d={head_dim} seq={seq_len} large", LARGE_KEY, device, torch, attention,
            seq_len=seq_len, head_dim=head_dim,
        )
        safe_ok = probe(
            f"d={head_dim} seq={seq_len} safe", SAFE_KEY, device, torch, attention,
            seq_len=seq_len, head_dim=head_dim,
        )
    assert large_ok and safe_ok, f"head_dim={head_dim} seq_len={seq_len}"


@pytest.mark.parametrize("key", SIZE_KEYS)
def test_bf16_varlen_softmax_extreme_logit_key_scales(key):
    """Sweep the peak logit magnitude at the 19418-token reference shape."""
    torch, attention = _cuda_varlen()
    device = torch.device("cuda:0")
    with torch.no_grad():
        ok = probe(f"key={key}", key, device, torch, attention)
    assert ok, f"key={key}"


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
