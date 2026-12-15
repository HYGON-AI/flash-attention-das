# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Guard packed-KV BF16 forward and backward against Q/K scale drift."""

from itertools import accumulate
from typing import NamedTuple

import pytest
import torch


class Shape(NamedTuple):
    q_lengths: tuple
    kv_lengths: tuple
    q_heads: int
    kv_heads: int
    head_dim: int
    causal: bool


ORIGINAL = Shape((315,) * 8, (315,) * 8, 32, 4, 64, True)
SHAPE_SCALES = (
    # Unequal lengths and head sizes from test_flash_attn.py, grouped into ragged batches.
    ("ragged-mqa", Shape((113, 128), (203, 217), 8, 1, 128, True), (1, 3, 10), 201),
    ("ragged-mha-empty-rows", Shape((512, 113), (256, 203), 4, 4, 64, True), (1, 3, 10), 202),
    ("ragged-gqa-d256", Shape((1024, 97), (1024, 97), 8, 2, 256, False), (1, 3, 10), 203),
    # One sequence from the BF16 4096-token GQA benchmark.
    ("benchmark-gqa-4096", Shape((4096,), (4096,), 16, 2, 128, False), (1, 3), 204),
)
CASES = [
    pytest.param(ORIGINAL, scale, 100 + index, id=f"repro-8x315-scale{scale}")
    for index, scale in enumerate((1, 3, 10, 30, 100))
] + [
    pytest.param(shape, scale, seed, id=f"{name}-scale{scale}")
    for name, shape, scales, seed in SHAPE_SCALES
    for scale in scales
]


def _make_inputs(shape, scale, seed):
    generator = torch.Generator().manual_seed(seed)
    q_shape = (sum(shape.q_lengths), shape.q_heads, shape.head_dim)
    kv_shape = (sum(shape.kv_lengths), shape.kv_heads, shape.head_dim)
    q = torch.randn(q_shape, generator=generator) * scale
    k = torch.randn(kv_shape, generator=generator) * scale
    v = torch.randn(kv_shape, generator=generator)
    grad = torch.randn(q_shape, generator=generator) * 1e-3
    return q.bfloat16(), torch.stack((k, v), dim=1).bfloat16(), grad.bfloat16()


def _reference(shape, q, kv, grad):
    """Use the original CPU FP64 reference, with chunked GPU FP32 for the long case."""
    long_case = max(shape.q_lengths + shape.kv_lengths) > 1024
    precision = {"device": "cuda", "dtype": torch.float32} if long_case else {"dtype": torch.float64}
    groups = shape.q_heads // shape.kv_heads
    outputs, query_grads, kv_grads = [], [], []
    for q_seq, kv_seq, grad_seq in zip(
        q.split(shape.q_lengths), kv.split(shape.kv_lengths), grad.split(shape.q_lengths),
    ):
        q_seq = q_seq.to(**precision)
        kv_seq = kv_seq.to(**precision).requires_grad_(True)
        grad_seq = grad_seq.to(**precision)
        q_len, k_len = len(q_seq), len(kv_seq)
        keys = torch.arange(k_len, device=q_seq.device)
        dkv = torch.zeros_like(kv_seq)
        chunk_size = 128 if long_case else q_len
        for start in range(0, q_len, chunk_size):
            stop = min(start + chunk_size, q_len)
            query = q_seq[start:stop].detach().requires_grad_(True)
            k, v = (tensor.transpose(0, 1).repeat_interleave(groups, dim=0)
                    for tensor in kv_seq.unbind(dim=1))
            scores = (query.transpose(0, 1) @ k.transpose(-2, -1)) * shape.head_dim**-0.5
            if shape.causal:
                rows = torch.arange(start, stop, device=q_seq.device)
                visible = keys <= (rows + k_len - q_len)[:, None]
                scores = scores.masked_fill(~visible, float("-inf"))
                # A fully masked row has zero output and zero gradient in FlashAttention.
                scores = scores.masked_fill(~visible.any(dim=-1, keepdim=True), 0)
                probabilities = scores.softmax(dim=-1).masked_fill(~visible, 0)
            else:
                probabilities = scores.softmax(dim=-1)
            out = (probabilities @ v).transpose(0, 1)
            dq, chunk_dkv = torch.autograd.grad(out, (query, kv_seq), grad_seq[start:stop])
            outputs.append(out.detach().float().cpu())
            query_grads.append(dq.float().cpu())
            dkv.add_(chunk_dkv)
        kv_grads.append(dkv.float().cpu())
    return torch.cat(outputs), torch.cat(query_grads), torch.cat(kv_grads)


def _check(name, actual, expected):
    if actual.shape != expected.shape:
        return f"{name}: shape {actual.shape} != {expected.shape}"
    actual = actual.detach().float().cpu().flatten()
    expected = expected.flatten()
    if not (torch.isfinite(actual).all() and torch.isfinite(expected).all()):
        return f"{name}: non-finite actual or reference values"
    actual_norm = actual.norm().item()
    expected_norm = expected.norm().item()
    if name in ("dQ", "dK") and expected_norm <= 1e-4:
        # Near one-hot softmax, the relative error and cosine are ill-conditioned.
        metrics = f"{name}: ||actual||={actual_norm:.3e}, ||ref||={expected_norm:.3e} (absolute limit 1e-2)"
        print(metrics, flush=True)
        return metrics if actual_norm > 1e-2 else None
    if expected_norm == 0:
        return f"{name}: unexpectedly zero reference norm"
    rel_l2 = (actual - expected).norm().item() / expected_norm
    ratio = actual_norm / expected_norm
    cosine = torch.nn.functional.cosine_similarity(actual, expected, dim=0).item()
    metrics = f"{name}: rel_l2={rel_l2:.6f}, cosine={cosine:.6f}, norm_ratio={ratio:.6f}"
    print(metrics, flush=True)
    if name == "out":
        passed = rel_l2 <= 0.02
    else:
        passed = rel_l2 <= 0.08 and cosine >= 0.99 and 0.9 <= ratio <= 1.1
    return None if passed else metrics


@pytest.mark.parametrize("shape,scale,seed", CASES)
def test_flash_attn_varlen_kvpacked_bf16(shape, scale, seed):
    assert torch.cuda.is_available(), "FlashAttention BF16 regression requires an accelerator"
    from flash_attn.flash_attn_interface import flash_attn_varlen_kvpacked_func

    q, kv, grad = _make_inputs(shape, scale, seed)
    q_device = q.cuda().requires_grad_(True)
    kv_device = kv.cuda().requires_grad_(True)
    cu_q = torch.tensor([0, *accumulate(shape.q_lengths)], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, *accumulate(shape.kv_lengths)], device="cuda", dtype=torch.int32)
    out = flash_attn_varlen_kvpacked_func(
        q_device, kv_device, cu_q, cu_k, max(shape.q_lengths), max(shape.kv_lengths),
        dropout_p=0.0, causal=shape.causal,
    )
    dq, dkv = torch.autograd.grad(out, (q_device, kv_device), grad.cuda())
    ref_out, ref_dq, ref_dkv = _reference(shape, q, kv, grad)
    failures = []
    for name, actual, expected in (
        ("out", out, ref_out), ("dQ", dq, ref_dq),
        ("dK", dkv[:, 0], ref_dkv[:, 0]), ("dV", dkv[:, 1], ref_dkv[:, 1]),
    ):
        error = _check(name, actual, expected)
        if error:
            failures.append(error)
    assert not failures, "\n".join(failures)
