# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Check BF16 SDPA output and gradients for Qwen3-VL-style Q/K/V strides."""

from typing import NamedTuple

import pytest
import torch
import torch.nn.functional as F


QUERY_CHUNK = 128
MAX_REL_L2 = 0.08
OUTPUT_REL_L2 = 0.02
MIN_COSINE = 0.99


class Case(NamedTuple):
    name: str
    batch: int
    heads: int
    q_len: int
    kv_len: int
    head_dim: int
    mask: str  # "none" | "causal" | "padding"
    qk_scale: float
    layouts: tuple


BASE_CASES = (
    Case(
        "self_attention",
        2, 4, 257, 257, 64, "none", 1.0,
        ("contiguous", "transposed", "packed_qkv", "mixed"),
    ),
    Case(
        "causal_attention",
        1, 8, 513, 513, 128, "causal", 3.0,
        ("contiguous", "transposed", "packed_qkv"),
    ),
    Case(
        "masked_cross_attention",
        2, 4, 113, 203, 64, "padding", 1.0,
        ("contiguous", "offset", "mixed"),
    ),
    # Compare the same layouts on both sides of the FlashAttention 1024-token boundary.
    *(
        Case(
            f"tile_boundary_{length}",
            1, 8, length, length, 128, "none", 1.0,
            ("transposed", "packed_qkv"),
        )
        for length in (1024, 1025)
    ),
    Case(
        "qwen3vl_vision_long",
        1, 16, 12288, 12288, 64, "none", 1.0,
        ("contiguous", "vision_qk_projected_v"),
    ),
)

SIZE_HEAD_DIMS = (
    16, 32, 40, 48, 56, 59, 64, 72, 80, 96, 111, 112, 120, 128, 160, 192,
    224, 232, 239, 240, 248, 256,
)
SIZE_SEQ_LENS = (
    17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 196, 255, 256, 257, 392,
    511, 512, 513,
)
SIZE_BATCHES = (1, 2, 3, 4, 6, 7, 8)
# heads > 1 keeps transposed/mixed strides non-contiguous.
SIZE_HEADS = (2, 4, 8, 16)
SIZE_MASKS = ("none", "causal", "padding")
SIZE_LAYOUTS = ("contiguous", "transposed", "packed_qkv", "mixed", "offset")
# packed_qkv stacks Q/K/V, so it needs equal query and key lengths.
SIZE_CROSS_LAYOUTS = ("contiguous", "transposed", "mixed", "offset")
SIZE_QK_PAIRS = (
    (1, 239), (3, 799), (113, 203), (128, 217), (113, 211), (108, 256),
    (127, 512), (127, 513), (256, 512), (512, 256), (1024, 1024),
)


def _make_size_cases():
    cases = []
    # Square self-attention: each head_dim paired with a rotated sequence length.
    for i, head_dim in enumerate(SIZE_HEAD_DIMS):
        n = SIZE_SEQ_LENS[(i * 5) % len(SIZE_SEQ_LENS)]
        cases.append(Case(
            f"size_square_d{head_dim}_n{n}",
            SIZE_BATCHES[i % len(SIZE_BATCHES)],
            SIZE_HEADS[(i * 3) % len(SIZE_HEADS)],
            n, n, head_dim,
            SIZE_MASKS[(i + 1) % len(SIZE_MASKS)],
            1.0,
            (SIZE_LAYOUTS[i % len(SIZE_LAYOUTS)],),
        ))
    # Every sequence boundary at d=64 across layouts and masks.
    for i, n in enumerate(SIZE_SEQ_LENS):
        cases.append(Case(
            f"size_seq_n{n}",
            SIZE_BATCHES[(i + 3) % len(SIZE_BATCHES)],
            SIZE_HEADS[(i + 1) % len(SIZE_HEADS)],
            n, n, 64,
            SIZE_MASKS[i % len(SIZE_MASKS)],
            1.0,
            (SIZE_LAYOUTS[(i * 2) % len(SIZE_LAYOUTS)],),
        ))
    # Unequal query/key lengths from test_flash_attn.py. Non-causal masks only:
    # the reference aligns causal masks to the left, not bottom-right.
    for i, (q_len, kv_len) in enumerate(SIZE_QK_PAIRS):
        head_dim = SIZE_HEAD_DIMS[(i * 3 + 1) % len(SIZE_HEAD_DIMS)]
        cases.append(Case(
            f"size_cross_q{q_len}_k{kv_len}",
            SIZE_BATCHES[(i + 1) % len(SIZE_BATCHES)],
            SIZE_HEADS[(i * 2) % len(SIZE_HEADS)],
            q_len, kv_len, head_dim,
            "padding" if i % 2 else "none",
            1.0,
            (SIZE_CROSS_LAYOUTS[(i + 2) % len(SIZE_CROSS_LAYOUTS)],),
        ))
    return tuple(cases)


SIZE_CASES = _make_size_cases()
CASES = BASE_CASES + SIZE_CASES

PARAMS = [(case, layout) for case in CASES for layout in case.layouts]
PARAM_IDS = [f"{case.name}-{layout}" for case, layout in PARAMS]


def _make_inputs(case: Case, device):
    generator = torch.Generator().manual_seed(1234)
    q_shape = (case.batch, case.heads, case.q_len, case.head_dim)
    kv_shape = (case.batch, case.heads, case.kv_len, case.head_dim)
    inputs = tuple(
        (torch.randn(shape, generator=generator) * scale).to(
            device=device, dtype=torch.bfloat16
        )
        for shape, scale in (
            (q_shape, case.qk_scale),
            (kv_shape, case.qk_scale),
            (kv_shape, 1.0),
        )
    )
    output_grad = torch.randn(q_shape, generator=generator).to(
        device=device, dtype=torch.bfloat16
    )
    mask = None
    if case.mask == "padding":
        mask = torch.ones(case.q_len, case.kv_len, device=device, dtype=torch.bool)
        mask[:, -max(1, case.kv_len // 4):] = False
    return inputs, output_grad, mask


def _make_layout(inputs, layout):
    """Build the Q/K/V views a fused attention caller can hand to SDPA."""
    if layout == "contiguous":
        return inputs
    if layout in ("packed_qkv", "vision_qk_projected_v"):
        # Views of one interleaved QKV projection output.
        packed = torch.stack(
            [tensor.transpose(1, 2) for tensor in inputs], dim=2
        ).contiguous()
        q, k, v = packed.unbind(dim=2)
        if layout == "vision_qk_projected_v":
            # The repro applies rotary embeddings to Q/K, while V still aliases packed QKV.
            q, k = q.contiguous(), k.contiguous()
        return tuple(tensor.transpose(1, 2) for tensor in (q, k, v))
    if layout == "offset":
        # Unit stride in the head dim, but every row has padding around it.
        return tuple(F.pad(tensor, (1, 1))[..., 1:-1] for tensor in inputs)

    # Sequence-major strides, i.e. what transpose(0, 1).unsqueeze(0) yields.
    transposed = tuple(
        tensor.transpose(1, 2).contiguous().transpose(1, 2) for tensor in inputs
    )
    if layout == "mixed":
        return inputs[0], transposed[1], transposed[2]
    return transposed


def _reference(inputs, output_grad, mask, causal):
    """Chunked FP32 attention reference over the same bf16 inputs."""
    q, k, v = (tensor.float().requires_grad_(True) for tensor in inputs)
    output = torch.empty_like(q)
    dq = torch.empty_like(q)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)
    keys = torch.arange(k.size(-2), device=k.device) if causal else None
    for start in range(0, q.size(-2), QUERY_CHUNK):
        stop = min(start + QUERY_CHUNK, q.size(-2))
        query = q[..., start:stop, :].detach().requires_grad_(True)
        scores = (query @ k.transpose(-2, -1)) * (q.size(-1) ** -0.5)
        if causal:
            query_positions = torch.arange(start, stop, device=q.device)
            scores = scores.masked_fill(keys > query_positions[:, None], float("-inf"))
        elif mask is not None:
            scores = scores.masked_fill(~mask[start:stop], float("-inf"))
        chunk_output = scores.softmax(dim=-1) @ v
        grad_q, grad_k, grad_v = torch.autograd.grad(
            chunk_output, (query, k, v), output_grad[..., start:stop, :].float()
        )
        output[..., start:stop, :] = chunk_output.detach()
        dq[..., start:stop, :] = grad_q
        dk.add_(grad_k)
        dv.add_(grad_v)
    return output, dq, dk, dv


def _check(case, layout, name, actual, expected):
    label = f"{case}/{layout} {name}"
    if actual.shape != expected.shape:
        return f"{label}: shape {actual.shape} != {expected.shape}"
    actual = actual.detach().float().flatten()
    expected = expected.float().flatten()
    if not (torch.isfinite(actual).all() and torch.isfinite(expected).all()):
        return f"{label}: non-finite actual or reference values"
    ref_norm = expected.norm().item()
    if ref_norm == 0:
        return f"{label}: unexpectedly zero reference norm"
    rel_l2 = ((actual - expected).norm() / ref_norm).item()
    cosine = F.cosine_similarity(actual, expected, dim=0).item()
    norm_ratio = (actual.norm() / ref_norm).item()
    metrics = f"{label}: rel_l2={rel_l2:.6f}, cosine={cosine:.6f}, norm_ratio={norm_ratio:.6f}"
    print(metrics, flush=True)
    limit = OUTPUT_REL_L2 if name == "out" else MAX_REL_L2
    return None if rel_l2 <= limit and cosine >= MIN_COSINE else metrics


@pytest.mark.parametrize("case,layout", PARAMS, ids=PARAM_IDS)
def test_bf16_sdpa_layout_backward(case, layout):
    assert torch.cuda.is_available(), "SDPA BF16 regression requires an accelerator"
    device = torch.device("cuda")
    inputs, output_grad, mask = _make_inputs(case, device)
    causal = case.mask == "causal"
    reference = _reference(inputs, output_grad, mask, causal)
    tensors = tuple(
        tensor.detach().requires_grad_(True) for tensor in _make_layout(inputs, layout)
    )
    expected_contiguous = (True, False, False) if layout == "mixed" else (layout == "contiguous",) * 3
    assert tuple(tensor.is_contiguous() for tensor in tensors) == expected_contiguous
    assert all(tensor.stride(-1) == 1 for tensor in tensors)
    if layout == "offset":
        assert all(tensor.storage_offset() == 1 for tensor in tensors)
    if layout == "vision_qk_projected_v":
        projection_stride = case.heads * case.head_dim
        assert tuple(tensor.stride(-2) for tensor in tensors) == (
            projection_stride, projection_stride, 3 * projection_stride,
        )
        assert tensors[2].storage_offset() == 2 * projection_stride

    output = F.scaled_dot_product_attention(
        *tensors, attn_mask=mask, dropout_p=0.0, is_causal=causal
    )
    actual = (output.detach(), *torch.autograd.grad(output, tensors, output_grad))
    failures = []
    for name, actual_tensor, expected_tensor in zip(
        ("out", "dQ", "dK", "dV"), actual, reference
    ):
        error = _check(case.name, layout, name, actual_tensor, expected_tensor)
        if error:
            failures.append(error)
    assert not failures, "\n".join(failures)
