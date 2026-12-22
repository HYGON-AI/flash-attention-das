# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Regression test for FlashAttention paged-attention odd query rows crash.

质量检查方向：paged-attention 路由鲁棒性 / 形状边界正确性。
本脚本检查当前 flash_attn 包在 legacy custom layout 的 paged varlen
extend/prefill 路径中，遇到 ``rows = max_seqlen_q * nheads_q / nheads_kv``
为大于 32 的奇数时，是否会被错误路由到 two-Q-tile direct PA kernel 并抛出
``RuntimeError: PA with two Q tiles requires an even number of query rows``；
同时检查修复后的所有形状输出与 float32 参考 attention 一致，且正常的偶数
rows / decode 形状不受影响。

``vllm_flash_attn_varlen_func`` (legacy custom layout) routes small
same-length extend/prefill batches to the direct paged-attention kernel.
For ``nheads_q=40, nheads_kv=8`` (ratio 5), ``max_seqlen_q`` in ``{7, 9, 11}``
produces ``rows = max_seqlen_q * nheads_q / nheads_kv`` = 35/45/55 query rows,
which are odd and greater than 32.  The two-Q-tile kernel rejects that shape
with::

    RuntimeError: PA with two Q tiles requires an even number of query rows

This test sweeps ``max_seqlen_q=1..16`` for the Qwen2.5-14B head shape,
checks a ratio-8/even-rows control (``nheads_q=16, nheads_kv=2``) and covers
multi-request same-length prefill batches.  Every case is checked against a
float32 reference attention built from the paged KV cache.

Run with pytest from the repository root::

    python -m pytest -q tests/test_pa_odd_query_rows_crash.py
"""

from __future__ import annotations

import math

import pytest
import torch

PAGE_SIZE = 64
HEAD_DIM = 128
ATOL = 0.025
RTOL = 0.05


def _make_inputs(
    max_seqlen_q: int,
    nheads_q: int,
    nheads_kv: int,
    batch_size: int,
    kv_len: int,
    seed: int,
):
    torch.manual_seed(seed)
    device = torch.device("cuda")
    pages_per_seq = (kv_len + PAGE_SIZE - 1) // PAGE_SIZE
    num_pages = batch_size * pages_per_seq
    # Custom PA layout: K is [pages, kv_heads, block_size, head_dim],
    # V is [pages, kv_heads, head_dim, block_size].
    k_cache = torch.randn(
        num_pages, nheads_kv, PAGE_SIZE, HEAD_DIM, device=device, dtype=torch.bfloat16
    )
    v_cache = torch.randn(
        num_pages, nheads_kv, HEAD_DIM, PAGE_SIZE, device=device, dtype=torch.bfloat16
    )
    block_table = torch.arange(num_pages, device=device, dtype=torch.int32).reshape(
        batch_size, pages_per_seq
    )
    q = torch.randn(
        batch_size * max_seqlen_q, nheads_q, HEAD_DIM, device=device, dtype=torch.bfloat16
    )
    cu_seqlens_q = torch.arange(
        0, (batch_size + 1) * max_seqlen_q, max_seqlen_q, device=device, dtype=torch.int32
    )
    seqused_k = torch.full((batch_size,), kv_len, device=device, dtype=torch.int32)
    return q, k_cache, v_cache, cu_seqlens_q, seqused_k, block_table


def _reference_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    block_table: torch.Tensor,
) -> torch.Tensor:
    cu = cu_seqlens_q.tolist()
    outputs = []
    for b in range(len(cu) - 1):
        q_b = q[cu[b] : cu[b + 1]]
        seqlen_k = int(seqused_k[b].item())
        blocks = [int(page) for page in block_table[b].tolist()]
        k_pages = torch.cat([k_cache[page] for page in blocks], dim=1)
        v_pages = torch.cat([v_cache[page] for page in blocks], dim=2)
        k_flat = k_pages[:, :seqlen_k, :]
        v_flat = v_pages[:, :, :seqlen_k].transpose(1, 2)

        h_q = q_b.shape[1]
        h_kv = k_flat.shape[0]
        k_rep = k_flat.float().repeat_interleave(h_q // h_kv, dim=0)
        v_rep = v_flat.float().repeat_interleave(h_q // h_kv, dim=0)
        q_f = q_b.float().transpose(0, 1)

        scores = q_f @ k_rep.transpose(-2, -1) / math.sqrt(HEAD_DIM)
        sq, sk = scores.shape[-2:]
        # FlashAttention aligns causal masks to the lower-right corner.
        mask = torch.ones(sq, sk, dtype=torch.bool, device=q.device).tril(
            diagonal=sk - sq
        )
        scores = scores.masked_fill(~mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
        outputs.append((probs @ v_rep).transpose(0, 1))
    return torch.cat(outputs, dim=0)


def _run_vllm_varlen(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    block_table: torch.Tensor,
    max_seqlen_q: int,
) -> torch.Tensor:
    from flash_attn.flash_attn_interface import vllm_flash_attn_varlen_func

    out = vllm_flash_attn_varlen_func(
        q=q,
        k=k_cache,
        v=v_cache,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max_seqlen_q,
        seqused_k=seqused_k,
        max_seqlen_k=PAGE_SIZE,
        softmax_scale=HEAD_DIM**-0.5,
        causal=True,
        window_size=(-1, -1),
        block_table=block_table,
        fa_version=2,
    )
    torch.cuda.synchronize()
    return out


def _check_case(
    max_seqlen_q: int,
    nheads_q: int,
    nheads_kv: int,
    batch_size: int = 1,
    seed: int = 20261222,
):
    assert torch.cuda.is_available(), "A visible HCU/GPU device is required"
    kv_len = max(max_seqlen_q, 1)
    q, k_cache, v_cache, cu_seqlens_q, seqused_k, block_table = _make_inputs(
        max_seqlen_q, nheads_q, nheads_kv, batch_size, kv_len, seed
    )
    out = _run_vllm_varlen(
        q,
        k_cache,
        v_cache,
        cu_seqlens_q,
        seqused_k,
        block_table,
        max_seqlen_q,
    )
    expected = _reference_attention(
        q, k_cache, v_cache, cu_seqlens_q, seqused_k, block_table
    )
    assert out.shape == (batch_size * max_seqlen_q, nheads_q, HEAD_DIM)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    torch.testing.assert_close(
        out.float(),
        expected,
        atol=ATOL,
        rtol=RTOL,
        msg=(
            f"max_seqlen_q={max_seqlen_q} nheads_q={nheads_q} nheads_kv={nheads_kv} "
            f"batch_size={batch_size}"
        ),
    )


@pytest.mark.parametrize("max_seqlen_q", list(range(1, 17)))
def test_pa_extend_odd_query_rows_qwen25_shape(max_seqlen_q: int) -> None:
    # ratio = 40 / 8 = 5: max_seqlen_q=7/9/11 gives 35/45/55 odd rows > 32.
    _check_case(
        max_seqlen_q,
        nheads_q=40,
        nheads_kv=8,
        batch_size=1,
        seed=20261222 + max_seqlen_q,
    )


@pytest.mark.parametrize("max_seqlen_q", [4, 7])
def test_pa_control_even_query_rows_ratio_eight(max_seqlen_q: int) -> None:
    # ratio = 16 / 2 = 8: rows=32 (boundary) and 56 (even, > 32) stay valid.
    _check_case(
        max_seqlen_q,
        nheads_q=16,
        nheads_kv=2,
        batch_size=1,
        seed=20261300 + max_seqlen_q,
    )


@pytest.mark.parametrize("max_seqlen_q", [7, 9, 11])
@pytest.mark.parametrize("batch_size", [2, 3])
def test_pa_multi_batch_same_length_odd_query_rows(
    max_seqlen_q: int, batch_size: int
) -> None:
    # Ordinary prefill batches whose sequences all have the same query length
    # must not be misrouted into the rejected two-Q-tile direct PA shape.
    _check_case(
        max_seqlen_q,
        nheads_q=40,
        nheads_kv=8,
        batch_size=batch_size,
        seed=20261400 + max_seqlen_q * 10 + batch_size,
    )
