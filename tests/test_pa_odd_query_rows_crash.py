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

# ============================================================================
# Expanded parameter-matrix tests
# Matrix focus: head_dim 64/128/192/256 and larger KV/s_q values, head ratios
#               beyond Qwen2.5 shape, fp16, variable-length batches, permuted
#               block tables, causal=False, d=192 small-KV NaN regression
#               (paged varlen and dense varlen), error paths.
# ============================================================================

def _exp_make_varlen(q_lens, kv_lens, hq, hkv, d, dtype=torch.bfloat16,
                     page=PAGE_SIZE, seed=0, permute=False):
    """Generalized counterpart of _make_inputs.

    For b=1 and equal q/kv lengths the RNG call order matches _make_inputs
    exactly (k, v, block_table, q, cu_seqlens_q, seqused_k), so seeds used by
    the NaN regression reproduce the pre-existing kernel issue.
    """
    assert len(q_lens) == len(kv_lens)
    torch.manual_seed(seed)
    device = torch.device("cuda")
    b = len(q_lens)
    pages_per_seq = max((k + page - 1) // page for k in kv_lens)
    num_pages = b * pages_per_seq
    k_cache = torch.randn(num_pages, hkv, page, d, device=device, dtype=dtype)
    v_cache = torch.randn(num_pages, hkv, d, page, device=device, dtype=dtype)
    block_table = torch.arange(num_pages, device=device, dtype=torch.int32).reshape(
        b, pages_per_seq
    )
    if permute:
        block_table = torch.randperm(num_pages, device=device).to(torch.int32).reshape(
            b, pages_per_seq
        )
    q = torch.randn(sum(q_lens), hq, d, device=device, dtype=dtype)
    cu_q_list = [0]
    for n in q_lens:
        cu_q_list.append(cu_q_list[-1] + n)
    cu_seqlens_q = torch.tensor(cu_q_list, device=device, dtype=torch.int32)
    seqused_k = torch.tensor(kv_lens, device=device, dtype=torch.int32)
    return q, k_cache, v_cache, cu_seqlens_q, seqused_k, block_table


def _exp_reference_varlen(q, k_cache, v_cache, cu_seqlens_q, seqused_k,
                          block_table, hq, hkv, d, causal=True):
    cu = cu_seqlens_q.tolist()
    outputs = []
    for b in range(len(cu) - 1):
        q_b = q[cu[b]:cu[b + 1]]
        seqlen_k = int(seqused_k[b].item())
        blocks = [int(page) for page in block_table[b].tolist()]
        k_pages = torch.cat([k_cache[page] for page in blocks], dim=1)
        v_pages = torch.cat([v_cache[page] for page in blocks], dim=2)
        k_flat = k_pages[:, :seqlen_k, :]
        v_flat = v_pages[:, :, :seqlen_k].transpose(1, 2)
        k_rep = k_flat.float().repeat_interleave(hq // hkv, dim=0)
        v_rep = v_flat.float().repeat_interleave(hq // hkv, dim=0)
        q_f = q_b.float().transpose(0, 1)
        scores = q_f @ k_rep.transpose(-2, -1) / math.sqrt(d)
        if causal:
            sq, sk = scores.shape[-2:]
            mask = torch.ones(sq, sk, dtype=torch.bool, device=q.device).tril(
                diagonal=sk - sq
            )
            scores = scores.masked_fill(~mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
        probs = torch.nan_to_num(probs, nan=0.0)
        outputs.append((probs @ v_rep).transpose(0, 1))
    return torch.cat(outputs, dim=0)


def _exp_run_vllm_varlen(q, k_cache, v_cache, cu_seqlens_q, seqused_k,
                         block_table, max_seqlen_q, max_seqlen_k, d,
                         causal=True, out=None):
    if max_seqlen_k is None:
        max_seqlen_k = max(int(seqused_k.max().item()), PAGE_SIZE)
    out = _run_vllm_varlen_with_out(
        q, k_cache, v_cache, cu_seqlens_q, seqused_k, block_table,
        max_seqlen_q, max_seqlen_k, d, causal, out,
    )
    return out


def _run_vllm_varlen_with_out(q, k_cache, v_cache, cu_seqlens_q, seqused_k,
                              block_table, max_seqlen_q, max_seqlen_k, d,
                              causal, out):
    from flash_attn.flash_attn_interface import vllm_flash_attn_varlen_func

    out = vllm_flash_attn_varlen_func(
        q=q,
        k=k_cache,
        v=v_cache,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max_seqlen_q,
        seqused_k=seqused_k,
        max_seqlen_k=max_seqlen_k,
        softmax_scale=d ** -0.5,
        causal=causal,
        window_size=(-1, -1),
        block_table=block_table,
        fa_version=2,
        out=out,
    )
    torch.cuda.synchronize()
    return out


def _exp_varlen_case(q_lens, kv_lens, hq=40, hkv=8, d=128, causal=True,
                     dtype=torch.bfloat16, page=PAGE_SIZE, seed=0,
                     permute=False, max_seqlen_k=None):
    q, k_cache, v_cache, cu_q, seqused_k, block_table = _exp_make_varlen(
        q_lens, kv_lens, hq, hkv, d, dtype=dtype, page=page, seed=seed,
        permute=permute,
    )
    out = _exp_run_vllm_varlen(
        q, k_cache, v_cache, cu_q, seqused_k, block_table,
        max_seqlen_q=max(q_lens), max_seqlen_k=max_seqlen_k, d=d,
        causal=causal, out=None,
    )
    expected = _exp_reference_varlen(
        q, k_cache, v_cache, cu_q, seqused_k, block_table, hq, hkv, d,
        causal=causal,
    )
    tag = (
        f"qlens={q_lens} klens={kv_lens} hq={hq} hkv={hkv} d={d} "
        f"causal={causal} dtype={dtype} permute={permute}"
    )
    assert out.shape == (sum(q_lens), hq, d), f"{tag}: shape={tuple(out.shape)}"
    assert out.dtype == dtype, f"{tag}: dtype={out.dtype}"
    assert torch.isfinite(out).all(), f"{tag}: non-finite output"
    torch.testing.assert_close(
        out.float(), expected, atol=ATOL, rtol=RTOL, msg=tag
    )


@pytest.mark.parametrize("max_seqlen_q", [1, 4, 7, 9, 11, 13, 16])
@pytest.mark.parametrize("d", [64, 128, 192, 256])
def test_exp_pa_extend_head_dim_matrix(d, max_seqlen_q):
    _exp_varlen_case(
        [max_seqlen_q], [128], hq=40, hkv=8, d=d, causal=True,
        seed=9100 + d + max_seqlen_q,
    )


@pytest.mark.parametrize(
    "max_seqlen_q,kv_len",
    [(65, 64), (65, 128), (65, 512), (95, 256), (129, 512)],
)
def test_exp_pa_extend_beyond_64_query_rows(max_seqlen_q, kv_len):
    _exp_varlen_case(
        [max_seqlen_q], [kv_len], hq=40, hkv=8, d=128, causal=True,
        seed=9200 + max_seqlen_q + kv_len,
    )


@pytest.mark.parametrize(
    "hq,hkv,max_seqlen_q,kv_len,d",
    [
        (24, 8, 11, 128, 128),
        (24, 8, 13, 128, 128),
        (14, 2, 5, 128, 128),
        (14, 2, 7, 128, 128),
        (36, 4, 5, 128, 128),
        (36, 4, 7, 128, 128),
        (8, 8, 33, 64, 128),
        (8, 8, 34, 64, 128),
        (16, 2, 4, 128, 128),
        (16, 2, 7, 128, 128),
        (40, 8, 13, 128, 192),
        (40, 8, 19, 128, 128),
    ],
)
def test_exp_pa_extend_head_ratio_matrix(hq, hkv, max_seqlen_q, kv_len, d):
    _exp_varlen_case(
        [max_seqlen_q], [kv_len], hq=hq, hkv=hkv, d=d, causal=True,
        seed=9300 + hq * 7 + hkv * 3 + max_seqlen_q + d,
    )


@pytest.mark.parametrize("max_seqlen_q", [7, 11])
def test_exp_pa_extend_fp16(max_seqlen_q):
    _exp_varlen_case(
        [max_seqlen_q], [128], hq=40, hkv=8, d=128, causal=True,
        dtype=torch.float16, seed=9400 + max_seqlen_q,
    )


@pytest.mark.parametrize(
    "q_lens,kv_lens,causal",
    [
        ([7, 11], [128, 256], True),
        ([7, 9, 11], [128, 128, 128], True),
        ([7, 11], [7, 11], True),
        ([11], [7], True),
        ([3, 7, 11, 13], [65, 64, 129, 32], True),
        ([7, 11], [128, 256], False),
    ],
)
def test_exp_pa_extend_variable_lengths(q_lens, kv_lens, causal):
    _exp_varlen_case(
        q_lens, kv_lens, hq=40, hkv=8, d=128, causal=causal,
        seed=9500 + sum(q_lens) + sum(kv_lens),
    )


@pytest.mark.parametrize("permute", [False, True])
def test_exp_pa_extend_permuted_block_table(permute):
    _exp_varlen_case(
        [7, 7], [128, 128], hq=40, hkv=8, d=128, causal=True,
        permute=permute, seed=9600,
    )


_EXP_NAN_PAGED_CASES = [(9, 9, 1), (11, 11, 11), (11, 11, 28), (13, 13, 27)]


@pytest.mark.parametrize("msq,kv,seed", _EXP_NAN_PAGED_CASES)
def test_exp_pa_d192_small_kv_varlen_nan_regression(msq, kv, seed):
    """Known defect: d=192 with small KV length intermittently writes NaN."""
    hq, hkv, d = 40, 8, 192
    q, k_cache, v_cache, cu_q, seqused_k, block_table = _exp_make_varlen(
        [msq], [kv], hq, hkv, d, seed=seed
    )
    runs = 200
    first_bad = None
    for i in range(runs):
        out = torch.full_like(q, 777.0)
        out = _exp_run_vllm_varlen(
            q, k_cache, v_cache, cu_q, seqused_k, block_table,
            max_seqlen_q=msq, max_seqlen_k=PAGE_SIZE, d=d, causal=True, out=out,
        )
        bad = (~torch.isfinite(out)) | (out == 777.0)
        if bad.any():
            first_bad = (
                i,
                int(torch.isnan(out).sum().item()),
                int((~torch.isfinite(out)).sum().item()),
                int((out == 777.0).sum().item()),
                torch.nonzero(bad)[:4].tolist(),
            )
            break
    assert first_bad is None, (
        f"d=192 paged varlen msq={msq} kv={kv} seed={seed}: bad output within "
        f"{runs} runs; first_bad_run={first_bad[0]} nan={first_bad[1]} "
        f"nonfinite={first_bad[2]} unwritten={first_bad[3]} "
        f"coords={first_bad[4]}"
    )


@pytest.mark.parametrize("msq,seed", [(11, 11), (9, 1)])
def test_exp_pa_dense_d192_small_kv_nan_regression(msq, seed):
    """Known defect (dense varlen control): same NaN issue without paging."""
    from flash_attn import flash_attn_varlen_func

    hq, hkv, d = 40, 8, 192
    q, k_cache, v_cache, cu_q, seqused_k, block_table = _exp_make_varlen(
        [msq], [msq], hq, hkv, d, seed=seed
    )
    n = msq
    blocks = [int(x) for x in block_table[0].tolist()]
    k_dense = torch.cat([k_cache[p] for p in blocks], dim=1)[
        :, :n, :
    ].transpose(0, 1).contiguous()
    v_dense = torch.cat([v_cache[p] for p in blocks], dim=2)[
        :, :, :n
    ].transpose(1, 2).transpose(0, 1).contiguous()
    cu_k = torch.tensor([0, n], dtype=torch.int32, device=torch.device("cuda"))
    runs = 200
    first_bad = None
    for i in range(runs):
        out = torch.full_like(q, 777.0)
        flash_attn_varlen_func(
            q, k_dense, v_dense, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
            max_seqlen_q=msq, max_seqlen_k=n, causal=True, out=out, fa_version=2,
        )
        torch.cuda.synchronize()
        bad = (~torch.isfinite(out)) | (out == 777.0)
        if bad.any():
            first_bad = (
                i,
                int(torch.isnan(out).sum().item()),
                torch.nonzero(bad)[:4].tolist(),
            )
            break
    assert first_bad is None, (
        f"dense d=192 varlen msq={msq} seed={seed}: bad output within {runs} "
        f"runs; first_bad_run={first_bad[0]} nan={first_bad[1]} "
        f"coords={first_bad[2]}"
    )


def test_exp_pa_odd_varlen_error_paths():
    q, k_cache, v_cache, cu_q, seqused_k, block_table = _exp_make_varlen(
        [1], [64], 10, 3, 128, seed=3
    )
    with pytest.raises(RuntimeError, match="divide"):
        _exp_run_vllm_varlen(
            q, k_cache, v_cache, cu_q, seqused_k, block_table,
            max_seqlen_q=1, max_seqlen_k=PAGE_SIZE, d=128,
        )
    q96, k96, v96, cu96, su96, bt96 = _exp_make_varlen(
        [1], [64], 40, 8, 96, seed=3
    )
    with pytest.raises(AssertionError, match=r"UnSupport q\.shape\[-1\]"):
        _exp_run_vllm_varlen(
            q96, k96, v96, cu96, su96, bt96,
            max_seqlen_q=1, max_seqlen_k=PAGE_SIZE, d=96,
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-s"]))
