// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

// Paged family main implementation: BF16 entry plus merges shared with the FP8 CU.
// This file is not BF16-private. Merge definitions are linked exactly once.
#include "sparse_gqa_paged_attention.h"

namespace {
constexpr int kDirectCheckHeads = 4;

template <int Parts, bool PreserveBadQK>
__device__ __forceinline__ void merge_small_head(
    const float *partial, const float *partial_lse, at::BFloat16 *out, int64_t row,
    int64_t state_rows, int dim, int64_t heads, int64_t os0, int64_t os1) {
    const int lane = threadIdx.x;
    float logs[Parts], values[Parts][4];
#pragma unroll
    for (int s = 0; s < Parts; ++s) {
        logs[s] = partial_lse[int64_t(s) * state_rows + row];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int d = lane + c * 64;
            values[s][c] = d < dim ? partial[(int64_t(s) * state_rows + row) * dim + d] : 0;
        }
    }
    if constexpr (PreserveBadQK) {
        bool invalid = false;
#pragma unroll
        for (int s = 0; s < Parts; ++s) invalid |= isnan(logs[s]);
        if (invalid) {
            auto* dest = out + (row / heads) * os0 + (row % heads) * os1;
#pragma unroll
            for (int d = lane; d < dim; d += 64) dest[d] = at::BFloat16(0.0f);
            return;
        }
    }
    float peak = -INFINITY;
#pragma unroll
    for (int s = 0; s < Parts; ++s)
        peak = fmaxf(peak, logs[s]);
    float total = 0;
#pragma unroll
    for (int s = 0; s < Parts; ++s) {
        logs[s] = peak > -INFINITY ? sparse_attention_detail::mmac::exp2(logs[s] - peak) : 0;
        total += logs[s];
    }
    const float inverse = total > 0 ? 1.0f / total : 0;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float acc = 0;
#pragma unroll
        for (int s = 0; s < Parts; ++s)
            acc += values[s][c] * logs[s];
        const int d = lane + c * 64;
        if (d < dim)
            out[(row / heads) * os0 + (row % heads) * os1 + d] = at::BFloat16(acc * inverse);
    }
}

template <int Parts, bool PreserveBadQK = false, bool CheckDirectOutput = false>
__global__ __launch_bounds__(64) void sparse_gqa_paged_attention_merge_small_kernel(
    const float *partial, const float *partial_lse, at::BFloat16 *out, int64_t state_rows, int dim,
    int64_t heads, int64_t os0, int64_t os1) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
    if constexpr (CheckDirectOutput) {
        // G4/G8 share the same schedule within each group of four heads.
        const int64_t first = int64_t(blockIdx.x) * kDirectCheckHeads;
        if (__float_as_int(partial_lse[first]) == sparse_gqa_paged_detail::kPagedDirectOutputLseBits)
            return;
#pragma unroll 1
        for (int head = 0; head < kDirectCheckHeads; ++head)
            merge_small_head<Parts, PreserveBadQK>(
                partial, partial_lse, out, first + head, state_rows, dim, heads, os0, os1);
    } else {
        merge_small_head<Parts, PreserveBadQK>(
            partial, partial_lse, out, blockIdx.x, state_rows, dim, heads, os0, os1);
    }
#endif
}

// Parallelize both output dimensions and split reduction for small state grids.
// Each wave handles 16 columns with four independent split accumulators, so
// large split counts do not serialize every column through all 128 states.
template <int Parts, bool PreserveBadQK = false>
__global__ __launch_bounds__(64) void sparse_gqa_paged_attention_merge_tiled_kernel(
    const float *partial, const float *partial_lse, at::BFloat16 *out, int64_t state_rows, int dim,
    int64_t heads, int64_t os0, int64_t os1) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
    const int lane = threadIdx.x, r = lane % 16, g = lane / 16;
    const int64_t row = blockIdx.x;
    const int d = blockIdx.y * 16 + r;
    constexpr int per_lane = Parts / 4;
    float logs[per_lane], values[per_lane];
    // Bulk issue independent loads before consuming them. A serial load/exp/
    // accumulate loop is latency-bound for a small number of output heads.
#pragma unroll
    for (int i = 0; i < per_lane; ++i) {
        const int s = g + i * 4;
        logs[i] = partial_lse[int64_t(s) * state_rows + row];
        values[i] = d < dim ? partial[(int64_t(s) * state_rows + row) * dim + d] : 0;
    }
    if constexpr (PreserveBadQK) {
        bool invalid = false;
#pragma unroll
        for (int i = 0; i < per_lane; ++i) invalid |= isnan(logs[i]);
        if (__ballot(invalid) != 0) {
            if (g == 0 && d < dim)
                out[(row / heads) * os0 + (row % heads) * os1 + d] = at::BFloat16(0.0f);
            return;
        }
    }
    float peak = -INFINITY;
#pragma unroll
    for (int i = 0; i < per_lane; ++i)
        peak = fmaxf(peak, logs[i]);
    peak = fmaxf(peak, __shfl_xor(peak, 16, 64));
    peak = fmaxf(peak, __shfl_xor(peak, 32, 64));
    float total = 0, acc = 0;
#pragma unroll
    for (int i = 0; i < per_lane; ++i) {
        const float weight =
            peak > -INFINITY ? sparse_attention_detail::mmac::exp2(logs[i] - peak) : 0;
        total += weight;
        acc += values[i] * weight;
    }
    total += __shfl_xor(total, 16, 64);
    total += __shfl_xor(total, 32, 64);
    acc += __shfl_xor(acc, 16, 64);
    acc += __shfl_xor(acc, 32, 64);
    if (g == 0 && d < dim)
        out[(row / heads) * os0 + (row % heads) * os1 + d] =
            at::BFloat16(total > 0 ? acc / total : 0);
#endif
}

// Tiny gfx936 G12/E5 path has exactly32 partitions. One wave handles
// 32 output columns with two independent partition accumulators.
__global__ __launch_bounds__(64) void sparse_gqa_paged_attention_merge_tiny32_kernel(
    const float *partial, const float *partial_lse, at::BFloat16 *out,
    int64_t state_rows, int64_t heads, int64_t os0, int64_t os1) {
#if defined(__gfx936__)
    const int lane = threadIdx.x, column_lane = lane % 32, group = lane / 32;
    const int64_t row = blockIdx.x;
    const int column = blockIdx.y * 32 + column_lane;
    float logs[16], values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int part = group + i * 2;
        logs[i] = partial_lse[int64_t(part) * state_rows + row];
        values[i] = partial[(int64_t(part) * state_rows + row) * 256 + column];
    }
    float peak = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) peak = fmaxf(peak, logs[i]);
    peak = fmaxf(peak, __shfl_xor(peak, 32, 64));
    float total = 0, value = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float weight = peak > -INFINITY ?
            sparse_attention_detail::mmac::exp2(logs[i] - peak) : 0;
        total += weight;
        value += values[i] * weight;
    }
    total += __shfl_xor(total, 32, 64);
    value += __shfl_xor(value, 32, 64);
    if (group == 0)
        out[(row / heads) * os0 + (row % heads) * os1 + column] =
            at::BFloat16(total > 0 ? value / total : 0);
#endif
}

} // namespace

// ---- Shared merge launchers used by both precision paths ----
template <bool PreserveBadQK>
static void launch_merge_impl(const float *partial, const float *lse,
                                           at::BFloat16 *out, int64_t rows, int64_t heads,
                                           int splits, int64_t os0, int64_t os1,
                                           hipStream_t stream) {
    using namespace sparse_attention_detail;
    if (splits < 16) {
#define SMALL(P)                                                                                   \
    sparse_gqa_paged_attention_merge_small_kernel<P, PreserveBadQK><<<checked_grid_extent(rows *heads), 64, 0, stream>>>(   \
        partial, lse, out, rows * heads, 256, heads, os0, os1)
        switch (splits) {
        case 2: {
            SMALL(2);
            break;
        }
        case 4: {
            SMALL(4);
            break;
        }
        case 8: {
            SMALL(8);
            break;
        }
        }
#undef SMALL
    } else {
        const dim3 grid(checked_grid_extent(rows * heads), 16);
#define TILED(P)                                                                                   \
    sparse_gqa_paged_attention_merge_tiled_kernel<P, PreserveBadQK>                                               \
        <<<grid, 64, 0, stream>>>(partial, lse, out, rows * heads, 256, heads, os0, os1)
        switch (splits) {
        case 16: {
            TILED(16);
            break;
        }
        case 32: {
            TILED(32);
            break;
        }
        case 64: {
            TILED(64);
            break;
        }
        }
#undef TILED
    }
}

void sparse_gqa_paged_detail::launch_merge(const float *partial, const float *lse,
                                          at::BFloat16 *out, int64_t rows, int64_t heads,
                                          int splits, int64_t os0, int64_t os1, hipStream_t stream) {
    launch_merge_impl<false>(partial, lse, out, rows, heads, splits, os0, os1, stream);
}

void sparse_gqa_paged_detail::launch_merge_with_nan_lse(const float *partial, const float *lse,
                                                 at::BFloat16 *out, int64_t rows, int64_t heads,
                                                 int splits, int64_t os0, int64_t os1,
                                                 hipStream_t stream, bool check_direct_output) {
    if (check_direct_output) {
        const int64_t row_heads = rows * heads;
        const dim3 grid(sparse_attention_detail::checked_grid_extent(row_heads / kDirectCheckHeads));
        if (splits == 4)
            sparse_gqa_paged_attention_merge_small_kernel<4, true, true><<<grid, 64, 0, stream>>>(
                partial, lse, out, row_heads, 256, heads, os0, os1);
        else
            sparse_gqa_paged_attention_merge_small_kernel<2, true, true><<<grid, 64, 0, stream>>>(
                partial, lse, out, row_heads, 256, heads, os0, os1);
        return;
    }
    launch_merge_impl<true>(partial, lse, out, rows, heads, splits, os0, os1, stream);
}

void sparse_gqa_paged_detail::launch_merge_tiny32(
    const float *partial, const float *lse, at::BFloat16 *out,
    int64_t rows, int64_t heads, int64_t os0, int64_t os1, hipStream_t stream) {
    const dim3 grid(sparse_attention_detail::checked_grid_extent(rows * heads), 8);
    sparse_gqa_paged_attention_merge_tiny32_kernel<<<grid, 64, 0, stream>>>(
        partial, lse, out, rows * heads, heads, os0, os1);
}

// ---- Public BF16 entry ----
at::Tensor sparse_gqa_paged_attention(const at::Tensor &q, const at::Tensor &k_cache,
                                      const at::Tensor &v_cache, const at::Tensor &logical_indices,
                                      const at::Tensor &block_table, const at::Tensor &token_to_req,
                                      c10::optional<at::Tensor> out) {
    TORCH_CHECK(k_cache.scalar_type() == at::kBFloat16 && v_cache.scalar_type() == at::kBFloat16,
                "paged sparse GQA requires BF16 K/V");
    return sparse_gqa_paged_detail::run_paged_attention<sparse_gqa_paged_detail::Bf16Cache>(
        q, k_cache, v_cache, logical_indices, block_table, token_to_req, out);
}
