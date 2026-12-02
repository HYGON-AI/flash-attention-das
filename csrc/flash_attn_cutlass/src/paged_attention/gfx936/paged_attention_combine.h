// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_GFX936_COMBINE_H
#define PAGED_ATTENTION_GFX936_COMBINE_H

#include "paged_attention_policy.h"
#include "paged_attention_pipeline.h"

// gfx936 BHSD partition merging: the vectorized reduction used by the
// 16-bit KV path, and the direct path's own combine kernel and launch.
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
namespace pa_gfx936 {
namespace bhsd {

namespace qfix {
using ::__shfl_xor_tmp;
using ::__shfl_swap16;
using ::scale_apply_exp2;
using ::get_valid_num_partitions;
using ::to_float;
using ::from_float;
template <typename scalar_t, int HEAD_SIZE, int BLOCK_SIZE>
__global__ __launch_bounds__(256, 1) void paged_attention_combine_parallel(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ out_tmp,
    const int* __restrict__ seq_lens,
    int balanced_seq_len_tile,
    int num_heads)
{
    extern __shared__ char shared_mem[];
    const int tid = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid / WARP_SIZE;
    const int batch_idx = blockIdx.y;
    const int head_idx = blockIdx.x;

    const int valid_seqlen_kv = __builtin_amdgcn_readfirstlane(seq_lens[batch_idx]);
    const int valid_num_block_pages = DIVIDE_ROUND_UP(valid_seqlen_kv, BLOCK_SIZE);
    const int valid_num_partition =
        get_valid_num_partitions(valid_num_block_pages, balanced_seq_len_tile);
    if (valid_num_partition == 1) {
        return;
    }

    float* smem_weight = reinterpret_cast<float*>(shared_mem);
    float* smem_max = smem_weight + balanced_seq_len_tile;
    float* smem_partial = smem_max + balanced_seq_len_tile;
    float* smem_scalar = smem_partial + 4 * HEAD_SIZE;
    const int offset = (batch_idx * num_heads + head_idx) * balanced_seq_len_tile;
    const float* exp_sums = reinterpret_cast<const float*>(out_tmp) + offset;
    const float* max_logits =
        reinterpret_cast<const float*>(out_tmp + max_tmp_offset) + offset;
    const scalar_t* tmp_out = out_tmp + out_tmp_offset + offset * HEAD_SIZE;

    float inv_sum;
    if (valid_num_partition < 256) {
        // Keep each lane's metadata in registers until its weight is formed.
        // Four slots cover every partition count in this path.
        if (warp == 0) {
            float part_max[4];
            float part_sum[4];
            float local_max = -INFINITY;
            #pragma unroll
            for (int slot = 0; slot < 4; ++slot) {
                const int i = lane + slot * WARP_SIZE;
                part_max[slot] = i < valid_num_partition ? max_logits[i] : -INFINITY;
                part_sum[slot] = i < valid_num_partition ? exp_sums[i] : 0.0f;
                local_max = MAX_T(local_max, part_max[slot]);
            }
            for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) {
                local_max = MAX_T(local_max, __shfl_xor(local_max, mask));
            }
            float local_sum = 0.0f;
            #pragma unroll
            for (int slot = 0; slot < 4; ++slot) {
                const int i = lane + slot * WARP_SIZE;
                if (i < valid_num_partition) {
                    const float weight = part_sum[slot] > 0.0f
                        ? part_sum[slot] * __builtin_amdgcn_exp2f(part_max[slot] - local_max)
                        : 0.0f;
                    smem_weight[i] = weight;
                    local_sum += weight;
                }
            }
            for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) {
                local_sum += __shfl_xor(local_sum, mask);
            }
            if (lane == 0) smem_scalar[0] = __fdividef(1.0f, local_sum + 1e-6f);
        }
        __syncthreads();
        inv_sum = smem_scalar[0];
    } else if (valid_num_partition == 256) {
        // Exactly one partition per thread: metadata needs no LDS round trip.
        const float part_max = max_logits[tid];
        const float part_sum = exp_sums[tid];
        float local_max = part_max;
        for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) {
            local_max = MAX_T(local_max, __shfl_xor(local_max, mask));
        }
        if (lane == 0) smem_partial[warp] = local_max;
        __syncthreads();
        const float global_max = MAX_T(MAX_T(smem_partial[0], smem_partial[1]),
                                       MAX_T(smem_partial[2], smem_partial[3]));
        const float weight = part_sum > 0.0f
            ? part_sum * __builtin_amdgcn_exp2f(part_max - global_max) : 0.0f;
        smem_weight[tid] = weight;
        float local_sum = weight;
        for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) {
            local_sum += __shfl_xor(local_sum, mask);
        }
        if (lane == 0) smem_scalar[warp] = local_sum;
        __syncthreads();
        inv_sum = __fdividef(1.0f, (smem_scalar[0] + smem_scalar[2]) +
                                  (smem_scalar[1] + smem_scalar[3]) + 1e-6f);
    } else {
        // Large partitions: spread the max and weight reductions over all four warps.
        constexpr int NUM_WARPS = 256 / WARP_SIZE;
        float local_max = -INFINITY;
        for (int i = tid; i < valid_num_partition; i += 256) {
            const float value = max_logits[i];
            smem_max[i] = value;
            smem_weight[i] = exp_sums[i];
            local_max = MAX_T(local_max, value);
        }
        for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) {
            local_max = MAX_T(local_max, __shfl_xor(local_max, mask));
        }
        // Output scratch holds the immutable per-wave maxima until all
        // weights have been formed. Sum slots remain separate from these reads.
        if (lane == 0) smem_partial[warp] = local_max;
        __syncthreads();

        const float global_max = MAX_T(MAX_T(smem_partial[0], smem_partial[1]),
                                       MAX_T(smem_partial[2], smem_partial[3]));
        float local_sum = 0.0f;
        for (int i = tid; i < valid_num_partition; i += 256) {
            const float exp_sum = smem_weight[i];
            const float weight = exp_sum > 0.0f
                ? exp_sum * __builtin_amdgcn_exp2f(smem_max[i] - global_max)
                : 0.0f;
            smem_weight[i] = weight;
            local_sum += weight;
        }
        for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) {
            local_sum += __shfl_xor(local_sum, mask);
        }
        if (lane == 0) smem_scalar[warp] = local_sum;
        __syncthreads();

        // The per-wave sums are already published by the preceding barrier.
        // Each wave forms the same sum locally; no inverse broadcast is needed.
        const float sum0 = smem_scalar[0];
        const float sum1 = smem_scalar[1];
        const float sum2 = smem_scalar[2];
        const float sum3 = smem_scalar[3];
        inv_sum = __fdividef(1.0f, (sum0 + sum2) + (sum1 + sum3) + 1e-6f);
    }

    constexpr int vec_size_o = HEAD_SIZE / 64;
    constexpr int vec_size = (vec_size_o == 3) ? 4 : vec_size_o;
    using scalar_vec = __attribute__((__vector_size__(vec_size * sizeof(scalar_t)))) scalar_t;
    using float_vec = __attribute__((__vector_size__(vec_size * sizeof(float)))) float;
    float_vec acc0 = {0.0f};
    float_vec acc1 = {0.0f};
    float_vec acc2 = {0.0f};
    float_vec acc3 = {0.0f};
    if (lane < HEAD_SIZE / vec_size) {
        int j = warp;
        for (; j + 12 < valid_num_partition; j += 16) {
            const scalar_vec value0 =
                *reinterpret_cast<const scalar_vec*>(tmp_out + j * HEAD_SIZE + lane * vec_size);
            const scalar_vec value1 =
                *reinterpret_cast<const scalar_vec*>(tmp_out + (j + 4) * HEAD_SIZE + lane * vec_size);
            const scalar_vec value2 =
                *reinterpret_cast<const scalar_vec*>(tmp_out + (j + 8) * HEAD_SIZE + lane * vec_size);
            const scalar_vec value3 =
                *reinterpret_cast<const scalar_vec*>(tmp_out + (j + 12) * HEAD_SIZE + lane * vec_size);
            const float weight0 = smem_weight[j] * inv_sum;
            const float weight1 = smem_weight[j + 4] * inv_sum;
            const float weight2 = smem_weight[j + 8] * inv_sum;
            const float weight3 = smem_weight[j + 12] * inv_sum;
            for (int i = 0; i < vec_size; ++i) {
                acc0[i] += to_float(value0[i]) * weight0;
                acc1[i] += to_float(value1[i]) * weight1;
                acc2[i] += to_float(value2[i]) * weight2;
                acc3[i] += to_float(value3[i]) * weight3;
            }
        }
        for (; j < valid_num_partition; j += 4) {
            const scalar_vec value =
                *reinterpret_cast<const scalar_vec*>(tmp_out + j * HEAD_SIZE + lane * vec_size);
            const float weight = smem_weight[j] * inv_sum;
            for (int i = 0; i < vec_size; ++i) {
                acc0[i] += to_float(value[i]) * weight;
            }
        }
        for (int i = 0; i < vec_size; ++i) {
            smem_partial[warp * HEAD_SIZE + lane * vec_size + i] =
                (acc0[i] + acc1[i]) + (acc2[i] + acc3[i]);
        }
    }
    __syncthreads();

    if (warp == 0 && lane < HEAD_SIZE / vec_size) {
        scalar_vec result;
        for (int i = 0; i < vec_size; ++i) {
            const int col = lane * vec_size + i;
            const float sum = smem_partial[col]
                + smem_partial[HEAD_SIZE + col]
                + smem_partial[2 * HEAD_SIZE + col]
                + smem_partial[3 * HEAD_SIZE + col];
            scalar_t converted;
            from_float(converted, sum);
            result[i] = converted;
        }
        scalar_t* out_head = out + (batch_idx * num_heads + head_idx) * HEAD_SIZE;
        *reinterpret_cast<scalar_vec*>(out_head + lane * vec_size) = result;
    }
}
} // namespace qfix

// ---------------------------------------------------------------------------
// Partition combine of the direct-load path:
//  each thread reads a 16-byte piece of one partition output row, and every partial
//  O and max/sum it needs is issued at once - a straight-lined instance is picked by
//  load count, with no redundant reads - so the memory latency is exposed only once.
// ---------------------------------------------------------------------------
// For the addressing see combine_direct_partials in paged_attention_common.h.
// ---------------------------------------------------------------------------
// Merging partitions inside a single launch on the direct-load path:
//  after the balanced_seq_len_tile partition blocks, the grid's partition dimension
//  appends one combine block per group and row - one block per head, as in the
//  combine kernel. A partition block increments the group counter once its partial
//  has been written, and the combine blocks are ordered behind all partition blocks
//  of the same group, so this fused path relies on the grid dispatch order of the
//  target device. A combine block reads only after every partial has been written,
//  which avoids reading uninitialized temporary output. This saves the combine
//  kernel's launch overhead and the gap between kernels; the last combine block
//  resets the counter at the end of each call.
// ---------------------------------------------------------------------------

// Counters are held per device and per stream; independent streams share no
// combine state.
// The first call zeroes them on the stream, and later calls rely on the last
// combine block to reset them.
template <typename scalar_t, int HEAD_SIZE, int BLOCK_SIZE, int CTAS_PER_CU, bool LONG_SINGLE_STREAM, bool RESIDENT_CAP, bool ONE_PAGE_SLICE>
__global__ __launch_bounds__(256, 1) void paged_attention_combine_direct(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ out_tmp,
    const int* __restrict__ seq_lens,
    int balanced_seq_len_tile,
    int num_heads)
{
    extern __shared__ char shared_mem[];
    const int batch_idx = blockIdx.y;
    const int head_idx = blockIdx.x;
    const int valid_seqlen_kv = __builtin_amdgcn_readfirstlane(seq_lens[batch_idx]);
    const int valid_num_block_pages = DIVIDE_ROUND_UP(valid_seqlen_kv, BLOCK_SIZE);
    const int num_partitions = get_direct_num_partitions<CTAS_PER_CU, LONG_SINGLE_STREAM>(valid_num_block_pages, balanced_seq_len_tile);
    if (num_partitions == 1) {
        return;
    }
    combine_direct_partials<scalar_t, HEAD_SIZE>(out, out_tmp, batch_idx, head_idx, num_heads,
                                                 balanced_seq_len_tile, num_partitions, shared_mem);
}


// The device compilation must see the launch code too, otherwise no device code is
// generated for the template kernels this arch uses.
template <typename scalar_t, int HEAD_SIZE_V, int BLOCK_SIZE, bool DIRECT, int CTAS_PER_CU, bool LONG_SINGLE_STREAM, bool RESIDENT_CAP, bool ONE_PAGE_SLICE>
void launch_paged_attention_combine(scalar_t *out, scalar_t *out_tmp, int *seq_lens, int balanced_seq_len_tile,
                                    int num_heads, int batch, cudaStream_t stream)
{
    using Shape = CombineDirectShape<scalar_t, HEAD_SIZE_V>;
    const dim3 reduce_grid_size(num_heads, batch);
    const dim3 reduce_block_size(256);
    if (DIRECT) {
        const int smem_size = (Shape::RED_FLOATS + 8 + balanced_seq_len_tile) * sizeof(float);
        paged_attention_combine_direct<scalar_t, HEAD_SIZE_V, BLOCK_SIZE, CTAS_PER_CU, LONG_SINGLE_STREAM, RESIDENT_CAP, ONE_PAGE_SLICE>
            <<<reduce_grid_size, reduce_block_size, smem_size, stream>>>(out, out_tmp, seq_lens, balanced_seq_len_tile, num_heads);
    } else {
        // 16-bit KV merges partitions with this architecture's own vectorized
        // reduction; the generic kernel keeps the generic one.
        const int smem_size = (balanced_seq_len_tile * 2 + 4 * HEAD_SIZE_V + 4) * sizeof(float);
        qfix::paged_attention_combine_parallel<scalar_t, HEAD_SIZE_V, BLOCK_SIZE>
            <<<reduce_grid_size, reduce_block_size, smem_size, stream>>>(out, out_tmp, seq_lens, balanced_seq_len_tile, num_heads);
    }
}

// Separate combine for the long-sequence exit path, used when merging inside the
// launch is not possible; defined at the end of this file. Returning false selects
// the original combine kernel. stream is passed as a void*.

} // namespace bhsd
} // namespace pa_gfx936
#endif

#endif // PAGED_ATTENTION_GFX936_COMBINE_H
