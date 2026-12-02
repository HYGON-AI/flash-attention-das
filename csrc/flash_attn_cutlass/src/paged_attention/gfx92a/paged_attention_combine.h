// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_GFX92A_COMBINE_H
#define PAGED_ATTENTION_GFX92A_COMBINE_H

#include "../paged_attention_common.h"

namespace pa_gfx92a
{
namespace direct
{

// Defined by paged_attention_pipeline.h. The headers do not include each other.
__device__ __forceinline__ float direct_exp_difference(float a, float b, float scale);
__device__ __forceinline__ void lds_barrier();

// Preserve the old direct PV accumulator's interleaved channel order. This
// helper must not be applied to the outer generic PV accumulator layout.
// Each lane writes 16 floats, mapping acc_o's interleaved channels back onto the
// 64-column groups of smem_reduce.
template <int Mloop, int HEAD_SIZE_V>
__device__ __forceinline__ void store_direct_v_acc_group(float *row_ptr, const float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                         int tile_row, int tile_col, int acc_col)
{
    if constexpr (HEAD_SIZE_V == 192) {
        // Segmented channel order: segment tile_col (64 channels) is
        // acc_o[m][4 tile_col + q], and its j-th element is channel
        // 64 tile_col + 4 (4j + acc_col) + q.
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const float4_t value = {(acc_o[tile_row][4 * tile_col + 0])[jj], (acc_o[tile_row][4 * tile_col + 1])[jj],
                                    (acc_o[tile_row][4 * tile_col + 2])[jj], (acc_o[tile_row][4 * tile_col + 3])[jj]};
            *reinterpret_cast<float4_t *>(row_ptr + 4 * acc_col + 16 * jj) = value;
        }
        return;
    }
    constexpr int CH = HEAD_SIZE_V / 16;
    constexpr int NJ = 16 / CH;
    #pragma unroll
    for (int jj = 0; jj < NJ; ++jj) {
        const int j = tile_col * NJ + jj;
        #pragma unroll
        for (int q4 = 0; q4 < CH / 4; ++q4) {
            const float4_t value = {(acc_o[tile_row][q4 * 4 + 0])[j], (acc_o[tile_row][q4 * 4 + 1])[j],
                                    (acc_o[tile_row][q4 * 4 + 2])[j], (acc_o[tile_row][q4 * 4 + 3])[j]};
            *reinterpret_cast<float4_t *>(row_ptr + CH * acc_col + 4 * CH * jj + 4 * q4) = value;
        }
    }
}

// ---- Epilogue of the direct-load path ----
//  Each warp writes its row max/sum into LDS held separate from the Q and
//  reduction areas. After one sync every warp derives the global max/sum and
//  scales acc_o, which also confirms that all warps have finished reading Q. The
//  four warps' results are then accumulated in LDS in 16x64 tiles.
template <int Mloop, int HEAD_SIZE_V, int NUM_WARPS>
struct DirectEpilogueShape {
    static constexpr int TILE_FLOATS = 16 * (64 + 4);                  // 16x64 tile per warp, rows padded by 4
    static constexpr int RED_BYTES = NUM_WARPS * TILE_FLOATS * static_cast<int>(sizeof(float));
    static constexpr int meta_offset(int q_bytes)
    {
        return (((q_bytes > RED_BYTES ? q_bytes : RED_BYTES) + 15) / 16) * 16;
    }
    static constexpr int smem_bytes(int q_bytes, int max_rows)
    {
        return meta_offset(q_bytes) + max_rows * NUM_WARPS * 2 * static_cast<int>(sizeof(float));
    }
};

template <int Mloop, int HEAD_SIZE_V, int NUM_WARPS, int Q_BYTES, typename StoreO, typename StoreMeta>
__device__ __forceinline__ void direct_epilogue(float scores_max[Mloop], float scores_sum[Mloop],
                                                float4_t acc_o[Mloop][HEAD_SIZE_V / 16], char *shared_mem,
                                                int rows, int warp_id, float scale_softmax_log2,
                                                StoreO &store_o, StoreMeta &store_meta)
{
    using Shape = DirectEpilogueShape<Mloop, HEAD_SIZE_V, NUM_WARPS>;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int acc_row = lane_id & 15;
    const int acc_col = lane_id >> 4;
    float *meta = reinterpret_cast<float *>(shared_mem + Shape::meta_offset(Q_BYTES));
    float *red = reinterpret_cast<float *>(shared_mem);
    using float2_v = float __attribute__((ext_vector_type(2)));

    #pragma unroll
    for (int m = 0; m < Mloop; ++m) {
        const int row = m * 16 + acc_row;
        if (row < rows && acc_col == 0) {
            *reinterpret_cast<float2_v *>(meta + (row * NUM_WARPS + warp_id) * 2) = {scores_max[m], scores_sum[m]};
        }
    }
    // Also guarantees that every warp has finished reading Q, so the reduction
    // area may reuse Q's LDS.
    lds_barrier();

    float row_max[Mloop];
    float row_sum[Mloop];
    #pragma unroll
    for (int m = 0; m < Mloop; ++m) {
        const int row = m * 16 + acc_row;
        row_max[m] = -INFINITY;
        row_sum[m] = 0.0f;
        if (row < rows) {
            float2_v values[NUM_WARPS];
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) values[w] = *reinterpret_cast<const float2_v *>(meta + (row * NUM_WARPS + w) * 2);
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) row_max[m] = MAX_T(row_max[m], values[w][0]);
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                row_sum[m] += values[w][1] * direct_exp_difference(values[w][0], row_max[m], scale_softmax_log2);
            }
            const float scale = direct_exp_difference(scores_max[m], row_max[m], scale_softmax_log2) / (row_sum[m] + 1e-6f);
            #pragma unroll
            for (int i = 0; i < HEAD_SIZE_V / 16; ++i) acc_o[m][i] *= scale;
        }
    }

    constexpr int num_16x64_tiles = Mloop * (HEAD_SIZE_V / 64);
    #pragma unroll
    for (int tile_idx = 0; tile_idx < num_16x64_tiles; ++tile_idx) {
        const int tile_idx_row = tile_idx / (HEAD_SIZE_V / 64);
        const int tile_idx_col = tile_idx % (HEAD_SIZE_V / 64);
        if (tile_idx > 0) lds_barrier();
        store_direct_v_acc_group<Mloop, HEAD_SIZE_V>(red + warp_id * Shape::TILE_FLOATS + acc_row * (64 + 4),
                                                     acc_o, tile_idx_row, tile_idx_col, acc_col);
        lds_barrier();
        const int out_r2g_row = threadIdx.x >> 4;
        const int out_r2g_col = threadIdx.x & 15;
        const int row = tile_idx_row * 16 + out_r2g_row;
        if (row < rows) {
            float4_t sums = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                sums += *reinterpret_cast<const float4_t *>(red + w * Shape::TILE_FLOATS + out_r2g_row * (64 + 4) + out_r2g_col * 4);
            }
            store_o(row, tile_idx_col * 64 + out_r2g_col * 4, sums);
        }
    }

    if (warp_id == 0 && acc_col == 0) {
        #pragma unroll
        for (int m = 0; m < Mloop; ++m) {
            const int row = m * 16 + acc_row;
            if (row < rows) store_meta(row, row_max[m], row_sum[m]);
        }
    }
}


// Restored from the former gfx92a direct combine: 256 threads issue 16-byte
// partial-output loads alongside the max/sum metadata loads.
template <typename scalar_t, int HEAD_SIZE>
struct DirectCombineShape {
    static constexpr int VEC = 8;                         // 8 b16 values per load
    static constexpr int TPR = HEAD_SIZE / VEC;           // threads per partition row
    static constexpr int ROWS = 256 / TPR;                // partitions covered per round
    static constexpr int MAX_LOADS = HEAD_SIZE > 128 ? 32 : 16;
    static constexpr int META_SLOTS = 2;                  // max/sum entries straight-lined per thread
    static constexpr int RED_FLOATS = ROWS * HEAD_SIZE;
    static_assert(sizeof(scalar_t) == 2, "direct combine requires 16-bit partial outputs");
    static_assert(HEAD_SIZE == 128 || HEAD_SIZE == 256, "direct combine geometry");
    static constexpr int smem_bytes(int partition_budget)
    {
        return (RED_FLOATS + 8 + partition_budget) * static_cast<int>(sizeof(float));
    }
};

template <typename scalar_t, int HEAD_SIZE, int NL, bool GROUPED = false>
__device__ __forceinline__ void combine_direct_body(scalar_t *__restrict__ out_head,
                                                    const scalar_t *__restrict__ tmp_out,
                                                    const float *__restrict__ exp_sums,
                                                    const float *__restrict__ max_logits,
                                                    int num_partitions, float *smem, bool write_out = true)
{
    using Shape = DirectCombineShape<scalar_t, HEAD_SIZE>;
    using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
    constexpr int ROWS = Shape::ROWS;
    constexpr int TPR = Shape::TPR;
    constexpr int VEC = Shape::VEC;
    const int tid = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const bool active = tid < ROWS * TPR;
    const int row = active ? tid / TPR : 0;
    const int col = active ? (tid % TPR) * VEC : 0;
    float *smem_red = smem;
    float *smem_scalar = smem_red + Shape::RED_FLOATS;
    float *smem_weight = smem_scalar + 8;

    // max/sum are issued together with the partial O; out-of-range entries read
    // the last valid partition and are then masked out with weight 0.
    float part_max[Shape::META_SLOTS];
    float part_sum[Shape::META_SLOTS];
    #pragma unroll
    for (int j = 0; j < Shape::META_SLOTS; ++j) {
        const int i = MIN_T(tid + j * 256, num_partitions - 1);
        part_max[j] = max_logits[i];
        part_sum[j] = exp_sums[i];
    }
    u32x4 values[NL];
    if constexpr (!GROUPED) {
        #pragma unroll
        for (int k = 0; k < NL; ++k) {
            const int p = MIN_T(row + k * ROWS, num_partitions - 1);
            values[k] = *reinterpret_cast<const u32x4 *>(tmp_out + p * HEAD_SIZE + col);
        }
    }

    float local_max = -INFINITY;
    #pragma unroll
    for (int j = 0; j < Shape::META_SLOTS; ++j) {
        if (tid + j * 256 < num_partitions) local_max = MAX_T(local_max, part_max[j]);
    }
    for (int i = tid + Shape::META_SLOTS * 256; i < num_partitions; i += 256) local_max = MAX_T(local_max, max_logits[i]);
    for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) local_max = MAX_T(local_max, __shfl_xor(local_max, mask));
    if (lane == 0) smem_scalar[warp] = local_max;
    lds_barrier();
    const float global_max = MAX_T(MAX_T(smem_scalar[0], smem_scalar[1]), MAX_T(smem_scalar[2], smem_scalar[3]));

    float local_sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < Shape::META_SLOTS; ++j) {
        const int i = tid + j * 256;
        if (i < num_partitions) {
            const float weight = part_sum[j] > 0.0f ? part_sum[j] * __builtin_amdgcn_exp2f(part_max[j] - global_max) : 0.0f;
            smem_weight[i] = weight;
            local_sum += weight;
        }
    }
    for (int i = tid + Shape::META_SLOTS * 256; i < num_partitions; i += 256) {
        const float s = exp_sums[i];
        const float weight = s > 0.0f ? s * __builtin_amdgcn_exp2f(max_logits[i] - global_max) : 0.0f;
        smem_weight[i] = weight;
        local_sum += weight;
    }
    for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) local_sum += __shfl_xor(local_sum, mask);
    if (lane == 0) smem_scalar[4 + warp] = local_sum;
    lds_barrier();
    const float inv_sum = __fdividef(1.0f, (smem_scalar[4] + smem_scalar[6]) + (smem_scalar[5] + smem_scalar[7]) + 1e-6f);

    float acc[VEC];
    #pragma unroll
    for (int e = 0; e < VEC; ++e) acc[e] = 0.0f;
    // GROUPED: when the partition count exceeds what the straight-lined instances
    // cover, loop over groups of NL loads.
    const int groups = GROUPED ? DIVIDE_ROUND_UP(num_partitions, NL * ROWS) : 1;
    for (int group = 0; group < groups; ++group) {
        if constexpr (GROUPED) {
            #pragma unroll
            for (int k = 0; k < NL; ++k) {
                const int p = MIN_T(row + (group * NL + k) * ROWS, num_partitions - 1);
                values[k] = *reinterpret_cast<const u32x4 *>(tmp_out + p * HEAD_SIZE + col);
            }
        }
        #pragma unroll
        for (int k = 0; k < NL; ++k) {
            const int p = row + (group * NL + k) * ROWS;
            const float weight = (active && p < num_partitions) ? smem_weight[p] : 0.0f;
            const scalar_t *v = reinterpret_cast<const scalar_t *>(&values[k]);
            #pragma unroll
            for (int e = 0; e < VEC; ++e) acc[e] += to_float(v[e]) * weight;
        }
    }
    if (active) {
        #pragma unroll
        for (int e = 0; e < VEC; e += 4) {
            *reinterpret_cast<float4_t *>(smem_red + row * HEAD_SIZE + col + e) = {acc[e], acc[e + 1], acc[e + 2], acc[e + 3]};
        }
    }
    lds_barrier();
    for (int c = tid; write_out && c < HEAD_SIZE; c += 256) {
        float sum = 0.0f;
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) sum += smem_red[r * HEAD_SIZE + c];
        scalar_t converted;
        from_float(converted, sum * inv_sum);
        out_head[c] = converted;
    }
}

// Pick a straight-lined instance by partition count to combine one head's
// partials. With write_out false it runs without storing, which warms the
// instruction cache.
template <typename scalar_t, int HEAD_SIZE>
__device__ __forceinline__ void combine_direct_head(scalar_t *__restrict__ out_head, const scalar_t *__restrict__ tmp_out,
                                                    const float *__restrict__ exp_sums, const float *__restrict__ max_logits,
                                                    int num_partitions, float *smem, bool write_out = true)
{
    using Shape = DirectCombineShape<scalar_t, HEAD_SIZE>;
    const int loads = DIVIDE_ROUND_UP(num_partitions, Shape::ROWS);
    if (loads <= 1) {
        combine_direct_body<scalar_t, HEAD_SIZE, 1>(out_head, tmp_out, exp_sums, max_logits, num_partitions, smem, write_out);
    } else if (loads <= 2) {
        combine_direct_body<scalar_t, HEAD_SIZE, 2>(out_head, tmp_out, exp_sums, max_logits, num_partitions, smem, write_out);
    } else if (loads <= 4) {
        combine_direct_body<scalar_t, HEAD_SIZE, 4>(out_head, tmp_out, exp_sums, max_logits, num_partitions, smem, write_out);
    } else if (loads <= 8) {
        combine_direct_body<scalar_t, HEAD_SIZE, 8>(out_head, tmp_out, exp_sums, max_logits, num_partitions, smem, write_out);
    } else if (loads <= 16) {
        combine_direct_body<scalar_t, HEAD_SIZE, 16>(out_head, tmp_out, exp_sums, max_logits, num_partitions, smem, write_out);
    } else if (Shape::MAX_LOADS == 32 && loads <= 32) {
        combine_direct_body<scalar_t, HEAD_SIZE, Shape::MAX_LOADS>(out_head, tmp_out, exp_sums, max_logits, num_partitions, smem, write_out);
    } else {
        combine_direct_body<scalar_t, HEAD_SIZE, Shape::MAX_LOADS, true>(out_head, tmp_out, exp_sums, max_logits, num_partitions, smem, write_out);
    }
}

// The physical partition budget is the allocation stride. Match the main
// kernel's Policy, because its valid partition count depends on slice mode.
template <typename scalar_t, int HEAD_SIZE, typename Policy>
__global__ __launch_bounds__(256, 1) void paged_attention_combine_direct(
    scalar_t *__restrict__ out, const scalar_t *__restrict__ out_tmp,
    const int *__restrict__ seq_lens, int partition_budget, int num_heads,
    int rowsplit_budget = 0)
{
    extern __shared__ char shared_mem[];
    const int batch_idx = blockIdx.y;
    const int head_idx = blockIdx.x;
    const int sequence_length = __builtin_amdgcn_readfirstlane(seq_lens[batch_idx]);
    const int partitions = Policy::num_partitions_length(sequence_length, partition_budget, rowsplit_budget);
    if (partitions <= 1) return; // The main kernel wrote the final output.

    const int64_t row = static_cast<int64_t>(batch_idx) * num_heads + head_idx;
    const int64_t offset = row * partition_budget;
    const float *exp_sums = reinterpret_cast<const float *>(out_tmp) + offset;
    const float *max_logits = reinterpret_cast<const float *>(out_tmp + max_tmp_offset) + offset;
    const scalar_t *tmp_out = out_tmp + out_tmp_offset + offset * HEAD_SIZE;
    combine_direct_head<scalar_t, HEAD_SIZE>(out + row * HEAD_SIZE, tmp_out,
        exp_sums, max_logits, partitions, reinterpret_cast<float *>(shared_mem));
}

// The store_o callback receives a normalized partition output. store_meta
// receives the RAW row maximum and the row sum; the caller scales the maximum
// by scale_softmax_log2 before writing the common partial metadata buffer.

} // namespace direct
} // namespace pa_gfx92a

#endif // PAGED_ATTENTION_GFX92A_COMBINE_H
