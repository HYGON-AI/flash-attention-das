// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_GFX936_PIPELINE_H
#define PAGED_ATTENTION_GFX936_PIPELINE_H

#include "paged_attention_policy.h"
#include "paged_attention_qk_gemm.h"
#include "paged_attention_pv_gemm.h"
#include "../paged_attention_query_deal.h"

// gfx936 BHSD pipeline: this architecture's reductions, softmax rescale and
// epilogue, plus the direct FP8 page and page-slice loops.
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
namespace pa_gfx936 {
namespace bhsd {

// The uploaded BHSD implementation also passes a first-page optimization hint.
// This project's common header has the original five-argument helper; forwarding
// preserves its computation (the first-page accumulator is initialized to zero).
// The direct E5M2 path below has its own softmax and does not call this overload.
template <int Mloop, int HEAD_SIZE_V, int BLOCK_SIZE>
__device__ __forceinline__ void softmax_rescale_o(
    float4_t scores[Mloop][BLOCK_SIZE / 16], float scores_max[Mloop],
    float scores_sum[Mloop], float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
    float softmax_scale_log2, bool /*has_previous_page*/)
{
    softmax_rescale_o<Mloop, HEAD_SIZE_V, BLOCK_SIZE>(
        scores, scores_max, scores_sum, acc_o, softmax_scale_log2);
}

// Only gfx936 math changes; all unchanged helpers come from the common header.
namespace qfix {
using ::__shfl_xor_tmp;
using ::__shfl_swap16;
using ::scale_apply_exp2;
using ::get_valid_num_partitions;
using ::to_float;
using ::from_float;

using ::__shfl_xor_tmp;
using ::__shfl_swap16;
using ::scale_apply_exp2;
using ::get_valid_num_partitions;
using ::to_float;
using ::from_float;
template <int Mloop, int BLOCK_SIZE>
__forceinline__ __device__ void reduce_max(float4_t scores[Mloop][BLOCK_SIZE / 16],
                                            float scores_max[Mloop],
                                            float scores_max_cur[Mloop]
                                          )
{
    for(int m = 0;m < Mloop;m++){
        float4_t partial = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        for(int i = 0;i < (BLOCK_SIZE / 16);i++){
            for(int j = 0;j < 4;j++){
                partial[j] = MAX_T(partial[j], (scores[m][i])[j]);
            }
        }
        float max = MAX_T(MAX_T(partial[0], partial[1]), MAX_T(partial[2], partial[3]));

        // Max across threads, which groups lanes 0, 16, 32 and 48 together.
        // Say t0, t16, t32 and t48 hold 0, 1, 2 and 3:
        // after __shfl_xor_tmp(max, 32) the values are 2 3 2 3,
        // and after __shfl_swap16(max) they are 3 3 3 3.
        max = MAX_T(max, __shfl_xor_tmp(max, 32));
        max = MAX_T(max, __shfl_swap16(max));

        scores_max_cur[m] = MAX_T(max, scores_max[m]);
    }

    return;
}

template <int Mloop, int BLOCK_SIZE>
__forceinline__ __device__ void reduce_sum(float4_t scores[Mloop][BLOCK_SIZE / 16],
                                            float scores_sum_cur[Mloop]
                                          )
{
    for(int m = 0;m < Mloop;m++){
        float4_t partial = {scores_sum_cur[m], 0.0f, 0.0f, 0.0f};
        for(int i = 0;i < (BLOCK_SIZE / 16);i++){
            partial += scores[m][i];
        }
        scores_sum_cur[m] = (partial[0] + partial[1]) + (partial[2] + partial[3]);

        scores_sum_cur[m] += __shfl_xor_tmp(scores_sum_cur[m], 32);
        scores_sum_cur[m] += __shfl_swap16(scores_sum_cur[m]);
    }
    return;
}

template <int Mloop, int HEAD_SIZE_V, int BLOCK_SIZE>
__forceinline__ __device__ void softmax_rescale_o(float4_t scores[Mloop][BLOCK_SIZE / 16],
                                                  float scores_max[Mloop],
                                                  float scores_sum[Mloop],
                                                  float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                  float softmax_scale_log2,
                                                  bool has_previous_page = true
                                                )
{
    float scores_max_cur[Mloop];

    // scores_max: old_max, scores_max_cur: new_max
    reduce_max<Mloop, BLOCK_SIZE>(scores, scores_max, scores_max_cur);

    // Small accumulator tiles retain the original straight-line scaling.
    // Larger tiles can amortize the conditional scaling control flow.
    if constexpr (Mloop * HEAD_SIZE_V < 256) {
    for(int m = 0;m < Mloop;m++){
        float scores_max_cur_reg = (scores_max_cur[m] == -INFINITY) ? 0.0f : scores_max_cur[m];
        // scores_scale = 2^((max_old - max_new) * softmax_scale_log2) = e^((max_old - max_new) * softmax_scale)
        float scores_scale = __builtin_amdgcn_exp2f((scores_max[m] - scores_max_cur_reg) * softmax_scale_log2);
        // scores_sum = scores_sum * scores_scale, i.e.
        // d(i-1) = d(i-1) * e^((m(i-1) - m(i)) * softmax_scale)
        scores_sum[m] *= scores_scale;

        // i.e. O(i-1) = O(i-1) * e^((m(i-1) - m(i)) * softmax_scale)
        // The first page starts from a zero output accumulator.
        if (has_previous_page) {
        for(int i = 0;i < (HEAD_SIZE_V / 16);i++){
            (acc_o[m][i])[0] *= scores_scale;
            (acc_o[m][i])[1] *= scores_scale;
            (acc_o[m][i])[2] *= scores_scale;
            (acc_o[m][i])[3] *= scores_scale;
        }
        }
    }
    } else {
    for(int m = 0;m < Mloop;m++){
        float scores_max_cur_reg = (scores_max_cur[m] == -INFINITY) ? 0.0f : scores_max_cur[m];
        // Equal running maxima give an exact unit rescaling factor.
        // Keep the all-masked case on the original zero-rescaling path.
        // Branching is worthwhile only when the output accumulator is large.
        // The caller passes false only for a zero-initialized first page.
        if (has_previous_page &&
            (scores_max[m] != scores_max_cur_reg)) {
            float scores_scale = __builtin_amdgcn_exp2f(
                (scores_max[m] - scores_max_cur_reg) * softmax_scale_log2);
            scores_sum[m] *= scores_scale;
            {
                for (int i = 0; i < HEAD_SIZE_V / 16; i++) {
                    acc_o[m][i] *= scores_scale;
                }
            }
        }
    }
    }
    // Exponentiate scores, i.e. e^(xi[j] - m(i))
    // S = 2^(S * softmax_scale_log2 - max_current * softmax_scale_log2) = e^(S * softmax_scale - max_current * softmax_scale)
    scale_apply_exp2<Mloop, BLOCK_SIZE>(scores, scores_max_cur, softmax_scale_log2);

    float scores_sum_cur[Mloop];
    for(int m = 0;m < Mloop;m++){
      scores_sum_cur[m] = 0.0f;
    }

    // scores_sum: old_sum, scores_sum_cur: new_sum
    // Each thread's scores_sum_cur ends up holding the sum of its row.
    reduce_sum<Mloop, BLOCK_SIZE>(scores, scores_sum_cur);

    // update sum and max
    for(int m = 0;m < Mloop;m++){
        // i.e. d(i) = d(i-1) * e^((m(i-1) - m(i)) * softmax_scale)
        //             + row_sum(e^((S - max_current) * softmax_scale))
        scores_sum[m] += scores_sum_cur[m];

        scores_max[m] = scores_max_cur[m];
    }

    return;
}

template <int Mloop, int HEAD_SIZE_V, int NUM_WARPS>
__device__ __forceinline__  void epilogue_rescale_acco(
                                float scores_max[Mloop],
                                float scores_sum[Mloop],
                                float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                float scores_max_new[Mloop],
                                float scores_sum_new[Mloop],
                                float *smem_max,
                                float *smem_sum,
                                float scale_softmax_log2,
                                int warp_id,
                                int num_heads,
                                int num_kv_heads
                            )
{
    int lane_id = threadIdx.x % WARP_SIZE;
    // online softmax across warps
    // max/sum register -> lds
    int scale_row = lane_id & 15;
    int scale_col = lane_id >> 4;
    int seqlen_q_per_kv_head = num_heads / num_kv_heads;
    for(int m = 0;m < Mloop;m++){
        int row = m * 16 + scale_row;
        if(row < seqlen_q_per_kv_head){
            // while row is in range
            // smem_max has the shape (REUSE_KV_TIMES, NUM_WARPS), row major
            // smem_sum has the shape (REUSE_KV_TIMES, NUM_WARPS), row major
            if(0 == scale_col){
                smem_max[row * NUM_WARPS + warp_id] = scores_max[m];
                smem_sum[row * NUM_WARPS + warp_id] = scores_sum[m];
            }
        }
    }
    __syncthreads();

    // Max and sum are immutable after the producer barrier above.
    // Load each four-wave row once; no barrier is needed between these reads.
    #pragma unroll
    for (int m = 0; m < Mloop; ++m) {
        const int row = m * 16 + scale_row;
        scores_max_new[m] = -INFINITY;
        scores_sum_new[m] = 0.f;
        if (row < seqlen_q_per_kv_head) {
            using warp_values = __attribute__((__vector_size__(NUM_WARPS * sizeof(float)))) float;
            const warp_values maxima = *reinterpret_cast<const warp_values *>(smem_max + row * NUM_WARPS);
            const warp_values sums = *reinterpret_cast<const warp_values *>(smem_sum + row * NUM_WARPS);
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) scores_max_new[m] = MAX_T(scores_max_new[m], maxima[w]);
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                scores_sum_new[m] += sums[w] * __builtin_amdgcn_exp2f((maxima[w] - scores_max_new[m]) * scale_softmax_log2);
            }
        }
    }
    // All waves must finish reading max/sum before output reduction reuses LDS.
    __syncthreads();

    // rescale acc_o
    for(int m = 0;m < Mloop;m++){
        int row = m * 16 + scale_row;
        float acc_rescale = 1.0f / (scores_sum_new[m] + 1e-6f);
        if(row < seqlen_q_per_kv_head){
            for(int i = 0;i < HEAD_SIZE_V / 16;i++){
              // smem_max and scores_max_new are raw maxima, so this
              // __builtin_amdgcn_exp2f has to multiply by scale_softmax_log2.
                acc_o[m][i] *=  __builtin_amdgcn_exp2f((scores_max[m] - scores_max_new[m]) * scale_softmax_log2) * acc_rescale;
            }
        }
    }
    return;
}
} // namespace qfix

template <typename scalarx8_t, typename scalarx4_t, typename scalar_t, int Mloop, int HEAD_SIZE, int HEAD_SIZE_V,
          int BLOCK_SIZE, int Q_LDS_PAD, bool is_query_fp16, typename ScoreMask>
__device__ __forceinline__ void direct_fp8_slice(
                                                 uint32_t k_raw[HEAD_SIZE / 64][4], uint32_t v_raw[4][HEAD_SIZE_V / 64],
                                                 int block_idx, bool first_page, int warp_id, int v_token_stride,
                                                 const scalar_t *smem_q, int seqlen_q_per_kv_head,
                                                 int valid_seqlen_kv, float scale_softmax_log2,
                                                 float scores_max[Mloop], float scores_sum[Mloop],
                                                 float4_t acc_o[Mloop][HEAD_SIZE_V / 16], ScoreMask &score_mask)
{
    constexpr int NW = HEAD_SIZE_V / 64;
    const int lane_id = threadIdx.x % WARP_SIZE;
    float4_t s_reg[Mloop][1];
    qk_fp8_slice<scalarx8_t, scalarx4_t, scalar_t, Mloop, HEAD_SIZE, Q_LDS_PAD, is_query_fp16>(
        k_raw, smem_q, seqlen_q_per_kv_head, s_reg);

    const int token_base = block_idx * BLOCK_SIZE + 16 * warp_id;
    const bool partial_page = token_base + 15 >= valid_seqlen_kv;
    if (partial_page) {
        #pragma unroll
        for (int m = 0; m < Mloop; ++m) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (token_base + (lane_id >> 4) + 4 * j >= valid_seqlen_kv) (s_reg[m][0])[j] = -INFINITY;
            }
        }
    }
    score_mask(s_reg, token_base, 0, 1, 4);

    direct_softmax<Mloop, HEAD_SIZE_V, 1>(s_reg, scores_max, scores_sum, acc_o, scale_softmax_log2, first_page);

    half4_v p_reg[Mloop];
    #pragma unroll
    for (int m = 0; m < Mloop; ++m) {
        p_reg[m] = {(_Float16)(s_reg[m][0])[0], (_Float16)(s_reg[m][0])[1],
                    (_Float16)(s_reg[m][0])[2], (_Float16)(s_reg[m][0])[3]};
    }
    if (partial_page) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (token_base + (lane_id >> 4) + 4 * j >= valid_seqlen_kv) {
                #pragma unroll
                for (int w = 0; w < NW; ++w) v_raw[j][w] = 0;
            }
        }
    }
    pv_fp8_tile_f16<Mloop, HEAD_SIZE_V>(v_raw, p_reg, acc_o);
}

// Handles one page. With PREFETCH true the data of the next page is issued once a
// slot has been consumed, and no load sits inside a branch, so the s_waitcnt the
// compiler inserts waits on exactly the matching slot.
template <bool PREFETCH, typename scalarx8_t, typename scalarx4_t, typename scalar_t, int Mloop, int HEAD_SIZE, int HEAD_SIZE_V,
          int BLOCK_SIZE, int Q_LDS_PAD, bool is_query_fp16, typename ScoreMask>
__device__ __forceinline__ void direct_fp8_page(buffer_rsrc_t k_page, buffer_rsrc_t v_page,
                                                buffer_rsrc_t k_next, buffer_rsrc_t v_next,
                                                int k_lane_offset, int v_lane_offset,
                                                uint32_t k_slot[DirectFp8Config<HEAD_SIZE, HEAD_SIZE_V, Mloop>::K_AHEAD][4][4],
                                                uint32_t v_slot[DirectFp8Config<HEAD_SIZE, HEAD_SIZE_V, Mloop>::V_AHEAD][4][HEAD_SIZE_V / 64],
                                                int block_idx, bool first_page, int k_token_stride, int v_token_stride,
                                                const scalar_t *smem_q, int seqlen_q_per_kv_head,
                                                int valid_seqlen_kv, float scale_softmax_log2,
                                                float scores_max[Mloop], float scores_sum[Mloop],
                                                float4_t acc_o[Mloop][HEAD_SIZE_V / 16], ScoreMask &score_mask)
{
    using Cfg = DirectFp8Config<HEAD_SIZE, HEAD_SIZE_V, Mloop>;
    constexpr int KA = Cfg::K_AHEAD;
    constexpr int VA = Cfg::V_AHEAD;
    constexpr int K_CHUNKS = Cfg::K_CHUNKS;
    constexpr int V_TILES = BLOCK_SIZE / 16;
    const int lane_id = threadIdx.x % WARP_SIZE;

    float4_t s_reg[Mloop][V_TILES];
    #pragma unroll
    for (int m = 0; m < Mloop; ++m) {
        #pragma unroll
        for (int i = 0; i < V_TILES; ++i) s_reg[m][i] = {0.0f, 0.0f, 0.0f, 0.0f};
    }
    scalarx8_t q_pair[2][Mloop][2];
    #pragma unroll
    for (int c = 0; c < K_CHUNKS; ++c) {
        if constexpr (KSlotMap<HEAD_SIZE, Mloop>::PAIRED) {
            if (c % 2 == 0) {
                load_q_fp8_chunk<scalarx8_t, scalar_t, Mloop, HEAD_SIZE, Q_LDS_PAD>(smem_q, 2 * (c / 2), seqlen_q_per_kv_head, q_pair[0]);
                load_q_fp8_chunk<scalarx8_t, scalar_t, Mloop, HEAD_SIZE, Q_LDS_PAD>(smem_q, 2 * (c / 2) + 1, seqlen_q_per_kv_head, q_pair[1]);
            }
        }
        qk_fp8_chunk<scalarx8_t, scalarx4_t, scalar_t, Mloop, HEAD_SIZE, Q_LDS_PAD, is_query_fp16>(
            k_slot[c % KA], smem_q, c, seqlen_q_per_kv_head, s_reg, q_pair);
        if (c + KA < K_CHUNKS) {
            load_k_fp8_chunk<HEAD_SIZE, Mloop>(k_page, k_lane_offset, k_token_stride, c + KA, k_slot[c % KA]);
        } else if constexpr (PREFETCH) {
            load_k_fp8_chunk<HEAD_SIZE, Mloop>(k_next, k_lane_offset, k_token_stride, c + KA - K_CHUNKS, k_slot[c % KA]);
        }
    }

    const bool partial_page = (block_idx + 1) * BLOCK_SIZE > valid_seqlen_kv;
    if (partial_page) {
        #pragma unroll
        for (int m = 0; m < Mloop; ++m) {
            #pragma unroll
            for (int i = 0; i < V_TILES; ++i) {
                const int token_idx = block_idx * BLOCK_SIZE + i + (lane_id >> 4) * 4;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (token_idx + j * 16 >= valid_seqlen_kv) (s_reg[m][i])[j] = -INFINITY;
                }
            }
        }
    }
    score_mask(s_reg, block_idx * BLOCK_SIZE, 1, 4, 16);

    direct_softmax<Mloop, HEAD_SIZE_V, V_TILES>(s_reg, scores_max, scores_sum, acc_o, scale_softmax_log2, first_page);

    half4_v p_reg[V_TILES][Mloop];
    #pragma unroll
    for (int m = 0; m < Mloop; ++m) {
        #pragma unroll
        for (int t = 0; t < V_TILES; ++t) {
            p_reg[t][m] = {(_Float16)(s_reg[m][0])[t], (_Float16)(s_reg[m][1])[t],
                           (_Float16)(s_reg[m][2])[t], (_Float16)(s_reg[m][3])[t]};
        }
    }

    #pragma unroll
    for (int t = 0; t < V_TILES; ++t) {
        uint32_t (&raw)[4][Cfg::V_NW] = v_slot[t % VA];
        if (partial_page) {
            // V of tokens past the effective length may hold arbitrary bytes;
            // zero them to avoid 0 * NaN.
            const int token_idx = block_idx * BLOCK_SIZE + t * 16 + (lane_id >> 4) * 4;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (token_idx + k >= valid_seqlen_kv) {
                    #pragma unroll
                    for (int w = 0; w < Cfg::V_NW; ++w) raw[k][w] = 0;
                }
            }
        }
        pv_fp8_tile_f16<Mloop, HEAD_SIZE_V>(raw, p_reg[t], acc_o);
        if (t + VA < V_TILES) {
            load_v_fp8_tile<HEAD_SIZE_V>(v_page, v_lane_offset, v_token_stride, t + VA, raw);
        } else if constexpr (PREFETCH) {
            load_v_fp8_tile<HEAD_SIZE_V>(v_next, v_lane_offset, v_token_stride, t + VA - V_TILES, raw);
        }
    }
}

// Regular mode: each warp takes the pages partition_idx + warp_id * P and then
// advances by 4P every step.
// Row-split mode: the four warps take different tokens of the same page for
// partition_idx, partition_idx + P, and so on.
// q_commit writes Q to LDS and synchronizes after the first page's loads have been
// issued, returning the reciprocal of Q's scaling in LDS relative to the original
// value; the softmax scale is multiplied by it. score_mask applies the alibi and
// causal masks.
template <typename scalarx8_t, typename scalarx4_t, typename scalar_t, int Mloop, int HEAD_SIZE, int HEAD_SIZE_V,
          int BLOCK_SIZE, int Q_LDS_PAD, bool is_query_fp16, typename QCommit, typename ScoreMask>
__device__ __forceinline__ void direct_fp8_page_loop(const uint8_t *k_base, const uint8_t *v_base,
                                                     int k_block_stride, int v_block_stride,
                                                     const int *block_table, int partition_idx, int num_partitions,
                                                     int warp_id, bool slice_mode, int end_block, int num_kv_heads,
                                                     const scalar_t *smem_q, int seqlen_q_per_kv_head,
                                                     int valid_seqlen_kv, float scale_softmax_log2,
                                                     float scores_max[Mloop], float scores_sum[Mloop],
                                                     float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                     QCommit q_commit, ScoreMask score_mask)
{
    static_assert(BLOCK_SIZE == 64, "direct FP8 path assumes 64-token pages");
    using Cfg = DirectFp8Config<HEAD_SIZE, HEAD_SIZE_V, Mloop>;
    constexpr int KA = Cfg::K_AHEAD;
    constexpr int VA = Cfg::V_AHEAD;
    const int k_token_stride = HEAD_SIZE;
    const int v_token_stride = HEAD_SIZE_V;
    const int first_block = slice_mode ? partition_idx : partition_idx + warp_id * num_partitions;
    const int page_stride = slice_mode ? num_partitions : 4 * num_partitions;
    const int num_pages = first_block < end_block ? DIVIDE_ROUND_UP(end_block - first_block, page_stride) : 0;

    // A warp with no page reads physical block 0, which is always valid, so the
    // first page's loads stay out of a branch.
    const int first_entry = block_table[MAX_T(MIN_T(first_block, end_block - 1), 0)];
    const int64_t first_physical = num_pages > 0 ? static_cast<int64_t>(first_entry) : 0;
    buffer_rsrc_t k_page = make_page_rsrc(k_base + first_physical * k_block_stride);
    buffer_rsrc_t v_page = make_page_rsrc(v_base + first_physical * v_block_stride);

    // In row-split mode a block handles at most two pages, so it does not prefetch
    // across pages and keeps a single loop body to bound code size.
    if (__builtin_expect(slice_mode, 0)) {
        const int k_lane_offset = k_fp8_slice_lane_offset(k_token_stride, warp_id);
        const int v_lane_offset = v_fp8_slice_lane_offset<HEAD_SIZE_V>(v_token_stride, warp_id);
        uint32_t k_raw[Cfg::K_CHUNKS][4];
        uint32_t v_raw[4][Cfg::V_NW];
        load_k_fp8_slice<HEAD_SIZE>(k_page, k_lane_offset, k_raw);
        load_v_fp8_slice<HEAD_SIZE_V>(v_page, v_lane_offset, v_token_stride, v_raw);
        const float committed_q_scale = q_commit();
        const bool q_bf16 = committed_q_scale < 0.0f;
        scale_softmax_log2 *= fabsf(committed_q_scale);
        auto run_pages = [&](auto query_scalar) {
            using page_scalar_t = decltype(query_scalar);
            using page_x8_t = __attribute__((__vector_size__(8 * sizeof(page_scalar_t)))) page_scalar_t;
            using page_x4_t = __attribute__((__vector_size__(4 * sizeof(page_scalar_t)))) page_scalar_t;
            int block_idx = first_block;
        for (int p = 0; p < num_pages; ++p) {
            if (p > 0) {
                const int64_t physical_block_number = static_cast<int64_t>(block_table[block_idx]);
                load_k_fp8_slice<HEAD_SIZE>(make_page_rsrc(k_base + physical_block_number * k_block_stride), k_lane_offset, k_raw);
                load_v_fp8_slice<HEAD_SIZE_V>(make_page_rsrc(v_base + physical_block_number * v_block_stride), v_lane_offset,
                                              v_token_stride, v_raw);
            }
            direct_fp8_slice<page_x8_t, page_x4_t, page_scalar_t, Mloop, HEAD_SIZE, HEAD_SIZE_V, BLOCK_SIZE, Q_LDS_PAD, std::is_same<page_scalar_t, _Float16>::value>(
                k_raw, v_raw, block_idx, p == 0, warp_id, v_token_stride, reinterpret_cast<const page_scalar_t *>(smem_q), seqlen_q_per_kv_head, valid_seqlen_kv,
                scale_softmax_log2, scores_max, scores_sum, acc_o, score_mask);
            block_idx += page_stride;
        }
        };
        if (q_bf16) run_pages(uint16_t{});
        else run_pages(scalar_t{});
        direct_softmax_finish<Mloop>(scores_sum);
        return;
    }

    const int k_lane_offset = k_fp8_lane_offset(k_token_stride);
    const int v_lane_offset = v_fp8_lane_offset<HEAD_SIZE_V>(v_token_stride);
    uint32_t k_slot[KA][4][4];
    uint32_t v_slot[VA][4][Cfg::V_NW];
    #pragma unroll
    for (int c = 0; c < KA; ++c) load_k_fp8_chunk<HEAD_SIZE, Mloop>(k_page, k_lane_offset, k_token_stride, c, k_slot[c]);
    #pragma unroll
    for (int t = 0; t < VA; ++t) load_v_fp8_tile<HEAD_SIZE_V>(v_page, v_lane_offset, v_token_stride, t, v_slot[t]);
    const float committed_q_scale = q_commit();
    const bool q_bf16 = committed_q_scale < 0.0f;
    scale_softmax_log2 *= fabsf(committed_q_scale);

    auto run_pages = [&](auto query_scalar) {
        using page_scalar_t = decltype(query_scalar);
        using page_x8_t = __attribute__((__vector_size__(8 * sizeof(page_scalar_t)))) page_scalar_t;
        using page_x4_t = __attribute__((__vector_size__(4 * sizeof(page_scalar_t)))) page_scalar_t;
        int block_idx = first_block;
    for (int p = 0; p + 1 < num_pages; ++p) {
        const int64_t next_physical = static_cast<int64_t>(block_table[block_idx + page_stride]);
        const buffer_rsrc_t k_next = make_page_rsrc(k_base + next_physical * k_block_stride);
        const buffer_rsrc_t v_next = make_page_rsrc(v_base + next_physical * v_block_stride);
        direct_fp8_page<true, page_x8_t, page_x4_t, page_scalar_t, Mloop, HEAD_SIZE, HEAD_SIZE_V, BLOCK_SIZE, Q_LDS_PAD, std::is_same<page_scalar_t, _Float16>::value>(
            k_page, v_page, k_next, v_next, k_lane_offset, v_lane_offset, k_slot, v_slot, block_idx, p == 0, k_token_stride, v_token_stride,
            reinterpret_cast<const page_scalar_t *>(smem_q), seqlen_q_per_kv_head, valid_seqlen_kv, scale_softmax_log2, scores_max, scores_sum, acc_o, score_mask);
        k_page = k_next;
        v_page = v_next;
        block_idx += page_stride;
    }
    if (num_pages > 0) {
        direct_fp8_page<false, page_x8_t, page_x4_t, page_scalar_t, Mloop, HEAD_SIZE, HEAD_SIZE_V, BLOCK_SIZE, Q_LDS_PAD, std::is_same<page_scalar_t, _Float16>::value>(
            k_page, v_page, k_page, v_page, k_lane_offset, v_lane_offset, k_slot, v_slot, block_idx, num_pages == 1, k_token_stride, v_token_stride,
            reinterpret_cast<const page_scalar_t *>(smem_q), seqlen_q_per_kv_head, valid_seqlen_kv, scale_softmax_log2, scores_max, scores_sum, acc_o, score_mask);
    }
    };
    if (q_bf16) run_pages(uint16_t{});
    else run_pages(scalar_t{});
    direct_softmax_finish<Mloop>(scores_sum);
}

// ---------------------------------------------------------------------------

// ---- Epilogue of the direct-load path ----
//  Every warp writes its row max/sum to LDS separate from the Q and reduction areas.
//  After one sync each warp computes the global max/sum and scales acc_o, which at
//  the same time confirms that all warps have finished reading Q. The results of the
//  four warps are then accumulated in LDS in 16x64 tiles.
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
    // This also guarantees every warp has finished reading Q, so the reduction area
    // can reuse Q's LDS.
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

} // namespace bhsd
} // namespace pa_gfx936
#endif

#endif // PAGED_ATTENTION_GFX936_PIPELINE_H
