// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_GFX936_BSHD_E5_H
#define PAGED_ATTENTION_GFX936_BSHD_E5_H

#include "../paged_attention_common.h"
#include "../paged_attention_macros.h"
#include "../paged_attention_query_deal.h"
#include "../paged_attention_qk_gemm_bhsd.h"
#include "paged_attention_policy.h"
#include <type_traits>

// gfx936 BSHD paged attention for an E5M2 KV cache, direct page path.
// Main kernel, its partition merge and the launcher.
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)

namespace pa_gfx936 {
namespace bshd {
namespace e5 {

// This layout also supports 192 (3 K chunks); everything else matches
// DirectFp8ConfigBase.
template <int HEAD_SIZE, int HEAD_SIZE_V, int Mloop>
struct DirectFp8Config
    : DirectFp8ConfigBase<HEAD_SIZE, HEAD_SIZE_V, Mloop,
                          (HEAD_SIZE == 64 || HEAD_SIZE == 128 || HEAD_SIZE == 192 || HEAD_SIZE == 256) &&
                          (HEAD_SIZE_V == 64 || HEAD_SIZE_V == 128 || HEAD_SIZE_V == 192 || HEAD_SIZE_V == 256)> {};

// For the work decomposition see the note following DirectFp8ConfigBase in
// paged_attention_policy.h.
// ---- Partition budget for a variable-length batch (gfx936) ----
// total_tile is the per-group partition budget shared by the whole batch,
// CTAS_PER_CU * CU count / (kv_heads * q_tiles). Each sequence gets a share
// proportional to its page count, floor(pages * total_tile / total_pages), at least
// 1 and at most alloc_tile, which is the stride of the partial output. With batch 1
// or with sequences of equal length this equals own_tile = CTAS_PER_CU * CU count /
// (batch * kv_heads * q_tiles), the even split across the batch; when the lengths
// differ a long sequence gets more partitions instead of being held to 1/batch of
// the CUs. Whether LONG_SINGLE_STREAM halves the budget is decided once from the
// batch's average sequence - the same decision as per sequence when the lengths are
// equal - so that halving it for only some sequences cannot unbalance the load. The
// main kernel and the combine kernel use the same functions and so arrive at the
// same partition count.
struct DirectBatchBudget {
    long long total_pages;
    bool halve;
};

template <bool LONG_SINGLE_STREAM>
__device__ __forceinline__ DirectBatchBudget direct_batch_budget(const int *__restrict__ seq_lens, int batch, int total_tile,
                                                                 int seqlen_self)
{
    constexpr int MAIN_KERNEL_NUM_WARPS = 4;
    long long total;
    if (batch > 1) {
        // Every wave computes the batch-wide page total on its own, needing
        // neither LDS nor a block-wide sync.
        long long pages = 0;
        for (int b = threadIdx.x % WARP_SIZE; b < batch; b += WARP_SIZE) pages += DIVIDE_ROUND_UP(seq_lens[b], 64);
        #pragma unroll
        for (int m = WARP_SIZE / 2; m >= 1; m /= 2) pages += __shfl_xor(pages, m);
        total = (static_cast<long long>(__builtin_amdgcn_readfirstlane(static_cast<int>(pages >> 32))) << 32) |
                static_cast<unsigned int>(__builtin_amdgcn_readfirstlane(static_cast<int>(pages)));
    } else {
        total = DIVIDE_ROUND_UP(seqlen_self, 64);   // with batch 1 this is the sequence itself
    }
    const int avg_pages = static_cast<int>(MIN_T(static_cast<long long>(0x7fffffff), (total + batch - 1) / batch));
    const int avg_tile = MAX_T(1, total_tile / batch);
    DirectBatchBudget budget;
    budget.total_pages = total;
    budget.halve = LONG_SINGLE_STREAM && DIVIDE_ROUND_UP(avg_pages, MAIN_KERNEL_NUM_WARPS * MAX_T(1, avg_tile / 2)) > 4;
    return budget;
}

// Partition budget of a sequence holding 'pages' pages; different lanes may
// compute it for different sequences.
__device__ __forceinline__ int direct_tile_of(int pages, long long total_pages, int batch, int total_tile, int alloc_tile)
{
    if (batch <= 1 || total_pages <= 0) return MIN_T(total_tile, alloc_tile);
    const long long share = static_cast<long long>(pages) * total_tile / total_pages;
    return static_cast<int>(MAX_T(1ll, MIN_T(static_cast<long long>(alloc_tile), share)));
}

// The same decomposition rule as get_direct_num_partitions, with
// direct_batch_budget deciding whether LONG_SINGLE_STREAM halves the budget.
// Halving rounds up: for an odd budget - 5 per group when batch * kv_heads is large,
// for instance - rounding down would leave more than 1/5 of the CUs idle.
template <int CTAS_PER_CU>
__device__ __forceinline__ int direct_partitions_for_tile(int valid_num_block_pages, int tile, bool halve)
{
    constexpr int MAIN_KERNEL_NUM_WARPS = 4;
    if (use_direct_slice_mode<CTAS_PER_CU>(valid_num_block_pages, tile)) {
        return MAX_T(1, MIN_T(MAX_T(1, tile / CTAS_PER_CU), valid_num_block_pages));
    }
    if (halve) tile = MAX_T(1, (tile + 1) / 2);
    const int max_seq_len_tile = MAX_T(1, DIVIDE_ROUND_UP(valid_num_block_pages, MAIN_KERNEL_NUM_WARPS));
    if (max_seq_len_tile <= tile) {
        return max_seq_len_tile;
    }
    const int pages_per_warp = DIVIDE_ROUND_UP(valid_num_block_pages, MAIN_KERNEL_NUM_WARPS * tile);
    return DIVIDE_ROUND_UP(valid_num_block_pages, MAIN_KERNEL_NUM_WARPS * pages_per_warp);
}

// Row 'row' of the overflow area: the partitions by which each sequence exceeds
// own_tile are laid out in sequence order, and this resolves the row to its sequence
// index and partition index. It returns false past the total number of overflow
// partitions across all sequences. Every wave computes this on its own, through a
// prefix sum inside the wave, and agrees on the result wave-wide.
// Upper bound on the total overflow partitions, which is the host's row count for
// the overflow area: the budgets of the sequences that got more than own_tile sum to
// at most total_tile, so the total stays within total_tile - own_tile, and each
// sequence's overflow is itself at most min(alloc_tile, max pages per sequence) -
// own_tile.
template <int CTAS_PER_CU>
__device__ __forceinline__ bool direct_overflow_slot(const int *__restrict__ seq_lens, int batch, int row, int own_tile,
                                                     const DirectBatchBudget &budget, int total_tile, int alloc_tile,
                                                     int &batch_idx, int &partition_idx)
{
    const int lane = threadIdx.x % WARP_SIZE;
    int base = 0;
    for (int b0 = 0; b0 < batch; b0 += WARP_SIZE) {
        const int b = b0 + lane;
        int extra = 0;
        if (b < batch) {
            const int pages = DIVIDE_ROUND_UP(seq_lens[b], 64);
            const int tile = direct_tile_of(pages, budget.total_pages, batch, total_tile, alloc_tile);
            extra = MAX_T(0, direct_partitions_for_tile<CTAS_PER_CU>(pages, tile, budget.halve) - own_tile);
        }
        int incl = extra;
        #pragma unroll
        for (int d = 1; d < WARP_SIZE; d *= 2) {
            const int t = __shfl_up(incl, d);
            if (lane >= d) incl += t;
        }
        const int chunk_total = __builtin_amdgcn_readfirstlane(__shfl(incl, WARP_SIZE - 1));
        if (row < base + chunk_total) {
            // The first lane whose prefix sum exceeds row holds the sequence.
            const unsigned long long hit = __ballot(row < base + incl);
            const int first = __ffsll(static_cast<long long>(hit)) - 1;
            const int excl = __builtin_amdgcn_readfirstlane(__shfl(incl - extra, first));
            batch_idx = b0 + first;
            partition_idx = own_tile + (row - base - excl);
            return true;
        }
        base += chunk_total;
    }
    return false;
}

// Lane offset: the (lane >> 4)-th 16 bytes of token 4 * (lane & 15).
__device__ __forceinline__ int k_fp8_lane_offset(int token_stride)
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    return (lane_id & 15) * 4 * token_stride + (lane_id >> 4) * 16;
}

// The token group i (token 4 * (lane & 15) + i) and 64-byte chunk that load j of K
// slot slot maps to:
//  a paired slot covers two token groups x two adjacent chunks, so the two halves of
//  one 128-byte cache line are read by adjacent instructions - reading them several
//  instructions apart lowers DRAM efficiency. HEAD_SIZE == 128 is always paired;
//  HEAD_SIZE == 256 pairs when Mloop == 1, which leaves the mmac order of each S
//  accumulator unchanged, while Mloop >= 2 keeps the unpaired Q half-fragment path to
//  bound register use. Otherwise a slot is one chunk x four token groups. Either way
//  a page holds K_CHUNKS slots.
// Lane offset: starting at channel CH * (lane & 15) of token 4 * (lane >> 4).
template <int HEAD_SIZE_V>
__device__ __forceinline__ int v_fp8_lane_offset(int token_stride)
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    return (lane_id >> 4) * 4 * token_stride + (lane_id & 15) * (HEAD_SIZE_V / 16);
}

template <int HEAD_SIZE_V>
__device__ __forceinline__ void load_v_fp8_tile(buffer_rsrc_t v_page, int lane_offset, int token_stride, int tile,
                                                uint32_t raw[4][HEAD_SIZE_V / 64])
{
    constexpr int NW = HEAD_SIZE_V / 64;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const typename dword_vec<NW>::type value = raw_buffer_load_dwords<NW>(v_page, lane_offset, (tile * 16 + k) * token_stride);
        if constexpr (NW == 1) {
            raw[k][0] = value;
        } else {
            #pragma unroll
            for (int w = 0; w < NW; ++w) raw[k][w] = value[w];
        }
    }
}

// Decode four E5M2 values into four b16: FP16 needs only a byte shift, while BF16
// is taken from the exact FP16 through FP32 by keeping the high 16 bits, which is
// exact as well.
// Online softmax of the direct-load path:
//  each lane accumulates the row sum only over the S elements it holds; the partial
//  sums of the row's four lane groups are reduced after the page loop.
//  As long as the row max grows by no more than 2^8 in the log2 domain, the old
//  reference max is kept and neither acc_o nor the row sum is rescaled: P <= 2^8
//  still fits in FP16, and the accumulation is FP32, which over the reals is
//  equivalent to scaling per page although the floating-point rounding may differ.
//  The reference max only ever grows; a fully masked row keeps -FLT_MAX and its P
//  is 0.
// QK of slot slot: grouped by chunk, and inside a group the mmacs of the different
// token groups write to different accumulators.
// For a paired slot the caller reads the Q fragment per chunk pair, shared by the
// two adjacent slots, so the LDS read volume for Q per page matches the unpaired
// case.
template <int Mloop, int HEAD_SIZE_V>
__device__ __forceinline__ void pv_fp8_tile_f16(const uint32_t raw[4][HEAD_SIZE_V / 64],
                                                const half4_v p[Mloop],
                                                float4_t acc_o[Mloop][HEAD_SIZE_V / 16])
{
    using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
    constexpr int CH = HEAD_SIZE_V / 16;
    #pragma unroll
    for (int q = 0; q < CH; ++q) {
        const int w = q / 4;
        constexpr uint32_t zero = 0x0C;
        const uint32_t b = q % 4;
        // The result bytes are {0, token0, 0, token1}, i.e. two FP16 values.
        const uint32_t sel = zero | (b << 8) | (zero << 16) | ((4 + b) << 24);
        const u32x2 packed = {__builtin_amdgcn_perm(raw[1][w], raw[0][w], sel),
                              __builtin_amdgcn_perm(raw[3][w], raw[2][w], sel)};
        const half4_v v_fragment = __builtin_bit_cast(half4_v, packed);
        #pragma unroll
        for (int m = 0; m < Mloop; ++m) {
            builtin_amdgcn_mmac<half4_v, true>(p[m], v_fragment, acc_o[m][q]);
        }
    }
}

// Each lane writes 16 floats, mapping acc_o's interleaved channels back onto the
// 64-column groups of smem_reduce.
template <int Mloop, int HEAD_SIZE_V>
__device__ __forceinline__ void store_direct_v_acc_group(float *row_ptr, const float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                         int tile_row, int tile_col, int acc_col)
{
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

// BF16 Q is written to LDS as FP16 and QK uses FP16 mmac, so decoding K's E5M2 only
// takes a byte shift (BF16 would go through FP32, roughly 1.5 extra VALU per
// element). A power-of-two scale 2^-s is chosen from the block-wide max|Q| so the
// maximum lands in [2^14, 2^15): BF16's 8 significant bits fit inside FP16's 11, and
// the exponent span is checked before converting - too wide a dynamic range keeps
// BF16 QK so the small components do not underflow. Returns 2^s, from which the
// caller restores the softmax scale.
// reduce is LDS outside the Q area, one int per warp; with OVERLAP it may overlap
// the Q area, which costs one extra barrier after the reduction result is read and
// is used by the row-split kernel, which keeps LDS compact.
// ---- Row-split mode: warp w owns tokens [16w, 16w + 16) of the page ----
//  Column n of QK's B operand maps to token 16w + n, so element j of S maps to token
//  16w + g + 4j with g = lane >> 4. In PV the four K elements of lane group g are
//  exactly those four tokens, and V loaded in the same order still uses the same
//  transpose.
__device__ __forceinline__ int k_fp8_slice_lane_offset(int token_stride, int warp_id)
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    return (16 * warp_id + (lane_id & 15)) * token_stride + (lane_id >> 4) * 16;
}

template <int HEAD_SIZE_V>
__device__ __forceinline__ int v_fp8_slice_lane_offset(int token_stride, int warp_id)
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    return (16 * warp_id + (lane_id >> 4)) * token_stride + (lane_id & 15) * (HEAD_SIZE_V / 16);
}

template <int HEAD_SIZE_V>
__device__ __forceinline__ void load_v_fp8_slice(buffer_rsrc_t v_page, int lane_offset, int token_stride,
                                                 uint32_t raw[4][HEAD_SIZE_V / 64])
{
    constexpr int NW = HEAD_SIZE_V / 64;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const typename dword_vec<NW>::type value = raw_buffer_load_dwords<NW>(v_page, lane_offset, 4 * j * token_stride);
        if constexpr (NW == 1) {
            raw[j][0] = value;
        } else {
            #pragma unroll
            for (int w = 0; w < NW; ++w) raw[j][w] = value[w];
        }
    }
}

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
                                                     QCommit q_commit, ScoreMask score_mask,
                                                     const int k_token_stride, const int v_token_stride)
{
    static_assert(BLOCK_SIZE == 64, "direct FP8 path assumes 64-token pages");
    using Cfg = DirectFp8Config<HEAD_SIZE, HEAD_SIZE_V, Mloop>;
    constexpr int KA = Cfg::K_AHEAD;
    constexpr int VA = Cfg::V_AHEAD;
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

    // Columns per reduction round: element j of lane group g in acc_o's q-th tile is
    // channel CH * (4j + g) + q, so each j covers 4 * CH contiguous channels. When CH
    // divides 16 a round covers 64 columns (16 / CH values of j); with
    // HEAD_SIZE_V == 192 (CH = 12) a round takes a single j, i.e. 48 columns.
    constexpr int V_CH = HEAD_SIZE_V / 16;
    constexpr int GROUP_COLS = 16 % V_CH == 0 ? 64 : 4 * V_CH;
    constexpr int GROUPS = HEAD_SIZE_V / GROUP_COLS;
    static_assert(GROUPS * GROUP_COLS == HEAD_SIZE_V && GROUP_COLS <= 64, "epilogue column groups");
    constexpr int num_16x64_tiles = Mloop * GROUPS;
    #pragma unroll
    for (int tile_idx = 0; tile_idx < num_16x64_tiles; ++tile_idx) {
        const int tile_idx_row = tile_idx / GROUPS;
        const int tile_idx_col = tile_idx % GROUPS;
        if (tile_idx > 0) lds_barrier();
        store_direct_v_acc_group<Mloop, HEAD_SIZE_V>(red + warp_id * Shape::TILE_FLOATS + acc_row * (64 + 4),
                                                     acc_o, tile_idx_row, tile_idx_col, acc_col);
        lds_barrier();
        const int out_r2g_row = threadIdx.x >> 4;
        const int out_r2g_col = threadIdx.x & 15;
        const int row = tile_idx_row * 16 + out_r2g_row;
        if (row < rows && out_r2g_col * 4 < GROUP_COLS) {
            float4_t sums = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) {
                sums += *reinterpret_cast<const float4_t *>(red + w * Shape::TILE_FLOATS + out_r2g_row * (64 + 4) + out_r2g_col * 4);
            }
            store_o(row, tile_idx_col * GROUP_COLS + out_r2g_col * 4, sums);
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

// ---------------------------------------------------------------------------
// Partition combine of the direct-load path:
//  each thread reads a 16-byte piece of one partition output row, and every partial
//  O and max/sum it needs is issued at once - a straight-lined instance is picked by
//  load count, with no redundant reads - so the memory latency is exposed only once.

// Merging partitions inside a single launch on the direct-load path:
//  the one-dimensional grid appends one combine block per group and row after all
//  partition blocks, both own and overflow - one block per head, as in the combine
//  kernel. A partition block increments the group counter once its partial has been
//  written, and the combine blocks are ordered behind every partition block, so this
//  fused path relies on the grid dispatch order of the target device. A combine block
//  reads only after every partial has been written, which avoids reading
//  uninitialized temporary output. This saves the combine kernel's launch overhead
//  and the gap between kernels; the last combine block resets the counter at the end
//  of each call.
// ---------------------------------------------------------------------------

// Counters are held per device and per stream; independent streams share no
// combine state.
// The first call zeroes them on the stream, and later calls rely on the last
// combine block to reset them.
// Combine of the row-split path: the partition count comes from
// rowsplit_d256::num_partitions and the rest matches the regular combine kernel.

template <typename scalar_t, int HEAD_SIZE, int BLOCK_SIZE, int CTAS_PER_CU, bool LONG_SINGLE_STREAM, bool RESIDENT_CAP, bool ONE_PAGE_SLICE>
__global__ __launch_bounds__(256, 1) void paged_attention_combine_direct(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ out_tmp,
    const int* __restrict__ seq_lens,
    int balanced_seq_len_tile,
    int total_tile,
    int num_heads)
{
    extern __shared__ char shared_mem[];
    const int batch_idx = blockIdx.y;
    const int head_idx = blockIdx.x;
    const int valid_seqlen_kv = __builtin_amdgcn_readfirstlane(seq_lens[batch_idx]);
    const int valid_num_block_pages = DIVIDE_ROUND_UP(valid_seqlen_kv, BLOCK_SIZE);
    const DirectBatchBudget budget = direct_batch_budget<LONG_SINGLE_STREAM>(seq_lens, gridDim.y, total_tile, valid_seqlen_kv);
    const int seq_tile = direct_tile_of(valid_num_block_pages, budget.total_pages, gridDim.y, total_tile, balanced_seq_len_tile);
    const int num_partitions = direct_partitions_for_tile<CTAS_PER_CU>(valid_num_block_pages, seq_tile, budget.halve);
    if (num_partitions == 1) {
        return;
    }
    combine_direct_partials<scalar_t, HEAD_SIZE>(out, out_tmp, batch_idx, head_idx, num_heads,
                                                 balanced_seq_len_tile, num_partitions, shared_mem);
}



// ---------------------------------------------------------------------------
// Main kernel: one block handles (kv head, Q tile, partition, batch). With
// NUM_Q_TILES = 1 it matches the direct path of the BHSD single-tile kernel and with
// NUM_Q_TILES = 2 that of the BHSD qtile kernel; only the K/V addressing becomes
// BSHD: inside a page adjacent tokens of the same KV head are token_stride
// (= num_kv_heads * head_dim) bytes apart and the head origins head_stride bytes.
// grid: one-dimensional, num_kv_heads * NUM_Q_TILES * (batch * own_tile + overflow
// rows + batch * combine blocks); the roles are split at the top of the kernel.
// ---------------------------------------------------------------------------
template <typename scalar_t, int HEAD_SIZE, int Q_TILE, int NUM_Q_TILES, bool LONG_SINGLE_STREAM>
__launch_bounds__(256) __global__ void pa_bshd_e5m2_direct(
    scalar_t* __restrict__ out,                 // [num_seqs, seqlen_q * num_q_heads, head_size]
    scalar_t* __restrict__ out_tmp,
    const scalar_t* __restrict__ q,             // [num_seqs, seqlen_q * num_q_heads, head_size]
    const uint8_t* __restrict__ k_cache,        // [num_blocks, block_size, num_kv_heads, head_size]
    const uint8_t* __restrict__ v_cache,        // [num_blocks, block_size, num_kv_heads, head_size]
    const int num_heads,                        // seqlen_q * num_q_heads
    const int num_kv_heads,
    const int* __restrict__ block_tables,
    const int* __restrict__ seq_lens,
    const int max_num_blocks_per_seq,
    const int q_stride,
    const int k_block_stride, const int v_block_stride,     // bytes
    const int k_token_stride, const int v_token_stride,     // bytes
    const int k_head_stride, const int v_head_stride,       // bytes
    int balanced_seq_len_tile,                  // cap on the partitions per sequence (stride of the partial output)
    int total_tile,                             // per-group budget shared by the whole batch
    int own_tile,                               // partition blocks each batch owns
    int overflow_rows,                          // overflow rows (num_kv_heads * NUM_Q_TILES blocks each)
    int batch,
    int combine_ctas,                           // combine blocks per group per batch (0 uses the combine kernel)
    int mtp,
    unsigned int* __restrict__ combine_counters)
{
    constexpr int HEAD_SIZE_V = HEAD_SIZE;
    constexpr int BLOCK_SIZE = 64;
    constexpr int NUM_THREADS = 256;
    constexpr int NUM_WARPS = NUM_THREADS / WARP_SIZE;
    constexpr int Q_LDS_PAD = 8;
    extern __shared__ char shared_mem[];
    scalar_t *smem_q = (scalar_t *)shared_mem;
    using scalarx4_t = __attribute__((__vector_size__(4 * sizeof(scalar_t)))) scalar_t;
    using scalarx8_t = __attribute__((__vector_size__(8 * sizeof(scalar_t)))) scalar_t;
    constexpr int Mloop = DIVIDE_ROUND_UP(Q_TILE, 16);
    constexpr int direct_ctas_per_cu = DirectFp8Config<HEAD_SIZE, HEAD_SIZE_V, Mloop>::CTAS_PER_CU;
    // One-dimensional grid; with G = num_kv_heads * NUM_Q_TILES the block roles
    // follow the linear index, which is the dispatch order:
    //  1. the own_tile partitions each batch owns: batch * G * own_tile blocks;
    //  2. the overflow area, the partitions by which a long sequence exceeds
    //     own_tile: G * overflow_rows blocks, present only when batch > 1;
    //  3. the combine blocks of this same launch: batch * G * combine_ctas blocks.
    // The combine blocks are dispatched after every partition block, so spinning in
    // them cannot keep another batch's partition blocks from becoming resident, and
    // unused overflow blocks sit behind the valid partitions without delaying their
    // dispatch.
    const int G = num_kv_heads * NUM_Q_TILES;
    const int linear_cta = blockIdx.x;
    const int own_ctas = batch * G * own_tile;
    const int overflow_ctas = G * overflow_rows;
    const bool overflow_role = linear_cta >= own_ctas && linear_cta < own_ctas + overflow_ctas;
    int batch_idx = 0, partition_idx = 0, role_x;
    if (linear_cta < own_ctas) {
        batch_idx = linear_cta / (G * own_tile);
        partition_idx = linear_cta % (G * own_tile) / G;
        role_x = linear_cta % G;
    } else if (overflow_role) {
        role_x = (linear_cta - own_ctas) % G;
    } else {
        const int c = linear_cta - own_ctas - overflow_ctas;
        batch_idx = c / (G * combine_ctas);
        partition_idx = balanced_seq_len_tile + c % (G * combine_ctas) / G;
        role_x = c % G;
    }
    // The sequence index of an own or combine block needs no memory access, so its
    // seq_lens is read first and overlaps the reduction of the batch-wide page
    // total.
    int valid_seqlen_kv = overflow_role ? 0 : __builtin_amdgcn_readfirstlane(seq_lens[batch_idx]);
    const DirectBatchBudget budget = direct_batch_budget<LONG_SINGLE_STREAM>(seq_lens, batch, total_tile, valid_seqlen_kv);
    if (overflow_role) {
        if (!direct_overflow_slot<direct_ctas_per_cu>(seq_lens, batch, (linear_cta - own_ctas) / G, own_tile, budget, total_tile,
                                                      balanced_seq_len_tile, batch_idx, partition_idx)) {
            return;
        }
        batch_idx = __builtin_amdgcn_readfirstlane(batch_idx);
        partition_idx = __builtin_amdgcn_readfirstlane(partition_idx);
        valid_seqlen_kv = __builtin_amdgcn_readfirstlane(seq_lens[batch_idx]);
    }
    const int q_tile_idx = role_x % NUM_Q_TILES;
    const int kv_head_idx = role_x / NUM_Q_TILES;
    const int valid_num_block_pages = DIVIDE_ROUND_UP(valid_seqlen_kv, BLOCK_SIZE);
    const int seq_tile = direct_tile_of(valid_num_block_pages, budget.total_pages, batch, total_tile, balanced_seq_len_tile);
    const int valid_num_partition = direct_partitions_for_tile<direct_ctas_per_cu>(valid_num_block_pages, seq_tile, budget.halve);
    const int seqlen_q_per_kv_head = num_heads / num_kv_heads;
    const int q_heads_per_kv_head = seqlen_q_per_kv_head / mtp;
    const int rows_per_qtile = DIVIDE_ROUND_UP(seqlen_q_per_kv_head, NUM_Q_TILES);
    const int tile_start = q_tile_idx * rows_per_qtile;
    const int tile_rows = MIN_T(rows_per_qtile, seqlen_q_per_kv_head - tile_start);
    if (combine_counters != nullptr && partition_idx >= balanced_seq_len_tile) {
        if (valid_num_partition > 1) {
            const int local_row = partition_idx - balanced_seq_len_tile;
            if (local_row >= tile_rows) return;
            const int row = tile_start + local_row;
            const int head = batch_idx * num_heads + q_heads_per_kv_head * kv_head_idx
                             + (row / q_heads_per_kv_head) * (num_kv_heads * q_heads_per_kv_head) + row % q_heads_per_kv_head;
            direct_combine_head_in_kernel<scalar_t, HEAD_SIZE_V>(
                combine_counters + ((batch_idx * num_kv_heads + kv_head_idx) * NUM_Q_TILES + q_tile_idx) * DIRECT_COMBINE_COUNTER_STRIDE,
                valid_num_partition, tile_rows, out, out_tmp, head, balanced_seq_len_tile, shared_mem);
        }
        return;
    }
    if (partition_idx >= valid_num_partition) {
        return;
    }
    constexpr bool is_query_fp16 = std::is_same<scalar_t, _Float16>::value;
    constexpr float scale_softmax = (HEAD_SIZE == 64 ? 0.125f :
                            (HEAD_SIZE == 128 ? 0.0883883476f :
                            (HEAD_SIZE == 192 ? 0.0721687836f : 0.0625f)));
    constexpr float scale_softmax_log2 = scale_softmax * M_LOG2E;
    const int warp_id = __builtin_amdgcn_readfirstlane(threadIdx.x / WARP_SIZE);
    const int lane_id = threadIdx.x % WARP_SIZE;

    float scores_max[Mloop];
    float scores_sum[Mloop];
    float4_t acc_o[Mloop][HEAD_SIZE_V / 16];
    attention_initialize<Mloop, HEAD_SIZE_V>(scores_max, scores_sum, acc_o);
    const uint8_t *k_ptr_base = k_cache + static_cast<int64_t>(kv_head_idx) * k_head_stride;
    const uint8_t *v_ptr_base = v_cache + static_cast<int64_t>(kv_head_idx) * v_head_stride;
    const int *block_table = block_tables + static_cast<int64_t>(batch_idx) * max_num_blocks_per_seq;
    constexpr bool q_as_fp16 = !is_query_fp16;
    using qk_t = std::conditional_t<q_as_fp16, _Float16, scalar_t>;
    using qk_x8_t = __attribute__((__vector_size__(8 * sizeof(qk_t)))) qk_t;
    using qk_x4_t = __attribute__((__vector_size__(4 * sizeof(qk_t)))) qk_t;
    float q_scale = 1.0f;
    const bool slice_mode = use_direct_slice_mode<direct_ctas_per_cu>(valid_num_block_pages, seq_tile);

    QStage<scalarx8_t, HEAD_SIZE, NUM_THREADS, Q_TILE> q_stage;
    issue_q_stage<scalarx8_t, scalar_t, HEAD_SIZE, NUM_THREADS, Q_TILE>(
        q_stage, q, num_heads, num_kv_heads, mtp, kv_head_idx, batch_idx, q_stride, tile_start, tile_rows);
    auto q_commit = [&]() {
        if constexpr (q_as_fp16) {
            const bool amortize_fp16 = Mloop * HEAD_SIZE >= 512 ||
                (!slice_mode && valid_num_block_pages > NUM_WARPS * valid_num_partition);
            if (!amortize_fp16) {
                commit_q_stage<scalarx8_t, scalar_t, HEAD_SIZE, NUM_THREADS, Q_TILE, Q_LDS_PAD>(q_stage, smem_q, tile_rows);
                return -1.0f;
            }
            uint32_t *reduce = reinterpret_cast<uint32_t *>(
                shared_mem + DirectEpilogueShape<Mloop, HEAD_SIZE_V, NUM_WARPS>::meta_offset(Q_TILE * (HEAD_SIZE + Q_LDS_PAD) * sizeof(scalar_t)));
            q_scale = commit_q_stage_fp16<scalarx8_t, scalar_t, HEAD_SIZE, NUM_THREADS, Q_TILE, Q_LDS_PAD>(
                q_stage, reinterpret_cast<_Float16 *>(smem_q), tile_rows, reduce);
            const bool q_bf16 = q_scale < 0.0f;
            q_scale = fabsf(q_scale);
            return q_bf16 ? -q_scale : q_scale;
        } else {
            commit_q_stage<scalarx8_t, scalar_t, HEAD_SIZE, NUM_THREADS, Q_TILE, Q_LDS_PAD>(q_stage, smem_q, tile_rows);
        }
        return q_scale;
    };
    // MTP causal mask: Q row 'row' belongs to query token
    // row / q_heads_per_kv_head and may only see tokens <= valid - mtp + q_token.
    auto score_mask = [&](auto &s_reg, const int token_base, const int stride_i, const int stride_g, const int stride_j) {
        constexpr int NT = std::extent<std::remove_reference_t<decltype(s_reg)>, 1>::value;
        const int token_last = token_base + (NT - 1) * stride_i + 3 * stride_g + 3 * stride_j;
        if (token_last + mtp > valid_seqlen_kv) {
            for (int m = 0; m < Mloop; m++) {
                const int local_row = m * 16 + (lane_id & 15);
                const int col = lane_id >> 4;
                if (local_row < tile_rows) {
                    const int global_row = tile_start + local_row;
                    const int q_token_id = global_row / q_heads_per_kv_head;
                    const int casual_offset = mtp - q_token_id;
                    for (int i = 0; i < NT; i++) {
                        for (int j = 0; j < 4; j++) {
                            const int token_k_index = token_base + i * stride_i + col * stride_g + j * stride_j;
                            if (token_k_index < valid_seqlen_kv && token_k_index + casual_offset > valid_seqlen_kv) {
                                (s_reg[m][i])[j] = -INFINITY;
                            }
                        }
                    }
                }
            }
        }
    };
    direct_fp8_page_loop<qk_x8_t, qk_x4_t, qk_t, Mloop, HEAD_SIZE, HEAD_SIZE_V, BLOCK_SIZE, Q_LDS_PAD, true>(
        k_ptr_base, v_ptr_base, k_block_stride, v_block_stride, block_table, partition_idx, valid_num_partition, warp_id,
        slice_mode, valid_num_block_pages, num_kv_heads, reinterpret_cast<const qk_t *>(smem_q), tile_rows, valid_seqlen_kv,
        scale_softmax_log2, scores_max, scores_sum, acc_o, q_commit, score_mask, k_token_stride, v_token_stride);

    const int head_q_index = q_heads_per_kv_head * kv_head_idx;
    auto out_row_of = [&](const int local_row) {
        const int row = tile_start + local_row;
        return (row / q_heads_per_kv_head) * (num_kv_heads * q_heads_per_kv_head) + row % q_heads_per_kv_head;
    };
    const bool split = valid_num_partition > 1;
    const int out_head_stride = split ? balanced_seq_len_tile * HEAD_SIZE_V : HEAD_SIZE_V;
    scalar_t *out_ptr_base = split ? out_tmp + out_tmp_offset + static_cast<int64_t>(batch_idx) * num_heads * out_head_stride
                                         + static_cast<int64_t>(head_q_index) * out_head_stride + partition_idx * HEAD_SIZE_V
                                   : out + static_cast<int64_t>(batch_idx) * num_heads * HEAD_SIZE_V + head_q_index * HEAD_SIZE_V;
    auto store_o = [&](const int row, const int col, const float4_t sums) {
        const scalarx4_t out_sums = {from_float<scalar_t>(sums[0]), from_float<scalar_t>(sums[1]),
                                     from_float<scalar_t>(sums[2]), from_float<scalar_t>(sums[3])};
        *reinterpret_cast<scalarx4_t *>(out_ptr_base + static_cast<int64_t>(out_row_of(row)) * out_head_stride + col) = out_sums;
    };
    auto store_meta = [&](const int row, const float max_new, const float sum_new) {
        if (split) {
            const int offset = batch_idx * num_heads * balanced_seq_len_tile
                               + (head_q_index + out_row_of(row)) * balanced_seq_len_tile + partition_idx;
            reinterpret_cast<float *>(out_tmp)[offset] = sum_new;
            reinterpret_cast<float *>(out_tmp + max_tmp_offset)[offset] = max_new * (scale_softmax_log2 * q_scale);
        }
    };
    direct_epilogue<Mloop, HEAD_SIZE_V, NUM_WARPS, Q_TILE * (HEAD_SIZE + Q_LDS_PAD) * sizeof(scalar_t)>(
        scores_max, scores_sum, acc_o, shared_mem, tile_rows, warp_id, scale_softmax_log2 * q_scale, store_o, store_meta);
    if (split && combine_counters != nullptr) {
        direct_combine_arrive(combine_counters + ((batch_idx * num_kv_heads + kv_head_idx) * NUM_Q_TILES + q_tile_idx)
                              * DIRECT_COMBINE_COUNTER_STRIDE);
    }
}

// ---------------------------------------------------------------------------
// Host side: the Q tiles, the partition budget and the way partitions are merged
// match the BHSD 936 direct path, and an FP16 Q uses the same budget.
// Returning false means the input does not meet the preconditions of the direct
// path, and the caller falls back to the original implementation.
// ---------------------------------------------------------------------------
template <typename scalar_t, int HEAD_SIZE, int Q_TILE, int NUM_Q_TILES>
static void launch_tiles(scalar_t *out, scalar_t *out_tmp, const scalar_t *query, const uint8_t *k_cache, const uint8_t *v_cache,
                          int batch, int num_heads, int num_kv_heads, const int *block_tables, const int *seq_lens,
                          int max_num_blocks_per_seq, int q_stride, int k_block_stride, int v_block_stride,
                          int k_token_stride, int v_token_stride, int k_head_stride, int v_head_stride,
                          int balanced_seq_len_tile, int total_tile, int own_tile, int overflow_rows, int mtp, unsigned int *combine_counters, int combine_ctas,
                          bool print_param, cudaStream_t stream)
{
    constexpr int NUM_WARPS = 4;
    constexpr int Q_LDS_PAD = 8;
    constexpr int Mloop = DIVIDE_ROUND_UP(Q_TILE, 16);
    constexpr int CTAS = DirectFp8Config<HEAD_SIZE, HEAD_SIZE, Mloop>::CTAS_PER_CU;
    constexpr bool LSS = NUM_Q_TILES == 1 && CTAS == 2 && Mloop * HEAD_SIZE <= 256;
    using Shape = CombineDirectShape<scalar_t, HEAD_SIZE>;
    const int smem_q_size = Q_TILE * (HEAD_SIZE + Q_LDS_PAD) * sizeof(scalar_t);
    int smem_size = DirectEpilogueShape<Mloop, HEAD_SIZE, NUM_WARPS>::smem_bytes(smem_q_size, Q_TILE);
    // Combine blocks of this same launch: reduction area + scalars + weights +
    // flags.
    if (combine_counters != nullptr) smem_size = MAX_T(smem_size, (Shape::RED_FLOATS + 9 + balanced_seq_len_tile) * static_cast<int>(sizeof(float)));
    // One-dimensional grid: own partitions, the overflow area, then the combine
    // blocks; see the main kernel.
    const dim3 grid(num_kv_heads * NUM_Q_TILES * (batch * own_tile + overflow_rows + batch * combine_ctas));
    if (print_param) {
        printf("BSHD implementation=gfx936 direct E5M2, fp16 [%d], HEAD_SIZE [%d], Q_TILE [%d], NUM_Q_TILES [%d], CTAS_PER_CU [%d], "
               "LONG_SINGLE_STREAM [%d], batch [%d], num_heads [%d], num_kv_heads [%d], balanced_seq_len_tile [%d], total_tile [%d], own_tile [%d], overflow_rows [%d], "
               "fused_combine [%d], grid [%d] [%d] [%d], smem [%d]\n",
               (int)std::is_same<scalar_t, _Float16>::value, HEAD_SIZE, Q_TILE, NUM_Q_TILES, CTAS, (int)LSS, batch, num_heads,
               num_kv_heads, balanced_seq_len_tile, total_tile, own_tile, overflow_rows, (int)(combine_counters != nullptr), grid.x, grid.y, grid.z, smem_size);
    }
    pa_bshd_e5m2_direct<scalar_t, HEAD_SIZE, Q_TILE, NUM_Q_TILES, LSS><<<grid, dim3(256), smem_size, stream>>>(
        out, out_tmp, query, k_cache, v_cache, num_heads, num_kv_heads, block_tables, seq_lens, max_num_blocks_per_seq,
        q_stride, k_block_stride, v_block_stride, k_token_stride, v_token_stride, k_head_stride, v_head_stride,
        balanced_seq_len_tile, total_tile, own_tile, overflow_rows, batch, combine_ctas, mtp, combine_counters);
    if (balanced_seq_len_tile > 1 && combine_counters == nullptr) {
        const int combine_smem = (Shape::RED_FLOATS + 8 + balanced_seq_len_tile) * sizeof(float);
        paged_attention_combine_direct<scalar_t, HEAD_SIZE, 64, CTAS, LSS, false, false>
            <<<dim3(num_heads, batch), dim3(256), combine_smem, stream>>>(out, out_tmp, seq_lens, balanced_seq_len_tile, total_tile, num_heads);
    }
}

// Entry for the generic launcher. The kernel scales QK by a fixed 1/sqrt(D),
// reads no device Q/K/V scale and implements neither ALiBi nor sinks.
template <typename scalar_t, typename cache_t, bool is_e4m3,
          int HEAD_SIZE, int HEAD_SIZE_V, int REUSE_KV_TIMES, int LAYOUT>
inline bool launch_direct(Paged_attention_kernel_params p, int num_cus,
                          int workspace_partitions, cudaStream_t stream)
{
    constexpr bool SUPPORTED = LAYOUT == PA_LAYOUT_BSHD && sizeof(scalar_t) == 2 &&
        std::is_same<cache_t, uint8_t>::value && !is_e4m3 && HEAD_SIZE == HEAD_SIZE_V &&
        (HEAD_SIZE == 64 || HEAD_SIZE == 128 || HEAD_SIZE == 192 || HEAD_SIZE == 256);
    if constexpr (!SUPPORTED)
    {
        return false;
    }
    else
    {
        if (p.alibi_slopes != nullptr || p.s_aux_ptr != nullptr) return false;
        if (!DefaultScale<HEAD_SIZE>::matches(p)) return false;
        if (!direct_operands_aligned(p, sizeof(cache_t), sizeof(scalar_t))) return false;

        constexpr int D = HEAD_SIZE;
        const int batch = p.batch;
        const int num_heads = p.num_heads;
        const int num_kv_heads = p.num_kv_heads;
        const int rows = num_heads / num_kv_heads;
        const bool bf16 = std::is_same<scalar_t, uint16_t>::value;
        // The Q tile count matches BHSD 936: two tiles above 32 rows per group, and
        // two as well when a BF16 Q's acc_o takes more than 128 VGPRs
        // (Mloop * D >= 512 per group) and the row count is even.
        constexpr int bucket_mloop = DIVIDE_ROUND_UP(REUSE_KV_TIMES, 16);
        const int num_q_tiles = (REUSE_KV_TIMES > 32 ||
            (bf16 && bucket_mloop * D >= 512 && rows % 2 == 0)) ? 2 : 1;
        const int base_blocks = batch * num_kv_heads;
        const int mloop = DIVIDE_ROUND_UP(DIVIDE_ROUND_UP(REUSE_KV_TIMES, num_q_tiles), 16);
        const int ctas_per_cu = MIN_T(2, MAX_T(1, mloop * D / 128));
        // The per-group partition budget shared by the whole batch, which the
        // device side hands out in proportion to each sequence's page count, and the
        // budget each batch owns.
        const int total_tile = MAX_T(1, ctas_per_cu * num_cus / (num_kv_heads * num_q_tiles));
        const int own_tile = MAX_T(1, ctas_per_cu * num_cus / (pa_budget_batch(batch) * num_kv_heads * num_q_tiles));
        // The partial output and max/sum have to fit the caller's workspace.
        auto fits = [&](int tile) {
            const int64_t partial_rows = static_cast<int64_t>(batch) * num_heads * tile;
            return tile <= workspace_partitions &&
                partial_rows * static_cast<int64_t>(sizeof(float)) <=
                    static_cast<int64_t>(max_tmp_offset) * sizeof(scalar_t);
        };
        // Cap on the partitions per sequence, which is the stride of the partial
        // output: total_tile when batch > 1, stepped back towards own_tile while it
        // does not fit the workspace.
        int balanced_seq_len_tile = batch > 1 ? MAX_T(own_tile, total_tile) : own_tile;
        while (balanced_seq_len_tile > own_tile && !fits(balanced_seq_len_tile))
            balanced_seq_len_tile = MAX_T(own_tile, balanced_seq_len_tile / 2);
        if (!fits(balanced_seq_len_tile)) return false;
        // Rows of the overflow area, the upper bound on the total overflow
        // partitions; a sequence holds at most max_num_blocks_per_seq pages.
        const int max_seq_pages = p.max_num_blocks_per_seq;
        const int overflow_rows = batch > 1 ?
            static_cast<int>(MIN_T(static_cast<int64_t>(total_tile - own_tile),
                                   static_cast<int64_t>(batch) * MAX_T(0, MIN_T(balanced_seq_len_tile, max_seq_pages) - own_tile))) : 0;
        unsigned int *combine_counters = nullptr;
        if (balanced_seq_len_tile > 1 && base_blocks * num_q_tiles <= DIRECT_COMBINE_MAX_GROUPS) {
            int device = 0;
            if (cudaGetDevice(&device) != cudaSuccess) return false;
            combine_counters = direct_combine_counters(device, stream);
        }
        const int combine_ctas = combine_counters != nullptr ? DIVIDE_ROUND_UP(rows, num_q_tiles) : 0;
        // BSHD pages are [block, token, head, dim]; the generic launcher passes
        // the block stride and the rest follows from the head counts.
        const int k_token_stride = num_kv_heads * HEAD_SIZE;
        const int v_token_stride = num_kv_heads * HEAD_SIZE_V;
        const int k_head_stride = HEAD_SIZE;
        const int v_head_stride = HEAD_SIZE_V;

        auto go = [&](auto tiles) {
            constexpr int NUM_Q_TILES = decltype(tiles)::value;
            constexpr int Q_TILE = DIVIDE_ROUND_UP(REUSE_KV_TIMES, NUM_Q_TILES);
            launch_tiles<scalar_t, HEAD_SIZE, Q_TILE, NUM_Q_TILES>(
                static_cast<scalar_t *>(p.out), static_cast<scalar_t *>(p.out_tmp),
                static_cast<const scalar_t *>(p.q),
                static_cast<const uint8_t *>(p.k_cache), static_cast<const uint8_t *>(p.v_cache),
                batch, num_heads, num_kv_heads, const_cast<int *>(p.block_tables),
                const_cast<int *>(p.seq_lens), p.max_num_blocks_per_seq, p.q_stride,
                p.k_block_stride, p.v_block_stride, k_token_stride, v_token_stride,
                k_head_stride, v_head_stride, balanced_seq_len_tile, total_tile, own_tile,
                overflow_rows, p.mtp, combine_counters, combine_ctas, p.print_param, stream);
        };
        // The single tile for up to 32 rows per group and the two tiles above that
        // are instantiated separately; at 24 and 32 rows per group both are needed.
        if constexpr (REUSE_KV_TIMES > 32) {
            go(std::integral_constant<int, 2>{});
        } else if constexpr (REUSE_KV_TIMES > 16) {
            if (num_q_tiles == 2) go(std::integral_constant<int, 2>{});
            else go(std::integral_constant<int, 1>{});
        } else {
            go(std::integral_constant<int, 1>{});
        }
        return true;
    }
}

} // namespace e5
} // namespace bshd
} // namespace pa_gfx936
#endif

#endif // PAGED_ATTENTION_GFX936_BSHD_E5_H
