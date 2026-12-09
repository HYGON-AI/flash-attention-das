// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <algorithm>
#include <block_info.h>
#include "gpu_gemm_gfx936.h"
#include "prefetch_gfx936.h"
#include "softmax_tiling_gfx936.h"
#include "utils.h"

// Reproduce the forward dropout mask for the gfx936 [Q,K] score layout:
// Q row = q_block_start + row_half*16 + (lane_id&15),
// K col = k_block_start + (lane_id>>4)*8 + col_half*4 + vec_idx.
template<bool Is_even_MN, int WARP_M_, int kBlockN_, typename DataType>
inline __device__ void apply_dropout_bwd_dq_gfx936(
        DataType s_reg[(kBlockN_ / 32) * (WARP_M_ / 32)][4],
        int actual_seqlen_q,
        int actual_seqlen_k,
        int q_block_start,
        int k_block_start,
        int batch_head_idx,
        unsigned long long seed,
        unsigned long long offset,
        uint32_t p_dropout_in_uint8_t) {
    static_assert(WARP_M_ == 32 && kBlockN_ == 32);
    const int lane_id = threadIdx.x & 63;
    const uint32_t dropout_threshold = min(255u, p_dropout_in_uint8_t + 1u);
    const unsigned long long offset_base = offset - static_cast<unsigned long long>(lane_id);

    #pragma unroll
    for (int row_half = 0; row_half < 2; ++row_half) {
        const int q_idx = q_block_start + row_half * 16 + (lane_id & 15);
        #pragma unroll
        for (int col_half = 0; col_half < 2; ++col_half) {
            const int frag_idx = col_half * 2 + row_half;
            #pragma unroll
            for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                const int k_idx = k_block_start + (lane_id >> 4) * 8 + col_half * 4 + vec_idx;
                if (Is_even_MN || (q_idx < actual_seqlen_q && k_idx < actual_seqlen_k)) {
                    const uint32_t rand_pack = flash::dropout_rand_2x2_u32(
                        seed, offset_base, batch_head_idx, q_idx, k_idx);
                    const uint32_t rand_value = flash::dropout_rand_2x2_byte(rand_pack, q_idx, k_idx);
                    if (rand_value > dropout_threshold) {
                        s_reg[0][frag_idx].f32[vec_idx] =
                            flash::encode_dropout_sign_bit(s_reg[0][frag_idx].f32[vec_idx]);
                    }
                }
            }
        }
    }
}

// Four waves retain 32 Q/dO rows each and reduce over shared 32-row K/V tiles.
// Scores and dS use [tile][col_half*2+row_half] throughout; the dQ accumulator
// retains the native matrix-load/MMAC output layout until the store epilogue.
template<class Element, class ElementAccum, bool Is_dropout, bool Is_causal,
         bool Is_local, bool Is_even_MN, bool Is_even_store_M, bool Is_even_K,
         bool Is_first, bool Is_last, bool Seq_parallel, int kBlockM_,
         int kBlockN_, int K, int K_v, int kBlockK_, int WARP_M_, int WARP_N_,
         int STAGES, int USE_BSHD_LAYOUT, typename Params>
inline __device__ void compute_dq_1colblock_gfx936(
        Params &params, int bidb, int bidh, int m_block) {

    static_assert(kBlockM_ == 128 && kBlockN_ == 32 && kBlockK_ == 32);
    static_assert(WARP_M_ == 32 && WARP_N_ == 32);
    constexpr int WARP_NUM = kBlockM_ / WARP_M_;

    Element *q_ptr = static_cast<Element *>(params.q_ptr);
    Element *k_ptr = static_cast<Element *>(params.k_ptr);
    Element *v_ptr = static_cast<Element *>(params.v_ptr);
    Element *dq_ptr = static_cast<Element *>(params.dq_ptr);
    Element *do_ptr = static_cast<Element *>(params.do_ptr);
    ElementAccum *softmax_lse_ptr = static_cast<ElementAccum *>(params.softmax_lse_ptr);
    ElementAccum *dsoftmax_sum = static_cast<ElementAccum *>(params.dsoftmax_sum);

    const int lane_id = threadIdx.x & 63;
    const int warp_id = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const flash::BlockInfo</*Varlen=*/!Is_even_MN, false, USE_BSHD_LAYOUT> binfo(params, bidb);
    if (m_block < 0 || m_block * kBlockM_ >= binfo.actual_seqlen_q) {
        return;
    }

    if (binfo.actual_seqlen_k == 0) {
        Element *dq_base = dq_ptr
            + binfo.q_offset1(params.dq_batch_stride, params.dq_row_stride, bidb)
            + binfo.q_offset2(params.dq_head_stride, bidh);
        store_zero_grad_rows_gfx936<Is_even_store_M, Element, K>(
            dq_base, params.dq_row_stride,
            m_block * kBlockM_ + warp_id * WARP_M_, WARP_M_,
            binfo.actual_seqlen_q, lane_id);
        return;
    }

    extern __shared__ Element smem[];
    Element *scratch_lds = smem;
    Element *K_lds = smem;
    Element *V_lds = K_lds + kBlockN_ * K;

    const int seqlen_k_minus_q = binfo.actual_seqlen_k - binfo.actual_seqlen_q;
    const int n_block_min = !Is_local ? 0 : std::max(0,
        (m_block * kBlockM_ + seqlen_k_minus_q - params.window_size_left) / kBlockN_);
    const int n_block_count = flash::ceil_div(binfo.actual_seqlen_k, kBlockN_);
    const int n_block_max_unclamped = (!Is_causal && !Is_local) ? n_block_count : std::min(
        n_block_count,
        flash::ceil_div((m_block + 1) * kBlockM_ + seqlen_k_minus_q + params.window_size_right, kBlockN_));
    const int n_block_max = std::max(1, n_block_max_unclamped);

    const int seqlen_q_stride = params.q_row_stride;
    const int seqlen_k_stride = params.k_row_stride;
    const int seqlen_v_stride = params.v_row_stride;
    const int seqlen_do_stride = params.do_row_stride;
    const int seqlen_dq_stride = params.dq_row_stride;

    const int row_offset_q =
        binfo.q_offset1(params.q_batch_stride, params.q_row_stride, bidb)
        + binfo.q_offset2(params.q_head_stride, bidh)
        + m_block * kBlockM_ * seqlen_q_stride;
    const int row_offset_dO =
        binfo.q_offset1(params.do_batch_stride, params.do_row_stride, bidb)
        + binfo.q_offset2(params.do_head_stride, bidh)
        + m_block * kBlockM_ * seqlen_do_stride;
    const int row_offset_k =
        binfo.k_offset1(params.k_batch_stride, params.k_row_stride, bidb)
        + binfo.k_offset2(params.k_head_stride, bidh / params.h_h_k_ratio)
        + (n_block_max - 1) * kBlockN_ * seqlen_k_stride;
    const int row_offset_v =
        binfo.k_offset1(params.v_batch_stride, params.v_row_stride, bidb)
        + binfo.k_offset2(params.v_head_stride, bidh / params.h_h_k_ratio)
        + (n_block_max - 1) * kBlockN_ * seqlen_v_stride;
    const int row_offset_lse = params.cu_seqlens_q == nullptr
        ? (bidb * params.h + bidh) * params.seqlen_q + m_block * kBlockM_
        : bidh * params.total_q + binfo.sum_s_q + m_block * kBlockM_;
    const int row_offset_dpsum =
        (bidb * params.h + bidh) * params.seqlen_q_rounded + m_block * kBlockM_;

    auto gQ = tcp_cache_swizzle_func<K, Element>(q_ptr + row_offset_q);
    auto gdO = tcp_cache_swizzle_func<K_v, Element>(do_ptr + row_offset_dO);
    auto gK = tcp_cache_swizzle_func<K, Element>(k_ptr + row_offset_k);
    auto gV = tcp_cache_swizzle_func<K_v, Element>(v_ptr + row_offset_v);
    const ElementAccum *gLSE = softmax_lse_ptr + row_offset_lse;
    const ElementAccum *gdPsum = dsoftmax_sum + row_offset_dpsum;

    union_vec4_f16x2<Element> q_reg[(WARP_M_ * K) / (32 * 16)];
    union_vec4_f16x2<Element> dO_reg[(WARP_M_ * K_v) / (32 * 16)];
    union_vec4_fp32 acc_dq[(WARP_M_ / 32) * (K / 32)][4] = {0};
    const int q_seqlen_limit = binfo.actual_seqlen_q - m_block * kBlockM_;
    const int q_warp_limit = q_seqlen_limit - warp_id * WARP_M_;
    const int q_block_start = m_block * kBlockM_ + warp_id * WARP_M_;

    prefetch_to_vgpr_gfx936<K, kBlockM_, kBlockK_, WARP_M_, Element, ElementAccum, Is_even_MN>(
        gQ, scratch_lds, q_reg, warp_id, q_seqlen_limit, seqlen_q_stride);
    flash::wait_all_warp_arrived();
    prefetch_to_vgpr_gfx936<K_v, kBlockM_, kBlockK_, WARP_M_, Element, ElementAccum, Is_even_MN>(
        gdO, scratch_lds, dO_reg, warp_id, q_seqlen_limit, seqlen_do_stride);
    // All waves finish the shared scratch before K/V overwrite it.
    flash::wait_all_warp_arrived();

    float lse[WARP_M_ / 16];
    float dP_sum_reg[WARP_M_ / 16];
    #pragma unroll
    for (int row_half = 0; row_half < WARP_M_ / 16; ++row_half) {
        const int q_idx = warp_id * WARP_M_ + row_half * 16 + (lane_id & 15);
        const bool valid_q = Is_even_store_M || q_idx < q_seqlen_limit;
        lse[row_half] = valid_q ? gLSE[q_idx] : INFINITY;
        dP_sum_reg[row_half] = valid_q ? gdPsum[q_idx] : 0.0f;
    }
    // Drain unrelated global loads before starting the two prefetched streams.
    flash::wait_buffer_data_arrived<false>(0);

    const int first_k_seqlen_limit = binfo.actual_seqlen_k - (n_block_max - 1) * kBlockN_;
    prefetch_to_lds_gfx936<K_v, kBlockN_, WARP_NUM, WARP_N_, Element, Is_even_MN>(
        gV, V_lds, warp_id, seqlen_v_stride, first_k_seqlen_limit);
    prefetch_to_lds_gfx936<K, kBlockN_, WARP_NUM, WARP_N_, Element, Is_even_MN>(
        gK, K_lds, warp_id, seqlen_k_stride, first_k_seqlen_limit);

    auto pointwise_mult = [](float p, float dp, float d) {
        return p * (!Is_dropout || p >= 0 ? dp - d : d);
    };

    for (int n_block = n_block_max - 1; n_block >= n_block_min; --n_block) {
        // s_reg/dp_reg[0][col_half*2+row_half].f32[j]:
        // Q row=row_half*16+(lane_id&15), K col=(lane_id>>4)*8+col_half*4+j.
        union_vec4_fp32 dp_reg[(WARP_M_ / 32) * (kBlockN_ / 32)][4];
        gemm_tt_kq_gfx936<K_v, kBlockN_, kBlockK_, WARP_N_, WARP_M_, WARP_NUM, Element, ElementAccum, Is_even_MN, true>(
                dO_reg, V_lds, &dp_reg[0][0], warp_id);

        // K is the second prefetched stream and is shared by QK and dQ.
        flash::wait_buffer_data_arrived<true>(0);
        union_vec4_fp32 s_reg[(WARP_M_ / 32) * (kBlockN_ / 32)][4];
        gemm_tt_kq_gfx936<K, kBlockN_, kBlockK_, WARP_N_, WARP_M_, WARP_NUM, Element, ElementAccum, Is_even_MN, false>(
                q_reg, K_lds, &s_reg[0][0], warp_id);

        constexpr int pred = Is_local ? 3 : (Is_causal ? 1 : 0);
        apply_mask_bwd_gfx936<Is_even_MN, pred>(
            s_reg, q_warp_limit, binfo.actual_seqlen_k - n_block * kBlockN_,
            q_block_start + seqlen_k_minus_q - n_block * kBlockN_,
            params.window_size_left, params.window_size_right);
        scale_apply_exp2_bwd_seq_q_major</*Scale_max=*/false, WARP_M_, kBlockN_>(
            s_reg, lse, params.scale_softmax_log2);

        if constexpr (Is_dropout) {
            apply_dropout_bwd_dq_gfx936<Is_even_MN, WARP_M_, kBlockN_, union_vec4_fp32>(
                s_reg, binfo.actual_seqlen_q, binfo.actual_seqlen_k,
                q_block_start, n_block * kBlockN_, bidb * params.h + bidh,
                bwd_dropout_seed_gfx936(params),
                bwd_dropout_offset_gfx936(params) + ((bidb * params.h + bidh) << 6) + lane_id,
                params.p_dropout_in_uint8_t);
        }

        union_vec4_fp32 dS_reg[(WARP_M_ / 32) * (kBlockN_ / 32)][4];
        #pragma unroll
        for (int frag_idx = 0; frag_idx < 4; ++frag_idx) {
            if constexpr (Is_dropout) {
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                    dS_reg[0][frag_idx].f32[vec_idx] = pointwise_mult(
                        s_reg[0][frag_idx].f32[vec_idx],
                        dp_reg[0][frag_idx].f32[vec_idx], dP_sum_reg[frag_idx & 1]);
                }
            } else {
                const float d = dP_sum_reg[frag_idx & 1];
                const __float2 dPsum = {d, d};
                const __float2 neg_one = {-1.0f, -1.0f};
                #pragma unroll
                for (int pair_idx = 0; pair_idx < 2; ++pair_idx) {
                    const auto dp_minus_d = __builtin_hcu_pk_fma_f32(
                        dPsum, neg_one, dp_reg[0][frag_idx].u64[pair_idx]);
                    dS_reg[0][frag_idx].u64[pair_idx] = __builtin_hcu_pk_mul_f32(
                        s_reg[0][frag_idx].u64[pair_idx], dp_minus_d);
                }
            }
        }
        union_vec4_f16x2<Element> dS_reg_f16[(WARP_M_ / 32) * (kBlockN_ / 32)][2];
        convert_pk_type_gfx936<kBlockN_, WARP_M_, Element>(dS_reg_f16, dS_reg);
        gpu_gemm_A_in_reg_gfx936<kBlockN_ / 32, WARP_M_ / 32, K / 32, Element, ElementAccum>(
            dS_reg_f16, K_lds, acc_dq);

        if (n_block > n_block_min) {
            // Every wave finishes reading the current K/V tiles before replacement.
            flash::wait_lds_data_arrived<true>();
            *(uint64_t *)&gV -= kBlockN_ * seqlen_v_stride * sizeof(Element);
            *(uint64_t *)&gK -= kBlockN_ * seqlen_k_stride * sizeof(Element);
            const int next_k_seqlen_limit = binfo.actual_seqlen_k - (n_block - 1) * kBlockN_;
            prefetch_to_lds_gfx936<K_v, kBlockN_, WARP_NUM, WARP_N_, Element, Is_even_MN>(
                gV, V_lds, warp_id, seqlen_v_stride, next_k_seqlen_limit);
            prefetch_to_lds_gfx936<K, kBlockN_, WARP_NUM, WARP_N_, Element, Is_even_MN>(
                gK, K_lds, warp_id, seqlen_k_stride, next_k_seqlen_limit);
        }
    }

    dq_ptr += binfo.q_offset1(params.dq_batch_stride, params.dq_row_stride, bidb)
        + binfo.q_offset2(params.dq_head_stride, bidh);
    auto gdQ = tcp_cache_swizzle_func<K, Element>(dq_ptr);
    const int store_lane_seq = lane_id & 15;
#if defined(__gfx938__)
    const int store_lane_head = (lane_id >> 4) * 8;
#else
    const int store_lane_head = ((lane_id >> 4) & 1) * 8 + (lane_id >> 5) * 4;
#endif
    #pragma unroll
    for (int output_tile = 0; output_tile < WARP_M_ / 16; ++output_tile) {
        const int seq_base = q_block_start + output_tile * 16;
        const int seq_idx = seq_base + store_lane_seq;
        int s_offset = seq_base * seqlen_dq_stride;
        #pragma unroll
        for (int dim_tile = 0; dim_tile < K / 32; ++dim_tile) {
#if defined(__gfx938__)
            const auto value = pack_grad_store_gfx938<Element, true>(
                acc_dq[dim_tile], output_tile,
                params.scale_softmax_rp_dropout);
            int v_offset = store_lane_seq * seqlen_dq_stride
                + dim_tile * 32 + store_lane_head;
            if (Is_even_store_M || seq_idx < binfo.actual_seqlen_q) {
                inline_buffer_store_dwordx4<vec8_Element<Element>, 1>(
                        value.f16x8, v_offset, gdQ, s_offset, 0);
            }
#else
            #pragma unroll
            for (int vec_pair = 0; vec_pair < 2; ++vec_pair) {
                const auto value = pack_grad_store_gfx936<Element, true>(
                    acc_dq[dim_tile], output_tile, vec_pair, lane_id,
                    params.scale_softmax_rp_dropout);
                int v_offset = store_lane_seq * seqlen_dq_stride
                    + dim_tile * 32 + vec_pair * 16 + store_lane_head;
                if (Is_even_store_M || seq_idx < binfo.actual_seqlen_q) {
                    inline_buffer_store_dwordx2_glc_slc<vec4_Element<Element>, 1>(
                        value.f16x4, v_offset, gdQ, s_offset, 0);
                }
            }
#endif
        }
    }

}
