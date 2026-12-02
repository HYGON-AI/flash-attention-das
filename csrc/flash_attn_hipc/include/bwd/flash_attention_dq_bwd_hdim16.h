// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <algorithm>
#include <block_info.h>
#include "gpu_gemm_hdim16.h"
#include "prefetch.h"
#include "softmax_tiling.h"
#include "utils.h"

// Marches the forward hdim16 dropout mask for dQ's [Q,K] natural-LIT layout.
template<bool Is_even_MN, int WARP_M_, int kBlockN_, typename DataType>
inline __device__ void apply_dropout_bwd_dq_hdim16(
        DataType s_reg[(kBlockN_ / 16) * (WARP_M_ / 16)],
        int actual_seqlen_q,
        int actual_seqlen_k,
        int q_block_start,
        int k_block_start,
        int batch_head_idx,
        unsigned long long seed,
        unsigned long long offset,
        uint32_t p_dropout_in_uint8_t) {
    static_assert(WARP_M_ == 32);
    static_assert(kBlockN_ % 32 == 0);

    const int lane_id = threadIdx.x & 63;
    const int lane_q = lane_id & 15;
    const int lane_k_base = (lane_id >> 4) * 4;
    constexpr int kQTileCount = WARP_M_ / 16;
    constexpr int kKTileCount = kBlockN_ / 16;
    const uint32_t dropout_threshold =
        min(255u, p_dropout_in_uint8_t + 1u);
    const unsigned long long offset_base =
        offset - static_cast<unsigned long long>(lane_id);

    #pragma unroll
    for (int k_tile = 0; k_tile < kKTileCount; ++k_tile) {
        #pragma unroll
        for (int q_tile = 0; q_tile < kQTileCount; ++q_tile) {
            const int s_reg_idx = k_tile * kQTileCount + q_tile;
            #pragma unroll
            for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                const int q_idx =
                    q_block_start + q_tile * 16 + lane_q;
                const int k_idx =
                    k_block_start + k_tile * 16 + lane_k_base + vec_idx;
                const bool valid =
                    Is_even_MN
                    || (q_idx < actual_seqlen_q && k_idx < actual_seqlen_k);
                if (valid) {
                    const uint32_t rand_pack =
                        flash::dropout_rand_2x2_u32(
                            seed, offset_base, batch_head_idx, q_idx, k_idx);
                    const uint32_t rand_value =
                        flash::dropout_rand_2x2_byte(
                            rand_pack, q_idx, k_idx);
                    if (rand_value > dropout_threshold) {
                        s_reg[s_reg_idx].f32[vec_idx] =
                            flash::encode_dropout_sign_bit(
                                s_reg[s_reg_idx].f32[vec_idx]);
                    }
                }
            }
        }
    }
}

// Produces dQ = dS K for one Q row block.
//
// This entry point owns the native D=16 specialization of Q/K/dO loads,
// the 16-wide LDS/compute tile, and the physical-D=16 dQ store.
// Causal/local tile bounds, varlen offsets, and GQA head mapping are inputs to
// the component rather than being reimplemented by the launch layer.
template<class Element, class ElementAccum, bool Is_dropout, bool Is_causal,
         bool Is_local, bool Is_even_MN, bool Is_even_store_M, bool Is_even_K,
         bool Is_first, bool Is_last, bool Seq_parallel, int kBlockM_,
         int kBlockN_, int K, int K_v, int kBlockK_, int WARP_M_, int WARP_N_,
         int STAGES, int USE_BSHD_LAYOUT, typename Params>
inline __device__ void compute_dq_1colblock_hdim16(
        Params &params, int bidb, int bidh, int m_block) {
    static_assert(K == 16 && K_v == 16);
    static_assert(kBlockK_ == 16);
    static_assert(kBlockN_ % 32 == 0);
    static_assert(WARP_M_ == 32 && WARP_N_ == 32);

#ifdef DEBUGING
    ElementAccum *kq_ptr = static_cast<ElementAccum *>(params.kq_ptr);
    ElementAccum *s_ptr = static_cast<ElementAccum *>(params.s_ptr);
    ElementAccum *dp_ptr = static_cast<ElementAccum *>(params.dp_ptr);
    ElementAccum *ds_ptr = static_cast<ElementAccum *>(params.ds_ptr);
#endif

    Element *q_ptr = static_cast<Element *>(params.q_ptr);
    Element *k_ptr = static_cast<Element *>(params.k_ptr);
    Element *v_ptr = static_cast<Element *>(params.v_ptr);
    Element *dq_ptr = static_cast<Element *>(params.dq_ptr);
    Element *do_ptr = static_cast<Element *>(params.do_ptr);
    ElementAccum *softmax_lse_ptr = static_cast<ElementAccum *>(params.softmax_lse_ptr);
    ElementAccum *dsoftmax_sum = static_cast<ElementAccum *>(params.dsoftmax_sum);

    constexpr int WARP_NUM = kBlockM_ / WARP_M_;
    static_assert(kBlockM_ % WARP_M_ == 0);
    static_assert(WARP_NUM > 0);

    extern __shared__ Element smem[];
    Element *scratch_lds = smem;
    Element *K_lds = smem;
    Element *V_lds = K_lds + kBlockN_ * K_v;

    const flash::BlockInfo</*Varlen=*/!Is_even_MN, false, USE_BSHD_LAYOUT> binfo(params, bidb);
    if (m_block < 0 || m_block * kBlockM_ >= binfo.actual_seqlen_q) {
        return;
    }

    if (binfo.actual_seqlen_k == 0) {
        // No K rows means dQ is exactly zero. Store it explicitly instead of
        // returning: the caller's gradient buffer is not zero-initialised, so
        // stale contents (including NaN) would survive the backward pass.
        const int warp_id_zero = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
        const int row_base = m_block * kBlockM_ + warp_id_zero * WARP_M_;

        Element *dq_base =
            dq_ptr
            + binfo.q_offset1(params.dq_batch_stride, params.dq_row_stride, bidb)
            + binfo.q_offset2(params.dq_head_stride, bidh);
        store_zero_grad_rows_hdim16<Is_even_store_M, Element>(
                dq_base, params.dq_row_stride, row_base, WARP_M_,
                binfo.actual_seqlen_q, threadIdx.x & 63);
        return;
    }

    const int seqlen_k_minus_q = binfo.actual_seqlen_k - binfo.actual_seqlen_q;
    const int n_block_min = !Is_local
        ? 0
        : std::max(
            0,
            (m_block * kBlockM_ + seqlen_k_minus_q
                - params.window_size_left) / kBlockN_);
    const int n_block_count = flash::ceil_div(binfo.actual_seqlen_k, kBlockN_);
    const int n_block_max_unclamped =
        (!Is_causal && !Is_local)
        ? n_block_count
        : std::min(n_block_count,flash::ceil_div((m_block + 1) * kBlockM_ + seqlen_k_minus_q + params.window_size_right, kBlockN_));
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
    const int row_offset_k =
        binfo.k_offset1(params.k_batch_stride, params.k_row_stride, bidb)
        + binfo.k_offset2(
            params.k_head_stride, bidh / params.h_h_k_ratio)
        + (n_block_max - 1) * kBlockN_ * seqlen_k_stride;
    const int row_offset_v =
        binfo.k_offset1(params.v_batch_stride, params.v_row_stride, bidb)
        + binfo.k_offset2(
            params.v_head_stride, bidh / params.h_h_k_ratio)
        + (n_block_max - 1) * kBlockN_ * seqlen_v_stride;
    const int row_offset_dO =
        binfo.q_offset1(params.do_batch_stride, params.do_row_stride, bidb)
        + binfo.q_offset2(params.do_head_stride, bidh)
        + m_block * kBlockM_ * seqlen_do_stride;
    const int row_offset_lse = params.cu_seqlens_q == nullptr
        ? (bidb * params.h + bidh) * params.seqlen_q
            + m_block * kBlockM_
        : bidh * params.total_q + binfo.sum_s_q
            + m_block * kBlockM_;
    const int row_offset_dpsum =
        (bidb * params.h + bidh) * params.seqlen_q_rounded
        + m_block * kBlockM_;

    auto gQ = tcp_cache_swizzle_func<K, Element>(q_ptr + row_offset_q);
    auto gK = tcp_cache_swizzle_func<K, Element>(k_ptr + row_offset_k);
    auto gV = tcp_cache_swizzle_func<K_v, Element>(v_ptr + row_offset_v);
    auto gdO = tcp_cache_swizzle_func<K_v, Element>(do_ptr + row_offset_dO);
    ElementAccum *gLSE = softmax_lse_ptr + row_offset_lse;
    ElementAccum *gdPsum = dsoftmax_sum + row_offset_dpsum;

    const int warp_id_vec = threadIdx.x / 64;
    const int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);

    union_vec2_f16x2<Element> q_reg[(WARP_M_ * K) / (64 * 4)];
    union_vec2_f16x2<Element> dO_reg[(WARP_M_ * K_v) / (64 * 4)];
    union_vec4_fp32 acc_dq[(WARP_M_ / 16) * (K / 16)] = {0};

    const int lane_id = threadIdx.x & 63;
    const int lane_q = lane_id & 15;
    constexpr int kQTileCount = WARP_M_ / 16;
    constexpr int kKTileCount = kBlockN_ / 16;
    constexpr int kTileCount = kQTileCount * kKTileCount;

    const int q_seqlen_limit = binfo.actual_seqlen_q - m_block * kBlockM_;
    prefetch_to_vgpr_hdim16<K, kBlockM_, kBlockK_, WARP_M_, Element, ElementAccum, Is_even_MN>(
            gQ, scratch_lds, q_reg, warp_id, q_seqlen_limit, seqlen_q_stride);
    // Q and dO reuse the same scratch region during VGPR materialization.
    flash::wait_all_warp_arrived();
    prefetch_to_vgpr_hdim16<K_v, kBlockM_, kBlockK_, WARP_M_, Element, ElementAccum, Is_even_MN>(
            gdO, scratch_lds, dO_reg, warp_id, q_seqlen_limit, seqlen_do_stride);
    flash::wait_lds_data_arrived<true>();

    float lse[kQTileCount];
    #pragma unroll
    for (int q_tile = 0; q_tile < kQTileCount; ++q_tile) {
        const int q_idx = warp_id * WARP_M_ + q_tile * 16 + lane_q;
        lse[q_tile] =
            Is_even_store_M || q_idx < q_seqlen_limit
            ? gLSE[q_idx]
            : INFINITY;
    }

    float dP_sum_reg[kQTileCount];
    #pragma unroll
    for (int q_tile = 0; q_tile < kQTileCount; ++q_tile) {
        const int q_idx = warp_id * WARP_M_ + q_tile * 16 + lane_q;
        dP_sum_reg[q_tile] =
            Is_even_store_M || q_idx < q_seqlen_limit
            ? gdPsum[q_idx]
            : 0.0f;
    }
    flash::wait_buffer_data_arrived<false>(0);

    const int first_k_seqlen_limit = binfo.actual_seqlen_k - (n_block_max - 1) * kBlockN_;
    prefetch_to_lds_hdim16<K_v, kBlockN_, WARP_NUM, WARP_N_, Element, Is_even_MN>(
            gV, V_lds, warp_id, seqlen_v_stride, first_k_seqlen_limit);
    prefetch_to_lds_hdim16<K, kBlockN_, WARP_NUM, WARP_N_, Element, Is_even_MN>(
            gK, K_lds, warp_id, seqlen_k_stride, first_k_seqlen_limit);

    auto pointwise_mult = [](float p, float dp, float d) {
        return p * (!Is_dropout || p >= 0 ? dp - d : d);
    };

    for (int n_block = n_block_max - 1; n_block >= n_block_min; --n_block) {

        union_vec4_fp32 dp_reg[kTileCount];

        // dP consumes V first and leaves the following K stream in flight.
        gemm_tt_kq_hdim16<K_v, kBlockN_, kBlockK_, WARP_N_, WARP_M_, WARP_NUM, Element, ElementAccum, Is_even_MN, true>(
                dO_reg, V_lds, dp_reg, warp_id);

        // K remains the second stream and is needed by both QK and dQ.
        flash::wait_buffer_data_arrived<true>(0);

        union_vec4_fp32 s_reg[kTileCount];

        // S = Q K^T.
        gemm_tt_kq_hdim16<K, kBlockN_, kBlockK_, WARP_N_, WARP_M_, WARP_NUM, Element, ElementAccum, Is_even_MN, false>(
                q_reg, K_lds, s_reg, warp_id);

        const int next_k_seqlen_limit = binfo.actual_seqlen_k - (n_block - 1) * kBlockN_;
        if (n_block > n_block_min) {
            // dP was the last reader of V. Start the next V load while the
            // remaining computation consumes the current K tile.
            *(uint64_t *)&gV -= kBlockN_ * seqlen_v_stride * sizeof(Element);
            prefetch_to_lds_hdim16<K_v, kBlockN_, WARP_NUM, WARP_N_, Element, Is_even_MN>(
                    gV, V_lds, warp_id, seqlen_v_stride, next_k_seqlen_limit);
        }

        auto s_reg_tiles = reinterpret_cast<union_vec4_fp32 (*)[4]>(s_reg);
        const int q_warp_limit = q_seqlen_limit - warp_id * WARP_M_;
        const int k_seqlen_limit = binfo.actual_seqlen_k - n_block * kBlockN_;
        if (q_warp_limit > 0) {
            constexpr int pred = Is_local ? 3 : (Is_causal ? 1 : 0);
            constexpr int kMaskBlockCount = kBlockN_ / 32;
            #pragma unroll
            for (int mask_block = 0; mask_block < kMaskBlockCount; ++mask_block) {
                auto mask_tiles = reinterpret_cast<union_vec4_fp32 (*)[4]>(s_reg + mask_block * 4);
                const int remaining_k = k_seqlen_limit - mask_block * 32;
                if (remaining_k <= 0) {
                    #pragma unroll
                    for (int frag_idx = 0; frag_idx < 4; ++frag_idx) {
                        #pragma unroll
                        for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                            mask_tiles[0][frag_idx].f32[vec_idx] = -INFINITY;
                        }
                    }
                } else {
                    apply_mask_bwd_gfx938<Is_even_MN, pred>(
                        mask_tiles,
                        q_warp_limit,
                        remaining_k,
                        m_block * kBlockM_ + warp_id * WARP_M_ + seqlen_k_minus_q - n_block * kBlockN_ - mask_block * 32,
                        params.window_size_left,
                        params.window_size_right);
                }
            }
        }

        scale_apply_exp2_bwd_seq_q_major</*Scale_max=*/false, WARP_M_, kBlockN_>(
                s_reg_tiles, lse, params.scale_softmax_log2);

        if constexpr (Is_dropout) {
            apply_dropout_bwd_dq_hdim16<Is_even_MN, WARP_M_, kBlockN_, union_vec4_fp32>(
                    s_reg,
                    binfo.actual_seqlen_q,
                    binfo.actual_seqlen_k,
                    m_block * kBlockM_ + warp_id * WARP_M_,
                    n_block * kBlockN_,
                    bidb * params.h + bidh,
                    bwd_dropout_seed_hdim16(params),
                    bwd_dropout_offset_hdim16(params) + ((bidb * params.h + bidh) << 6) + lane_id,
                    params.p_dropout_in_uint8_t);
        }

        union_vec4_fp32 dS_reg[kTileCount];
        #pragma unroll
        for (int k_tile = 0; k_tile < kKTileCount; ++k_tile) {
            #pragma unroll
            for (int q_tile = 0; q_tile < kQTileCount; ++q_tile) {
                const int tile_idx = k_tile * kQTileCount + q_tile;
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                    dS_reg[tile_idx].f32[vec_idx] =
                        pointwise_mult(
                            s_reg[tile_idx].f32[vec_idx],
                            dp_reg[tile_idx].f32[vec_idx],
                            dP_sum_reg[q_tile]);
                }
            }
        }

        union_vec2_f16x2<Element> dS_reg_f16[kTileCount];
        auto dS_reg_tiles = reinterpret_cast<union_vec4_fp32 (*)[4]>(dS_reg);
        auto dS_reg_f16_tiles = reinterpret_cast<union_vec2_f16x2<Element> (*)[4]>( dS_reg_f16);
        convert_pk_type<WARP_M_, kBlockN_, Element>(dS_reg_f16_tiles, dS_reg_tiles);

        // dQ += dS K, directly into dQ[WARP_M, 16].
        gpu_gemm_A_in_reg_hdim16<kBlockN_ / 16, WARP_M_ / 16, K / 16, true/*Is_N_Layout_A*/, true/*Is_N_Layout_B*/, Element, ElementAccum>(
                dS_reg_f16, K_lds, acc_dq);

        if (n_block > n_block_min) {
            flash::wait_lds_data_arrived<true>();
            *(uint64_t *)&gK -= kBlockN_ * seqlen_k_stride * sizeof(Element);
            prefetch_to_lds_hdim16<K, kBlockN_, WARP_NUM, WARP_N_, Element, Is_even_MN>(
                    gK, K_lds, warp_id, seqlen_k_stride, next_k_seqlen_limit);
        }
    }

    dq_ptr = dq_ptr + binfo.q_offset1(params.dq_batch_stride, params.dq_row_stride, bidb) + binfo.q_offset2(params.dq_head_stride, bidh);
    auto gdQ = tcp_cache_swizzle_func<K, Element>(dq_ptr);

    const int store_lane_seq = lane_id & 15;
    const int store_lane_head = (lane_id >> 4) * 4;
    #pragma unroll
    for (int output_tile = 0; output_tile < kQTileCount; ++output_tile) {
        const int seq_base = m_block * kBlockM_ + warp_id * WARP_M_ + output_tile * 16;
        const int seq_idx = seq_base + store_lane_seq;
        int s_offset = seq_base * seqlen_dq_stride;
        int v_offset = store_lane_seq * seqlen_dq_stride + store_lane_head;
        const int known_offset = 0;

        vec4_Element<Element> value;
        #pragma unroll
        for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
            value[vec_idx] = DownCast<float, Element, true>(
                acc_dq[output_tile].f32[vec_idx] * params.scale_softmax_rp_dropout);
        }

        if (Is_even_store_M || seq_idx < binfo.actual_seqlen_q) {
            inline_buffer_store_dwordx2_glc_slc<vec4_Element<Element>, 1>(
                    value, v_offset, gdQ, s_offset, known_offset);
        }
    }
}
