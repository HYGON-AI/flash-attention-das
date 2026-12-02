// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <algorithm>
#include <block_info.h>
#include "gpu_gemm_hdim16.h"
#include "prefetch.h"
#include "softmax_tiling.h"
#include "utils.h"

// Reproduce forward dropout masks using the hdim16 natural-LIT coordinates:
//   K row = K_tile * 16 + (lane_id & 15)
//   Q col = Q_tile * 16 + (lane_id >> 4) * 4 + vec_idx.
// Dropped P values are marked through the sign bit and decoded by the later
// P conversion.
template<bool Is_even_MN, int kBlockM_, int WARP_N_, typename DataType>
inline __device__ void apply_dropout_bwd_hdim16(
        DataType s_reg[(WARP_N_ / 16) * (kBlockM_ / 16)],
        int actual_seqlen_q,
        int actual_seqlen_k,
        int q_block_start,
        int k_block_start,
        int batch_head_idx,
        unsigned long long seed,
        unsigned long long offset,
        uint32_t p_dropout_in_uint8_t) {
    static_assert(WARP_N_ == 32);
    static_assert(kBlockM_ % 32 == 0);

    const int lane_id = threadIdx.x & 63;
    const int lane_k = lane_id & 15;
    const int lane_q_base = (lane_id >> 4) * 4;
    const int q_tile_count = kBlockM_ / 32;
    const uint32_t dropout_threshold =
        min(255u, p_dropout_in_uint8_t + 1u);
    const unsigned long long offset_base =
        offset - static_cast<unsigned long long>(lane_id);

    #pragma unroll
    for (int mi = 0; mi < q_tile_count; ++mi) {
        #pragma unroll
        for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
            #pragma unroll
            for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                const int q_idx =
                    q_block_start
                    + mi * 32
                    + min_tile_m * 16
                    + lane_q_base
                    + vec_idx;
                #pragma unroll
                for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    const int k_idx =
                        k_block_start + min_tile_n * 16 + lane_k;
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
                            const int s_reg_idx =
                                mi * 4 + min_tile_m * 2 + min_tile_n;
                            s_reg[s_reg_idx].f32[vec_idx] =
                                flash::encode_dropout_sign_bit(
                                    s_reg[s_reg_idx].f32[vec_idx]);
                        }
                    }
                }
            }
        }
    }
}

// Produces dV = P^T dO and dK = dS^T Q for one K/V column block.
//
// This entry point owns the native 16-wide specialization of Q/K/V/dO loads,
// the D=16 LDS/compute tile, and the physical-D=16 dK/dV stores. Version 1
// targets fp16/bf16, equal QK/V head dimensions, GQA, cumulative varlen,
// causal/local masking, and dropout on gfx936/gfx938. ALiBi and softcap are not
// implemented by this specialization.
template<class Element, class ElementAccumType, bool Is_dropout,
         bool Is_causal, bool Is_local, bool Is_even_MN, bool Is_even_store_N,
         bool Is_even_M, bool Is_even_K, bool Is_first, bool Is_last,
         bool Seq_parallel, int kBlockM_, int kBlockN_, int K, int K_v,
         int kBlockK_, int WARP_M_, int WARP_N_, bool USE_BSHD_LAYOUT,
         typename Params>
inline __device__ void compute_dk_dv_1colblock_hdim16(
        Params &params, int bidb, int bidh, int n_block) {
    static_assert(K == 16 && K_v == 16);
    static_assert(kBlockK_ == 16);
    // apply_mask_bwd_gfx938 specializes one 32x32 fragment.
    static_assert(kBlockM_ % 32 == 0);
    static_assert(WARP_N_ == 32);
    // The shared 938 mask helper skips causal work when
    // abs(M_minus_N) >= 128; that fast path assumes a 128-wide K/V block.
    static_assert(kBlockN_ == 128);

#ifdef DEBUGING
    ElementAccumType *kq_ptr = static_cast<ElementAccumType *>(params.kq_ptr);
    ElementAccumType *s_ptr = static_cast<ElementAccumType *>(params.s_ptr);
    ElementAccumType *dp_ptr = static_cast<ElementAccumType *>(params.dp_ptr);
    ElementAccumType *ds_ptr = static_cast<ElementAccumType *>(params.ds_ptr);
#endif

    Element *q_ptr = static_cast<Element *>(params.q_ptr);
    Element *k_ptr = static_cast<Element *>(params.k_ptr);
    Element *v_ptr = static_cast<Element *>(params.v_ptr);
    Element *dk_ptr = static_cast<Element *>(params.dk_ptr);
    Element *dv_ptr = static_cast<Element *>(params.dv_ptr);
    Element *do_ptr = static_cast<Element *>(params.do_ptr);
    ElementAccumType *softmax_lse_ptr = static_cast<ElementAccumType *>(params.softmax_lse_ptr);
    ElementAccumType *dsoftmax_sum = static_cast<ElementAccumType *>(params.dsoftmax_sum);

    // dK/dV waves are distributed only along the K/V sequence dimension.
    // WARP_M_ is the reduction microtile within each wave, not a wave axis.
    constexpr int WARP_NUM = kBlockN_ / WARP_N_;
    static_assert(kBlockN_ % WARP_N_ == 0);
    static_assert(WARP_NUM > 0);

    extern __shared__ Element smem[];

    constexpr bool Is_store_Q = true;
    constexpr bool Is_store_dO = true;
    constexpr bool Is_preload_Q = true;
    constexpr bool Is_preload_dO = true;

    Element* K_lds = (Element*)&(smem);
    Element* dO_lds = K_lds;
    Element* V_lds = K_lds;
    Element* Q_lds = Is_store_Q ? dO_lds + kBlockM_ * K_v : dO_lds;


    auto pointwise_mult = [](float p, float dp, float d) {
        return p * (!Is_dropout || p >= 0 ? dp - d : d);
    };

    const int lane_id = threadIdx.x & 63;

    const flash::BlockInfo</*Varlen=*/!Is_even_M, false, USE_BSHD_LAYOUT> binfo(params, bidb);
    if (n_block * kBlockN_ >= binfo.actual_seqlen_k) {
        // Entirely past the rows this sequence owns; writing here would run
        // into the next sequence's packed rows.
        return;
    }

    if (binfo.actual_seqlen_q == 0) {
        // No Q rows means dK/dV are exactly zero. Store them explicitly instead
        // of returning: the caller's gradient buffers are not zero-initialised,
        // so stale contents (including NaN) would survive the backward pass.
        const int warp_id_zero = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
        const int row_base = n_block * kBlockN_ + warp_id_zero * WARP_N_;

        Element *dv_base =
            dv_ptr
            + binfo.k_offset1_write(params.dv_batch_stride, params.dv_row_stride, bidb)
            + binfo.k_offset2(params.dv_head_stride, bidh);
        store_zero_grad_rows_hdim16<Is_even_store_N, Element>(
                dv_base, params.dv_row_stride, row_base, WARP_N_,
                binfo.actual_seqlen_k, lane_id);

        Element *dk_base =
            dk_ptr
            + binfo.k_offset1_write(params.dk_batch_stride, params.dk_row_stride, bidb)
            + binfo.k_offset2(params.dk_head_stride, bidh);
        store_zero_grad_rows_hdim16<Is_even_store_N, Element>(
                dk_base, params.dk_row_stride, row_base, WARP_N_,
                binfo.actual_seqlen_k, lane_id);
        return;
    }

    const int seqlen_k_minus_q = binfo.actual_seqlen_k - binfo.actual_seqlen_q;
    const int m_block_count = flash::ceil_div(binfo.actual_seqlen_q, kBlockM_);
    const int m_block_min = (!Is_causal && !Is_local) ? 0
        : std::max(
            0,
            (n_block * kBlockN_ - seqlen_k_minus_q - params.window_size_right) / kBlockM_);
    const int m_block_max_unclamped = !Is_local ? m_block_count
        : std::min(
            m_block_count,
            flash::ceil_div(
                (n_block + 1) * kBlockN_ - seqlen_k_minus_q + params.window_size_left, kBlockM_));
    const int m_block_max = Is_local
        ? std::max(1, m_block_max_unclamped)
        : m_block_max_unclamped;

    const int seqlen_q_stride = params.q_row_stride;
    const int seqlen_k_stride = params.k_row_stride;
    const int seqlen_v_stride = params.v_row_stride;
    const int seqlen_do_stride = params.do_row_stride;
    const int seqlen_dk_stride = params.dk_row_stride;
    const int seqlen_dv_stride = params.dv_row_stride;

    const int row_offset_q =
        binfo.q_offset1(params.q_batch_stride, params.q_row_stride, bidb)
        + binfo.q_offset2(params.q_head_stride, bidh)
        + (m_block_max - 1) * kBlockM_ * seqlen_q_stride;
    const int row_offset_k =
        binfo.k_offset1(params.k_batch_stride, params.k_row_stride, bidb)
        + binfo.k_offset2(
            params.k_head_stride, bidh / params.h_h_k_ratio)
        + n_block * kBlockN_ * seqlen_k_stride;
    const int row_offset_v =
        binfo.k_offset1(params.v_batch_stride, params.v_row_stride, bidb)
        + binfo.k_offset2(
            params.v_head_stride, bidh / params.h_h_k_ratio)
        + n_block * kBlockN_ * seqlen_v_stride;
    const int row_offset_dO =
        binfo.q_offset1(params.do_batch_stride, params.do_row_stride, bidb)
        + binfo.q_offset2(params.do_head_stride, bidh)
        + (m_block_max - 1) * kBlockM_ * seqlen_do_stride;
    const int row_offset_lse = params.cu_seqlens_q == nullptr
        ? (bidb * params.h + bidh) * params.seqlen_q
            + (m_block_max - 1) * kBlockM_
        : bidh * params.total_q + binfo.sum_s_q
            + (m_block_max - 1) * kBlockM_;
    const int row_offset_dpsum =
        (bidb * params.h + bidh) * params.seqlen_q_rounded
        + (m_block_max - 1) * kBlockM_;

    auto gQ = tcp_cache_swizzle_func<K, Element>(q_ptr + row_offset_q);
    auto gK = tcp_cache_swizzle_func<K, Element>(k_ptr + row_offset_k);
    auto gV = tcp_cache_swizzle_func<K_v, Element>(v_ptr + row_offset_v);
    auto gdO = tcp_cache_swizzle_func<K_v, Element>(
        do_ptr + row_offset_dO);

    ElementAccumType *gLSE =
        softmax_lse_ptr + row_offset_lse;
    ElementAccumType *gdPsum =
        dsoftmax_sum + row_offset_dpsum;

    const int warp_id_vec = threadIdx.x / 64;
    const int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);

    union_vec2_f16x2<Element> k_reg[(WARP_N_ * K) / (64 * 4)];
    union_vec2_f16x2<Element> v_reg[(WARP_N_ * K_v) / (64 * 4)];

    __builtin_amdgcn_sched_barrier(0);
    prefetch_to_vgpr_hdim16<K_v, kBlockN_, kBlockK_, WARP_N_, Element, ElementAccumType, Is_even_MN>(
        gV, V_lds, v_reg, warp_id, binfo.actual_seqlen_k - n_block * kBlockN_, seqlen_v_stride);
    // V and K reuse the same LDS scratch. Every wave must finish reading V
    // before any wave starts replacing that region with K.
    flash::wait_all_warp_arrived();
    prefetch_to_vgpr_hdim16<K, kBlockN_, kBlockK_, WARP_N_, Element, ElementAccumType, Is_even_MN>(
        gK, K_lds, k_reg, warp_id, binfo.actual_seqlen_k - n_block * kBlockN_, seqlen_k_stride);
    // Q/dO overwrite the K/V scratch region below.
    flash::wait_all_warp_arrived();
    __builtin_amdgcn_sched_barrier(0);

    if constexpr (Is_preload_Q) {
        prefetch_to_lds_hdim16<K, kBlockM_, WARP_NUM, WARP_N_, Element, Is_even_M>(
            gQ, Q_lds, warp_id, seqlen_q_stride, binfo.actual_seqlen_q - (m_block_max - 1) * kBlockM_);
    }
    if constexpr (Is_preload_dO) {
        prefetch_to_lds_hdim16<K_v, kBlockM_, WARP_NUM, WARP_N_, Element, Is_even_M>(
                gdO, dO_lds, warp_id, seqlen_do_stride, binfo.actual_seqlen_q - (m_block_max - 1) * kBlockM_);
    }

    union_vec4_fp32 acc_dv[(WARP_N_ / 16) * (K_v / 16)] = {0};
    union_vec4_fp32 acc_dk[(WARP_N_ / 16) * (K / 16)] = {0};

    for (int m_block = m_block_max - 1; m_block >= m_block_min; --m_block) {
        // c mini tile is [WARP_N_, kBlockM_]
        union_vec4_fp32 s_reg[(WARP_N_ / 16) * (kBlockM_ / 16)];

        // QK GEMM: S^T = K Q^T.
        gemm_tt_kq_hdim16<K, kBlockM_, kBlockK_, WARP_M_, WARP_N_, WARP_NUM, Element, ElementAccumType, Is_even_MN, true>(
            k_reg, Q_lds, s_reg, warp_id);

        float lse[kBlockM_ / 4];
        #pragma unroll
        for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
            #pragma unroll
            for (int mi = 0; mi < kBlockM_ / 32; ++mi) {
                #pragma unroll
                for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                    // LSE is indexed by Q. In the natural LIT S^T layout,
                    // a lane owns four adjacent Q columns per 16-row tile.
                    const int lse_idx = mi * 32 + min_tile_m * 16 + (lane_id >> 4) * 4 + vec_idx;
                    lse[(mi * 2 + min_tile_m) * 4 + vec_idx] =
                        Is_even_M || lse_idx < binfo.actual_seqlen_q - m_block * kBlockM_
                        ? gLSE[lse_idx]
                        : INFINITY;
                }
            }
        }

        // The hdim16 QK fragment uses the same physical order as gfx938
        // dK/dV: s_reg[Q_tile * 2 + K_tile]. Each 32-column Q subtile
        // occupies one contiguous group of four union_vec4_fp32 registers.
        {
            constexpr int kMaskTileCount = kBlockM_ / 32;
            const int seqlen_q_limit = binfo.actual_seqlen_q - m_block * kBlockM_;
            const int seqlen_k_limit = binfo.actual_seqlen_k - n_block * kBlockN_ - warp_id * WARP_N_;
            const int mask_k_start = n_block * kBlockN_ + warp_id * WARP_N_;

            #pragma unroll
            for (int mi = 0; mi < kMaskTileCount; ++mi) {
                auto mask_s_reg = reinterpret_cast<union_vec4_fp32 (*)[4]>(s_reg + mi * 4);
                const int mask_q_limit = seqlen_q_limit - mi * 32;
                if (mask_q_limit <= 0) {
                    #pragma unroll
                    for (int frag_idx = 0; frag_idx < 4; ++frag_idx) {
                        #pragma unroll
                        for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                            mask_s_reg[0][frag_idx].f32[vec_idx] = -INFINITY;
                        }
                    }
                } else {
                    const int mask_q_start = m_block * kBlockM_ + mi * 32;
                    constexpr int pred = Is_local ? 3 : (Is_causal ? 2 : 0);
                    apply_mask_bwd_gfx938<Is_even_MN, pred>(
                            mask_s_reg,
                            seqlen_k_limit,
                            mask_q_limit,
                            mask_k_start - seqlen_k_minus_q - mask_q_start,
                            params.window_size_right,
                            params.window_size_left);
                }
            }
        }


        float dP_sum_reg[kBlockM_ / 4];
        #pragma unroll
        for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
            #pragma unroll
            for (int mi = 0; mi < kBlockM_ / 32; ++mi) {
                #pragma unroll
                for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                    const int dPsum_idx = mi * 32 + min_tile_m * 16 + (lane_id >> 4) * 4 + vec_idx;
                    dP_sum_reg[(mi * 2 + min_tile_m) * 4 + vec_idx] =
                        Is_even_M || dPsum_idx < binfo.actual_seqlen_q - m_block * kBlockM_
                        ? gdPsum[dPsum_idx]
                        : 0.0f;
                }
            }
        }

        auto s_reg_tiles = reinterpret_cast<union_vec4_fp32 (*)[4]>(s_reg);
        scale_apply_exp2_bwd</*Scale_max=*/false, kBlockM_, WARP_N_>(s_reg_tiles, lse, params.scale_softmax_log2);

        if constexpr (Is_dropout) {
            const unsigned long long offset = bwd_dropout_offset_hdim16(params) + ((bidb * params.h + bidh) << 6) + lane_id;
            apply_dropout_bwd_hdim16<Is_even_MN, kBlockM_, WARP_N_, union_vec4_fp32>(
                    s_reg,
                    binfo.actual_seqlen_q,
                    binfo.actual_seqlen_k,
                    m_block * kBlockM_,
                    n_block * kBlockN_ + warp_id * WARP_N_,
                    bidb * params.h + bidh,
                    bwd_dropout_seed_hdim16(params),
                    offset,
                    params.p_dropout_in_uint8_t);
        }

        union_vec2_f16x2<Element> p_reg[(WARP_N_ / 16) * (kBlockM_ / 16)];
        auto p_reg_tiles = reinterpret_cast<union_vec2_f16x2<Element> (*)[4]>(p_reg);
        if constexpr (Is_dropout) {
            const int warp_m_id = warp_id / (kBlockN_ / WARP_N_);
            const int warp_n_id = warp_id & ((kBlockN_ / WARP_N_) - 1);
            convert_pk_type_dropout_dv_hdim16<kBlockM_, WARP_N_, Element, Is_even_MN>(
                    p_reg_tiles,
                    s_reg_tiles,
                    binfo.actual_seqlen_q,
                    binfo.actual_seqlen_k,
                    m_block * kBlockM_ + warp_m_id * WARP_M_,
                    n_block * kBlockN_ + warp_n_id * WARP_N_,
                    bidb * params.h + bidh,
                    bwd_dropout_seed_hdim16(params),
                    bwd_dropout_offset_hdim16(params) + ((bidb * params.h + bidh) << 6) + lane_id,
                    params.p_dropout_in_uint8_t,
                    params.rp_dropout);
        } else {
            convert_pk_type<kBlockM_, WARP_N_, Element>(p_reg_tiles, s_reg_tiles);
        }

        // dO is prefetched into a block-wide LDS region by multiple waves.
        // Wait for all global-to-LDS writes and synchronize the block before
        // the dV GEMM reads the complete dO tile.
        flash::wait_buffer_data_arrived<true>(0);

        {
            // dV += P^T dO, directly into dV[N, 16].
            gpu_gemm_A_in_reg_hdim16<kBlockM_ / 16, WARP_N_ / 16, K_v / 16, true/*Is_N_Layout_A*/, true/*Is_N_Layout_B*/, Element, ElementAccumType>(
                p_reg, dO_lds, acc_dv);
        }

        union_vec4_fp32 dp_reg[(WARP_N_ / 16) * (kBlockM_ / 16)] = {0};

        // dP GEMM: dP^T = V dO^T.
        // dO is already resident in LDS, so this call only needs per-tile
        // lgkmcnt waits for its ds_read_b64 instructions.
        gemm_tt_kq_hdim16<K_v, kBlockM_, kBlockK_, WARP_M_, WARP_N_, WARP_NUM, Element, ElementAccumType, Is_even_MN, false>(
                v_reg, dO_lds, dp_reg, warp_id);

        union_vec4_fp32 dS_reg[(WARP_N_ / 16) * (kBlockM_ / 16)];
        // s_reg, dp_reg and dS_reg share the same [Q_tile][K_tile]
        // fragment order. Each lane's four values are four adjacent Q
        // columns for one fixed head-dim column.
        #pragma unroll
        for (int q_tile = 0; q_tile < kBlockM_ / 16; ++q_tile) {
            #pragma unroll
            for (int k_tile = 0; k_tile < WARP_N_ / 16; ++k_tile) {
                const int tile_idx = q_tile * (WARP_N_ / 16) + k_tile;
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                    dS_reg[tile_idx].f32[vec_idx] =
                        pointwise_mult(
                            s_reg[tile_idx].f32[vec_idx],
                            dp_reg[tile_idx].f32[vec_idx],
                            dP_sum_reg[q_tile * 4 + vec_idx]);
                }
            }
        }

        union_vec2_f16x2<Element> dS_reg_f16[(WARP_N_ / 16) * (kBlockM_ / 16)];
        {
            auto dS_reg_tiles = reinterpret_cast<union_vec4_fp32 (*)[4]>(dS_reg);
            auto dS_reg_f16_tiles = reinterpret_cast<union_vec2_f16x2<Element> (*)[4]>(dS_reg_f16);
            convert_pk_type<kBlockM_, WARP_N_, Element>(dS_reg_f16_tiles, dS_reg_tiles);
        }
        // dK GEMM: dK += dS^T Q, directly into dK[N, 16].
        gpu_gemm_A_in_reg_hdim16<kBlockM_ / 16, WARP_N_ / 16, K / 16, true/*Is_N_Layout_A*/, true/*Is_N_Layout_B*/, Element, ElementAccumType>(
                dS_reg_f16, Q_lds, acc_dk);

        if (m_block > m_block_min) {
            // Current Q/dO LDS readers must finish before the cooperative
            // prefetch overwrites the same block-wide regions.
            flash::wait_lds_data_arrived<true>();

            gLSE -= kBlockM_;
            gdPsum -= kBlockM_;
            *(uint64_t *)&gQ -= (kBlockM_ * seqlen_q_stride) * sizeof(Element);
            *(uint64_t *)&gdO -= (kBlockM_ * seqlen_do_stride) * sizeof(Element);

            const int next_seqlen_q_limit = binfo.actual_seqlen_q - (m_block - 1) * kBlockM_;
            if constexpr (Is_preload_Q) {
                prefetch_to_lds_hdim16<K, kBlockM_, WARP_NUM, WARP_N_,Element, Is_even_M>(
                        gQ, Q_lds, warp_id, seqlen_q_stride, next_seqlen_q_limit);
            }
            if constexpr (Is_preload_dO) {
                prefetch_to_lds_hdim16<K_v, kBlockM_, WARP_NUM, WARP_N_,Element, Is_even_M>(
                        gdO, dO_lds, warp_id, seqlen_do_stride, next_seqlen_q_limit);
            }
        }
    }

    constexpr int kOutputTileCount = WARP_N_ / 16;
    const int store_lane_seq = lane_id & 15;
    const int store_lane_head = (lane_id >> 4) * 4;

    dv_ptr = dv_ptr + binfo.k_offset1_write(params.dv_batch_stride, params.dv_row_stride, bidb) + binfo.k_offset2(params.dv_head_stride, bidh);
    auto gdV = tcp_cache_swizzle_func<K_v, Element>(dv_ptr);

    #pragma unroll
    for (int output_tile = 0; output_tile < kOutputTileCount; ++output_tile) {
        const int seq_base = n_block * kBlockN_ + warp_id * WARP_N_ + output_tile * 16;
        const int seq_idx = seq_base + store_lane_seq;
        int s_offset = seq_base * seqlen_dv_stride;
        int v_offset = store_lane_seq * seqlen_dv_stride + store_lane_head;
        const int known_offset = 0;

        vec4_Element<Element> value;
        #pragma unroll
        for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
            value[vec_idx] = DownCast<float, Element, true>(
                acc_dv[output_tile].f32[vec_idx]);
        }

        if (Is_even_store_N || seq_idx < binfo.actual_seqlen_k) {
            inline_buffer_store_dwordx2_glc_slc<vec4_Element<Element>, 1>(
                    value, v_offset, gdV, s_offset, known_offset);
        }
    }

    dk_ptr = dk_ptr + binfo.k_offset1_write(params.dk_batch_stride, params.dk_row_stride, bidb) + binfo.k_offset2(params.dk_head_stride, bidh);
    auto gdK = tcp_cache_swizzle_func<K, Element>(dk_ptr);

    #pragma unroll
    for (int output_tile = 0; output_tile < kOutputTileCount; ++output_tile) {
        const int seq_base = n_block * kBlockN_ + warp_id * WARP_N_ + output_tile * 16;
        const int seq_idx = seq_base + store_lane_seq;
        int s_offset = seq_base * seqlen_dk_stride;
        int v_offset = store_lane_seq * seqlen_dk_stride + store_lane_head;
        const int known_offset = 0;

        vec4_Element<Element> value;
        #pragma unroll
        for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
            value[vec_idx] = DownCast<float, Element, true>(
                acc_dk[output_tile].f32[vec_idx]
                * params.scale_softmax_rp_dropout);
        }

        if (Is_even_store_N || seq_idx < binfo.actual_seqlen_k) {
            inline_buffer_store_dwordx2_glc_slc<vec4_Element<Element>, 1>(
                    value, v_offset, gdK, s_offset, known_offset);
        }
    }
}
