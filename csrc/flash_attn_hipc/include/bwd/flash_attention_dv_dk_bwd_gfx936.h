// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <type_traits>

#include <algorithm>
#include <block_info.h>
#include "gpu_gemm_gfx936.h"
#include "prefetch_gfx936.h"
#include "softmax_tiling_gfx936.h"
#include "utils.h"

// Reproduce forward dropout masks using the gfx936 interleaved coordinates:
//   K row = k_block_start + min_tile_n*16 + (lane_id&15)
//   Q col = q_block_start + mi*32 + (lane_id>>4)*8 + min_tile_m*4 + vec_idx.
// Dropped P values are marked through the sign bit and decoded by the later
// P conversion.
template<bool Is_even_MN, int kBlockM_, int WARP_N_, typename DataType>
inline __device__ void apply_dropout_bwd_gfx936(
        DataType s_reg[(WARP_N_ / 32) * (kBlockM_ / 32)][4],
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
    const int lane_q_base = (lane_id >> 4) * 8;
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
                const int q_idx = q_block_start + mi * 32 + min_tile_m * 4 + lane_q_base + vec_idx;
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
                            const int s_reg_idx = min_tile_m * 2 + min_tile_n;
                            s_reg[mi][s_reg_idx].f32[vec_idx] =
                                flash::encode_dropout_sign_bit(
                                        s_reg[mi][s_reg_idx].f32[vec_idx]);
                        }
                    }
                }
            }
        }
    }
}

// Produces dV = P^T dO and dK = dS^T Q for one K/V column block.
//
// This entry point owns the D32 extension of Q/K/V/dO loads,
// the natural 16-column LDS/compute tiles, and the physical-D32 dK/dV stores. Version 1
// targets fp16/bf16, equal QK/V head dimensions, GQA, cumulative varlen,
// causal/local masking, and dropout on gfx936/gfx938. ALiBi and softcap are not
// implemented by this specialization.
template<class Element, class ElementAccumType, bool Is_dropout,
         bool Is_causal, bool Is_local, bool Is_even_MN, bool Is_even_store_N,
         bool Is_even_M, bool Is_even_K, bool Is_first, bool Is_last,
         bool Seq_parallel, int kBlockM_, int kBlockN_, int K, int K_v,
         int kBlockK_, int WARP_M_, int WARP_N_, bool USE_BSHD_LAYOUT,
         typename Params>
inline __device__ void compute_dk_dv_1colblock_gfx936(Params &params, int bidb, int bidh, int n_block) {
        static_assert(kBlockK_ == 32);
        // Each mask call handles one 32x32 tile.
        static_assert(kBlockM_ % 32 == 0);
        static_assert(WARP_N_ == 32);
        static_assert(K > 0 && K % 32 == 0);
        static_assert(K_v > 0 && K_v % 32 == 0);
        // Four waves each own 32 K/V rows.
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

        // Only D128 dK/dV benefits from full-tile double buffering in the
        // measured workloads. Keep the original partial waits for other sizes.
        constexpr bool Use_pipeline = K == 128 && K_v == 128;
        constexpr bool Use_full_q_tiles = Use_pipeline || (K == 32 && K_v == 32);
        constexpr int kStages = Use_pipeline ? 2 : 1;
        constexpr int kStageElements = kBlockM_ * (K + K_v);
        int stage = 0;
        Element* K_lds = smem;
        Element* dO_lds = K_lds;
        Element* V_lds = K_lds;
        Element* Q_lds = Is_store_Q ? dO_lds + kBlockM_ * K_v : dO_lds;


        auto pointwise_mult = [](float p, float dp, float d) {
            return p * (!Is_dropout || p >= 0 ? dp - d : d);
        };

        const int lane_id = threadIdx.x & 63;

        const flash::BlockInfo</*Varlen=*/true, false, USE_BSHD_LAYOUT> binfo(params, bidb);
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

            Element *dv_base = dv_ptr
                + binfo.k_offset1_write(params.dv_batch_stride, params.dv_row_stride, bidb)
                + binfo.k_offset2(params.dv_head_stride, bidh);
            store_zero_grad_rows_gfx936<Is_even_store_N, Element, K_v>(
                    dv_base, params.dv_row_stride, row_base, WARP_N_,
                    binfo.actual_seqlen_k, lane_id);

            Element *dk_base = dk_ptr
                + binfo.k_offset1_write(params.dk_batch_stride, params.dk_row_stride, bidb)
                + binfo.k_offset2(params.dk_head_stride, bidh);
            store_zero_grad_rows_gfx936<Is_even_store_N, Element, K>(
                    dk_base, params.dk_row_stride, row_base, WARP_N_,
                    binfo.actual_seqlen_k, lane_id);
            return;
        }

        const int seqlen_k_minus_q = binfo.actual_seqlen_k - binfo.actual_seqlen_q;
        const int m_block_count = flash::ceil_div(binfo.actual_seqlen_q, kBlockM_);
        const int m_block_min = (!Is_causal && !Is_local) ? 0 : std::max(0,
                (n_block * kBlockN_ - seqlen_k_minus_q - params.window_size_right) / kBlockM_);
        const int m_block_max_unclamped = !Is_local ? m_block_count : std::min(
                m_block_count,
                flash::ceil_div((n_block + 1) * kBlockN_ - seqlen_k_minus_q + params.window_size_left, kBlockM_));
        const int m_block_max = Is_local ?
            std::max(1, m_block_max_unclamped):
            m_block_max_unclamped;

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
            + binfo.k_offset2(params.k_head_stride, bidh / params.h_h_k_ratio)
            + n_block * kBlockN_ * seqlen_k_stride;
        const int row_offset_v =
            binfo.k_offset1(params.v_batch_stride, params.v_row_stride, bidb)
            + binfo.k_offset2(params.v_head_stride, bidh / params.h_h_k_ratio)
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
        auto gdO = tcp_cache_swizzle_func<K_v, Element>(do_ptr + row_offset_dO);

        ElementAccumType *gLSE = softmax_lse_ptr + row_offset_lse;
        ElementAccumType *gdPsum = dsoftmax_sum + row_offset_dpsum;
        const bool full_k = (n_block + 1) * kBlockN_ <= binfo.actual_seqlen_k;

        const int warp_id_vec = threadIdx.x / 64;
        const int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);

        union_vec4_f16x2<Element> k_reg[(WARP_N_ * K) / (32 * 16)];
        union_vec4_f16x2<Element> v_reg[(WARP_N_ * K_v) / (32 * 16)];

        __builtin_amdgcn_sched_barrier(0);
        prefetch_to_vgpr_gfx936<K_v, kBlockN_, kBlockK_, WARP_N_, Element, ElementAccumType, Is_even_MN>(
            gV, V_lds, v_reg, warp_id, binfo.actual_seqlen_k - n_block * kBlockN_, seqlen_v_stride);
        // V and K reuse the same LDS scratch. Every wave must finish reading V
        // before any wave starts replacing that region with K.
        flash::wait_all_warp_arrived();
        prefetch_to_vgpr_gfx936<K, kBlockN_, kBlockK_, WARP_N_, Element, ElementAccumType, Is_even_MN>(
            gK, K_lds, k_reg, warp_id, binfo.actual_seqlen_k - n_block * kBlockN_, seqlen_k_stride);
        // Q/dO overwrite the K/V scratch region below.
        flash::wait_all_warp_arrived();
        __builtin_amdgcn_sched_barrier(0);

        const unsigned long long dropout_seed = Is_dropout && Use_pipeline ? bwd_dropout_seed_gfx936(params) : 0;
        const unsigned long long dropout_offset = Is_dropout && Use_pipeline ? bwd_dropout_offset_gfx936(params) : 0;
        if constexpr (Use_pipeline) {
            // Keep RNG operands and their compiler-tracked waits outside tile VMEM.
            if constexpr (Is_dropout) {
                asm volatile("" :: "v"(dropout_seed), "v"(dropout_offset) : "memory");
            }
            asm volatile("" ::: "memory");
            flash::wait_buffer_data_arrived<false>(0);
        }

        auto preload_q_do = [&](auto check_q) {
            constexpr bool CheckQ = decltype(check_q)::value;
            if constexpr (Is_preload_Q) {
                prefetch_to_lds_gfx936<K, kBlockM_, WARP_NUM, WARP_N_, Element, !CheckQ>(
                    gQ, Q_lds, warp_id, seqlen_q_stride, binfo.actual_seqlen_q - (m_block_max - 1) * kBlockM_);
            }
            if constexpr (Is_preload_dO) {
                prefetch_to_lds_gfx936<K_v, kBlockM_, WARP_NUM, WARP_N_, Element, !CheckQ>(
                    gdO, dO_lds, warp_id, seqlen_do_stride, binfo.actual_seqlen_q - (m_block_max - 1) * kBlockM_);
            }
        };

        if constexpr (Use_full_q_tiles) {
            if (m_block_max * kBlockM_ <= binfo.actual_seqlen_q) preload_q_do(std::false_type{});
            else preload_q_do(std::true_type{});
        } else {
            preload_q_do(std::bool_constant<!Is_even_M>{});
        }

        // acc_dv/acc_dk[tile][n*2+m].f32[j]: row m*16+(lane_id&15),
        // head_dim tile*32+j*8+(lane_id>>4)*2+n.
        union_vec4_fp32 acc_dv[(WARP_N_ / 32) * (K_v / 32)][4] = {0};
        union_vec4_fp32 acc_dk[(WARP_N_ / 32) * (K / 32)][4] = {0};

        auto compute_q_tile = [&](auto check_q, int m_block) {
            constexpr bool CheckQ = decltype(check_q)::value;
            // s_reg[0][m*2+n].f32[j] holds K row n*16+(lane_id&15)
            // and Q column (lane_id>>4)*8+m*4+j within this 32x32 tile.
            union_vec4_fp32 s_reg[(WARP_N_ / 32) * (kBlockM_ / 32)][4];

            if constexpr (Use_pipeline) {
                // Complete the current stage and all readers of the stage to reuse.
                flash::wait_buffer_data_arrived<false>(0);
                flash::wait_lds_data_arrived<true>();
                dO_lds = smem + stage * kStageElements;
                Q_lds = dO_lds + kBlockM_ * K_v;
            } else {
                gemm_tt_kq_gfx936<K, kBlockM_, kBlockK_, WARP_M_, WARP_N_, WARP_NUM, Element, ElementAccumType, Is_even_MN, true>(
                    k_reg, Q_lds, &s_reg[0][0], warp_id);
            }

            float lse[kBlockM_ / 4];
            if constexpr (!CheckQ && Use_full_q_tiles) {
                #pragma unroll
                for (int mi = 0; mi < kBlockM_ / 32; ++mi) {
                    const auto *lse_ptr = gLSE + mi * 32 + (lane_id >> 4) * 8;
                    load_lse_full_gfx936(lse_ptr, lse + mi * 8);
                }
            } else {
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                    #pragma unroll
                    for (int mi = 0; mi < kBlockM_ / 32; ++mi) {
                        #pragma unroll
                        for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                            const int lse_idx = mi * 32 + (lane_id >> 4) * 8 + min_tile_m * 4 + vec_idx;
                            lse[(mi * 2 + min_tile_m) * 4 + vec_idx] =
                                !CheckQ || lse_idx < binfo.actual_seqlen_q - m_block * kBlockM_
                                ? gLSE[lse_idx] : INFINITY;
                        }
                    }
                }
            }

            float dP_sum_reg[kBlockM_ / 4];
            auto load_dpsum = [&]() {
                // The dot kernel writes full 32-row tiles, including zero tail rows.
                // Each lane's eight Q columns are contiguous in both layouts.
                #pragma unroll
                for (int mi = 0; mi < kBlockM_ / 32; ++mi) {
                    const int dPsum_idx = mi * 32 + (lane_id >> 4) * 8;
                    __builtin_memcpy(dP_sum_reg + mi * 8, gdPsum + dPsum_idx, 8 * sizeof(float));
                }
            };

            if constexpr (Use_pipeline) {
                // Pin LSE loads before KQ; no next-stage VMEM exists yet.
                asm volatile("" ::: "memory");
                __builtin_amdgcn_sched_barrier(0);
                // QK GEMM: S^T = K Q^T.
                gemm_tt_kq_gfx936<K, kBlockM_, kBlockK_, WARP_M_, WARP_N_, WARP_NUM, Element, ElementAccumType, Is_even_MN, false>(
                    k_reg, Q_lds, &s_reg[0][0], warp_id);

                asm volatile("" ::: "memory");
                flash::wait_buffer_data_arrived<false>(0);
                // Inline waits alone do not update LLVM's VMEM dependency tracking.
                // Consume LSE operands here so it cannot defer their waits
                // until after next-stage global-to-LDS requests have been issued.
                #pragma unroll
                for (int idx = 0; idx < kBlockM_ / 4; ++idx) {
                    asm volatile("" :: "v"(lse[idx]) : "memory");
                }
                __builtin_amdgcn_sched_barrier(0);
            }

            auto prefetch_next = [&]() {
                *(uint64_t *)&gQ -= kBlockM_ * seqlen_q_stride * sizeof(Element);
                *(uint64_t *)&gdO -= kBlockM_ * seqlen_do_stride * sizeof(Element);
                Element *next_dO_lds = smem + ((stage + 1) % kStages) * kStageElements;
                Element *next_Q_lds = next_dO_lds + kBlockM_ * K_v;
                const int next_seqlen_q_limit = binfo.actual_seqlen_q - (m_block - 1) * kBlockM_;
                // After the first (possibly partial) tile, descending Q tiles are full.
                prefetch_to_lds_gfx936<K, kBlockM_, WARP_NUM, WARP_N_, Element, Is_even_M || Use_full_q_tiles>(
                    gQ, next_Q_lds, warp_id, seqlen_q_stride, next_seqlen_q_limit);
                prefetch_to_lds_gfx936<K_v, kBlockM_, WARP_NUM, WARP_N_, Element, Is_even_M || Use_full_q_tiles>(
                    gdO, next_dO_lds, warp_id, seqlen_do_stride, next_seqlen_q_limit);
            };
            if constexpr (kStages == 2) {
                if (m_block > m_block_min) prefetch_next();
            }

            // Q tail checks are peeled out of the full-tile loop. K validity
            // is a CTA invariant; causal/local position masks remain independent.
            {
                const int q_limit = CheckQ ? binfo.actual_seqlen_q - m_block * kBlockM_ : kBlockM_;
                const int k_limit = binfo.actual_seqlen_k - n_block * kBlockN_ - warp_id * WARP_N_;
                const int k_start = n_block * kBlockN_ + warp_id * WARP_N_;
                constexpr int pred = Is_local ? 3 : (Is_causal ? 2 : 0);
                #pragma unroll
                for (int mi = 0; mi < kBlockM_ / 32; ++mi) {
                    const int q_start = m_block * kBlockM_ + mi * 32;
                    if constexpr (Use_full_q_tiles) {
                        if (full_k) {
                            if constexpr (CheckQ || Is_causal || Is_local) {
                                apply_mask_bwd_gfx936<false, pred, CheckQ, false>(
                                    s_reg + mi, k_limit, q_limit - mi * 32,
                                    k_start - seqlen_k_minus_q - q_start,
                                    params.window_size_right, params.window_size_left);
                            }
                        } else {
                            apply_mask_bwd_gfx936<false, pred, CheckQ, true>(
                                s_reg + mi, k_limit, q_limit - mi * 32,
                                k_start - seqlen_k_minus_q - q_start,
                                params.window_size_right, params.window_size_left);
                        }
                    } else {
                        apply_mask_bwd_gfx936<Is_even_MN, pred>(
                            s_reg + mi, k_limit, q_limit - mi * 32,
                            k_start - seqlen_k_minus_q - q_start,
                            params.window_size_right, params.window_size_left);
                    }
                }
            }


            if constexpr (!Use_pipeline) load_dpsum();

            scale_apply_exp2_bwd</*Scale_max=*/false, kBlockM_, WARP_N_>(s_reg, lse, params.scale_softmax_log2);

            if constexpr (Is_dropout) {
                const unsigned long long offset = (Use_pipeline ? dropout_offset : bwd_dropout_offset_gfx936(params)) + ((bidb * params.h + bidh) << 6) + lane_id;
                apply_dropout_bwd_gfx936<Is_even_MN, kBlockM_, WARP_N_, union_vec4_fp32>(
                        s_reg,
                        binfo.actual_seqlen_q,
                        binfo.actual_seqlen_k,
                        m_block * kBlockM_,
                        n_block * kBlockN_ + warp_id * WARP_N_,
                        bidb * params.h + bidh,
                        Use_pipeline ? dropout_seed : bwd_dropout_seed_gfx936(params),
                        offset,
                        params.p_dropout_in_uint8_t);
            }

            union_vec4_f16x2<Element> p_reg[(WARP_N_ / 32) * (kBlockM_ / 32)][2];
            if constexpr (Is_dropout) {
                const int warp_m_id = warp_id / (kBlockN_ / WARP_N_);
                const int warp_n_id = warp_id & ((kBlockN_ / WARP_N_) - 1);
                convert_pk_type_dropout_dv_gfx936<kBlockM_, WARP_N_, Element, Is_even_MN>(
                        p_reg,
                        s_reg,
                        binfo.actual_seqlen_q,
                        binfo.actual_seqlen_k,
                        m_block * kBlockM_ + warp_m_id * WARP_M_,
                        n_block * kBlockN_ + warp_n_id * WARP_N_,
                        bidb * params.h + bidh,
                        Use_pipeline ? dropout_seed : bwd_dropout_seed_gfx936(params),
                        (Use_pipeline ? dropout_offset : bwd_dropout_offset_gfx936(params)) + ((bidb * params.h + bidh) << 6) + lane_id,
                        params.p_dropout_in_uint8_t,
                        params.rp_dropout);
            } else {
                convert_pk_type_gfx936<kBlockM_, WARP_N_, Element>(p_reg, s_reg);
            }

            if constexpr (!Use_pipeline) flash::wait_buffer_data_arrived<true>(0);

            {
                // dV += P^T dO, directly into dV[N, K_v].
                gpu_gemm_A_in_reg_gfx936<kBlockM_ / 32, WARP_N_ / 32, K_v / 32, Element, ElementAccumType>(
                    p_reg, dO_lds, acc_dv);
            }

            union_vec4_fp32 dp_reg[(WARP_N_ / 32) * (kBlockM_ / 32)][4];

            // dP GEMM: dP^T = V dO^T.
            // dO is already resident in LDS, so this call only needs per-tile
            // lgkmcnt waits for its ds_read_b128 instructions.
            gemm_tt_kq_gfx936<K_v, kBlockM_, kBlockK_, WARP_M_, WARP_N_, WARP_NUM, Element, ElementAccumType, Is_even_MN, false>(
                    v_reg, dO_lds, &dp_reg[0][0], warp_id);

            if constexpr (Use_pipeline) load_dpsum();

            union_vec4_fp32 dS_reg[(WARP_N_ / 32) * (kBlockM_ / 32)][4];
            // s_reg, dp_reg and dS_reg share the same 32x32 tile order.
            #pragma unroll
            for (int q_tile = 0; q_tile < kBlockM_ / 32; ++q_tile) {
                #pragma unroll
                for (int frag_idx = 0; frag_idx < 4; ++frag_idx) {
                    if constexpr (Is_dropout) {
                        #pragma unroll
                        for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                            dS_reg[q_tile][frag_idx].f32[vec_idx] =
                                pointwise_mult(
                                    s_reg[q_tile][frag_idx].f32[vec_idx],
                                    dp_reg[q_tile][frag_idx].f32[vec_idx],
                                    dP_sum_reg[q_tile * 8 + (frag_idx / 2) * 4 + vec_idx]);
                        }
                    } else {
                        const __float2 neg_one = {-1.0f, -1.0f};
                        #pragma unroll
                        for (int pair_idx = 0; pair_idx < 2; ++pair_idx) {
                            const int dPsum_idx = q_tile * 8 + (frag_idx / 2) * 4 + pair_idx * 2;
                            const __float2 dPsum = { dP_sum_reg[dPsum_idx], dP_sum_reg[dPsum_idx + 1] };
                            // Multiplying by -1 is exact; keep dp - d before multiplying by P.
                            const auto dp_minus_d = __builtin_hcu_pk_fma_f32(
                                dPsum, neg_one, dp_reg[q_tile][frag_idx].u64[pair_idx]);
                            dS_reg[q_tile][frag_idx].u64[pair_idx] = __builtin_hcu_pk_mul_f32(
                                s_reg[q_tile][frag_idx].u64[pair_idx], dp_minus_d);
                        }
                    }
                }
            }

            union_vec4_f16x2<Element> dS_reg_f16[(WARP_N_ / 32) * (kBlockM_ / 32)][2];
            convert_pk_type_gfx936<kBlockM_, WARP_N_, Element>(dS_reg_f16, dS_reg);
            // dK GEMM: dK += dS^T Q, directly into dK[N, K].
            gpu_gemm_A_in_reg_gfx936<kBlockM_ / 32, WARP_N_ / 32, K / 32, Element, ElementAccumType>(
                    dS_reg_f16, Q_lds, acc_dk);

            if (m_block > m_block_min) {
                if constexpr (kStages == 1) {
                    flash::wait_lds_data_arrived<true>();
                    prefetch_next();
                }
                gLSE -= kBlockM_;
                gdPsum -= kBlockM_;
                stage = (stage + 1) % kStages;
            }
        };

        if constexpr (Use_full_q_tiles) {
            int m_block = m_block_max - 1;
            if (m_block >= m_block_min && (m_block + 1) * kBlockM_ > binfo.actual_seqlen_q) {
                compute_q_tile(std::true_type{}, m_block);
                --m_block;
            }
            for (; m_block >= m_block_min; --m_block) {
                compute_q_tile(std::false_type{}, m_block);
            }
        } else {
            for (int m_block = m_block_max - 1; m_block >= m_block_min; --m_block) {
                compute_q_tile(std::bool_constant<!Is_even_M>{}, m_block);
            }
        }

        constexpr int kOutputTileCount = WARP_N_ / 16;
        const int store_lane_seq = lane_id & 15;
#if defined(__gfx938__)
        const int store_lane_head = (lane_id >> 4) * 8;
#else
        const int store_lane_head = ((lane_id >> 4) & 1) * 8 + (lane_id >> 5) * 4;
#endif

        dv_ptr = dv_ptr + binfo.k_offset1_write(params.dv_batch_stride, params.dv_row_stride, bidb) + binfo.k_offset2(params.dv_head_stride, bidh);
        auto gdV = tcp_cache_swizzle_func<K_v, Element>(dv_ptr);

        #pragma unroll
        for (int output_tile = 0; output_tile < kOutputTileCount; ++output_tile) {
            const int seq_base = n_block * kBlockN_ + warp_id * WARP_N_ + output_tile * 16;
            const int seq_idx = seq_base + store_lane_seq;
            int s_offset = seq_base * seqlen_dv_stride;
            #pragma unroll
            for (int dim_tile = 0; dim_tile < K_v / 32; ++dim_tile) {
#if defined(__gfx938__)
                const auto value = pack_grad_store_gfx938<Element, false>(
                    acc_dv[dim_tile], output_tile);
                int v_offset = store_lane_seq * seqlen_dv_stride
                    + dim_tile * 32 + store_lane_head;
                if (Is_even_store_N || seq_idx < binfo.actual_seqlen_k) {
                    inline_buffer_store_dwordx4<vec8_Element<Element>, 1>(
                            value.f16x8, v_offset, gdV, s_offset, 0);
                }
#else
                #pragma unroll
                for (int vec_pair = 0; vec_pair < 2; ++vec_pair) {
                    const auto value = pack_grad_store_gfx936<Element, false>(
                        acc_dv[dim_tile], output_tile, vec_pair, lane_id);
                    int v_offset = store_lane_seq * seqlen_dv_stride
                        + dim_tile * 32 + vec_pair * 16 + store_lane_head;

                    if (Is_even_store_N || seq_idx < binfo.actual_seqlen_k) {
                        inline_buffer_store_dwordx2_glc_slc<vec4_Element<Element>, 1>(
                                value.f16x4, v_offset, gdV, s_offset, 0);
                    }
                }
#endif
            }
        }

        dk_ptr = dk_ptr + binfo.k_offset1_write(params.dk_batch_stride, params.dk_row_stride, bidb) + binfo.k_offset2(params.dk_head_stride, bidh);
        auto gdK = tcp_cache_swizzle_func<K, Element>(dk_ptr);

        #pragma unroll
        for (int output_tile = 0; output_tile < kOutputTileCount; ++output_tile) {
            const int seq_base = n_block * kBlockN_ + warp_id * WARP_N_ + output_tile * 16;
            const int seq_idx = seq_base + store_lane_seq;
            int s_offset = seq_base * seqlen_dk_stride;
            #pragma unroll
            for (int dim_tile = 0; dim_tile < K / 32; ++dim_tile) {
#if defined(__gfx938__)
                const auto value = pack_grad_store_gfx938<Element, true>(
                    acc_dk[dim_tile], output_tile,
                    params.scale_softmax_rp_dropout);
                int v_offset = store_lane_seq * seqlen_dk_stride
                    + dim_tile * 32 + store_lane_head;
                if (Is_even_store_N || seq_idx < binfo.actual_seqlen_k) {
                    inline_buffer_store_dwordx4<vec8_Element<Element>, 1>(
                            value.f16x8, v_offset, gdK, s_offset, 0);
                }
#else
                #pragma unroll
                for (int vec_pair = 0; vec_pair < 2; ++vec_pair) {
                    const auto value = pack_grad_store_gfx936<Element, true>(
                        acc_dk[dim_tile], output_tile, vec_pair, lane_id,
                        params.scale_softmax_rp_dropout);
                    int v_offset = store_lane_seq * seqlen_dk_stride
                        + dim_tile * 32 + vec_pair * 16 + store_lane_head;

                    if (Is_even_store_N || seq_idx < binfo.actual_seqlen_k) {
                        inline_buffer_store_dwordx2_glc_slc<vec4_Element<Element>, 1>(
                                value.f16x4, v_offset, gdK, s_offset, 0);
                    }
                }
#endif
            }
        }
}
