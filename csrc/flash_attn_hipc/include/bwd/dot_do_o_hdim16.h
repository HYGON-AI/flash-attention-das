// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <block_info.h>
#include "utils.h"
#include "wait.h"

// Computes softmax_d = sum_d(dO * O) and writes the per-row value consumed by
// both dK/dV and dQ.  Unlike the 32-wide path, only the 16 physical columns
// participate in the reduction; there is no zero-padded second half.
template<bool Clear_dQaccum=true, bool Is_even_MN, class Element,
         class ElementAccumType, int kBlockM_, int kBlockN_, int WARP_M_,
         int WARP_N_, int kHeadDim_, int STAGES_, bool USE_BSHD_LAYOUT,
         typename Params>
inline __device__ void compute_dot_do_o_hdim16(
        const Params &params) {
    static_assert(kHeadDim_ == 16);
    static_assert(kBlockN_ <= kHeadDim_);
    static_assert(kBlockN_ % 16 == 0);
    static_assert(kHeadDim_ % kBlockN_ == 0);

    Element *do_ptr = static_cast<Element *>(params.do_ptr);
    Element *o_ptr = static_cast<Element *>(params.o_ptr);
    ElementAccumType *dsoftmax_sum = static_cast<ElementAccumType *>(params.dsoftmax_sum);

    const int m_block = blockIdx.x;
    const int bidb = blockIdx.z;
    const int bidh = blockIdx.y;
    const int tidx = threadIdx.x;
    const int lane_id = threadIdx.x & 63;
    int warp_id_vec = threadIdx.x / 64;
    int warp_id = 0;
    constexpr int core_matrix_size = 16 * 16;

    __shared__ Element do_lds[STAGES_ * (kBlockM_ / 32) * (kBlockN_ / 16) * (core_matrix_size * 2)];
    __shared__ Element o_lds[STAGES_ * (kBlockM_ / 32) * (kBlockN_ / 16) * (core_matrix_size * 2)];
    // stage_id * (WARP_M_NUM * WARP_M_ * kBlockN_) + warp_id * WARP_M_ * kBlockN_ + (min_tile_n * 2 + min_tile_m) * core_matrix_size;

    float dP_sum_cur[(kBlockM_ / 16)] = {0.0f};
    int stage_id = 0;

    const flash::BlockInfo</*Varlen=*/!Is_even_MN, false, USE_BSHD_LAYOUT> binfo(params, bidb);
    constexpr int kBlockM = kBlockM_;
    constexpr int kBlockN = kBlockN_;
    constexpr int kHeadDim = kHeadDim_;
    constexpr int WARP_M_NUM = kBlockM / WARP_M_;
    static_assert(kBlockM % WARP_M_ == 0);
    if (m_block * kBlockM >= binfo.actual_seqlen_q) return;

    const int seqlen_do_stride = params.do_row_stride;
    const int seqlen_o_stride = params.o_row_stride;
    const int row_offset_do = binfo.q_offset1(params.do_batch_stride, params.do_row_stride, bidb)
        + binfo.q_offset2(params.do_head_stride, bidh)
        + m_block * kBlockM * seqlen_do_stride;
    const int row_offset_o =
        binfo.q_offset1(params.o_batch_stride, params.o_row_stride, bidb)
        + binfo.q_offset2(params.o_head_stride, bidh)
        + m_block * kBlockM * seqlen_o_stride;
    const int row_offset_dpsum =
        (bidb * params.h + bidh) * params.seqlen_q_rounded
        + m_block * kBlockM;

    auto gdO = tcp_cache_swizzle_func<kHeadDim, Element>(do_ptr + row_offset_do);
    auto gO = tcp_cache_swizzle_func<kHeadDim, Element>(o_ptr + row_offset_o);
    ElementAccumType *dP_sum = dsoftmax_sum + row_offset_dpsum;
    const int seqlen_q_limit = binfo.actual_seqlen_q - m_block * kBlockM;

    warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);


    union_vec2_f16x2<Element> do_reg[(WARP_M_ * kBlockN_) / (16 * 16)];
    union_vec2_f16x2<Element> o_reg[(WARP_M_ * kBlockN_) / (16 * 16)];


    constexpr int kHeadTileCount = kHeadDim_ / kBlockN_;
    static_assert(kHeadTileCount >= 1);
    static_assert(STAGES_ >= 2 || kHeadTileCount == 1);

    // Prime stage 0.
    #pragma unroll
    for (int min_tile_n = 0; min_tile_n < kBlockN_ / 16; min_tile_n++){
        #pragma unroll
        for (int min_tile_m = 0; min_tile_m < WARP_M_ / 16; min_tile_m++){
            const int lds_offset = warp_id * WARP_M_ * kBlockN_ + (min_tile_n * (WARP_M_ / 16) + min_tile_m) * core_matrix_size;
            int seqlen_pos = warp_id * WARP_M_ + min_tile_m * 16 + (lane_id & 15);
            if constexpr (!Is_even_MN) {
                seqlen_pos = min(seqlen_pos, seqlen_q_limit - 1);
            }
            const int head_offset = min_tile_n * 16 + (lane_id >> 4) * 4;
            const int offset_v = seqlen_pos * seqlen_do_stride + head_offset;
            const int offset_o = seqlen_pos * seqlen_o_stride + head_offset;

            inline_buffer_load_dwordx2_lds<Element, 1>(do_lds, gdO, lds_offset, 0, offset_v);
            inline_buffer_load_dwordx2_lds<Element, 1>(o_lds, gO, lds_offset, 0, offset_o);
        }
    }
    flash::wait_buffer_data_arrived<false>(0);

    #pragma unroll
    for (int k_loop = 0; k_loop < kHeadTileCount; ++k_loop) {
        const int current_stage = stage_id;
        const bool has_next = k_loop + 1 < kHeadTileCount;
        const int next_stage = current_stage ^ 1;

        // The current stage was completed before entering this iteration.
        // Start loading the next stage immediately, then consume the current
        // stage while that global load is in flight.
        if (has_next) {
            #pragma unroll
            for (int min_tile_n = 0; min_tile_n < kBlockN_ / 16; min_tile_n++){
                #pragma unroll
                for (int min_tile_m = 0; min_tile_m < WARP_M_ / 16; min_tile_m++){
                    const int lds_offset = next_stage * (WARP_M_NUM * WARP_M_ * kBlockN_) + warp_id * WARP_M_ * kBlockN_ + (min_tile_n * (WARP_M_ / 16) + min_tile_m) * core_matrix_size;

                    int seqlen_pos = warp_id * WARP_M_ + min_tile_m * 16 + (lane_id & 15);
                    if constexpr (!Is_even_MN) {
                        seqlen_pos = min(seqlen_pos, seqlen_q_limit - 1);
                    }
                    const int offset_s = (k_loop + 1) * kBlockN_ + min_tile_n * 16;
                    const int head_offset = (lane_id >> 4) * 4;
                    const int offset_v = seqlen_pos * seqlen_do_stride + head_offset;
                    const int offset_o = seqlen_pos * seqlen_o_stride + head_offset;

                    inline_buffer_load_dwordx2_lds<Element, 1>(do_lds, gdO, lds_offset, offset_s, offset_v);
                    inline_buffer_load_dwordx2_lds<Element, 1>(o_lds, gO, lds_offset, offset_s, offset_o);
                }
            }
        }

        // Consume the current stage into VGPRs.
        #pragma unroll
        for (int min_tile_n = 0; min_tile_n < kBlockN_ / 16; min_tile_n++){
            #pragma unroll
            for (int min_tile_m = 0; min_tile_m < WARP_M_ / 16; min_tile_m++){
                const int tile_id = min_tile_n * (WARP_M_ / 16) + min_tile_m;
                const int lds_offset = current_stage * (WARP_M_NUM * WARP_M_ * kBlockN_) + warp_id * WARP_M_ * kBlockN_ + tile_id * core_matrix_size;
                const int lane_byte_offset = lane_id * 8;
                int do_lds_addr = reinterpret_cast<size_t>(do_lds) + lds_offset * 2 + lane_byte_offset;
                int o_lds_addr = reinterpret_cast<size_t>(o_lds) + lds_offset * 2 + lane_byte_offset;

                __builtin_amdgcn_sched_barrier(0);
                asm volatile("ds_read_b64 %0, %1\n"
                             : "=v"(do_reg[tile_id].f16x4)
                             : "v"(do_lds_addr)
                             :);
                __builtin_amdgcn_sched_barrier(0);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("ds_read_b64 %0, %1\n"
                             : "=v"(o_reg[tile_id].f16x4)
                             : "v"(o_lds_addr)
                             :);
                __builtin_amdgcn_sched_barrier(0);
            }
        }

        flash::wait_lds_data_arrived<false>();

        // Accumulate the current stage while the next stage is in flight.
        #pragma unroll
        for (int min_tile_n = 0; min_tile_n < kBlockN_ / 16; min_tile_n++){
            #pragma unroll
            for (int min_tile_m = 0; min_tile_m < WARP_M_ / 16; min_tile_m++){
                const int tile_id = min_tile_n * (WARP_M_ / 16) + min_tile_m;
                const int row = warp_id * WARP_M_ + min_tile_m * 16 + (lane_id & 15);
                if (Is_even_MN || row < seqlen_q_limit) {
                    #pragma unroll
                    for (int vec_id = 0; vec_id < 4; ++vec_id) {
                        dP_sum_cur[min_tile_m] += UpCast<Element, float, false>(do_reg[tile_id].f16[vec_id])
                                                * UpCast<Element, float, false>(o_reg[tile_id].f16[vec_id]);
                    }
                }
            }
        }

        if (has_next) {
            flash::wait_buffer_data_arrived<false>(0);
            stage_id = next_stage;
        }
    }

    #pragma unroll
    for (int min_tile_m = 0; min_tile_m < WARP_M_ / 16; ++min_tile_m) {
        flash::SumOp<float> sum_op;
        dP_sum_cur[min_tile_m] = flash::Allreduce<64>::run(dP_sum_cur[min_tile_m], sum_op) * params.p_dropout;
        const int row = warp_id * WARP_M_ + min_tile_m * 16 + (lane_id & 15);
        if ((lane_id >> 4) == 0 && (Is_even_MN || row < seqlen_q_limit)) {
            dP_sum[row] = dP_sum_cur[min_tile_m];
        }
    }

}
