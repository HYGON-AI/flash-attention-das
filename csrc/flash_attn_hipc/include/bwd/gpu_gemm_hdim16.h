// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "numeric_types.h"
#include "utils.h"
#include "wait.h"

// Native head-dim 16 transposed-B GEMM.
//
// A is resident in VGPRs and row-major B is already in LDS. The GEMM consumes
// B^T and returns C in [WARP_N, kBlockM] fragment order. Global->LDS traffic
// stays outside this specialization.
//
// Has_pending_B_buffer_load: true when the consumed B is the first of two
// cooperatively prefetched streams. The GEMM waits for one WARP_NUM-sized
// batch at a time while retaining the following stream.
template<int K, int kBlockM, int kBlockK, int WARP_M, int WARP_N, int WARP_NUM,
         typename Element, typename ElementAccum, bool Is_even_MN,
         bool Has_pending_B_buffer_load>
inline __device__ void gemm_tt_kq_hdim16(
        const union_vec2_f16x2<Element> k_reg[(WARP_N * K) / (64 * 4)],
        const Element *q_lds,
        union_vec4_fp32 s_reg[(WARP_N / 16) * (kBlockM / 16)],
        int warp_id) {
    static_assert(K == 16 && kBlockK == 16);
    static_assert(kBlockM % WARP_M == 0);
    static_assert(kBlockM / WARP_M == 1 ||
                  kBlockM / WARP_M == 2 ||
                  kBlockM / WARP_M == 4 ||
                  kBlockM / WARP_M == 8);
    static_assert(WARP_M % 16 == 0);
    static_assert(WARP_N % 16 == 0);
    static_assert(WARP_NUM > 0);
    static_assert((WARP_N * K) % (64 * 4) == 0);
    static_assert((WARP_M * kBlockK) % (64 * 4) == 0);

    constexpr int kQueryTileCount = kBlockM / WARP_M;
    constexpr int kNTileCount = WARP_N / 16; // 2
    constexpr int kMTileCount = WARP_M / 16; // 2
    constexpr int kQueryLdsTileElements = WARP_M * kBlockK;
    constexpr int kTotalQueryLoads = kBlockM / 16;
    constexpr int kLoadBatchCount = (kTotalQueryLoads + WARP_NUM - 1) / WARP_NUM;
    constexpr int kMaxLoadsPerProducer = (kTotalQueryLoads + WARP_NUM - 1) / WARP_NUM;
    constexpr int kMaxPendingLoads = kMaxLoadsPerProducer > 0 ? 2 * kMaxLoadsPerProducer - 1 : 0;
    static_assert((WARP_N * K) / (64 * 4) == kNTileCount);
    static_assert((WARP_M * kBlockK) / (64 * 4) == kMTileCount);
    static_assert(kMaxPendingLoads <= 8);

    union_vec2_f16x2<Element> q_reg_pipe[2];

    #pragma unroll
    for (int idx = 0; idx < kQueryTileCount * kNTileCount * kMTileCount; ++idx) {
        inline_vgpr4_init_zero(s_reg[idx]);
    }

    #pragma unroll
    for (int load_batch = 0;
            load_batch < kLoadBatchCount; ++load_batch) {
        if constexpr (Has_pending_B_buffer_load) {
            // The producer wave issues the consumed B stream followed by the
            // next B stream. Wait for one complete warp-sized batch while
            // retaining both later batches and the following stream.
            #pragma unroll
            for (int producer_wave = 0;
                    producer_wave < WARP_NUM; ++producer_wave) {
                if (load_batch * WARP_NUM + producer_wave < kTotalQueryLoads) {
                    const int loads_per_producer = (kTotalQueryLoads - 1 - producer_wave) / WARP_NUM + 1;
                    const int remaining_loads = loads_per_producer - 1 - load_batch + loads_per_producer;
                    if (warp_id == producer_wave) {
                        flash::wait_buffer_data_arrived<false>(remaining_loads);
                    }
                }
            }
            flash::wait_all_warp_arrived();
        }

        const int lane_id = (threadIdx.x & 63);
        const int lane_offset = ((lane_id >> 4) << 4) + (((lane_id >> 2) + (lane_id >> 4)) & 3) * 4 + (lane_id & 3);
        const int lane_byte_offset = lane_offset * 8;

        asm volatile("s_setprio 1");
        #pragma unroll
        for (int local_tile = 0; local_tile <= WARP_NUM; ++local_tile) {
            const int issue_idx = load_batch * WARP_NUM + local_tile;
            if (issue_idx < kTotalQueryLoads) {
                const int issue_n_loop = issue_idx / kMTileCount;
                const int issue_min_tile_m = issue_idx - issue_n_loop * kMTileCount;
                const int issue_q_lds_base = issue_n_loop * kQueryLdsTileElements;
                const int issue_lds_byte_addr = reinterpret_cast<size_t>(q_lds) + (issue_q_lds_base + issue_min_tile_m * 16 * kBlockK) * 2 + lane_byte_offset;
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("ds_read_b64 %0, %1\n"
                             : "=v"(q_reg_pipe[local_tile & 1].f16x4)
                             : "v"(issue_lds_byte_addr)
                             :);
                __builtin_amdgcn_sched_barrier(0);
            }

            if (local_tile > 0) {
                if (issue_idx < kTotalQueryLoads) {
                    flash::wait_lds_data_arrived<false>(1);
                } else {
                    flash::wait_lds_data_arrived<false>(0);
                }

                const int consume_idx = issue_idx - 1;
                if (consume_idx < kTotalQueryLoads) {
                    const int n_loop = consume_idx / kMTileCount;
                    const int min_tile_m = consume_idx - n_loop * kMTileCount;
                    const int s_reg_base = n_loop * kNTileCount * kMTileCount;
                    const int consume_stage = (local_tile - 1) & 1;
                    #pragma unroll
                    for (int min_tile_n = 0; min_tile_n < kNTileCount; ++min_tile_n) {
                        const int s_reg_idx = s_reg_base + min_tile_m * kNTileCount + min_tile_n;
                        __builtin_amdgcn_sched_barrier(0);
                        s_reg[s_reg_idx].f32 =
                            flash::mmac<Element, ElementAccum>(
                                k_reg[min_tile_n].f16x4,
                                q_reg_pipe[consume_stage].f16x4,
                                s_reg[s_reg_idx].f32);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
        }
        asm volatile("s_setprio 0");
        __builtin_amdgcn_sched_barrier(0);
    }

}

// NN-style C += A * B GEMM with the left matrix resident in VGPRs and the
// right matrix loaded from an already-populated 16-wide LDS tile.

// Is_N_Layout_A: true selects reduction-major A tiles; false selects
// output-major A tiles. Only the reduction-major layout is implemented.
// Is_N_Layout_B: true reads B normally; false reads B from its LDS transpose.
template<int ReductionTileCount, int OutputTileCount, int OutputDimTileCount, bool Is_N_Layout_A, bool Is_N_Layout_B,
         typename Element, typename ElementAccum>
inline __device__ void gpu_gemm_A_in_reg_hdim16(
        const union_vec2_f16x2<Element> *A_reg,
        const Element *B_lds,
        union_vec4_fp32 *C_reg) {
    static_assert(ReductionTileCount > 0);
    static_assert(OutputTileCount > 0);
    static_assert(OutputDimTileCount >= 1);
    static_assert(OutputDimTileCount == 1);

    constexpr int kLdsTileElements = 16 * 16;
    const int lane_id = threadIdx.x & 63;
    const int lane_id_and_15 = lane_id & 15;
    const int lane_id_shfr_4 = lane_id >> 4;
    union_vec2_f16x2<Element> B_reg_pipe[2][OutputDimTileCount][1];
    // Keep each asynchronous DS destination live across the wait so the
    // compiler cannot pack values or reuse these VGPRs before lgkmcnt retires.
    uint32_t B_raw_pipe[2][OutputDimTileCount][4];
    constexpr int kLdsReadsPerStage = OutputDimTileCount * (Is_N_Layout_B ? 4 : 1);
    // Issue tile k, then consume tile k-1 while tile k is in flight.
    #pragma unroll
    for (int step = 0; step <= ReductionTileCount; ++step) {


        if (step < ReductionTileCount) {
            const int load_stage = step & 1;

            #pragma unroll
            for(int tile_k = 0; tile_k < OutputDimTileCount; tile_k++){
                const int lds_offset_base = reinterpret_cast<uint64_t>(&B_lds[(tile_k * ReductionTileCount + step) * kLdsTileElements]);
                if constexpr(Is_N_Layout_B){
                    const int lds_offset_base1 = lds_offset_base + ((lane_id & 3) * 64 + (lane_id_and_15 >> 2) + ((lane_id_shfr_4) << 2) ) * 2;
                    #pragma unroll
                    for(int vec_idx = 0; vec_idx < 4; vec_idx++){
                        const int lds_offset = lds_offset_base1 + ((((lane_id & 3) + vec_idx) & 3) * 16) * 2;
                        __builtin_amdgcn_sched_barrier(0);
                        inline_ds_read_b16_no_wait_bytes(lds_offset, B_raw_pipe[load_stage][tile_k][vec_idx]);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
                else{
                    const int lds_offset = lds_offset_base + (((lane_id_shfr_4) << 4) + (((lane_id >> 2) + (lane_id_shfr_4)) & 3) * 4 + (lane_id & 3)) * 8;
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("ds_read_b64 %0, %1\n" : "=v"(B_reg_pipe[load_stage][tile_k][0].f16x4) : "v"(lds_offset) :);
                    __builtin_amdgcn_sched_barrier(0);
                }

            }
        }

        if (step > 0) {
            const int k_tile = step - 1;
            const int consume_stage = k_tile & 1;

            asm volatile("s_setprio 1");
            #pragma unroll
            for (int dim_tile = 0; dim_tile < OutputDimTileCount; ++dim_tile) {
                if constexpr (Is_N_Layout_B) {
                    if (step < ReductionTileCount) {
                        flash::wait_lds_data_arrived<false>(kLdsReadsPerStage);
                    } else {
                        flash::wait_lds_data_arrived<false>(0);
                    }
                    asm volatile("" : "+v"(B_raw_pipe[consume_stage][dim_tile][0]),
                                      "+v"(B_raw_pipe[consume_stage][dim_tile][1]),
                                      "+v"(B_raw_pipe[consume_stage][dim_tile][2]),
                                      "+v"(B_raw_pipe[consume_stage][dim_tile][3]));
                    B_reg_pipe[consume_stage][dim_tile][0].i32[0] = (B_raw_pipe[consume_stage][dim_tile][0] & 0xffffu) | (B_raw_pipe[consume_stage][dim_tile][1] << 16);
                    B_reg_pipe[consume_stage][dim_tile][0].i32[1] = (B_raw_pipe[consume_stage][dim_tile][2] & 0xffffu) | (B_raw_pipe[consume_stage][dim_tile][3] << 16);
                } else {
                    if (step < ReductionTileCount) {
                        flash::wait_lds_data_arrived<false>(kLdsReadsPerStage);
                    } else {
                        flash::wait_lds_data_arrived<false>(0);
                    }
                }
            }
            #pragma unroll
            for (int output_tile = 0; output_tile < OutputTileCount; ++output_tile) {
                int a_idx;
                if constexpr (Is_N_Layout_A) {
                    a_idx = k_tile * OutputTileCount + output_tile;
                } else {
                    static_assert( Is_N_Layout_A, "hdim16 A-in-reg GEMM requires reduction-major A tiles");
                }
                #pragma unroll
                for (int dim_tile = 0; dim_tile < OutputDimTileCount; ++dim_tile) {
                    const int c_idx = output_tile + dim_tile * OutputTileCount;
                    __builtin_amdgcn_sched_barrier(0);
                    C_reg[c_idx].f32 = flash::mmac<Element, ElementAccum>(
                            A_reg[a_idx].f16x4,
                            B_reg_pipe[consume_stage][dim_tile][0].f16x4,
                            C_reg[c_idx].f32);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
            asm volatile("s_setprio 0");
            __builtin_amdgcn_sched_barrier(0);
        }
    }
}

// Zero-fill epilogue for the head-dim-16 gradient stores.
//
// A sequence whose Q extent is zero (dK/dV) or whose K extent is zero (dQ) has
// an exactly-zero gradient, but those blocks return before the normal epilogue.
// The caller's gradient buffers are generally allocated uninitialised
// (at::empty / hipMalloc), so skipping the store would leak stale values --
// including NaN -- into the training step. This writes the zero tile owned by
// one wave.
//
// grad_base points at the [batch, head] base of the gradient tensor, row_base is
// the absolute (packed) row index of this wave's first row, row_limit is the
// packed extent of the same dimension, and row_count is the wave's row tile.
template<bool Is_even_store, typename Element>
inline __device__ void store_zero_grad_rows_hdim16(
        Element *grad_base,
        const int row_stride,
        const int row_base,
        const int row_count,
        const int row_limit,
        const int lane_id) {
    constexpr int kRowsPerTile = 16;
    const int store_lane_seq = lane_id & 15;
    const int store_lane_head = (lane_id >> 4) * 4;

    auto gGrad = tcp_cache_swizzle_func<16, Element>(grad_base);

    vec4_Element<Element> zero;
    #pragma unroll
    for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
        zero[vec_idx] = DownCast<float, Element, true>(0.0f);
    }

    #pragma unroll
    for (int tile = 0; tile < row_count / kRowsPerTile; ++tile) {
        const int seq_base = row_base + tile * kRowsPerTile;
        const int seq_idx = seq_base + store_lane_seq;
        int s_offset = seq_base * row_stride;
        int v_offset = store_lane_seq * row_stride + store_lane_head;

        if (Is_even_store || seq_idx < row_limit) {
            inline_buffer_store_dwordx2_glc_slc<vec4_Element<Element>, 1>(
                    zero, v_offset, gGrad, s_offset, 0);
        }
    }
}
