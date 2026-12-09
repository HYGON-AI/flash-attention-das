// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once
#include "qk_gemm_prefetch_v_headdim128.h"

#define USE_DS_OVERLAP_MMAC

namespace flash {


template<int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N, int STAGES,
         typename Element, typename ElementAccum, bool Is_even_MN, typename InputElement=Element>
__forceinline__ __device__ void  qk_gemm_prefetch_v(
        vec4_uint gQ,
        vec4_uint gK,
        vec4_uint gV,
        Element* q_lds,
        Element* k_lds,
        Element* v_lds,
        vec2_Element<Element> q_reg[(kHeadDim / kBlockK) * (WARP_M * kBlockK) / (32 * 32) * 2][4],
        vec4_Accum<ElementAccum> s_reg[(WARP_M / 32) * (kBlockN / 32)][4],
        int WARP_ID,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int max_seq_k_offset= - 1) {

    static_assert(kBlockK == 32 and "To simplify, only kBlockK = 32 is supported! otherwise, restore q_warp_buffer_load_k_id and so on");

    union_vec4_f16x2<Element> k_reg[STAGES * (WARP_N * kBlockK) / (32 * 32) * 2];

    constexpr int WARP_NUM        = kBlockM / WARP_M;
    constexpr int q_lds_load_num  = kBlockM * kBlockK / (4 * 32);
    constexpr int Q_LOAD_REQUESTS = q_lds_load_num / WARP_NUM;
    constexpr bool UseCompactLds = FwdInputPipeline<InputElement, Element>::kUseCompactLds;
    constexpr int k_lds_load_num  = WARP_N * kBlockK / (4 * 32);
    constexpr int K_LOAD_REQUESTS = UseCompactLds ? 1 : k_lds_load_num / WARP_NUM;
    constexpr int QK_LOOP_COUNT   = kHeadDim / kBlockK;

    int lane_id       = threadIdx.x & 63; // lane id, 0-63
    int laneid_shfl_4 = lane_id >> 4;
    int laneid_and_15 = lane_id & 15;
    int qk_lane_m_idx = (laneid_shfl_4 & 1) * 2 + (laneid_shfl_4 >> 1); // (0, 1, 2, 3) --> (0, 2, 1, 3)
    int qk_lane_head_dim_idx = laneid_and_15;
    int q_warp_m_id   = WARP_ID & ((kBlockM / WARP_M) - 1);
    int k_warp_n_id   = WARP_ID & (WARP_N / WARP_N - 1);
    int q_ds_read_offset = WARP_ID * (WARP_M / 32) * (32 * 17) + (lane_id & 1) * 16 + (laneid_and_15 >> 1) * 65 + (laneid_shfl_4 & 1) * 8 + (lane_id / 32);
    int k_ds_read_offset = k_warp_n_id * (WARP_N / 32) * (32 * 17) + (lane_id & 1) * 16 + (laneid_and_15 >> 1) * 65 + (laneid_shfl_4 & 1) * 8 + (lane_id / 32);

    int stage_id = 0;

    #pragma unroll
    for (int i = 0; i < (kBlockN / WARP_N) * (WARP_M / 32); ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            inline_vgpr4_init_zero(s_reg[i][j]);
        }
    }

    constexpr int K_LOOP_START = (STAGES == 2) ? 1: 0;
    if constexpr (STAGES == 2) stage_id ^= 1;
    for(int k_loop = K_LOOP_START; k_loop < QK_LOOP_COUNT; ++k_loop) {

        if constexpr (true) {
            int k_block_buffer_load_global_offset = k_loop * kBlockK;
            int k_lds_stage_offset = stage_id * (WARP_N / 32) * (kBlockK / 32) * (32 * 34);
            for(int load = 0, warp_loop = WARP_ID; load < K_LOAD_REQUESTS; warp_loop += WARP_NUM, ++load) {
                int padding = (warp_loop & 7) * 2; // padding size in shared memory per buffer load, to avoid bank conflict
                int k_warp_buffer_load_n_id = warp_loop & (WARP_N / 4 - 1);
                int k_warp_buffer_load_lds_offset = k_lds_stage_offset + (k_warp_buffer_load_n_id >> 3) * (32 * 34) + (k_warp_buffer_load_n_id & 7) * (4 * 32);
                int s_offset = k_block_buffer_load_global_offset / 2;
                int seqlen_pos = k_warp_buffer_load_n_id * 4 + qk_lane_m_idx;
                if constexpr (not Is_even_MN) {
                    seqlen_pos = min(seqlen_pos, max_seq_k_offset - 1);
                }
                int v_offset = seqlen_pos * seqlen_k_stride / 2 + qk_lane_head_dim_idx;
                int lds_offset = (k_warp_buffer_load_lds_offset + padding) / 2;
                if constexpr (UseCompactLds) {
                    mixed_prefill_buffer_load_32x32_raw_lds<WARP_NUM, true>(k_lds, gK, k_lds_stage_offset,
                                                                           k_block_buffer_load_global_offset, 0,
                                                                           seqlen_k_stride, max_seq_k_offset, WARP_ID);
                } else {
                    inline_buffer_load_dword_lds<Element, 2>(k_lds, gK, lds_offset, s_offset, v_offset);
                }
            }
        }

        // 在 wait 之前提前计算这部分偏移量
        if constexpr (STAGES == 2) stage_id ^= 1;

        int precompute_k_lds_offset[2 * 2];
        int k_lds_stage_offset = stage_id * (WARP_N / 32) * (kBlockK / 32) * (32 * 17);
        vec2_Element<Element> *k_lds_v2fp16 =  (vec2_Element<Element> *)(k_lds);
        for(int i = 0; i < 2; ++i) {
            for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                for(int head_dim_idx = 0; head_dim_idx < (kBlockK / 32); ++head_dim_idx) {
                    for(int j = 0; j < 2; ++j) {
                        precompute_k_lds_offset[i * 2 + j] = reinterpret_cast<size_t>(k_lds_v2fp16) + (k_lds_stage_offset + head_dim_idx * (WARP_N  * 17) + n_idx * (32 * 17) + j * 4 + i * 32 + k_ds_read_offset) * 4;
                    }
                }
            }
        }

        __builtin_amdgcn_sched_barrier(0);
        #ifdef USE_PINGPANG_BUFFER
            if constexpr (STAGES == 2) {
                buffer_load_lds_dwordx1_wait<K_LOAD_REQUESTS>();
            } else if constexpr (STAGES == 1) {
                buffer_load_lds_dwordx1_wait<0>();
            }
        #else
            buffer_load_lds_dwordx1_wait<0>();
        #endif
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (UseCompactLds) {
                const int raw_tile_offset = stage_id * (WARP_N / 32) * (kBlockK / 32) * (32 * 34);
                mixed_prefill_raw_lds_qk_issue<false>(k_lds, raw_tile_offset,
                                                     &k_reg[stage_id * (WARP_N * kBlockK) / (32 * 32) * 2]);
            }

        if constexpr (!UseCompactLds) {
            // lds -> vgpr use ds_read_m; right matrix
            #pragma unroll
            for(int i = 0; i < 2; ++i) {
                #pragma unroll
                for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                    #pragma unroll
                    for(int head_dim_idx = 0; head_dim_idx < (kBlockK / 32); ++head_dim_idx) {
                        #pragma unroll
                        for(int j = 0; j < 2; ++j) {
                            int lds_offset = precompute_k_lds_offset[i * 2 + j];
                            inline_ds_read2_b32_no_wait_bytes(lds_offset, k_reg[stage_id * (WARP_N * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_N / 32) + n_idx) * 2 + i].u64[j], 2);
                        }
                    }
                }
            }
        }
        #ifdef USE_DS_OVERLAP_MMAC
            asm volatile("s_waitcnt lgkmcnt(2)");
        #else
            asm volatile("s_waitcnt lgkmcnt(0)");
        #endif
        if constexpr (UseCompactLds) {
                mixed_prefill_raw_qk_cast_half<0>(&k_reg[stage_id * (WARP_N * kBlockK) / (32 * 32) * 2]);
            }
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_setprio 1");

        {
            int min_tile_n = 0;
            #pragma unroll
            for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                #pragma unroll
                for(int head_dim_idx = 0; head_dim_idx< (kBlockK / 32); ++head_dim_idx) {
                    #pragma unroll
                    for(int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                        #pragma unroll
                        for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                            #pragma unroll
                            for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                int k_loop_idx = (STAGES == 2) ? k_loop - 1: k_loop;
                                int q_tile_id  = k_loop_idx * (WARP_M * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_M / 32) + m_idx) * 2 + min_tile_m;
                                int k_tile_id  = stage_id * (WARP_N * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_N / 32) + n_idx) * 2 + min_tile_n;
                                s_reg[n_idx * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32 = mmac<Element, ElementAccum>(
                                    vec4_Element<Element>{q_reg[q_tile_id][2 * min_tile_k][0],
                                                        q_reg[q_tile_id][2 * min_tile_k][1],
                                                        q_reg[q_tile_id][2 * min_tile_k + 1][0],
                                                        q_reg[q_tile_id][2 * min_tile_k + 1][1]},
                                    vec4_Element<Element>{k_reg[k_tile_id].f16x2[2 * min_tile_k][0],
                                                        k_reg[k_tile_id].f16x2[2 * min_tile_k][1],
                                                        k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][0],
                                                        k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][1]},
                                    s_reg[n_idx * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32);
                            }
                        }
                    }
                }
            }
        }
        #ifdef USE_DS_OVERLAP_MMAC
            asm volatile("s_waitcnt lgkmcnt(0)");
        #endif
        if constexpr (UseCompactLds) {
            mixed_prefill_raw_qk_cast_half<1>(&k_reg[stage_id * (WARP_N * kBlockK) / (32 * 32) * 2]);
        }
        __builtin_amdgcn_sched_barrier(0);
        {
            int min_tile_n = 1;
            #pragma unroll
            for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                #pragma unroll
                for(int head_dim_idx = 0; head_dim_idx< (kBlockK / 32); ++head_dim_idx) {
                    #pragma unroll
                    for(int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                        #pragma unroll
                        for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                            #pragma unroll
                            for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                int k_loop_idx = (STAGES == 2) ? k_loop - 1: k_loop;
                                int q_tile_id  = k_loop_idx * (WARP_M * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_M / 32) + m_idx) * 2 + min_tile_m;
                                int k_tile_id  = stage_id * (WARP_N * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_N / 32) + n_idx) * 2 + min_tile_n;
                                s_reg[n_idx * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32 = mmac<Element, ElementAccum>(
                                    vec4_Element<Element>{q_reg[q_tile_id][2 * min_tile_k][0],
                                                        q_reg[q_tile_id][2 * min_tile_k][1],
                                                        q_reg[q_tile_id][2 * min_tile_k + 1][0],
                                                        q_reg[q_tile_id][2 * min_tile_k + 1][1]},
                                    vec4_Element<Element>{k_reg[k_tile_id].f16x2[2 * min_tile_k][0],
                                                        k_reg[k_tile_id].f16x2[2 * min_tile_k][1],
                                                        k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][0],
                                                        k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][1]},
                                    s_reg[n_idx * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32);
                            }
                        }
                    }
                }
            }
        }
        asm volatile("s_setprio 0");
        asm volatile("s_barrier ; sync before load in the coming round");
    }

    // 保留第 1 阶段最后一波数据实际的 stage_id
    int last_stage_id = stage_id ^ 1;


    // 先把第 2 阶段的 load 指令先发出去
    if constexpr (kBlockN >= (WARP_N * 2)) {
        // stage_id = 0;
        if constexpr (STAGES == 2) {
            int k_loop = 0;
            if constexpr (true) {
                int k_block_buffer_load_global_offset = k_loop * kBlockK;
                int k_lds_stage_offset = stage_id * (WARP_N / 32) * (kBlockK / 32) * (32 * 34);
                for(int load = 0, warp_loop = WARP_ID; load < K_LOAD_REQUESTS; warp_loop += WARP_NUM, ++load) {
                    int padding = (warp_loop & 7) * 2; // padding size in shared memory per buffer load, to avoid bank conflict
                    int k_warp_buffer_load_n_id = warp_loop & (WARP_N / 4 - 1);
                    int k_warp_buffer_load_lds_offset = k_lds_stage_offset + (k_warp_buffer_load_n_id >> 3) * (32 * 34) + (k_warp_buffer_load_n_id & 7) * (4 * 32);
                    int s_offset = k_block_buffer_load_global_offset / 2;
                    int seqlen_pos = k_warp_buffer_load_n_id * 4 + qk_lane_m_idx + WARP_N;
                    if constexpr (not Is_even_MN) {
                        seqlen_pos = min(seqlen_pos, max_seq_k_offset - 1);
                    }
                    int v_offset = seqlen_pos * seqlen_k_stride / 2 + qk_lane_head_dim_idx;
                    int lds_offset = (k_warp_buffer_load_lds_offset + padding) / 2;
                    if constexpr (UseCompactLds) {
                        mixed_prefill_buffer_load_32x32_raw_lds<WARP_NUM, true>(
                            k_lds, gK, k_lds_stage_offset, k_block_buffer_load_global_offset, WARP_N, seqlen_k_stride,
                            max_seq_k_offset, WARP_ID);
                    } else {
                        inline_buffer_load_dword_lds<Element, 2>(k_lds, gK, lds_offset, s_offset, v_offset);
                    }
                }
            }
        }
    }


    // 等待第 1 阶段最后一波数据返回做计算
    if constexpr (STAGES == 2) {
        // stage_id ^= 1;
        // 在 wait 之前提前计算好 lds load 的下标
        int precompute_k_lds_offset[2 * 2];
        if constexpr (true) {
            vec2_Element<Element> *k_lds_v2fp16 =  (vec2_Element<Element> *)(k_lds);
            int k_lds_stage_offset = last_stage_id * (WARP_N / 32) * (kBlockK / 32) * (32 * 17);
            for(int head_dim_idx = 0; head_dim_idx < (kBlockK / 32); ++head_dim_idx) {
                for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                    for(int i = 0; i < 2; ++i) {
                        for(int j = 0; j < 2; ++j) {
                            precompute_k_lds_offset[i * 2 + j] = reinterpret_cast<size_t>(k_lds_v2fp16) + (k_lds_stage_offset + head_dim_idx * (WARP_N  * 17) + n_idx * (32 * 17) + j * 4 + i * 32 + k_ds_read_offset) * 4;
                        }
                    }
                }
            }
        }
        // 等待最后一波数据的返回
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (kBlockN >= (WARP_N * 2)) {
            buffer_load_lds_dwordx1_wait<K_LOAD_REQUESTS>();
        } else {
            buffer_load_lds_dwordx1_wait<0>();
        }
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (UseCompactLds) {
            const int raw_tile_offset = last_stage_id * (WARP_N / 32) * (kBlockK / 32) * (32 * 34);
            mixed_prefill_raw_lds_qk_issue<false>(k_lds, raw_tile_offset,
                                                 &k_reg[last_stage_id * (WARP_N * kBlockK) / (32 * 32) * 2]);
        }
        if constexpr (!UseCompactLds) {
            // lds -> vgpr use ds_read_m; right matrix
            #pragma unroll
            for(int head_dim_idx = 0; head_dim_idx < (kBlockK / 32); ++head_dim_idx) {
                #pragma unroll
                for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                    for(int i = 0; i < 2; ++i) {
                        for(int j = 0; j < 2; ++j) {
                            int lds_offset = precompute_k_lds_offset[i * 2 + j];
                            inline_ds_read2_b32_no_wait_bytes(lds_offset, k_reg[last_stage_id * (WARP_N * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_N / 32) + n_idx) * 2 + i].u64[j], 2);
                        }
                    }
                }
            }
        }

        #ifdef USE_DS_OVERLAP_MMAC
            asm volatile("s_waitcnt lgkmcnt(2)");
        #else
            asm volatile("s_waitcnt lgkmcnt(0)");
        #endif
        if constexpr (UseCompactLds) {
            mixed_prefill_raw_qk_cast_half<0>(
                &k_reg[last_stage_id * (WARP_N * kBlockK) / (32 * 32) * 2]);
        }
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_setprio 1");

        {
            int min_tile_n = 0;
            #pragma unroll
            for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                #pragma unroll
                for(int head_dim_idx = 0; head_dim_idx< (kBlockK / 32); ++head_dim_idx) {
                    #pragma unroll
                    for(int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                        #pragma unroll
                        for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                            #pragma unroll
                            for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                int q_tile_id  = (QK_LOOP_COUNT - 1) * (WARP_M * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_M / 32) + m_idx) * 2 + min_tile_m;
                                int k_tile_id  = last_stage_id * (WARP_N * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_N / 32) + n_idx) * 2 + min_tile_n;
                                s_reg[n_idx * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32 = mmac<Element, ElementAccum>(
                                    vec4_Element<Element>{q_reg[q_tile_id][2 * min_tile_k][0],
                                                        q_reg[q_tile_id][2 * min_tile_k][1],
                                                        q_reg[q_tile_id][2 * min_tile_k + 1][0],
                                                        q_reg[q_tile_id][2 * min_tile_k + 1][1]},
                                    vec4_Element<Element>{k_reg[k_tile_id].f16x2[2 * min_tile_k][0],
                                                        k_reg[k_tile_id].f16x2[2 * min_tile_k][1],
                                                        k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][0],
                                                        k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][1]},
                                    s_reg[n_idx * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32);
                            }
                        }
                    }
                }
            }
        }
        #ifdef USE_DS_OVERLAP_MMAC
            asm volatile("s_waitcnt lgkmcnt(0)");
        #endif
        if constexpr (UseCompactLds) {
            mixed_prefill_raw_qk_cast_half<1>(
                &k_reg[last_stage_id * (WARP_N * kBlockK) / (32 * 32) * 2]);
        }
        __builtin_amdgcn_sched_barrier(0);
        {
            int min_tile_n = 1;
            #pragma unroll
            for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                #pragma unroll
                for(int head_dim_idx = 0; head_dim_idx< (kBlockK / 32); ++head_dim_idx) {
                    #pragma unroll
                    for(int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                        #pragma unroll
                        for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                            #pragma unroll
                            for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                int q_tile_id  = (QK_LOOP_COUNT - 1) * (WARP_M * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_M / 32) + m_idx) * 2 + min_tile_m;
                                int k_tile_id  = last_stage_id * (WARP_N * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_N / 32) + n_idx) * 2 + min_tile_n;
                                s_reg[n_idx * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32 = mmac<Element, ElementAccum>(
                                    vec4_Element<Element>{q_reg[q_tile_id][2 * min_tile_k][0],
                                                        q_reg[q_tile_id][2 * min_tile_k][1],
                                                        q_reg[q_tile_id][2 * min_tile_k + 1][0],
                                                        q_reg[q_tile_id][2 * min_tile_k + 1][1]},
                                    vec4_Element<Element>{k_reg[k_tile_id].f16x2[2 * min_tile_k][0],
                                                        k_reg[k_tile_id].f16x2[2 * min_tile_k][1],
                                                        k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][0],
                                                        k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][1]},
                                    s_reg[n_idx * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32);
                            }
                        }
                    }
                }
            }
        }
        asm volatile("s_setprio 0");
        asm volatile("s_barrier ; sync before load in the coming round");
    }


    // 第 2 阶段主循环
    if constexpr (kBlockN >= (WARP_N * 2)) {

        if constexpr (STAGES == 2) stage_id ^= 1;
        constexpr int K_LOOP_START = (STAGES == 2) ? 1: 0;
        for(int k_loop = K_LOOP_START; k_loop<QK_LOOP_COUNT; ++k_loop) {

            if constexpr (true) {
                int k_block_buffer_load_global_offset = k_loop * kBlockK;
                int k_lds_stage_offset = stage_id * (WARP_N / 32) * (kBlockK / 32) * (32 * 34);
                for(int load = 0, warp_loop = WARP_ID; load < K_LOAD_REQUESTS; warp_loop += WARP_NUM, ++load) {
                    int padding = (warp_loop & 7) * 2; // padding size in shared memory per buffer load, to avoid bank conflict
                    int k_warp_buffer_load_n_id = warp_loop & (WARP_N / 4 - 1);
                    int k_warp_buffer_load_lds_offset = k_lds_stage_offset + (k_warp_buffer_load_n_id >> 3) * (32 * 34) + (k_warp_buffer_load_n_id & 7) * (4 * 32);
                    int s_offset = k_block_buffer_load_global_offset / 2;
                    int seqlen_pos = k_warp_buffer_load_n_id * 4 + qk_lane_m_idx + WARP_N;
                    if constexpr (not Is_even_MN) {
                        seqlen_pos = min(seqlen_pos, max_seq_k_offset - 1);
                    }
                    int v_offset = seqlen_pos * seqlen_k_stride / 2 + qk_lane_head_dim_idx;
                    int lds_offset = (k_warp_buffer_load_lds_offset + padding) / 2;
                    if constexpr (UseCompactLds) {
                        mixed_prefill_buffer_load_32x32_raw_lds<WARP_NUM, true>(
                            k_lds, gK, k_lds_stage_offset, k_block_buffer_load_global_offset, WARP_N, seqlen_k_stride,
                            max_seq_k_offset, WARP_ID);
                    } else {
                        inline_buffer_load_dword_lds<Element, 2>(k_lds, gK, lds_offset, s_offset, v_offset);
                    }
                }
            }

            if constexpr (STAGES == 2) stage_id ^= 1;

            int precompute_k_lds_offset[2 * 2];
            int k_lds_stage_offset = stage_id * (WARP_N / 32) * (kBlockK / 32) * (32 * 17);
            vec2_Element<Element> *k_lds_v2fp16 =  (vec2_Element<Element> *)(k_lds);
            for(int i = 0; i < 2; ++i) {
                for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                    for(int head_dim_idx = 0; head_dim_idx < (kBlockK / 32); ++head_dim_idx) {
                        for(int j = 0; j < 2; ++j) {
                            precompute_k_lds_offset[i * 2 + j] = reinterpret_cast<size_t>(k_lds_v2fp16) + (k_lds_stage_offset + head_dim_idx * (WARP_N  * 17) + n_idx * (32 * 17) + j * 4 + i * 32 + k_ds_read_offset) * 4;
                        }
                    }
                }
            }

            __builtin_amdgcn_sched_barrier(0);
            #ifdef USE_PINGPANG_BUFFER
                if constexpr (STAGES == 2) {
                    buffer_load_lds_dwordx1_wait<K_LOAD_REQUESTS>();
                } else if constexpr (STAGES == 1) {
                    buffer_load_lds_dwordx1_wait<0>();
                }
            #else
                buffer_load_lds_dwordx1_wait<0>();
            #endif
            __builtin_amdgcn_sched_barrier(0);
            if constexpr (UseCompactLds) {
                    const int raw_tile_offset = stage_id * (WARP_N / 32) * (kBlockK / 32) * (32 * 34);
                    mixed_prefill_raw_lds_qk_issue<false>(k_lds, raw_tile_offset,
                                                         &k_reg[stage_id * (WARP_N * kBlockK) / (32 * 32) * 2]);
                }

            if constexpr (!UseCompactLds) {
                #pragma unroll
                for(int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                        #pragma unroll
                        for(int head_dim_idx = 0; head_dim_idx < (kBlockK / 32); ++head_dim_idx) {
                            #pragma unroll
                            for(int j = 0; j < 2; ++j) {
                                int lds_offset = precompute_k_lds_offset[i * 2 + j];
                                inline_ds_read2_b32_no_wait_bytes(lds_offset, k_reg[stage_id * (WARP_N * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_N / 32) + n_idx) * 2 + i].u64[j], 2);
                            }
                        }
                    }
                }
            }
            #ifdef USE_DS_OVERLAP_MMAC
                asm volatile("s_waitcnt lgkmcnt(2)");
            #else
                asm volatile("s_waitcnt lgkmcnt(0)");
            #endif
            if constexpr (UseCompactLds) {
                mixed_prefill_raw_qk_cast_half<0>(
                    &k_reg[stage_id * (WARP_N * kBlockK) / (32 * 32) * 2]);
            }
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_setprio 1");

            {
                int min_tile_n = 0;
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int head_dim_idx = 0; head_dim_idx< (kBlockK / 32); ++head_dim_idx) {
                        #pragma unroll
                        for(int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                            #pragma unroll
                            for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                #pragma unroll
                                for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                    int k_loop_idx = (STAGES == 2) ? k_loop - 1: k_loop;
                                    int q_tile_id  = k_loop_idx * (WARP_M * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_M / 32) + m_idx) * 2 + min_tile_m;
                                    int k_tile_id  = stage_id * (WARP_N * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_N / 32) + n_idx) * 2 + min_tile_n;
                                    s_reg[(/*n_loop*/1 * (WARP_N / 32) + n_idx) * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32 = mmac<Element, ElementAccum>(
                                        vec4_Element<Element>{q_reg[q_tile_id][2 * min_tile_k][0],
                                                            q_reg[q_tile_id][2 * min_tile_k][1],
                                                            q_reg[q_tile_id][2 * min_tile_k + 1][0],
                                                            q_reg[q_tile_id][2 * min_tile_k + 1][1]},
                                        vec4_Element<Element>{k_reg[k_tile_id].f16x2[2 * min_tile_k][0],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k][1],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][0],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][1]},
                                        s_reg[(/*n_loop*/1 * (WARP_N / 32) + n_idx) * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
            }
            #ifdef USE_DS_OVERLAP_MMAC
                asm volatile("s_waitcnt lgkmcnt(0)");
            #endif
            if constexpr (UseCompactLds) {
                mixed_prefill_raw_qk_cast_half<1>(
                    &k_reg[stage_id * (WARP_N * kBlockK) / (32 * 32) * 2]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                int min_tile_n = 1;
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int head_dim_idx = 0; head_dim_idx< (kBlockK / 32); ++head_dim_idx) {
                        #pragma unroll
                        for(int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                            #pragma unroll
                            for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                #pragma unroll
                                for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                    int k_loop_idx = (STAGES == 2) ? k_loop - 1: k_loop;
                                    int q_tile_id  = k_loop_idx * (WARP_M * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_M / 32) + m_idx) * 2 + min_tile_m;
                                    int k_tile_id  = stage_id * (WARP_N * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_N / 32) + n_idx) * 2 + min_tile_n;
                                    s_reg[(/*n_loop*/1 * (WARP_N / 32) + n_idx) * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32 = mmac<Element, ElementAccum>(
                                        vec4_Element<Element>{q_reg[q_tile_id][2 * min_tile_k][0],
                                                            q_reg[q_tile_id][2 * min_tile_k][1],
                                                            q_reg[q_tile_id][2 * min_tile_k + 1][0],
                                                            q_reg[q_tile_id][2 * min_tile_k + 1][1]},
                                        vec4_Element<Element>{k_reg[k_tile_id].f16x2[2 * min_tile_k][0],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k][1],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][0],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][1]},
                                        s_reg[(/*n_loop*/1 * (WARP_N / 32) + n_idx) * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
            }
            asm volatile("s_setprio 0");
            asm volatile("s_barrier ; sync before load in the coming round");
        }
    }

    // 保留第 2 阶段最后一波数据实际的 stage_id
    last_stage_id = stage_id ^ 1;


    // 先把第 3 阶段的 load 指令先发出去
    if constexpr (kBlockN >= (WARP_N * 3)) {
        // stage_id = 0;
        if constexpr (STAGES == 2) {
            int k_loop = 0;

            if constexpr (true) {
                int k_block_buffer_load_global_offset = k_loop * kBlockK;
                int k_lds_stage_offset = stage_id * (WARP_N / 32) * (kBlockK / 32) * (32 * 34);
                for(int load = 0, warp_loop = WARP_ID; load < K_LOAD_REQUESTS; warp_loop += WARP_NUM, ++load) {
                    int padding = (warp_loop & 7) * 2; // padding size in shared memory per buffer load, to avoid bank conflict
                    int k_warp_buffer_load_n_id = warp_loop & (WARP_N / 4 - 1);
                    int k_warp_buffer_load_lds_offset = k_lds_stage_offset + (k_warp_buffer_load_n_id >> 3) * (32 * 34) + (k_warp_buffer_load_n_id & 7) * (4 * 32);
                    int s_offset = k_block_buffer_load_global_offset / 2;
                    int seqlen_pos = k_warp_buffer_load_n_id * 4 + qk_lane_m_idx + 2 * WARP_N;
                    if constexpr (not Is_even_MN) {
                        seqlen_pos = min(seqlen_pos, max_seq_k_offset - 1);
                    }
                    int v_offset = seqlen_pos * seqlen_k_stride / 2 + qk_lane_head_dim_idx;
                    int lds_offset = (k_warp_buffer_load_lds_offset + padding) / 2;
                    if constexpr (UseCompactLds) {
                        mixed_prefill_buffer_load_32x32_raw_lds<WARP_NUM, true>(
                            k_lds, gK, k_lds_stage_offset, k_block_buffer_load_global_offset, 2 * WARP_N,
                            seqlen_k_stride, max_seq_k_offset, WARP_ID);
                    } else {
                        inline_buffer_load_dword_lds<Element, 2>(k_lds, gK, lds_offset, s_offset, v_offset);
                    }
                    }
            }
        }
    }

    // 等待第 2 阶段最后一波数据返回做计算
    if constexpr (kBlockN >= (WARP_N * 2)) {
        if constexpr (STAGES == 2) {
            // stage_id ^= 1;
            // 在 wait 之前提前计算好 lds load 的下标
            int precompute_k_lds_offset[2 * 2];
            if constexpr (true) {
                vec2_Element<Element> *k_lds_v2fp16 =  (vec2_Element<Element> *)(k_lds);
                int k_lds_stage_offset = last_stage_id * (WARP_N / 32) * (kBlockK / 32) * (32 * 17);
                for(int head_dim_idx = 0; head_dim_idx < (kBlockK / 32); ++head_dim_idx) {
                    for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                        for(int i = 0; i < 2; ++i) {
                            for(int j = 0; j < 2; ++j) {
                                precompute_k_lds_offset[i * 2 + j] = reinterpret_cast<size_t>(k_lds_v2fp16) + (k_lds_stage_offset + head_dim_idx * (WARP_N  * 17) + n_idx * (32 * 17) + j * 4 + i * 32 + k_ds_read_offset) * 4;
                            }
                        }
                    }
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            // buffer_load_lds_dwordx1_wait<V_LOAD_REQUESTS>(); // when use prefetch V
            if constexpr (kBlockN >= (WARP_N * 3)) {
                buffer_load_lds_dwordx1_wait<K_LOAD_REQUESTS>();
            } else {
                buffer_load_lds_dwordx1_wait<0>();
            }
            __builtin_amdgcn_sched_barrier(0);
            if constexpr (UseCompactLds) {
                const int raw_tile_offset = last_stage_id * (WARP_N / 32) * (kBlockK / 32) * (32 * 34);
                mixed_prefill_raw_lds_qk_issue<false>(k_lds, raw_tile_offset,
                                                     &k_reg[last_stage_id * (WARP_N * kBlockK) / (32 * 32) * 2]);
            }

            if constexpr (!UseCompactLds) {
                // lds -> vgpr use ds_read_m; right matrix
                #pragma unroll
                for(int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                        for(int head_dim_idx = 0; head_dim_idx < (kBlockK / 32); ++head_dim_idx) {
                            for(int j = 0; j < 2; ++j) {
                                int lds_offset = precompute_k_lds_offset[i * 2 + j];
                                inline_ds_read2_b32_no_wait_bytes(lds_offset, k_reg[last_stage_id * (WARP_N * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_N / 32) + n_idx) * 2 + i].u64[j], 2);
                            }
                        }
                    }
                }
            }

            #ifdef USE_DS_OVERLAP_MMAC
                asm volatile("s_waitcnt lgkmcnt(2)");
            #else
                asm volatile("s_waitcnt lgkmcnt(0)");
            #endif
            if constexpr (UseCompactLds) {
                mixed_prefill_raw_qk_cast_half<0>(
                    &k_reg[last_stage_id * (WARP_N * kBlockK) / (32 * 32) * 2]);
            }
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_setprio 1");

            {
                int min_tile_n = 0;
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int head_dim_idx = 0; head_dim_idx< (kBlockK / 32); ++head_dim_idx) {
                        #pragma unroll
                        for(int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                            #pragma unroll
                            for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                #pragma unroll
                                for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                    int q_tile_id  = (QK_LOOP_COUNT - 1) * (WARP_M * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_M / 32) + m_idx) * 2 + min_tile_m;
                                    int k_tile_id  = last_stage_id * (WARP_N * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_N / 32) + n_idx) * 2 + min_tile_n;
                                    s_reg[(/*n_loop*/1 * (WARP_N / 32) + n_idx) * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32 = mmac<Element, ElementAccum>(
                                        vec4_Element<Element>{q_reg[q_tile_id][2 * min_tile_k][0],
                                                            q_reg[q_tile_id][2 * min_tile_k][1],
                                                            q_reg[q_tile_id][2 * min_tile_k + 1][0],
                                                            q_reg[q_tile_id][2 * min_tile_k + 1][1]},
                                        vec4_Element<Element>{k_reg[k_tile_id].f16x2[2 * min_tile_k][0],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k][1],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][0],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][1]},
                                        s_reg[(/*n_loop*/1 * (WARP_N / 32) + n_idx) * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
            }
            #ifdef USE_DS_OVERLAP_MMAC
                asm volatile("s_waitcnt lgkmcnt(0)");
            #endif
            if constexpr (UseCompactLds) {
                mixed_prefill_raw_qk_cast_half<1>(
                    &k_reg[last_stage_id * (WARP_N * kBlockK) / (32 * 32) * 2]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                int min_tile_n = 1;
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int head_dim_idx = 0; head_dim_idx< (kBlockK / 32); ++head_dim_idx) {
                        #pragma unroll
                        for(int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                            #pragma unroll
                            for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                #pragma unroll
                                for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                    int q_tile_id  = (QK_LOOP_COUNT - 1) * (WARP_M * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_M / 32) + m_idx) * 2 + min_tile_m;
                                    int k_tile_id  = last_stage_id * (WARP_N * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_N / 32) + n_idx) * 2 + min_tile_n;
                                    s_reg[(/*n_loop*/1 * (WARP_N / 32) + n_idx) * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32 = mmac<Element, ElementAccum>(
                                        vec4_Element<Element>{q_reg[q_tile_id][2 * min_tile_k][0],
                                                            q_reg[q_tile_id][2 * min_tile_k][1],
                                                            q_reg[q_tile_id][2 * min_tile_k + 1][0],
                                                            q_reg[q_tile_id][2 * min_tile_k + 1][1]},
                                        vec4_Element<Element>{k_reg[k_tile_id].f16x2[2 * min_tile_k][0],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k][1],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][0],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][1]},
                                        s_reg[(/*n_loop*/1 * (WARP_N / 32) + n_idx) * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
            }
            asm volatile("s_setprio 0");
            asm volatile("s_barrier ; sync before load in the coming round");
        }
    }


    // 第 3 阶段主循环
    if constexpr (kBlockN >= (WARP_N * 3)) {
        if constexpr (STAGES == 2) stage_id ^= 1;
        constexpr int K_LOOP_START = (STAGES == 2) ? 1: 0;
        for(int k_loop = K_LOOP_START; k_loop<QK_LOOP_COUNT; ++k_loop) {

            if constexpr (true) {
                int k_block_buffer_load_global_offset = k_loop * kBlockK;
                int k_lds_stage_offset = stage_id * (WARP_N / 32) * (kBlockK / 32) * (32 * 34);
                for(int load = 0, warp_loop = WARP_ID; load < K_LOAD_REQUESTS; warp_loop += WARP_NUM, ++load) {
                    int padding = (warp_loop & 7) * 2; // padding size in shared memory per buffer load, to avoid bank conflict
                    int k_warp_buffer_load_n_id = warp_loop & (WARP_N / 4 - 1);
                    int k_warp_buffer_load_lds_offset = k_lds_stage_offset + (k_warp_buffer_load_n_id >> 3) * (32 * 34) + (k_warp_buffer_load_n_id & 7) * (4 * 32);
                    int s_offset = k_block_buffer_load_global_offset / 2;
                    int seqlen_pos = k_warp_buffer_load_n_id * 4 + qk_lane_m_idx + 2 * WARP_N;
                    if constexpr (not Is_even_MN) {
                        seqlen_pos = min(seqlen_pos, max_seq_k_offset - 1);
                    }
                    int v_offset = seqlen_pos * seqlen_k_stride / 2 + qk_lane_head_dim_idx;
                    int lds_offset = (k_warp_buffer_load_lds_offset + padding) / 2;
                    if constexpr (UseCompactLds) {
                        mixed_prefill_buffer_load_32x32_raw_lds<WARP_NUM, true>(
                            k_lds, gK, k_lds_stage_offset, k_block_buffer_load_global_offset, 2 * WARP_N,
                            seqlen_k_stride, max_seq_k_offset, WARP_ID);
                    } else {
                        inline_buffer_load_dword_lds<Element, 2>(k_lds, gK, lds_offset, s_offset, v_offset);
                    }
                }
            }


            if constexpr (STAGES == 2) stage_id ^= 1;

            int precompute_k_lds_offset[2 * 2];
            int k_lds_stage_offset = stage_id * (WARP_N / 32) * (kBlockK / 32) * (32 * 17);
            vec2_Element<Element> *k_lds_v2fp16 =  (vec2_Element<Element> *)(k_lds);
            for(int i = 0; i < 2; ++i) {
                for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                    for(int head_dim_idx = 0; head_dim_idx < (kBlockK / 32); ++head_dim_idx) {
                        for(int j = 0; j < 2; ++j) {
                            precompute_k_lds_offset[i * 2 + j] = reinterpret_cast<size_t>(k_lds_v2fp16) + (k_lds_stage_offset + head_dim_idx * (WARP_N  * 17) + n_idx * (32 * 17) + j * 4 + i * 32 + k_ds_read_offset) * 4;
                        }
                    }
                }
            }

            __builtin_amdgcn_sched_barrier(0);
            #ifdef USE_PINGPANG_BUFFER
                if constexpr (STAGES == 2) {
                    buffer_load_lds_dwordx1_wait<K_LOAD_REQUESTS>();
                } else if constexpr (STAGES == 1) {
                    buffer_load_lds_dwordx1_wait<0>();
                }
            #else
                buffer_load_lds_dwordx1_wait<0>();
            #endif
            __builtin_amdgcn_sched_barrier(0);
            if constexpr (UseCompactLds) {
                    const int raw_tile_offset = stage_id * (WARP_N / 32) * (kBlockK / 32) * (32 * 34);
                    mixed_prefill_raw_lds_qk_issue<false>(k_lds, raw_tile_offset,
                                                         &k_reg[stage_id * (WARP_N * kBlockK) / (32 * 32) * 2]);
                }

            if constexpr (!UseCompactLds) {
                // lds -> vgpr use ds_read_m; right matrix
                #pragma unroll
                for(int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                        #pragma unroll
                        for(int head_dim_idx = 0; head_dim_idx < (kBlockK / 32); ++head_dim_idx) {
                            #pragma unroll
                            for(int j = 0; j < 2; ++j) {
                                int lds_offset = precompute_k_lds_offset[i * 2 + j];
                                inline_ds_read2_b32_no_wait_bytes(lds_offset, k_reg[stage_id * (WARP_N * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_N / 32) + n_idx) * 2 + i].u64[j], 2);
                            }
                        }
                    }
                }
            }
            #ifdef USE_DS_OVERLAP_MMAC
                asm volatile("s_waitcnt lgkmcnt(2)");
            #else
                asm volatile("s_waitcnt lgkmcnt(0)");
            #endif
            if constexpr (UseCompactLds) {
                    mixed_prefill_raw_qk_cast_half<0>(&k_reg[stage_id * (WARP_N * kBlockK) / (32 * 32) * 2]);
                }
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_setprio 1");

            {
                int min_tile_n = 0;
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int head_dim_idx = 0; head_dim_idx< (kBlockK / 32); ++head_dim_idx) {
                        #pragma unroll
                        for(int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                            #pragma unroll
                            for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                #pragma unroll
                                for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                    int k_loop_idx = (STAGES == 2) ? k_loop - 1: k_loop;
                                    int q_tile_id  = k_loop_idx * (WARP_M * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_M / 32) + m_idx) * 2 + min_tile_m;
                                    int k_tile_id  = stage_id * (WARP_N * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_N / 32) + n_idx) * 2 + min_tile_n;
                                    s_reg[(/*n_loop*/2 * (WARP_N / 32) + n_idx) * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32 = mmac<Element, ElementAccum>(
                                        vec4_Element<Element>{q_reg[q_tile_id][2 * min_tile_k][0],
                                                            q_reg[q_tile_id][2 * min_tile_k][1],
                                                            q_reg[q_tile_id][2 * min_tile_k + 1][0],
                                                            q_reg[q_tile_id][2 * min_tile_k + 1][1]},
                                        vec4_Element<Element>{k_reg[k_tile_id].f16x2[2 * min_tile_k][0],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k][1],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][0],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][1]},
                                        s_reg[(/*n_loop*/2 * (WARP_N / 32) + n_idx) * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
            }
            #ifdef USE_DS_OVERLAP_MMAC
                asm volatile("s_waitcnt lgkmcnt(0)");
            #endif
            if constexpr (UseCompactLds) {
                mixed_prefill_raw_qk_cast_half<1>(
                    &k_reg[stage_id * (WARP_N * kBlockK) / (32 * 32) * 2]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                int min_tile_n = 1;
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int head_dim_idx = 0; head_dim_idx< (kBlockK / 32); ++head_dim_idx) {
                        #pragma unroll
                        for(int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                            #pragma unroll
                            for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                #pragma unroll
                                for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                    int k_loop_idx = (STAGES == 2) ? k_loop - 1: k_loop;
                                    int q_tile_id  = k_loop_idx * (WARP_M * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_M / 32) + m_idx) * 2 + min_tile_m;
                                    int k_tile_id  = stage_id * (WARP_N * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_N / 32) + n_idx) * 2 + min_tile_n;
                                    s_reg[(/*n_loop*/2 * (WARP_N / 32) + n_idx) * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32 = mmac<Element, ElementAccum>(
                                        vec4_Element<Element>{q_reg[q_tile_id][2 * min_tile_k][0],
                                                            q_reg[q_tile_id][2 * min_tile_k][1],
                                                            q_reg[q_tile_id][2 * min_tile_k + 1][0],
                                                            q_reg[q_tile_id][2 * min_tile_k + 1][1]},
                                        vec4_Element<Element>{k_reg[k_tile_id].f16x2[2 * min_tile_k][0],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k][1],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][0],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][1]},
                                        s_reg[(/*n_loop*/2 * (WARP_N / 32) + n_idx) * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
            }
            asm volatile("s_setprio 0");
            asm volatile("s_barrier ; sync before load in the coming round");
        }
    }


    // 保留第 3 阶段最后一波数据实际的 stage_id
    last_stage_id = stage_id ^ 1;


    // 先把第 4 阶段的 load 指令先发出去
    if constexpr (kBlockN >= (WARP_N * 4)) {
        // stage_id = 0;
        if constexpr (STAGES == 2) {
            int k_loop = 0;

            if constexpr (true) {
                int k_block_buffer_load_global_offset = k_loop * kBlockK;
                int k_lds_stage_offset = stage_id * (WARP_N / 32) * (kBlockK / 32) * (32 * 34);
                for(int load = 0, warp_loop = WARP_ID; load < K_LOAD_REQUESTS; warp_loop += WARP_NUM, ++load) {
                    int padding = (warp_loop & 7) * 2; // padding size in shared memory per buffer load, to avoid bank conflict
                    int k_warp_buffer_load_n_id = warp_loop & (WARP_N / 4 - 1);
                    int k_warp_buffer_load_lds_offset = k_lds_stage_offset + (k_warp_buffer_load_n_id >> 3) * (32 * 34) + (k_warp_buffer_load_n_id & 7) * (4 * 32);
                    int s_offset = k_block_buffer_load_global_offset / 2;
                    int seqlen_pos = k_warp_buffer_load_n_id * 4 + qk_lane_m_idx + 3 * WARP_N;
                    if constexpr (not Is_even_MN) {
                        seqlen_pos = min(seqlen_pos, max_seq_k_offset - 1);
                    }
                    int v_offset = seqlen_pos * seqlen_k_stride / 2 + qk_lane_head_dim_idx;
                    int lds_offset = (k_warp_buffer_load_lds_offset + padding) / 2;
                    if constexpr (UseCompactLds) {
                        mixed_prefill_buffer_load_32x32_raw_lds<WARP_NUM, true>(
                            k_lds, gK, k_lds_stage_offset, k_block_buffer_load_global_offset, 3 * WARP_N,
                            seqlen_k_stride, max_seq_k_offset, WARP_ID);
                    } else {
                        inline_buffer_load_dword_lds<Element, 2>(k_lds, gK, lds_offset, s_offset, v_offset);
                    }
                }
            }
        }
    }


    // 等待第 3 阶段最后一波数据返回做计算
    if constexpr (kBlockN >= (WARP_N * 3)) {
        if constexpr (STAGES == 2) {
            // stage_id ^= 1;
            // 在 wait 之前提前计算好 lds load 的下标
            int precompute_k_lds_offset[2 * 2];
            if constexpr (true) {
                vec2_Element<Element> *k_lds_v2fp16 =  (vec2_Element<Element> *)(k_lds);
                int k_lds_stage_offset = last_stage_id * (WARP_N / 32) * (kBlockK / 32) * (32 * 17);
                for(int head_dim_idx = 0; head_dim_idx < (kBlockK / 32); ++head_dim_idx) {
                    for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                        for(int i = 0; i < 2; ++i) {
                            for(int j = 0; j < 2; ++j) {
                                precompute_k_lds_offset[i * 2 + j] = reinterpret_cast<size_t>(k_lds_v2fp16) + (k_lds_stage_offset + head_dim_idx * (WARP_N  * 17) + n_idx * (32 * 17) + j * 4 + i * 32 + k_ds_read_offset) * 4;
                            }
                        }
                    }
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            // buffer_load_lds_dwordx1_wait<V_LOAD_REQUESTS>(); // when use prefetch V
            if constexpr (kBlockN >= (WARP_N * 4)) {
                buffer_load_lds_dwordx1_wait<K_LOAD_REQUESTS>();
            } else {
                buffer_load_lds_dwordx1_wait<0>();
            }
            __builtin_amdgcn_sched_barrier(0);
            if constexpr (UseCompactLds) {
                const int raw_tile_offset = last_stage_id * (WARP_N / 32) * (kBlockK / 32) * (32 * 34);
                mixed_prefill_raw_lds_qk_issue<false>(k_lds, raw_tile_offset,
                                                     &k_reg[last_stage_id * (WARP_N * kBlockK) / (32 * 32) * 2]);
            }

            if constexpr (!UseCompactLds) {
                #pragma unroll
                for(int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                        #pragma unroll
                        for(int head_dim_idx = 0; head_dim_idx < (kBlockK / 32); ++head_dim_idx) {
                            for(int j = 0; j < 2; ++j) {
                                int lds_offset = precompute_k_lds_offset[i * 2 + j];
                                inline_ds_read2_b32_no_wait_bytes(lds_offset, k_reg[last_stage_id * (WARP_N * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_N / 32) + n_idx) * 2 + i].u64[j], 2);
                            }
                        }
                    }
                }
            }

            #ifdef USE_DS_OVERLAP_MMAC
                asm volatile("s_waitcnt lgkmcnt(2)");
            #else
                asm volatile("s_waitcnt lgkmcnt(0)");
            #endif
            if constexpr (UseCompactLds) {
                mixed_prefill_raw_qk_cast_half<0>(
                    &k_reg[last_stage_id * (WARP_N * kBlockK) / (32 * 32) * 2]);
            }
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_setprio 1");

            {
                int min_tile_n = 0;
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int head_dim_idx = 0; head_dim_idx< (kBlockK / 32); ++head_dim_idx) {
                        #pragma unroll
                        for(int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                            #pragma unroll
                            for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                #pragma unroll
                                for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                    int q_tile_id  = (QK_LOOP_COUNT - 1) * (WARP_M * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_M / 32) + m_idx) * 2 + min_tile_m;
                                    int k_tile_id  = last_stage_id * (WARP_N * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_N / 32) + n_idx) * 2 + min_tile_n;
                                    s_reg[(/*n_loop*/2 * (WARP_N / 32) + n_idx) * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32 = mmac<Element, ElementAccum>(
                                        vec4_Element<Element>{q_reg[q_tile_id][2 * min_tile_k][0],
                                                            q_reg[q_tile_id][2 * min_tile_k][1],
                                                            q_reg[q_tile_id][2 * min_tile_k + 1][0],
                                                            q_reg[q_tile_id][2 * min_tile_k + 1][1]},
                                        vec4_Element<Element>{k_reg[k_tile_id].f16x2[2 * min_tile_k][0],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k][1],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][0],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][1]},
                                        s_reg[(/*n_loop*/2 * (WARP_N / 32) + n_idx) * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
            }
            #ifdef USE_DS_OVERLAP_MMAC
                asm volatile("s_waitcnt lgkmcnt(0)");
            #endif
            if constexpr (UseCompactLds) {
                mixed_prefill_raw_qk_cast_half<1>(
                    &k_reg[last_stage_id * (WARP_N * kBlockK) / (32 * 32) * 2]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                int min_tile_n = 1;
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int head_dim_idx = 0; head_dim_idx< (kBlockK / 32); ++head_dim_idx) {
                        #pragma unroll
                        for(int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                            #pragma unroll
                            for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                #pragma unroll
                                for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                    int q_tile_id  = (QK_LOOP_COUNT - 1) * (WARP_M * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_M / 32) + m_idx) * 2 + min_tile_m;
                                    int k_tile_id  = last_stage_id * (WARP_N * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_N / 32) + n_idx) * 2 + min_tile_n;
                                    s_reg[(/*n_loop*/2 * (WARP_N / 32) + n_idx) * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32 = mmac<Element, ElementAccum>(
                                        vec4_Element<Element>{q_reg[q_tile_id][2 * min_tile_k][0],
                                                            q_reg[q_tile_id][2 * min_tile_k][1],
                                                            q_reg[q_tile_id][2 * min_tile_k + 1][0],
                                                            q_reg[q_tile_id][2 * min_tile_k + 1][1]},
                                        vec4_Element<Element>{k_reg[k_tile_id].f16x2[2 * min_tile_k][0],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k][1],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][0],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][1]},
                                        s_reg[(/*n_loop*/2 * (WARP_N / 32) + n_idx) * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
            }
            asm volatile("s_setprio 0");
            asm volatile("s_barrier ; sync before load in the coming round");
        }
    }


    // 第 4 阶段主循环
    if constexpr (kBlockN >= (WARP_N * 4)) {

        if constexpr (STAGES == 2) stage_id ^= 1;
        constexpr int K_LOOP_START = (STAGES == 2) ? 1: 0;
        for(int k_loop = K_LOOP_START; k_loop<QK_LOOP_COUNT; ++k_loop) {

            if constexpr (true) {
                int k_block_buffer_load_global_offset = k_loop * kBlockK;
                int k_lds_stage_offset = stage_id * (WARP_N / 32) * (kBlockK / 32) * (32 * 34);
                for(int load = 0, warp_loop = WARP_ID; load < K_LOAD_REQUESTS; warp_loop += WARP_NUM, ++load) {
                    int padding = (warp_loop & 7) * 2; // padding size in shared memory per buffer load, to avoid bank conflict
                    int k_warp_buffer_load_n_id = warp_loop & (WARP_N / 4 - 1);
                    int k_warp_buffer_load_lds_offset = k_lds_stage_offset + (k_warp_buffer_load_n_id >> 3) * (32 * 34) + (k_warp_buffer_load_n_id & 7) * (4 * 32);
                    int s_offset = k_block_buffer_load_global_offset / 2;
                    int seqlen_pos = k_warp_buffer_load_n_id * 4 + qk_lane_m_idx + 3 * WARP_N;
                    if constexpr (not Is_even_MN) {
                        seqlen_pos = min(seqlen_pos, max_seq_k_offset - 1);
                    }
                    int v_offset = seqlen_pos * seqlen_k_stride / 2 + qk_lane_head_dim_idx;
                    int lds_offset = (k_warp_buffer_load_lds_offset + padding) / 2;
                    if constexpr (UseCompactLds) {
                        mixed_prefill_buffer_load_32x32_raw_lds<WARP_NUM, true>(
                            k_lds, gK, k_lds_stage_offset, k_block_buffer_load_global_offset, 3 * WARP_N,
                            seqlen_k_stride, max_seq_k_offset, WARP_ID);
                    } else {
                        inline_buffer_load_dword_lds<Element, 2>(k_lds, gK, lds_offset, s_offset, v_offset);
                    }
                }
            }

            if constexpr (STAGES == 2) stage_id ^= 1;

            int precompute_k_lds_offset[2 * 2];
            int k_lds_stage_offset = stage_id * (WARP_N / 32) * (kBlockK / 32) * (32 * 17);
            vec2_Element<Element> *k_lds_v2fp16 =  (vec2_Element<Element> *)(k_lds);
            for(int i = 0; i < 2; ++i) {
                for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                    for(int head_dim_idx = 0; head_dim_idx < (kBlockK / 32); ++head_dim_idx) {
                        for(int j = 0; j < 2; ++j) {
                            precompute_k_lds_offset[i * 2 + j] = reinterpret_cast<size_t>(k_lds_v2fp16) + (k_lds_stage_offset + head_dim_idx * (WARP_N  * 17) + n_idx * (32 * 17) + j * 4 + i * 32 + k_ds_read_offset) * 4;
                        }
                    }
                }
            }

            __builtin_amdgcn_sched_barrier(0);
            #ifdef USE_PINGPANG_BUFFER
                if constexpr (STAGES == 2) {
                    buffer_load_lds_dwordx1_wait<K_LOAD_REQUESTS>();
                } else if constexpr (STAGES == 1) {
                    buffer_load_lds_dwordx1_wait<0>();
                }
            #else
                buffer_load_lds_dwordx1_wait<0>();
            #endif
            __builtin_amdgcn_sched_barrier(0);
            if constexpr (UseCompactLds) {
                    const int raw_tile_offset = stage_id * (WARP_N / 32) * (kBlockK / 32) * (32 * 34);
                    mixed_prefill_raw_lds_qk_issue<false>(k_lds, raw_tile_offset,
                                                         &k_reg[stage_id * (WARP_N * kBlockK) / (32 * 32) * 2]);
                }

            if constexpr (!UseCompactLds) {
                // lds -> vgpr use ds_read_m; right matrix
                #pragma unroll
                for(int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                        // a warp load min size is (row, col) = (32,16) float
                        #pragma unroll
                        for(int head_dim_idx = 0; head_dim_idx < (kBlockK / 32); ++head_dim_idx) {
                            #pragma unroll
                            for(int j = 0; j < 2; ++j) {
                                int lds_offset = precompute_k_lds_offset[i * 2 + j];
                                inline_ds_read2_b32_no_wait_bytes(lds_offset, k_reg[stage_id * (WARP_N * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_N / 32) + n_idx) * 2 + i].u64[j], 2);
                            }
                        }
                    }
                }
            }
            #ifdef USE_DS_OVERLAP_MMAC
                asm volatile("s_waitcnt lgkmcnt(2)");
            #else
                asm volatile("s_waitcnt lgkmcnt(0)");
            #endif
            if constexpr (UseCompactLds) {
                    mixed_prefill_raw_qk_cast_half<0>(&k_reg[stage_id * (WARP_N * kBlockK) / (32 * 32) * 2]);
                }
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_setprio 1");

            {
                int min_tile_n = 0;
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int head_dim_idx = 0; head_dim_idx< (kBlockK / 32); ++head_dim_idx) {
                        #pragma unroll
                        for(int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                            #pragma unroll
                            for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                #pragma unroll
                                for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                    int k_loop_idx = (STAGES == 2) ? k_loop - 1: k_loop;
                                    int q_tile_id  = k_loop_idx * (WARP_M * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_M / 32) + m_idx) * 2 + min_tile_m;
                                    int k_tile_id  = stage_id * (WARP_N * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_N / 32) + n_idx) * 2 + min_tile_n;
                                    s_reg[(/*n_loop*/3 * (WARP_N / 32) + n_idx) * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32 = mmac<Element, ElementAccum>(
                                        vec4_Element<Element>{q_reg[q_tile_id][2 * min_tile_k][0],
                                                            q_reg[q_tile_id][2 * min_tile_k][1],
                                                            q_reg[q_tile_id][2 * min_tile_k + 1][0],
                                                            q_reg[q_tile_id][2 * min_tile_k + 1][1]},
                                        vec4_Element<Element>{k_reg[k_tile_id].f16x2[2 * min_tile_k][0],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k][1],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][0],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][1]},
                                        s_reg[(/*n_loop*/3 * (WARP_N / 32) + n_idx) * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
            }
            #ifdef USE_DS_OVERLAP_MMAC
                asm volatile("s_waitcnt lgkmcnt(0)");
            #endif
            if constexpr (UseCompactLds) {
                mixed_prefill_raw_qk_cast_half<1>(
                    &k_reg[stage_id * (WARP_N * kBlockK) / (32 * 32) * 2]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                int min_tile_n = 1;
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int head_dim_idx = 0; head_dim_idx< (kBlockK / 32); ++head_dim_idx) {
                        #pragma unroll
                        for(int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                            #pragma unroll
                            for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                #pragma unroll
                                for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                    int k_loop_idx = (STAGES == 2) ? k_loop - 1: k_loop;
                                    int q_tile_id  = k_loop_idx * (WARP_M * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_M / 32) + m_idx) * 2 + min_tile_m;
                                    int k_tile_id  = stage_id * (WARP_N * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_N / 32) + n_idx) * 2 + min_tile_n;
                                    s_reg[(/*n_loop*/3 * (WARP_N / 32) + n_idx) * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32 = mmac<Element, ElementAccum>(
                                        vec4_Element<Element>{q_reg[q_tile_id][2 * min_tile_k][0],
                                                            q_reg[q_tile_id][2 * min_tile_k][1],
                                                            q_reg[q_tile_id][2 * min_tile_k + 1][0],
                                                            q_reg[q_tile_id][2 * min_tile_k + 1][1]},
                                        vec4_Element<Element>{k_reg[k_tile_id].f16x2[2 * min_tile_k][0],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k][1],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][0],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][1]},
                                        s_reg[(/*n_loop*/3 * (WARP_N / 32) + n_idx) * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
            }
            asm volatile("s_setprio 0");
            asm volatile("s_barrier ; sync before load in the coming round");
        }
    }

    // 等待第 4 阶段最后一波数据返回做计算
    if constexpr (kBlockN >= (WARP_N * 4)) {
        if constexpr (STAGES == 2) {
            stage_id ^= 1;
            // 在 wait 之前提前计算好 lds load 的下标
            int precompute_k_lds_offset[2 * 2];
            if constexpr (true) {
                vec2_Element<Element> *k_lds_v2fp16 =  (vec2_Element<Element> *)(k_lds);
                int k_lds_stage_offset = stage_id * (WARP_N / 32) * (kBlockK / 32) * (32 * 17);
                for(int head_dim_idx = 0; head_dim_idx < (kBlockK / 32); ++head_dim_idx) {
                    for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                        for(int i = 0; i < 2; ++i) {
                            for(int j = 0; j < 2; ++j) {
                                precompute_k_lds_offset[i * 2 + j] = reinterpret_cast<size_t>(k_lds_v2fp16) + (k_lds_stage_offset + head_dim_idx * (WARP_N  * 17) + n_idx * (32 * 17) + j * 4 + i * 32 + k_ds_read_offset) * 4;
                            }
                        }
                    }
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            // buffer_load_lds_dwordx1_wait<V_LOAD_REQUESTS>(); // when use prefetch V
            buffer_load_lds_dwordx1_wait<0>();
            __builtin_amdgcn_sched_barrier(0);
            if constexpr (UseCompactLds) {
                const int raw_tile_offset = stage_id * (WARP_N / 32) * (kBlockK / 32) * (32 * 34);
                mixed_prefill_raw_lds_qk_issue<false>(k_lds, raw_tile_offset,
                                                     &k_reg[stage_id * (WARP_N * kBlockK) / (32 * 32) * 2]);
            }

            if constexpr (!UseCompactLds) {
                // lds -> vgpr use ds_read_m; right matrix
                #pragma unroll
                for(int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                        #pragma unroll
                        for(int head_dim_idx = 0; head_dim_idx < (kBlockK / 32); ++head_dim_idx) {
                            #pragma unroll
                            for(int j = 0; j < 2; ++j) {
                                int lds_offset = precompute_k_lds_offset[i * 2 + j];
                                inline_ds_read2_b32_no_wait_bytes(lds_offset, k_reg[stage_id * (WARP_N * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_N / 32) + n_idx) * 2 + i].u64[j], 2);
                            }
                        }
                    }
                }
            }

            #ifdef USE_DS_OVERLAP_MMAC
                asm volatile("s_waitcnt lgkmcnt(2)");
            #else
                asm volatile("s_waitcnt lgkmcnt(0)");
            #endif
            if constexpr (UseCompactLds) {
                mixed_prefill_raw_qk_cast_half<0>(
                    &k_reg[stage_id * (WARP_N * kBlockK) / (32 * 32) * 2]);
            }
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_setprio 1");

            {
                int min_tile_n = 0;
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int head_dim_idx = 0; head_dim_idx< (kBlockK / 32); ++head_dim_idx) {
                        #pragma unroll
                        for(int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                            #pragma unroll
                            for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                #pragma unroll
                                for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                    int q_tile_id  = (QK_LOOP_COUNT - 1) * (WARP_M * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_M / 32) + m_idx) * 2 + min_tile_m;
                                    int k_tile_id  = stage_id * (WARP_N * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_N / 32) + n_idx) * 2 + min_tile_n;
                                    s_reg[(/*n_loop*/3 * (WARP_N / 32) + n_idx) * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32 = mmac<Element, ElementAccum>(
                                        vec4_Element<Element>{q_reg[q_tile_id][2 * min_tile_k][0],
                                                            q_reg[q_tile_id][2 * min_tile_k][1],
                                                            q_reg[q_tile_id][2 * min_tile_k + 1][0],
                                                            q_reg[q_tile_id][2 * min_tile_k + 1][1]},
                                        vec4_Element<Element>{k_reg[k_tile_id].f16x2[2 * min_tile_k][0],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k][1],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][0],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][1]},
                                        s_reg[(/*n_loop*/3 * (WARP_N / 32) + n_idx) * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
            }
            #ifdef USE_DS_OVERLAP_MMAC
                asm volatile("s_waitcnt lgkmcnt(0)");
            #endif
            if constexpr (UseCompactLds) {
                mixed_prefill_raw_qk_cast_half<1>(
                    &k_reg[stage_id * (WARP_N * kBlockK) / (32 * 32) * 2]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                int min_tile_n = 1;
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int head_dim_idx = 0; head_dim_idx< (kBlockK / 32); ++head_dim_idx) {
                        #pragma unroll
                        for(int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                            #pragma unroll
                            for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                #pragma unroll
                                for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                    int q_tile_id  = (QK_LOOP_COUNT - 1) * (WARP_M * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_M / 32) + m_idx) * 2 + min_tile_m;
                                    int k_tile_id  = stage_id * (WARP_N * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_N / 32) + n_idx) * 2 + min_tile_n;
                                    s_reg[(/*n_loop*/3 * (WARP_N / 32) + n_idx) * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32 = mmac<Element, ElementAccum>(
                                        vec4_Element<Element>{q_reg[q_tile_id][2 * min_tile_k][0],
                                                            q_reg[q_tile_id][2 * min_tile_k][1],
                                                            q_reg[q_tile_id][2 * min_tile_k + 1][0],
                                                            q_reg[q_tile_id][2 * min_tile_k + 1][1]},
                                        vec4_Element<Element>{k_reg[k_tile_id].f16x2[2 * min_tile_k][0],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k][1],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][0],
                                                            k_reg[k_tile_id].f16x2[2 * min_tile_k + 1][1]},
                                        s_reg[(/*n_loop*/3 * (WARP_N / 32) + n_idx) * (WARP_M / 32) + m_idx][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
            }
            asm volatile("s_setprio 0");
            asm volatile("s_barrier ; sync before load in the coming round");
        }
    }



    // qk gemm 等待最后一次计算需要的数据之前, 可以先把需要的 V load 指令发下去;
    constexpr int V_LOAD_REQUESTS = (WARP_M * kBlockK) / (4 * 32) / WARP_NUM;
    if constexpr (STAGES == 2) {
        if constexpr (Is_even_MN)
            prefetch_v_to_lds<kHeadDim, kHeadDimV, kBlockM, kBlockK, kBlockN, WARP_M, kBlockK, 0, Element, Is_even_MN,
                              2, InputElement>(gV, v_lds, WARP_ID, seqlen_v_stride);
        else
            prefetch_v_to_lds<kHeadDim, kHeadDimV, kBlockM, kBlockK, kBlockN, WARP_M, kBlockK, 0, Element, Is_even_MN,
                              2, InputElement>(gV, v_lds, WARP_ID, seqlen_v_stride, max_seq_k_offset);
    }

} // qk_gemm

// gfx936 QK: double-buffer K slices, consume q_reg, and prefetch V.
template<int kHeadDim, int kBlockN, int kBlockK, int WARP_NUM, int WARP_N, int STAGES, int STEP,
         typename Element, bool Is_even_MN, typename InputElement=Element, int PhysicalHeadDim=kHeadDim>
__forceinline__ __device__ void issue_k_slice_gfx936(
        vec4_uint& gK,
        Element* k_lds_stage,
        int WARP_ID,
        int seqlen_k_stride,
        int max_seq_k_offset=-1) {
    static_assert(STEP >= 0);
    constexpr int kKeysPerSlice = 32;

    // max_seq_k_offset is the remaining key count at the destination slice.
    if constexpr (!Is_even_MN) {
        if (max_seq_k_offset <= 0) {
            return;
        }
    }
    if constexpr (STEP > 0) {
        *(uint64_t*)&gK += STEP * kKeysPerSlice * seqlen_k_stride * sizeof(Element);
    }

    if constexpr (Is_even_MN) {
        prefetch_k_to_lds_gfx936<kHeadDim, kBlockN, kBlockK, WARP_NUM, WARP_N, Element, Is_even_MN, STAGES, InputElement, PhysicalHeadDim>(
            gK, k_lds_stage, WARP_ID, seqlen_k_stride);
    } else {
        const int limit = max_seq_k_offset < kKeysPerSlice ? max_seq_k_offset : kKeysPerSlice;
        prefetch_k_to_lds_gfx936<kHeadDim, kBlockN, kBlockK, WARP_NUM, WARP_N, Element, Is_even_MN, STAGES, InputElement, PhysicalHeadDim>(
            gK, k_lds_stage, WARP_ID, seqlen_k_stride, limit);
    }
}

template<int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N, int STAGES,
         typename Element, typename ElementAccum, bool Is_even_MN, typename InputElement=Element,
         bool PlainVKeyOrder=true, bool PrefetchV=true,
         int PhysicalHeadDim=kHeadDim, int PhysicalHeadDimV=kHeadDimV>
__forceinline__ __device__ void qk_gemm_prefetch_v_gfx936(
        vec4_uint gQ,
        vec4_uint gK,
        vec4_uint gV,
        Element* q_lds,
        Element* k_lds,
        Element* v_lds,
        union_vec4_f16x2<Element> q_reg[kHeadDim / kBlockK][WARP_M / 16],
        vec4_Accum<ElementAccum> s_reg[(WARP_M / 32 > 0 ? WARP_M / 32 : 1) * (kBlockN / 32)][4],
        int WARP_ID,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int max_seq_k_offset=-1) {

    static_assert(kBlockK == 32, "gfx936 QK gemm requires kBlockK == 32");
    static_assert(WARP_M % 16 == 0, "gfx936 QK gemm requires WARP_M % 16 == 0");
    static_assert(WARP_N == 32, "gfx936 QK gemm requires WARP_N == 32");
    static_assert(kBlockN >= 32 && kBlockN % 32 == 0, "kBlockN must contain whole 32-key slices");
    static_assert(kHeadDim >= 32 && kHeadDim % 32 == 0, "kHeadDim must contain whole 32-head-dim slices");
    static_assert(sizeof(Element) == 2, "gfx936 QK gemm expects f16/bf16 elements");
    static_assert(kBlockM % WARP_M == 0);

    constexpr int WARP_NUM = kBlockM / WARP_M;
    constexpr int kSlices = kBlockN / 32;
    constexpr int kGroups = kHeadDim / 32;
    constexpr int kLoadsPerGroup = 4 / WARP_NUM;
    constexpr bool kUseWideKLoad = kHeadDim == 128 && WARP_NUM == 4;
    constexpr int kKLoadRequests = kUseWideKLoad ? kGroups / 2 : kGroups * kLoadsPerGroup;
    constexpr int kKeyTiles = 2;
    constexpr int kKeysPerSlice = 32;
    constexpr int kKSliceElements = 32 * kHeadDim;
    constexpr int kPipelineStages = (STAGES >= 2) ? 2 : 1;
    static_assert(WARP_NUM == 1 || WARP_NUM == 2 || WARP_NUM == 4, "gfx936 QK gemm expects one, two or four waves");
    static_assert(4 % WARP_NUM == 0);
    static_assert(kGroups >= 1);

    const int lane_id = threadIdx.x & 63;
    const int lane_id_and_15 = lane_id & 15;
    const int lane_token = (lane_id_and_15 >> 2) + ((lane_id_and_15 & 3) << 2);
    // Hoist the two possible per-head-half LDS shuffles out of the slice loop.
    const int lane_head_group = ((lane_token >> 2) + (lane_id >> 4)) & 3;
    const int lane_shuffle0 = lane_token * 32 + lane_head_group * 8;


    // The caller preloads K slice 0; pipeline later slices in 32-head-dim groups.
    #pragma unroll
    for (int slice = 0; slice < kSlices; ++slice) {
        Element* k_stage = k_lds + (slice % kPipelineStages) * kKSliceElements;

        #pragma unroll
        for(int min_tile_n = 0; min_tile_n < 2; min_tile_n++) {
            #pragma unroll
            for(int min_tile_m = 0; min_tile_m < WARP_M / 16; min_tile_m++){
                inline_vgpr4_init_zero(s_reg[slice][min_tile_n * 2 + min_tile_m]);
            }
        }

        const bool next_k_issued =
            (slice + 1 < kSlices) &&
            (Is_even_MN || max_seq_k_offset > (slice + 1) * kKeysPerSlice);
        if constexpr (kPipelineStages == 2) {
            if (next_k_issued) {
                // Complete all waves' DS reads before reusing the stage.
                if (slice > 0) {
                    flash::wait_all_warp_arrived();
                }
                Element* next_k_stage = k_lds + ((slice + 1) % kPipelineStages) * kKSliceElements;
                const int next_k_remaining = max_seq_k_offset - (slice + 1) * kKeysPerSlice;
                issue_k_slice_gfx936<kHeadDim, kBlockN, kBlockK, WARP_NUM, WARP_N, STAGES, 1, Element, Is_even_MN, InputElement, PhysicalHeadDim>(
                    gK, next_k_stage, WARP_ID, seqlen_k_stride, next_k_remaining);
            }
        }

        // Wait for current K; leave only the next slice's VMEM requests pending.
        if constexpr (kPipelineStages == 2) {
            if (next_k_issued) {
                flash::wait_buffer_data_arrived<true>(kKLoadRequests);
            } else {
                flash::wait_buffer_data_arrived<true>(0);
            }
        } else {
            flash::wait_buffer_data_arrived<true>(0);
        }

        // Double-buffer K fragments to overlap DS reads with the current MMACs.
        union_vec4_f16x2<Element> k_reg[2][2];
        auto issue_k_group = [&](int head_tile32, int buf) {
            const int lds_head_base =
                reinterpret_cast<size_t>(k_stage) + head_tile32 * 4 * 16 * 16 * sizeof(Element);
            const int lds_addr0 = lds_head_base + lane_shuffle0 * sizeof(Element);
            asm volatile("ds_read_b128 %0, %1\n" : "=v"(k_reg[buf][0]) : "v"(lds_addr0));
            asm volatile("ds_read_b128 %0, %1 offset:1024\n" : "=v"(k_reg[buf][1]) : "v"(lds_addr0));
        };
        __builtin_amdgcn_sched_barrier(0);
        issue_k_group(0, 0);
        __builtin_amdgcn_sched_barrier(0);

        #pragma unroll
        for (int head_tile32 = 0; head_tile32 < kGroups; ++head_tile32) {
            const int cur_buf = head_tile32 & 1;
            const bool has_next = head_tile32 + 1 < kGroups;
            if (has_next) {
                issue_k_group(head_tile32 + 1, cur_buf ^ 1);
            }
            auto do_mmac = [&](int min_tile_n) {
                asm volatile("s_setprio 1");
                #pragma unroll
                for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                    #pragma unroll
                    for (int min_tile_m = 0; min_tile_m < WARP_M / 16; ++min_tile_m) {
                        s_reg[slice][min_tile_n * 2 + min_tile_m].f32 = flash::mmac<Element, ElementAccum>(
                            q_reg[head_tile32][min_tile_m].f16x4[min_tile_k],
                            k_reg[cur_buf][min_tile_n].f16x4[min_tile_k],
                            s_reg[slice][min_tile_n * 2 + min_tile_m].f32);
                    }
                }
                asm volatile("s_setprio 0");
                __builtin_amdgcn_sched_barrier(0);
            };
            if (has_next) {
                flash::wait_lds_data_arrived<false>(3);
                do_mmac(0);
                flash::wait_lds_data_arrived<false>(2);
                do_mmac(1);
            } else {
                flash::wait_lds_data_arrived<false>(1);
                do_mmac(0);
                flash::wait_lds_data_arrived<false>(0);
                do_mmac(1);
            }
        }

        if constexpr (kPipelineStages == 1) {
            if (next_k_issued) {
                // Single-stage reuse must wait for current DS reads.
                flash::wait_lds_data_arrived<true>();
                const int next_k_remaining = max_seq_k_offset - (slice + 1) * kKeysPerSlice;
                issue_k_slice_gfx936<kHeadDim, kBlockN, kBlockK, WARP_NUM, WARP_N, STAGES, 1, Element, Is_even_MN, InputElement, PhysicalHeadDim>(
                    gK, k_lds, WARP_ID, seqlen_k_stride, next_k_remaining);
            }
        }
    }

    // Preload V slice 0 in the PV consumer's key order.
    // PrefetchV=false lets attnmask stage V after applying the mask.
    if constexpr (STAGES >= 2 && PrefetchV) {
        flash::wait_all_warp_arrived();
        issue_v_slice_gfx936<kHeadDim, kHeadDimV, kBlockM, kBlockN, kBlockK, WARP_M, WARP_N, STAGES, 0, Element, Is_even_MN, InputElement, PlainVKeyOrder, PhysicalHeadDimV>(
            gV, v_lds, WARP_ID, seqlen_v_stride, max_seq_k_offset);
    }
    __builtin_amdgcn_sched_barrier(0);
}


template<int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N, int STAGES,
         typename Element, typename ElementAccum, bool Is_even_MN, typename InputElement=Element>
__forceinline__ __device__ void qk_gemm_prefetch_v_hdim16(
        vec4_uint gQ,
        vec4_uint gK,
        vec4_uint gV,
        Element* q_lds,
        Element* k_lds,
        Element* v_lds,
        union_vec2_f16x2<Element> q_reg[(kHeadDim / kBlockK) * (WARP_M * kBlockK) / (32 * 16)][2],
        vec4_Accum<ElementAccum> s_reg[(WARP_M / 32) * (kBlockN / 32)][4],
        int WARP_ID,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int max_seq_k_offset=-1) {
    static_assert(kHeadDim >= 16 && kHeadDim % 16 == 0, "hdim16 QK gemm requires a positive multiple of 16");
    static_assert(kBlockK == 16, "hdim16 QK gemm requires kBlockK == 16");
    static_assert(WARP_M == 32, "hdim16 QK gemm expects WARP_M == 32");
    static_assert(WARP_N == 32, "hdim16 QK gemm expects WARP_N == 32");
    static_assert(kBlockN % WARP_N == 0, "kBlockN must be divisible by WARP_N");
    static_assert(sizeof(Element) == 2, "hdim16 QK gemm expects 16-bit elements");
    static_assert(!FwdInputPipeline<InputElement, Element>::kUseCompactLds);

    constexpr int kMTiles = WARP_M / 32;
    constexpr int kNTiles = kBlockN / WARP_N;
    constexpr int kHeadTiles = kHeadDim / kBlockK;
    constexpr int WARP_NUM = kBlockM / WARP_M;
    constexpr int kKeysPerMmac = 16;
    constexpr int kKeyTiles = kBlockN / kKeysPerMmac;
    constexpr int kKeyTilesPerNTile = WARP_N / kKeysPerMmac;
    constexpr int kLoadsPerWarp = kKeyTiles / WARP_NUM;
    static_assert(kMTiles == 1, "hdim16 Q prefetch stores one M tile per warp");
    static_assert(kKeyTiles == kNTiles * kKeyTilesPerNTile);
    static_assert(kKeyTiles % WARP_NUM == 0);
    static_assert(kLoadsPerWarp >= 1);

    #pragma unroll
    for (int n_idx = 0; n_idx < kNTiles; ++n_idx) {
        #pragma unroll
        for (int min_tile_n = 0; min_tile_n < kKeyTilesPerNTile; ++min_tile_n) {
            #pragma unroll
            for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                inline_vgpr4_init_zero(s_reg[n_idx * kMTiles][min_tile_n * 2 + min_tile_m]);
            }
        }
    }

    const int lane_id = threadIdx.x & 63;

    if constexpr (kHeadDim == 16) {
        // The load for local_tile is issued by the wave with the same id.
        // Only that wave waits for its request; the CTA barrier then makes the
        // completed tile visible to every wave before it is consumed.
        #pragma unroll
        for (int load_batch = 0; load_batch < kLoadsPerWarp; ++load_batch) {
            #pragma unroll
            for (int local_tile = 0; local_tile < WARP_NUM; ++local_tile) {
                const int key_tile = load_batch * WARP_NUM + local_tile;
                if (WARP_ID == local_tile) {
                    vmcnt_wait_nosync(kLoadsPerWarp - 1 - load_batch);
                }
                flash::wait_all_warp_arrived();

                union_vec2_f16x2<Element> k_reg;
                const int lds_addr = reinterpret_cast<size_t>(k_lds) + (key_tile * kKeysPerMmac * kBlockK + lane_id * 4) * 2;
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("ds_read_b64 %0, %1\n" : "=v"(k_reg.f16x4) : "v"(lds_addr));
                __builtin_amdgcn_sched_barrier(0);
                flash::wait_lds_data_arrived<false>(0);
                const int n_idx = key_tile / kKeyTilesPerNTile;
                const int min_tile_n = key_tile % kKeyTilesPerNTile;
                #pragma unroll
                for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                    s_reg[n_idx * kMTiles][min_tile_n * 2 + min_tile_m].f32 = flash::mmac<Element, ElementAccum>(
                        q_reg[0][min_tile_m].f16x4,
                        k_reg.f16x4,
                        s_reg[n_idx * kMTiles][min_tile_n * 2 + min_tile_m].f32);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    } else {
        // Larger head dimensions currently wait for all K loads, then
        // accumulate one 16-wide head tile at a time.
        buffer_load_lds_dwordx1_wait<0>();
        #pragma unroll
        for (int head_tile = 0; head_tile < kHeadTiles; ++head_tile) {
            union_vec2_f16x2<Element> k_reg[kKeyTiles];
            #pragma unroll
            for (int key_tile = 0; key_tile < kKeyTiles; ++key_tile) {
                const int lds_tile = head_tile * kKeyTiles + key_tile;
                const int lds_addr = reinterpret_cast<size_t>(k_lds) + (lds_tile * kKeysPerMmac * kBlockK + lane_id * 4) * sizeof(Element);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("ds_read_b64 %0, %1\n" : "=v"(k_reg[key_tile].f16x4) : "v"(lds_addr));
                __builtin_amdgcn_sched_barrier(0);
            }

            #pragma unroll
            for (int key_tile = 0; key_tile < kKeyTiles; ++key_tile) {
                flash::wait_lds_data_arrived<false>(kKeyTiles - 1 - key_tile);
                const int n_idx = key_tile / kKeyTilesPerNTile;
                const int min_tile_n = key_tile % kKeyTilesPerNTile;
                #pragma unroll
                for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                    s_reg[n_idx * kMTiles][min_tile_n * 2 + min_tile_m].f32 = flash::mmac<Element, ElementAccum>(
                        q_reg[head_tile * kMTiles][min_tile_m].f16x4,
                        k_reg[key_tile].f16x4,
                        s_reg[n_idx * kMTiles][min_tile_n * 2 + min_tile_m].f32);
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        }
    }

    if constexpr (STAGES == 2) {
        if constexpr (Is_even_MN)
            prefetch_v_to_lds_hdim16<kHeadDimV, kBlockN, WARP_NUM, WARP_N, Element, Is_even_MN>(gV, v_lds, WARP_ID, seqlen_v_stride);
        else
            prefetch_v_to_lds_hdim16<kHeadDimV, kBlockN, WARP_NUM, WARP_N, Element, Is_even_MN>(gV, v_lds, WARP_ID, seqlen_v_stride, max_seq_k_offset);
    }

    __builtin_amdgcn_sched_barrier(0);
} // qk_gemm

} // namespace flash
