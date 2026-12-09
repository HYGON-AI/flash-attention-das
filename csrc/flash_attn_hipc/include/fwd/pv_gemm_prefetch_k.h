// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include "pv_gemm_prefetch_k_headdim128.h"
#include "qk_gemm_utils.h"


template<bool PREFETCH_K, int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N,
         int STAGES, typename Element, typename ElementAccum, bool Is_even_MN, typename InputElement=Element>
__forceinline__ __device__ void  pv_gemm_prefetch_k(
        vec4_uint gV,
        vec4_uint gK,
        Element* v_lds,
        Element* k_lds,
        union_vec2_f16x2<Element> p_reg[(WARP_M / 32) * (kBlockK / 32)][4],
        vec4_Accum<ElementAccum> pv_reg[(kHeadDimV / kBlockN) * (WARP_M / 32) * (kBlockN / 32)][4],
        int WARP_ID,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int max_seq_kv_offset=-1) {

    static_assert(kBlockK >= 32, "Error: pv gemm kBlockK must be equal or greater than 32");
    static_assert(kBlockM >= WARP_M, "Error: pv gemm kBlockM must be equal or greater than WARP_M");
    static_assert(kBlockN == WARP_N, "Error: pv gemm kBlockN must be equal to WARP_N");
    constexpr int  WARP_NUM       = (kBlockM * kBlockN) / (WARP_M * WARP_N);
    constexpr bool IS_HEADDIM_128 = (kHeadDim == 128 and kHeadDimV == 128) or (kHeadDim == 64 and kHeadDimV == 64);
    constexpr bool UseCompactLds = FwdInputPipeline<InputElement, Element>::kUseCompactLds;

    union_vec2_f16x2<Element> v_reg[STAGES * (32 * WARP_N) / (32 * 32)][4];

    // 预先计算一些公共表达式
    int lane_id       = threadIdx.x & 63;
    int laneid_shfl_2 = lane_id >> 2; // 0 ~ 15, 4 个线程读取一行
    int laneid_shfl_3 = lane_id >> 3; // 0 ~ 7,  8 个线程读取一行
    int laneid_shfl_4 = lane_id >> 4; // 0 ~ 3,  16 个线程读取一行
    int laneid_shfl_5 = lane_id >> 5; // 0 ~ 1,  lds 读取时, 8x32的数据按照线程 [0, 16, 0, 16, 32, 48, 32, 48] 来读取, 每 32 个线程读取一个 4x32
    constexpr int NEXT_DWORD_OFFSET = 32; // 8x32 的数据, 一个 wave 每个线程读 4 个 half, 即 2 个 dword, 使用 ds_read2_b32 指令, 按照上面的读取方式, 第二个 dword 偏移 32 个 dword

#if defined(USE_BUFFER_LOAD_DWORDX4)
    // 对于 headdim 128 而言, 2 组 32x32 可以写成 4 个 warp 分别读取 8 个 half, 即 4x64x8, 可以使用 buffer_load_dwordx4
    // 对于其他 headdim 而言, 暂不做那么激进的优化, 只有 1 组 32x32, 最多用 buffer_load_dwordx2
    constexpr int WARP_K             = 32;
    constexpr int READ_ONCE_LINES    = IS_HEADDIM_128 ? 16: 8;                    // 一个 warp 一次读几行数据, loadx2, 每行 32 个元素需要 32 / (4) = 8 个线程
    constexpr int READ_ONCE_COUNT    = READ_ONCE_LINES * 32;                      // 一个 warp 一次 load 多少数据
    constexpr int V_LDS_LOAD_NUM     = IS_HEADDIM_128 ? (1 * kBlockN * WARP_K/*对于非 headdim128 结尾的选项这里需要填 1, 一次只取 1 个 32x32 块, pv_gemm_utils.h 也要跟着改*/) / READ_ONCE_COUNT: (kBlockN * WARP_K) / READ_ONCE_COUNT; // 整个 workgroup 要发多少 load 指令
    constexpr int V_LOAD_REQUESTS = UseCompactLds ? 1 : V_LDS_LOAD_NUM / WARP_NUM;
    constexpr int READ_ELEMENT_COUNT = IS_HEADDIM_128 ? 8: 4;                     // 每个线程一次读取几个 half
    int v_lane_headdim_n_idx         = IS_HEADDIM_128 ? lane_id & 3: lane_id & 7; // 当前 lane 负责这个 warp 的第几个 dwordx4 或者 dwordx2
    // 为了解决 ds_read2_b32 的 bank 冲突, 需要交换 0-15 线程的一些读取地址, 4 个线程为一组 (0, 1, 2, 3 ---> 0, 2, 1, 3 的写入位置, 从而满足 ds_read2_b32 offset32 的要求)
    // 非 headdim 的话, 则交换 0-7 线程的一些读取地址, 4 个线程为一组
    int base                         = IS_HEADDIM_128 ? (laneid_shfl_2 & 0xc): (laneid_shfl_3 & 0x4); // 第几个4线程组的最小id
    int tail                         = IS_HEADDIM_128 ? (laneid_shfl_2 & 0x3): (laneid_shfl_3 & 0x3); // 线程组中的第几个线程
    int v_lane_seq_k_idx             = base + (tail & 1) * 2 + (tail >> 1);
    int v_ds_read_offset             = (laneid_shfl_5 * 4 + (laneid_shfl_4 & 1)) * 32 + (lane_id & 15) * 2; // 一次读写 8x32, 0-31 线程读取前面 4x32, 32-63 读取后面 4x32, 4x32按照线程 [0, 16, 0, 16] 这种方式来读取
    auto BUFFER_LOAD_FUNC =
        IS_HEADDIM_128 ? &inline_buffer_load_dwordx4_lds<Element, 2> : &inline_buffer_load_dwordx2_lds<Element, 2>;
#else
    constexpr int WARP_K             = 32;
    constexpr int READ_ONCE_LINES    = 4;
    constexpr int READ_ONCE_COUNT    = READ_ONCE_LINES * 32;
    constexpr int V_LDS_LOAD_NUM     = (kBlockN * WARP_K) / READ_ONCE_COUNT;
    constexpr int V_LOAD_REQUESTS = UseCompactLds ? 1 : V_LDS_LOAD_NUM / WARP_NUM;
    constexpr int READ_ELEMENT_COUNT = 2;
    int v_lane_headdim_n_idx         = lane_id & 15;
    int v_lane_seq_k_idx             = (laneid_shfl_4 & 1) * 2 + laneid_shfl_5; // 0, 1, 2, 3 ---> 0, 2, 1, 3
    int v_ds_read_offset             = (laneid_shfl_5 * 4 + (laneid_shfl_4 & 1)) * 32 + (lane_id & 15) * 2; // 一次读写 8x32, 0-31 线程读取前面 4x32, 32-63 读取后面 4x32, 4x32按照线程 [0, 16, 0, 16] 这种方式来读取
    auto BUFFER_LOAD_FUNC            = &inline_buffer_load_dword_lds<Element, 2>;
#endif

    int stage_id = 0;

    {
        if constexpr (STAGES == 2) stage_id ^= 1;
        const int N_LOOP_START = (STAGES == 2) ? 1: 0;
        for(int n_loop = N_LOOP_START; n_loop < (kHeadDimV / kBlockN); n_loop++) {

            int v_block_buffer_load_global_offset = n_loop * kBlockN;

            for(int load = 0, warp_loop = WARP_ID; load < V_LOAD_REQUESTS; warp_loop += WARP_NUM, ++load) {
                int v_warp_buffer_load_k_id = warp_loop / (kBlockN / 32);
                int s_offset = v_block_buffer_load_global_offset / 2;
                int seqlen_pos = v_lane_seq_k_idx + v_warp_buffer_load_k_id * READ_ONCE_LINES;
                if constexpr (not Is_even_MN) {
                    seqlen_pos = min(seqlen_pos, max_seq_kv_offset - 1);
                }
                int v_offset = (v_lane_headdim_n_idx * READ_ELEMENT_COUNT + seqlen_pos * seqlen_v_stride) / 2;
                int v_lds_offset = v_warp_buffer_load_k_id * READ_ONCE_COUNT / 2;
                constexpr int sequence_base = 0;
                if constexpr (UseCompactLds) {
                    mixed_prefill_buffer_load_32x32_raw_lds<WARP_NUM, false>(
                        v_lds, gV, stage_id * WARP_K * kBlockN, v_block_buffer_load_global_offset, sequence_base,
                        seqlen_v_stride, max_seq_kv_offset, WARP_ID);
                } else {
                BUFFER_LOAD_FUNC(v_lds + stage_id * WARP_K * kBlockN, gV, v_lds_offset, s_offset, v_offset);
            }
            }

            // 把 ds_read 之前的一些计算挪到 wait 之前, 等待数据返回
            if constexpr (STAGES == 2) stage_id ^= 1;
            int precompute_v_lds_offset[4];
            vec2_Element<Element> *v_lds_v2fp16 =  (vec2_Element<Element> *)(v_lds);
            for(int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                for(int seq_idx = 0; seq_idx < (WARP_K / 32); ++seq_idx) {
                    for(int head_dim_idx = 0; head_dim_idx < (WARP_N / 32); ++head_dim_idx) {
                        precompute_v_lds_offset[vec_idx] = reinterpret_cast<size_t>(v_lds_v2fp16) + ((stage_id * WARP_K * kBlockN + seq_idx * 32 * kBlockN + head_dim_idx * 32 * 32 + vec_idx * 8 * 32 + v_ds_read_offset) / 2) * 4;
                    }
                }
            }

            __builtin_amdgcn_sched_barrier(0);
            #ifdef USE_PINGPANG_BUFFER
                if constexpr (STAGES == 2) {
                    buffer_load_lds_dwordx1_wait<V_LOAD_REQUESTS>();
                } else if constexpr (STAGES == 1) {
                    buffer_load_lds_dwordx1_wait<0>();
                }
            #else
                buffer_load_lds_dwordx1_wait<0>();
            #endif
            __builtin_amdgcn_sched_barrier(0);

            if constexpr (UseCompactLds) {
                mixed_prefill_raw_lds_v_issue<false>(v_lds, stage_id * WARP_K * kBlockN,
                                                    v_reg[stage_id * WARP_N * WARP_K / (32 * 32)]);
            }
            if constexpr (!UseCompactLds) {
            #pragma unroll
            for(int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                #pragma unroll
                for(int seq_idx = 0; seq_idx < (WARP_K / 32); ++seq_idx) {
                    #pragma unroll
                    for(int head_dim_idx = 0; head_dim_idx < (WARP_N / 32); ++head_dim_idx) {
                            inline_ds_read2_b32_no_wait_bytes(precompute_v_lds_offset[vec_idx],
                                v_reg[stage_id * WARP_N * WARP_K / (32 * 32) +
                                      head_dim_idx * (WARP_K / 32) + seq_idx][vec_idx].u64, NEXT_DWORD_OFFSET);
                        }
                    }
                }
            }

            // 拆成两段, 一共发出去 8 条 ds_read 指令, 前 4 条指令 perm, 用来做 mmac，然后再等待后面 4 条指令的返回, 类似
            vec4_Element<Element> v_vgprs[(32 * WARP_N) / (32 * 32)][2];
            {
                constexpr int min_tile_k = 0;
                // 先把 p 寄存器需要的数据 v_pack 在一起
                vec4_Element<Element> p_vgprs[2];
                for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                    p_vgprs[min_tile_m] = make_vec4_f16(
                        p_reg[0][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[0][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[0][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 1],
                        p_reg[0][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 1]
                   );
                }
                asm volatile("s_setprio 1");
                asm volatile("s_waitcnt lgkmcnt(2)");
                if constexpr (UseCompactLds) {
                    mixed_prefill_raw_v_cast_half<0>(v_reg[stage_id * WARP_N * WARP_K / (32 * 32)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                    #pragma unroll
                    for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                        #pragma unroll
                        for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                            int v_tile_id = stage_id * WARP_N * WARP_K / (32 * 32) + n_idx * (WARP_K / 32) + k_idx;
                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n] = vec4_Element<Element>{
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[1][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[1][min_tile_n]
                            };
                        }
                    }
                }
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                        #pragma unroll
                        for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                            #pragma unroll
                            for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                #pragma unroll
                                for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                    int n_loop_idx = (STAGES == 2) ? n_loop - 1: n_loop;
                                    int pv_tile_id = n_loop_idx * (WARP_M / 32) * (kBlockN / 32) + n_idx * (WARP_M / 32) + m_idx;
                                    pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32 =
                                        flash::mmac<Element, ElementAccum>(
                                            p_vgprs[min_tile_m],
                                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n],
                                            pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
                asm volatile("s_setprio 0");
            }
            // ds 和 vgpr 之间的 ping-pang buffer
            {
                constexpr int min_tile_k = 1;
                vec4_Element<Element> p_vgprs[2];
                for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                    p_vgprs[min_tile_m] = make_vec4_f16(
                        p_reg[0][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[0][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[0][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 1],
                        p_reg[0][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 1]
                   );
                }
                asm volatile("s_setprio 1");
                asm volatile("s_waitcnt lgkmcnt(0)");
                if constexpr (UseCompactLds) {
                    mixed_prefill_raw_v_cast_half<1>(v_reg[stage_id * WARP_N * WARP_K / (32 * 32)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                    #pragma unroll
                    for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                        #pragma unroll
                        for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                            int v_tile_id = stage_id * WARP_N * WARP_K / (32 * 32) + n_idx * (WARP_K / 32) + k_idx;
                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n] = vec4_Element<Element>{
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[1][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[1][min_tile_n]
                            };
                        }
                    }
                }
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                        #pragma unroll
                        for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                            #pragma unroll
                            for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                #pragma unroll
                                for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                    int n_loop_idx = (STAGES == 2) ? n_loop - 1: n_loop;
                                    int pv_tile_id = n_loop_idx * (WARP_M / 32) * (kBlockN / 32) + n_idx * (WARP_M / 32) + m_idx;
                                    pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32 =
                                        flash::mmac<Element, ElementAccum>(
                                            p_vgprs[min_tile_m],
                                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n],
                                            pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
                asm volatile("s_setprio 0");
                asm volatile("s_barrier ; sync before load in the coming round");
            }
        }
    }

    int last_stage_id = stage_id ^ 1;


    // 先把第 2 阶段的 load 指令发下去
    if constexpr (kBlockK >= 64) {
        // stage_id = 0;
        if constexpr (STAGES == 2) {
            int n_loop = 0;
            int v_block_buffer_load_global_offset = n_loop * kBlockN;
            for(int load = 0, warp_loop = WARP_ID; load < V_LOAD_REQUESTS; warp_loop += WARP_NUM, ++load) {
                int v_warp_buffer_load_k_id = warp_loop / (kBlockN / 32);
                int s_offset = v_block_buffer_load_global_offset / 2;
                int seqlen_pos = v_lane_seq_k_idx + v_warp_buffer_load_k_id * READ_ONCE_LINES + WARP_K;
                if constexpr (not Is_even_MN) {
                    seqlen_pos = min(seqlen_pos, max_seq_kv_offset - 1);
                }
                int v_offset = (v_lane_headdim_n_idx * READ_ELEMENT_COUNT + seqlen_pos * seqlen_v_stride) / 2;
                int v_lds_offset = v_warp_buffer_load_k_id * READ_ONCE_COUNT / 2;
                constexpr int sequence_base = WARP_K;
                if constexpr (UseCompactLds) {
                    mixed_prefill_buffer_load_32x32_raw_lds<WARP_NUM, false>(
                        v_lds, gV, stage_id * WARP_K * kBlockN, v_block_buffer_load_global_offset, sequence_base,
                        seqlen_v_stride, max_seq_kv_offset, WARP_ID);
                } else {
                BUFFER_LOAD_FUNC(v_lds + stage_id * WARP_K * kBlockN, gV, v_lds_offset, s_offset, v_offset);
            }
        }
    }
    }


    // 等待第 1 阶段的最后一波数据回来做计算
    if constexpr (STAGES == 2) {
        // stage_id ^= 1;
        int precompute_v_lds_offset[4];
        vec2_Element<Element> *v_lds_v2fp16 =  (vec2_Element<Element> *)(v_lds);
        for(int vec_idx = 0; vec_idx < 4; ++vec_idx) {
            for(int seq_idx = 0; seq_idx < (WARP_K / 32); ++seq_idx) {
                for(int head_dim_idx = 0; head_dim_idx < (WARP_N / 32); ++head_dim_idx) {
                    precompute_v_lds_offset[vec_idx] = reinterpret_cast<size_t>(v_lds_v2fp16) + (last_stage_id * WARP_K * kBlockN + seq_idx * 32 * kBlockN + head_dim_idx * 32 * 32 + vec_idx * 8 * 32 + v_ds_read_offset) * 2;
                }
            }
        }
        // buffer_load_lds_dwordx1_wait<1, 1, 1>();
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (kBlockK >= 64) {
            buffer_load_lds_dwordx1_wait<V_LOAD_REQUESTS>();
        } else {
            buffer_load_lds_dwordx1_wait<0>();
        }
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (UseCompactLds) {
            mixed_prefill_raw_lds_v_issue<false>(v_lds, last_stage_id * WARP_K * kBlockN,
                                                v_reg[last_stage_id * WARP_N * WARP_K / (32 * 32)]);
        }
        if constexpr (!UseCompactLds) {
        #pragma unroll
        for(int vec_idx = 0; vec_idx < 4; ++vec_idx) {
            #pragma unroll
            for(int seq_idx = 0; seq_idx < (WARP_K / 32); ++seq_idx) {
                #pragma unroll
                for(int head_dim_idx = 0; head_dim_idx < (WARP_N / 32); ++head_dim_idx) {
                        inline_ds_read2_b32_no_wait_bytes(precompute_v_lds_offset[vec_idx],
                            v_reg[last_stage_id * WARP_N * WARP_K / (32 * 32) +
                                  head_dim_idx * (WARP_K / 32) + seq_idx][vec_idx].u64, NEXT_DWORD_OFFSET);
                    }
                }
            }
        }

        vec4_Element<Element> v_vgprs[(32 * WARP_N) / (32 * 32)][2];
        {
            constexpr int min_tile_k = 0;
            vec4_Element<Element> p_vgprs[2];
            for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                p_vgprs[min_tile_m] = make_vec4_f16(
                    p_reg[0][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                    p_reg[0][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                    p_reg[0][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 1],
                    p_reg[0][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 1]
               );
            }
            asm volatile("s_setprio 1");
            asm volatile("s_waitcnt lgkmcnt(2)");
            if constexpr (UseCompactLds) {
                mixed_prefill_raw_v_cast_half<0>(v_reg[last_stage_id * WARP_N * WARP_K / (32 * 32)]);
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                #pragma unroll
                for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    #pragma unroll
                    for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                        int v_tile_id = last_stage_id * WARP_N * WARP_K / (32 * 32) + n_idx * (WARP_K / 32) + k_idx;
                        v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n] = vec4_Element<Element>{
                            v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[0][min_tile_n],
                            v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[1][min_tile_n],
                            v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[0][min_tile_n],
                            v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[1][min_tile_n]
                        };
                    }
                }
            }
            #pragma unroll
            for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                #pragma unroll
                for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                    #pragma unroll
                    for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                        #pragma unroll
                        for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                            #pragma unroll
                            for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                int pv_tile_id = (kHeadDimV / kBlockN - 1) * (WARP_M / 32) * (kBlockN / 32) + n_idx * (WARP_M / 32) + m_idx;
                                pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32 =
                                    flash::mmac<Element, ElementAccum>(
                                        p_vgprs[min_tile_m],
                                        v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n],
                                        pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32);
                            }
                        }
                    }
                }
            }
            asm volatile("s_setprio 0");
        }
        {
            constexpr int min_tile_k = 1;
            vec4_Element<Element> p_vgprs[2];
            for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                p_vgprs[min_tile_m] = make_vec4_f16(
                    p_reg[0][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                    p_reg[0][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                    p_reg[0][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 1],
                    p_reg[0][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 1]
               );
            }
            asm volatile("s_setprio 1");
            asm volatile("s_waitcnt lgkmcnt(0)");
            if constexpr (UseCompactLds) {
                mixed_prefill_raw_v_cast_half<1>(v_reg[last_stage_id * WARP_N * WARP_K / (32 * 32)]);
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                #pragma unroll
                for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    #pragma unroll
                    for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                        int v_tile_id = last_stage_id * WARP_N * WARP_K / (32 * 32) + n_idx * (WARP_K / 32) + k_idx;
                        v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n] = vec4_Element<Element>{
                            v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[0][min_tile_n],
                            v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[1][min_tile_n],
                            v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[0][min_tile_n],
                            v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[1][min_tile_n]
                        };
                    }
                }
            }
            #pragma unroll
            for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                #pragma unroll
                for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                    #pragma unroll
                    for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                        #pragma unroll
                        for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                            #pragma unroll
                            for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                int pv_tile_id = (kHeadDimV / kBlockN - 1) * (WARP_M / 32) * (kBlockN / 32) + n_idx * (WARP_M / 32) + m_idx;
                                pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32 =
                                    flash::mmac<Element, ElementAccum>(
                                        p_vgprs[min_tile_m],
                                        v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n],
                                        pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32);
                            }
                        }
                    }
                }
            }
            asm volatile("s_setprio 0");
            asm volatile("s_barrier ; sync before load in the coming round");
        }
    }


    // 第 2 阶段的主循环
    if constexpr (kBlockK >= 64) {

        if constexpr (STAGES == 2) stage_id ^= 1;
        constexpr int N_LOOP_START = (STAGES == 2) ? 1: 0;
        for(int n_loop = N_LOOP_START; n_loop < (kHeadDimV / kBlockN); n_loop++) {

            int v_block_buffer_load_global_offset = n_loop * kBlockN;

            for(int load = 0, warp_loop = WARP_ID; load < V_LOAD_REQUESTS; warp_loop += WARP_NUM, ++load) {
                int v_warp_buffer_load_k_id = warp_loop / (kBlockN / 32);
                int s_offset = v_block_buffer_load_global_offset / 2;
                int seqlen_pos = v_lane_seq_k_idx + v_warp_buffer_load_k_id * READ_ONCE_LINES + WARP_K;
                if constexpr (not Is_even_MN) {
                    seqlen_pos = min(seqlen_pos, max_seq_kv_offset - 1);
                }
                int v_offset = (v_lane_headdim_n_idx * READ_ELEMENT_COUNT + seqlen_pos * seqlen_v_stride) / 2;
                int v_lds_offset = v_warp_buffer_load_k_id * READ_ONCE_COUNT / 2;
                constexpr int sequence_base = WARP_K;
                if constexpr (UseCompactLds) {
                    mixed_prefill_buffer_load_32x32_raw_lds<WARP_NUM, false>(
                        v_lds, gV, stage_id * WARP_K * kBlockN, v_block_buffer_load_global_offset, sequence_base,
                        seqlen_v_stride, max_seq_kv_offset, WARP_ID);
                } else {
                BUFFER_LOAD_FUNC(v_lds + stage_id * WARP_K * kBlockN, gV, v_lds_offset, s_offset, v_offset);
            }
            }

            if constexpr (STAGES == 2) stage_id ^= 1;

            int precompute_v_lds_offset[4];
            vec2_Element<Element> *v_lds_v2fp16 =  (vec2_Element<Element> *)(v_lds);
            // lds -> vgpr use ds_read_m; right matrix
            for(int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                for(int seq_idx = 0; seq_idx < (WARP_K / 32); ++seq_idx) {
                    for(int head_dim_idx = 0; head_dim_idx < (WARP_N / 32); ++head_dim_idx) {
                        precompute_v_lds_offset[vec_idx] = reinterpret_cast<size_t>(v_lds_v2fp16) + (stage_id * WARP_K * kBlockN + seq_idx * 32 * kBlockN + head_dim_idx * 32 * 32 + vec_idx * 8 * 32 + v_ds_read_offset) * 2;
                    }
                }
            }

            __builtin_amdgcn_sched_barrier(0);
            #ifdef USE_PINGPANG_BUFFER
                if constexpr (STAGES == 2) {
                    buffer_load_lds_dwordx1_wait<V_LOAD_REQUESTS>();
                } else if constexpr (STAGES == 1) {
                    buffer_load_lds_dwordx1_wait<0>();
                }
            #else
                buffer_load_lds_dwordx1_wait<0>();
            #endif
            __builtin_amdgcn_sched_barrier(0);

            if constexpr (UseCompactLds) {
                mixed_prefill_raw_lds_v_issue<false>(v_lds, stage_id * WARP_K * kBlockN,
                                                    v_reg[stage_id * WARP_N * WARP_K / (32 * 32)]);
            }
            if constexpr (!UseCompactLds) {
            #pragma unroll
            for(int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                #pragma unroll
                for(int seq_idx = 0; seq_idx < (WARP_K / 32); ++seq_idx) {
                    #pragma unroll
                    for(int head_dim_idx = 0; head_dim_idx < (WARP_N / 32); ++head_dim_idx) {
                            inline_ds_read2_b32_no_wait_bytes(precompute_v_lds_offset[vec_idx],
                                v_reg[stage_id * WARP_N * WARP_K / (32 * 32) +
                                      head_dim_idx * (WARP_K / 32) + seq_idx][vec_idx].u64, NEXT_DWORD_OFFSET);
                        }
                    }
                }
            }

            vec4_Element<Element> v_vgprs[(32 * WARP_N) / (32 * 32)][2];
            {
                constexpr int min_tile_k = 0;
                vec4_Element<Element> p_vgprs[2];
                for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                    p_vgprs[min_tile_m] = make_vec4_f16(
                        p_reg[1][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[1][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[1][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 1],
                        p_reg[1][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 1]
                   );
                }
                asm volatile("s_setprio 1");
                asm volatile("s_waitcnt lgkmcnt(2)");
                if constexpr (UseCompactLds) {
                    mixed_prefill_raw_v_cast_half<0>(v_reg[stage_id * WARP_N * WARP_K / (32 * 32)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                    #pragma unroll
                    for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                        #pragma unroll
                        for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                            int v_tile_id = stage_id * WARP_N * WARP_K / (32 * 32) + n_idx * (WARP_K / 32) + k_idx;
                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n] = vec4_Element<Element>{
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[1][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[1][min_tile_n]
                            };
                        }
                    }
                }
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                        #pragma unroll
                        for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                            #pragma unroll
                            for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                #pragma unroll
                                for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                    int n_loop_idx = (STAGES == 2) ? n_loop - 1: n_loop;
                                    int pv_tile_id = n_loop_idx * (WARP_M / 32) * (kBlockN / 32) + n_idx * (WARP_M / 32) + m_idx;
                                    pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32 =
                                        flash::mmac<Element, ElementAccum>(
                                            p_vgprs[min_tile_m],
                                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n],
                                            pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
                asm volatile("s_setprio 0");
            }
            {
                constexpr int min_tile_k = 1;
                vec4_Element<Element> p_vgprs[2];
                for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                    p_vgprs[min_tile_m] = make_vec4_f16(
                        p_reg[1][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[1][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[1][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 1],
                        p_reg[1][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 1]
                   );
                }
                asm volatile("s_setprio 1");
                asm volatile("s_waitcnt lgkmcnt(0)");
                if constexpr (UseCompactLds) {
                    mixed_prefill_raw_v_cast_half<1>(v_reg[stage_id * WARP_N * WARP_K / (32 * 32)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                    #pragma unroll
                    for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                        #pragma unroll
                        for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                            int v_tile_id = stage_id * WARP_N * WARP_K / (32 * 32) + n_idx * (WARP_K / 32) + k_idx;
                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n] = vec4_Element<Element>{
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[1][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[1][min_tile_n]
                            };
                        }
                    }
                }
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                        #pragma unroll
                        for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                            #pragma unroll
                            for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                #pragma unroll
                                for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                    int n_loop_idx = (STAGES == 2) ? n_loop - 1: n_loop;
                                    int pv_tile_id = n_loop_idx * (WARP_M / 32) * (kBlockN / 32) + n_idx * (WARP_M / 32) + m_idx;
                                    pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32 =
                                        flash::mmac<Element, ElementAccum>(
                                            p_vgprs[min_tile_m],
                                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n],
                                            pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
                asm volatile("s_setprio 0");
                asm volatile("s_barrier ; sync before load in the coming round");
            }
        }
    }


    last_stage_id = stage_id ^ 1;


    // 先把第 3 阶段的 load 指令发下去
    if constexpr (kBlockK >= 96) {
        // stage_id = 0;
        if constexpr (STAGES == 2) {
            int n_loop = 0;
            int v_block_buffer_load_global_offset = n_loop * kBlockN;
            for(int load = 0, warp_loop = WARP_ID; load < V_LOAD_REQUESTS; warp_loop += WARP_NUM, ++load) {
                int v_warp_buffer_load_k_id = warp_loop / (kBlockN / 32);
                int s_offset = v_block_buffer_load_global_offset / 2;
                int seqlen_pos = v_lane_seq_k_idx + v_warp_buffer_load_k_id * READ_ONCE_LINES + 2 * WARP_K;
                if constexpr (not Is_even_MN) {
                    seqlen_pos = min(seqlen_pos, max_seq_kv_offset - 1);
                }
                int v_offset = (v_lane_headdim_n_idx * READ_ELEMENT_COUNT + seqlen_pos * seqlen_v_stride) / 2;
                int v_lds_offset = v_warp_buffer_load_k_id * READ_ONCE_COUNT / 2;
                constexpr int sequence_base = 2 * WARP_K;
                if constexpr (UseCompactLds) {
                    mixed_prefill_buffer_load_32x32_raw_lds<WARP_NUM, false>(
                        v_lds, gV, stage_id * WARP_K * kBlockN, v_block_buffer_load_global_offset, sequence_base,
                        seqlen_v_stride, max_seq_kv_offset, WARP_ID);
                } else {
                BUFFER_LOAD_FUNC(v_lds + stage_id * WARP_K * kBlockN, gV, v_lds_offset, s_offset, v_offset);
            }
        }
    }
    }


    // 等待第 2 阶段的最后一波数据回来做计算
    if constexpr (kBlockK >= 64) {
        if constexpr (STAGES == 2) {
            // 在 wait 之前计算一些 ds_read 需要的下标
            // stage_id ^= 1;
            int precompute_v_lds_offset[4];
            vec2_Element<Element> *v_lds_v2fp16 =  (vec2_Element<Element> *)(v_lds);
            for(int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                for(int seq_idx = 0; seq_idx < (WARP_K / 32); ++seq_idx) {
                    for(int head_dim_idx = 0; head_dim_idx < (WARP_N / 32); ++head_dim_idx) {
                        precompute_v_lds_offset[vec_idx] = reinterpret_cast<size_t>(v_lds_v2fp16) + (last_stage_id * WARP_K * kBlockN + seq_idx * 32 * kBlockN + head_dim_idx * 32 * 32 + vec_idx * 8 * 32 + v_ds_read_offset) * 2;
                    }
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            if constexpr (kBlockK >= 96) {
                buffer_load_lds_dwordx1_wait<V_LOAD_REQUESTS>();
            } else {
                buffer_load_lds_dwordx1_wait<0>();
            }
            __builtin_amdgcn_sched_barrier(0);

            if constexpr (UseCompactLds) {
                mixed_prefill_raw_lds_v_issue<false>(v_lds, last_stage_id * WARP_K * kBlockN,
                                                    v_reg[last_stage_id * WARP_N * WARP_K / (32 * 32)]);
            }
            if constexpr (!UseCompactLds) {
            #pragma unroll
            for(int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                #pragma unroll
                for(int seq_idx = 0; seq_idx < (WARP_K / 32); ++seq_idx) {
                    #pragma unroll
                    for(int head_dim_idx = 0; head_dim_idx < (WARP_N / 32); ++head_dim_idx) {
                            inline_ds_read2_b32_no_wait_bytes(precompute_v_lds_offset[vec_idx],
                                v_reg[last_stage_id * WARP_N * WARP_K / (32 * 32) +
                                      head_dim_idx * (WARP_K / 32) + seq_idx][vec_idx].u64, NEXT_DWORD_OFFSET);
                        }
                    }
                }
            }

            vec4_Element<Element> v_vgprs[(32 * WARP_N) / (32 * 32)][2];
            {
                constexpr int min_tile_k = 0;
                vec4_Element<Element> p_vgprs[2];
                for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                    p_vgprs[min_tile_m] = make_vec4_f16(
                        p_reg[1][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[1][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[1][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 1],
                        p_reg[1][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 1]
                   );
                }
                asm volatile("s_setprio 1");
                asm volatile("s_waitcnt lgkmcnt(2)");
                if constexpr (UseCompactLds) {
                    mixed_prefill_raw_v_cast_half<0>(v_reg[last_stage_id * WARP_N * WARP_K / (32 * 32)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                    #pragma unroll
                    for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                        #pragma unroll
                        for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                            int v_tile_id = last_stage_id * WARP_N * WARP_K / (32 * 32) + n_idx * (WARP_K / 32) + k_idx;
                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n] = vec4_Element<Element>{
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[1][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[1][min_tile_n]
                            };
                        }
                    }
                }
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                        #pragma unroll
                        for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                            #pragma unroll
                            for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                #pragma unroll
                                for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                    int pv_tile_id = (kHeadDimV / kBlockN - 1) * (WARP_M / 32) * (kBlockN / 32) + n_idx * (WARP_M / 32) + m_idx;
                                    pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32 =
                                        flash::mmac<Element, ElementAccum>(
                                            p_vgprs[min_tile_m],
                                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n],
                                            pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
                asm volatile("s_setprio 0");
            }
            // ping-pang buffer
            {
                constexpr int min_tile_k = 1;
                vec4_Element<Element> p_vgprs[2];
                for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                    p_vgprs[min_tile_m] = make_vec4_f16(
                        p_reg[1][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[1][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[1][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 1],
                        p_reg[1][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 1]
                   );
                }
                asm volatile("s_setprio 1");
                asm volatile("s_waitcnt lgkmcnt(0)");
                if constexpr (UseCompactLds) {
                    mixed_prefill_raw_v_cast_half<1>(v_reg[last_stage_id * WARP_N * WARP_K / (32 * 32)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                    #pragma unroll
                    for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                        #pragma unroll
                        for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                            int v_tile_id = last_stage_id * WARP_N * WARP_K / (32 * 32) + n_idx * (WARP_K / 32) + k_idx;
                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n] = vec4_Element<Element>{
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[1][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[1][min_tile_n]
                            };
                        }
                    }
                }
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                        #pragma unroll
                        for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                            #pragma unroll
                            for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                #pragma unroll
                                for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                    int pv_tile_id = (kHeadDimV / kBlockN - 1) * (WARP_M / 32) * (kBlockN / 32) + n_idx * (WARP_M / 32) + m_idx;
                                    pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32 =
                                        flash::mmac<Element, ElementAccum>(
                                            p_vgprs[min_tile_m],
                                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n],
                                            pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
                asm volatile("s_setprio 0");
                asm volatile("s_barrier ; sync before load in the coming round");
            }
        }
    }

    // 第 3 阶段的主循环
    if constexpr (kBlockK >= 96) {

        if constexpr (STAGES == 2) stage_id ^= 1;
        constexpr int N_LOOP_START = (STAGES == 2) ? 1: 0;
        for(int n_loop = N_LOOP_START; n_loop < (kHeadDimV / kBlockN); n_loop++) {

            int v_block_buffer_load_global_offset = n_loop * kBlockN;
            for(int load = 0, warp_loop = WARP_ID; load < V_LOAD_REQUESTS; warp_loop += WARP_NUM, ++load) {
                int v_warp_buffer_load_k_id = warp_loop / (kBlockN / 32);
                int s_offset = v_block_buffer_load_global_offset / 2;
                int seqlen_pos = v_lane_seq_k_idx + v_warp_buffer_load_k_id * READ_ONCE_LINES + 2 * WARP_K;
                if constexpr (not Is_even_MN) {
                    seqlen_pos = min(seqlen_pos, max_seq_kv_offset - 1);
                }
                int v_offset = (v_lane_headdim_n_idx * READ_ELEMENT_COUNT + seqlen_pos * seqlen_v_stride) / 2;
                int v_lds_offset = v_warp_buffer_load_k_id * READ_ONCE_COUNT / 2;
                constexpr int sequence_base = 2 * WARP_K;
                if constexpr (UseCompactLds) {
                    mixed_prefill_buffer_load_32x32_raw_lds<WARP_NUM, false>(
                        v_lds, gV, stage_id * WARP_K * kBlockN, v_block_buffer_load_global_offset, sequence_base,
                        seqlen_v_stride, max_seq_kv_offset, WARP_ID);
                } else {
                BUFFER_LOAD_FUNC(v_lds + stage_id * WARP_K * kBlockN, gV, v_lds_offset, s_offset, v_offset);
            }
            }

            if constexpr (STAGES == 2) stage_id ^= 1;

            int precompute_v_lds_offset[4];
            vec2_Element<Element> *v_lds_v2fp16 =  (vec2_Element<Element> *)(v_lds);
            // lds -> vgpr use ds_read_m; right matrix
            for(int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                for(int seq_idx = 0; seq_idx < (WARP_K / 32); ++seq_idx) {
                    for(int head_dim_idx = 0; head_dim_idx < (WARP_N / 32); ++head_dim_idx) {
                        precompute_v_lds_offset[vec_idx] = reinterpret_cast<size_t>(v_lds_v2fp16) + (stage_id * WARP_K * kBlockN + seq_idx * 32 * kBlockN + head_dim_idx * 32 * 32 + vec_idx * 8 * 32 + v_ds_read_offset) * 2;
                    }
                }
            }

            __builtin_amdgcn_sched_barrier(0);
            #ifdef USE_PINGPANG_BUFFER
                if constexpr (STAGES == 2) {
                    buffer_load_lds_dwordx1_wait<V_LOAD_REQUESTS>();
                } else if constexpr (STAGES == 1) {
                    buffer_load_lds_dwordx1_wait<0>();
                }
            #else
                buffer_load_lds_dwordx1_wait<0>();
            #endif
            __builtin_amdgcn_sched_barrier(0);

            if constexpr (UseCompactLds) {
                mixed_prefill_raw_lds_v_issue<false>(v_lds, stage_id * WARP_K * kBlockN,
                                                    v_reg[stage_id * WARP_N * WARP_K / (32 * 32)]);
            }
            if constexpr (!UseCompactLds) {
            #pragma unroll
            for(int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                #pragma unroll
                for(int seq_idx = 0; seq_idx < (WARP_K / 32); ++seq_idx) {
                    #pragma unroll
                    for(int head_dim_idx = 0; head_dim_idx < (WARP_N / 32); ++head_dim_idx) {
                            inline_ds_read2_b32_no_wait_bytes(precompute_v_lds_offset[vec_idx],
                                v_reg[stage_id * WARP_N * WARP_K / (32 * 32) +
                                      head_dim_idx * (WARP_K / 32) + seq_idx][vec_idx].u64, NEXT_DWORD_OFFSET);
                        }
                    }
                }
            }

            vec4_Element<Element> v_vgprs[(32 * WARP_N) / (32 * 32)][2];
            {
                constexpr int min_tile_k = 0;
                vec4_Element<Element> p_vgprs[2];
                for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                    p_vgprs[min_tile_m] = make_vec4_f16(
                        p_reg[2][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[2][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[2][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 1],
                        p_reg[2][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 1]
                   );
                }
                asm volatile("s_setprio 1");
                asm volatile("s_waitcnt lgkmcnt(2)");
                if constexpr (UseCompactLds) {
                    mixed_prefill_raw_v_cast_half<0>(v_reg[stage_id * WARP_N * WARP_K / (32 * 32)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                    #pragma unroll
                    for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                        #pragma unroll
                        for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                            int v_tile_id = stage_id * WARP_N * WARP_K / (32 * 32) + n_idx * (WARP_K / 32) + k_idx;
                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n] = vec4_Element<Element>{
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[1][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[1][min_tile_n]
                            };
                        }
                    }
                }
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                        #pragma unroll
                        for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                            #pragma unroll
                            for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                #pragma unroll
                                for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                    int n_loop_idx = (STAGES == 2) ? n_loop - 1: n_loop;
                                    int pv_tile_id = n_loop_idx * (WARP_M / 32) * (kBlockN / 32) + n_idx * (WARP_M / 32) + m_idx;
                                    pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32 =
                                        flash::mmac<Element, ElementAccum>(
                                            p_vgprs[min_tile_m],
                                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n],
                                            pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
                asm volatile("s_setprio 0");
            }
            {
                constexpr int min_tile_k = 1;
                vec4_Element<Element> p_vgprs[2];
                for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                    p_vgprs[min_tile_m] = make_vec4_f16(
                        p_reg[2][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[2][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[2][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 1],
                        p_reg[2][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 1]
                   );
                }
                asm volatile("s_setprio 1");
                asm volatile("s_waitcnt lgkmcnt(0)");
                if constexpr (UseCompactLds) {
                    mixed_prefill_raw_v_cast_half<1>(v_reg[stage_id * WARP_N * WARP_K / (32 * 32)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                    #pragma unroll
                    for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                        #pragma unroll
                        for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                            int v_tile_id = stage_id * WARP_N * WARP_K / (32 * 32) + n_idx * (WARP_K / 32) + k_idx;
                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n] = vec4_Element<Element>{
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[1][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[1][min_tile_n]
                            };
                        }
                    }
                }
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                        #pragma unroll
                        for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                            #pragma unroll
                            for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                #pragma unroll
                                for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                    int n_loop_idx = (STAGES == 2) ? n_loop - 1: n_loop;
                                    int pv_tile_id = n_loop_idx * (WARP_M / 32) * (kBlockN / 32) + n_idx * (WARP_M / 32) + m_idx;
                                    pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32 =
                                        flash::mmac<Element, ElementAccum>(
                                            p_vgprs[min_tile_m],
                                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n],
                                            pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
                asm volatile("s_setprio 0");
                asm volatile("s_barrier ; sync before load in the coming round");
            }
        }
    }


    last_stage_id = stage_id ^ 1;

    // 先把第 4 阶段的 load 指令发下去
    if constexpr (kBlockK >= 128) {
        // stage_id = 0;
        if constexpr (STAGES == 2) {
            int n_loop = 0;
            int v_block_buffer_load_global_offset = n_loop * kBlockN;
            for(int load = 0, warp_loop = WARP_ID; load < V_LOAD_REQUESTS; warp_loop += WARP_NUM, ++load) {
                int v_warp_buffer_load_k_id = warp_loop / (kBlockN / 32);
                int s_offset = v_block_buffer_load_global_offset / 2;
                int seqlen_pos = v_lane_seq_k_idx + v_warp_buffer_load_k_id * READ_ONCE_LINES + 3 * WARP_K;
                if constexpr (not Is_even_MN) {
                    seqlen_pos = min(seqlen_pos, max_seq_kv_offset - 1);
                }
                int v_offset = (v_lane_headdim_n_idx * READ_ELEMENT_COUNT + seqlen_pos * seqlen_v_stride) / 2;
                int v_lds_offset = v_warp_buffer_load_k_id * READ_ONCE_COUNT / 2;
                constexpr int sequence_base = 3 * WARP_K;
                if constexpr (UseCompactLds) {
                    mixed_prefill_buffer_load_32x32_raw_lds<WARP_NUM, false>(
                        v_lds, gV, stage_id * WARP_K * kBlockN, v_block_buffer_load_global_offset, sequence_base,
                        seqlen_v_stride, max_seq_kv_offset, WARP_ID);
                } else {
                BUFFER_LOAD_FUNC(v_lds + stage_id * WARP_K * kBlockN, gV, v_lds_offset, s_offset, v_offset);
            }
        }
    }
    }

    // 等待第 3 阶段的最后一波数据回来做计算
    if constexpr (kBlockK >= 96) {
        if constexpr (STAGES == 2) {
            // 在 wait 之前计算一些 ds_read 需要的下标
            // stage_id ^= 1;
            int precompute_v_lds_offset[4];
            vec2_Element<Element> *v_lds_v2fp16 =  (vec2_Element<Element> *)(v_lds);
            for(int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                for(int seq_idx = 0; seq_idx < (WARP_K / 32); ++seq_idx) {
                    for(int head_dim_idx = 0; head_dim_idx < (WARP_N / 32); ++head_dim_idx) {
                        precompute_v_lds_offset[vec_idx] = reinterpret_cast<size_t>(v_lds_v2fp16) + (last_stage_id * WARP_K * kBlockN + seq_idx * 32 * kBlockN + head_dim_idx * 32 * 32 + vec_idx * 8 * 32 + v_ds_read_offset) * 2;
                    }
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            if constexpr (kBlockK >= 128) {
                buffer_load_lds_dwordx1_wait<V_LOAD_REQUESTS>();
            } else {
                buffer_load_lds_dwordx1_wait<0>();
            }
            __builtin_amdgcn_sched_barrier(0);

            if constexpr (UseCompactLds) {
                mixed_prefill_raw_lds_v_issue<false>(v_lds, last_stage_id * WARP_K * kBlockN,
                                                    v_reg[last_stage_id * WARP_N * WARP_K / (32 * 32)]);
            }
            if constexpr (!UseCompactLds) {
            #pragma unroll
            for(int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                #pragma unroll
                for(int seq_idx = 0; seq_idx < (WARP_K / 32); ++seq_idx) {
                    #pragma unroll
                    for(int head_dim_idx = 0; head_dim_idx < (WARP_N / 32); ++head_dim_idx) {
                            inline_ds_read2_b32_no_wait_bytes(precompute_v_lds_offset[vec_idx],
                                v_reg[last_stage_id * WARP_N * WARP_K / (32 * 32) +
                                      head_dim_idx * (WARP_K / 32) + seq_idx][vec_idx].u64, NEXT_DWORD_OFFSET);
                        }
                    }
                }
            }

            vec4_Element<Element> v_vgprs[(32 * WARP_N) / (32 * 32)][2];
            {
                constexpr int min_tile_k = 0;
                vec4_Element<Element> p_vgprs[2];
                for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                    p_vgprs[min_tile_m] = make_vec4_f16(
                        p_reg[2][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[2][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[2][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 1],
                        p_reg[2][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 1]
                   );
                }
                asm volatile("s_setprio 1");
                asm volatile("s_waitcnt lgkmcnt(2)");
                if constexpr (UseCompactLds) {
                    mixed_prefill_raw_v_cast_half<0>(v_reg[last_stage_id * WARP_N * WARP_K / (32 * 32)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                    #pragma unroll
                    for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                        #pragma unroll
                        for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                            int v_tile_id = last_stage_id * WARP_N * WARP_K / (32 * 32) + n_idx * (WARP_K / 32) + k_idx;
                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n] = vec4_Element<Element>{
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[1][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[1][min_tile_n]
                            };
                        }
                    }
                }
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                        #pragma unroll
                        for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                            #pragma unroll
                            for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                #pragma unroll
                                for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                    int pv_tile_id = (kHeadDimV / kBlockN - 1) * (WARP_M / 32) * (kBlockN / 32) + n_idx * (WARP_M / 32) + m_idx;
                                    pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32 =
                                        flash::mmac<Element, ElementAccum>(
                                            p_vgprs[min_tile_m],
                                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n],
                                            pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
                asm volatile("s_setprio 0");
            }
            // ping-pang buffer
            {
                constexpr int min_tile_k = 1;
                vec4_Element<Element> p_vgprs[2];
                for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                    p_vgprs[min_tile_m] = make_vec4_f16(
                        p_reg[2][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[2][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[2][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 1],
                        p_reg[2][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 1]
                   );
                }
                asm volatile("s_setprio 1");
                asm volatile("s_waitcnt lgkmcnt(0)");
                if constexpr (UseCompactLds) {
                    mixed_prefill_raw_v_cast_half<1>(v_reg[last_stage_id * WARP_N * WARP_K / (32 * 32)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                    #pragma unroll
                    for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                        #pragma unroll
                        for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                            int v_tile_id = last_stage_id * WARP_N * WARP_K / (32 * 32) + n_idx * (WARP_K / 32) + k_idx;
                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n] = vec4_Element<Element>{
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[1][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[1][min_tile_n]
                            };
                        }
                    }
                }
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                        #pragma unroll
                        for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                            #pragma unroll
                            for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                #pragma unroll
                                for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                    int pv_tile_id = (kHeadDimV / kBlockN - 1) * (WARP_M / 32) * (kBlockN / 32) + n_idx * (WARP_M / 32) + m_idx;
                                    pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32 =
                                        flash::mmac<Element, ElementAccum>(
                                            p_vgprs[min_tile_m],
                                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n],
                                            pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
                asm volatile("s_setprio 0");
                asm volatile("s_barrier ; sync before load in the coming round");
            }
        }
    }

    // 第 4 阶段的主循环
    if constexpr (kBlockK >= 128) {

        if constexpr (STAGES == 2) stage_id ^= 1;
        constexpr int N_LOOP_START = (STAGES == 2) ? 1: 0;
        for(int n_loop = N_LOOP_START; n_loop < (kHeadDimV / kBlockN); n_loop++) {

            int v_block_buffer_load_global_offset = n_loop * kBlockN;

            for(int load = 0, warp_loop = WARP_ID; load < V_LOAD_REQUESTS; warp_loop += WARP_NUM, ++load) {
                int v_warp_buffer_load_k_id = warp_loop / (kBlockN / 32);
                int s_offset = v_block_buffer_load_global_offset / 2;
                int seqlen_pos = v_lane_seq_k_idx + v_warp_buffer_load_k_id * READ_ONCE_LINES + 3 * WARP_K;
                if constexpr (not Is_even_MN) {
                    seqlen_pos = min(seqlen_pos, max_seq_kv_offset - 1);
                }
                int v_offset = (v_lane_headdim_n_idx * READ_ELEMENT_COUNT + seqlen_pos * seqlen_v_stride) / 2;
                int v_lds_offset = v_warp_buffer_load_k_id * READ_ONCE_COUNT / 2;
                constexpr int sequence_base = 3 * WARP_K;
                if constexpr (UseCompactLds) {
                    mixed_prefill_buffer_load_32x32_raw_lds<WARP_NUM, false>(
                        v_lds, gV, stage_id * WARP_K * kBlockN, v_block_buffer_load_global_offset, sequence_base,
                        seqlen_v_stride, max_seq_kv_offset, WARP_ID);
                } else {
                BUFFER_LOAD_FUNC(v_lds + stage_id * WARP_K * kBlockN, gV, v_lds_offset, s_offset, v_offset);
            }
            }

            if constexpr (STAGES == 2) stage_id ^= 1;

            int precompute_v_lds_offset[4];
            vec2_Element<Element> *v_lds_v2fp16 =  (vec2_Element<Element> *)(v_lds);
            // lds -> vgpr use ds_read_m; right matrix
            for(int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                for(int seq_idx = 0; seq_idx < (WARP_K / 32); ++seq_idx) {
                    for(int head_dim_idx = 0; head_dim_idx < (WARP_N / 32); ++head_dim_idx) {
                        precompute_v_lds_offset[vec_idx] = reinterpret_cast<size_t>(v_lds_v2fp16) + (stage_id * WARP_K * kBlockN + seq_idx * 32 * kBlockN + head_dim_idx * 32 * 32 + vec_idx * 8 * 32 + v_ds_read_offset) * 2;
                    }
                }
            }

            __builtin_amdgcn_sched_barrier(0);
            #ifdef USE_PINGPANG_BUFFER
                if constexpr (STAGES == 2) {
                    buffer_load_lds_dwordx1_wait<V_LOAD_REQUESTS>();
                } else if constexpr (STAGES == 1) {
                    buffer_load_lds_dwordx1_wait<0>();
                }
            #else
                buffer_load_lds_dwordx1_wait<0>();
            #endif
            __builtin_amdgcn_sched_barrier(0);


            if constexpr (UseCompactLds) {
                mixed_prefill_raw_lds_v_issue<false>(v_lds, stage_id * WARP_K * kBlockN,
                                                    v_reg[stage_id * WARP_N * WARP_K / (32 * 32)]);
            }
            if constexpr (!UseCompactLds) {
            #pragma unroll
            for(int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                #pragma unroll
                for(int seq_idx = 0; seq_idx < (WARP_K / 32); ++seq_idx) {
                    #pragma unroll
                    for(int head_dim_idx = 0; head_dim_idx < (WARP_N / 32); ++head_dim_idx) {
                            inline_ds_read2_b32_no_wait_bytes(precompute_v_lds_offset[vec_idx],
                                v_reg[stage_id * WARP_N * WARP_K / (32 * 32) +
                                      head_dim_idx * (WARP_K / 32) + seq_idx][vec_idx].u64, NEXT_DWORD_OFFSET);
                        }
                    }
                }
            }

            vec4_Element<Element> v_vgprs[(32 * WARP_N) / (32 * 32)][2];
            {
                constexpr int min_tile_k = 0;
                vec4_Element<Element> p_vgprs[2];
                for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                    p_vgprs[min_tile_m] = make_vec4_f16(
                        p_reg[3][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[3][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[3][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 1],
                        p_reg[3][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 1]
                   );
                }
                asm volatile("s_setprio 1");
                asm volatile("s_waitcnt lgkmcnt(2)");
                if constexpr (UseCompactLds) {
                    mixed_prefill_raw_v_cast_half<0>(v_reg[stage_id * WARP_N * WARP_K / (32 * 32)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                    #pragma unroll
                    for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                        #pragma unroll
                        for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                            int v_tile_id = stage_id * WARP_N * WARP_K / (32 * 32) + n_idx * (WARP_K / 32) + k_idx;
                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n] = vec4_Element<Element>{
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[1][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[1][min_tile_n]
                            };
                        }
                    }
                }
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                        #pragma unroll
                        for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                            #pragma unroll
                            for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                #pragma unroll
                                for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                    int n_loop_idx = (STAGES == 2) ? n_loop - 1: n_loop;
                                    int pv_tile_id = n_loop_idx * (WARP_M / 32) * (kBlockN / 32) + n_idx * (WARP_M / 32) + m_idx;
                                    pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32 =
                                        flash::mmac<Element, ElementAccum>(
                                            p_vgprs[min_tile_m],
                                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n],
                                            pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
                asm volatile("s_setprio 0");
            }
            {
                constexpr int min_tile_k = 1;
                vec4_Element<Element> p_vgprs[2];
                for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                    p_vgprs[min_tile_m] = make_vec4_f16(
                        p_reg[3][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[3][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[3][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 1],
                        p_reg[3][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 1]
                   );
                }
                asm volatile("s_setprio 1");
                asm volatile("s_waitcnt lgkmcnt(0)");
                if constexpr (UseCompactLds) {
                    mixed_prefill_raw_v_cast_half<1>(v_reg[stage_id * WARP_N * WARP_K / (32 * 32)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                    #pragma unroll
                    for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                        #pragma unroll
                        for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                            int v_tile_id = stage_id * WARP_N * WARP_K / (32 * 32) + n_idx * (WARP_K / 32) + k_idx;
                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n] = vec4_Element<Element>{
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[1][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[1][min_tile_n]
                            };
                        }
                    }
                }
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                        #pragma unroll
                        for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                            #pragma unroll
                            for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                #pragma unroll
                                for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                    int n_loop_idx = (STAGES == 2) ? n_loop - 1: n_loop;
                                    int pv_tile_id = n_loop_idx * (WARP_M / 32) * (kBlockN / 32) + n_idx * (WARP_M / 32) + m_idx;
                                    pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32 =
                                        flash::mmac<Element, ElementAccum>(
                                            p_vgprs[min_tile_m],
                                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n],
                                            pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
                asm volatile("s_setprio 0");
                asm volatile("s_barrier ; sync before load in the coming round");
            }
        }
    }

    // 先把 load K 数据的指令发下去
    if constexpr (PREFETCH_K) {
        Is_even_MN
            ? prefetch_k_to_lds<kHeadDim, kBlockK, kBlockN, WARP_NUM, WARP_N, Element, Is_even_MN, 2, InputElement>(
                  gK, k_lds, WARP_ID, seqlen_k_stride)
            : prefetch_k_to_lds<kHeadDim, kBlockK, kBlockN, WARP_NUM, WARP_N, Element, Is_even_MN, 2, InputElement>(
                  gK, k_lds, WARP_ID, seqlen_k_stride, max_seq_kv_offset);
    }

    // 等待第 4 阶段的最后一波数据回来做计算
    if constexpr (kBlockK >= 128) {
        if constexpr (STAGES == 2) {
            // 在 wait 之前计算一些 ds_read 需要的下标
            stage_id ^= 1;
            int precompute_v_lds_offset[4];
            vec2_Element<Element> *v_lds_v2fp16 =  (vec2_Element<Element> *)(v_lds);
            for(int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                for(int seq_idx = 0; seq_idx < (WARP_K / 32); ++seq_idx) {
                    for(int head_dim_idx = 0; head_dim_idx < (WARP_N / 32); ++head_dim_idx) {
                        precompute_v_lds_offset[vec_idx] = reinterpret_cast<size_t>(v_lds_v2fp16) + (stage_id * WARP_K * kBlockN + seq_idx * 32 * kBlockN + head_dim_idx * 32 * 32 + vec_idx * 8 * 32 + v_ds_read_offset) * 2;
                    }
                }
            }
            if constexpr (PREFETCH_K) {
                constexpr int k_lds_load_num  = (WARP_N * kBlockN) / (4 * 32);
                constexpr int K_LOAD_REQUESTS = k_lds_load_num / WARP_NUM;
                buffer_load_lds_dwordx1_wait<K_LOAD_REQUESTS>();
            } else {
                buffer_load_lds_dwordx1_wait<0>();
            }
            if constexpr (UseCompactLds) {
                mixed_prefill_raw_lds_v_issue<false>(v_lds, stage_id * WARP_K * kBlockN,
                                                    v_reg[stage_id * WARP_N * WARP_K / (32 * 32)]);
            }

            if constexpr (!UseCompactLds) {
            #pragma unroll
            for(int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                #pragma unroll
                for(int seq_idx = 0; seq_idx < (WARP_K / 32); ++seq_idx) {
                    #pragma unroll
                    for(int head_dim_idx = 0; head_dim_idx < (WARP_N / 32); ++head_dim_idx) {
                            inline_ds_read2_b32_no_wait_bytes(precompute_v_lds_offset[vec_idx],
                                v_reg[stage_id * WARP_N * WARP_K / (32 * 32) +
                                      head_dim_idx * (WARP_K / 32) + seq_idx][vec_idx].u64, NEXT_DWORD_OFFSET);
                        }
                    }
                }
            }

            vec4_Element<Element> v_vgprs[(32 * WARP_N) / (32 * 32)][2];
            {
                constexpr int min_tile_k = 0;
                vec4_Element<Element> p_vgprs[2];
                for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                    p_vgprs[min_tile_m] = make_vec4_f16(
                        p_reg[3][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[3][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[3][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 1],
                        p_reg[3][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 1]
                   );
                }
                asm volatile("s_setprio 1");
                asm volatile("s_waitcnt lgkmcnt(2)");
                if constexpr (UseCompactLds) {
                    mixed_prefill_raw_v_cast_half<0>(v_reg[stage_id * WARP_N * WARP_K / (32 * 32)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                    #pragma unroll
                    for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                        #pragma unroll
                        for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                            int v_tile_id = stage_id * WARP_N * WARP_K / (32 * 32) + n_idx * (WARP_K / 32) + k_idx;
                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n] = vec4_Element<Element>{
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[1][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[1][min_tile_n]
                            };
                        }
                    }
                }
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                        #pragma unroll
                        for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                            #pragma unroll
                            for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                #pragma unroll
                                for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                    int pv_tile_id = (kHeadDimV / kBlockN - 1) * (WARP_M / 32) * (kBlockN / 32) + n_idx * (WARP_M / 32) + m_idx;
                                    pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32 =
                                        flash::mmac<Element, ElementAccum>(
                                            p_vgprs[min_tile_m],
                                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n],
                                            pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
                asm volatile("s_setprio 0");
            }
            // ping-pang buffer
            {
                constexpr int min_tile_k = 1;
                vec4_Element<Element> p_vgprs[2];
                for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                    p_vgprs[min_tile_m] = make_vec4_f16(
                        p_reg[3][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[3][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 0],
                        p_reg[3][0 * 2 + min_tile_m].f16[min_tile_k * 2 + 1],
                        p_reg[3][1 * 2 + min_tile_m].f16[min_tile_k * 2 + 1]
                   );
                }
                asm volatile("s_setprio 1");
                asm volatile("s_waitcnt lgkmcnt(0)");
                if constexpr (UseCompactLds) {
                    mixed_prefill_raw_v_cast_half<1>(v_reg[stage_id * WARP_N * WARP_K / (32 * 32)]);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                    #pragma unroll
                    for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                        #pragma unroll
                        for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                            int v_tile_id = stage_id * WARP_N * WARP_K / (32 * 32) + n_idx * (WARP_K / 32) + k_idx;
                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n] = vec4_Element<Element>{
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][0 + min_tile_k * 2].f16x2[1][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[0][min_tile_n],
                                v_reg[v_tile_id][1 + min_tile_k * 2].f16x2[1][min_tile_n]
                            };
                        }
                    }
                }
                #pragma unroll
                for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                    #pragma unroll
                    for(int k_idx = 0; k_idx < (WARP_K / 32); ++k_idx) {
                        #pragma unroll
                        for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                            #pragma unroll
                            for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                                #pragma unroll
                                for(int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                                    int pv_tile_id = (kHeadDimV / kBlockN - 1) * (WARP_M / 32) * (kBlockN / 32) + n_idx * (WARP_M / 32) + m_idx;
                                    pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32 =
                                        flash::mmac<Element, ElementAccum>(
                                            p_vgprs[min_tile_m],
                                            v_vgprs[n_idx * (WARP_K / 32) + k_idx][/*min_tile_k * 2 + */min_tile_n],
                                            pv_reg[pv_tile_id][min_tile_n * 2 + min_tile_m].f32);
                                }
                            }
                        }
                    }
                }
                asm volatile("s_setprio 0");
                asm volatile("s_barrier ; sync before load in the coming round");
            }
        }
    }
}

template<bool PREFETCH_K, int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N,
         int STAGES, typename Element, typename ElementAccum, bool Is_even_MN, typename InputElement=Element,
         int Mtile = (WARP_M / 32 > 0) ? (WARP_M / 32) : 1>
__forceinline__ __device__ void pv_gemm_prefetch_k_gfx936_vperm(
        vec4_uint gV,
        vec4_uint gK,
        Element* v_lds,
        Element* k_lds,
        union_vec2_f16x2<Element> p_reg[Mtile * (kBlockK / 32)][4],
        vec4_Accum<ElementAccum> pv_reg[(kHeadDimV / kBlockN) * Mtile * (kBlockN / 32)][4],
        int WARP_ID,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int max_seq_kv_offset=-1) {

    // Here kBlockN is the 32-key PV slice; kBlockK is the full QK key block.
    static_assert(kBlockN == 32, "gfx936 PV gemm expects 32-key slices");
    static_assert(kBlockK >= 32 && kBlockK % 32 == 0);
    static_assert(WARP_M % 16 == 0, "gfx936 PV gemm expects WARP_M % 16 == 0");
    static_assert(WARP_N == 32, "gfx936 PV gemm expects WARP_N == 32");
    static_assert(kHeadDimV >= 32 && kHeadDimV % 32 == 0);
    static_assert(sizeof(Element) == 2);

    constexpr int kSlices = kBlockK / 32;
    constexpr int kVTiles = kHeadDimV / 32;
    constexpr int kVTileElements = 32 * 32;
    constexpr int kVSliceElements = 32 * kHeadDimV;
    constexpr int kPipelineStages = (STAGES >= 2) ? 2 : 1;
    static_assert(kVTiles == (kHeadDimV / kBlockN) * Mtile * (kBlockN / 32));

    const int lane_id = threadIdx.x & 63;
    
    // Two stages: the caller preloads V slice 0. One stage: PV loads every slice.
    #pragma unroll
    for (int slice = 0; slice < kSlices; ++slice) {
        if constexpr (!Is_even_MN) {
            // Skip unloaded V slices: P=0 cannot suppress stale LDS NaNs.
            if (slice * 32 >= max_seq_kv_offset) {
                break;
            }
        }
        if constexpr (kPipelineStages == 1) {
            if (slice > 0) {
                flash::wait_lds_data_arrived<true>();
            }
            if (slice == 0) {
                issue_v_slice_gfx936<kHeadDim, kHeadDimV, kBlockM, kBlockN, kBlockK, WARP_M, WARP_N, STAGES, 0, Element, Is_even_MN, InputElement>(
                    gV, v_lds, WARP_ID, seqlen_v_stride, max_seq_kv_offset);
            } else {
                const int v_remaining = max_seq_kv_offset - slice * 32;
                issue_v_slice_gfx936<kHeadDim, kHeadDimV, kBlockM, kBlockN, kBlockK, WARP_M, WARP_N, STAGES, 1, Element, Is_even_MN, InputElement>(
                    gV, v_lds, WARP_ID, seqlen_v_stride, v_remaining);
            }
        }

        // Wait for the current V slice before any DS read.
        flash::wait_buffer_data_arrived<true>(0);

        if constexpr (kPipelineStages == 2) {
            if (slice + 1 < kSlices) {
                // The barrier above completes all DS reads before stage reuse.
                Element* next_v_stage = v_lds + ((slice + 1) % kPipelineStages) * kVSliceElements;
                const int next_v_remaining = max_seq_kv_offset - (slice + 1) * 32;
                issue_v_slice_gfx936<kHeadDim, kHeadDimV, kBlockM, kBlockN, kBlockK, WARP_M, WARP_N, STAGES, 1, Element, Is_even_MN, InputElement>(
                    gV, next_v_stage, WARP_ID, seqlen_v_stride, next_v_remaining);
            }
        }

        Element* v_stage = v_lds + (slice % kPipelineStages) * kVSliceElements;
        

        const int lane_id_and_15 = lane_id & 15;
        const int lane_id_shfr_4 = lane_id >> 4;
        const int v_lane_group = lane_id_shfr_4 * 32;
        const int lane_head_group = (lane_id_and_15 >> 2) + ((lane_id_and_15 & 3) << 2);
        const int v_lds_lane_base = (int)(reinterpret_cast<size_t>(v_stage) + (v_lane_group + lane_head_group * 2) * sizeof(Element));

        // Double-buffer V tiles to overlap DS reads with packing and MMACs.
        union_vec2_f16x2<Element> v_reg[2][4];

        // Precompute addresses so the four ds_read2 instructions issue consecutively.
        int v_lds_addr[4];
        #pragma unroll
        for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
            v_lds_addr[vec_idx] = v_lds_lane_base + vec_idx * 32 * 8 * (int)sizeof(Element);
        }
        #pragma unroll
        for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
            inline_ds_read2_b32_no_wait_bytes(v_lds_addr[vec_idx], v_reg[0][vec_idx].u64, 64);
        }
        __builtin_amdgcn_sched_barrier(0);

        #pragma unroll
        for (int head_tile32 = 0; head_tile32 < kVTiles; ++head_tile32) {
            const int v_buf = head_tile32 & 1;
            const int next_tile = head_tile32 + 1;

            // The current tile's four ds_read2 requests are oldest.
            flash::wait_lds_data_arrived<false>(0);

            if (next_tile < kVTiles) {
                const int next_buf = v_buf ^ 1;

                #pragma unroll
                for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                    v_lds_addr[vec_idx] += kVTileElements * (int)sizeof(Element);
                }
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                    inline_ds_read2_b32_no_wait_bytes(v_lds_addr[vec_idx], v_reg[next_buf][vec_idx].u64, 64);
                }
            }
            __builtin_amdgcn_sched_barrier(0);

            asm volatile("s_setprio 1");
            // Zip paired-key dwords into per-head MMAC fragments:
            //   perm(..., 0x05040100) -> {k,h}, {k+1,h}
            //   perm(..., 0x07060302) -> {k,h+1}, {k+1,h+1}
            // Preserve two source dwords until their final perm reads.
            #pragma unroll
            for (int panel = 0; panel < 2; ++panel) {
                union_vec2_f16x2<Element>& frag_h  = v_reg[v_buf][panel * 2 + 0];
                union_vec2_f16x2<Element>& frag_h1 = v_reg[v_buf][panel * 2 + 1];

                const uint32_t k1_h_h1 = frag_h.i32[1];    // keys k+1, heads h/h+1
                const uint32_t k3_h_h1 = frag_h1.i32[0];   // next key pair, heads h/h+1
                frag_h1.i32[0] = __builtin_amdgcn_perm(k1_h_h1, frag_h.i32[0],  0x07060302u);
                frag_h.i32[1]  = __builtin_amdgcn_perm(frag_h1.i32[1], k3_h_h1, 0x05040100u);
                frag_h.i32[0]  = __builtin_amdgcn_perm(k1_h_h1, frag_h.i32[0],  0x05040100u);
                frag_h1.i32[1] = __builtin_amdgcn_perm(frag_h1.i32[1], k3_h_h1, 0x07060302u);
            }
            // Issue four independent C MMACs before the next K panel.
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                #pragma unroll
                for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    #pragma unroll
                    for (int min_tile_m = 0; min_tile_m < WARP_M / 16; ++min_tile_m) {
                        pv_reg[head_tile32][min_tile_n * 2 + min_tile_m].f32 = flash::mmac<Element, ElementAccum>(
                            p_reg[slice][min_tile_m + min_tile_k * 2].f16x4,
                            v_reg[v_buf][min_tile_k * 2 + min_tile_n].f16x4,
                            pv_reg[head_tile32][min_tile_n * 2 + min_tile_m].f32);
                    }
                }
            }
            asm volatile("s_setprio 0");
        }
    }
    if constexpr (STAGES >= 2) {
        flash::wait_all_warp_arrived();
    }
    __builtin_amdgcn_sched_barrier(0);
}

// gfx936 PV: stream 32-key V slices through double-buffered LDS.
template<bool PREFETCH_K, int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N,
         int STAGES, typename Element, typename ElementAccum, bool Is_even_MN, typename InputElement=Element,
         int Mtile = (WARP_M / 32 > 0) ? (WARP_M / 32) : 1, int MaskWaitCount = 0,
         int PhysicalHeadDimV=kHeadDimV>
__forceinline__ __device__ void pv_gemm_prefetch_k_gfx936(
        vec4_uint gV,
        vec4_uint gK,
        Element* v_lds,
        Element* k_lds,
        union_vec2_f16x2<Element> p_reg[Mtile * (kBlockK / 32)][4],
        vec4_Accum<ElementAccum> pv_reg[(kHeadDimV / kBlockN) * Mtile * (kBlockN / 32)][4],
        int WARP_ID,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int max_seq_kv_offset=-1) {

    // Here kBlockN is the 32-key PV slice; kBlockK is the full QK key block.
    static_assert(kBlockN == 32, "gfx936 PV gemm expects 32-key slices");
    static_assert(kBlockK >= 32 && kBlockK % 32 == 0);
    static_assert(WARP_M % 16 == 0, "gfx936 PV gemm expects WARP_M % 16 == 0");
    static_assert(WARP_N == 32, "gfx936 PV gemm expects WARP_N == 32");
    static_assert(kHeadDimV >= 32 && kHeadDimV % 32 == 0);
    static_assert(sizeof(Element) == 2);

    constexpr int kSlices = kBlockK / 32;
    constexpr int kVTiles = kHeadDimV / 32;
    constexpr int kVTileElements = 32 * 32;
    constexpr int kVSliceElements = 32 * kHeadDimV;
    constexpr int kPipelineStages = (STAGES >= 2) ? 2 : 1;
    static_assert(kVTiles == (kHeadDimV / kBlockN) * Mtile * (kBlockN / 32));

    const int lane_id = threadIdx.x & 63;
    // Two stages: the caller preloads V slice 0. One stage: PV loads every slice.
    #pragma unroll
    for (int slice = 0; slice < kSlices; ++slice) {
        if constexpr (!Is_even_MN) {
            // Skip unloaded V slices: P=0 cannot suppress stale LDS NaNs.
            if (slice * 32 >= max_seq_kv_offset) {
                break;
            }
        }
        if constexpr (kPipelineStages == 1) {
            if (slice > 0) {
                flash::wait_lds_data_arrived<true>();
            }
            if (slice == 0) {
                issue_v_slice_gfx936<kHeadDim, kHeadDimV, kBlockM, kBlockN, kBlockK, WARP_M, WARP_N, STAGES, 0, Element, Is_even_MN, InputElement, /*PlainKeyOrder=*/true, PhysicalHeadDimV>(
                    gV, v_lds, WARP_ID, seqlen_v_stride, max_seq_kv_offset);
            } else {
                const int v_remaining = max_seq_kv_offset - slice * 32;
                issue_v_slice_gfx936<kHeadDim, kHeadDimV, kBlockM, kBlockN, kBlockK, WARP_M, WARP_N, STAGES, 1, Element, Is_even_MN, InputElement, /*PlainKeyOrder=*/true, PhysicalHeadDimV>(
                    gV, v_lds, WARP_ID, seqlen_v_stride, v_remaining);
            }
        }

        // Wait for V before DS reads; leave only the next mask tile VMEM pending.
        if (slice == 0) {
            flash::wait_buffer_data_arrived<true>(MaskWaitCount);
        } else {
            flash::wait_buffer_data_arrived<true>(0);
        }

        if constexpr (kPipelineStages == 2) {
            if (slice + 1 < kSlices) {
                // The barrier above completes all DS reads before stage reuse.
                Element* next_v_stage = v_lds + ((slice + 1) % kPipelineStages) * kVSliceElements;
                const int next_v_remaining = max_seq_kv_offset - (slice + 1) * 32;
                issue_v_slice_gfx936<kHeadDim, kHeadDimV, kBlockM, kBlockN, kBlockK, WARP_M, WARP_N, STAGES, 1, Element, Is_even_MN, InputElement, /*PlainKeyOrder=*/true, PhysicalHeadDimV>(
                    gV, next_v_stage, WARP_ID, seqlen_v_stride, next_v_remaining);
            }
        }

        Element* v_stage = v_lds + (slice % kPipelineStages) * kVSliceElements;

        // Double-buffer V key halves; each four-dword union holds two MMAC fragments.
        union_vec4_f16x2<Element> v_frag[2][2];

        auto issue_m32x16_group = [&](int head_tile32, int buf) {
            #pragma unroll
            for (int key_half = 0; key_half < 2; ++key_half) {
                const int tile_byte_offset = head_tile32 * kVTileElements * (int)sizeof(Element) + key_half * 16 * 32 * (int)sizeof(Element);
                const int lds_addr = (int)(reinterpret_cast<size_t>(v_stage) + tile_byte_offset + lane_id * 16);
                inline_ds_read_m32x16_b16_alt(lds_addr, v_frag[buf][key_half].f16x8);
            }
        };

        issue_m32x16_group(0, 0);

        #pragma unroll
        for (int head_tile32 = 0; head_tile32 < kVTiles; ++head_tile32) {
            const int cur_buf = head_tile32 & 1;
            const bool has_next = head_tile32 + 1 < kVTiles;

            if (has_next) {
                issue_m32x16_group(head_tile32 + 1, cur_buf ^ 1);
                flash::wait_lds_data_arrived<false>(2);
            } else {
                flash::wait_lds_data_arrived<false>(0);
            }

            asm volatile("s_setprio 1");

            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                #pragma unroll
                for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    #pragma unroll
                    for (int min_tile_m = 0; min_tile_m < WARP_M / 16; ++min_tile_m) {
                        pv_reg[head_tile32][min_tile_n * 2 + min_tile_m].f32 = flash::mmac<Element, ElementAccum>(
                            p_reg[slice][min_tile_m + min_tile_k * 2].f16x4,
                            v_frag[cur_buf][min_tile_k].f16x4[min_tile_n],
                            pv_reg[head_tile32][min_tile_n * 2 + min_tile_m].f32);
                    }
                }
            }
            asm volatile("s_setprio 0");
        }
    }

    if constexpr (STAGES >= 2) {
        flash::wait_all_warp_arrived();
    }
    __builtin_amdgcn_sched_barrier(0);
}

namespace flash {
template<int kBlockN, int kBlockK, int WARP_M, typename Element, bool Is_even_MN>
__forceinline__ __device__ void prefix_prefill_hdim512_16x64_prefetch_v_to_lds(
        vec4_uint gV,
        Element* v_lds,
        const int warp_id,
        const int lane_id,
        const int v_row_stride,
        const int max_seq_k_offset,
        const int d_loop) {
    static_assert(kBlockN == 64);
    static_assert(kBlockK == 32);
    static_assert(WARP_M == 16);

    const int row_raw = warp_id * WARP_M + (lane_id >> 2);
    const int row = Is_even_MN ? row_raw : min(row_raw, max_seq_k_offset - 1);
    const int col = d_loop * kBlockK + (lane_id & 3) * 8;
    const int lds_offset = row_raw * kBlockK + (lane_id & 3) * 8;
    safe_inline_buffer_load_dwordx4_lds<Element, 1>(
        v_lds, gV, lds_offset, 0, row * v_row_stride + col);
}

template<int kHeadDimV, int kBlockN, int kBlockK, int WARP_M, typename Element, typename ElementAccum, bool Is_even_MN>
__forceinline__ __device__ void prefix_prefill_hdim512_16x64_pv(
        vec4_uint gV,
        Element* v_lds,
        union_vec2_f16x2<Element> p_reg[kBlockN / 16],
        vec4_Accum<ElementAccum> acc_o[kHeadDimV / 16],
        const int warp_id,
        const int lane_id,
        const int v_row_stride,
        const int max_seq_k_offset) {
    static_assert(kHeadDimV == 512);
    static_assert(kBlockN == 64);
    static_assert(kBlockK == 32);
    static_assert(WARP_M == 16);

    #pragma unroll
    for (int d_loop = 0; d_loop < kHeadDimV / kBlockK; ++d_loop) {
        prefix_prefill_hdim512_16x64_prefetch_v_to_lds<kBlockN, kBlockK, WARP_M, Element, Is_even_MN>(
            gV, v_lds, warp_id, lane_id, v_row_stride, max_seq_k_offset, d_loop);
        wait_buffer_data_arrived<true>(0);

        #pragma unroll
        for (int n_loop = 0; n_loop < kBlockN / 16; ++n_loop) {
            union_vec4_f16x2<Element> v_regs;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int v_load_offset = n_loop * 16 * kBlockK + i * 4 * kBlockK + (lane_id >> 4) * kBlockK + (lane_id & 15) * 2;
                v_regs.f16x2[i] = *reinterpret_cast<vec2_Element<Element>*>(v_lds + v_load_offset);
            }
            union_vec4_f16x2<Element> v_composed;
            v_composed.f16x4[0] = make_vec4_f16<Element>(
                v_regs.f16[0], v_regs.f16[2], v_regs.f16[4], v_regs.f16[6]);
            v_composed.f16x4[1] = make_vec4_f16<Element>(
                v_regs.f16[1], v_regs.f16[3], v_regs.f16[5], v_regs.f16[7]);

            acc_o[d_loop * 2 + 0].f32 = mmac<Element, ElementAccum>(
                p_reg[n_loop].f16x4, v_composed.f16x4[0], acc_o[d_loop * 2 + 0].f32);
            acc_o[d_loop * 2 + 1].f32 = mmac<Element, ElementAccum>(
                p_reg[n_loop].f16x4, v_composed.f16x4[1], acc_o[d_loop * 2 + 1].f32);
        }
        wait_all_warp_arrived();
    }
}

} // namespace flash

__forceinline__ __device__ int hdim16_v_head_dim_shuffle(const int index) {
    // Same 4x4 column permutation used by the Hdim16 K prefetch.
    return (index & 3) * 4 + (index >> 2);
}

template<int kHeadDimV, typename Element>
__forceinline__ __device__ void hdim16_issue_v_reads(
        Element *v_lds,
        const int load_idx,
        const int lane_id,
        uint32_t (&v_half)[4]) {
    static_assert(kHeadDimV == 16);

    const int head_dim = hdim16_v_head_dim_shuffle(lane_id & 15);
    const int tile_base = load_idx * 16 * kHeadDimV;

    #pragma unroll
    for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
        const int lds_offset = (tile_base + vec_idx * 16 * 4 + head_dim + (lane_id & ~0xF)) * sizeof(Element);
        inline_ds_read_b16_no_wait_bytes(reinterpret_cast<size_t>(v_lds) + lds_offset, v_half[vec_idx]);
    }
}

template<typename Element>
__forceinline__ __device__ union_vec2_f16x2<Element> hdim16_pack_v_fragment(
        const uint32_t (&v_half)[4]) {
    union_vec2_f16x2<Element> v_frag;
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx946__) || defined(__gfx92a__)
    v_frag.i32[0] = __builtin_amdgcn_perm(v_half[1], v_half[0], 0x05040100u);
    v_frag.i32[1] = __builtin_amdgcn_perm(v_half[3], v_half[2], 0x05040100u);
#else
    v_frag.i32[0] = (v_half[0] & 0xffffu) | (v_half[1] << 16);
    v_frag.i32[1] = (v_half[2] & 0xffffu) | (v_half[3] << 16);
#endif
    return v_frag;
}

// Hdim16 PV GEMM: P[(WARP_M / 32) * (kBlockN / 32)][4] x V[kBlockN][kHeadDimV].
// V has already been issued by qk_gemm_prefetch_v_hdim16.
template<bool PREFETCH_K, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK,
         int WARP_M, int WARP_N, typename Element, typename ElementAccum,
         bool Is_even_MN>
__forceinline__ __device__ void pv_gemm_prefetch_k_hdim16(
        vec4_uint gV,
        vec4_uint gK,
        Element* v_lds,
        Element* k_lds,
        union_vec2_f16x2<Element> p_reg[(WARP_M / 32) * (kBlockN / 32)][4],
        vec4_Accum<ElementAccum> pv_reg[(kHeadDimV / 16) * (WARP_M / 32)][2],
        int WARP_ID,
        int seqlen_k_stride,
        int seqlen_v_stride,
        int max_seq_kv_offset=-1,
        bool prefetch_next_k=false) {
    static_assert(kBlockK == 16, "hdim16 PV GEMM requires kBlockK == 16");
    static_assert(kBlockN % 32 == 0, "hdim16 PV GEMM requires kBlockN aligned to 32");
    static_assert(WARP_M % 32 == 0, "hdim16 PV GEMM requires WARP_M aligned to 32");
    static_assert(WARP_N == 32, "hdim16 PV GEMM uses a 32-wide score tile");
    static_assert(kHeadDimV == 16, "hdim16 PV GEMM currently supports one V tile");

    constexpr int WARP_NUM = kBlockM / WARP_M;
    constexpr int kRowsPerLoad = 16;
    constexpr int kLoadsPerNTile = WARP_N * kHeadDimV / (64 * 4); // 2
    constexpr int kNTiles = kBlockN / WARP_N;
    constexpr int kTotalLoads = kNTiles * kLoadsPerNTile;
    constexpr int kLoadsPerWarp = kTotalLoads / WARP_NUM;
    static_assert(kBlockM % WARP_M == 0);
    static_assert(WARP_N * kHeadDimV % (64 * 4) == 0);
    static_assert(kLoadsPerNTile * kRowsPerLoad == WARP_N);
    static_assert(kTotalLoads >= WARP_NUM);
    static_assert(kTotalLoads % WARP_NUM == 0);
    static_assert(kLoadsPerWarp > 0);

    const int lane_id = threadIdx.x & 63;
    uint32_t v_half[2][4];

    // Prime the register pipeline with the first V tile.
    if (WARP_ID == 0) {
        buffer_load_lds_dwordx1_wait_nosync<kLoadsPerWarp - 1>();
    }
    flash::wait_all_warp_arrived();
    hdim16_issue_v_reads<kHeadDimV, Element>(v_lds, 0, lane_id, v_half[0]);

    // Each load is issued by the wave with the same id. The current tile's
    // packing hides the next buffer load, while its MMAC hides the next reads.
    #pragma unroll
    for (int load_idx = 0; load_idx < kTotalLoads; ++load_idx) {
        const int cur = load_idx & 1;
        flash::wait_lds_data_arrived<false>(0);

        const union_vec2_f16x2<Element> v_frag = hdim16_pack_v_fragment<Element>(v_half[cur]);

        if (load_idx + 1 < kTotalLoads) {
            const int next_idx = load_idx + 1;
            const int next_batch = next_idx / WARP_NUM;
            const int next_producer = next_idx - next_batch * WARP_NUM;
            if (WARP_ID == next_producer) {
                vmcnt_wait_nosync(kLoadsPerWarp - 1 - next_batch);
            }
            flash::wait_all_warp_arrived();

            hdim16_issue_v_reads<kHeadDimV, Element>(v_lds, next_idx, lane_id, v_half[cur ^ 1]);
        }

        // The last V ds_read is complete, so K can start filling its own LDS
        // region while the final PV MMAC runs.
        if constexpr (PREFETCH_K) {
            if (prefetch_next_k && load_idx + 1 == kTotalLoads) {
                if constexpr (Is_even_MN) {
                    prefetch_k_to_lds_hdim16<kBlockK, kBlockN, kBlockK, WARP_NUM, WARP_N, Element, Is_even_MN>(gK, k_lds, WARP_ID, seqlen_k_stride);
                } else {
                    prefetch_k_to_lds_hdim16<kBlockK, kBlockN, kBlockK, WARP_NUM, WARP_N, Element, Is_even_MN>(gK, k_lds, WARP_ID, seqlen_k_stride, max_seq_kv_offset - kBlockN);
                }
            }
        }

        const int n_idx = load_idx / kLoadsPerNTile;
        const int min_tile_n = load_idx - n_idx * kLoadsPerNTile;
        #pragma unroll
        for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
            pv_reg[0][min_tile_m].f32 = flash::mmac<Element, ElementAccum>(p_reg[n_idx][min_tile_n * 2 + min_tile_m].f16x4, v_frag.f16x4, pv_reg[0][min_tile_m].f32);
        }
        __builtin_amdgcn_sched_barrier(0);
    }

}
