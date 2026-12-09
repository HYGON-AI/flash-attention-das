// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once
#include "hip/hip_runtime.h"
#include "hip/hip_fp16.h"
#include "static_switch.h"
#include "pv_gemm_utils.h"

template <bool CrossWave, typename ComputeElement>
__forceinline__ __device__ void mixed_prefill_raw_lds_qk_to_bf16_regs(
    ComputeElement *const shared_addr, const int lds_tile_offset, union_vec4_f16x2<ComputeElement> output[2]) {
    static_assert(std::is_same_v<ComputeElement, BFloat16>);
    if constexpr (CrossWave) {
        __syncthreads();
    }

    constexpr int kRawRowBytes = 32;
    const int lane_id = threadIdx.x & 63;
    const int row_group = (lane_id & 15) >> 1;
    const int row_in_group = (lane_id & 1) * 2;
    const int col_pair = ((lane_id >> 4) & 1) * 8 + lane_id / 32;
    const int tile_addr = reinterpret_cast<size_t>(shared_addr) + lds_tile_offset;
    uint32_t raw[2][4];

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int row = row_group * 4 + row_in_group + i;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            inline_ds_read_b16_no_wait_bytes(tile_addr + row * kRawRowBytes + (col_pair + j * 2) * 2, raw[i][j]);
        }
    }
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)\n" : : : "memory");
    __builtin_amdgcn_sched_barrier(0);

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            reinterpret_cast<uint32_t *>(&output[i])[j] = e5m2x2_to_bf16x2(static_cast<uint16_t>(raw[i][j]));
        }
    }
}

template <bool CrossWave, typename ComputeElement>
__forceinline__ __device__ void mixed_prefill_raw_lds_qk_issue(ComputeElement *const shared_addr,
                                                               const int lds_tile_offset,
                                                               union_vec4_f16x2<ComputeElement> output[2]) {
    static_assert(std::is_same_v<ComputeElement, BFloat16>);
    if constexpr (CrossWave) {
        __syncthreads();
    }

    constexpr int kRawRowBytes = 32;
    const int lane_id = threadIdx.x & 63;
    const int row_group = (lane_id & 15) >> 1;
    const int row_in_group = (lane_id & 1) * 2;
    const int col_pair = ((lane_id >> 4) & 1) * 8 + lane_id / 32;
    const int tile_addr = reinterpret_cast<size_t>(shared_addr) + lds_tile_offset;

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = row_group * 4 + row_in_group + i;
            inline_ds_read_b16_no_wait_bytes(tile_addr + row * kRawRowBytes + (col_pair + j * 2) * 2,
                                             reinterpret_cast<uint32_t *>(&output[i])[j]);
        }
    }
}

template <int Half, typename ComputeElement>
__forceinline__ __device__ void mixed_prefill_raw_qk_cast_half(union_vec4_f16x2<ComputeElement> output[2]) {
    static_assert(std::is_same_v<ComputeElement, BFloat16>);
    static_assert(Half == 0 || Half == 1);
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t *const word = &reinterpret_cast<uint32_t *>(&output[Half])[j];
        *word = e5m2x2_to_bf16x2(static_cast<uint16_t>(*word));
    }
    __builtin_amdgcn_sched_barrier(0);
}

template<int kHeadDim, int kBlockM, int kBlockK, int WARP_M, typename Element, bool Is_even_MN,
         typename InputElement=Element>
__forceinline__ __device__ void  prefetch_q_to_vgpr(
        vec4_uint gQ,
        Element* q_lds,
        vec2_Element<Element> q_reg[(kHeadDim / kBlockK) * (WARP_M * kBlockK) / (32 * 32) * 2][4],
        int WARP_ID,
        int seqlen_q_stride,
        int max_seq_q_offset=-1) {

    constexpr int WARP_NUM = kBlockM / WARP_M;
    constexpr int q_lds_load_num = kBlockM * kBlockK / (4 * 32);
    constexpr int Q_LOAD_REQUESTS = q_lds_load_num / WARP_NUM;

    int lane_id             = threadIdx.x & 63; // lane id, 0-63
    int q_lane_m_idx        = ((lane_id >> 4) & 1) * 2 + ((lane_id >> 4) >> 1); // (0, 1, 2, 3) --> (0, 2, 1, 3)
    int q_lane_head_dim_idx = lane_id & 15;

    if constexpr (FwdInputPipeline<InputElement, Element>::kUseCompactLds) {
        static_assert(std::is_same_v<Element, BFloat16>);
        static_assert(kBlockK == 32 && WARP_M == 32);
        constexpr int kTileElements = 32 * 34;
        constexpr int kLoopCount = kHeadDim / kBlockK;
        int raw_stage_id = 0;

        const int q_sequence_base = WARP_ID * 32;
        mixed_prefill_buffer_load_32x32_raw_lds<1, true>(q_lds, gQ, WARP_ID * kTileElements, 0, q_sequence_base,
                                                        seqlen_q_stride, max_seq_q_offset, 0);

#pragma unroll
        for (int k_loop = 0; k_loop < kLoopCount; ++k_loop) {
            if (k_loop + 1 < kLoopCount) {
                const int next_stage_id = raw_stage_id ^ 1;
                const int next_tile_offset = (next_stage_id * WARP_NUM + WARP_ID) * kTileElements;
                mixed_prefill_buffer_load_32x32_raw_lds<1, true>(q_lds, gQ, next_tile_offset, (k_loop + 1) * kBlockK,
                                                                q_sequence_base, seqlen_q_stride, max_seq_q_offset, 0);
            }

            __builtin_amdgcn_sched_barrier(0);
            if (k_loop + 1 < kLoopCount) {
                asm volatile("s_waitcnt vmcnt(1)\n" ::: "memory");
            } else {
                asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
            }
            __builtin_amdgcn_sched_barrier(0);

            const int tile_offset = (raw_stage_id * WARP_NUM + WARP_ID) * kTileElements;
            union_vec4_f16x2<Element> q_fragment[2];
            mixed_prefill_raw_lds_qk_to_bf16_regs<false>(q_lds, tile_offset, q_fragment);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int q_reg_offset = k_loop * 2 + i;
                    reinterpret_cast<uint32_t*>(&q_reg[q_reg_offset][j])[0] =
                        reinterpret_cast<uint32_t*>(&q_fragment[i])[j];
                }
            }
            raw_stage_id ^= 1;
        }
        return;
    }

    int stage_id = 0;
    {
        int k_loop = 0;
        // global->lds, left matrix
        int q_block_buffer_load_global_offset = k_loop * kBlockK;
        const int q_lds_load_num = kBlockM * kBlockK / (4 * 32);
        int q_lds_stage_offset = stage_id * (kBlockM / 32) * (kBlockK / 32) * (32 * 34);

        for(int load = 0,warp_loop = WARP_ID; load < Q_LOAD_REQUESTS; warp_loop += WARP_NUM, ++load) {
            int padding = (warp_loop & 7) * 2; // padding size in shared memory per buffer load, to avoid bank conflict
            int q_warp_buffer_load_m_id = warp_loop & (kBlockM / 4 - 1);
            int q_warp_buffer_load_lds_offset = q_lds_stage_offset + (q_warp_buffer_load_m_id >> 3) * (32 * 34) + (q_warp_buffer_load_m_id & 7) * (4 * 32);
            int s_offset = q_block_buffer_load_global_offset / 2;
            int seqlen_pos = q_warp_buffer_load_m_id * 4 + q_lane_m_idx;
            if constexpr (not Is_even_MN) {
                seqlen_pos = min(seqlen_pos, max_seq_q_offset - 1);
            }
            int v_offset = seqlen_pos * seqlen_q_stride / 2 + q_lane_head_dim_idx;
            int lds_offset = (q_warp_buffer_load_lds_offset + padding) / 2;
            builtin_buffer_load_dword_lds(q_lds, gQ, lds_offset, s_offset, v_offset);
        }
    }
    stage_id ^= 1;
    for(int k_loop = 1; k_loop < (kHeadDim / kBlockK); ++k_loop) {
        // global->lds, left matrix
        int q_block_buffer_load_global_offset = k_loop * kBlockK;
        int q_lds_stage_offset = stage_id * (kBlockM / 32) * (kBlockK / 32) * (32 * 34);
        for(int load = 0,warp_loop = WARP_ID; load < Q_LOAD_REQUESTS; warp_loop += WARP_NUM, ++load) {
            int padding = (warp_loop & 7) * 2; // padding size in shared memory per buffer load, to avoid bank conflict
            int q_warp_buffer_load_m_id = warp_loop & (kBlockM / 4 - 1);
            int q_warp_buffer_load_lds_offset = q_lds_stage_offset + (q_warp_buffer_load_m_id >> 3) * (32 * 34) + (q_warp_buffer_load_m_id & 7) * (4 * 32);
            int s_offset = q_block_buffer_load_global_offset / 2;
            int seqlen_pos = q_warp_buffer_load_m_id * 4 + q_lane_m_idx;
            if constexpr (not Is_even_MN) {
                seqlen_pos = min(seqlen_pos, max_seq_q_offset - 1);
            }
            int v_offset = seqlen_pos * seqlen_q_stride / 2 + q_lane_head_dim_idx;
            int lds_offset = (q_warp_buffer_load_lds_offset + padding) / 2;
            builtin_buffer_load_dword_lds(q_lds, gQ, lds_offset, s_offset, v_offset);
        }

        __builtin_amdgcn_s_waitcnt(0);
        __syncthreads();
        stage_id ^= 1;
        q_lds_stage_offset = stage_id * (kBlockM / 32) * (kBlockK / 32) * (32 * 17);

        vec2_Element<Element> *q_lds_v2fp16 = (vec2_Element<Element> *)(q_lds);
        #pragma unroll
        for(int head_dim_idx = 0; head_dim_idx < (kBlockK / 32); ++head_dim_idx) {
            #pragma unroll
            for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
                #pragma unroll
                for(int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for(int j = 0; j < 4; ++j) {
                        int lds_offset = q_lds_stage_offset + head_dim_idx * kBlockM * 17 + (WARP_ID * (WARP_M / 32) + m_idx) * (32 * 17) + j * 2 + i * 32 + (lane_id & 1) * 16 + ((lane_id & 15) >> 1) * 64 + /*padding*/ ((lane_id & 15) >> 1) + ((lane_id / 16) & 1) * 8 + (lane_id / 32);
                        inline_ds_read_b32_wait(q_lds_v2fp16, lds_offset, q_reg[(k_loop - 1) * (WARP_M * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_M / 32) + m_idx) * 2 + i][j]);
                    }
                }
            }
        }
        __syncthreads();
        // __builtin_amdgcn_sched_barrier(0);
    }

    __builtin_amdgcn_s_waitcnt(0);
    __syncthreads();
    stage_id ^= 1;
    int q_lds_stage_offset = stage_id * (kBlockM / 32) * (kBlockK / 32) * (32 * 17);
    vec2_Element<Element> *q_lds_v2fp16 = (vec2_Element<Element> *)(q_lds);
    #pragma unroll
    for(int head_dim_idx = 0; head_dim_idx < (kBlockK / 32); ++head_dim_idx) {
        #pragma unroll
        for(int m_idx = 0; m_idx < (WARP_M / 32); ++m_idx) {
            #pragma unroll
            for(int i = 0; i < 2; ++i) {
                #pragma unroll
                for(int j = 0; j < 4; ++j) {
                    int lds_offset = q_lds_stage_offset + head_dim_idx * kBlockM * 17 + (WARP_ID * (WARP_M / 32) + m_idx) * (32 * 17) + j * 2 + i * 32 + (lane_id & 1) * 16 + ((lane_id & 15) >> 1) * 64 + /*padding*/ ((lane_id & 15) >> 1) + ((lane_id / 16) & 1) * 8 + (lane_id / 32);
                    inline_ds_read_b32_wait(q_lds_v2fp16, lds_offset, q_reg[((kHeadDim / kBlockK) - 1) * (WARP_M * kBlockK) / (32 * 32) * 2 + (head_dim_idx * (WARP_M / 32) + m_idx) * 2 + i][j]);
                }
            }
        }
    }
    __builtin_amdgcn_sched_barrier(0);
    __builtin_amdgcn_s_waitcnt(0);
    __syncthreads();
    __builtin_amdgcn_sched_barrier(0);
}




template<int kHeadDim, int kBlockN, int kBlockK, int WARP_NUM, int WARP_N, typename Element, bool Is_even_MN,
         int STAGES=2, typename InputElement=Element>
__forceinline__ __device__ void prefetch_k_to_lds(
        vec4_uint gK,
        Element* k_lds,
        int WARP_ID,
        int seqlen_k_stride,
        int max_seq_k_offset=-1) {

    // constexpr int WARP_NUM = kBlockN / WARP_N;
    constexpr int k_lds_load_num  = (WARP_N * kBlockK) / (4 * 32);
    constexpr int K_LOAD_REQUESTS = k_lds_load_num / WARP_NUM;

    int lane_id = threadIdx.x & 63; // lane id, 0-63
    int laneid_shfl_4 = lane_id >> 4;
    int laneid_and_15 = lane_id & 15;
    int qk_lane_m_idx = (laneid_shfl_4 & 1) * 2 + (laneid_shfl_4 >> 1); // (0, 1, 2, 3) --> (0, 2, 1, 3)
    int qk_lane_head_dim_idx = laneid_and_15;

    if constexpr (FwdInputPipeline<InputElement, Element>::kUseCompactLds) {
        static_assert(std::is_same_v<Element, BFloat16>);
        static_assert(kBlockK == 32 && WARP_N == 32);
        constexpr int kTileElements = 32 * 34;
        mixed_prefill_buffer_load_32x32_raw_lds<WARP_NUM, true>(k_lds, gK, 0, 0, 0, seqlen_k_stride, max_seq_k_offset,
                                                               WARP_ID);
        if constexpr (kHeadDim == 128 || kHeadDim == 64) {
            mixed_prefill_buffer_load_32x32_raw_lds<WARP_NUM, true>(
                k_lds, gK, kTileElements, 0, WARP_N, seqlen_k_stride, max_seq_k_offset, WARP_ID);
        }
        __builtin_amdgcn_sched_barrier(0);
        return;
    }

    int stage_id = 0;
    int k_loop   = 0;
    int k_block_buffer_load_global_offset = k_loop * kBlockK;
    int k_lds_stage_offset = stage_id * (WARP_N / 32) * (kBlockK / 32) * (32 * 34);
    for(int load = 0, warp_loop = WARP_ID; load < K_LOAD_REQUESTS; warp_loop += WARP_NUM, ++load) {
        int padding = (warp_loop & 7) * 2; // padding size in shared memory per buffer load, to avoid bank conflict
        int k_warp_buffer_load_n_id = warp_loop & (WARP_N / 4 - 1);
        int k_warp_buffer_load_lds_offset = k_lds_stage_offset + ((k_warp_buffer_load_n_id >> 3) * (32 * 34) + (k_warp_buffer_load_n_id & 7) * (4 * 32));
        int s_offset = k_block_buffer_load_global_offset / 2;
        int seqlen_pos = k_warp_buffer_load_n_id * 4 + qk_lane_m_idx;
        if constexpr (not Is_even_MN) {
            seqlen_pos = min(seqlen_pos, max_seq_k_offset - 1);
        }
        int v_offset = seqlen_pos * seqlen_k_stride / 2 + qk_lane_head_dim_idx;
        int lds_offset = (k_warp_buffer_load_lds_offset + padding) / 2;
        inline_buffer_load_dword_lds(k_lds, gK, lds_offset, s_offset, v_offset);
    }

    __builtin_amdgcn_sched_barrier(0);
    if constexpr (kHeadDim == 128 or kHeadDim == 64) {
        int k_block_buffer_load_global_offset = k_loop * kBlockK;
        int k_lds_stage_offset = (stage_id * STAGES + 1) * (WARP_N / 32) * (kBlockK / 32) * (32 * 34);
        for(int load = 0, warp_loop = WARP_ID; load < K_LOAD_REQUESTS; warp_loop += WARP_NUM, ++load) {
            int padding = (warp_loop & 7) * 2; // padding size in shared memory per buffer load, to avoid bank conflict
            int k_warp_buffer_load_n_id = warp_loop & (WARP_N / 4 - 1);
            int k_warp_buffer_load_lds_offset = k_lds_stage_offset + ((k_warp_buffer_load_n_id >> 3) * (32 * 34) + (k_warp_buffer_load_n_id & 7) * (4 * 32));
            int s_offset = k_block_buffer_load_global_offset / 2;
            int seqlen_pos = k_warp_buffer_load_n_id * 4 + qk_lane_m_idx + WARP_N;
            if constexpr (not Is_even_MN) {
                seqlen_pos = min(seqlen_pos, max_seq_k_offset - 1);
            }
            int v_offset = seqlen_pos * seqlen_k_stride / 2 + qk_lane_head_dim_idx;
            int lds_offset = (k_warp_buffer_load_lds_offset + padding) / 2;
            inline_buffer_load_dword_lds(k_lds, gK, lds_offset, s_offset, v_offset);
        }
    }
    __builtin_amdgcn_sched_barrier(0);
}

// gfx936 Q/K register staging for head dimensions divisible by 32.

template<int kHeadDim, int kBlockM, int kBlockK, int WARP_M, typename Element, bool Is_even_MN,
         typename InputElement=Element, int PhysicalHeadDim=kHeadDim>
__forceinline__ __device__ void prefetch_q_to_vgpr_gfx936(
        vec4_uint gQ,
        Element* q_lds,
        union_vec4_f16x2<Element> q_reg[kHeadDim / kBlockK][WARP_M / 16],
        int WARP_ID,
        int seqlen_q_stride,
        int max_seq_q_offset=-1) {

    static_assert(kBlockK == 32, "gfx936 Q prefetch requires kBlockK == 32");
    static_assert(WARP_M % 16 == 0, "gfx936 Q prefetch requires WARP_M % 16 == 0");
    static_assert(kBlockM % WARP_M == 0, "kBlockM must be divisible by WARP_M");
    static_assert(kHeadDim % kBlockK == 0, "kHeadDim must be divisible by kBlockK");
    static_assert(sizeof(Element) == 2, "gfx936 Q prefetch expects f16/bf16 elements");

    static_assert(PhysicalHeadDim >= 32 && PhysicalHeadDim <= kHeadDim);
    static_assert(PhysicalHeadDim % 8 == 0, "Q tail loads require complete 8-half chunks");
    constexpr int WARP_NUM = kBlockM / WARP_M;

    int lane_id = threadIdx.x & 63; // lane id, 0-63
    const int lane_q_row = lane_id >> 2;
    const int lane_q_head_base = lane_id & 3;

    int stage_id = 0;
    int k_loop = 0;

    const int q_stage_base0 = stage_id * WARP_NUM * WARP_M * 32 + WARP_ID * WARP_M * 32;
    #pragma unroll
    for (int load_id = 0; load_id < WARP_M / 16; ++load_id) {
        int seqlen_pos = WARP_M * WARP_ID + load_id * 16 + lane_q_row;
        if constexpr (not Is_even_MN) {
            seqlen_pos = min(seqlen_pos, max_seq_q_offset - 1);
        }
        const int q_row_local = load_id * 16 + lane_q_row;
        const int lane_q_head = ((lane_q_head_base - (q_row_local >> 1)) & 3) * 8;
        const int offset_v = seqlen_pos * seqlen_q_stride + lane_q_head;
        const int lds_offset = q_stage_base0 + load_id * 32 * 16;
        inline_buffer_load_dwordx4_lds<Element, 1>(q_lds, gQ, lds_offset, 0, offset_v);
    }

    #pragma unroll
    for (k_loop = 1; k_loop < kHeadDim / kBlockK; k_loop++) {
        // Wait for prior DS reads before overwriting the Q stage.
        if (k_loop > 1) {
            flash::wait_lds_data_arrived<false>(0);
        }
        stage_id ^= 1;
        const int q_stage_base = stage_id * WARP_NUM * WARP_M * 32 + WARP_ID * WARP_M * 32;
        const int offset_s = k_loop * kBlockK;
        #pragma unroll
        for (int load_id = 0; load_id < WARP_M / 16; ++load_id) {
            int seqlen_pos = WARP_M * WARP_ID + load_id * 16 + lane_q_row;
            if constexpr (not Is_even_MN) {
                seqlen_pos = min(seqlen_pos, max_seq_q_offset - 1);
            }
            const int q_row_local = load_id * 16 + lane_q_row;
            const int lane_q_head = ((lane_q_head_base - (q_row_local >> 1)) & 3) * 8;
            const int lds_offset = q_stage_base + load_id * 32 * 16;
            if constexpr (PhysicalHeadDim < kHeadDim) {
                const int head_offset = min(offset_s + lane_q_head, PhysicalHeadDim - 8);
                const int offset_v = seqlen_pos * seqlen_q_stride + head_offset;
                inline_buffer_load_dwordx4_lds<Element, 1>(q_lds, gQ, lds_offset, 0, offset_v);
            } else {
                const int offset_v = seqlen_pos * seqlen_q_stride + lane_q_head;
                inline_buffer_load_dwordx4_lds<Element, 1>(q_lds, gQ, lds_offset, offset_s, offset_v);
            }
        }

        int lds_offset = (stage_id ^ 1) * WARP_NUM * WARP_M * 32 + WARP_ID * WARP_M * 32;
        int lds_read_base = reinterpret_cast<size_t>(q_lds) + lds_offset * 2;
        #pragma unroll
        for (int min_tile_m = 0; min_tile_m < WARP_M / 16; min_tile_m++) {
            const int row_local = min_tile_m * 16 + (lane_id & 15);
            const int head_chunk = ((lane_id >> 4) + (row_local >> 1)) & 3;
            int lds_addr = lds_read_base + (row_local * 32 + head_chunk * 8) * 2;

            flash::wait_buffer_data_arrived<false>(WARP_M / 16 * 2 - 1 - min_tile_m);

            __builtin_amdgcn_sched_barrier(0);
            asm volatile("ds_read_b128 %0, %1\n" : "=v"(q_reg[k_loop - 1][min_tile_m].f16x8) : "v"(lds_addr) : );
            __builtin_amdgcn_sched_barrier(0);
        }
    }

    int lds_offset = stage_id * WARP_NUM * WARP_M * 32 + WARP_ID * WARP_M * 32;
    int lds_read_base = reinterpret_cast<size_t>(q_lds) + lds_offset * 2;
    #pragma unroll
    for (int min_tile_m = 0; min_tile_m < WARP_M / 16; min_tile_m++) {
        const int row_local = min_tile_m * 16 + (lane_id & 15);
        const int head_chunk = ((lane_id >> 4) + (row_local >> 1)) & 3;
        int lds_addr = lds_read_base + (row_local * 32 + head_chunk * 8) * 2;

        flash::wait_buffer_data_arrived<false>(WARP_M / 16 - 1 - min_tile_m);

        __builtin_amdgcn_sched_barrier(0);
        asm volatile("ds_read_b128 %0, %1\n" : "=v"(q_reg[k_loop - 1][min_tile_m].f16x8) : "v"(lds_addr) : );
        __builtin_amdgcn_sched_barrier(0);
    }

    flash::wait_lds_data_arrived<true>();
    if constexpr (PhysicalHeadDim < kHeadDim) {
        // Only the final 32-wide group is partial. Wait for all DS reads before
        // modifying their destinations; one predicate covers both M16 fragments.
        static_assert(PhysicalHeadDim > kHeadDim - 32);
        constexpr int last_group = kHeadDim / kBlockK - 1;
        const bool valid_head = last_group * 32 + (lane_id >> 4) * 8 < PhysicalHeadDim;
        #pragma unroll
        for (int m = 0; m < WARP_M / 16; ++m) {
            auto& bits = *reinterpret_cast<vec4_uint*>(&q_reg[last_group][m]);
            #pragma unroll
            for (int word = 0; word < 4; ++word) {
                bits[word] = valid_head ? bits[word] : 0u;
            }
        }
    }
    // q_reg[k_loop][min_tile_m]: row 16*min_tile_m+(lane&15), heads 8*(lane>>4)..+7.
    // Each f16x4 half is one 16x16x16 MMAC A fragment.
}

template<int kHeadDim, int kBlockN, int kBlockK, int WARP_NUM, int WARP_N, typename Element, bool Is_even_MN,
         int STAGES=2, typename InputElement=Element, int PhysicalHeadDim=kHeadDim>
__forceinline__ __device__ void prefetch_k_to_lds_gfx936(
        vec4_uint gK,
        Element* k_lds,
        int WARP_ID,
        int seqlen_k_stride,
        int max_seq_k_offset=-1) {
    static_assert(kBlockK == 32, "gfx936 K prefetch requires kBlockK == 32");
    static_assert(WARP_N == 32, "gfx936 K prefetch expects a 32-key warp tile");
    static_assert(kHeadDim >= 32 && kHeadDim % 32 == 0, "kHeadDim must contain whole 32-head-dim tiles");
    static_assert(!FwdInputPipeline<InputElement, Element>::kUseCompactLds);
    static_assert(sizeof(Element) == 2, "gfx936 K prefetch expects f16/bf16 elements");
    static_assert(kBlockN >= 32 && kBlockN % 32 == 0, "kBlockN must contain whole 32-key slices");
    static_assert(4 % WARP_NUM == 0);
    static_assert(PhysicalHeadDim >= 32 && PhysicalHeadDim <= kHeadDim);
    static_assert(PhysicalHeadDim % 8 == 0);
    
    const int lane_id = threadIdx.x & 63;
    if constexpr(kHeadDim == 128 && WARP_NUM == 4){ // fast route : 4 dwordx4 -> 64x32 tile
        const int lane_seq_offset = (lane_id >> 2);
        const int lane_head_offset_base = (lane_id & 3);
        
        #pragma unroll
        for (int head_tile32 = WARP_ID >> 1; head_tile32 < kHeadDim / kBlockK; head_tile32 += 2) {
            const int key_tile = WARP_ID & 1;
            int lane_head_offset = head_tile32 * 32 + ((lane_head_offset_base - (lane_seq_offset >> 2)) & 3) * 8;
            if constexpr (PhysicalHeadDim < kHeadDim) lane_head_offset = min(lane_head_offset, PhysicalHeadDim - 8);

            int seqlen_pos = key_tile * 4 + (lane_seq_offset >> 2) * 8 + (lane_seq_offset & 3);
            if constexpr (not Is_even_MN) {
                seqlen_pos = min(seqlen_pos, max_seq_k_offset - 1);
            }

            const int lds_offset = (head_tile32 * 4 + key_tile * 2) * 16 * 16;
            const int offset_v = seqlen_pos * seqlen_k_stride + lane_head_offset;

            inline_buffer_load_dwordx4_lds<Element, 1>(k_lds, gK, lds_offset, 0, offset_v);
            
        }
        __builtin_amdgcn_sched_barrier(0);
    } else{ // general route : 4 dwordx2 -> 32x32 tile
        constexpr int kLoadsPerWave = 4 / WARP_NUM;   // 4 key_tiles split across the waves
        const int lane_seq_offset = (lane_id >> 3);
        const int lane_head_offset_base = (lane_id & 7);
        

        #pragma unroll
        for (int head_tile32 = 0; head_tile32 < kHeadDim / kBlockK; ++head_tile32) {
            #pragma unroll
            for (int load_i = 0; load_i < kLoadsPerWave; ++load_i) {
                const int key_tile = WARP_ID + load_i * WARP_NUM;
                int lane_head_offset = head_tile32 * 32 + ((lane_head_offset_base - (lane_seq_offset >> 2) * 2 - (key_tile & 1) * 4) & 7) * 4;
                if constexpr (PhysicalHeadDim < kHeadDim) lane_head_offset = min(lane_head_offset, PhysicalHeadDim - 4);

                int seqlen_pos = (key_tile >> 1) * 4 + (key_tile & 1) * 16 + (lane_seq_offset >> 2) * 8 + (lane_seq_offset & 3);
                if constexpr (not Is_even_MN) {
                    seqlen_pos = min(seqlen_pos, max_seq_k_offset - 1);
                }

                const int lds_offset = (head_tile32 * 4 + key_tile) * 16 * 16;
                const int offset_v = seqlen_pos * seqlen_k_stride + lane_head_offset;

                inline_buffer_load_dwordx2_lds<Element, 1>(k_lds, gK, lds_offset, 0, offset_v);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
    }
    
}

namespace flash {
template<int kHeadDim, int kBlockK, int WARP_M, typename Element, bool Is_even_MN>
__forceinline__ __device__ void prefix_prefill_hdim512_16x64_fetch_q_to_vgpr(
        const Element* q_ptr,
        union_vec4_f16x2<Element> q_regs[kHeadDim / kBlockK],
        const int warp_id,
        const int lane_id,
        const int q_row_stride,
        const int max_seq_q_offset) {
    static_assert(kHeadDim == 512);
    static_assert(kBlockK == 32);
    static_assert(WARP_M == 16);

    const int row_in_block_raw = warp_id * WARP_M + (lane_id & 15);
    const int row_in_block = Is_even_MN ? row_in_block_raw : min(row_in_block_raw, max_seq_q_offset - 1);
    const int col_in_vec = (lane_id >> 4) * 8;
    #pragma unroll
    for (int k_loop = 0; k_loop < kHeadDim / kBlockK; ++k_loop) {
        q_regs[k_loop] = *reinterpret_cast<const union_vec4_f16x2<Element>*>(
            q_ptr + row_in_block * int64_t(q_row_stride) + k_loop * kBlockK + col_in_vec);
    }
}

template<int kBlockN, int kBlockK, int WARP_M, typename Element, bool Is_even_MN>
__forceinline__ __device__ void prefix_prefill_hdim512_16x64_prefetch_k_to_lds(
        vec4_uint gK,
        Element* k_lds,
        const int warp_id,
        const int lane_id,
        const int k_row_stride,
        const int max_seq_k_offset,
        const int k_loop) {
    static_assert(kBlockN == 64);
    static_assert(kBlockK == 32);
    static_assert(WARP_M == 16);

    const int row_raw = warp_id * WARP_M + (lane_id >> 2);
    const int row = Is_even_MN ? row_raw : min(row_raw, max_seq_k_offset - 1);
    const int col = k_loop * kBlockK + (lane_id & 3) * 8;
    const int lds_offset = row_raw * kBlockK + (lane_id & 3) * 8;
    safe_inline_buffer_load_dwordx4_lds<Element, 1>(
        k_lds, gK, lds_offset, 0, row * k_row_stride + col);
}

template<int kHeadDim, int kBlockN, int kBlockK, int WARP_M, typename Element, typename ElementAccum, bool Is_even_MN>
__forceinline__ __device__ void prefix_prefill_hdim512_16x64_qk(
        vec4_uint gK,
        Element* k_lds,
        union_vec4_f16x2<Element> q_regs[kHeadDim / kBlockK],
        vec4_Accum<ElementAccum> s_reg[kBlockN / 16],
        const int warp_id,
        const int lane_id,
        const int k_row_stride,
        const int max_seq_k_offset) {
    static_assert(kHeadDim == 512);
    static_assert(kBlockN == 64);
    static_assert(kBlockK == 32);
    static_assert(WARP_M == 16);

    #pragma unroll
    for (int n_loop = 0; n_loop < kBlockN / 16; ++n_loop) {
        inline_vgpr4_init_zero(s_reg[n_loop]);
    }

    #pragma unroll
    for (int k_loop = 0; k_loop < kHeadDim / kBlockK; ++k_loop) {
        prefix_prefill_hdim512_16x64_prefetch_k_to_lds<kBlockN, kBlockK, WARP_M, Element, Is_even_MN>(
            gK, k_lds, warp_id, lane_id, k_row_stride, max_seq_k_offset, k_loop);
        wait_buffer_data_arrived<true>(0);

        union_vec4_f16x2<Element> k_regs[kBlockN / 16];
        #pragma unroll
        for (int n_loop = 0; n_loop < kBlockN / 16; ++n_loop) {
            const int lds_offset = n_loop * 16 * kBlockK + (lane_id & 15) * kBlockK + (lane_id >> 4) * 8;
            inlineasm_ds_read_b128(reinterpret_cast<size_t>(k_lds + lds_offset), k_regs[n_loop]);
        }
        wait_lds_data_arrived<false>(0);

        #pragma unroll
        for (int n_loop = 0; n_loop < kBlockN / 16; ++n_loop) {
            #pragma unroll
            for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                s_reg[n_loop].f32 = mmac<Element, ElementAccum>(
                    q_regs[k_loop].f16x4[min_tile_k],
                    k_regs[n_loop].f16x4[min_tile_k],
                    s_reg[n_loop].f32);
            }
        }
        wait_all_warp_arrived();
    }
}

} // namespace flash
constexpr int kHdim16PhysicalHeadDim = 16;

template<int kHeadDim, int kBlockM, int kBlockK, int WARP_M, typename Element, bool Is_even_MN,
         typename InputElement=Element>
__forceinline__ __device__ void  prefetch_q_to_vgpr_hdim16(
        vec4_uint gQ,
        Element* q_lds,
        union_vec2_f16x2<Element> q_reg[(kHeadDim / kBlockK) * (WARP_M * kBlockK) / (32 * 16)][2],
        int WARP_ID,
        int seqlen_q_stride,
        int max_seq_q_offset=-1) {

    static_assert(kBlockK == 16, "hdim16 Q prefetch requires kBlockK == 16");
    constexpr int WARP_NUM = kBlockM / WARP_M;
    constexpr int Q_LOAD_REQUESTS = kHeadDim / kBlockK * 2;

    int lane_id = threadIdx.x & 63; // lane id, 0-63

    if constexpr(Q_LOAD_REQUESTS >= 4){
        //TODO：
    }
    else {
        int stage_id = 0;
        int k_loop = 0;
        int lds_offset = stage_id * WARP_NUM * 32 * 16 + WARP_ID * 32 * 16;
        int ldsAddr = reinterpret_cast<size_t>(q_lds) + lds_offset * 2 + lane_id * 8;
        int offset_s = k_loop * kBlockK;
        int seqlen_pos = 32 * WARP_ID + (lane_id & 15);
        if constexpr (not Is_even_MN) {
            seqlen_pos = min(seqlen_pos, max_seq_q_offset - 1);
        }
        int offset_v = seqlen_pos * seqlen_q_stride + (lane_id >> 4) * 4;
        inline_buffer_load_dwordx2_lds<Element, 1>(q_lds,gQ,lds_offset,offset_s,offset_v);

        seqlen_pos = 32 * WARP_ID + 16 + (lane_id & 15);
        if constexpr (not Is_even_MN) {
            seqlen_pos = min(seqlen_pos, max_seq_q_offset - 1);
        }
        offset_v = seqlen_pos * seqlen_q_stride + (lane_id >> 4) * 4;
        lds_offset += 16 * 16;
        inline_buffer_load_dwordx2_lds<Element, 1>(q_lds,gQ,lds_offset,offset_s,offset_v);

        flash::wait_buffer_data_arrived<false>(1);

        __builtin_amdgcn_sched_barrier(0);
        asm volatile("ds_read_b64 %0, %1\n" : "=v"(q_reg[0][0].f16x4) : "v"(ldsAddr) : );
        __builtin_amdgcn_sched_barrier(0);

        ldsAddr += 64 * 8;
        flash::wait_buffer_data_arrived<false>(0);

        __builtin_amdgcn_sched_barrier(0);
        asm volatile("ds_read_b64 %0, %1\n" : "=v"(q_reg[0][1].f16x4) : "v"(ldsAddr) : );
        __builtin_amdgcn_sched_barrier(0);

        flash::wait_lds_data_arrived<true>();
    }


}




template<int kHeadDim, int kBlockN, int kBlockK, int WARP_NUM, int WARP_N, typename Element, bool Is_even_MN,
         int STAGES=2, typename InputElement=Element>
__forceinline__ __device__ void prefetch_k_to_lds_hdim16(
        vec4_uint gK,
        Element* k_lds,
        int WARP_ID,
        int seqlen_k_stride,
        int max_seq_k_offset=-1) {
    static_assert(WARP_N == 32, "hdim16 K prefetch expects a 32-key warp tile");
    static_assert(kBlockN % WARP_N == 0, "kBlockN must be divisible by WARP_N");
    static_assert(!FwdInputPipeline<InputElement, Element>::kUseCompactLds);

    if constexpr (kHeadDim == 16) {
        static_assert(kBlockK == 16, "hdim16 K prefetch requires kBlockK == 16");
        constexpr int kNTiles = kBlockN / WARP_N;
        constexpr int kRowsPerLoad = 16;
        constexpr int kLoadsPerNTile = WARP_N * kBlockK / (64 * 4); // 2
        static_assert(WARP_N * kBlockK % (64 * 4) == 0);
        static_assert(kLoadsPerNTile * kRowsPerLoad == WARP_N);
        constexpr int kTotalLoads = kNTiles * kLoadsPerNTile;

        const int lane_id = threadIdx.x & 63;
        const int lane_id_and_15 = lane_id & 15;
        const int lane_seq_offset = (lane_id_and_15 >> 2) + (lane_id_and_15 & 3) * 4;
        const int lane_head_offset = (lane_id >> 4) * 4;

        // Distribute individual load requests across warps. When WARP_NUM
        // exceeds kTotalLoads, the remaining warps intentionally issue no loads.
        for (int load_idx = WARP_ID; load_idx < kTotalLoads; load_idx += WARP_NUM) {
            const int n_tile = load_idx / kLoadsPerNTile;
            const int load_id = load_idx - n_tile * kLoadsPerNTile;
            const int row_offset = load_id * kRowsPerLoad;
            int seqlen_pos = n_tile * WARP_N + row_offset + lane_seq_offset;
            if constexpr (not Is_even_MN) {
                seqlen_pos = min(seqlen_pos, max_seq_k_offset - 1);
            }
            const int offset_v = seqlen_pos * seqlen_k_stride + lane_head_offset;
            const int lds_offset = n_tile * WARP_N * kBlockK + row_offset * kBlockK;
            inline_buffer_load_dwordx2_lds<Element, 1>(k_lds, gK, lds_offset, 0, offset_v);
        }
        __builtin_amdgcn_sched_barrier(0);
    } else {
        // TODO(large-head-dim): keep the warp's N tile fixed and extend the
        // load requests along the head-dimension direction instead.
        static_assert(kHeadDim == 16, "large-head-dim K prefetch is not implemented");
    }
}
