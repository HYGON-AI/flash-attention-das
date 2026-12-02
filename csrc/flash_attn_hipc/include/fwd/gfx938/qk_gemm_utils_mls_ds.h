// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once
#include "intrinsic_mls_ds.h"


template<typename Fragment>
__forceinline__ __device__ void read_q_matrix_mls_ds_wait(
        const int lds_offset, Fragment& first_fragment, Fragment& second_fragment) {
    // Keep the wait inside asm so compiler spills cannot consume pending Q reads.
#if defined(__gfx938__)
    asm volatile(
        "s_mov_b32 m0, %2\n\t"
        "s_nop 0\n\t"
        "ds_read_matrix_trans_format %0, m0 offset:0 element:0x2 row:0x2 col:0x1 alt:0x0\n\t"
        "ds_read_matrix_trans_format %1, m0 offset:1024 element:0x2 row:0x2 col:0x1 alt:0x0\n\t"
        "s_waitcnt lgkmcnt(0)\n\t"
        "s_barrier\n"
        : "=v"(first_fragment), "=v"(second_fragment)
        : "s"(lds_offset)
        : "memory", "m0");
#elif defined(__gfx946__) || defined(__gfx92a__)
    asm volatile(
        "s_nop 0\n\t"
        "ds_read_matrix_trans_format %0, %2 offset:0 element:0x2 row:0x2 col:0x1 alt:0x0\n\t"
        "ds_read_matrix_trans_format %1, %2 offset:1024 element:0x2 row:0x2 col:0x1 alt:0x0\n\t"
        "s_waitcnt lgkmcnt(0)\n\t"
        "s_barrier\n"
        : "=v"(first_fragment), "=v"(second_fragment)
        : "s"(lds_offset)
        : "memory");
#endif
}

template<int kHeadDim, int kBlockM, int kBlockK, int WARP_M, typename Element, bool Is_even_MN, bool SynchronizeQRead=false>
__forceinline__ __device__ void  prefetch_q_to_vgpr_mls_ds(
        vec4_uint q_ptr,
        Element* q_lds,
        union_vec4_f16x2<Element> q_reg[(kHeadDim / kBlockK) * (WARP_M * kBlockK) / (32 * 32) * 2],
        int warp_id,
        int seqlen_q_stride,
        int max_seq_q_offset=0) {

    // 编译期可知变量
    constexpr int WARP_NUM        = kBlockM / WARP_M;
    constexpr int Q_LDS_LOAD_NUM  = kBlockM * kBlockK / (32 * 32);
    constexpr int Q_LOAD_REQUESTS = Q_LDS_LOAD_NUM / WARP_NUM;
    constexpr int ELEMENT_BYTES   = sizeof(Element);

    // LDS 起始地址
    int q_lds_base = reinterpret_cast<size_t>(q_lds);
    flash::wait_lds_data_arrived<true>(0);

    // MLS
    vec4_uint q_srsrc;
    q_srsrc[2] = seqlen_q_stride; // stride
    q_srsrc[3] = 0;

    int stage_id = 0;
    {
        int k_loop = 0;
        *(uint64_t*)&q_srsrc = VA_LIMIT_BITS(*(uint64_t*)&q_ptr + (k_loop * kBlockK + warp_id * 32 * seqlen_q_stride) * ELEMENT_BYTES);
        if constexpr (true) {
            int nm_filter = inline_min_max<0, 32>(32 * warp_id + 32 - max_seq_q_offset);
            q_srsrc[3] = max_seq_q_offset % kBlockM == 0 ? 0: nm_filter << 8; // set only once
        }
        int lds_offset = (stage_id * kBlockM * kBlockK + warp_id * 32 * 32) * ELEMENT_BYTES;
        inline_matrix_load_32x32_b16_lds_trans<0, 1>(q_lds, q_srsrc, lds_offset, 0);
    }

    stage_id ^= 1;
    #pragma unroll
    for(int k_loop = 1; k_loop < (kHeadDim / kBlockK); ++k_loop) {
        *(uint64_t*)&q_srsrc = VA_LIMIT_BITS(*(uint64_t*)&q_ptr + (k_loop * kBlockK + warp_id * 32 * seqlen_q_stride) * ELEMENT_BYTES);
        if constexpr (true) {
            int nm_filter = inline_min_max<0, 32>(32 * warp_id + 32 - max_seq_q_offset);
            q_srsrc[3] = max_seq_q_offset % kBlockM == 0 ? 0: nm_filter << 8; // set only once
        }
        int lds_offset = (stage_id * kBlockM * kBlockK + warp_id * 32 * 32) * ELEMENT_BYTES;
        inline_matrix_load_32x32_b16_lds_trans<0, 1>(q_lds, q_srsrc, lds_offset, 0);

        stage_id ^= 1;
        // DS
        buffer_load_lds_dwordx1_wait<Q_LOAD_REQUESTS>();
        __builtin_amdgcn_sched_barrier(0);

        int lds_load_offset = q_lds_base + (stage_id * kBlockM * kBlockK + warp_id * 32 * 32) * ELEMENT_BYTES;
        if constexpr (SynchronizeQRead) {
            read_q_matrix_mls_ds_wait(lds_load_offset, q_reg[(k_loop - 1) * 2].f16, q_reg[(k_loop - 1) * 2 + 1].f16);
        } else {
        #ifdef __gfx938__
            DS_READ_MATRIX_32X32_B16(lds_load_offset, q_reg[(k_loop - 1) * 2].f16, q_reg[(k_loop - 1) * 2 + 1].f16, true);
        #elif defined(__gfx946__) || defined(__gfx92a__)
            DS_READ_MATRIX_32X32_B16_GFX946(lds_load_offset, q_reg[(k_loop - 1) * 2].f16, q_reg[(k_loop - 1) * 2 + 1].f16, true);
        #endif
        }
        // __syncthreads();
        if constexpr (!SynchronizeQRead) { flash::wait_lds_data_arrived<true>(0); }
    }

    {
        stage_id ^= 1;
        // DS
        buffer_load_lds_dwordx1_wait<0>();
        __builtin_amdgcn_sched_barrier(0);
        constexpr int k_loop = kHeadDim / kBlockK - 1;
        int lds_load_offset = q_lds_base + (stage_id * kBlockM * kBlockK + warp_id * 32 * 32) * ELEMENT_BYTES;
        if constexpr (SynchronizeQRead) {
            read_q_matrix_mls_ds_wait(lds_load_offset, q_reg[k_loop * 2].f16, q_reg[k_loop * 2 + 1].f16);
        } else {
        #ifdef __gfx938__
            DS_READ_MATRIX_32X32_B16(lds_load_offset, q_reg[k_loop * 2].f16, q_reg[k_loop * 2 + 1].f16, true);
        #elif defined(__gfx946__) || defined(__gfx92a__)
            DS_READ_MATRIX_32X32_B16_GFX946(lds_load_offset, q_reg[k_loop * 2].f16, q_reg[k_loop * 2 + 1].f16, true);
        #endif
        }
    }
    __builtin_amdgcn_s_waitcnt(0);
    // __syncthreads();
    if constexpr (!SynchronizeQRead) { flash::wait_lds_data_arrived<true>(0); }
}




template<int kHeadDim, int kBlockN, int kBlockK, int WARP_NUM, int WARP_N, typename Element, bool Is_even_MN>
__forceinline__ __device__ void prefetch_k_to_lds_mls_ds(
        vec4_uint k_ptr,
        Element* k_lds,
        int warp_id,
        int seqlen_k_stride,
        int max_seq_k_offset=0) {
    constexpr int kHeadDim_ = (kHeadDim == 192) ? 128 : kHeadDim;
    constexpr int ELEMENT_BYTES = sizeof(Element);

    int stage_id = 0;
    int n_loop   = 0;
    int k_load   = 0;
    // MLS
    vec4_uint k_srsrc;
    k_srsrc[2] = seqlen_k_stride;  // stride
    if constexpr (true) {
        int nm_filter = inline_min_max<0, 32>(n_loop * WARP_N + 32 - max_seq_k_offset);
        if constexpr (kHeadDim == 192) {
            *(uint64_t*)&k_srsrc = VA_LIMIT_BITS(*(uint64_t*)&k_ptr + (n_loop * WARP_N * seqlen_k_stride + warp_id * 32 + k_load * 32 * WARP_NUM) * ELEMENT_BYTES);
        } else {
            *(uint64_t*)&k_srsrc = VA_LIMIT_BITS(*(uint64_t*)&k_ptr + (n_loop * WARP_N * seqlen_k_stride + warp_id * 32) * ELEMENT_BYTES);
        }
        k_srsrc[3] = max_seq_k_offset % kBlockN == 0x0 ? 0: nm_filter << 8;
    }
    int lds_offset = (stage_id * WARP_N * kHeadDim_ + warp_id * 32 * 32) * ELEMENT_BYTES;
    flash::wait_all_warp_arrived();
    inline_matrix_load_32x32_b16_lds_trans<0, 0>(k_lds, k_srsrc, lds_offset, 0);

}

