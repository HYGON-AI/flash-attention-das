// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "prefetch.h"
#include <utility>

template<int K, int BLOCK_M, int BLOCK_K, int WARP_M, typename Element, typename ElementAccum, bool Is_even_MN>
inline __device__ void prefetch_to_vgpr_gfx936(
        vec4_uint k_ptr,
        Element *k_lds,
        union_vec4_f16x2<Element> k_reg[(WARP_M * K) / (32 * 16)],
        const int warp_id,
        int max_seq_k_offset,
        int row_stride) {
    static_assert(sizeof(Element) == 2);
    static_assert(K > 0 && K % 32 == 0);
    static_assert(BLOCK_K == 32);
    static_assert(WARP_M == 32);
    static_assert(BLOCK_M == 4 * WARP_M);

    const int lane_id = threadIdx.x & 63;
    // Each wave owns 32 rows. Four dwordx2 loads fill a 32x32 LDS tile,
    // with a row-dependent column swizzle.
    const int load_lane_row = (lane_id >> 3);
    // One LDS tile for D32; two alternating tiles for larger head dimensions.
    const int warp_lds_base = warp_id * WARP_M * (K == 32 ? 32 : 64);

    {
        const int tile_lds_base = warp_lds_base;
        #pragma unroll
        for (int load = 0; load < 4; ++load) {
            int seqlen_pos = warp_id * WARP_M + load * 8 + load_lane_row;
            if constexpr (!Is_even_MN) {
                seqlen_pos = min(seqlen_pos, max_seq_k_offset - 1);
            }
            const int load_lane_head = (((lane_id & 7) - ((lane_id >> 3) >> 1) * 2) & 7) * 4;
            const int lds_offset = tile_lds_base + load * 8 * 32;
            const int offset_v = seqlen_pos * row_stride + load_lane_head;
            inline_buffer_load_dwordx2_lds<Element, 1>(k_lds, k_ptr, lds_offset, 0, offset_v);
        }
    }

    if constexpr (K > 32) {
        const int tile_lds_base = warp_lds_base + 32 * 32;
        #pragma unroll
        for (int load = 0; load < 4; ++load) {
            int seqlen_pos = warp_id * WARP_M + load * 8 + load_lane_row;
            if constexpr (!Is_even_MN) {
                seqlen_pos = min(seqlen_pos, max_seq_k_offset - 1);
            }
            const int load_lane_head = (((lane_id & 7) - ((lane_id >> 3) >> 1) * 2) & 7) * 4;
            const int lds_offset = tile_lds_base + load * 8 * 32;
            const int offset_v = seqlen_pos * row_stride + 32 + load_lane_head;
            inline_buffer_load_dwordx2_lds<Element, 1>(k_lds, k_ptr, lds_offset, 0, offset_v);
        }
    }

    #pragma unroll
    for (int dim_tile = 0; dim_tile < K / 32; ++dim_tile) {
        // Keep the following tile's four loads in flight while reading this
        // tile. The final tile drains the buffer-load queue before returning.
        flash::wait_buffer_data_arrived<false>(dim_tile + 1 < K / 32 ? 4 : 0);
        const int tile_lds_base = warp_lds_base + (dim_tile & 1) * 32 * 32;

        // k_reg[dim_tile*2 + row_half][j], j=0..7:
        // row = warp_id*32 + row_half*16 + (lane_id&15), clamped at the tail;
        // head_dim = dim_tile*32 + (lane_id>>4)*8 + j.
        #pragma unroll
        for (int row_half = 0; row_half < 2; ++row_half) {
            const int row = row_half * 16 + (lane_id & 15);
            const int head = (((lane_id >> 4) + ((lane_id & 15) >> 1)) & 3) * 8;
            const int reg_idx = dim_tile * 2 + row_half;
            const int lds_addr = reinterpret_cast<size_t>(k_lds)
                + (tile_lds_base + row * 32 + head) * sizeof(Element);
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("ds_read_b128 %0, %1\n"
                            : "=&v"(k_reg[reg_idx].f16x8)
                            : "v"(lds_addr)
                            : "memory");
            __builtin_amdgcn_sched_barrier(0);
        }

        // The wait defines the ready values. Keep pending read results live
        // as tied operands until this point, including during register allocation.
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt lgkmcnt(0)\n\t"
                     : "+v"(k_reg[dim_tile * 2].f16x8),
                       "+v"(k_reg[dim_tile * 2 + 1].f16x8)
                     : : "memory");
        __builtin_amdgcn_sched_barrier(0);

        // Reuse this slot only after both ds_read_b128 instructions complete.
        if (dim_tile + 2 < K / 32) {
            const int tile_lds_base = warp_lds_base + ((dim_tile + 2) & 1) * 32 * 32;
            #pragma unroll
            for (int load = 0; load < 4; ++load) {
                int seqlen_pos = warp_id * WARP_M + load * 8 + load_lane_row;
                if constexpr (!Is_even_MN) {
                    seqlen_pos = min(seqlen_pos, max_seq_k_offset - 1);
                }
                const int load_lane_head = (((lane_id & 7) - ((lane_id >> 3) >> 1) * 2) & 7) * 4;
                const int lds_offset = tile_lds_base + load * 8 * 32;
                const int offset_v = seqlen_pos * row_stride + (dim_tile + 2) * 32 + load_lane_head;
                inline_buffer_load_dwordx2_lds<Element, 1>(k_lds, k_ptr, lds_offset, 0, offset_v);
            }
        }
    }
}

template<typename Element, int... DimTiles>
__forceinline__ __device__ void prefetch_lds_tiles_gfx936(
        vec4_uint ptr, Element *lds, int warp_id, int offset_v,
        std::integer_sequence<int, DimTiles...>) {
    // Each 32-column slice advances the source by 64 bytes and LDS by 2048.
    (inline_buffer_load_dwordx2_lds<Element, 1, DimTiles * 64>(
        lds, ptr, DimTiles * 1024 + warp_id * 256, 0, offset_v), ...);
}

template<int kHeadDim, int kBlockM, int WARP_NUM, int WARP_N, typename Element, bool Is_even_MN>
__forceinline__ __device__ void prefetch_to_lds_gfx936(
        vec4_uint ptr,
        Element *lds,
        const int warp_id,
        int row_stride,
        int max_seq_offset=-1) {
    static_assert(sizeof(Element) == 2);
    static_assert(kHeadDim > 0 && kHeadDim % 32 == 0);
    static_assert(WARP_NUM == 4);
    static_assert(WARP_N == 32);
    static_assert(kBlockM == 32 && kBlockM % WARP_N == 0);

    // Dim-major 32x32 tiles for the MMAC B operand. Each wave writes 256
    // contiguous LDS elements; gemm_tt_kq_gfx936 decodes the row/column swizzle.
    const int lane_id = threadIdx.x & 63;
    const int load_lane_row = ((lane_id >> 3) & 3) + (((lane_id >> 3) & 4) << 1);
    const int load_lane_head =
        (((lane_id & 7) - (lane_id >> 5) * 2 - (warp_id & 1) * 4) & 7) * 4;
    int seqlen_pos = (warp_id & 1) * 16 + (warp_id >> 1) * 4 + load_lane_row;
    if constexpr (!Is_even_MN) {
        seqlen_pos = min(seqlen_pos, max_seq_offset - 1);
    }
    const int offset_v = seqlen_pos * row_stride + load_lane_head;
    prefetch_lds_tiles_gfx936(
        ptr, lds, warp_id, offset_v, std::make_integer_sequence<int, kHeadDim / 32>{});
    __builtin_amdgcn_sched_barrier(0);
}
