// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "numeric_types.h"
#include "utils.h"
#include "wait.h"

// Compute one 32x32 K Q^T tile. K is resident in VGPRs; Q uses the
// 32x32 LDS layout written by prefetch_to_lds_gfx936.
// Each lane owns two eight-element vectors per operand and reduction tile.
// s_reg[m*2+n].f32[j] holds K row n*16+(lane_id&15) and
// Q column (lane_id>>4)*8+m*4+j, relative to this wave's output tile.
// Has_pending_B_buffer_load retains the second prefetched stream while
// the four producer waves complete one 32x32 Q tile at a time.
template<int K, int kBlockM, int kBlockK, int WARP_M, int WARP_N, int WARP_NUM,
         typename Element, typename ElementAccum, bool Is_even_MN,
         bool Has_pending_B_buffer_load>
inline __device__ void gemm_tt_kq_gfx936(
        const union_vec4_f16x2<Element> k_reg[(WARP_N * K) / (32 * 16)],
        const Element *q_lds,
        union_vec4_fp32 s_reg[4],
        int warp_id) {
    static_assert(sizeof(Element) == 2);
    static_assert(K > 0 && K % 32 == 0);
    static_assert(kBlockM == 32 && WARP_M == 32 && WARP_N == 32 && WARP_NUM == 4);

    union_vec4_f16x2<Element> q_reg_pipe[2][2];
    const int lane_id = threadIdx.x & 63;

    #pragma unroll
    for (int idx = 0; idx < 4; ++idx) {
        inline_vgpr4_init_zero(s_reg[idx]);
    }

    // Issue the next reduction tile, then consume the preceding tile.
    #pragma unroll
    for (int step = 0; step <= K / 32; ++step) {
        if (step < K / 32) {
            if constexpr (Has_pending_B_buffer_load) {
                // Each wave issues K/32 loads for Q, followed by K/32
                // loads for the other stream. Wait through Q tile 'step'.
                flash::wait_buffer_data_arrived<false>(2 * (K / 32) - step - 1);
                flash::wait_all_warp_arrived();
            }

            #pragma unroll
            for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                // q_reg_pipe[stage][min_tile_m][j], j=0..7:
                // Q row = (lane_id&3)*8 + ((lane_id&15)>>2) + min_tile_m*4;
                // head_dim = step*32 + (lane_id>>4)*8 + j. Tail rows are clamped.
                const int row = min_tile_m * 16 + ((lane_id&3)<<2) + ((lane_id&12)>>2);
                const int head = ((((row & 15)>>2) + (lane_id >> 4)) & 3) * 8;
                const int issue_lds_byte_addr = reinterpret_cast<size_t>(q_lds)
                    + (step * 32 * 32 + row * 32 + head) * sizeof(Element);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("ds_read_b128 %0, %1\n"
                             : "=v"(q_reg_pipe[step & 1][min_tile_m].f16x8)
                             : "v"(issue_lds_byte_addr)
                             :);
                __builtin_amdgcn_sched_barrier(0);
            }
        }

        if (step > 0) {
            flash::wait_lds_data_arrived<false>(step < K / 32 ? 2 : 0);
            const int dim_tile = step - 1;
            const int consume_stage = dim_tile & 1;

            asm volatile("s_setprio 1");
            #pragma unroll
            for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                #pragma unroll
                for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    const int s_reg_idx = min_tile_m * 2 + min_tile_n;
                    // Both operands use the same two interleaved K slices.
                    #pragma unroll
                    for (int min_tile_k = 0; min_tile_k < 2; ++min_tile_k) {
                        __builtin_amdgcn_sched_barrier(0);
                        s_reg[s_reg_idx].f32 =
                            flash::mmac<Element, ElementAccum>(
                                k_reg[dim_tile * 2 + min_tile_n].f16x4[min_tile_k],
                                q_reg_pipe[consume_stage][min_tile_m].f16x4[min_tile_k],
                                s_reg[s_reg_idx].f32);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
            asm volatile("s_setprio 0");
            __builtin_amdgcn_sched_barrier(0);
        }
    }
}

// C += A * B; kMTiles/kNTiles/kKTiles count 32-element tiles along M/N/K.
// A[k_tile*kMTiles+m_tile][m_half].f16[vec_idx], vec_idx=0..7:
// row=m_tile*32+m_half*16+(lane_id&15), col=k_tile*32+(lane_id>>4)*8+vec_idx.
// B LDS order is [n_tile][k_tile], with prefetch_to_lds_gfx936's swizzle.
// C[n_tile*kMTiles+m_tile][n_half*2+m_half].f32[j]:
// row=m_tile*32+m_half*16+(lane_id&15).
// gfx938 lit: col=n_tile*32+(lane_id>>4)*8+j*2+n_half.
// gfx936:     col=n_tile*32+j*8+(lane_id>>4)*2+n_half.
template<int kKTiles, int kMTiles, int kNTiles,
         typename Element, typename ElementAccum>
inline __device__ void gpu_gemm_A_in_reg_gfx936(
        const union_vec4_f16x2<Element> A_reg[kKTiles * kMTiles][2],
        const Element *B_lds,
        union_vec4_fp32 C_reg[kNTiles * kMTiles][4]) {
    static_assert(sizeof(Element) == 2);
    static_assert(kKTiles > 0 && kMTiles > 0 && kNTiles > 0);

    const int lane_id = threadIdx.x & 63;
    // Each matrix read supplies both N halves for one K half.
    union_vec4_f16x2<Element> B_reg[2][kNTiles][2];
    constexpr int lds_wait_count = kNTiles * 2 < 15 ? kNTiles * 2 : 15;
    const int lane_offset = (((lane_id&3) + (lane_id>>4))&3) * 8 + (lane_id>>2) * 32;
    if constexpr (kKTiles == 1 && kNTiles == 4) {
        union_vec4_f16x2<Element> B_pipe[2][2];
        #pragma unroll
        for (int step = 0; step <= kNTiles; ++step) {
            if (step < kNTiles) {
                #pragma unroll
                for (int k_half = 0; k_half < 2; ++k_half) {
                    const int lds_addr = reinterpret_cast<size_t>(B_lds)
                        + (step * 1024 + k_half * 512 + lane_offset) * sizeof(Element);
                    inline_ds_read_m32x16_b16_alt(lds_addr, B_pipe[step & 1][k_half].f16x8);
                }
            }
            if (step > 0) {
                const int n_tile = step - 1;
                const int consume_stage = n_tile & 1;
                __builtin_amdgcn_sched_barrier(0);
                if (step < kNTiles) {
                    asm volatile("s_waitcnt lgkmcnt(2)\n" ::: "memory");
                } else {
                    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
                }
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_setprio 1");
                #pragma unroll
                for (int m_tile = 0; m_tile < kMTiles; ++m_tile) {
                    #pragma unroll
                    for (int m_half = 0; m_half < 2; ++m_half) {
                        #pragma unroll
                        for (int n_half = 0; n_half < 2; ++n_half) {
                            #pragma unroll
                            for (int k_half = 0; k_half < 2; ++k_half) {
                                const int c_idx = n_tile * kMTiles + m_tile;
                                const int frag_idx = n_half * 2 + m_half;
                                C_reg[c_idx][frag_idx].f32 = flash::mmac_lit<Element, ElementAccum>(
                                    A_reg[m_tile][m_half].f16x4[k_half], B_pipe[consume_stage][k_half].f16x4[n_half], C_reg[c_idx][frag_idx].f32);
                            }
                        }
                    }
                }
                asm volatile("s_setprio 0");
            }
        }
        return;
    }
    // Pipeline complete 32x32 B tiles, two matrix reads per N tile.
    #pragma unroll
    for (int step = 0; step <= kKTiles; ++step) {
        if (step < kKTiles) {
            const int load_stage = step & 1;
            const int k_tile = step;

            #pragma unroll
            for (int n_tile = 0; n_tile < kNTiles; ++n_tile) {
                const int tile_base = (n_tile * kKTiles + k_tile) * 32 * 32;
                #pragma unroll
                for (int k_half = 0; k_half < 2; ++k_half) {
                    const int lds_addr = reinterpret_cast<size_t>(B_lds)
                        + (tile_base + k_half * 16 * 32 + lane_offset) * sizeof(Element);
                    __builtin_amdgcn_sched_barrier(0);
                    inline_ds_read_m32x16_b16_alt(
                        lds_addr, B_reg[load_stage][n_tile][k_half].f16x8);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }

        if (step > 0) {
            const int k_tile = step - 1;
            const int consume_stage = (step - 1) & 1;
            flash::wait_lds_data_arrived<false>(step < kKTiles ? lds_wait_count : 0);

            asm volatile("s_setprio 1");
            #pragma unroll
            for (int m_tile = 0; m_tile < kMTiles; ++m_tile) {
                const int a_idx = k_tile * kMTiles + m_tile;
                #pragma unroll
                for (int n_tile = 0; n_tile < kNTiles; ++n_tile) {
                    const int c_idx = n_tile * kMTiles + m_tile;
                    #pragma unroll
                    for (int m_half = 0; m_half < 2; ++m_half) {
                        #pragma unroll
                        for (int n_half = 0; n_half < 2; ++n_half) {
                            const int frag_idx = n_half * 2 + m_half;
                            #pragma unroll
                            for (int k_half = 0; k_half < 2; ++k_half) {
                                __builtin_amdgcn_sched_barrier(0);
                                C_reg[c_idx][frag_idx].f32 = flash::mmac_lit<Element, ElementAccum>(
                                        A_reg[a_idx][m_half].f16x4[k_half],
                                        B_reg[consume_stage][n_tile][k_half].f16x4[n_half],
                                        C_reg[c_idx][frag_idx].f32);
                                __builtin_amdgcn_sched_barrier(0);
                            }
                        }
                    }
                }
            }
            asm volatile("s_setprio 0");
            __builtin_amdgcn_sched_barrier(0);
        }
    }
}

#if defined(__gfx938__)
// The two lit fragments hold the even/odd columns of one eight-column group.
template<typename Element, bool Apply_scale>
__forceinline__ __device__ union_vec4_f16x2<Element> pack_grad_store_gfx938(
        const union_vec4_fp32 acc[4], int row_half, float scale = 1.0f) {
    union_vec4_fp32 even = acc[row_half];
    union_vec4_fp32 odd = acc[2 + row_half];
    if constexpr (Apply_scale) {
        const __float2 scale_pair = {scale, scale};
        #pragma unroll
        for (int pair_idx = 0; pair_idx < 2; ++pair_idx) {
            even.u64[pair_idx] = __builtin_hcu_pk_mul_f32(even.u64[pair_idx], scale_pair);
            odd.u64[pair_idx] = __builtin_hcu_pk_mul_f32(odd.u64[pair_idx], scale_pair);
        }
    }
    union_vec4_f16x2<Element> value;
    #pragma unroll
    for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
        value.f16x2[vec_idx] = DownCastPairNoPack<float, Element>(
            even.f32[vec_idx], odd.f32[vec_idx]);
    }
    return value;
}
#endif

// Pack four consecutive gradient columns from the native matrix-load/MMAC layout.
// All participating lanes must call this before applying their row-store predicate.
// vec_pair=0/1 selects columns separated by 16; lane groups 0/1/2/3
// start at columns 0/8/4/12, respectively, within the 32-column tile.
template<typename Element, bool Apply_scale>
__forceinline__ __device__ union_vec2_f16x2<Element> pack_grad_store_gfx936(
        const union_vec4_fp32 acc[4], int row_half, int vec_pair,
        int lane_id, float scale = 1.0f) {
    union_vec2_f16x2<Element> value;
    #pragma unroll
    for (int pair_idx = 0; pair_idx < 2; ++pair_idx) {
        const int vec_idx = vec_pair * 2 + pair_idx;
        float lo = acc[row_half].f32[vec_idx];
        float hi = acc[2 + row_half].f32[vec_idx];
        if constexpr (Apply_scale) {
            lo *= scale;
            hi *= scale;
        }
        value.f16[pair_idx * 2] = DownCast<float, Element, true>(lo);
        value.f16[pair_idx * 2 + 1] = DownCast<float, Element, true>(hi);
    }

    // Exchange one packed half2 with lane^16, preserving the row and bit 5.
    const bool upper_lane = (lane_id & 16) != 0;
    const int exchange = upper_lane ? value.i32[0] : value.i32[1];
    const int received = __builtin_amdgcn_ds_swizzle(exchange, 0x401f);
    value.i32[0] = upper_lane ? received : value.i32[0];
    value.i32[1] = upper_lane ? value.i32[1] : received;
    return value;
}

// Zero-fill epilogue for gradient stores.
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
template<bool Is_even_store, typename Element, int HeadDim>
inline __device__ void store_zero_grad_rows_gfx936(
        Element *grad_base,
        const int row_stride,
        const int row_base,
        const int row_count,
        const int row_limit,
        const int lane_id) {
    constexpr int kRowsPerTile = 16;
    const int store_lane_seq = lane_id & 15;
    const int store_lane_head = (lane_id >> 4) * 4;

    auto gGrad = tcp_cache_swizzle_func<HeadDim, Element>(grad_base);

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
        #pragma unroll
        for (int dim_tile = 0; dim_tile < HeadDim / 16; ++dim_tile) {
            int v_offset = store_lane_seq * row_stride + dim_tile * 16 + store_lane_head;

            if (Is_even_store || seq_idx < row_limit) {
                inline_buffer_store_dwordx2_glc_slc<vec4_Element<Element>, 1>(
                        zero, v_offset, gGrad, s_offset, 0);
            }
        }
    }
}
