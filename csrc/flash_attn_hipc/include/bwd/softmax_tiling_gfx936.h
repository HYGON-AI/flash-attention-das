// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "softmax_tiling.h"

// tensor[0][min_tile_n*2 + min_tile_m].f32[vec_idx] represents:
// row = min_tile_m*16 + (lane_id&15),
// col = (lane_id>>4)*8 + min_tile_n*4 + vec_idx.
// M/N are valid extents from the tile origin; M_minus_N shifts its diagonal.
// mask_type: 0 bounds only, 1 upper-right, 2 lower-left, 3 local window.
template <bool Is_even_MN, int mask_type,
          bool CheckQ = !Is_even_MN, bool CheckK = !Is_even_MN>
inline __device__ void apply_mask_bwd_gfx936(
        union_vec4_fp32 tensor[1][4], int M, int N, int M_minus_N,
        int window_size_left, int window_size_right) {
    static_assert(mask_type >= 0 && mask_type <= 3);
    const int lane_id = threadIdx.x & 63;

    #pragma unroll
    for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
        const int M_offset = min_tile_m * 16 + (lane_id & 15);
        #pragma unroll
        for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
            #pragma unroll
            for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                const int N_offset = (lane_id >> 4) * 8 + min_tile_n * 4 + vec_idx;
                bool masked = (CheckK && M_offset >= M) || (CheckQ && N_offset >= N);
                if constexpr (mask_type == 1) {
                    masked |= N_offset > M_offset + M_minus_N;
                } else if constexpr (mask_type == 2) {
                    masked |= N_offset < M_offset + M_minus_N;
                } else if constexpr (mask_type == 3) {
                    masked |= N_offset < M_offset + M_minus_N - window_size_left
                           || N_offset > M_offset + M_minus_N + window_size_right;
                }
                if (masked) {
                    tensor[0][min_tile_n * 2 + min_tile_m].f32[vec_idx] = -INFINITY;
                }
            }
        }
    }
}

// FP32 LSE is dword-aligned even when packed sequence starts are unaligned
// to a vector boundary. memcpy exposes two wide loads without a 16B assumption.
__forceinline__ __device__ void load_lse_full_gfx936(const float *ptr, float *lse) {
    __builtin_memcpy(lse, ptr, 8 * sizeof(float));
}

// Dropout state for the gfx936 backward. FA2 callers hand the backward the
// rng_state written by the forward; others (and the pybind path, which fills
// both) set rand_seed/rand_offset. Prefer rng_state when present so dQ and
// dK/dV regenerate the forward mask either way.
template <typename Params>
__forceinline__ __device__ unsigned long long bwd_dropout_seed_gfx936(const Params &params) {
    return params.rng_state != nullptr ? params.rng_state[0] : params.rand_seed;
}

template <typename Params>
__forceinline__ __device__ unsigned long long bwd_dropout_offset_gfx936(const Params &params) {
    return params.rng_state != nullptr ? params.rng_state[1] : params.rand_offset;
}

// Pack one row half's eight consecutive columns directly into one vector.
// p_reg[tile][row_half].f16[col_half*4+j] comes from s_reg[tile][col_half*2+row_half].f32[j].
template <int BLOCK_M, int WARP_N, typename ElementType>
inline __device__ void convert_pk_type_gfx936(
        union_vec4_f16x2<ElementType> p_reg[(BLOCK_M / 32) * (WARP_N / 32)][2],
        const union_vec4_fp32 s_reg[(BLOCK_M / 32) * (WARP_N / 32)][4]) {
    #pragma unroll
    for (int n_idx = 0; n_idx < WARP_N / 32; ++n_idx) {
        #pragma unroll
        for (int m_idx = 0; m_idx < BLOCK_M / 32; ++m_idx) {
            const int reg_idx = n_idx + m_idx * (WARP_N / 32);
            #pragma unroll
            for (int col_half = 0; col_half < 2; ++col_half) {
                #pragma unroll
                for (int row_half = 0; row_half < 2; ++row_half) {
#if defined(__gfx938__)
                    #pragma unroll
                    for (int vec_pair = 0; vec_pair < 2; ++vec_pair) {
                        p_reg[reg_idx][row_half].f16x2[col_half * 2 + vec_pair] =
                            DownCastPair<float, ElementType>(
                                s_reg[reg_idx][col_half * 2 + row_half].f32x2[vec_pair]);
                    }
#else
                    #pragma unroll
                    for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                        p_reg[reg_idx][row_half].f16[col_half * 4 + vec_idx] =
                            DownCast<float, ElementType, true>(
                                s_reg[reg_idx][col_half * 2 + row_half].f32[vec_idx]);
                    }
#endif
                }
            }
        }
    }
}

// Convert P for the gfx936 dK/dV path. Dropout has already been encoded in
// the sign bit of s_reg by apply_dropout_bwd_gfx936, so this conversion only
// clears the sign, zeros dropped elements, and applies the dropout rescale.
template <int BLOCK_M, int WARP_N, typename ElementType, bool Is_even_MN>
inline __device__ void convert_pk_type_dropout_dv_gfx936(
        union_vec4_f16x2<ElementType> p_reg[(BLOCK_M / 32) * (WARP_N / 32)][2],
        union_vec4_fp32 s_reg[(BLOCK_M / 32) * (WARP_N / 32)][4],
        const int max_seqlen_q, const int max_seqlen_k,
        const int row_idx_offset_, const int col_idx_offset_,
        const int batch_head_idx, unsigned long long seed,
        unsigned long long offset, uint32_t p_dropout_in_8bits_value,
        float rp_dropout) {
    (void)max_seqlen_q;
    (void)max_seqlen_k;
    (void)row_idx_offset_;
    (void)col_idx_offset_;
    (void)batch_head_idx;
    (void)seed;
    (void)offset;
    (void)p_dropout_in_8bits_value;

    #pragma unroll
    for (int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
        #pragma unroll
        for (int m_idx = 0; m_idx < (BLOCK_M / 32); ++m_idx) {
            const int reg_idx = n_idx + m_idx * (WARP_N / 32);
            #pragma unroll
            for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                #pragma unroll
                for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                    const int value_idx = min_tile_n * 2 + min_tile_m;
#if defined(__gfx938__)
                    #pragma unroll
                    for (int vec_pair = 0; vec_pair < 2; ++vec_pair) {
                        const float encoded_p0 = s_reg[reg_idx][value_idx].f32[vec_pair * 2];
                        const float encoded_p1 = s_reg[reg_idx][value_idx].f32[vec_pair * 2 + 1];
                        const float p0 = clear_dropout_encoded_sign(encoded_p0);
                        const float p1 = clear_dropout_encoded_sign(encoded_p1);
                        const bool drop0 = is_dropout_encoded(encoded_p0);
                        const bool drop1 = is_dropout_encoded(encoded_p1);
                        p_reg[reg_idx][min_tile_m].f16x2[min_tile_n * 2 + vec_pair] =
                            DownCastPairNoPack<float, ElementType>(
                                drop0 ? 0.0f : p0 * rp_dropout,
                                drop1 ? 0.0f : p1 * rp_dropout);
                    }
#else
                    #pragma unroll
                    for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                        const float encoded_p =
                            s_reg[reg_idx][value_idx].f32[vec_idx];
                        const float p = clear_dropout_encoded_sign(encoded_p);
                        const bool drop = is_dropout_encoded(encoded_p);
                        p_reg[reg_idx][min_tile_m].f16[min_tile_n * 4 + vec_idx] =
                            DownCast<float, ElementType, true>(
                                drop ? 0.0f : p * rp_dropout);
                    }
#endif
                }
            }
        }
    }
}
