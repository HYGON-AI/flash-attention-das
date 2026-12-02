// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_GFX92A_PV_GEMM_H
#define PAGED_ATTENTION_GFX92A_PV_GEMM_H

#include "../paged_attention_common.h"
#include "paged_attention_qk_gemm.h"

#if defined(__gfx92a__)
namespace pa_gfx92a
{

// Adapted from pv_gemm_func_single_buffer_bshd_fp8. A warp loads a
// 32-token x 64-channel V tile directly to its own 2048-byte LDS slice.
// token_stride makes the same instruction usable for BHSD and BSHD.
// smem_v must start on a 2048-byte LDS boundary (provided by kernel traits).
// P is already packed in MMAC order by the outer layout implementation.
template <int Mloop,
          int HEAD_SIZE_V,
          int BLOCK_SIZE,
          bool is_e4m3>
__device__ __forceinline__ void pv_gemm_native_fp8(
    const uint8_t *v_ptr,
    const intx2 p_reg[Mloop][BLOCK_SIZE / 32],
    float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
    int block_idx,
    int valid_seqlen_kv,
    int64_t token_stride,
    char *smem_v)
{
    static_assert(BLOCK_SIZE == 64, "gfx92a PV requires 64-token pages");
    static_assert(HEAD_SIZE_V % 64 == 0, "gfx92a PV requires 64-channel tiles");
    static_assert(is_e4m3, "native PV is enabled for E4M3 only");

    const int lane = threadIdx.x % WARP_SIZE;
    const int row_group = lane >> 4;
    const int lane_column = lane & 15;
    auto *lds = reinterpret_cast<uint8_t *>(smem_v);

#pragma unroll
    for (int col_tile = 0; col_tile < HEAD_SIZE_V / 64; ++col_tile)
    {
#pragma unroll
        for (int row_tile = 0; row_tile < BLOCK_SIZE / 32; ++row_tile)
        {
            const uint8_t *tile = v_ptr + col_tile * 64 + row_tile * 32 * token_stride;
            const uint64_t address = reinterpret_cast<uint64_t>(tile) & 0x0000ffffffffffffULL;
            uintx4 resource = {static_cast<uint32_t>(address),
                              static_cast<uint32_t>(address >> 32),
                              static_cast<uint32_t>(token_stride), 0};
            const int lds_base = static_cast<int>(reinterpret_cast<size_t>(lds));
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_nop 4\n\t"
                         "matrix_load_64x32_b8 %0, %1, moffset:0 t lds\n\t"
                         :: "s"(resource), "s"(lds_base) : "memory");
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);

            uint8x8_t v_fragment[4];
#pragma unroll
            for (int c = 0; c < 4; ++c)
            {
                const int column = c * 16 + lane_column;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                {
                    const int row = row_group * 4 + (j & 3) + (j / 4) * 16;
                    // gfx92a's measured 2KB matrix-load permutation, preserved
                    // from rowsplit_d256::lds_offset in the old gfx92a header.
                    // Both the row and the 16-byte column segment are permuted.
                    const int lds_row = row ^ ((row >> 3) & 1);
                    const int lds_column = column ^ (((row >> 1) & 3) << 4);
                    const int token = block_idx * BLOCK_SIZE + row_tile * 32 + row;
                    v_fragment[c][j] = token < valid_seqlen_kv
                        ? lds[lds_row * 64 + lds_column] : 0;
                }
            }

#pragma unroll
            for (int m = 0; m < Mloop; ++m)
            {
#pragma unroll
                for (int c = 0; c < 4; ++c)
                {
                    builtin_amdgcn_mmac_fp8<is_e4m3>(
                        p_reg[m][row_tile], __builtin_bit_cast(intx2, v_fragment[c]),
                        acc_o[m][col_tile * 4 + c]);
                }
            }
        }
    }
}

} // namespace pa_gfx92a
#endif // __gfx92a__ (native FP8)

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx92a__)
namespace pa_gfx92a {
// Direct-load b16/E5M2 PV. The accumulator channels are interleaved:
// lane row=(lane&15), group=(lane>>4), acc_o[m][q][j] maps to
// channel=(4*j+group)*(HEAD_SIZE_V/16)+q for D64/128/256.
// D192 uses three independent 64-channel groups. Use direct_epilogue to
// transpose and reduce these fragments; the generic PV epilogue differs.
namespace direct {

template <int HEAD_SIZE_V>
__device__ __forceinline__ int v_fp8_lane_offset(int token_stride)
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    return (lane_id >> 4) * 4 * token_stride + (lane_id & 15) * (HEAD_SIZE_V == 192 ? 4 : HEAD_SIZE_V / 16);
}

template <int HEAD_SIZE_V>
__device__ __forceinline__ void load_v_fp8_tile(buffer_rsrc_t v_page, int lane_offset, int token_stride, int tile,
                                                uint32_t raw[4][HEAD_SIZE_V / 64])
{
    constexpr int NW = HEAD_SIZE_V / 64;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if constexpr (HEAD_SIZE_V == 192) {
            // D192: three segments of 4 channels each, at offset 64s.
            #pragma unroll
            for (int s = 0; s < 3; ++s) raw[k][s] = raw_buffer_load_b32(v_page, lane_offset + 64 * s, (tile * 16 + k) * token_stride, 0);
            continue;
        } else {
        const typename dword_vec<NW>::type value = raw_buffer_load_dwords<NW>(v_page, lane_offset, (tile * 16 + k) * token_stride);
        if constexpr (NW == 1) {
            raw[k][0] = value;
        } else {
            #pragma unroll
            for (int w = 0; w < NW; ++w) raw[k][w] = value[w];
        }
        }
    }
}

template <int Mloop, int HEAD_SIZE_V>
__device__ __forceinline__ void pv_fp8_tile_f16(const uint32_t raw[4][HEAD_SIZE_V / 64],
                                                const half4_v p[Mloop],
                                                float4_t acc_o[Mloop][HEAD_SIZE_V / 16])
{
    using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
    constexpr int CH = HEAD_SIZE_V / 16;
    #pragma unroll
    for (int q = 0; q < CH; ++q) {
        const int w = q / 4;
        constexpr uint32_t zero = 0x0C;
        const uint32_t b = q % 4;
        // The result bytes are {0, token0, 0, token1}, i.e. two FP16 values.
        const uint32_t sel = zero | (b << 8) | (zero << 16) | ((4 + b) << 24);
        const u32x2 packed = {__builtin_amdgcn_perm(raw[1][w], raw[0][w], sel),
                              __builtin_amdgcn_perm(raw[3][w], raw[2][w], sel)};
        const half4_v v_fragment = __builtin_bit_cast(half4_v, packed);
        #pragma unroll
        for (int m = 0; m < Mloop; ++m) {
            builtin_amdgcn_mmac<half4_v, true>(p[m], v_fragment, acc_o[m][q]);
        }
    }
}

template <int HEAD_SIZE_V>
__device__ __forceinline__ int v_fp8_slice_lane_offset(int token_stride, int warp_id)
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    return (16 * warp_id + (lane_id >> 4)) * token_stride + (lane_id & 15) * (HEAD_SIZE_V == 192 ? 4 : HEAD_SIZE_V / 16);
}

template <int HEAD_SIZE_V>
__device__ __forceinline__ void load_v_fp8_slice(buffer_rsrc_t v_page, int lane_offset, int token_stride,
                                                 uint32_t raw[4][HEAD_SIZE_V / 64])
{
    constexpr int NW = HEAD_SIZE_V / 64;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if constexpr (HEAD_SIZE_V == 192) {
            #pragma unroll
            for (int s = 0; s < 3; ++s) raw[j][s] = raw_buffer_load_b32(v_page, lane_offset + 64 * s, 4 * j * token_stride, 0);
            continue;
        } else {
        const typename dword_vec<NW>::type value = raw_buffer_load_dwords<NW>(v_page, lane_offset, 4 * j * token_stride);
        if constexpr (NW == 1) {
            raw[j][0] = value;
        } else {
            #pragma unroll
            for (int w = 0; w < NW; ++w) raw[j][w] = value[w];
        }
        }
    }
}

template <int HEAD_SIZE_V>
__device__ __forceinline__ int v_b16_lane_offset(int token_stride)
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    return (lane_id >> 4) * 4 * token_stride + (lane_id & 15) * (HEAD_SIZE_V == 192 ? 8 : HEAD_SIZE_V / 8);
}

template <int HEAD_SIZE_V>
__device__ __forceinline__ void load_v_b16_token(buffer_rsrc_t v_page, int lane_offset, int soffset, uint32_t *raw)
{
    if constexpr (HEAD_SIZE_V == 192) {
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            const typename dword_vec<2>::type value = raw_buffer_load_b64(v_page, lane_offset + 128 * s, soffset, 0);
            raw[2 * s] = value[0];
            raw[2 * s + 1] = value[1];
        }
    } else {
        load_b16_dwords<HEAD_SIZE_V / 32>(v_page, lane_offset, soffset, raw);
    }
}

template <int HEAD_SIZE_V>
__device__ __forceinline__ void load_v_b16_tile(buffer_rsrc_t v_page, int lane_offset, int token_stride, int tile,
                                                uint32_t raw[4][HEAD_SIZE_V / 32])
{
    #pragma unroll
    for (int k = 0; k < 4; ++k) load_v_b16_token<HEAD_SIZE_V>(v_page, lane_offset, (tile * 16 + k) * token_stride, raw[k]);
}

template <typename scalarx4_t, int Mloop, int HEAD_SIZE_V, bool is_query_fp16>
__device__ __forceinline__ void pv_b16_tile(const uint32_t raw[4][HEAD_SIZE_V / 32], const scalarx4_t p[Mloop],
                                            float4_t acc_o[Mloop][HEAD_SIZE_V / 16])
{
    using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
    constexpr int CH = HEAD_SIZE_V / 16;
    #pragma unroll
    for (int q = 0; q < CH; ++q) {
        const int w = q / 2;
        // The result is the two 16-bit values {token0, token1}; channel q sits in
        // the low or high half of dword w.
        const uint32_t sel = q % 2 == 0 ? 0x05040100u : 0x07060302u;
        const u32x2 packed = {__builtin_amdgcn_perm(raw[1][w], raw[0][w], sel),
                              __builtin_amdgcn_perm(raw[3][w], raw[2][w], sel)};
        const scalarx4_t v_fragment = __builtin_bit_cast(scalarx4_t, packed);
        #pragma unroll
        for (int m = 0; m < Mloop; ++m) {
            builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(p[m], v_fragment, acc_o[m][q]);
        }
    }
}

template <typename scalarx4_t, typename scalar_t>
__device__ __forceinline__ scalarx4_t p_to_b16(const float4_t a, const float4_t b, const float4_t c, const float4_t d, int t)
{
    scalarx4_t p;
    scalar_t v;
    from_float(v, a[t]); p[0] = v;
    from_float(v, b[t]); p[1] = v;
    from_float(v, c[t]); p[2] = v;
    from_float(v, d[t]); p[3] = v;
    return p;
}

template <int HEAD_SIZE_V>
__device__ __forceinline__ int v_b16_slice_lane_offset(int token_stride, int warp_id)
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    return (16 * warp_id + (lane_id >> 4)) * token_stride + (lane_id & 15) * (HEAD_SIZE_V == 192 ? 8 : HEAD_SIZE_V / 8);
}

template <int HEAD_SIZE_V>
__device__ __forceinline__ void load_v_b16_slice(buffer_rsrc_t v_page, int lane_offset, int token_stride,
                                                 uint32_t raw[4][HEAD_SIZE_V / 32])
{
    #pragma unroll
    for (int j = 0; j < 4; ++j) load_v_b16_token<HEAD_SIZE_V>(v_page, lane_offset, 4 * j * token_stride, raw[j]);
}

} // namespace direct

} // namespace pa_gfx92a
#endif

// E4M3 uses its original hi/lo Q and scaled P/V arithmetic.
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx92a__)
namespace pa_gfx92a { namespace direct { namespace e4m3 {
__device__ __forceinline__ uint32_t e4m3_high_bytes_to_f16x2(uint32_t high_bytes)
{
    using short2_v = short __attribute__((ext_vector_type(2)));
    const short2_v shifted = __builtin_bit_cast(short2_v, high_bytes) >> (short2_v){1, 1};
    return __builtin_bit_cast(uint32_t, shifted) & 0xBFFFBFFFu;
}

template <int Mloop, int HEAD_SIZE_V>
__device__ __forceinline__ void pv_fp8_tile_f16(const uint32_t raw[4][HEAD_SIZE_V / 64],
                                                const half4_v p[Mloop],
                                                float4_t acc_o[Mloop][HEAD_SIZE_V / 16])
{
    using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
    constexpr int CH = HEAD_SIZE_V / 16;
    static_assert(CH % 2 == 0, "channels are decoded in pairs");
    // Decode two channels, then issue their mmacs: decoding the second channel
    // fills the wait of the first mmac reading an operand just written.
    #pragma unroll
    for (int q0 = 0; q0 < CH; q0 += 2) {
        half4_v v_fragment[2];
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int q = q0 + u;
            const int w = q / 4;
            const uint32_t b = q % 4;
            // Put the same channel's byte from four tokens into the high byte of a
            // 16-bit value each, then convert to the FP16 holding V * 2^-8.
            const uint32_t sel = 0x000C000Cu | (b << 8) | ((4 + b) << 24);
            const uint32_t v01 = __builtin_amdgcn_perm(raw[1][w], raw[0][w], sel);
            const uint32_t v23 = __builtin_amdgcn_perm(raw[3][w], raw[2][w], sel);
            v_fragment[u] = __builtin_bit_cast(half4_v, (u32x2){e4m3_high_bytes_to_f16x2(v01), e4m3_high_bytes_to_f16x2(v23)});
        }
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            #pragma unroll
            for (int m = 0; m < Mloop; ++m) {
                builtin_amdgcn_mmac<half4_v, true>(p[m], v_fragment[u], acc_o[m][q0 + u]);
            }
        }
    }
}


// Eight BF16 values (the low and high 16 bits of each u32 are adjacent elements)
// are multiplied by the power of two q_mul and split into two groups of E4M3FN
// bytes {hi[8], lo[8]}: hi = RN(x), lo = RN(x - hi). BF16's 8 significant bits are
// hi's 4 plus lo's 4, so hi + lo == x whenever the scaled |x| has an exponent of at
// least -2; smaller components carry an error below 2^-10 in scaled units. QK
// multiplies hi and lo separately with fp8 mmac into the same accumulator, taking
// the K bytes directly as operands.

} } } // namespace pa_gfx92a::direct::e4m3
#endif

#endif // PAGED_ATTENTION_GFX92A_PV_GEMM_H
