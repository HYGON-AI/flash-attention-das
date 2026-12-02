// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_GFX92A_QK_GEMM_H
#define PAGED_ATTENTION_GFX92A_QK_GEMM_H

#include "../paged_attention_common.h"

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx92a__)
namespace pa_gfx92a {
namespace direct {

// gfx92a direct-load fragments shared by BHSD and BSHD. Every token
// stride below is in bytes; the caller supplies the layout-dependent stride.
// The FP8 helpers in this namespace decode E5M2 to FP16/BF16, not E4M3.
// Wide raw-buffer loads keep the page base in SGPRs and preserve the old
// lane mapping and instruction order used by the page-prefetch pipeline.

template <int NW> struct dword_vec;
template <> struct dword_vec<1> { using type = uint32_t; };
template <> struct dword_vec<2> { using type = uint32_t __attribute__((ext_vector_type(2))); };
template <> struct dword_vec<4> { using type = uint32_t __attribute__((ext_vector_type(4))); };
using half4_v = __attribute__((__vector_size__(4 * sizeof(_Float16)))) _Float16;
using buffer_rsrc_t = int __attribute__((ext_vector_type(4)));
__device__ typename dword_vec<4>::type raw_buffer_load_b128(buffer_rsrc_t rsrc, int voffset, int soffset, int aux) __asm("llvm.amdgcn.raw.buffer.load.v4i32");
__device__ typename dword_vec<2>::type raw_buffer_load_b64(buffer_rsrc_t rsrc, int voffset, int soffset, int aux) __asm("llvm.amdgcn.raw.buffer.load.v2i32");
__device__ uint32_t raw_buffer_load_b32(buffer_rsrc_t rsrc, int voffset, int soffset, int aux) __asm("llvm.amdgcn.raw.buffer.load.i32");

template <int NW>
__device__ __forceinline__ typename dword_vec<NW>::type raw_buffer_load_dwords(buffer_rsrc_t rsrc, int voffset, int soffset)
{
    if constexpr (NW == 4) return raw_buffer_load_b128(rsrc, voffset, soffset, 0);
    else if constexpr (NW == 2) return raw_buffer_load_b64(rsrc, voffset, soffset, 0);
    else return raw_buffer_load_b32(rsrc, voffset, soffset, 0);
}

__device__ __forceinline__ buffer_rsrc_t make_page_rsrc(const uint8_t *page)
{
    const uint64_t addr = reinterpret_cast<uint64_t>(page);
    buffer_rsrc_t rsrc;
    rsrc[0] = static_cast<int>(addr & 0xffffffffu);
    rsrc[1] = static_cast<int>(addr >> 32);   // stride = 0
    rsrc[2] = static_cast<int>(0x80000000u);  // num_records
    rsrc[3] = 0x00020000;                      // 32-bit data format
    return rsrc;
}

__device__ __forceinline__ int k_fp8_lane_offset(int token_stride)
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    return (lane_id & 15) * 4 * token_stride + (lane_id >> 4) * 16;
}
template <int HEAD_SIZE, int Mloop = 1>
struct KSlotMap {
    static constexpr bool PAIRED = HEAD_SIZE == 128
        || (HEAD_SIZE == 256 && Mloop == 1)
        ;
    static constexpr __device__ __forceinline__ int token(int slot, int j) { return PAIRED ? 2 * (slot & 1) + (j >> 1) : j; }
    static constexpr __device__ __forceinline__ int chunk(int slot, int j) { return PAIRED ? 2 * (slot >> 1) + (j & 1) : slot; }
};

template <int HEAD_SIZE, int Mloop>
__device__ __forceinline__ void load_k_fp8_chunk(buffer_rsrc_t k_page, int lane_offset, int token_stride, int slot,
                                                 uint32_t raw[4][4])
{
    using Map = KSlotMap<HEAD_SIZE, Mloop>;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const typename dword_vec<4>::type value =
            raw_buffer_load_b128(k_page, lane_offset + Map::chunk(slot, j) * 64, Map::token(slot, j) * token_stride, 0);
        #pragma unroll
        for (int w = 0; w < 4; ++w) raw[j][w] = value[w];
    }
}

template <typename scalarx4_t, bool is_query_fp16>
__device__ __forceinline__ scalarx4_t decode_e5m2x4_b16(uint32_t raw)
{
    using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
    using half2_v = _Float16 __attribute__((ext_vector_type(2)));
    const uint32_t h01 = __builtin_amdgcn_perm(raw, raw, 0x010C000Cu);
    const uint32_t h23 = __builtin_amdgcn_perm(raw, raw, 0x030C020Cu);
    if constexpr (is_query_fp16) {
        return __builtin_bit_cast(scalarx4_t, (u32x2){h01, h23});
    } else {
#if defined(__gfx92a__)
        using f32x2 = float __attribute__((ext_vector_type(2)));
        const f32x2 a = __builtin_amdgcn_cvt_pk_f32_bf8(raw, false);
        const f32x2 b = __builtin_amdgcn_cvt_pk_f32_bf8(raw, true);
        // Materialize scalar floats before bit_cast to avoid the clang18
        // ext-vector element miscompile exposed by mixed E5M2 bytes.
        const float f0 = a[0], f1 = a[1], f2 = b[0], f3 = b[1];
        const uint32_t p01 = __builtin_amdgcn_perm(__builtin_bit_cast(uint32_t, f1),
                                                   __builtin_bit_cast(uint32_t, f0), 0x07060302u);
        const uint32_t p23 = __builtin_amdgcn_perm(__builtin_bit_cast(uint32_t, f3),
                                                   __builtin_bit_cast(uint32_t, f2), 0x07060302u);
#else
        const half2_v a = __builtin_bit_cast(half2_v, h01);
        const half2_v b = __builtin_bit_cast(half2_v, h23);
        const uint32_t p01 = __builtin_amdgcn_perm(__builtin_bit_cast(uint32_t, (float)a[1]),
                                                   __builtin_bit_cast(uint32_t, (float)a[0]), 0x07060302u);
        const uint32_t p23 = __builtin_amdgcn_perm(__builtin_bit_cast(uint32_t, (float)b[1]),
                                                   __builtin_bit_cast(uint32_t, (float)b[0]), 0x07060302u);
#endif
        return __builtin_bit_cast(scalarx4_t, (u32x2){p01, p23});
    }
}

template <typename scalarx8_t, typename scalar_t, int Mloop, int HEAD_SIZE, int Q_LDS_PAD>
__device__ __forceinline__ void load_q_fp8_chunk(const scalar_t *smem_q, int chunk, int seqlen_q_per_kv_head,
                                                 scalarx8_t q_fragment[Mloop][2])
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int q_s2r_row = lane_id & 15;
    const int q_s2r_col = lane_id >> 4;
    #pragma unroll
    for (int m = 0; m < Mloop; ++m) {
        const int q_row = m * 16 + q_s2r_row;
        const scalar_t *q_src = smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) + chunk * 64 + q_s2r_col * 16;
        if (q_row < seqlen_q_per_kv_head) {
            q_fragment[m][0] = *reinterpret_cast<const scalarx8_t *>(q_src);
            q_fragment[m][1] = *reinterpret_cast<const scalarx8_t *>(q_src + 8);
        } else {
            q_fragment[m][0] = scalarx8_t{0, 0, 0, 0, 0, 0, 0, 0};
            q_fragment[m][1] = scalarx8_t{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }
}

template <typename scalarx8_t, typename scalarx4_t, typename scalar_t, int Mloop, int HEAD_SIZE, int Q_LDS_PAD, bool is_query_fp16>
__device__ __forceinline__ void qk_fp8_chunk(const uint32_t raw[4][4], const scalar_t *smem_q, int slot,
                                             int seqlen_q_per_kv_head, float4_t s_reg[Mloop][4],
                                             const scalarx8_t (*q_pair)[Mloop][2] = nullptr)
{
    using Map = KSlotMap<HEAD_SIZE, Mloop>;
    constexpr int GROUPS = Map::PAIRED ? 2 : 1;      // chunks per slot
    constexpr int PER_GROUP = 4 / GROUPS;            // token groups per chunk
    // Non-paired slots consume Q in two 16-byte halves. Keep one half live
    // per query row while preserving the original sub/t/m MMAC order.
    // D128 keeps its paired-slot Q reuse below unchanged.
    if constexpr (!Map::PAIRED) {
        const int lane_id = threadIdx.x % WARP_SIZE;
        const int q_s2r_row = lane_id & 15;
        const int q_s2r_col = lane_id >> 4;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            scalarx8_t q_half[Mloop];
            #pragma unroll
            for (int m = 0; m < Mloop; ++m) {
                const int q_row = m * 16 + q_s2r_row;
                const scalar_t *q_src = smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD)
                    + Map::chunk(slot, 0) * 64 + q_s2r_col * 16 + half * 8;
                if (q_row < seqlen_q_per_kv_head) {
                    q_half[m] = *reinterpret_cast<const scalarx8_t *>(q_src);
                } else {
                    q_half[m] = scalarx8_t{0, 0, 0, 0, 0, 0, 0, 0};
                }
            }
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const scalarx4_t k_fragment = decode_e5m2x4_b16<scalarx4_t, is_query_fp16>(raw[t][half * 2 + sub]);
                    #pragma unroll
                    for (int m = 0; m < Mloop; ++m) {
                        const scalarx8_t q8 = q_half[m];
                        const scalarx4_t q_v4 = sub == 0 ? __builtin_shufflevector(q8, q8, 0, 1, 2, 3)
                                                        : __builtin_shufflevector(q8, q8, 4, 5, 6, 7);
                        builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4, k_fragment, s_reg[m][t]);
                    }
                }
            }
        }
        return;
    }
    #pragma unroll
    for (int g = 0; g < GROUPS; ++g) {
        scalarx8_t q_fragment[Mloop][2];
        if constexpr (Map::PAIRED) {
            #pragma unroll
            for (int m = 0; m < Mloop; ++m) {
                q_fragment[m][0] = q_pair[g][m][0];
                q_fragment[m][1] = q_pair[g][m][1];
            }
        } else {
            load_q_fp8_chunk<scalarx8_t, scalar_t, Mloop, HEAD_SIZE, Q_LDS_PAD>(smem_q, Map::chunk(slot, g), seqlen_q_per_kv_head, q_fragment);
        }
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            #pragma unroll
            for (int t = 0; t < PER_GROUP; ++t) {
                const int j = Map::PAIRED ? 2 * t + g : t;
                const scalarx4_t k_fragment = decode_e5m2x4_b16<scalarx4_t, is_query_fp16>(raw[j][sub]);
                #pragma unroll
                for (int m = 0; m < Mloop; ++m) {
                    const scalarx8_t q8 = q_fragment[m][sub / 2];
                    const scalarx4_t q_v4 = (sub % 2 == 0) ? __builtin_shufflevector(q8, q8, 0, 1, 2, 3)
                                                           : __builtin_shufflevector(q8, q8, 4, 5, 6, 7);
                    builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4, k_fragment, s_reg[m][Map::token(slot, j)]);
                }
            }
        }
    }
}

__device__ __forceinline__ int k_fp8_slice_lane_offset(int token_stride, int warp_id)
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    return (16 * warp_id + (lane_id & 15)) * token_stride + (lane_id >> 4) * 16;
}

template <int HEAD_SIZE>
__device__ __forceinline__ void load_k_fp8_slice(buffer_rsrc_t k_page, int lane_offset, uint32_t raw[HEAD_SIZE / 64][4])
{
    #pragma unroll
    for (int h = 0; h < HEAD_SIZE / 64; ++h) {
        const typename dword_vec<4>::type value = raw_buffer_load_b128(k_page, lane_offset + h * 64, 0, 0);
        #pragma unroll
        for (int w = 0; w < 4; ++w) raw[h][w] = value[w];
    }
}

template <typename scalarx8_t, typename scalarx4_t, typename scalar_t, int Mloop, int HEAD_SIZE, int Q_LDS_PAD, bool is_query_fp16>
__device__ __forceinline__ void qk_fp8_slice(const uint32_t raw[HEAD_SIZE / 64][4], const scalar_t *smem_q,
                                             int seqlen_q_per_kv_head, float4_t s_reg[Mloop][1])
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int q_s2r_row = lane_id & 15;
    const int q_s2r_col = lane_id >> 4;
    // With Mloop == 1 the mmacs of one tile alternate between two accumulators to
    // shorten the dependency chain; with Mloop >= 2 each m is already its own chain.
    constexpr int NACC = Mloop == 1 ? 2 : 1;
    float4_t partial[Mloop][2];
    #pragma unroll
    for (int m = 0; m < Mloop; ++m) {
        partial[m][0] = {0.0f, 0.0f, 0.0f, 0.0f};
        partial[m][1] = {0.0f, 0.0f, 0.0f, 0.0f};
    }
    #pragma unroll
    for (int h = 0; h < HEAD_SIZE / 64; ++h) {
        scalarx8_t q_fragment[Mloop][2];
        #pragma unroll
        for (int m = 0; m < Mloop; ++m) {
            const int q_row = m * 16 + q_s2r_row;
            const scalar_t *q_src = smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) + h * 64 + q_s2r_col * 16;
            if (q_row < seqlen_q_per_kv_head) {
                q_fragment[m][0] = *reinterpret_cast<const scalarx8_t *>(q_src);
                q_fragment[m][1] = *reinterpret_cast<const scalarx8_t *>(q_src + 8);
            } else {
                q_fragment[m][0] = scalarx8_t{0, 0, 0, 0, 0, 0, 0, 0};
                q_fragment[m][1] = scalarx8_t{0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const scalarx4_t k_fragment = decode_e5m2x4_b16<scalarx4_t, is_query_fp16>(raw[h][sub]);
            #pragma unroll
            for (int m = 0; m < Mloop; ++m) {
                const scalarx8_t q8 = q_fragment[m][sub / 2];
                const scalarx4_t q_v4 = (sub % 2 == 0) ? __builtin_shufflevector(q8, q8, 0, 1, 2, 3)
                                                       : __builtin_shufflevector(q8, q8, 4, 5, 6, 7);
                builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4, k_fragment, partial[m][sub % NACC]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < Mloop; ++m) s_reg[m][0] = NACC == 2 ? partial[m][0] + partial[m][1] : partial[m][0];
}

template <int NW>
__device__ __forceinline__ void load_b16_dwords(buffer_rsrc_t rsrc, int voffset, int soffset, uint32_t *raw)
{
    if constexpr (NW <= 4) {
        const typename dword_vec<NW>::type value = raw_buffer_load_dwords<NW>(rsrc, voffset, soffset);
        if constexpr (NW == 1) {
            raw[0] = value;
        } else {
            #pragma unroll
            for (int w = 0; w < NW; ++w) raw[w] = value[w];
        }
    } else {
        #pragma unroll
        for (int h = 0; h < NW / 4; ++h) {
            const typename dword_vec<4>::type value = raw_buffer_load_b128(rsrc, voffset + 16 * h, soffset, 0);
            #pragma unroll
            for (int w = 0; w < 4; ++w) raw[4 * h + w] = value[w];
        }
    }
}

__device__ __forceinline__ int k_b16_lane_offset(int token_stride)
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    return (lane_id & 15) * 4 * token_stride + (lane_id >> 4) * 16;
}

__device__ __forceinline__ void load_k_b16_chunk(buffer_rsrc_t k_page, int lane_offset, int token_stride, int chunk,
                                                 uint32_t raw[4][8])
{
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const typename dword_vec<4>::type value = raw_buffer_load_b128(k_page, lane_offset + chunk * 128 + h * 64, j * token_stride, 0);
            #pragma unroll
            for (int w = 0; w < 4; ++w) raw[j][4 * h + w] = value[w];
        }
    }
}

template <typename scalarx4_t>
__device__ __forceinline__ scalarx4_t k_b16_fragment(const uint32_t raw[8], int h, int sub)
{
    using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
    return __builtin_bit_cast(scalarx4_t, (u32x2){raw[4 * h + 2 * sub], raw[4 * h + 2 * sub + 1]});
}

template <typename scalarx8_t, typename scalarx4_t, typename scalar_t, int Mloop, int HEAD_SIZE, int Q_LDS_PAD, bool is_query_fp16>
__device__ __forceinline__ void qk_b16_chunk(const uint32_t raw[4][8], const scalar_t *smem_q, int chunk,
                                             int seqlen_q_per_kv_head, float4_t s_reg[Mloop][4])
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int q_s2r_row = lane_id & 15;
    const int q_s2r_col = lane_id >> 4;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        scalarx8_t q8[Mloop];
        #pragma unroll
        for (int m = 0; m < Mloop; ++m) {
            const int q_row = m * 16 + q_s2r_row;
            const scalar_t *q_src = smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) + chunk * 64 + h * 32 + q_s2r_col * 8;
            q8[m] = q_row < seqlen_q_per_kv_head ? *reinterpret_cast<const scalarx8_t *>(q_src) : scalarx8_t{0, 0, 0, 0, 0, 0, 0, 0};
        }
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const scalarx4_t k_fragment = k_b16_fragment<scalarx4_t>(raw[t], h, sub);
                #pragma unroll
                for (int m = 0; m < Mloop; ++m) {
                    const scalarx4_t q_v4 = sub == 0 ? __builtin_shufflevector(q8[m], q8[m], 0, 1, 2, 3)
                                                     : __builtin_shufflevector(q8[m], q8[m], 4, 5, 6, 7);
                    builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4, k_fragment, s_reg[m][t]);
                }
            }
        }
    }
}

__device__ __forceinline__ int k_b16_slice_lane_offset(int token_stride, int warp_id)
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    return (16 * warp_id + (lane_id & 15)) * token_stride + (lane_id >> 4) * 16;
}

template <int HEAD_SIZE>
__device__ __forceinline__ void load_k_b16_slice(buffer_rsrc_t k_page, int lane_offset, uint32_t raw[HEAD_SIZE / 64][8])
{
    #pragma unroll
    for (int c = 0; c < HEAD_SIZE / 64; ++c) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const typename dword_vec<4>::type value = raw_buffer_load_b128(k_page, lane_offset + c * 128 + h * 64, 0, 0);
            #pragma unroll
            for (int w = 0; w < 4; ++w) raw[c][4 * h + w] = value[w];
        }
    }
}

} // namespace direct
} // namespace pa_gfx92a
#endif // __gfx92a__

// E4M3 uses its original hi/lo Q and scaled P/V arithmetic.
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx92a__)
namespace pa_gfx92a { namespace direct { namespace e4m3 {
using q_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
template <typename scalarx4_t, bool is_query_fp16>
__device__ __forceinline__ scalarx4_t decode_e4m3x4_b16(uint32_t raw)
{
    const float4_t decoded = to_fp32_from_fp8<true>(static_cast<int>(raw));
    // Keep scalar temporaries: ext-vector element bit_cast miscompiled in the
    // compiler used by the original gfx92a implementation.
    const float f0 = decoded[0], f1 = decoded[1], f2 = decoded[2], f3 = decoded[3];
    if constexpr (is_query_fp16) {
        return scalarx4_t{static_cast<_Float16>(f0), static_cast<_Float16>(f1),
                          static_cast<_Float16>(f2), static_cast<_Float16>(f3)};
    } else {
        using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
        const uint32_t p01 = __builtin_amdgcn_perm(__builtin_bit_cast(uint32_t, f1),
                                                  __builtin_bit_cast(uint32_t, f0), 0x07060302u);
        const uint32_t p23 = __builtin_amdgcn_perm(__builtin_bit_cast(uint32_t, f3),
                                                  __builtin_bit_cast(uint32_t, f2), 0x07060302u);
        return __builtin_bit_cast(scalarx4_t, (u32x2){p01, p23});
    }
}

template <typename scalarx8_t, typename scalarx4_t, typename scalar_t, int Mloop, int HEAD_SIZE, int Q_LDS_PAD, bool is_query_fp16>
__device__ __forceinline__ void qk_fp8_chunk(const uint32_t raw[4][4], const scalar_t *smem_q, int slot,
                                             int seqlen_q_per_kv_head, float4_t s_reg[Mloop][4],
                                             const scalarx8_t (*q_pair)[Mloop][2] = nullptr)
{
    using Map = KSlotMap<HEAD_SIZE, Mloop>;
    constexpr int GROUPS = Map::PAIRED ? 2 : 1;      // chunks per slot
    constexpr int PER_GROUP = 4 / GROUPS;            // token groups per chunk
    // Non-paired slots consume Q in two 16-byte halves. Keep one half live
    // per query row while preserving the original sub/t/m MMAC order.
    // D128 keeps its paired-slot Q reuse below unchanged.
    if constexpr (!Map::PAIRED) {
        const int lane_id = threadIdx.x % WARP_SIZE;
        const int q_s2r_row = lane_id & 15;
        const int q_s2r_col = lane_id >> 4;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            scalarx8_t q_half[Mloop];
            #pragma unroll
            for (int m = 0; m < Mloop; ++m) {
                const int q_row = m * 16 + q_s2r_row;
                const scalar_t *q_src = smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD)
                    + Map::chunk(slot, 0) * 64 + q_s2r_col * 16 + half * 8;
                if (q_row < seqlen_q_per_kv_head) {
                    q_half[m] = *reinterpret_cast<const scalarx8_t *>(q_src);
                } else {
                    q_half[m] = scalarx8_t{0, 0, 0, 0, 0, 0, 0, 0};
                }
            }
            if constexpr (std::is_same<scalar_t, int16_t>::value) {
                // Q is E4M3FN {hi[8], lo[8]}: K's 8 bytes serve directly as fp8
                // mmac operands.
                #pragma unroll
                for (int part = 0; part < 2; ++part) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const intx2 k8 = {static_cast<int>(raw[t][half * 2]), static_cast<int>(raw[t][half * 2 + 1])};
                        #pragma unroll
                        for (int m = 0; m < Mloop; ++m) {
                            const q_u32x4 q16 = __builtin_bit_cast(q_u32x4, q_half[m]);
                            const intx2 q_part = {static_cast<int>(q16[2 * part]), static_cast<int>(q16[2 * part + 1])};
                            builtin_amdgcn_mmac_fp8<true>(q_part, k8, s_reg[m][t]);
                        }
                    }
                }
            } else {
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const scalarx4_t k_fragment = decode_e4m3x4_b16<scalarx4_t, is_query_fp16>(raw[t][half * 2 + sub]);
                    #pragma unroll
                    for (int m = 0; m < Mloop; ++m) {
                        const scalarx8_t q8 = q_half[m];
                        const scalarx4_t q_v4 = sub == 0 ? __builtin_shufflevector(q8, q8, 0, 1, 2, 3)
                                                        : __builtin_shufflevector(q8, q8, 4, 5, 6, 7);
                        builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4, k_fragment, s_reg[m][t]);
                    }
                }
            }
            }
        }
        return;
    }
    #pragma unroll
    for (int g = 0; g < GROUPS; ++g) {
        scalarx8_t q_fragment[Mloop][2];
        if constexpr (Map::PAIRED) {
            #pragma unroll
            for (int m = 0; m < Mloop; ++m) {
                q_fragment[m][0] = q_pair[g][m][0];
                q_fragment[m][1] = q_pair[g][m][1];
            }
        } else {
            load_q_fp8_chunk<scalarx8_t, scalar_t, Mloop, HEAD_SIZE, Q_LDS_PAD>(smem_q, Map::chunk(slot, g), seqlen_q_per_kv_head, q_fragment);
        }
        if constexpr (std::is_same<scalar_t, int16_t>::value) {
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                #pragma unroll
                for (int part = 0; part < 2; ++part) {
                    #pragma unroll
                    for (int t = 0; t < PER_GROUP; ++t) {
                        const int j = Map::PAIRED ? 2 * t + g : t;
                        const intx2 k8 = {static_cast<int>(raw[j][2 * k]), static_cast<int>(raw[j][2 * k + 1])};
                        #pragma unroll
                        for (int m = 0; m < Mloop; ++m) {
                            const q_u32x4 q16 = __builtin_bit_cast(q_u32x4, q_fragment[m][k]);
                            const intx2 q_part = {static_cast<int>(q16[2 * part]), static_cast<int>(q16[2 * part + 1])};
                            builtin_amdgcn_mmac_fp8<true>(q_part, k8, s_reg[m][Map::token(slot, j)]);
                        }
                    }
                }
            }
        } else {
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            #pragma unroll
            for (int t = 0; t < PER_GROUP; ++t) {
                const int j = Map::PAIRED ? 2 * t + g : t;
                const scalarx4_t k_fragment = decode_e4m3x4_b16<scalarx4_t, is_query_fp16>(raw[j][sub]);
                #pragma unroll
                for (int m = 0; m < Mloop; ++m) {
                    const scalarx8_t q8 = q_fragment[m][sub / 2];
                    const scalarx4_t q_v4 = (sub % 2 == 0) ? __builtin_shufflevector(q8, q8, 0, 1, 2, 3)
                                                           : __builtin_shufflevector(q8, q8, 4, 5, 6, 7);
                    builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4, k_fragment, s_reg[m][Map::token(slot, j)]);
                }
            }
        }
        }
    }
}

// Each 16-bit high byte holds one E4M3FN value with a zero low byte: an arithmetic
// right shift by 1 moves the exponent and mantissa into FP16's positions, and
// clearing bit14 (the duplicated sign bit) yields the exact FP16 of that value
// times 2^-8. Subnormals map to FP16 subnormals, and -0 stays -0.
template <typename scalarx8_t, typename scalarx4_t, typename scalar_t, int Mloop, int HEAD_SIZE, int Q_LDS_PAD, bool is_query_fp16>
__device__ __forceinline__ void qk_fp8_slice(const uint32_t raw[HEAD_SIZE / 64][4], const scalar_t *smem_q,
                                             int seqlen_q_per_kv_head, float4_t s_reg[Mloop][1])
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int q_s2r_row = lane_id & 15;
    const int q_s2r_col = lane_id >> 4;
    // With Mloop == 1 the mmacs of one tile alternate between two accumulators to
    // shorten the dependency chain; with Mloop >= 2 each m is already its own chain.
    constexpr int NACC = Mloop == 1 ? 2 : 1;
    float4_t partial[Mloop][2];
    #pragma unroll
    for (int m = 0; m < Mloop; ++m) {
        partial[m][0] = {0.0f, 0.0f, 0.0f, 0.0f};
        partial[m][1] = {0.0f, 0.0f, 0.0f, 0.0f};
    }
    #pragma unroll
    for (int h = 0; h < HEAD_SIZE / 64; ++h) {
        scalarx8_t q_fragment[Mloop][2];
        #pragma unroll
        for (int m = 0; m < Mloop; ++m) {
            const int q_row = m * 16 + q_s2r_row;
            const scalar_t *q_src = smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) + h * 64 + q_s2r_col * 16;
            if (q_row < seqlen_q_per_kv_head) {
                q_fragment[m][0] = *reinterpret_cast<const scalarx8_t *>(q_src);
                q_fragment[m][1] = *reinterpret_cast<const scalarx8_t *>(q_src + 8);
            } else {
                q_fragment[m][0] = scalarx8_t{0, 0, 0, 0, 0, 0, 0, 0};
                q_fragment[m][1] = scalarx8_t{0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
        if constexpr (std::is_same<scalar_t, int16_t>::value) {
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const intx2 k8 = {static_cast<int>(raw[h][2 * k]), static_cast<int>(raw[h][2 * k + 1])};
                #pragma unroll
                for (int part = 0; part < 2; ++part) {
                    #pragma unroll
                    for (int m = 0; m < Mloop; ++m) {
                        const q_u32x4 q16 = __builtin_bit_cast(q_u32x4, q_fragment[m][k]);
                        const intx2 q_part = {static_cast<int>(q16[2 * part]), static_cast<int>(q16[2 * part + 1])};
                        builtin_amdgcn_mmac_fp8<true>(q_part, k8, partial[m][part % NACC]);
                    }
                }
            }
        } else {
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const scalarx4_t k_fragment = decode_e4m3x4_b16<scalarx4_t, is_query_fp16>(raw[h][sub]);
            #pragma unroll
            for (int m = 0; m < Mloop; ++m) {
                const scalarx8_t q8 = q_fragment[m][sub / 2];
                const scalarx4_t q_v4 = (sub % 2 == 0) ? __builtin_shufflevector(q8, q8, 0, 1, 2, 3)
                                                       : __builtin_shufflevector(q8, q8, 4, 5, 6, 7);
                builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4, k_fragment, partial[m][sub % NACC]);
            }
        }
        }
    }
    #pragma unroll
    for (int m = 0; m < Mloop; ++m) s_reg[m][0] = NACC == 2 ? partial[m][0] + partial[m][1] : partial[m][0];
}


} } } // namespace pa_gfx92a::direct::e4m3
#endif

#endif // PAGED_ATTENTION_GFX92A_QK_GEMM_H
