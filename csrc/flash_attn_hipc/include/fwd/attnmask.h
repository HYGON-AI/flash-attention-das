// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "utils.h"

enum class AttnMaskFragmentKind { Direct, Packed, Raw };
enum class AttnMaskPackedLoad { Bounded, AlignedWindow };

template<AttnMaskPackedLoad LoadPolicy = AttnMaskPackedLoad::Bounded>
struct AttnMaskPackedPrefetchConfig {
    static constexpr auto kFragmentKind = AttnMaskFragmentKind::Packed;
    static constexpr auto kLoadPolicy = LoadPolicy;
};

template<int WaveM>
struct AttnMaskDefaultConfig {
#if defined(__gfx936__) || defined(__gfx938__)
    static constexpr auto kFragmentKind = WaveM == 16
        ? AttnMaskFragmentKind::Packed : AttnMaskFragmentKind::Direct;
#else
    static constexpr auto kFragmentKind = AttnMaskFragmentKind::Direct;
#endif
    static constexpr auto kLoadPolicy = AttnMaskPackedLoad::Bounded;
};

// Raw addressing policy; -1 lengths use runtime bounds.
template<bool AddressVectorize = true, int StaticQueryLength = -1, int StaticKeyLength = -1>
struct AttnMaskRawPrefetchConfig {
    static_assert(StaticQueryLength == -1 || StaticQueryLength > 0,
                  "Static query length must be -1 or positive");
    static_assert(StaticKeyLength == -1 || StaticKeyLength > 0,
                  "Static key length must be -1 or positive");

    static constexpr auto kFragmentKind = AttnMaskFragmentKind::Raw;
    static constexpr bool kAddressVectorize = AddressVectorize;
    static constexpr int kStaticQueryLength = StaticQueryLength;
    static constexpr int kStaticKeyLength = StaticKeyLength;
};

// QK fragment layout (four consecutive keys per lane):
//   row = row_idx_offset_ + (lane_id & 15) + m_idx * 32 + min_tile_m * 16
//   col = col_idx_offset_ + 16 * ((lane_id >> 5) & 1)
//       + 8 * ((lane_id >> 4) & 1) + n_idx * 32 + min_tile_n * 4 + vec_idx
// Mask: uint8 [b,h,q,k]; additive: [windows,q,k]; bias: [h,q,k].
// Apply mask first; additive/bias logits are scaled by 1 / softmax_scale.
// FullTile requires in-bounds columns and aligned vector loads.

// Direct: load and apply at the QK use site.
// Explicit mask only.
template<typename Element, typename DataType, int WARP_M, int WARP_N, bool FullTile,
          int Mtile = (WARP_M / 32 > 0) ? (WARP_M / 32) : 1>
inline __device__ void apply_attnmask_mask(DataType tensor[Mtile * (WARP_N / 32)][4],
        const uint8_t* mask_ptr, const int mask_seq_q_stride,
        const int row_idx_offset_, const int col_idx_offset_,
        const int max_seqlen_q, const int max_seqlen_k, const float masked_value) {

    const int lane_id = threadIdx.x & 63;
    const int lane_row = row_idx_offset_ + (lane_id & 15);
    // Each lane owns four consecutive keys in the QK fragment layout.
    const int lane_col = col_idx_offset_ + 16 * ((lane_id >> 5) & 1) + 8 * ((lane_id >> 4) & 1);
    constexpr int kMtnStride = 4;
    // Vector mask loads require a four-byte-aligned row.
    const bool vector_ok = (mask_seq_q_stride & 3) == 0;

    #pragma unroll
    for (int m_idx = 0; m_idx < Mtile; ++m_idx) {
        const int row_base = lane_row + m_idx * 32;
        #pragma unroll
        for (int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
            const int col_base = lane_col + n_idx * 32;
            union_vec2_uint packed[2] = {};

            if constexpr (FullTile && WARP_M == 32) {
                const int first_row = row_base < max_seqlen_q ? row_base : max_seqlen_q - 1;
                const int second_row = row_base + 16 < max_seqlen_q ? row_base + 16 : max_seqlen_q - 1;
                const uint32_t first_offset = static_cast<uint32_t>(static_cast<uint64_t>(first_row) * mask_seq_q_stride + col_base);
                const uint32_t second_offset = static_cast<uint32_t>(static_cast<uint64_t>(second_row) * mask_seq_q_stride + col_base);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("global_load_dwordx2 %0, %2, %4\n\t"
                             "global_load_dwordx2 %1, %3, %4\n\t"
                             "s_waitcnt vmcnt(0)\n\t"
                             : "=&v"(packed[0].u64), "=&v"(packed[1].u64)
                             : "v"(first_offset), "v"(second_offset), "s"(mask_ptr)
                             : "memory");
                __builtin_amdgcn_sched_barrier(0);
            } else {
                #pragma unroll
                for (int min_tile_m = 0; min_tile_m < WARP_M / 16; ++min_tile_m) {
                    const int row = row_base + min_tile_m * 16;
                    const int load_row = row < max_seqlen_q ? row : max_seqlen_q - 1;
                    if constexpr (FullTile) {
                        const uint32_t byte_off = static_cast<uint32_t>(static_cast<uint64_t>(load_row) * mask_seq_q_stride + col_base);
                        __builtin_amdgcn_sched_barrier(0);
                        asm volatile("global_load_dwordx2 %0, %1, %2\n\t"
                                     "s_waitcnt vmcnt(0)\n\t"
                                     : "=&v"(packed[min_tile_m].u64)
                                     : "v"(byte_off), "s"(mask_ptr) : "memory");
                        __builtin_amdgcn_sched_barrier(0);
                    } else {
                        #pragma unroll
                        for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                            const int col = col_base + min_tile_n * kMtnStride;
                            if (vector_ok && (col + 3) < max_seqlen_k) {
                                const uint32_t byte_off = static_cast<uint32_t>(static_cast<uint64_t>(load_row) * mask_seq_q_stride + col);
                                uint32_t& mask_word = min_tile_n == 0 ? packed[min_tile_m].u32.x : packed[min_tile_m].u32.y;
                                __builtin_amdgcn_sched_barrier(0);
                                asm volatile("global_load_dword %0, %1, %2\n\t"
                                             : "=&v"(mask_word)
                                             : "v"(byte_off), "s"(mask_ptr) : "memory");
                                __builtin_amdgcn_sched_barrier(0);
                            }
                        }
                    }
                }
                if constexpr (!FullTile) {
                    flash::wait_buffer_data_arrived<false>(0);
                }
            }

            const int s_tile_id = m_idx + n_idx * Mtile;
            #pragma unroll
            for (int min_tile_m = 0; min_tile_m < WARP_M / 16; ++min_tile_m) {
                const int row = row_base + min_tile_m * 16;
                const bool row_ok = row < max_seqlen_q;
                if constexpr (FullTile) {
                    #pragma unroll
                    for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                        #pragma unroll
                        for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                            const uint32_t keep =
                            ((min_tile_n == 0 ?
                                packed[min_tile_m].u32.x :
                                packed[min_tile_m].u32.y) >> (8 * vec_idx)) & 0xffu;
                            // Assign vector lanes directly; select avoids per-element exec changes.
                            const float cur = tensor[s_tile_id][min_tile_n * 2 + min_tile_m].f32[vec_idx];
                            tensor[s_tile_id][min_tile_n * 2 + min_tile_m].f32[vec_idx] =
                                (!row_ok || keep == 0u) ? masked_value : cur;
                        }
                    }
                } else {
                    // Clamp fallback loads; the select discards invalid values.
                    const int64_t row_off = row_ok ? (int64_t)row * mask_seq_q_stride : 0;
                    #pragma unroll
                    for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                        const int col = col_base + min_tile_n * kMtnStride;
                        const bool vector_col = vector_ok && (col + 3) < max_seqlen_k;
                        #pragma unroll
                        for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                            const int col_cur = col + vec_idx;
                            const bool oob = !row_ok || col_cur >= max_seqlen_k;
                            const int safe_col = col_cur < max_seqlen_k ? col_cur : 0;
                            const uint32_t keep = vector_col
                                ? (((min_tile_n == 0 ? packed[min_tile_m].u32.x : packed[min_tile_m].u32.y) >> (8 * vec_idx)) & 0xffu)
                                : (uint32_t)mask_ptr[row_off + safe_col];
                            // Assign vector lanes directly; select avoids per-element exec changes.
                            const float cur = tensor[s_tile_id][min_tile_n * 2 + min_tile_m].f32[vec_idx];
                            tensor[s_tile_id][min_tile_n * 2 + min_tile_m].f32[vec_idx] =
                                (oob || keep == 0u) ? masked_value : cur;
                        }
                    }
                }
            }
        }
    }
}

// Apply Element additive/bias logits with shared addresses and inverse scaling.
template<bool Use_additive_mask, bool Use_attn_bias, typename Element, typename DataType, int WARP_M, int WARP_N, bool FullTile,
          int Mtile = (WARP_M / 32 > 0) ? (WARP_M / 32) : 1>
inline __device__ void apply_attnmask_additive_bias(DataType tensor[Mtile * (WARP_N / 32)][4],
        const Element* additive_mask_ptr, const int additive_mask_seq_q_stride,
        const Element* attn_bias_ptr, const int attn_bias_seq_q_stride,
        const int row_idx_offset_, const int col_idx_offset_,
        const int max_seqlen_q, const int max_seqlen_k, const float inv_softmax_scale) {

    // Keep load and wait in one asm to prevent early BF16 unpacking.
    const int lane_id = threadIdx.x & 63;
    const int lane_row = row_idx_offset_ + (lane_id & 15);
    // Each lane owns four consecutive keys in the QK fragment layout.
    const int lane_col = col_idx_offset_ + 16 * ((lane_id >> 5) & 1) + 8 * ((lane_id >> 4) & 1);
    constexpr int kMtnStride = 4;
    // Vector loads require an even Element row stride.
    const bool additive_vector_ok = (additive_mask_seq_q_stride & 1) == 0;
    const bool bias_vector_ok = (attn_bias_seq_q_stride & 1) == 0;

    #pragma unroll
    for (int m_idx = 0; m_idx < Mtile; ++m_idx) {
        const int row_base = lane_row + m_idx * 32;
        #pragma unroll
        for (int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
            const int col_base = lane_col + n_idx * 32;
            const int s_tile_id = m_idx + n_idx * Mtile;
            union_vec4_uint additive_v[2] = {}, bias_v[2] = {};

            // Batch loads and their wait in one asm before exposing outputs.
            auto load_source = [&](union_vec4_uint (&packed)[2], const Element* source_ptr,
                                   const int source_stride, const bool vector_ok) {
                if constexpr (FullTile && WARP_M == 32) {
                    const int first_row = row_base < max_seqlen_q ? row_base : max_seqlen_q - 1;
                    const int second_row = row_base + 16 < max_seqlen_q ? row_base + 16 : max_seqlen_q - 1;
                    const uint32_t first_offset = static_cast<uint32_t>((static_cast<uint64_t>(first_row) * source_stride + col_base) * sizeof(Element));
                    const uint32_t second_offset = static_cast<uint32_t>((static_cast<uint64_t>(second_row) * source_stride + col_base) * sizeof(Element));
                    asm volatile("global_load_dwordx4 %0, %2, %4\n\t"
                                 "global_load_dwordx4 %1, %3, %4\n\t"
                                 "s_waitcnt vmcnt(0)\n\t"
                                 : "=&v"(packed[0].u32), "=&v"(packed[1].u32)
                                 : "v"(first_offset), "v"(second_offset), "s"(source_ptr)
                                 : "memory");
                } else {
                    #pragma unroll
                    for (int row_fragment = 0; row_fragment < WARP_M / 16; ++row_fragment) {
                        const int source_row = row_base + row_fragment * 16;
                        const int load_row = source_row < max_seqlen_q ? source_row : max_seqlen_q - 1;
                        const uint32_t byte_offset = static_cast<uint32_t>((static_cast<uint64_t>(load_row) * source_stride + col_base) * sizeof(Element));
                        if constexpr (FullTile) {
                            asm volatile("global_load_dwordx4 %0, %1, %2\n\t"
                                         "s_waitcnt vmcnt(0)\n\t"
                                         : "=&v"(packed[row_fragment].u32) : "v"(byte_offset), "s"(source_ptr) : "memory");
                        } else if (vector_ok && col_base + 7 < max_seqlen_k) {
                            const uint32_t second_offset = byte_offset + kMtnStride * sizeof(Element);
                            asm volatile("global_load_dwordx2 %0, %2, %4\n\t"
                                         "global_load_dwordx2 %1, %3, %4\n\t"
                                         "s_waitcnt vmcnt(0)\n\t"
                                         : "=&v"(packed[row_fragment].u64[0]), "=&v"(packed[row_fragment].u64[1])
                                         : "v"(byte_offset), "v"(second_offset), "s"(source_ptr)
                                         : "memory");
                        } else if (vector_ok && col_base + 3 < max_seqlen_k) {
                            asm volatile("global_load_dwordx2 %0, %1, %2\n\t"
                                         "s_waitcnt vmcnt(0)\n\t"
                                         : "=&v"(packed[row_fragment].u64[0])
                                         : "v"(byte_offset), "s"(source_ptr) : "memory");
                        }
                    }
                }
            };

            if constexpr (Use_additive_mask) {
                load_source(additive_v, additive_mask_ptr, additive_mask_seq_q_stride, additive_vector_ok);
            }
            if constexpr (Use_attn_bias) {
                load_source(bias_v, attn_bias_ptr, attn_bias_seq_q_stride, bias_vector_ok);
            }

            // Use vector loads for complete four-column groups, scalar loads at tails.
            auto apply_source = [&](const union_vec4_uint (&packed)[2], const Element* src,
                                    const int src_stride, const bool vector_ok) {
                #pragma unroll
                for (int min_tile_m = 0; min_tile_m < WARP_M / 16; ++min_tile_m) {
                    const int row = row_base + min_tile_m * 16;
                    const bool row_ok = row < max_seqlen_q;
                    if constexpr (FullTile) {
                        #pragma unroll
                        for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                            const uint64_t raw = packed[min_tile_m].u64[min_tile_n];
                            union_vec2_f16x2<Element> lo, hi;
                            lo.i32[0] = static_cast<int32_t>(static_cast<uint32_t>(raw));
                            hi.i32[0] = static_cast<int32_t>(static_cast<uint32_t>(raw >> 32));
                            #pragma unroll
                            for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                                const Element v = (vec_idx < 2) ? lo.f16[vec_idx] : hi.f16[vec_idx - 2];
                                // Branchless skip: adding zero is a no-op.
                                const float delta = row_ok ? static_cast<float>(v) * inv_softmax_scale : 0.f;
                                tensor[s_tile_id][min_tile_n * 2 + min_tile_m].f32[vec_idx] += delta;
                            }
                        }
                    } else {
                        // Clamp invalid rows; their delta is zero.
                        const int64_t row_off = row_ok ? (int64_t)row * src_stride : 0;
                        #pragma unroll
                        for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                            const int col = col_base + min_tile_n * kMtnStride;
                            const bool vector_col = vector_ok && (col + 3) < max_seqlen_k;
                            const uint64_t raw = packed[min_tile_m].u64[min_tile_n];
                            union_vec2_f16x2<Element> lo, hi;
                            lo.i32[0] = static_cast<int32_t>(static_cast<uint32_t>(raw));
                            hi.i32[0] = static_cast<int32_t>(static_cast<uint32_t>(raw >> 32));
                            #pragma unroll
                            for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                                const int col_cur = col + vec_idx;
                                const bool oob = !row_ok || col_cur >= max_seqlen_k;
                                const int safe_col = col_cur < max_seqlen_k ? col_cur : 0;
                                const Element v = vector_col
                                    ? ((vec_idx < 2) ? lo.f16[vec_idx] : hi.f16[vec_idx - 2])
                                    : src[row_off + safe_col];
                                // A zero delta avoids per-element exec changes.
                                const float delta = oob ? 0.f : static_cast<float>(v) * inv_softmax_scale;
                                tensor[s_tile_id][min_tile_n * 2 + min_tile_m].f32[vec_idx] += delta;
                            }
                        }
                    }
                }
            };

            // Stage 3: apply the completed additive and bias fragments.
            if constexpr (Use_additive_mask) {
                apply_source(additive_v, additive_mask_ptr, additive_mask_seq_q_stride, additive_vector_ok);
            }
            if constexpr (Use_attn_bias) {
                apply_source(bias_v, attn_bias_ptr, attn_bias_seq_q_stride, bias_vector_ok);
            }
        }
    }
}

template<bool Use_mask, bool Use_additive_mask, bool Use_attn_bias, bool FullTile, typename Element, typename DataType, int WARP_M, int WARP_N,
          int Mtile = (WARP_M / 32 > 0) ? (WARP_M / 32) : 1>
inline __device__ void apply_attnmask_bias(DataType tensor[Mtile * (WARP_N / 32)][4],
        const uint8_t* mask_ptr, const int mask_seq_q_stride, const Element* additive_mask_ptr, const int additive_mask_seq_q_stride,
        const Element* attn_bias_ptr, const int attn_bias_seq_q_stride, const int row_idx_offset_, const int col_idx_offset_,
        const int max_seqlen_q, const int max_seqlen_k, const float masked_value, const float inv_softmax_scale) {
    if constexpr (Use_mask) {
        apply_attnmask_mask<Element, DataType, WARP_M, WARP_N, FullTile, Mtile>(
            tensor, mask_ptr, mask_seq_q_stride, row_idx_offset_, col_idx_offset_,
            max_seqlen_q, max_seqlen_k, masked_value);
    }
    if constexpr (Use_additive_mask || Use_attn_bias) {
        apply_attnmask_additive_bias<Use_additive_mask, Use_attn_bias, Element, DataType, WARP_M, WARP_N, FullTile, Mtile>(
            tensor, additive_mask_ptr, additive_mask_seq_q_stride, attn_bias_ptr, attn_bias_seq_q_stride,
            row_idx_offset_, col_idx_offset_, max_seqlen_q, max_seqlen_k, inv_softmax_scale);
    }
}

// Check that the aligned 12-byte window stays within the allocation and row end.
inline __device__ bool attnmask_bool_window_fits(
        const uint8_t* mask_ptr, uint64_t row_offset, int column, int key_length) {
    const uint64_t source_alignment = reinterpret_cast<uintptr_t>(mask_ptr) & 3;
    const uint64_t aligned_offset = (source_alignment + row_offset + column) & ~uint64_t(3);
    return column + 7 < key_length && aligned_offset >= source_alignment &&
           aligned_offset + 12 <= source_alignment + row_offset + key_length;
}

// Restore the byte offset after the aligned window has arrived.
inline __device__ void load_attnmask_bool_window(
        union_vec2_uint& fragment, const uint8_t* mask_ptr, uint64_t row_offset, int column) {
    const uintptr_t source_address = reinterpret_cast<uintptr_t>(mask_ptr);
    const auto* aligned_source = reinterpret_cast<const uint8_t*>(source_address & ~uintptr_t(3));
    const uint32_t byte_offset = static_cast<uint32_t>((source_address & 3) + row_offset + column);
    const uint32_t aligned_offset = byte_offset & ~uint32_t(3);
    union_vec4_uint words;
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("global_load_dwordx2 %0, %2, %3\n\t"
                 "global_load_dword %1, %2, %3 offset:8\n\t"
                 "s_waitcnt vmcnt(0)\n\t"
                 : "=&v"(words.u64[0]), "=&v"(words.u32.z)
                 : "v"(aligned_offset), "s"(aligned_source)
                 : "memory");
    __builtin_amdgcn_sched_barrier(0);
    fragment.u32.x = __builtin_amdgcn_alignbyte(words.u32.y, words.u32.x, byte_offset & 3);
    fragment.u32.y = __builtin_amdgcn_alignbyte(words.u32.z, words.u32.y, byte_offset & 3);
}

// Short tails are packed before QK so byte temporaries do not stay live.
inline __device__ uint32_t load_attnmask_bool_tail_word(
        const uint8_t* mask_ptr, uint64_t row_offset, int column, int key_length) {
    uint32_t byte_offsets[4];
    #pragma unroll
    for (int byte_index = 0; byte_index < 4; ++byte_index) {
        const int source_column = column + byte_index < key_length ? column + byte_index : 0;
        byte_offsets[byte_index] = static_cast<uint32_t>(row_offset + source_column);
    }
    union_vec4_uint byte_values;
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("global_load_ubyte %0, %4, %8\n\t"
                 "global_load_ubyte %1, %5, %8\n\t"
                 "global_load_ubyte %2, %6, %8\n\t"
                 "global_load_ubyte %3, %7, %8\n\t"
                 "s_waitcnt vmcnt(0)\n\t"
                 : "=&v"(byte_values.u32.x), "=&v"(byte_values.u32.y),
                   "=&v"(byte_values.u32.z), "=&v"(byte_values.u32.w)
                 : "v"(byte_offsets[0]), "v"(byte_offsets[1]),
                   "v"(byte_offsets[2]), "v"(byte_offsets[3]), "s"(mask_ptr)
                 : "memory");
    __builtin_amdgcn_sched_barrier(0);
    return byte_values.u32.x | (byte_values.u32.y << 8) |
           (byte_values.u32.z << 16) | (byte_values.u32.w << 24);
}

// Load packed fragments before QK; apply waits before consuming them.
template<int WARP_M, int WARP_N, bool FullTile,
          int Mtile = (WARP_M / 32 > 0) ? (WARP_M / 32) : 1>
inline __device__ void load_attnmask_mask_fragment_tiled(
        union_vec2_uint (&fragment)[Mtile * (WARP_N / 32)][2], const uint8_t* mask_ptr,
        const int mask_seq_q_stride,
        const int row_idx_offset_, const int col_idx_offset_,
        const int max_seqlen_q, const int max_seqlen_k) {

    const int lane_id = threadIdx.x & 63;
    const int lane_row = row_idx_offset_ + (lane_id & 15);
    const int lane_col = col_idx_offset_ + 16 * ((lane_id >> 5) & 1) + 8 * ((lane_id >> 4) & 1);
    const bool vector_ok = (mask_seq_q_stride & 3) == 0;

    #pragma unroll
    for (int m_idx = 0; m_idx < Mtile; ++m_idx) {
        const int row_base = lane_row + m_idx * 32;
        #pragma unroll
        for (int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
            const int col_base = lane_col + n_idx * 32;
            const int s_tile_id = m_idx + n_idx * Mtile;
            #pragma unroll
            for (int min_tile_m = 0; min_tile_m < WARP_M / 16; ++min_tile_m) {
                const int row = row_base + min_tile_m * 16;
                const int load_row = row < max_seqlen_q ? row : max_seqlen_q - 1;
                const uint64_t row_offset = static_cast<uint64_t>(load_row) * mask_seq_q_stride;
                if constexpr (FullTile) {
                    const uint32_t byte_offset = static_cast<uint32_t>(row_offset + col_base);
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("global_load_dwordx2 %0, %1, %2\n\t"
                                 : "=&v"(fragment[s_tile_id][min_tile_m].u64)
                                 : "v"(byte_offset), "s"(mask_ptr)
                                 : "memory");
                    __builtin_amdgcn_sched_barrier(0);
                } else if (!vector_ok && attnmask_bool_window_fits(
                               mask_ptr, row_offset, col_base, max_seqlen_k)) {
                    load_attnmask_bool_window(
                        fragment[s_tile_id][min_tile_m], mask_ptr, row_offset, col_base);
                } else {
                    #pragma unroll
                    for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                        const int column = col_base + min_tile_n * 4;
                        uint32_t& mask_word = min_tile_n == 0
                            ? fragment[s_tile_id][min_tile_m].u32.x
                            : fragment[s_tile_id][min_tile_m].u32.y;
                        if (vector_ok && column + 3 < max_seqlen_k) {
                            const uint32_t byte_offset = static_cast<uint32_t>(row_offset + column);
                            __builtin_amdgcn_sched_barrier(0);
                            asm volatile("global_load_dword %0, %1, %2\n\t"
                                         "s_waitcnt vmcnt(0)\n\t"
                                         : "=&v"(mask_word)
                                         : "v"(byte_offset), "s"(mask_ptr)
                                         : "memory");
                            __builtin_amdgcn_sched_barrier(0);
                        } else {
                            mask_word = load_attnmask_bool_tail_word(
                                mask_ptr, row_offset, column, max_seqlen_k);
                        }
                    }
                }
            }
        }
    }
}

template<typename Element, typename DataType, int WARP_M, int WARP_N, bool FullTile,
          int Mtile = (WARP_M / 32 > 0) ? (WARP_M / 32) : 1>
inline __device__ void apply_attnmask_mask_fragment_tiled(
        DataType tensor[Mtile * (WARP_N / 32)][4],
        const union_vec2_uint (&fragment)[Mtile * (WARP_N / 32)][2],
        const uint8_t* mask_ptr, const int mask_seq_q_stride,
        const int row_idx_offset_, const int col_idx_offset_,
        const int max_seqlen_q, const int max_seqlen_k, const float masked_value) {

    const int lane_id = threadIdx.x & 63;
    const int lane_row = row_idx_offset_ + (lane_id & 15);
    const int lane_col = col_idx_offset_ + 16 * ((lane_id >> 5) & 1) + 8 * ((lane_id >> 4) & 1);
    flash::wait_buffer_data_arrived<false>(0);

    #pragma unroll
    for (int m_idx = 0; m_idx < Mtile; ++m_idx) {
        const int row_base = lane_row + m_idx * 32;
        #pragma unroll
        for (int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
            const int col_base = lane_col + n_idx * 32;
            const int s_tile_id = m_idx + n_idx * Mtile;
            #pragma unroll
            for (int min_tile_m = 0; min_tile_m < WARP_M / 16; ++min_tile_m) {
                const int row = row_base + min_tile_m * 16;
                const bool row_ok = row < max_seqlen_q;
                uint32_t first_word = fragment[s_tile_id][min_tile_m].u32.x;
                uint32_t second_word = fragment[s_tile_id][min_tile_m].u32.y;
                #pragma unroll
                for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    const uint32_t mask_word = min_tile_n == 0 ? first_word : second_word;
                    #pragma unroll
                    for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                        const int column = col_base + min_tile_n * 4 + vec_idx;
                        const bool oob = !row_ok || (!FullTile && column >= max_seqlen_k);
                        const uint32_t keep = (mask_word >> (8 * vec_idx)) & 0xffu;
                        const float current = tensor[s_tile_id][min_tile_n * 2 + min_tile_m].f32[vec_idx];
                        tensor[s_tile_id][min_tile_n * 2 + min_tile_m].f32[vec_idx] =
                            (oob || keep == 0u) ? masked_value : current;
                    }
                }
            }
        }
    }
}

// Read an aligned window within a complete source row, then restore its halfword offset.
template<typename Element>
inline __device__ void load_attnmask_aligned_window(
        union_vec4_uint& fragment, const Element* source, int stride, int row, int column) {
    const uintptr_t source_address = reinterpret_cast<uintptr_t>(source);
    const auto* aligned_source = reinterpret_cast<const Element*>(source_address & ~uintptr_t(3));
    const uint32_t byte_offset = static_cast<uint32_t>(
        (static_cast<uint64_t>(row) * stride + column) * sizeof(Element) + (source_address & 3));
    const uint32_t aligned_offset = byte_offset & ~uint32_t(3);
    vec4_uint words;
    uint32_t trailing_word;
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("global_load_dwordx4 %0, %2, %3\n\t"
                 "global_load_dword %1, %2, %3 offset:16\n\t"
                 "s_waitcnt vmcnt(0)\n\t"
                 : "=&v"(words), "=&v"(trailing_word)
                 : "v"(aligned_offset), "s"(aligned_source) : "memory");
    __builtin_amdgcn_sched_barrier(0);
    if ((byte_offset & 2) != 0) {
        fragment.u32.x = (words[0] >> 16) | (words[1] << 16);
        fragment.u32.y = (words[1] >> 16) | (words[2] << 16);
        fragment.u32.z = (words[2] >> 16) | (words[3] << 16);
        fragment.u32.w = (words[3] >> 16) | (trailing_word << 16);
    } else {
        fragment.u32.x = words[0];
        fragment.u32.y = words[1];
        fragment.u32.z = words[2];
        fragment.u32.w = words[3];
    }
}

// Packed prefetch: full tiles use dwordx4; bounded tiles preserve invalid halves.
template<bool Use_additive_mask, bool Use_attn_bias, typename Element,
          int WARP_M, int WARP_N, bool FullTile,
          AttnMaskPackedLoad LoadPolicy = AttnMaskPackedLoad::Bounded,
          int Mtile = (WARP_M / 32 > 0) ? (WARP_M / 32) : 1>
inline __device__ void load_attnmask_additive_bias_fragment(
        union_vec4_uint (&additive_v)[Mtile * (WARP_N / 32)][2],
        union_vec4_uint (&bias_v)[Mtile * (WARP_N / 32)][2],
        const Element* additive_mask_ptr, const int additive_mask_seq_q_stride,
        const Element* attn_bias_ptr, const int attn_bias_seq_q_stride,
        const int row_idx_offset_, const int col_idx_offset_,
        const int max_seqlen_q, const int max_seqlen_k) {

    if constexpr (FullTile) {
        const int lane_id = threadIdx.x & 63;
        const int lane_row = row_idx_offset_ + (lane_id & 15);
        const int lane_col = col_idx_offset_ + 16 * ((lane_id >> 5) & 1) + 8 * ((lane_id >> 4) & 1);

        #pragma unroll
        for (int m_idx = 0; m_idx < Mtile; ++m_idx) {
            const int row_base = lane_row + m_idx * 32;
            #pragma unroll
            for (int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                const int col_base = lane_col + n_idx * 32;
                const int s_tile_id = m_idx + n_idx * Mtile;
                #pragma unroll
                for (int min_tile_m = 0; min_tile_m < WARP_M / 16; ++min_tile_m) {
                    const int row = row_base + min_tile_m * 16;
                    const int load_row = row < max_seqlen_q ? row : max_seqlen_q - 1;
                    if constexpr (Use_additive_mask) {
                        const uint32_t byte_off = (uint32_t)(((uint64_t)load_row * (uint64_t)additive_mask_seq_q_stride + (uint64_t)col_base) * (uint64_t)sizeof(Element));
                        __builtin_amdgcn_sched_barrier(0);
                        asm volatile("global_load_dwordx4 %0, %1, %2\n\t"
                                     : "=&v"(additive_v[s_tile_id][min_tile_m].u32)
                                     : "v"(byte_off), "s"(additive_mask_ptr)
                                     : "memory");
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    if constexpr (Use_attn_bias) {
                        const uint32_t byte_off = (uint32_t)(((uint64_t)load_row * (uint64_t)attn_bias_seq_q_stride + (uint64_t)col_base) * (uint64_t)sizeof(Element));
                        __builtin_amdgcn_sched_barrier(0);
                        asm volatile("global_load_dwordx4 %0, %1, %2\n\t"
                                     : "=&v"(bias_v[s_tile_id][min_tile_m].u32)
                                     : "v"(byte_off), "s"(attn_bias_ptr)
                                     : "memory");
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
        }
    } else {
        const int lane_id = threadIdx.x & 63;
        const int lane_row = row_idx_offset_ + (lane_id & 15);
        const int lane_col = col_idx_offset_ + 16 * ((lane_id >> 5) & 1) + 8 * ((lane_id >> 4) & 1);

        auto load_source = [&](auto use_tag,
                               union_vec4_uint (&dst)[Mtile * (WARP_N / 32)][2],
                               const Element* src, const int stride) {
            constexpr bool Use = decltype(use_tag)::value;
            if constexpr (Use) {
                const bool vec4 = (stride & 7) == 0;
                const bool vec2 = (stride & 1) == 0;
                #pragma unroll
                for (int m_idx = 0; m_idx < Mtile; ++m_idx) {
                    const int row_base = lane_row + m_idx * 32;
                    #pragma unroll
                    for (int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                        const int col_base = lane_col + n_idx * 32;
                        const int s_tile_id = m_idx + n_idx * Mtile;
                        #pragma unroll
                        for (int min_tile_m = 0; min_tile_m < WARP_M / 16; ++min_tile_m) {
                            const int row = row_base + min_tile_m * 16;
                            const int load_row = row < max_seqlen_q ? row : max_seqlen_q - 1;
                            if constexpr (LoadPolicy == AttnMaskPackedLoad::AlignedWindow) {
                                // Both the prefix and the extra dword stay inside this source row.
                                if (col_base > 0 && col_base + 10 <= max_seqlen_k) {
                                    load_attnmask_aligned_window(dst[s_tile_id][min_tile_m], src,
                                                                stride, load_row, col_base);
                                    continue;
                                }
                            }
                            if (vec4 && col_base + 8 <= max_seqlen_k) {
                                const uint32_t byte_off = (uint32_t)(((uint64_t)load_row * (uint64_t)stride + (uint64_t)col_base) * (uint64_t)sizeof(Element));
                                __builtin_amdgcn_sched_barrier(0);
                                asm volatile("global_load_dwordx4 %0, %1, %2\n\t"
                                             : "=&v"(dst[s_tile_id][min_tile_m].u32)
                                             : "v"(byte_off), "s"(src)
                                             : "memory");
                                __builtin_amdgcn_sched_barrier(0);
                            } else {
                                #pragma unroll
                                for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                                    const int col = col_base + min_tile_n * 4;
                                    if (vec2 && col + 4 <= max_seqlen_k) {
                                        const uint32_t byte_off = (uint32_t)(((uint64_t)load_row * (uint64_t)stride + (uint64_t)col) * (uint64_t)sizeof(Element));
                                        __builtin_amdgcn_sched_barrier(0);
                                        asm volatile("global_load_dwordx2 %0, %1, %2\n\t"
                                                     : "=&v"(dst[s_tile_id][min_tile_m].u64[min_tile_n])
                                                     : "v"(byte_off), "s"(src)
                                                     : "memory");
                                        __builtin_amdgcn_sched_barrier(0);
                                    } else {
                                        // Assemble bits explicitly to avoid f16/i32 union miscompilation.
                                        uint32_t lo_bits = 0, hi_bits = 0;
                                        #pragma unroll
                                        for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                                            const int col_cur = col + vec_idx;
                                            uint32_t bits = 0;
                                            if (col_cur < max_seqlen_k)
                                                bits = __builtin_bit_cast(uint16_t, src[(int64_t)load_row * stride + col_cur]);
                                            if (vec_idx < 2)
                                                lo_bits |= bits << (16 * vec_idx);
                                            else
                                                hi_bits |= bits << (16 * (vec_idx - 2));
                                        }
                                        dst[s_tile_id][min_tile_m].u64[min_tile_n] = (uint64_t)lo_bits | ((uint64_t)hi_bits << 32);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        };

        load_source(std::integral_constant<bool, Use_additive_mask>{},
                    additive_v, additive_mask_ptr, additive_mask_seq_q_stride);
        load_source(std::integral_constant<bool, Use_attn_bias>{},
                    bias_v, attn_bias_ptr, attn_bias_seq_q_stride);
    }
}

// Apply after QK; invalid rows/columns add zero to already-masked scores.
template<bool Use_additive_mask, bool Use_attn_bias, typename Element, typename DataType,
          int WARP_M, int WARP_N, bool FullTile, int Mtile = (WARP_M / 32 > 0) ? (WARP_M / 32) : 1>
inline __device__ void apply_attnmask_additive_bias_fragment(
        DataType tensor[Mtile * (WARP_N / 32)][4],
        const union_vec4_uint (&additive_v)[Mtile * (WARP_N / 32)][2],
        const union_vec4_uint (&bias_v)[Mtile * (WARP_N / 32)][2],
        const int row_idx_offset_, const int col_idx_offset_,
        const int max_seqlen_q, const int max_seqlen_k,
        const float inv_softmax_scale) {

    const int lane_id = threadIdx.x & 63;
    const int lane_row = row_idx_offset_ + (lane_id & 15);
    const int lane_col = col_idx_offset_ + 16 * ((lane_id >> 5) & 1) + 8 * ((lane_id >> 4) & 1);
    flash::wait_buffer_data_arrived<false>(0);

    auto apply_source = [&](const union_vec4_uint (&packed)[Mtile * (WARP_N / 32)][2]) {
        #pragma unroll
        for (int m_idx = 0; m_idx < Mtile; ++m_idx) {
            const int row_base = lane_row + m_idx * 32;
            #pragma unroll
            for (int n_idx = 0; n_idx < (WARP_N / 32); ++n_idx) {
                const int col_base = lane_col + n_idx * 32;
                const int s_tile_id = m_idx + n_idx * Mtile;
                #pragma unroll
                for (int min_tile_m = 0; min_tile_m < WARP_M / 16; ++min_tile_m) {
                    const int row = row_base + min_tile_m * 16;
                    const bool row_ok = row < max_seqlen_q;
                    #pragma unroll
                    for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                        const int col = col_base + min_tile_n * 4;
                        const uint64_t raw = packed[s_tile_id][min_tile_m].u64[min_tile_n];
                        union_vec2_f16x2<Element> lo, hi;
                        lo.i32[0] = static_cast<int32_t>(static_cast<uint32_t>(raw));
                        hi.i32[0] = static_cast<int32_t>(static_cast<uint32_t>(raw >> 32));
                        #pragma unroll
                        for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                            const int col_cur = col + vec_idx;
                            const bool ok = row_ok && (FullTile || col_cur < max_seqlen_k);
                            const Element v = (vec_idx < 2)
                                ? lo.f16[vec_idx] : hi.f16[vec_idx - 2];
                            const float delta = ok
                                ? static_cast<float>(v) * inv_softmax_scale : 0.f;
                            tensor[s_tile_id][min_tile_n * 2 + min_tile_m].f32[vec_idx] += delta;
                        }
                    }
                }
            }
        }
    };

    if constexpr (Use_additive_mask) {
        apply_source(additive_v);
    }
    if constexpr (Use_attn_bias) {
        apply_source(bias_v);
    }
}

// Raw: load before QK, wait on scalar outputs, then decode and apply.
// Scalar halves use one dword each; packed pairs use the first two dwords.
template<typename PrefetchConfig, typename Element>
inline __device__ void load_attnmask_raw_fragment(
        union_vec4_uint (&fragments)[2][2], const Element* source,
        const int source_stride, const int row_offset, const int column_offset,
        const int max_seqlen_q, const int max_seqlen_k) {
    const int query_length = PrefetchConfig::kStaticQueryLength == -1
        ? max_seqlen_q : PrefetchConfig::kStaticQueryLength;
    const int key_length = PrefetchConfig::kStaticKeyLength == -1
        ? max_seqlen_k : PrefetchConfig::kStaticKeyLength;
    const int lane_id = threadIdx.x & 63;
    const int source_row = min(row_offset + (lane_id & 15), query_length - 1);
    const int lane_column = 16 * ((lane_id >> 5) & 1) + 8 * ((lane_id >> 4) & 1);
    #pragma unroll
    for (int tile_index = 0; tile_index < 2; ++tile_index) {
        #pragma unroll
        for (int fragment_half = 0; fragment_half < 2; ++fragment_half) {
            const int column = column_offset + lane_column + tile_index * 32 + fragment_half * 4;
            const uint32_t first_offset = static_cast<uint32_t>(
                (static_cast<uint64_t>(source_row) * source_stride + min(column, key_length - 1)) * sizeof(Element));
            const uint32_t second_offset = static_cast<uint32_t>(
                (static_cast<uint64_t>(source_row) * source_stride + min(column + 1, key_length - 1)) * sizeof(Element));
            const uint32_t third_offset = static_cast<uint32_t>(
                (static_cast<uint64_t>(source_row) * source_stride + min(column + 2, key_length - 1)) * sizeof(Element));
            const uint32_t fourth_offset = static_cast<uint32_t>(
                (static_cast<uint64_t>(source_row) * source_stride + min(column + 3, key_length - 1)) * sizeof(Element));
            auto& fragment = fragments[tile_index][fragment_half];
            __builtin_amdgcn_sched_barrier(0);
            if constexpr (PrefetchConfig::kAddressVectorize) {
                const uint32_t packed_pairs = column + 3 < key_length && ((reinterpret_cast<uintptr_t>(source) + first_offset) & 3) == 0;
                uint64_t saved_exec;
                // One asm prevents PHI copies of pending loads; dword paths need 4B alignment.
                __builtin_amdgcn_sched_barrier(0);
                asm volatile(
                    "v_mov_b32 %2, 0\n\t"
                    "v_mov_b32 %3, 0\n\t"
                    "v_cmp_ne_u32_e64 vcc, 0, %10\n\t"
                    "s_and_saveexec_b64 %4, vcc\n\t"
                    "global_load_dword %0, %5, %9\n\t"
                    "global_load_dword %1, %5, %9 offset:4\n\t"
                    "s_mov_b64 exec, %4\n\t"
                    "v_cmp_eq_u32_e64 vcc, 0, %10\n\t"
                    "s_and_saveexec_b64 %4, vcc\n\t"
                    "global_load_ushort %0, %5, %9\n\t"
                    "global_load_ushort %1, %6, %9\n\t"
                    "global_load_ushort %2, %7, %9\n\t"
                    "global_load_ushort %3, %8, %9\n\t"
                    "s_mov_b64 exec, %4\n\t"
                    : "=&v"(fragment.u32.x), "=&v"(fragment.u32.y),
                      "=&v"(fragment.u32.z), "=&v"(fragment.u32.w), "=&s"(saved_exec)
                    : "v"(first_offset), "v"(second_offset), "v"(third_offset),
                      "v"(fourth_offset), "s"(source), "v"(packed_pairs)
                    : "memory", "vcc", "scc", "exec");
                    __builtin_amdgcn_sched_barrier(0);
            } else {
                __builtin_amdgcn_sched_barrier(0);
                asm volatile(
                    "global_load_ushort %0, %4, %8\n\t"
                    "global_load_ushort %1, %5, %8\n\t"
                    "global_load_ushort %2, %6, %8\n\t"
                    "global_load_ushort %3, %7, %8\n\t"
                    : "=&v"(fragment.u32.x), "=&v"(fragment.u32.y),
                      "=&v"(fragment.u32.z), "=&v"(fragment.u32.w)
                    : "v"(first_offset), "v"(second_offset), "v"(third_offset),
                      "v"(fourth_offset), "s"(source) : "memory");
                __builtin_amdgcn_sched_barrier(0);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
    }
}

// Read/write operands prevent fragment decoding from moving above readiness.
template<bool UseAdditive>
inline __device__ void wait_attnmask_raw_fragments(
        union_vec4_uint (&additive)[2][2], union_vec4_uint (&bias)[2][2]) {
    if constexpr (UseAdditive) {
        asm volatile("s_waitcnt vmcnt(0)\n\t"
            : "+v"(additive[0][0].u32.x),
              "+v"(additive[0][0].u32.y),
              "+v"(additive[0][0].u32.z),
              "+v"(additive[0][0].u32.w),
              "+v"(additive[0][1].u32.x),
              "+v"(additive[0][1].u32.y),
              "+v"(additive[0][1].u32.z),
              "+v"(additive[0][1].u32.w),
              "+v"(additive[1][0].u32.x),
              "+v"(additive[1][0].u32.y),
              "+v"(additive[1][0].u32.z),
              "+v"(additive[1][0].u32.w),
              "+v"(additive[1][1].u32.x),
              "+v"(additive[1][1].u32.y),
              "+v"(additive[1][1].u32.z),
              "+v"(additive[1][1].u32.w),
              "+v"(bias[0][0].u32.x),
              "+v"(bias[0][0].u32.y),
              "+v"(bias[0][0].u32.z),
              "+v"(bias[0][0].u32.w),
              "+v"(bias[0][1].u32.x),
              "+v"(bias[0][1].u32.y),
              "+v"(bias[0][1].u32.z),
              "+v"(bias[0][1].u32.w),
              "+v"(bias[1][0].u32.x),
              "+v"(bias[1][0].u32.y),
              "+v"(bias[1][0].u32.z),
              "+v"(bias[1][0].u32.w),
              "+v"(bias[1][1].u32.x),
              "+v"(bias[1][1].u32.y),
              "+v"(bias[1][1].u32.z),
              "+v"(bias[1][1].u32.w)
            : : "memory");
    } else {
        asm volatile("s_waitcnt vmcnt(0)\n\t"
            : "+v"(bias[0][0].u32.x),
              "+v"(bias[0][0].u32.y),
              "+v"(bias[0][0].u32.z),
              "+v"(bias[0][0].u32.w),
              "+v"(bias[0][1].u32.x),
              "+v"(bias[0][1].u32.y),
              "+v"(bias[0][1].u32.z),
              "+v"(bias[0][1].u32.w),
              "+v"(bias[1][0].u32.x),
              "+v"(bias[1][0].u32.y),
              "+v"(bias[1][0].u32.z),
              "+v"(bias[1][0].u32.w),
              "+v"(bias[1][1].u32.x),
              "+v"(bias[1][1].u32.y),
              "+v"(bias[1][1].u32.z),
              "+v"(bias[1][1].u32.w)
            : : "memory");
    }
}

template<typename PrefetchConfig, typename Element, typename DataType>
inline __device__ void apply_attnmask_raw_fragment(
        DataType (&tensor)[2][4], const union_vec4_uint (&fragments)[2][2],
        const Element* source, const int source_stride,
        const int row_offset, const int column_offset,
        const int max_seqlen_q, const int max_seqlen_k, const float inv_softmax_scale) {
    const int query_length = PrefetchConfig::kStaticQueryLength == -1
        ? max_seqlen_q : PrefetchConfig::kStaticQueryLength;
    const int key_length = PrefetchConfig::kStaticKeyLength == -1
        ? max_seqlen_k : PrefetchConfig::kStaticKeyLength;
    const int lane_id = threadIdx.x & 63;
    const int row = row_offset + (lane_id & 15);
    const int source_row = min(row, query_length - 1);
    const int lane_column = 16 * ((lane_id >> 5) & 1) + 8 * ((lane_id >> 4) & 1);
    #pragma unroll
    for (int tile_index = 0; tile_index < 2; ++tile_index) {
        #pragma unroll
        for (int fragment_half = 0; fragment_half < 2; ++fragment_half) {
            const int column = column_offset + lane_column + tile_index * 32 + fragment_half * 4;
            const uintptr_t address = reinterpret_cast<uintptr_t>(source) +
                (static_cast<uint64_t>(source_row) * source_stride + min(column, key_length - 1)) * sizeof(Element);
            const bool packed_pairs = PrefetchConfig::kAddressVectorize
                && column + 3 < key_length && (address & 3) == 0;
            #pragma unroll
            for (int element_index = 0; element_index < 4; ++element_index) {
                const auto& words = fragments[tile_index][fragment_half].u32;
                const uint32_t pair_bits = element_index < 2 ? words.x : words.y;
                const uint32_t scalar_bits = element_index == 0 ? words.x
                    : element_index == 1 ? words.y : element_index == 2 ? words.z : words.w;
                const uint32_t raw_bits = packed_pairs
                    ? pair_bits >> (16 * (element_index & 1)) : scalar_bits;
                const Element value = __builtin_bit_cast(Element, static_cast<uint16_t>(raw_bits));
                const float delta = row < query_length && column + element_index < key_length
                    ? static_cast<float>(value) * inv_softmax_scale : 0.f;
                tensor[tile_index][fragment_half * 2].f32[element_index] += delta;
            }
        }
    }
}

// One tile owns modifier loads before QK and waits before applying them.
template<typename KernelTraits, typename Config, bool UseMask, bool UseAdditive, bool UseBias,
         AttnMaskFragmentKind Kind = Config::kFragmentKind>
struct AttnMaskTile {
    static_assert(Kind == AttnMaskFragmentKind::Direct);
    using Element = typename KernelTraits::Element;
    static constexpr int kWaveM = KernelTraits::kWaveM;
    static constexpr int kBlockN = KernelTraits::kBlockN;
    static constexpr int kSlots = (kWaveM / 32 > 0 ? kWaveM / 32 : 1) * (kBlockN / 32);

    template<typename Params>
    inline __device__ void load(const Params&, const uint8_t*, const Element*, const Element*,
                                int, int, int, int, bool) {}

    template<typename DataType, typename Params>
    inline __device__ void apply(
            DataType (&scores)[kSlots][4], const Params& params,
            const uint8_t* mask, const Element* additive, const Element* bias,
            int row, int column, int query_length, int key_length, bool full_tile) {
        if constexpr (UseMask || UseAdditive || UseBias) {
            auto apply_tile = [&](auto full_tag) {
                apply_attnmask_bias<UseMask, UseAdditive, UseBias, full_tag.value,
                    Element, DataType, kWaveM, kBlockN>(
                    scores, mask, params.mask_seq_q_stride,
                    additive, params.additive_mask_seq_q_stride,
                    bias, params.attn_bias_seq_q_stride, row, column,
                    query_length, key_length, params.masked_value, 1.0f / params.scale_softmax);
            };
            if (full_tile) apply_tile(std::true_type{});
            else apply_tile(std::false_type{});
        }
    }
};

template<typename KernelTraits, typename Config, bool UseMask, bool UseAdditive, bool UseBias>
struct AttnMaskTile<KernelTraits, Config, UseMask, UseAdditive, UseBias, AttnMaskFragmentKind::Packed> {
    using Element = typename KernelTraits::Element;
    static constexpr int kWaveM = KernelTraits::kWaveM;
    static constexpr int kBlockN = KernelTraits::kBlockN;
    static constexpr int kSlots = (kWaveM / 32 > 0 ? kWaveM / 32 : 1) * (kBlockN / 32);
    union_vec2_uint mask_fragment[UseMask ? kSlots : 1][2] = {};
    union_vec4_uint additive_fragment[UseAdditive ? kSlots : 1][2] = {};
    union_vec4_uint bias_fragment[(UseAdditive || UseBias) ? kSlots : 1][2] = {};

    inline __device__ auto& additive_storage() {
        if constexpr (UseAdditive) return additive_fragment;
        else return bias_fragment;
    }

    template<typename Params>
    inline __device__ void load(
            const Params& params, const uint8_t* mask, const Element* additive, const Element* bias,
            int row, int column, int query_length, int key_length, bool full_tile) {
        auto load_tile = [&](auto full_tag) {
            if constexpr (UseMask && !UseAdditive && !UseBias) {
                load_attnmask_mask_fragment_tiled<kWaveM, kBlockN, full_tag.value>(
                    mask_fragment, mask, params.mask_seq_q_stride,
                    row, column, query_length, key_length);
            } else if constexpr (UseAdditive || UseBias) {
                load_attnmask_additive_bias_fragment<UseAdditive, UseBias, Element,
                    kWaveM, kBlockN, full_tag.value, Config::kLoadPolicy>(
                    additive_storage(), bias_fragment,
                    additive, params.additive_mask_seq_q_stride,
                    bias, params.attn_bias_seq_q_stride,
                    row, column, query_length, key_length);
            }
        };
        if (full_tile) load_tile(std::true_type{});
        else load_tile(std::false_type{});
    }

    template<typename DataType, typename Params>
    inline __device__ void apply(
            DataType (&scores)[kSlots][4], const Params& params,
            const uint8_t* mask, const Element*, const Element*,
            int row, int column, int query_length, int key_length, bool full_tile) {
        auto apply_tile = [&](auto full_tag) {
            if constexpr (UseMask && !UseAdditive && !UseBias) {
                apply_attnmask_mask_fragment_tiled<Element, DataType, kWaveM, kBlockN, full_tag.value>(
                    scores, mask_fragment, mask, params.mask_seq_q_stride,
                    row, column, query_length, key_length, params.masked_value);
            } else if constexpr (UseAdditive || UseBias) {
                apply_attnmask_additive_bias_fragment<UseAdditive, UseBias, Element,
                    DataType, kWaveM, kBlockN, full_tag.value>(
                    scores, additive_storage(), bias_fragment,
                    row, column, query_length, key_length, 1.0f / params.scale_softmax);
            }
        };
        if (full_tile) apply_tile(std::true_type{});
        else apply_tile(std::false_type{});
    }
};

template<typename KernelTraits, typename Config, bool UseMask, bool UseAdditive, bool UseBias>
struct AttnMaskTile<KernelTraits, Config, UseMask, UseAdditive, UseBias, AttnMaskFragmentKind::Raw> {
    using Element = typename KernelTraits::Element;
    static_assert(KernelTraits::kHeadDim == 32 && KernelTraits::kWaveM == 16 &&
                  KernelTraits::kBlockN == 64 && !UseMask && UseBias);
    union_vec4_uint additive_fragment[2][2], bias_fragment[2][2];

    inline __device__ int source_column(int column) const {
        return Config::kStaticKeyLength > 0 && Config::kStaticKeyLength <= KernelTraits::kBlockN
            ? 0 : column;
    }

    template<typename Params>
    inline __device__ void load(
            const Params& params, const uint8_t*, const Element* additive, const Element* bias,
            int row, int column, int query_length, int key_length, bool) {
        if constexpr (UseAdditive) {
            load_attnmask_raw_fragment<Config>(
                additive_fragment, additive, params.additive_mask_seq_q_stride,
                row, source_column(column), query_length, key_length);
        }
        load_attnmask_raw_fragment<Config>(
            bias_fragment, bias, params.attn_bias_seq_q_stride,
            row, source_column(column), query_length, key_length);
    }

    template<typename DataType, typename Params>
    inline __device__ void apply(
            DataType (&scores)[2][4], const Params& params,
            const uint8_t*, const Element* additive, const Element* bias,
            int row, int column, int query_length, int key_length, bool) {
        wait_attnmask_raw_fragments<UseAdditive>(additive_fragment, bias_fragment);
        if constexpr (UseAdditive) {
            apply_attnmask_raw_fragment<Config>(
                scores, additive_fragment, additive, params.additive_mask_seq_q_stride,
                row, source_column(column), query_length, key_length, 1.0f / params.scale_softmax);
        }
        apply_attnmask_raw_fragment<Config>(
            scores, bias_fragment, bias, params.attn_bias_seq_q_stride,
            row, source_column(column), query_length, key_length, 1.0f / params.scale_softmax);
    }
};
