// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#if defined(__gfx938__)
namespace flash::fp8_gqa_gfx938 {

template<typename Vec>
__forceinline__ __device__ void ds_read_matrix_trans_64x16_b8x4(
    int8_t* base, Vec& r0, Vec& r1, Vec& r2, Vec& r3
) {
    r0 = __builtin_hcu_ds_read_matrix_trans_format_u8(base, 0, 3, 1, 0);
    r1 = __builtin_hcu_ds_read_matrix_trans_format_u8(base, 1024, 3, 1, 0);
    r2 = __builtin_hcu_ds_read_matrix_trans_format_u8(base, 2048, 3, 1, 0);
    r3 = __builtin_hcu_ds_read_matrix_trans_format_u8(base, 3072, 3, 1, 0);
}

template<typename Vec>
__forceinline__ __device__ void ds_read_matrix_32x32_b8x4(
    int8_t* base, Vec& r0, Vec& r1, Vec& r2, Vec& r3
) {
    r0 = __builtin_hcu_ds_read_matrix_format_u8(base, 0, 2, 2, 0);
    r1 = __builtin_hcu_ds_read_matrix_format_u8(base, 32, 2, 2, 0);
    r2 = __builtin_hcu_ds_read_matrix_format_u8(base, 2048, 2, 2, 0);
    r3 = __builtin_hcu_ds_read_matrix_format_u8(base, 2080, 2, 2, 0);
}

using U32x4 = uint32_t __attribute__((vector_size(16)));
using I32x4 = int32_t __attribute__((vector_size(16)));
using I8x8 = int8_t __attribute__((vector_size(8)));
using F32x4 = float __attribute__((vector_size(16)));
using F32x2 = float __attribute__((vector_size(8)));

union Fragment {
    I32x4 words;
    I8x8 bytes[2];
};
union Accumulator {
    F32x4 value;
    F32x2 pair[2];
};

// Build the E4M3 probability byte directly from the base-2 log weight y.
// For normal values, the E4M3 byte round(8 * y + 112) decodes to an
// approximation of 128 * exp2(y), using the linear mantissa 1 + f for exp2(f).
// The 2^7 scale extends the range of small weights. The lower offset reduces
// the average log error.
inline constexpr float kExpByteOffset = 111.542f;
inline constexpr float kPknormScale = 1.f / 65535.f;

// The PV MMAC also sums the packed probabilities against ones. Both the
// numerator and the sum include the 2^7 scale. Remove it from the sum for LSE
// and from the numerator via the output scale.
inline constexpr float kInvPScale = 1.f / 128.f;
inline constexpr int8_t kOneE4M3 = 0x38;

__forceinline__ __device__ uint32_t cvt_pknorm_u16(float lo, float hi) {
    uint32_t r;
    asm("v_cvt_pknorm_u16_f32 %0, %1, %2" : "=v"(r) : "v"(lo), "v"(hi));
    return r;
}
// Gather the four low bytes of two pknorm results: [a.b0, a.b2, b.b0, b.b2].
__forceinline__ __device__ int32_t pack_bytes(uint32_t a, uint32_t b) {
    return (int32_t)__builtin_amdgcn_perm(b, a, 0x06040200u);
}

template<bool IsV, int Part>
__forceinline__ __device__ void load16(const int8_t* base, int8_t* lds,
                                       int wave, int stride, int rows) {
    static_assert(Part == 0 || Part == 1);
    // Q/K use interleave 4 for transposed DS reads. V uses the
    // non-transposed format and a distinct LDS offset for its second slice.
    const int slice = wave * 32 + Part * 16;
    int filter = max(0, min(16, slice + 16 - rows));
    int source = IsV ? slice : wave * 32;
    if (filter == 16) {
        source = 0;
        if constexpr (IsV) filter = 15;
    }
    const uintptr_t address = reinterpret_cast<uintptr_t>(base) + int64_t(source) * stride;
    const U32x4 desc{uint32_t(address), uint32_t(address >> 32) & 0xffffu,
                     uint32_t(stride), uint32_t((IsV ? 0 : 0x40000) | (filter << 8))};
    __builtin_hcu_matrix_load_128x16_b8(desc,
        lds + wave * 4096 + Part * (IsV ? 1024 : 512),
        IsV ? 0 : Part * 16, true, false, false, false, false);
}

template<bool IsV>
__forceinline__ __device__ void load_plane(const int8_t* base, int8_t* lds,
    int wave, int stride, int rows) {
    load16<IsV, 0>(base, lds, wave, stride, rows);
    load16<IsV, 1>(base, lds, wave, stride, rows);
}

// A 64-key D256 tile uses two 8 KiB planes. Two waves load each plane.
inline constexpr int kD256PlaneBytes = 64 * 128;
inline constexpr int kD256KeyGroups = 64 / 32;
template<bool IsV>
__forceinline__ __device__ void load_kv_d256_n64(const int8_t* base, int8_t* lds,
    int wave, int stride, int rows) {
    const int half = wave >> 1;
    load_plane<IsV>(base + half * 128, lds + half * kD256PlaneBytes, wave & 1, stride, rows);
}

__forceinline__ __device__ void sync_waves() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_barrier" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

__forceinline__ __device__ void wait_mls_and_sync() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

__forceinline__ __device__ F32x4 mmac(I8x8 a, I8x8 b, F32x4 accum) {
    return __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(a, b, accum, 1, 0);
}

// Materialize the dependency on the entire fragment group before its first use.
template<typename Vec>
__forceinline__ __device__ void wait_matrix_group(Vec a, Vec b, Vec c, Vec d) {
    asm volatile("" :: "v"(a), "v"(b), "v"(c), "v"(d) : "memory");
}

template<bool Mask, bool Is_causal>
__forceinline__ __device__ void qk(Accumulator (&s)[4][2][2],
    const Fragment (&q)[2][2], int8_t* lds, const int8_t* v, int v_stride,
    int valid_k, int wave, int lane, int q_row, int diagonal) {
    wait_mls_and_sync();
    Fragment k[4][2][2];
    #pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        int8_t* src = lds + tile * 4096;
        ds_read_matrix_trans_64x16_b8x4(src, k[tile][0][0].words,
            k[tile][1][0].words, k[tile][0][1].words, k[tile][1][1].words);
    }
    #pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) s[tile][m][n].value = {};
        }
    }
    const int col_offset = (lane >> 4) * 8;
    #pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        wait_matrix_group(k[tile][0][0].words, k[tile][1][0].words,
            k[tile][0][1].words, k[tile][1][1].words);
        if (tile == 3) {
            // K reads have finished. The last QK group overlaps V's MLS.
            sync_waves();
            load16<true, 0>(v, lds, wave, v_stride, valid_k);
            load16<true, 1>(v, lds, wave, v_stride, valid_k);
        }
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                #pragma unroll
                for (int dim = 0; dim < 2; ++dim) {
                    auto& score = s[tile][m][n].value;
                    score = mmac(q[m][dim].bytes[0], k[tile][n][dim].bytes[0], score);
                    score = mmac(q[m][dim].bytes[1], k[tile][n][dim].bytes[1], score);
                }
                if constexpr (Mask) {
                    // Always mask the physical KV tail. Only causal attention applies the diagonal.
                    const int limit = (Is_causal ? min(valid_k - 1, q_row + m * 4 + diagonal) : valid_k - 1)-col_offset;
                    // QK interleaves the two column fragments within each lane group.
                    const int col = tile * 32 + n * 4 ;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) if (col + i > limit) s[tile][m][n].value[i] = -INFINITY;
                }
            }
        }
    }
}

template<bool Mask, bool Is_causal>
__forceinline__ __device__ void qk_d256(Accumulator (&s)[kD256KeyGroups][2][2],
    const Fragment (&q)[2][4], int8_t* lds, const int8_t* v, int v_stride,
    int valid_k, int wave, int lane, int q_row, int diagonal) {
    wait_mls_and_sync();
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        auto* plane = lds + half * kD256PlaneBytes;
        Fragment k[kD256KeyGroups][2][2];
        #pragma unroll
        for (int tile = 0; tile < kD256KeyGroups; ++tile) {
            ds_read_matrix_trans_64x16_b8x4(plane + tile * 4096,
                k[tile][0][0].words, k[tile][1][0].words, k[tile][0][1].words, k[tile][1][1].words);
        }
        #pragma unroll
        for (int tile = 0; tile < kD256KeyGroups; ++tile) {
            wait_matrix_group(k[tile][0][0].words, k[tile][1][0].words,
                k[tile][0][1].words, k[tile][1][1].words);
            if (half == 1 && tile == kD256KeyGroups - 1) {
                // K's last LDS reads are complete. Overlap V's MLS with the last QK group.
                sync_waves();
                load_kv_d256_n64<true>(v, lds, wave, v_stride, valid_k);
            }
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    auto& score = s[tile][m][n].value;
                    if (half == 0) score = {};
                    #pragma unroll
                    for (int d = 0; d < 2; ++d) {
                        score = mmac(q[m][half * 2 + d].bytes[0], k[tile][n][d].bytes[0], score);
                        score = mmac(q[m][half * 2 + d].bytes[1], k[tile][n][d].bytes[1], score);
                    }
                    if constexpr (Mask) {
                        if (half == 1) {
                            const int limit = (Is_causal ? min(valid_k - 1, q_row + m * 4 + diagonal)
                                                         : valid_k - 1) - (lane >> 4) * 8;
                            const int col = tile * 32 + n * 4;
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) if (col + i > limit) score[i] = -INFINITY;
                        }
                    }
                }
            }
        }
    }
}

template<bool Prefetch>
__forceinline__ __device__ void pv(Accumulator (&out)[4][2][2], const I8x8 (&p)[2][4],
    Accumulator (&psum)[2], const Fragment (&v)[4][4], int8_t* lds,
    const int8_t* next_k, int k_stride, int next_rows, int wave) {
    const I8x8 ones{kOneE4M3, kOneE4M3, kOneE4M3, kOneE4M3,
                    kOneE4M3, kOneE4M3, kOneE4M3, kOneE4M3};
    asm volatile("" ::
        "v"(v[0][0].words), "v"(v[0][1].words), "v"(v[0][2].words), "v"(v[0][3].words),
        "v"(v[1][0].words), "v"(v[1][1].words), "v"(v[1][2].words), "v"(v[1][3].words),
        "v"(v[2][0].words), "v"(v[2][1].words), "v"(v[2][2].words), "v"(v[2][3].words),
        "v"(v[3][0].words), "v"(v[3][1].words), "v"(v[3][2].words), "v"(v[3][3].words) : "memory");
    // Wait for every wave to finish reading V before next K reuses LDS.
    if constexpr (Prefetch) sync_waves();
    #pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        #pragma unroll
        for (int dim = 0; dim < 4; ++dim) {
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    auto& o = out[dim][m][n].value;
                    o = mmac(p[m][tile], v[tile][dim].bytes[n], o);
                }
            }
            if constexpr (Prefetch) {
                // Issue the two K loads after PV MMAC groups 1 and 3.
                if (tile == 0 && (dim == 0 || dim == 2)) {
                    __builtin_amdgcn_sched_barrier(0);
                    if (dim == 0) load16<false, 0>(next_k, lds, wave, k_stride, next_rows);
                    else load16<false, 1>(next_k, lds, wave, k_stride, next_rows);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
        // P against all ones: every column of the result is the row sum, so
        // one MMAC per row half replaces the packed softmax reduction, and
        // the sum is exactly the P the matrix core just consumed.
        #pragma unroll
        for (int m = 0; m < 2; ++m) psum[m].value = mmac(p[m][tile], ones, psum[m].value);
    }
}

template<bool Prefetch>
__forceinline__ __device__ void pv_d256(Accumulator (&out)[8][2][2],
    const I8x8 (&p)[2][kD256KeyGroups], Accumulator (&psum)[2], int8_t* lds,
    const int8_t* next_k, int k_stride, int next_rows, int wave) {
    const I8x8 ones{kOneE4M3, kOneE4M3, kOneE4M3, kOneE4M3,
                    kOneE4M3, kOneE4M3, kOneE4M3, kOneE4M3};
    wait_mls_and_sync();
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        auto* plane = lds + half * kD256PlaneBytes;
        Fragment v[kD256KeyGroups][4];
        #pragma unroll
        for (int tile = 0; tile < kD256KeyGroups; ++tile) {
            ds_read_matrix_32x32_b8x4(plane + tile * 4096,
                v[tile][0].words, v[tile][1].words, v[tile][2].words, v[tile][3].words);
        }
        #pragma unroll
        for (int tile = 0; tile < kD256KeyGroups; ++tile) {
            wait_matrix_group(v[tile][0].words, v[tile][1].words,
                v[tile][2].words, v[tile][3].words);
            if constexpr (Prefetch) {
                if (half == 1 && tile == kD256KeyGroups - 1) {
                    // Start the next K tile after both V planes have left LDS.
                    sync_waves();
                    load_kv_d256_n64<false>(next_k, lds, wave, k_stride, next_rows);
                }
            }
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        auto& o = out[half * 4 + d][m][n].value;
                        o = mmac(p[m][tile], v[tile][d].bytes[n], o);
                    }
                }
            }
            if (half == 0) {
                #pragma unroll
                for (int m = 0; m < 2; ++m) psum[m].value = mmac(p[m][tile], ones, psum[m].value);
            }
        }
    }
}

template<int HeadDim, int BlockN, bool Mask, bool Prefetch, bool Is_causal>
__forceinline__ __device__ void tile_step(Accumulator (&out)[HeadDim / 32][2][2], float (&row_max)[2],
    Accumulator (&psum)[2],
    const Fragment (&q)[2][HeadDim / 64], int8_t* lds, const int8_t* v,
    const int8_t* next_k, int v_stride, int k_stride, int valid_k, int next_rows,
    float log2_scale, int wave, int lane, int q_row, int diagonal) {
    Accumulator s[BlockN / 32][2][2];
    if constexpr (HeadDim == 256) {
        qk_d256<Mask, Is_causal>(s, q, lds, v, v_stride, valid_k, wave, lane, q_row, diagonal);
    } else {
        qk<Mask, Is_causal>(s, q, lds, v, v_stride, valid_k, wave, lane, q_row, diagonal);
    }
    float next_max[2];
    I8x8 p[2][BlockN / 32];
    // Defer the byte gather until after issuing the V reads.
    uint32_t bytes[2][BlockN / 32][2][2];
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        float max_value = row_max[m];
        #pragma unroll
        for (int tile = 0; tile < BlockN / 32; ++tile) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) max_value = max(max_value, s[tile][m][n].value[i]);
            }
        }
        // A full tile can skip cross-lane max when no lane raises its row maximum.
        if ( Mask || __any(max_value > row_max[m])) {
            max_value = max(max_value, __shfl_xor(max_value, 32));
            max_value = max(max_value, __builtin_bit_cast(float,
                __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, max_value), 0x401f)));
        }
        next_max[m] = max_value;
        // Masked rows can have no visible keys. Keep their sentinel out of the scale multiplication.
        const float shift = Mask && next_max[m] == -INFINITY ? 0.f : -next_max[m] * log2_scale;
        const float packed_scale = log2_scale * (8.f * kPknormScale);
        const F32x2 byte_scale{packed_scale, packed_scale};
        const float byte_shift = shift * (8.f * kPknormScale) + kExpByteOffset * kPknormScale;
        const F32x2 byte_shifts{byte_shift, byte_shift};
        #pragma unroll
        for (int tile = 0; tile < BlockN / 32; ++tile) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                auto& score = s[tile][m][n];
                const F32x2 a0 = __builtin_hcu_pk_fma_f32(score.pair[0], byte_scale, byte_shifts);
                const F32x2 a1 = __builtin_hcu_pk_fma_f32(score.pair[1], byte_scale, byte_shifts);
                bytes[m][tile][n][0] = cvt_pknorm_u16(a0[0], a0[1]);
                bytes[m][tile][n][1] = cvt_pknorm_u16(a1[0], a1[1]);
            }
        }
    }
    Fragment vr[4][4];
    if constexpr (HeadDim == 128) {
        wait_mls_and_sync();
        #pragma unroll
        for (int tile = 0; tile < BlockN / 32; ++tile) {
            int8_t* src = lds + tile * 4096;
            ds_read_matrix_32x32_b8x4(src, vr[tile][0].words,vr[tile][1].words, vr[tile][2].words, vr[tile][3].words);
        }
    }
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        if (row_max[m] != -INFINITY && row_max[m] < next_max[m]) {
            const float f = __builtin_amdgcn_exp2f((row_max[m] - next_max[m]) * log2_scale);
            const F32x2 pair{f, f};
            // Only lane element 0 of psum is ever read back.
            psum[m].pair[0] = __builtin_hcu_pk_mul_f32(psum[m].pair[0], pair);
            #pragma unroll
            for (int dim = 0; dim < HeadDim / 32; ++dim) {
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    out[dim][m][n].pair[0] = __builtin_hcu_pk_mul_f32(out[dim][m][n].pair[0], pair);
                    out[dim][m][n].pair[1] = __builtin_hcu_pk_mul_f32(out[dim][m][n].pair[1], pair);
                }
            }
        }
        row_max[m] = next_max[m];
        #pragma unroll
        for (int tile = 0; tile < BlockN / 32; ++tile) {
            int32_t words[2];
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                words[n] = pack_bytes(bytes[m][tile][n][0], bytes[m][tile][n][1]);
            }
            p[m][tile] = __builtin_bit_cast(I8x8, words);
        }
    }
    if constexpr (HeadDim == 256) {
        pv_d256<Prefetch>(out, p, psum, lds, next_k, k_stride, next_rows, wave);
    } else {
        pv<Prefetch>(out, p, psum, vr, lds, next_k, k_stride, next_rows, wave);
    }
}

template<bool Is_causal, int HeadDim = 128, int BlockN = 128,
         typename Params, typename Binfo, typename LseTile>
__forceinline__ __device__ void compute(const Params& params, const Binfo& binfo,
    LseTile lse, int m_block, int head, int64_t q_offset, int64_t k_offset,
    int64_t v_offset, int64_t o_offset) {
    static_assert((HeadDim == 128 && BlockN == 128) || (HeadDim == 256 && BlockN == 64));
    extern __shared__ char smem_[];
    auto* lds = reinterpret_cast<int8_t*>(smem_);
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int lane = threadIdx.x & 63;
    const int row0 = m_block * 128;
    const int kv_head = head / params.h_h_k_ratio;
    auto* q_ptr = static_cast<const int8_t*>(params.q_ptr) + q_offset
        + int64_t(row0) * params.q_row_stride + head * params.q_head_stride;
    auto* k_ptr = static_cast<const int8_t*>(params.k_ptr) + k_offset + kv_head * params.k_head_stride;
    auto* v_ptr = static_cast<const int8_t*>(params.v_ptr) + v_offset + kv_head * params.v_head_stride;
    auto* out = static_cast<uint16_t*>(params.o_ptr) + o_offset
        + int64_t(row0) * params.o_row_stride + head * params.o_head_stride;
    const int remaining_q = binfo.actual_seqlen_q - row0;
    const bool wide_store = remaining_q >= 128
        && ((reinterpret_cast<uintptr_t>(out) | (params.o_row_stride * sizeof(uint16_t))) & 15) == 0;
    const int shift = Is_causal ? binfo.actual_seqlen_k - binfo.actual_seqlen_q : 0;
    const int end = Is_causal ? min(binfo.actual_seqlen_k, row0 + 128 + shift)
                              : binfo.actual_seqlen_k;
    const int q_row = wave * 32 + ((lane & 15) >> 2) * 8 + (lane & 3);
    const int first_masked_tile = Is_causal ? max(0, (row0 + shift) / BlockN)
                                           : binfo.actual_seqlen_k / BlockN;

    Accumulator o[HeadDim / 32][2][2]{};
    float row_max[2]{-INFINITY, -INFINITY};
    Accumulator psum[2]{};
    if (end > 0) {
        Fragment q[2][HeadDim / 64];
        if constexpr (BlockN == 64) {
            // The Q tile is twice the size of LDS. Read one 128-column plane
            // into registers before reusing each wave's 4 KiB slice for the next.
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                load_plane<false>(q_ptr + half * 128, lds, wave, params.q_row_stride, remaining_q);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                ds_read_matrix_trans_64x16_b8x4(lds + wave * 4096,
                    q[0][half * 2].words, q[1][half * 2].words,
                    q[0][half * 2 + 1].words, q[1][half * 2 + 1].words);
                wait_matrix_group(q[0][half * 2].words, q[1][half * 2].words,
                    q[0][half * 2 + 1].words, q[1][half * 2 + 1].words);
                __builtin_amdgcn_sched_barrier(0);
            }
            sync_waves();
            load_kv_d256_n64<false>(k_ptr, lds, wave, params.k_row_stride, binfo.actual_seqlen_k);
        } else {
            load_plane<false>(q_ptr, lds, wave, params.q_row_stride, remaining_q);
            asm volatile("s_waitcnt vmcnt(0)");
            #pragma unroll
            for (int d = 0; d < HeadDim / 64; ++d) {
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    q[m][d].words = __builtin_hcu_ds_read_matrix_trans_format_u8(
                        lds + wave * 4096 + d * 2048 + m * 1024, 0, 3, 1, 0);
                }
            }
            __syncthreads();
            load_plane<false>(k_ptr, lds, wave, params.k_row_stride, binfo.actual_seqlen_k);
        }

        // Count tiles once so the steady loop has one scalar bound. The final tile always applies the mask.
        const int last_tile = (end - 1) / BlockN;
        const int full_tiles = __builtin_amdgcn_readfirstlane(max(0, min(first_masked_tile,
            min(last_tile, binfo.actual_seqlen_k / BlockN - 1))));
        const int64_t k_tile_stride = int64_t(BlockN) * params.k_row_stride;
        const int64_t v_tile_stride = int64_t(BlockN) * params.v_row_stride;
        for (int tile = 0; tile < full_tiles; ++tile) {
            tile_step<HeadDim, BlockN, false, true, Is_causal>(o, row_max, psum, q, lds, v_ptr,
                k_ptr + k_tile_stride, params.v_row_stride, params.k_row_stride,
                BlockN, BlockN, params.scale_softmax_log2,
                wave, lane, 0, 0);
            k_ptr += k_tile_stride;
            v_ptr += v_tile_stride;
        }
        for (int tile = full_tiles; tile < last_tile; ++tile) {
            const int col = tile * BlockN;
            tile_step<HeadDim, BlockN, true, true, Is_causal>(o, row_max, psum, q, lds, v_ptr,
                k_ptr + k_tile_stride, params.v_row_stride, params.k_row_stride,
                binfo.actual_seqlen_k - col, binfo.actual_seqlen_k - col - BlockN,
                params.scale_softmax_log2, wave, lane, row0 + q_row, shift - col);
            k_ptr += k_tile_stride;
            v_ptr += v_tile_stride;
        }
        const int col = last_tile * BlockN;
        tile_step<HeadDim, BlockN, true, false, Is_causal>(o, row_max, psum, q, lds, v_ptr, nullptr,
            params.v_row_stride, params.k_row_stride, binfo.actual_seqlen_k - col,
            0, params.scale_softmax_log2, wave, lane, row0 + q_row, shift - col);
    }
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int row = q_row + m * 4;
        const float sum = psum[m].value[0] * kInvPScale;
        if (row >= remaining_q) continue;
        const bool valid = sum > 0.f;
        if (lane < 16) lse(row) = valid ? fmaf(row_max[m], params.scale_softmax, __logf(sum)) : INFINITY;
        const float scale = valid ? kInvPScale / sum : 0.f;
        #pragma unroll
        for (int d = 0; d < HeadDim / 32; ++d) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const F32x4 v = o[d][m][n].value;
                auto* ptr = reinterpret_cast<uint32_t*>(out + int64_t(row) * params.o_row_stride
                    + d * 32 + n * 16 + (lane >> 4) * 4);
                const uint32_t lo = __builtin_bit_cast(uint32_t,
                    __builtin_hcu_cvt_pk_bf16_f32(v[0] * scale, v[1] * scale, false));
                const uint32_t hi = __builtin_bit_cast(uint32_t,
                    __builtin_hcu_cvt_pk_bf16_f32(v[2] * scale, v[3] * scale, false));
                // Combine two lane groups into one 16-byte store on full aligned output tiles.
                if (wide_store) {
                    const uint32_t peer_lo = __builtin_amdgcn_ds_swizzle(lo, 0x401f);
                    const uint32_t peer_hi = __builtin_amdgcn_ds_swizzle(hi, 0x401f);
                    if (!(lane & 16)) {
                        *reinterpret_cast<U32x4*>(ptr) = U32x4{lo, hi, peer_lo, peer_hi};
                    }
                } else {
                    ptr[0] = lo;
                    ptr[1] = hi;
                }
            }
        }
    }
}

} // namespace flash::fp8_gqa_gfx938
#endif
