// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#if defined(__gfx92a__)
namespace flash::fp8_gqa_gfx92a {

using I8x8 = int8_t __attribute__((vector_size(8)));
using I32x4 = int32_t __attribute__((vector_size(16)));
using U32x4 = uint32_t __attribute__((vector_size(16)));
using F32x2 = float __attribute__((vector_size(8)));
using F32x4 = float __attribute__((vector_size(16)));

union Fragment {
    I32x4 words;
    I8x8 bytes[2];
};

inline constexpr int kLog2PScale = 7;
inline constexpr float kPScale = 1 << kLog2PScale;

__forceinline__ __device__ F32x4 mmac(I8x8 a, I8x8 b, F32x4 acc) {
    return __builtin_hcu_mmac_f32_16x16x32_fp8_fp8(a, b, acc);
}

__forceinline__ __device__ void wait_for_lds() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

__forceinline__ __device__ void finish_lds_reads() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

template<bool Full>
__forceinline__ __device__ void load_rows(const int8_t* matrix, int8_t* lds,
                                         int row, int stride, int rows) {
    int filter = 0;
    if constexpr (!Full) {
        // A fully filtered MLS request can still touch memory. Point those
        // waves at the first valid group, with at least one accessible row.
        if (row >= rows) row = 0;
        filter = max(0, 16 - (rows - row));
    }
    const uintptr_t address = reinterpret_cast<uintptr_t>(matrix + int64_t(row) * stride);
    const U32x4 desc{uint32_t(address), uint32_t(address >> 32) & 0xffffu,
                     uint32_t(stride), uint32_t(filter << 8)};
    __builtin_hcu_matrix_load_128x16_b8(desc, lds, 0, true, false, false, false, false);
}

template<int HeadDim, bool Full, bool IsCausal>
__forceinline__ __device__ void load_kv(const int8_t* matrix, int8_t* lds,
                                       int wave, int stride, int rows) {
    if constexpr (Full && (HeadDim == 128 || !IsCausal)) {
        // One descriptor covers two 16-row groups in the same 128-column half.
        const int row = HeadDim == 128 ? wave * 16 : (wave & 1) * 32;
        const int half = HeadDim == 128 ? 0 : wave >> 1;
        const auto address = reinterpret_cast<uintptr_t>(matrix + int64_t(row) * stride + half * 128);
        const U32x4 desc{uint32_t(address), uint32_t(address >> 32) & 0xffffu, uint32_t(stride), 0};
        auto* dst = lds + row * 64 + half * 8192;
        __builtin_hcu_matrix_load_128x16_b8(desc, dst, 0, true, false, false, false, false);
        if constexpr (HeadDim == 128)
            __builtin_hcu_matrix_load_128x16_b8(desc, dst + 8192, 64, true, false, false, false, false);
        else
            __builtin_hcu_matrix_load_128x16_b8(desc, dst + 1024, 16, true, false, false, false, false);
        return;
    }
    load_rows<Full>(matrix, lds + wave * 1024, wave * 16, stride, rows);
    if constexpr (HeadDim == 128)
        load_rows<Full>(matrix, lds + 8192 + wave * 1024, (wave + 4) * 16, stride, rows);
    else
        load_rows<Full>(matrix + 128, lds + 8192 + wave * 1024, wave * 16, stride, rows);
}

// Encode 128 * exp2(y) approximately in E4M3 without materializing the FP32 weight.
inline constexpr float kExpByteOffset = 111.542f;
inline constexpr float kPknormScale = 1.f / 65535.f;

__forceinline__ __device__ uint32_t normalized_pair(F32x2 score, F32x2 scale, F32x2 bias) {
    F32x2 normalized;
    asm("v_pk_fma_f32 %0, %1, %2, %3"
        : "=v"(normalized) : "v"(score), "v"(scale), "v"(bias));
    uint32_t packed;
    asm("v_cvt_pknorm_u16_f32 %0, %1, %2"
        : "=v"(packed) : "v"(normalized[0]), "v"(normalized[1]));
    return packed;
}

__forceinline__ __device__ uint32_t pack_log_probability(F32x4 score, float scale, float bias) {
    const F32x2 scale_pair{scale, scale};
    const F32x2 bias_pair{bias, bias};
    const uint32_t lo = normalized_pair(F32x2{score[0], score[1]}, scale_pair, bias_pair);
    const uint32_t hi = normalized_pair(F32x2{score[2], score[3]}, scale_pair, bias_pair);
    return __builtin_amdgcn_perm(hi, lo, 0x06040200u);
}

template<int HeadDim, bool IsCausal, bool Mask, bool Prefetch, bool NextFull>
__forceinline__ __device__ void step(
    F32x4 (&acc)[2][HeadDim / 16], float (&row_sum)[2], float (&row_max)[2],
    const Fragment (&q)[2][HeadDim / 64], int8_t* lds, const int8_t* v,
    const int8_t* next_k, int v_stride, int k_stride, int rows, int next_rows,
    int wave, int group, int query_row, int diagonal, float log2_scale) {
    constexpr int BlockN = HeadDim == 128 ? 128 : 64;
    constexpr int BatchK = HeadDim == 256 && IsCausal ? 2 : BlockN / 16;
    F32x4 score[2][BlockN / 16]{};
    wait_for_lds();
    #pragma unroll
    for (int first = 0; first < BlockN / 16; first += BatchK) {
        Fragment k[BatchK][HeadDim / 64];
        #pragma unroll
        for (int n = first; n < first + BatchK; ++n) {
            #pragma unroll
            for (int d = 0; d < HeadDim / 64; ++d) {
                auto* src = lds + (n & 3) * 1024 + (n >> 2) * 8192
                                + (d & 1) * 4096 + (d >> 1) * 8192;
                k[n - first][d].words = __builtin_hcu_ds_read_matrix_trans_format_u8(src, 0, 3, 1, 0);
            }
        }
        if (first + BatchK == BlockN / 16) {
            finish_lds_reads();
            load_kv<HeadDim, !Mask, IsCausal>(v, lds, wave, v_stride, rows);
        }
        #pragma unroll
        for (int n = first; n < first + BatchK; ++n) {
            #pragma unroll
            for (int d = 0; d < HeadDim / 64; ++d) {
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    score[m][n] = mmac(q[m][d].bytes[0], k[n - first][d].bytes[0], score[m][n]);
                    score[m][n] = mmac(q[m][d].bytes[1], k[n - first][d].bytes[1], score[m][n]);
                }
            }
        }
    }

    I8x8 probability[2][BlockN / 32];
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int limit = IsCausal ? min(rows, query_row + 16 * m + diagonal + 1) : rows;
        float next_max = row_max[m];
        float min_score = INFINITY;
        #pragma unroll
        for (int n = 0; n < BlockN / 16; ++n) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if constexpr (Mask) {
                    // Native no-LIT C contains group + {0,4,8,12}.
                    if (16 * n + group + 4 * j >= limit) score[m][n][j] = -INFINITY;
                }
                next_max = fmaxf(next_max, score[m][n][j]);
                if constexpr (!Mask) min_score = fminf(min_score, score[m][n][j]);
            }
        }
        // A wave whose local maxima all stayed at the running max needs no shuffle.
        if (Mask || __any(next_max > row_max[m])) {
            next_max = fmaxf(next_max, __shfl_xor(next_max, 16, 64));
            next_max = fmaxf(next_max, __shfl_xor(next_max, 32, 64));
            if (row_sum[m] != 0.f && row_max[m] < next_max) {
                const float alpha = __builtin_amdgcn_exp2f((row_max[m] - next_max) * log2_scale);
                row_sum[m] *= alpha;
                #pragma unroll
                for (int d = 0; d < HeadDim / 16; ++d) acc[m][d] *= alpha;
            }
        }
        const float shift = Mask && next_max == -INFINITY ? 0.f : -next_max * log2_scale;
        const float byte_scale = log2_scale * (8.f * kPknormScale);
        const float byte_bias = shift * (8.f * kPknormScale) + kExpByteOffset * kPknormScale;
        row_max[m] = next_max;
        #pragma unroll
        for (int n = 0; n < BlockN / 32; ++n) {
            uint32_t packed[2];
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const auto scores = score[m][2 * n + half];
                packed[half] = pack_log_probability(scores, byte_scale, byte_bias);
            }
            probability[m][n] = __builtin_bit_cast(I8x8, packed);
        }
    }

    // Keeping one 32-key V fragment live reduces register pressure for FP8.
    constexpr int BatchN = HeadDim == 256 ? 1 : 2;
    const I8x8 ones{0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38};
    wait_for_lds();
    #pragma unroll
    for (int first = 0; first < BlockN / 32; first += BatchN) {
        Fragment value[BatchN][HeadDim / 32];
        #pragma unroll
        for (int n = first; n < first + BatchN; ++n) {
            #pragma unroll
            for (int d = 0; d < HeadDim / 32; ++d) {
                auto* src = lds + (n & 1) * 2048 + (n >> 1) * 8192
                                + (d & 1) * 32 + ((d >> 1) & 1) * 4096 + (d >> 2) * 8192;
                value[n - first][d].words = __builtin_hcu_ds_read_matrix_format_u8(src, 0, 2, 2, 0);
            }
        }
        if (first == 0) {
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                #pragma unroll
                for (int n = 0; n < BlockN / 32; ++n)
                    asm volatile("ds_mpermute_dwordx2 %0, %0 offset:3" : "+v"(probability[m][n]));
            }
        }
        if (first + BatchN == BlockN / 32) {
            finish_lds_reads();
            if constexpr (Prefetch)
                load_kv<HeadDim, NextFull, IsCausal>(next_k, lds, wave, k_stride, next_rows);
        } else {
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        }
        #pragma unroll
        for (int n = first; n < first + BatchN; ++n) {
            #pragma unroll
            for (int d = 0; d < HeadDim / 32; ++d) {
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    acc[m][2 * d] = mmac(probability[m][n], value[n - first][d].bytes[0], acc[m][2 * d]);
                    acc[m][2 * d + 1] = mmac(probability[m][n], value[n - first][d].bytes[1], acc[m][2 * d + 1]);
                }
            }
            #pragma unroll
            for (int m = 0; m < 2; ++m)
                row_sum[m] = mmac(probability[m][n], ones, F32x4{row_sum[m], 0.f, 0.f, 0.f})[0];
        }
    }
}

// Q, K, and V row addresses and row strides must be 32-byte aligned for MLS.
// The caller supplies a positive, finite softmax scale.
template<bool IsCausal, int HeadDim, typename Params, typename Binfo, typename LseTile>
__forceinline__ __device__ void compute(const Params& params, const Binfo& binfo,
    LseTile lse, int m_block, int head, int64_t q_offset, int64_t k_offset,
    int64_t v_offset, int64_t o_offset) {
    static_assert(HeadDim == 128 || HeadDim == 256);
    constexpr int BlockN = HeadDim == 128 ? 128 : 64;
    extern __shared__ char smem_[];
    auto* lds = reinterpret_cast<int8_t*>(smem_);
    const int lane = threadIdx.x & 63, group = lane >> 4;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int first_row = wave * 32 + (lane & 15);
    const int row0 = m_block * 128;
    const int kv_head = head / params.h_h_k_ratio;
    const auto* q_ptr = static_cast<const int8_t*>(params.q_ptr) + q_offset + head * params.q_head_stride
        + int64_t(row0) * params.q_row_stride;
    const auto* k_ptr = static_cast<const int8_t*>(params.k_ptr) + k_offset + kv_head * params.k_head_stride;
    const auto* v_ptr = static_cast<const int8_t*>(params.v_ptr) + v_offset + kv_head * params.v_head_stride;
    auto* out = static_cast<uint16_t*>(params.o_ptr) + o_offset + head * params.o_head_stride
        + int64_t(row0) * params.o_row_stride;
    const int remaining_q = binfo.actual_seqlen_q - row0;
    const int shift = IsCausal ? binfo.actual_seqlen_k - binfo.actual_seqlen_q : 0;
    const int end = IsCausal ? min(binfo.actual_seqlen_k, row0 + 128 + shift)
                             : binfo.actual_seqlen_k;

    F32x4 acc[2][HeadDim / 16]{};
    float row_sum[2]{};
    float row_max[2]{-INFINITY, -INFINITY};
    if (end > 0) {
        Fragment q[2][HeadDim / 64];
        #pragma unroll
        for (int d = 0; d < HeadDim / 128; ++d) {
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                load_rows<false>(q_ptr + d * 128, lds + wave * 1024 + m * 8192,
                                          wave * 32 + m * 16, params.q_row_stride, remaining_q);
            }
            wait_for_lds();
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                auto* src = lds + wave * 1024 + m * 8192;
                q[m][2 * d].words = __builtin_hcu_ds_read_matrix_trans_format_u8(src, 0, 3, 1, 0);
                q[m][2 * d + 1].words = __builtin_hcu_ds_read_matrix_trans_format_u8(src + 4096, 0, 3, 1, 0);
            }
            finish_lds_reads();
        }

        const int last = (end - 1) / BlockN;
        const int first_masked = IsCausal ? max(0, (row0 + shift) / BlockN) : last;
        const int full = IsCausal
            ? max(0, min(first_masked, min(last, binfo.actual_seqlen_k / BlockN - 1)))
            : max(0, binfo.actual_seqlen_k / BlockN - 1);
        const int64_t k_stride = int64_t(BlockN) * params.k_row_stride;
        const int64_t v_stride = int64_t(BlockN) * params.v_row_stride;
        load_kv<HeadDim, false, IsCausal>(k_ptr, lds, wave, params.k_row_stride, binfo.actual_seqlen_k);
        for (int tile = 0; tile < full; ++tile) {
            step<HeadDim, IsCausal, false, true, true>(acc, row_sum, row_max, q, lds, v_ptr,
                k_ptr + k_stride, params.v_row_stride, params.k_row_stride, BlockN, BlockN,
                wave, group, 0, 0, params.scale_softmax_log2);
            k_ptr += k_stride;
            v_ptr += v_stride;
        }
        if constexpr (IsCausal) {
            for (int tile = full; tile < last; ++tile) {
                const int col = tile * BlockN;
                step<HeadDim, IsCausal, true, true, false>(acc, row_sum, row_max, q, lds, v_ptr,
                    k_ptr + k_stride, params.v_row_stride, params.k_row_stride, binfo.actual_seqlen_k - col,
                    binfo.actual_seqlen_k - col - BlockN, wave, group, row0 + first_row, shift - col,
                    params.scale_softmax_log2);
                k_ptr += k_stride;
                v_ptr += v_stride;
            }
        } else if (full < last) {
            const int cols = binfo.actual_seqlen_k - full * BlockN;
            step<HeadDim, IsCausal, false, true, false>(acc, row_sum, row_max, q, lds, v_ptr,
                k_ptr + k_stride, params.v_row_stride, params.k_row_stride, BlockN, cols - BlockN,
                wave, group, 0, 0, params.scale_softmax_log2);
            k_ptr += k_stride;
            v_ptr += v_stride;
        }
        const int col = last * BlockN;
        step<HeadDim, IsCausal, true, false, false>(acc, row_sum, row_max, q, lds, v_ptr, nullptr,
            params.v_row_stride, params.k_row_stride, binfo.actual_seqlen_k - col, 0,
            wave, group, row0 + first_row, shift - col, params.scale_softmax_log2);
    }

    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int row = first_row + m * 16;
        if (row >= remaining_q) continue;
        const float sum = row_sum[m];
        const float inv_sum = sum > 0.f ? 1.f / sum : 0.f;
        if (group == 0) lse(row) = sum > 0.f
            ? fmaf(row_max[m], params.scale_softmax, __logf(sum / kPScale)) : INFINITY;
        auto* out_row = out + int64_t(row) * params.o_row_stride;
        #pragma unroll
        for (int d = 0; d < HeadDim / 16; ++d) {
            const F32x4 value = acc[m][d] * inv_sum;
            const uint32_t lo = __builtin_bit_cast(uint32_t, __builtin_hcu_cvt_pk_bf16_f32(value[0], value[1], false));
            const uint32_t hi = __builtin_bit_cast(uint32_t, __builtin_hcu_cvt_pk_bf16_f32(value[2], value[3], false));
            const int col = 16 * d + group;
            out_row[col] = static_cast<uint16_t>(lo);
            out_row[col + 4] = static_cast<uint16_t>(lo >> 16);
            out_row[col + 8] = static_cast<uint16_t>(hi);
            out_row[col + 12] = static_cast<uint16_t>(hi >> 16);
        }
    }
}

} // namespace flash::fp8_gqa_gfx92a
#endif
