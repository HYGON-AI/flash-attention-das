// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_GFX938_BHSD_FP8_H
#define PAGED_ATTENTION_GFX938_BHSD_FP8_H

#include "../paged_attention_common.h"
#include "../paged_attention_structs.h"

// gfx938 native E4M3 PA (BHSD): token-chunk pipeline, online softmax,
// partitioning by CU count, cross-wave reduction and column-wave combine; QK
// and PV both use MMAC.
//
// Instruction sequences are kept one for one. The original also compiled the
// function bodies on gfx92a and then collapsed them into dead code with an
// always-false if constexpr; here the bodies compile on gfx938 only and that
// wrapper is gone. gfx92a is served by the implementation under gfx92a/.
//
// This file holds the shared helpers, pa_bhsd_fp8_body and the three main
// kernel variants. The dynamic path and the combine are in
// paged_attention_bhsd_dynamic.h; host-side dispatch is in
// paged_attention_bhsd_launch.h。
namespace pa_gfx938
{
namespace bhsd
{

using rsrc_t = int __attribute__((ext_vector_type(4)));
using dwords4_t = uint32_t __attribute__((ext_vector_type(4)));
using dwords2_t = uint32_t __attribute__((ext_vector_type(2)));
// These declarations carry no arch guard in the original, and neither do
// helpers such as load16; keep it that way.
__device__ dwords4_t buffer_load128(rsrc_t, int, int, int)
    __asm("llvm.amdgcn.raw.buffer.load.v4i32");
__device__ uint32_t buffer_load32(rsrc_t, int, int, int)
    __asm("llvm.amdgcn.raw.buffer.load.i32");
__device__ dwords2_t buffer_load64(rsrc_t, int, int, int)
    __asm("llvm.amdgcn.raw.buffer.load.v2i32");

// This path scales QK by a fixed 1/sqrt(D) and never reads the device-side
// Q/K/V scale tensors, so a caller that supplies any of them stays on the
// generic kernel.
template <int D>
struct DefaultScale
{
    static_assert(D == 64 || D == 128 || D == 192 || D == 256,
                  "gfx938 BHSD FP8 supports head sizes 64, 128, 192 and 256");
    static constexpr float value = D == 64 ? 0.125f
        : (D == 128 ? 0.0883883476f : (D == 192 ? 0.0721687836f : 0.0625f));
    __host__ __device__ __forceinline__ static bool matches(const Paged_attention_kernel_params &p)
    {
        return p.scale == value && p.q_scale == nullptr &&
            p.k_scale == nullptr && p.v_scale == nullptr;
    }
};

// 16-byte buffer loads: the K/V base addresses and per-page strides must be
// 16-byte aligned.
__host__ __forceinline__ inline bool direct_operands_aligned(
    const Paged_attention_kernel_params &p, int kv_element_bytes, int out_element_bytes)
{
    auto aligned = [](const void *q) { return (reinterpret_cast<uintptr_t>(q) & 15u) == 0; };
    return aligned(p.out) && aligned(p.out_tmp) && aligned(p.q) &&
        aligned(p.k_cache) && aligned(p.v_cache) &&
        (static_cast<int64_t>(p.k_block_stride) * kv_element_bytes) % 16 == 0 &&
        (static_cast<int64_t>(p.v_block_stride) * kv_element_bytes) % 16 == 0 &&
        (static_cast<int64_t>(p.q_stride) * out_element_bytes) % 16 == 0;
}

// f16 -> f32 as a separate v_cvt_f32_f16 where FP16 partial outputs are accumulated. On gfx938 the compiler
// otherwise folds the conversion of the high half of a packed FP16 pair into v_fma_mix_f32 op_sel, which reads the
// low half: FP16 outputs merged across partitions then repeat every even column in the following odd one.
template <typename T>
__device__ __forceinline__ float combine_to_float(T x)
{
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (std::is_same<T, _Float16>::value) {
        float f;
        asm("v_cvt_f32_f16 %0, %1" : "=v"(f) : "v"(x));
        return f;
    }
#endif
    return to_float(x);
}


constexpr int CHUNK = 32;
constexpr int V_TILE_BYTES = 32 * 64;

__device__ __forceinline__ rsrc_t make_rsrc(const uint8_t* base, int bytes)
{
    const uint64_t a = reinterpret_cast<uint64_t>(base);
    return {static_cast<int>(a), static_cast<int>(a >> 32), bytes, 0x00020000};
}

__device__ __forceinline__ uint8x16_t load16(rsrc_t r, int voff, int soff)
{
    return __builtin_bit_cast(uint8x16_t, buffer_load128(r, voff, soff, 0));
}

// Large Q tiles stay in LDS so the accumulator, K and V buffers fit in VGPRs.
__host__ __device__ constexpr bool q_in_lds(int d, int mw) { return d * mw > 256; }
__host__ __device__ constexpr int q_lds_stride(int d) { return d + 16; }

// Epilogue merge width: one 16-row x RED_COLS block of every wave per round.
__host__ __device__ constexpr int red_cols(int waves, int d) { return (waves == 4 && d % 128 == 0) ? 128 : 64; }

__host__ __device__ constexpr int lds_bytes(int waves, int stage, int mw, int d, bool compact = false)
{
    // Main loop: V staging per wave (+ Q tile). Epilogue: max/sum exchange plus
    // the merge block; the fused combine reuses the same space for its weights.
    return (waves * stage * V_TILE_BYTES + (q_in_lds(d, mw) ? 16 * mw * q_lds_stride(d) : 0)) >
           (compact ? waves * 16 * red_cols(waves, d) * 4 : (2 * waves * 16 * mw * 4 + 64 + waves * 16 * (red_cols(waves, d) + 4) * 4))
        ? (waves * stage * V_TILE_BYTES + (q_in_lds(d, mw) ? 16 * mw * q_lds_stride(d) : 0))
        : (compact ? waves * 16 * red_cols(waves, d) * 4 : (2 * waves * 16 * mw * 4 + 64 + waves * 16 * (red_cols(waves, d) + 4) * 4));
}

// Partitions actually used: at most one CTA per CU (one_wave_parts) unless the
// sequence is long enough for the wider grid to pay for its extra partials.
__device__ __forceinline__ int valid_partitions(int chunks, int grid_parts, int one_wave_parts, int min_chunks)
{
    if (grid_parts > one_wave_parts && chunks >= 32 * grid_parts) return grid_parts;
    return MAX_T(1, MIN_T(one_wave_parts, DIVIDE_ROUND_UP(chunks, min_chunks)));
}

template <typename scalar_t, typename q_type, bool is_e4m3, int D, int MW, int S, int STAGE, bool FUSE = true, bool COMPACT = false>
__device__ __forceinline__ void pa_bhsd_fp8_body(
    scalar_t* __restrict__ out, scalar_t* __restrict__ out_tmp,
    const q_type* __restrict__ q, const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache,
    const int* __restrict__ block_tables, const int* __restrict__ seq_lens,
    int num_q_heads, int num_kv_heads, int mtp, int row_groups, int max_num_blocks_per_seq,
    int q_stride, int k_block_stride, int v_block_stride, int grid_parts, int one_wave_parts, int min_chunks,
    int* __restrict__ counters)
{
#if defined(__gfx938__)
    extern __shared__ char shared_mem[];
    constexpr int KC = D / 64;
    constexpr int ROWS = 16 * MW;
    constexpr float scale = (D == 64 ? 0.125f : (D == 128 ? 0.0883883476f : (D == 192 ? 0.0721687836f : 0.0625f)));
    constexpr float scale_log2 = scale * M_LOG2E;

    const int kv_head = blockIdx.x / row_groups;
    const int rg = blockIdx.x % row_groups;
    const int part = blockIdx.y;
    const int b = blockIdx.z;
    const int valid = __builtin_amdgcn_readfirstlane(seq_lens[b]);
    const int chunks = DIVIDE_ROUND_UP(valid, CHUNK);
    const int nparts = valid_partitions(chunks, grid_parts, one_wave_parts, min_chunks);
    if (part >= nparts) return;

    const int warp = __builtin_amdgcn_readfirstlane(threadIdx.x / WARP_SIZE);
    const int lane = threadIdx.x % WARP_SIZE;
    const int r = lane & 15;
    const int g = lane >> 4;
    const int hpk = num_q_heads / num_kv_heads;
    const int R = hpk * mtp;
    const int row0 = rg * ROWS;
    const int num_heads = num_q_heads * mtp;

    const int c_begin = static_cast<int>(static_cast<int64_t>(part) * chunks / nparts);
    const int c_end = static_cast<int>(static_cast<int64_t>(part + 1) * chunks / nparts);

    const int* table = block_tables + static_cast<int64_t>(b) * max_num_blocks_per_seq;
    const uint8_t* k_head = k_cache + kv_head * (64 * D);
    const uint8_t* v_head = v_cache + kv_head * (64 * D);
    auto chunk_k = [&](int c, int phys) {
        return k_head + static_cast<int64_t>(phys) * k_block_stride + (c & 1) * (CHUNK * D);
    };
    auto chunk_v = [&](int c, int phys) {
        return v_head + static_cast<int64_t>(phys) * v_block_stride + (c & 1) * (CHUNK * D);
    };

    // K fragment rows: tile i column n holds token 16*i + 4*(n&3) + (n>>2), so the
    // P fragment of a 32-token chunk packs straight from the two score tiles.
    const int k_voff = (4 * (r & 3) + (r >> 2)) * D + 16 * g;
    // V rows: load (T, h) covers rows 16h..16h+15 of 64-dim column tile T.
    const int v_row = lane >> 2;
    const int v_voff = v_row * D + 16 * (lane & 3);
    const int v_lds = v_row * 64 + ((16 * (lane & 3)) ^ ((v_row & 2) << 4));

    uint8x16_t kf[2][KC];
    uint8x16_t vf[KC][2];
    auto issue_k = [&](int c, int phys) {
        const auto rs = make_rsrc(chunk_k(c, phys), CHUNK * D);
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int kc = 0; kc < KC; ++kc) kf[i][kc] = load16(rs, k_voff, 16 * i * D + 64 * kc);
    };
    auto issue_v = [&](int c, int phys) {
        const auto rs = make_rsrc(chunk_v(c, phys), CHUNK * D);
        #pragma unroll
        for (int t = 0; t < KC; ++t)
            #pragma unroll
            for (int h = 0; h < 2; ++h) vf[t][h] = load16(rs, v_voff, 16 * h * D + 64 * t);
    };

    int c = c_begin + warp;
    if (c < c_end) { const int phys = table[c >> 1]; issue_k(c, phys); issue_v(c, phys); }

    // Q (fp8): register fragments for small tiles, an LDS tile otherwise.
    constexpr bool QL = q_in_lds(D, MW);
    constexpr int QS = q_lds_stride(D);
    uint8_t* q_lds = reinterpret_cast<uint8_t*>(shared_mem) + S * STAGE * V_TILE_BYTES;
    auto load_q16 = [&](int gr, int col) {
        uint8x16_t v = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        if (gr < R) {
            const int qrow = (gr / hpk) * num_q_heads + kv_head * hpk + gr % hpk;
            const q_type* qp = q + static_cast<int64_t>(b) * q_stride + static_cast<int64_t>(qrow) * D + col;
            if constexpr (std::is_same<q_type, uint8_t>::value) {
                v = *reinterpret_cast<const uint8x16_t*>(qp);
            } else {
                using qx8 = __attribute__((__vector_size__(8 * sizeof(q_type)))) q_type;
                const qx8 a0 = *reinterpret_cast<const qx8*>(qp);
                const qx8 a1 = *reinterpret_cast<const qx8*>(qp + 8);
                intx4 w;
                w[0] = to_f8_from_f32<is_e4m3>(to_float(a0[0]), to_float(a0[1]), to_float(a0[2]), to_float(a0[3]));
                w[1] = to_f8_from_f32<is_e4m3>(to_float(a0[4]), to_float(a0[5]), to_float(a0[6]), to_float(a0[7]));
                w[2] = to_f8_from_f32<is_e4m3>(to_float(a1[0]), to_float(a1[1]), to_float(a1[2]), to_float(a1[3]));
                w[3] = to_f8_from_f32<is_e4m3>(to_float(a1[4]), to_float(a1[5]), to_float(a1[6]), to_float(a1[7]));
                v = __builtin_bit_cast(uint8x16_t, w);
            }
        }
        return v;
    };
    uint8x16_t qf[QL ? 1 : MW][QL ? 1 : KC];
    if constexpr (QL) {
        for (int i = threadIdx.x; i < ROWS * (D / 16); i += S * WARP_SIZE) {
            const int row = i / (D / 16), col = (i % (D / 16)) * 16;
            *reinterpret_cast<uint8x16_t*>(q_lds + row * QS + col) = load_q16(row0 + row, col);
        }
        __syncthreads();
    } else {
        #pragma unroll
        for (int m = 0; m < MW; ++m)
            #pragma unroll
            for (int kc = 0; kc < KC; ++kc) qf[m][kc] = load_q16(row0 + m * 16 + r, 64 * kc + 16 * g);
    }
    auto q_frag = [&](int m, int kc) {
        if constexpr (QL) return *reinterpret_cast<const uint8x16_t*>(q_lds + (m * 16 + r) * QS + 64 * kc + 16 * g);
        else return qf[m][kc];
    };
    // Causal limit per row: token index must be <= limit.
    int limit[MW];
    #pragma unroll
    for (int m = 0; m < MW; ++m) {
        const int gr = MIN_T(row0 + m * 16 + r, R - 1);
        limit[m] = valid - mtp + gr / hpk;
    }

    float row_max[MW], row_sum[MW];
    float4_t acc[MW][D / 16];
    #pragma unroll
    for (int m = 0; m < MW; ++m) {
        row_max[m] = -FLT_MAX;
        row_sum[m] = 0.0f;
        #pragma unroll
        for (int i = 0; i < D / 16; ++i) acc[m][i] = {0.0f, 0.0f, 0.0f, 0.0f};
    }
    uint8_t* stage = reinterpret_cast<uint8_t*>(shared_mem) + warp * STAGE * V_TILE_BYTES;

    for (; c < c_end; c += S) {
        const int next = c + S;
        const int next_phys = next < c_end ? table[next >> 1] : 0;
        const int base_tok = c * CHUNK;
        // ---- S = Q K^T over the 32-token chunk.
        float4_t s[MW][2];
        #pragma unroll
        for (int m = 0; m < MW; ++m) { s[m][0] = {0.f, 0.f, 0.f, 0.f}; s[m][1] = {0.f, 0.f, 0.f, 0.f}; }
        #pragma unroll
        for (int kc = 0; kc < KC; ++kc) {
            #pragma unroll
            for (int m = 0; m < MW; ++m) {
                const uint8x16_t qcur = q_frag(m, kc);
                const intx2* qv = reinterpret_cast<const intx2*>(&qcur);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const intx2* kv = reinterpret_cast<const intx2*>(&kf[i][kc]);
                    builtin_amdgcn_mmac_fp8<is_e4m3>(qv[0], kv[0], s[m][i]);
                    builtin_amdgcn_mmac_fp8<is_e4m3>(qv[1], kv[1], s[m][i]);
                }
            }
        }
        if (next < c_end) issue_k(next, next_phys);

        // ---- Causal / tail mask: only chunks reaching the last mtp tokens.
        if (base_tok + CHUNK - 1 > valid - mtp) {
            #pragma unroll
            for (int m = 0; m < MW; ++m)
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (base_tok + 16 * i + 4 * g + j > limit[m]) s[m][i][j] = -INFINITY;
        }

        // ---- Online softmax.
        intx2 p[MW];
        #pragma unroll
        for (int m = 0; m < MW; ++m) {
            float mx = MAX_T(MAX_T(MAX_T(s[m][0][0], s[m][0][1]), MAX_T(s[m][0][2], s[m][0][3])),
                             MAX_T(MAX_T(s[m][1][0], s[m][1][1]), MAX_T(s[m][1][2], s[m][1][3])));
            mx = MAX_T(mx, __shfl_xor_tmp(mx, 32));
            mx = MAX_T(mx, __shfl_swap16(mx));
            const float new_max = MAX_T(row_max[m], mx);
            const float alpha = __builtin_amdgcn_exp2f((row_max[m] - new_max) * scale_log2);
            const float base = new_max * scale_log2;
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s[m][i][j] = __builtin_amdgcn_exp2f(s[m][i][j] * scale_log2 - base);
                    sum += s[m][i][j];
                }
            sum += __shfl_xor_tmp(sum, 32);
            sum += __shfl_swap16(sum);
            row_sum[m] = row_sum[m] * alpha + sum;
            row_max[m] = new_max;
            #pragma unroll
            for (int i = 0; i < D / 16; ++i) acc[m][i] *= alpha;
            p[m][0] = to_f8_from_f32<is_e4m3>(s[m][0][0], s[m][0][1], s[m][0][2], s[m][0][3]);
            p[m][1] = to_f8_from_f32<is_e4m3>(s[m][1][0], s[m][1][1], s[m][1][2], s[m][1][3]);
        }

        // ---- V: zero tokens past the sequence end, stage, transpose-read, MMAC.
        if (base_tok + CHUNK > valid) {
            #pragma unroll
            for (int t = 0; t < KC; ++t)
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                    if (base_tok + 16 * h + v_row >= valid) vf[t][h] = uint8x16_t{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        }
        #pragma unroll
        for (int t0 = 0; t0 < KC; t0 += STAGE) {
            #pragma unroll
            for (int t = t0; t < t0 + STAGE && t < KC; ++t) {
                uint8_t* slot = stage + (t - t0) * V_TILE_BYTES;
                *reinterpret_cast<uint8x16_t*>(slot + v_lds) = vf[t][0];
                *reinterpret_cast<uint8x16_t*>(slot + 1024 + v_lds) = vf[t][1];
            }
            asm volatile("" ::: "memory");
            if (t0 + STAGE >= KC && next < c_end) issue_v(next, next_phys);
            intx4 frag[STAGE][2];
            #pragma unroll
            for (int t = t0; t < t0 + STAGE && t < KC; ++t) {
                int8_t* slot = reinterpret_cast<int8_t*>(stage + (t - t0) * V_TILE_BYTES);
                frag[t - t0][0] = __builtin_hcu_ds_read_matrix_format_u8(slot, 0, 2, 2, 1);
                frag[t - t0][1] = __builtin_hcu_ds_read_matrix_format_u8(slot + 32, 0, 2, 2, 1);
            }
            asm volatile("" ::: "memory");
            #pragma unroll
            for (int t = t0; t < t0 + STAGE && t < KC; ++t)
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const intx2* fv = reinterpret_cast<const intx2*>(&frag[t - t0][half]);
                    #pragma unroll
                    for (int m = 0; m < MW; ++m) {
                        builtin_amdgcn_mmac_fp8<is_e4m3>(p[m], fv[0], acc[m][t * 4 + half * 2 + 0]);
                        builtin_amdgcn_mmac_fp8<is_e4m3>(p[m], fv[1], acc[m][t * 4 + half * 2 + 1]);
                    }
                }
        }
    }

    // ---- Merge the S waves of this CTA (same rows, disjoint chunks).
    __syncthreads();
    float* ms_max = reinterpret_cast<float*>(shared_mem);
    float* ms_sum = ms_max + S * ROWS;
    // The following barrier ends all max/sum reads before compact reuse.
    float* red = COMPACT ? reinterpret_cast<float*>(shared_mem) : ms_sum + S * ROWS + 16;
    if (g == 0) {
        #pragma unroll
        for (int m = 0; m < MW; ++m) {
            ms_max[warp * ROWS + m * 16 + r] = row_max[m];
            ms_sum[warp * ROWS + m * 16 + r] = row_sum[m];
        }
    }
    __syncthreads();
    float fin_max[MW], fin_sum[MW];
    #pragma unroll
    for (int m = 0; m < MW; ++m) {
        float M = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < S; ++w) M = MAX_T(M, ms_max[w * ROWS + m * 16 + r]);
        float L = 0.0f;
        #pragma unroll
        for (int w = 0; w < S; ++w)
            L += ms_sum[w * ROWS + m * 16 + r] * __builtin_amdgcn_exp2f((ms_max[w * ROWS + m * 16 + r] - M) * scale_log2);
        fin_max[m] = M;
        fin_sum[m] = L;
        const float f = __builtin_amdgcn_exp2f((row_max[m] - M) * scale_log2) / (L + 1e-6f);
        #pragma unroll
        for (int i = 0; i < D / 16; ++i) acc[m][i] *= f;
    }

    const bool final_out = nparts == 1;
    constexpr int RC = red_cols(S, D);
    constexpr int RS = COMPACT ? RC : RC + 4;
    const int tid = threadIdx.x;
    using sx4 = __attribute__((__vector_size__(4 * sizeof(scalar_t)))) scalar_t;
    using sx8 = __attribute__((__vector_size__(8 * sizeof(scalar_t)))) scalar_t;
    auto head_of = [&](int gr) { return (gr / hpk) * num_q_heads + kv_head * hpk + gr % hpk; };
    #pragma unroll
    for (int m = 0; m < MW; ++m) {
        #pragma unroll
        for (int blk = 0; blk < D / RC; ++blk) {
            __syncthreads();
            // acc tile (2*b32 + f) holds dims 32*b32 + 8j + 2g + f.
            #pragma unroll
            for (int b32 = 0; b32 < RC / 32; ++b32)
                #pragma unroll
                for (int f = 0; f < 2; ++f)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        red[(warp * 16 + r) * RS + (COMPACT ? ((32 * b32 + 8 * j + 2 * g + f) ^ (r * 4)) : (32 * b32 + 8 * j + 2 * g + f))] =
                            acc[m][(blk * (RC / 32) + b32) * 2 + f][j];
            __syncthreads();
            if constexpr (COMPACT && D == 256 && MW == 2 && S == 4 && !FUSE && is_e4m3 && std::is_same<scalar_t, uint16_t>::value && std::is_same<q_type, uint16_t>::value) {
                // Keep FP32 LDS payloads, original per-element wave order,
                // and the same BF16 rounding point; pair two output vectors.
                for (int item = tid; item < 16 * RC / 8; item += S * WARP_SIZE) {
                    const int rr = item / (RC / 8);
                    const int d8 = (item % (RC / 8)) * 8;
                    float4_t sum_lo = {0.f, 0.f, 0.f, 0.f};
                    float4_t sum_hi = {0.f, 0.f, 0.f, 0.f};
                    #pragma unroll
                    for (int w = 0; w < S; ++w) {
                        // Separate 16-byte reads preserve XOR row swizzling
                        // and alignment; one float8 read would not do so.
                        sum_lo += *reinterpret_cast<const float4_t*>(red + (w * 16 + rr) * RS + (d8 ^ (rr * 4)));
                        sum_hi += *reinterpret_cast<const float4_t*>(red + (w * 16 + rr) * RS + ((d8 + 4) ^ (rr * 4)));
                    }
                    const int gr = row0 + m * 16 + rr;
                    if (gr < R) {
                        const int head_all = head_of(gr);
                        sx8 o;
                        #pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            o[e] = from_float<scalar_t>(sum_lo[e]);
                            o[e + 4] = from_float<scalar_t>(sum_hi[e]);
                        }
                        scalar_t* dst = final_out
                            ? out + (static_cast<int64_t>(b) * num_heads + head_all) * D
                            : out_tmp + out_tmp_offset + ((static_cast<int64_t>(b) * num_heads + head_all) * grid_parts + part) * D;
                        *reinterpret_cast<sx8*>(dst + blk * RC + d8) = o;
                    }
                }
            } else {
            for (int item = tid; item < 16 * RC / 4; item += S * WARP_SIZE) {
                const int rr = item / (RC / 4);
                const int d4 = (item % (RC / 4)) * 4;
                float4_t sum4 = {0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int w = 0; w < S; ++w)
                    sum4 += *reinterpret_cast<const float4_t*>(red + (w * 16 + rr) * RS + (COMPACT ? (d4 ^ (rr * 4)) : d4));
                const int gr = row0 + m * 16 + rr;
                if (gr < R) {
                    const int head_all = head_of(gr);
                    sx4 o = {from_float<scalar_t>(sum4[0]), from_float<scalar_t>(sum4[1]),
                             from_float<scalar_t>(sum4[2]), from_float<scalar_t>(sum4[3])};
                    scalar_t* dst = final_out
                        ? out + (static_cast<int64_t>(b) * num_heads + head_all) * D
                        : out_tmp + out_tmp_offset + ((static_cast<int64_t>(b) * num_heads + head_all) * grid_parts + part) * D;
                    *reinterpret_cast<sx4*>(dst + blk * RC + d4) = o;
                }
            }
            }
        }
    }
    if (final_out) return;
    if (warp == 0 && g == 0) {
        #pragma unroll
        for (int m = 0; m < MW; ++m) {
            const int gr = row0 + m * 16 + r;
            if (gr < R) {
                const int64_t off = (static_cast<int64_t>(b) * num_heads + head_of(gr)) * grid_parts + part;
                reinterpret_cast<float*>(out_tmp)[off] = fin_sum[m];
                reinterpret_cast<float*>(out_tmp + max_tmp_offset)[off] = fin_max[m] * scale_log2;
            }
        }
    }

    if constexpr (MW > 1 || !FUSE) return;
    // ---- Fused split-K combine: the last CTA of this (batch, head, row group) merges.
    __threadfence();
    __syncthreads();
    int* flag = reinterpret_cast<int*>(shared_mem);
    const int slot = (b * num_kv_heads + kv_head) * row_groups + rg;
    if (tid == 0) flag[0] = atomicAdd(counters + slot, 1);
    __syncthreads();
    if (flag[0] != nparts - 1) return;
    __threadfence();
    const int rows_here = MIN_T(ROWS, R - row0);
    float* wts = reinterpret_cast<float*>(shared_mem) + 16;     // [rows][nparts]
    // Partials written by other CTAs: read through L2 (glc), never a stale L1 line.
    float* sums = reinterpret_cast<float*>(out_tmp);
    float* maxs = reinterpret_cast<float*>(out_tmp + max_tmp_offset);
    auto ld_l2 = [](float* p) { return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); };
    for (int row = warp; row < rows_here; row += S) {
        const int64_t off = (static_cast<int64_t>(b) * num_heads + head_of(row0 + row)) * grid_parts;
        float M = -INFINITY;
        for (int i = lane; i < nparts; i += WARP_SIZE) M = MAX_T(M, ld_l2(maxs + off + i));
        for (int mask = 32; mask > 0; mask >>= 1) M = MAX_T(M, __shfl_xor(M, mask));
        float L = 0.0f;
        for (int i = lane; i < nparts; i += WARP_SIZE) {
            const float sv = ld_l2(sums + off + i);
            const float w = sv > 0.0f ? sv * __builtin_amdgcn_exp2f(ld_l2(maxs + off + i) - M) : 0.0f;
            wts[row * nparts + i] = w;
            L += w;
        }
        for (int mask = 32; mask > 0; mask >>= 1) L += __shfl_xor(L, mask);
        const float inv = __fdividef(1.0f, L + 1e-6f);
        for (int i = lane; i < nparts; i += WARP_SIZE) wts[row * nparts + i] *= inv;
    }
    __syncthreads();
    // Keep the buffer descriptor uniform across the entire CTA; only the byte
    // offset varies by lane. A per-row descriptor serializes vector loads.
    const auto partial_rsrc = make_rsrc(reinterpret_cast<const uint8_t*>(out_tmp + out_tmp_offset),
        (b + 1) * num_heads * grid_parts * D * sizeof(scalar_t));
    // Spread the merge across all waves even for a four-row query group.
    // Four-byte (D=128) or eight-byte (D=256) vectors give one row per wave.
    constexpr int OV = D == 128 ? 2 : 4;
    using sxv = __attribute__((__vector_size__(OV * sizeof(scalar_t)))) scalar_t;
    for (int item = tid; item < rows_here * (D / OV); item += S * WARP_SIZE) {
        const int row = item / (D / OV);
        const int col = (item % (D / OV)) * OV;
        const int head_all = head_of(row0 + row);
        const int partial_base = ((b * num_heads + head_all) * grid_parts * D + col) * sizeof(scalar_t);
        const float* w = wts + row * nparts;
        float accv[OV] = {};
        constexpr int ILP = 8;
        for (int i0 = 0; i0 < nparts; i0 += ILP) {
            sxv x[ILP];
            #pragma unroll
            for (int u = 0; u < ILP; ++u) {
                const int offset = partial_base + MIN_T(i0 + u, nparts - 1) * D * sizeof(scalar_t);
                if constexpr (OV == 2)
                    x[u] = __builtin_bit_cast(sxv, buffer_load32(partial_rsrc, offset, 0, 1));
                else
                    x[u] = __builtin_bit_cast(sxv, buffer_load64(partial_rsrc, offset, 0, 1));
            }
            #pragma unroll
            for (int u = 0; u < ILP; ++u) {
                const float wi = i0 + u < nparts ? w[i0 + u] : 0.0f;
                #pragma unroll
                for (int e = 0; e < OV; ++e) accv[e] += combine_to_float(x[u][e]) * wi;
            }
        }
        sxv o;
        #pragma unroll
        for (int e = 0; e < OV; ++e) o[e] = from_float<scalar_t>(accv[e]);
        *reinterpret_cast<sxv*>(out + (static_cast<int64_t>(b) * num_heads + head_all) * D + col) = o;
    }
    if (tid == 0) atomicExch(counters + slot, 0);
#endif
}



template <typename scalar_t, typename q_type, bool is_e4m3, int D, int MW, int S, int STAGE, bool FUSE = true>
__launch_bounds__(S * WARP_SIZE)
__global__ void pa_bhsd_fp8(
    scalar_t* __restrict__ out, scalar_t* __restrict__ out_tmp,
    const q_type* __restrict__ q, const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache,
    const int* __restrict__ block_tables, const int* __restrict__ seq_lens,
    int num_q_heads, int num_kv_heads, int mtp, int row_groups, int max_num_blocks_per_seq,
    int q_stride, int k_block_stride, int v_block_stride, int grid_parts, int one_wave_parts, int min_chunks,
    int* __restrict__ counters)
{
#if defined(__gfx938__)
    extern __shared__ char shared_mem[];
    constexpr int KC = D / 64;
    constexpr int ROWS = 16 * MW;
    constexpr float scale = (D == 64 ? 0.125f : (D == 128 ? 0.0883883476f : (D == 192 ? 0.0721687836f : 0.0625f)));
    constexpr float scale_log2 = scale * M_LOG2E;

    const int kv_head = blockIdx.x / row_groups;
    const int rg = blockIdx.x % row_groups;
    const int part = blockIdx.y;
    const int b = blockIdx.z;
    const int valid = __builtin_amdgcn_readfirstlane(seq_lens[b]);
    const int chunks = DIVIDE_ROUND_UP(valid, CHUNK);
    const int nparts = valid_partitions(chunks, grid_parts, one_wave_parts, min_chunks);
    if (part >= nparts) return;

    const int warp = __builtin_amdgcn_readfirstlane(threadIdx.x / WARP_SIZE);
    const int lane = threadIdx.x % WARP_SIZE;
    const int r = lane & 15;
    const int g = lane >> 4;
    const int hpk = num_q_heads / num_kv_heads;
    const int R = hpk * mtp;
    const int row0 = rg * ROWS;
    const int num_heads = num_q_heads * mtp;

    const int c_begin = static_cast<int>(static_cast<int64_t>(part) * chunks / nparts);
    const int c_end = static_cast<int>(static_cast<int64_t>(part + 1) * chunks / nparts);

    const int* table = block_tables + static_cast<int64_t>(b) * max_num_blocks_per_seq;
    const uint8_t* k_head = k_cache + kv_head * (64 * D);
    const uint8_t* v_head = v_cache + kv_head * (64 * D);
    auto chunk_k = [&](int c, int phys) {
        return k_head + static_cast<int64_t>(phys) * k_block_stride + (c & 1) * (CHUNK * D);
    };
    auto chunk_v = [&](int c, int phys) {
        return v_head + static_cast<int64_t>(phys) * v_block_stride + (c & 1) * (CHUNK * D);
    };

    // K fragment rows: tile i column n holds token 16*i + 4*(n&3) + (n>>2), so the
    // P fragment of a 32-token chunk packs straight from the two score tiles.
    const int k_voff = (4 * (r & 3) + (r >> 2)) * D + 16 * g;
    // V rows: load (T, h) covers rows 16h..16h+15 of 64-dim column tile T.
    const int v_row = lane >> 2;
    const int v_voff = v_row * D + 16 * (lane & 3);
    const int v_lds = v_row * 64 + ((16 * (lane & 3)) ^ ((v_row & 2) << 4));

    uint8x16_t kf[2][KC];
    uint8x16_t vf[KC][2];
    auto issue_k = [&](int c, int phys) {
        const auto rs = make_rsrc(chunk_k(c, phys), CHUNK * D);
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int kc = 0; kc < KC; ++kc) kf[i][kc] = load16(rs, k_voff, 16 * i * D + 64 * kc);
    };
    auto issue_v = [&](int c, int phys) {
        const auto rs = make_rsrc(chunk_v(c, phys), CHUNK * D);
        #pragma unroll
        for (int t = 0; t < KC; ++t)
            #pragma unroll
            for (int h = 0; h < 2; ++h) vf[t][h] = load16(rs, v_voff, 16 * h * D + 64 * t);
    };

    int c = c_begin + warp;
    if (c < c_end) { const int phys = table[c >> 1]; issue_k(c, phys); issue_v(c, phys); }

    // Q (fp8): register fragments for small tiles, an LDS tile otherwise.
    constexpr bool QL = q_in_lds(D, MW);
    constexpr int QS = q_lds_stride(D);
    uint8_t* q_lds = reinterpret_cast<uint8_t*>(shared_mem) + S * STAGE * V_TILE_BYTES;
    auto load_q16 = [&](int gr, int col) {
        uint8x16_t v = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        if (gr < R) {
            const int qrow = (gr / hpk) * num_q_heads + kv_head * hpk + gr % hpk;
            const q_type* qp = q + static_cast<int64_t>(b) * q_stride + static_cast<int64_t>(qrow) * D + col;
            if constexpr (std::is_same<q_type, uint8_t>::value) {
                v = *reinterpret_cast<const uint8x16_t*>(qp);
            } else {
                using qx8 = __attribute__((__vector_size__(8 * sizeof(q_type)))) q_type;
                const qx8 a0 = *reinterpret_cast<const qx8*>(qp);
                const qx8 a1 = *reinterpret_cast<const qx8*>(qp + 8);
                intx4 w;
                w[0] = to_f8_from_f32<is_e4m3>(to_float(a0[0]), to_float(a0[1]), to_float(a0[2]), to_float(a0[3]));
                w[1] = to_f8_from_f32<is_e4m3>(to_float(a0[4]), to_float(a0[5]), to_float(a0[6]), to_float(a0[7]));
                w[2] = to_f8_from_f32<is_e4m3>(to_float(a1[0]), to_float(a1[1]), to_float(a1[2]), to_float(a1[3]));
                w[3] = to_f8_from_f32<is_e4m3>(to_float(a1[4]), to_float(a1[5]), to_float(a1[6]), to_float(a1[7]));
                v = __builtin_bit_cast(uint8x16_t, w);
            }
        }
        return v;
    };
    uint8x16_t qf[QL ? 1 : MW][QL ? 1 : KC];
    if constexpr (QL) {
        for (int i = threadIdx.x; i < ROWS * (D / 16); i += S * WARP_SIZE) {
            const int row = i / (D / 16), col = (i % (D / 16)) * 16;
            *reinterpret_cast<uint8x16_t*>(q_lds + row * QS + col) = load_q16(row0 + row, col);
        }
        __syncthreads();
    } else {
        #pragma unroll
        for (int m = 0; m < MW; ++m)
            #pragma unroll
            for (int kc = 0; kc < KC; ++kc) qf[m][kc] = load_q16(row0 + m * 16 + r, 64 * kc + 16 * g);
    }
    auto q_frag = [&](int m, int kc) {
        if constexpr (QL) return *reinterpret_cast<const uint8x16_t*>(q_lds + (m * 16 + r) * QS + 64 * kc + 16 * g);
        else return qf[m][kc];
    };
    // Causal limit per row: token index must be <= limit.
    int limit[MW];
    #pragma unroll
    for (int m = 0; m < MW; ++m) {
        const int gr = MIN_T(row0 + m * 16 + r, R - 1);
        limit[m] = valid - mtp + gr / hpk;
    }

    float row_max[MW], row_sum[MW];
    float4_t acc[MW][D / 16];
    #pragma unroll
    for (int m = 0; m < MW; ++m) {
        row_max[m] = -FLT_MAX;
        row_sum[m] = 0.0f;
        #pragma unroll
        for (int i = 0; i < D / 16; ++i) acc[m][i] = {0.0f, 0.0f, 0.0f, 0.0f};
    }
    uint8_t* stage = reinterpret_cast<uint8_t*>(shared_mem) + warp * STAGE * V_TILE_BYTES;

    for (; c < c_end; c += S) {
        const int next = c + S;
        const int next_phys = next < c_end ? table[next >> 1] : 0;
        const int base_tok = c * CHUNK;
        // ---- S = Q K^T over the 32-token chunk.
        float4_t s[MW][2];
        #pragma unroll
        for (int m = 0; m < MW; ++m) { s[m][0] = {0.f, 0.f, 0.f, 0.f}; s[m][1] = {0.f, 0.f, 0.f, 0.f}; }
        #pragma unroll
        for (int kc = 0; kc < KC; ++kc) {
            #pragma unroll
            for (int m = 0; m < MW; ++m) {
                const uint8x16_t qcur = q_frag(m, kc);
                const intx2* qv = reinterpret_cast<const intx2*>(&qcur);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const intx2* kv = reinterpret_cast<const intx2*>(&kf[i][kc]);
                    builtin_amdgcn_mmac_fp8<is_e4m3>(qv[0], kv[0], s[m][i]);
                    builtin_amdgcn_mmac_fp8<is_e4m3>(qv[1], kv[1], s[m][i]);
                }
            }
        }
        if (next < c_end) issue_k(next, next_phys);

        // ---- Causal / tail mask: only chunks reaching the last mtp tokens.
        if (base_tok + CHUNK - 1 > valid - mtp) {
            #pragma unroll
            for (int m = 0; m < MW; ++m)
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (base_tok + 16 * i + 4 * g + j > limit[m]) s[m][i][j] = -INFINITY;
        }

        // ---- Online softmax.
        intx2 p[MW];
        #pragma unroll
        for (int m = 0; m < MW; ++m) {
            float mx = MAX_T(MAX_T(MAX_T(s[m][0][0], s[m][0][1]), MAX_T(s[m][0][2], s[m][0][3])),
                             MAX_T(MAX_T(s[m][1][0], s[m][1][1]), MAX_T(s[m][1][2], s[m][1][3])));
            mx = MAX_T(mx, __shfl_xor_tmp(mx, 32));
            mx = MAX_T(mx, __shfl_swap16(mx));
            const float new_max = MAX_T(row_max[m], mx);
            const float alpha = __builtin_amdgcn_exp2f((row_max[m] - new_max) * scale_log2);
            const float base = new_max * scale_log2;
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s[m][i][j] = __builtin_amdgcn_exp2f(s[m][i][j] * scale_log2 - base);
                    sum += s[m][i][j];
                }
            sum += __shfl_xor_tmp(sum, 32);
            sum += __shfl_swap16(sum);
            row_sum[m] = row_sum[m] * alpha + sum;
            row_max[m] = new_max;
            #pragma unroll
            for (int i = 0; i < D / 16; ++i) acc[m][i] *= alpha;
            p[m][0] = to_f8_from_f32<is_e4m3>(s[m][0][0], s[m][0][1], s[m][0][2], s[m][0][3]);
            p[m][1] = to_f8_from_f32<is_e4m3>(s[m][1][0], s[m][1][1], s[m][1][2], s[m][1][3]);
        }

        // ---- V: zero tokens past the sequence end, stage, transpose-read, MMAC.
        if (base_tok + CHUNK > valid) {
            #pragma unroll
            for (int t = 0; t < KC; ++t)
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                    if (base_tok + 16 * h + v_row >= valid) vf[t][h] = uint8x16_t{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        }
        #pragma unroll
        for (int t0 = 0; t0 < KC; t0 += STAGE) {
            #pragma unroll
            for (int t = t0; t < t0 + STAGE && t < KC; ++t) {
                uint8_t* slot = stage + (t - t0) * V_TILE_BYTES;
                *reinterpret_cast<uint8x16_t*>(slot + v_lds) = vf[t][0];
                *reinterpret_cast<uint8x16_t*>(slot + 1024 + v_lds) = vf[t][1];
            }
            asm volatile("" ::: "memory");
            if (t0 + STAGE >= KC && next < c_end) issue_v(next, next_phys);
            intx4 frag[STAGE][2];
            #pragma unroll
            for (int t = t0; t < t0 + STAGE && t < KC; ++t) {
                int8_t* slot = reinterpret_cast<int8_t*>(stage + (t - t0) * V_TILE_BYTES);
                frag[t - t0][0] = __builtin_hcu_ds_read_matrix_format_u8(slot, 0, 2, 2, 1);
                frag[t - t0][1] = __builtin_hcu_ds_read_matrix_format_u8(slot + 32, 0, 2, 2, 1);
            }
            asm volatile("" ::: "memory");
            #pragma unroll
            for (int t = t0; t < t0 + STAGE && t < KC; ++t)
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const intx2* fv = reinterpret_cast<const intx2*>(&frag[t - t0][half]);
                    #pragma unroll
                    for (int m = 0; m < MW; ++m) {
                        builtin_amdgcn_mmac_fp8<is_e4m3>(p[m], fv[0], acc[m][t * 4 + half * 2 + 0]);
                        builtin_amdgcn_mmac_fp8<is_e4m3>(p[m], fv[1], acc[m][t * 4 + half * 2 + 1]);
                    }
                }
        }
    }

    // ---- Merge the S waves of this CTA (same rows, disjoint chunks).
    __syncthreads();
    float* ms_max = reinterpret_cast<float*>(shared_mem);
    float* ms_sum = ms_max + S * ROWS;
    float* red = ms_sum + S * ROWS + 16;
    if (g == 0) {
        #pragma unroll
        for (int m = 0; m < MW; ++m) {
            ms_max[warp * ROWS + m * 16 + r] = row_max[m];
            ms_sum[warp * ROWS + m * 16 + r] = row_sum[m];
        }
    }
    __syncthreads();
    float fin_max[MW], fin_sum[MW];
    #pragma unroll
    for (int m = 0; m < MW; ++m) {
        float M = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < S; ++w) M = MAX_T(M, ms_max[w * ROWS + m * 16 + r]);
        float L = 0.0f;
        #pragma unroll
        for (int w = 0; w < S; ++w)
            L += ms_sum[w * ROWS + m * 16 + r] * __builtin_amdgcn_exp2f((ms_max[w * ROWS + m * 16 + r] - M) * scale_log2);
        fin_max[m] = M;
        fin_sum[m] = L;
        const float f = __builtin_amdgcn_exp2f((row_max[m] - M) * scale_log2) / (L + 1e-6f);
        #pragma unroll
        for (int i = 0; i < D / 16; ++i) acc[m][i] *= f;
    }

    const bool final_out = nparts == 1;
    constexpr int RC = red_cols(S, D);
    constexpr int RS = RC + 4;
    const int tid = threadIdx.x;
    using sx4 = __attribute__((__vector_size__(4 * sizeof(scalar_t)))) scalar_t;
    using sx8 = __attribute__((__vector_size__(8 * sizeof(scalar_t)))) scalar_t;
    auto head_of = [&](int gr) { return (gr / hpk) * num_q_heads + kv_head * hpk + gr % hpk; };
    #pragma unroll
    for (int m = 0; m < MW; ++m) {
        #pragma unroll
        for (int blk = 0; blk < D / RC; ++blk) {
            __syncthreads();
            // acc tile (2*b32 + f) holds dims 32*b32 + 8j + 2g + f.
            #pragma unroll
            for (int b32 = 0; b32 < RC / 32; ++b32)
                #pragma unroll
                for (int f = 0; f < 2; ++f)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        red[(warp * 16 + r) * RS + 32 * b32 + 8 * j + 2 * g + f] =
                            acc[m][(blk * (RC / 32) + b32) * 2 + f][j];
            __syncthreads();
            for (int item = tid; item < 16 * RC / 4; item += S * WARP_SIZE) {
                const int rr = item / (RC / 4);
                const int d4 = (item % (RC / 4)) * 4;
                float4_t sum4 = {0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int w = 0; w < S; ++w)
                    sum4 += *reinterpret_cast<const float4_t*>(red + (w * 16 + rr) * RS + d4);
                const int gr = row0 + m * 16 + rr;
                if (gr < R) {
                    const int head_all = head_of(gr);
                    sx4 o = {from_float<scalar_t>(sum4[0]), from_float<scalar_t>(sum4[1]),
                             from_float<scalar_t>(sum4[2]), from_float<scalar_t>(sum4[3])};
                    scalar_t* dst = final_out
                        ? out + (static_cast<int64_t>(b) * num_heads + head_all) * D
                        : out_tmp + out_tmp_offset + ((static_cast<int64_t>(b) * num_heads + head_all) * grid_parts + part) * D;
                    *reinterpret_cast<sx4*>(dst + blk * RC + d4) = o;
                }
            }
        }
    }
    if (final_out) return;
    if (warp == 0 && g == 0) {
        #pragma unroll
        for (int m = 0; m < MW; ++m) {
            const int gr = row0 + m * 16 + r;
            if (gr < R) {
                const int64_t off = (static_cast<int64_t>(b) * num_heads + head_of(gr)) * grid_parts + part;
                reinterpret_cast<float*>(out_tmp)[off] = fin_sum[m];
                reinterpret_cast<float*>(out_tmp + max_tmp_offset)[off] = fin_max[m] * scale_log2;
            }
        }
    }

    if constexpr (MW > 1 || !FUSE) return;
    // ---- Fused split-K combine: the last CTA of this (batch, head, row group) merges.
    __threadfence();
    __syncthreads();
    int* flag = reinterpret_cast<int*>(shared_mem);
    const int slot = (b * num_kv_heads + kv_head) * row_groups + rg;
    if (tid == 0) flag[0] = atomicAdd(counters + slot, 1);
    __syncthreads();
    if (flag[0] != nparts - 1) return;
    __threadfence();
    const int rows_here = MIN_T(ROWS, R - row0);
    float* wts = reinterpret_cast<float*>(shared_mem) + 16;     // [rows][nparts]
    // Partials written by other CTAs: read through L2 (glc), never a stale L1 line.
    float* sums = reinterpret_cast<float*>(out_tmp);
    float* maxs = reinterpret_cast<float*>(out_tmp + max_tmp_offset);
    auto ld_l2 = [](float* p) { return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); };
    for (int row = warp; row < rows_here; row += S) {
        const int64_t off = (static_cast<int64_t>(b) * num_heads + head_of(row0 + row)) * grid_parts;
        float M = -INFINITY;
        for (int i = lane; i < nparts; i += WARP_SIZE) M = MAX_T(M, ld_l2(maxs + off + i));
        for (int mask = 32; mask > 0; mask >>= 1) M = MAX_T(M, __shfl_xor(M, mask));
        float L = 0.0f;
        for (int i = lane; i < nparts; i += WARP_SIZE) {
            const float sv = ld_l2(sums + off + i);
            const float w = sv > 0.0f ? sv * __builtin_amdgcn_exp2f(ld_l2(maxs + off + i) - M) : 0.0f;
            wts[row * nparts + i] = w;
            L += w;
        }
        for (int mask = 32; mask > 0; mask >>= 1) L += __shfl_xor(L, mask);
        const float inv = __fdividef(1.0f, L + 1e-6f);
        for (int i = lane; i < nparts; i += WARP_SIZE) wts[row * nparts + i] *= inv;
    }
    __syncthreads();
    // Keep the buffer descriptor uniform across the entire CTA; only the byte
    // offset varies by lane. A per-row descriptor serializes vector loads.
    const auto partial_rsrc = make_rsrc(reinterpret_cast<const uint8_t*>(out_tmp + out_tmp_offset),
        (b + 1) * num_heads * grid_parts * D * sizeof(scalar_t));
    // Spread the merge across all waves even for a four-row query group.
    // Four-byte (D=128) or eight-byte (D=256) vectors give one row per wave.
    constexpr int OV = D == 128 ? 2 : 4;
    using sxv = __attribute__((__vector_size__(OV * sizeof(scalar_t)))) scalar_t;
    for (int item = tid; item < rows_here * (D / OV); item += S * WARP_SIZE) {
        const int row = item / (D / OV);
        const int col = (item % (D / OV)) * OV;
        const int head_all = head_of(row0 + row);
        const int partial_base = ((b * num_heads + head_all) * grid_parts * D + col) * sizeof(scalar_t);
        const float* w = wts + row * nparts;
        float accv[OV] = {};
        constexpr int ILP = 8;
        for (int i0 = 0; i0 < nparts; i0 += ILP) {
            sxv x[ILP];
            #pragma unroll
            for (int u = 0; u < ILP; ++u) {
                const int offset = partial_base + MIN_T(i0 + u, nparts - 1) * D * sizeof(scalar_t);
                if constexpr (OV == 2)
                    x[u] = __builtin_bit_cast(sxv, buffer_load32(partial_rsrc, offset, 0, 1));
                else
                    x[u] = __builtin_bit_cast(sxv, buffer_load64(partial_rsrc, offset, 0, 1));
            }
            #pragma unroll
            for (int u = 0; u < ILP; ++u) {
                const float wi = i0 + u < nparts ? w[i0 + u] : 0.0f;
                #pragma unroll
                for (int e = 0; e < OV; ++e) accv[e] += combine_to_float(x[u][e]) * wi;
            }
        }
        sxv o;
        #pragma unroll
        for (int e = 0; e < OV; ++e) o[e] = from_float<scalar_t>(accv[e]);
        *reinterpret_cast<sxv*>(out + (static_cast<int64_t>(b) * num_heads + head_all) * D + col) = o;
    }
    if (tid == 0) atomicExch(counters + slot, 0);
#endif
}



template <typename scalar_t, typename q_type, bool is_e4m3, int D, int MW, int S, int STAGE, bool FUSE = true>
__launch_bounds__(S * WARP_SIZE)
__global__ void pa_bhsd_fp8_bf16red(
    scalar_t* __restrict__ out, scalar_t* __restrict__ out_tmp,
    const q_type* __restrict__ q, const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache,
    const int* __restrict__ block_tables, const int* __restrict__ seq_lens,
    int num_q_heads, int num_kv_heads, int mtp, int row_groups, int max_num_blocks_per_seq,
    int q_stride, int k_block_stride, int v_block_stride, int grid_parts, int one_wave_parts, int min_chunks,
    int* __restrict__ counters)
{
#if defined(__gfx938__)
    extern __shared__ char shared_mem[];
    constexpr int KC = D / 64;
    constexpr int ROWS = 16 * MW;
    constexpr float scale = (D == 64 ? 0.125f : (D == 128 ? 0.0883883476f : (D == 192 ? 0.0721687836f : 0.0625f)));
    constexpr float scale_log2 = scale * M_LOG2E;

    const int kv_head = blockIdx.x / row_groups;
    const int rg = blockIdx.x % row_groups;
    const int part = blockIdx.y;
    const int b = blockIdx.z;
    const int valid = __builtin_amdgcn_readfirstlane(seq_lens[b]);
    const int chunks = DIVIDE_ROUND_UP(valid, CHUNK);
    const int nparts = valid_partitions(chunks, grid_parts, one_wave_parts, min_chunks);
    if (part >= nparts) return;

    const int warp = __builtin_amdgcn_readfirstlane(threadIdx.x / WARP_SIZE);
    const int lane = threadIdx.x % WARP_SIZE;
    const int r = lane & 15;
    const int g = lane >> 4;
    const int hpk = num_q_heads / num_kv_heads;
    const int R = hpk * mtp;
    const int row0 = rg * ROWS;
    const int num_heads = num_q_heads * mtp;

    const int c_begin = static_cast<int>(static_cast<int64_t>(part) * chunks / nparts);
    const int c_end = static_cast<int>(static_cast<int64_t>(part + 1) * chunks / nparts);

    const int* table = block_tables + static_cast<int64_t>(b) * max_num_blocks_per_seq;
    const uint8_t* k_head = k_cache + kv_head * (64 * D);
    const uint8_t* v_head = v_cache + kv_head * (64 * D);
    auto chunk_k = [&](int c, int phys) {
        return k_head + static_cast<int64_t>(phys) * k_block_stride + (c & 1) * (CHUNK * D);
    };
    auto chunk_v = [&](int c, int phys) {
        return v_head + static_cast<int64_t>(phys) * v_block_stride + (c & 1) * (CHUNK * D);
    };

    // K fragment rows: tile i column n holds token 16*i + 4*(n&3) + (n>>2), so the
    // P fragment of a 32-token chunk packs straight from the two score tiles.
    const int k_voff = (4 * (r & 3) + (r >> 2)) * D + 16 * g;
    // V rows: load (T, h) covers rows 16h..16h+15 of 64-dim column tile T.
    const int v_row = lane >> 2;
    const int v_voff = v_row * D + 16 * (lane & 3);
    const int v_lds = v_row * 64 + ((16 * (lane & 3)) ^ ((v_row & 2) << 4));

    uint8x16_t kf[2][KC];
    uint8x16_t vf[KC][2];
    auto issue_k = [&](int c, int phys) {
        const auto rs = make_rsrc(chunk_k(c, phys), CHUNK * D);
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int kc = 0; kc < KC; ++kc) kf[i][kc] = load16(rs, k_voff, 16 * i * D + 64 * kc);
    };
    auto issue_v = [&](int c, int phys) {
        const auto rs = make_rsrc(chunk_v(c, phys), CHUNK * D);
        #pragma unroll
        for (int t = 0; t < KC; ++t)
            #pragma unroll
            for (int h = 0; h < 2; ++h) vf[t][h] = load16(rs, v_voff, 16 * h * D + 64 * t);
    };

    int c = c_begin + warp;
    if (c < c_end) { const int phys = table[c >> 1]; issue_k(c, phys); issue_v(c, phys); }

    // Q (fp8): register fragments for small tiles, an LDS tile otherwise.
    constexpr bool QL = q_in_lds(D, MW);
    constexpr int QS = q_lds_stride(D);
    uint8_t* q_lds = reinterpret_cast<uint8_t*>(shared_mem) + S * STAGE * V_TILE_BYTES;
    auto load_q16 = [&](int gr, int col) {
        uint8x16_t v = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        if (gr < R) {
            const int qrow = (gr / hpk) * num_q_heads + kv_head * hpk + gr % hpk;
            const q_type* qp = q + static_cast<int64_t>(b) * q_stride + static_cast<int64_t>(qrow) * D + col;
            if constexpr (std::is_same<q_type, uint8_t>::value) {
                v = *reinterpret_cast<const uint8x16_t*>(qp);
            } else {
                using qx8 = __attribute__((__vector_size__(8 * sizeof(q_type)))) q_type;
                const qx8 a0 = *reinterpret_cast<const qx8*>(qp);
                const qx8 a1 = *reinterpret_cast<const qx8*>(qp + 8);
                intx4 w;
                w[0] = to_f8_from_f32<is_e4m3>(to_float(a0[0]), to_float(a0[1]), to_float(a0[2]), to_float(a0[3]));
                w[1] = to_f8_from_f32<is_e4m3>(to_float(a0[4]), to_float(a0[5]), to_float(a0[6]), to_float(a0[7]));
                w[2] = to_f8_from_f32<is_e4m3>(to_float(a1[0]), to_float(a1[1]), to_float(a1[2]), to_float(a1[3]));
                w[3] = to_f8_from_f32<is_e4m3>(to_float(a1[4]), to_float(a1[5]), to_float(a1[6]), to_float(a1[7]));
                v = __builtin_bit_cast(uint8x16_t, w);
            }
        }
        return v;
    };
    uint8x16_t qf[QL ? 1 : MW][QL ? 1 : KC];
    if constexpr (QL) {
        for (int i = threadIdx.x; i < ROWS * (D / 16); i += S * WARP_SIZE) {
            const int row = i / (D / 16), col = (i % (D / 16)) * 16;
            *reinterpret_cast<uint8x16_t*>(q_lds + row * QS + col) = load_q16(row0 + row, col);
        }
        __syncthreads();
    } else {
        #pragma unroll
        for (int m = 0; m < MW; ++m)
            #pragma unroll
            for (int kc = 0; kc < KC; ++kc) qf[m][kc] = load_q16(row0 + m * 16 + r, 64 * kc + 16 * g);
    }
    auto q_frag = [&](int m, int kc) {
        if constexpr (QL) return *reinterpret_cast<const uint8x16_t*>(q_lds + (m * 16 + r) * QS + 64 * kc + 16 * g);
        else return qf[m][kc];
    };
    // Causal limit per row: token index must be <= limit.
    int limit[MW];
    #pragma unroll
    for (int m = 0; m < MW; ++m) {
        const int gr = MIN_T(row0 + m * 16 + r, R - 1);
        limit[m] = valid - mtp + gr / hpk;
    }

    float row_max[MW], row_sum[MW];
    float4_t acc[MW][D / 16];
    #pragma unroll
    for (int m = 0; m < MW; ++m) {
        row_max[m] = -FLT_MAX;
        row_sum[m] = 0.0f;
        #pragma unroll
        for (int i = 0; i < D / 16; ++i) acc[m][i] = {0.0f, 0.0f, 0.0f, 0.0f};
    }
    uint8_t* stage = reinterpret_cast<uint8_t*>(shared_mem) + warp * STAGE * V_TILE_BYTES;

    // Peel the known-zero initial recurrence at compile time. The steady
    // loop retains its original rescaling without a per-chunk first test.
    auto process_chunk = [&]<bool INITIAL>() {
        const int next = c + S;
        const int next_phys = next < c_end ? table[next >> 1] : 0;
        const int base_tok = c * CHUNK;
        // ---- S = Q K^T over the 32-token chunk.
        float4_t s[MW][2];
        #pragma unroll
        for (int m = 0; m < MW; ++m) { s[m][0] = {0.f, 0.f, 0.f, 0.f}; s[m][1] = {0.f, 0.f, 0.f, 0.f}; }
        #pragma unroll
        for (int kc = 0; kc < KC; ++kc) {
            #pragma unroll
            for (int m = 0; m < MW; ++m) {
                const uint8x16_t qcur = q_frag(m, kc);
                const intx2* qv = reinterpret_cast<const intx2*>(&qcur);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const intx2* kv = reinterpret_cast<const intx2*>(&kf[i][kc]);
                    builtin_amdgcn_mmac_fp8<is_e4m3>(qv[0], kv[0], s[m][i]);
                    builtin_amdgcn_mmac_fp8<is_e4m3>(qv[1], kv[1], s[m][i]);
                }
            }
        }
        if (next < c_end) issue_k(next, next_phys);

        // ---- Causal / tail mask: only chunks reaching the last mtp tokens.
        if (base_tok + CHUNK - 1 > valid - mtp) {
            #pragma unroll
            for (int m = 0; m < MW; ++m)
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (base_tok + 16 * i + 4 * g + j > limit[m]) s[m][i][j] = -INFINITY;
        }

        // ---- Online softmax.
        intx2 p[MW];
        #pragma unroll
        for (int m = 0; m < MW; ++m) {
            float mx = MAX_T(MAX_T(MAX_T(s[m][0][0], s[m][0][1]), MAX_T(s[m][0][2], s[m][0][3])),
                             MAX_T(MAX_T(s[m][1][0], s[m][1][1]), MAX_T(s[m][1][2], s[m][1][3])));
            mx = MAX_T(mx, __shfl_xor_tmp(mx, 32));
            mx = MAX_T(mx, __shfl_swap16(mx));
            const float new_max = MAX_T(row_max[m], mx);
            float alpha = 1.0f;
            if constexpr (!INITIAL)
                alpha = __builtin_amdgcn_exp2f((row_max[m] - new_max) * scale_log2);
            const float base = new_max * scale_log2;
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s[m][i][j] = __builtin_amdgcn_exp2f(s[m][i][j] * scale_log2 - base);
                    sum += s[m][i][j];
                }
            sum += __shfl_xor_tmp(sum, 32);
            sum += __shfl_swap16(sum);
            if constexpr (INITIAL) {
                row_sum[m] = sum;
            } else {
                row_sum[m] = row_sum[m] * alpha + sum;
                #pragma unroll
                for (int i = 0; i < D / 16; ++i) acc[m][i] *= alpha;
            }
            row_max[m] = new_max;
            p[m][0] = to_f8_from_f32<is_e4m3>(s[m][0][0], s[m][0][1], s[m][0][2], s[m][0][3]);
            p[m][1] = to_f8_from_f32<is_e4m3>(s[m][1][0], s[m][1][1], s[m][1][2], s[m][1][3]);
        }

        // ---- V: zero tokens past the sequence end, stage, transpose-read, MMAC.
        if (base_tok + CHUNK > valid) {
            #pragma unroll
            for (int t = 0; t < KC; ++t)
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                    if (base_tok + 16 * h + v_row >= valid) vf[t][h] = uint8x16_t{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        }
        #pragma unroll
        for (int t0 = 0; t0 < KC; t0 += STAGE) {
            #pragma unroll
            for (int t = t0; t < t0 + STAGE && t < KC; ++t) {
                uint8_t* slot = stage + (t - t0) * V_TILE_BYTES;
                *reinterpret_cast<uint8x16_t*>(slot + v_lds) = vf[t][0];
                *reinterpret_cast<uint8x16_t*>(slot + 1024 + v_lds) = vf[t][1];
            }
            asm volatile("" ::: "memory");
            if (t0 + STAGE >= KC && next < c_end) issue_v(next, next_phys);
            intx4 frag[STAGE][2];
            #pragma unroll
            for (int t = t0; t < t0 + STAGE && t < KC; ++t) {
                int8_t* slot = reinterpret_cast<int8_t*>(stage + (t - t0) * V_TILE_BYTES);
                frag[t - t0][0] = __builtin_hcu_ds_read_matrix_format_u8(slot, 0, 2, 2, 1);
                frag[t - t0][1] = __builtin_hcu_ds_read_matrix_format_u8(slot + 32, 0, 2, 2, 1);
            }
            asm volatile("" ::: "memory");
            #pragma unroll
            for (int t = t0; t < t0 + STAGE && t < KC; ++t)
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const intx2* fv = reinterpret_cast<const intx2*>(&frag[t - t0][half]);
                    #pragma unroll
                    for (int m = 0; m < MW; ++m) {
                        builtin_amdgcn_mmac_fp8<is_e4m3>(p[m], fv[0], acc[m][t * 4 + half * 2 + 0]);
                        builtin_amdgcn_mmac_fp8<is_e4m3>(p[m], fv[1], acc[m][t * 4 + half * 2 + 1]);
                    }
                }
        }
    };
    if (c < c_end) {
        process_chunk.template operator()<true>();
        c += S;
    }
    for (; c < c_end; c += S)
        process_chunk.template operator()<false>();

    // ---- Merge the S waves of this CTA (same rows, disjoint chunks).
    __syncthreads();
    float* ms_max = reinterpret_cast<float*>(shared_mem);
    float* ms_sum = ms_max + S * ROWS;
    // Accumulators and max/sum stay FP32. Only normalized inter-wave
    // communication rounds to BF16; this deliberately changes rounding order.
    // The precision contract is validated without relaxing atol/rtol.
    scalar_t* red = reinterpret_cast<scalar_t*>(ms_sum + S * ROWS + 16);
    if (g == 0) {
        #pragma unroll
        for (int m = 0; m < MW; ++m) {
            ms_max[warp * ROWS + m * 16 + r] = row_max[m];
            ms_sum[warp * ROWS + m * 16 + r] = row_sum[m];
        }
    }
    __syncthreads();
    float fin_max[MW], fin_sum[MW];
    #pragma unroll
    for (int m = 0; m < MW; ++m) {
        float M = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < S; ++w) M = MAX_T(M, ms_max[w * ROWS + m * 16 + r]);
        float L = 0.0f;
        #pragma unroll
        for (int w = 0; w < S; ++w)
            L += ms_sum[w * ROWS + m * 16 + r] * __builtin_amdgcn_exp2f((ms_max[w * ROWS + m * 16 + r] - M) * scale_log2);
        fin_max[m] = M;
        fin_sum[m] = L;
        const float f = __builtin_amdgcn_exp2f((row_max[m] - M) * scale_log2) / (L + 1e-6f);
        #pragma unroll
        for (int i = 0; i < D / 16; ++i) acc[m][i] *= f;
    }

    const bool final_out = nparts == 1;
    constexpr int RC = red_cols(S, D);
    constexpr int RS = RC + 4;
    const int tid = threadIdx.x;
    using sx4 = __attribute__((__vector_size__(4 * sizeof(scalar_t)))) scalar_t;
    using sx8 = __attribute__((__vector_size__(8 * sizeof(scalar_t)))) scalar_t;
    auto head_of = [&](int gr) { return (gr / hpk) * num_q_heads + kv_head * hpk + gr % hpk; };
    #pragma unroll
    for (int m = 0; m < MW; ++m) {
        #pragma unroll
        for (int blk = 0; blk < D / RC; ++blk) {
            __syncthreads();
            // acc tile (2*b32 + f) holds dims 32*b32 + 8j + 2g + f.
            #pragma unroll
            for (int b32 = 0; b32 < RC / 32; ++b32)
                #pragma unroll
                for (int f = 0; f < 2; ++f)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        red[(warp * 16 + r) * RS + 32 * b32 + 8 * j + 2 * g + f] =
                            from_float<scalar_t>(acc[m][(blk * (RC / 32) + b32) * 2 + f][j]);
            __syncthreads();
            for (int item = tid; item < 16 * RC / 8; item += S * WARP_SIZE) {
                const int rr = item / (RC / 8);
                const int d8 = (item % (RC / 8)) * 8;
                float sum8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int w = 0; w < S; ++w) {
                    // RS is a multiple of four BF16 values, so retain two
                    // aligned 64-bit LDS reads while doubling output width.
                    const sx4 lo = *reinterpret_cast<const sx4*>(red + (w * 16 + rr) * RS + d8);
                    const sx4 hi = *reinterpret_cast<const sx4*>(red + (w * 16 + rr) * RS + d8 + 4);
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        sum8[e] += to_float(lo[e]);
                        sum8[e + 4] += to_float(hi[e]);
                    }
                }
                const int gr = row0 + m * 16 + rr;
                if (gr < R) {
                    const int head_all = head_of(gr);
                    sx8 o;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) o[e] = from_float<scalar_t>(sum8[e]);
                    scalar_t* dst = final_out
                        ? out + (static_cast<int64_t>(b) * num_heads + head_all) * D
                        : out_tmp + out_tmp_offset + ((static_cast<int64_t>(b) * num_heads + head_all) * grid_parts + part) * D;
                    *reinterpret_cast<sx8*>(dst + blk * RC + d8) = o;
                }
            }
        }
    }
    if (final_out) return;
    if (warp == 0 && g == 0) {
        #pragma unroll
        for (int m = 0; m < MW; ++m) {
            const int gr = row0 + m * 16 + r;
            if (gr < R) {
                const int64_t off = (static_cast<int64_t>(b) * num_heads + head_of(gr)) * grid_parts + part;
                reinterpret_cast<float*>(out_tmp)[off] = fin_sum[m];
                reinterpret_cast<float*>(out_tmp + max_tmp_offset)[off] = fin_max[m] * scale_log2;
            }
        }
    }

    if constexpr (MW > 1 || !FUSE) return;
    // ---- Fused split-K combine: the last CTA of this (batch, head, row group) merges.
    __threadfence();
    __syncthreads();
    int* flag = reinterpret_cast<int*>(shared_mem);
    const int slot = (b * num_kv_heads + kv_head) * row_groups + rg;
    if (tid == 0) flag[0] = atomicAdd(counters + slot, 1);
    __syncthreads();
    if (flag[0] != nparts - 1) return;
    __threadfence();
    const int rows_here = MIN_T(ROWS, R - row0);
    float* wts = reinterpret_cast<float*>(shared_mem) + 16;     // [rows][nparts]
    // Partials written by other CTAs: read through L2 (glc), never a stale L1 line.
    float* sums = reinterpret_cast<float*>(out_tmp);
    float* maxs = reinterpret_cast<float*>(out_tmp + max_tmp_offset);
    auto ld_l2 = [](float* p) { return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); };
    for (int row = warp; row < rows_here; row += S) {
        const int64_t off = (static_cast<int64_t>(b) * num_heads + head_of(row0 + row)) * grid_parts;
        float M = -INFINITY;
        for (int i = lane; i < nparts; i += WARP_SIZE) M = MAX_T(M, ld_l2(maxs + off + i));
        for (int mask = 32; mask > 0; mask >>= 1) M = MAX_T(M, __shfl_xor(M, mask));
        float L = 0.0f;
        for (int i = lane; i < nparts; i += WARP_SIZE) {
            const float sv = ld_l2(sums + off + i);
            const float w = sv > 0.0f ? sv * __builtin_amdgcn_exp2f(ld_l2(maxs + off + i) - M) : 0.0f;
            wts[row * nparts + i] = w;
            L += w;
        }
        for (int mask = 32; mask > 0; mask >>= 1) L += __shfl_xor(L, mask);
        const float inv = __fdividef(1.0f, L + 1e-6f);
        for (int i = lane; i < nparts; i += WARP_SIZE) wts[row * nparts + i] *= inv;
    }
    __syncthreads();
    // Keep the buffer descriptor uniform across the entire CTA; only the byte
    // offset varies by lane. A per-row descriptor serializes vector loads.
    const auto partial_rsrc = make_rsrc(reinterpret_cast<const uint8_t*>(out_tmp + out_tmp_offset),
        (b + 1) * num_heads * grid_parts * D * sizeof(scalar_t));
    // Spread the merge across all waves even for a four-row query group.
    // Four-byte (D=128) or eight-byte (D=256) vectors give one row per wave.
    constexpr int OV = D == 128 ? 2 : 4;
    using sxv = __attribute__((__vector_size__(OV * sizeof(scalar_t)))) scalar_t;
    for (int item = tid; item < rows_here * (D / OV); item += S * WARP_SIZE) {
        const int row = item / (D / OV);
        const int col = (item % (D / OV)) * OV;
        const int head_all = head_of(row0 + row);
        const int partial_base = ((b * num_heads + head_all) * grid_parts * D + col) * sizeof(scalar_t);
        const float* w = wts + row * nparts;
        float accv[OV] = {};
        constexpr int ILP = 8;
        for (int i0 = 0; i0 < nparts; i0 += ILP) {
            sxv x[ILP];
            #pragma unroll
            for (int u = 0; u < ILP; ++u) {
                const int offset = partial_base + MIN_T(i0 + u, nparts - 1) * D * sizeof(scalar_t);
                if constexpr (OV == 2)
                    x[u] = __builtin_bit_cast(sxv, buffer_load32(partial_rsrc, offset, 0, 1));
                else
                    x[u] = __builtin_bit_cast(sxv, buffer_load64(partial_rsrc, offset, 0, 1));
            }
            #pragma unroll
            for (int u = 0; u < ILP; ++u) {
                const float wi = i0 + u < nparts ? w[i0 + u] : 0.0f;
                #pragma unroll
                for (int e = 0; e < OV; ++e) accv[e] += combine_to_float(x[u][e]) * wi;
            }
        }
        sxv o;
        #pragma unroll
        for (int e = 0; e < OV; ++e) o[e] = from_float<scalar_t>(accv[e]);
        *reinterpret_cast<sxv*>(out + (static_cast<int64_t>(b) * num_heads + head_all) * D + col) = o;
    }
    if (tid == 0) atomicExch(counters + slot, 0);
#endif
}



template <typename scalar_t, typename q_type, bool is_e4m3, int D, int MW, int S, int STAGE, bool FUSE = true>
__launch_bounds__(S * WARP_SIZE)
__global__ void pa_bhsd_fp8_compact(
    scalar_t* __restrict__ out, scalar_t* __restrict__ out_tmp,
    const q_type* __restrict__ q, const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache,
    const int* __restrict__ block_tables, const int* __restrict__ seq_lens,
    int num_q_heads, int num_kv_heads, int mtp, int row_groups, int max_num_blocks_per_seq,
    int q_stride, int k_block_stride, int v_block_stride, int grid_parts, int one_wave_parts, int min_chunks,
    int* __restrict__ counters)
{
    pa_bhsd_fp8_body<scalar_t, q_type, is_e4m3, D, MW, S, STAGE, FUSE, true>(out, out_tmp, q, k_cache, v_cache, block_tables, seq_lens,
        num_q_heads, num_kv_heads, mtp, row_groups, max_num_blocks_per_seq,
        q_stride, k_block_stride, v_block_stride, grid_parts, one_wave_parts, min_chunks, counters);
}

// Split-K merge for wide (32-row) CTAs, one CTA per output head.

} // namespace bhsd
} // namespace pa_gfx938

#endif // PAGED_ATTENTION_GFX938_BHSD_FP8_H
