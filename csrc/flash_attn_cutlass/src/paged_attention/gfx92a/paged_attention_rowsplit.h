// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#ifndef PAGED_ATTENTION_GFX92A_ROWSPLIT_H
#define PAGED_ATTENTION_GFX92A_ROWSPLIT_H

#include "paged_attention_pipeline.h"
#include "paged_attention_policy.h"
#include "../paged_attention_structs.h"

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx92a__)
namespace pa_gfx92a {
namespace rowsplit {
using namespace direct;
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
using u32x2 = uint32_t __attribute__((ext_vector_type(2)));

enum class Mode { D128High, D256High, D256Medium, D128Long, D256Long };

// The five old BHSD E5M2/E4M3 paths share the same register-resident QK/PV
// fragment order. Differences are explicit policies for Q staging, page
// prefetch, row groups and partition count, rather than copied kernels.
template <int D, int ROWS, Mode MODE>
struct Config {
    static constexpr int HEAD_SIZE = D;
    static constexpr int MAX_ROWS = ROWS;
    static constexpr bool HIGH128 = MODE == Mode::D128High;
    static constexpr bool HIGH256 = MODE == Mode::D256High;
    static constexpr bool MEDIUM256 = MODE == Mode::D256Medium;
    static constexpr int RG = HIGH128 || HIGH256 ? 4 : MEDIUM256 ? 2 : 1;
    static constexpr int S = 4 / RG;
    static constexpr int CHUNK = HIGH128 ? 64 : MODE == Mode::D256Long ? 16 : 32;
    static constexpr int NT = CHUNK / 16;
    static constexpr int HALF_BYTES = CHUNK * D;
    static constexpr int CHUNK_BYTES = 2 * HALF_BYTES;
    static constexpr int STAGE_BYTES = S * CHUNK_BYTES;
    static constexpr int STAGES = 2;
    static constexpr int RING_BYTES = STAGES * STAGE_BYTES;
    static constexpr int LOADS_PER_WARP = STAGE_BYTES / 2048 / 4;
    static constexpr int ACC_FLOATS = D / 4;
    static constexpr int XCH_FLOATS = ACC_FLOATS + 4;
    static constexpr int CTAS_PER_CU = HIGH128 || HIGH256 ? 2 : 1;
    static constexpr bool MATRIX_Q = HIGH128 || MEDIUM256;
    static constexpr bool STAGED_Q = HIGH256;
    static_assert(D == 128 || D == 256, "rowsplit supports D128/D256");
    static_assert(ROWS <= 16 * RG && ROWS > 0, "rowsplit row groups");
    static_assert((D == 128) == (HIGH128 || MODE == Mode::D128Long), "mode/head mismatch");
    static_assert(RING_BYTES <= 65536, "rowsplit ring fits LDS");
    static_assert(!MATRIX_Q || ROWS * D * 2 <= STAGE_BYTES, "Q fits final stage");
    static_assert(RG * (S - 1) * WARP_SIZE * XCH_FLOATS * 4 <= RING_BYTES, "merge exchange fits LDS");

    // Main and combine must call this exact function with actual KV length.
    __host__ __device__ static int num_partitions(int length, int budget) {
        const int chunks = DIVIDE_ROUND_UP(length, CHUNK);
        int cap = MAX_T(1, budget);
        if constexpr (HIGH128) {
            if (chunks >= 128 && chunks < 512) cap = MAX_T(1, budget / 2);
        } else if constexpr (HIGH256) {
            if (chunks < 768) cap = MAX_T(1, budget / 2);
        }
        constexpr int MIN_CHUNKS = HIGH256 ? 2 : S;
        return MAX_T(1, MIN_T(cap, chunks / MIN_CHUNKS));
    }
    __host__ static int partition_budget(int num_cus, int batch, int kv_heads) {
        return MAX_T(1, CTAS_PER_CU * num_cus / MAX_T(1, batch * kv_heads));
    }
    // Caller also checks layout=BHSD, query/output=BF16, KV=E5M2/E4M3 and Dq=Dv.
    // Keep unsupported features in the already verified direct fallback.
    __host__ static bool eligible(const Paged_attention_kernel_params &p) {
        const int rows = p.num_heads / p.num_kv_heads;
        const int hpk = rows / p.mtp;
        return p.alibi_slopes == nullptr && p.s_aux_ptr == nullptr && rows > 0 && rows <= ROWS &&
            (!MATRIX_Q || ((hpk * D * 2) % 2048 == 0)) &&
            p.q_stride >= p.mtp * (p.num_heads / p.mtp) * D;
    }
};

// A dedicated rowsplit launch uses its own scheduling budget. The physical
// stride is kept separate so the same body can also share a launch with the
// ordinary direct path for batches containing both short and long sequences.
template <typename C>
struct DedicatedPolicy {
    __host__ __device__ __forceinline__ static int num_partitions_length(
        int length, int physical_budget, int rowsplit_budget = 0) {
        return C::num_partitions(length, rowsplit_budget > 0 ? rowsplit_budget : physical_budget);
    }
};

template <typename Direct, typename C>
struct LongPolicy : Direct {
    static constexpr int MIN_TOKENS = C::HEAD_SIZE == 256 ? 24576 : 65536;
    __host__ __device__ __forceinline__ static bool use_rowsplit(int length) {
        return length >= MIN_TOKENS;
    }
    __host__ __device__ __forceinline__ static int long_budget(int direct_budget) {
        // Preserve the old long-exit budget, including integer rounding.
        return C::HEAD_SIZE == 256 ? MAX_T(1, (2 * direct_budget) / 3) : direct_budget;
    }
    __host__ __device__ __forceinline__ static int num_partitions_length(
        int length, int physical_budget, int rowsplit_budget = 0) {
        return use_rowsplit(length)
            ? C::num_partitions(length, rowsplit_budget)
            : Direct::num_partitions_length(length, physical_budget);
    }
};

// The measured gfx92a 2KB matrix-load permutation. Source offsets must be
// 16-byte aligned; a whole BHSD token chunk is contiguous.
__device__ __forceinline__ int lds_offset(int o) {
    const int r = (o >> 6) & 31;
    return (o & ~2047) + ((r ^ ((r >> 3) & 1)) << 6) + ((((o >> 4) & 3) ^ ((r >> 1) & 3)) << 4);
}
__device__ __forceinline__ void issue_2kb(const uint8_t *src, int lds_address) {
    const uint64_t a = reinterpret_cast<uint64_t>(src) & 0x0000ffffffffffffULL;
    u32x4 r;
    r[0] = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a));
    r[1] = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(a >> 32));
    r[2] = 64;
    r[3] = 0;
    const int dst = __builtin_amdgcn_readfirstlane(lds_address);
    asm volatile("s_nop 4\n\tmatrix_load_64x32_b8 %0, %1, moffset:0 t lds" :: "s"(r), "s"(dst) : "memory");
}
template <typename T>
__device__ __forceinline__ T lds_load(uint32_t address) {
    return *reinterpret_cast<const __attribute__((address_space(3))) T *>(address);
}

#define PA_GFX92A_RS_ROWSPLIT_LDS_BASES(RING) \
{                                                                         \
    const uint32_t ring = RING;                                           \
    _Pragma("unroll")                                                     \
    for (int h = 0; h < HEAD_SIZE / 64; ++h) {                            \
        k_base[h] = ring + lds_offset(n * HEAD_SIZE + h * 64 + g * 16);   \
        asm volatile("" : "+v"(k_base[h]));                               \
    }                                                                     \
    _Pragma("unroll")                                                     \
    for (int jj = 0; jj < 4; ++jj) {                                      \
        const int o = (g + 4 * jj) * HEAD_SIZE + n * (HEAD_SIZE / 16);    \
        v_base[jj] = ring + HALF_BYTES + lds_offset(o & ~15) + (o & 15);  \
        asm volatile("" : "+v"(v_base[jj]));                              \
    }                                                                     \
}

// The row-split kernel handles the NT_ 16-token tiles of one chunk (16 rows for
// this warp, with the Q fragment QREG in registers; element e of tile t maps to
// token token_base + 16t + g + 4e): QK, the tail (V of tokens past the effective
// length may hold arbitrary bytes, so it is zeroed to avoid 0 * NaN) and the
// causal mask (MTP_), online softmax (FIRST on the first round) and PV. At the end
// k_base/v_base switch to the other stage of the two-stage ring.
// A macro rather than a function: expanded it matches the code that used to live
// in each kernel, whereas a function changes register allocation. It uses
// token_base, k_base and
// v_base、stage_step、x8_t/x4_t/is_fp16、valid_seqlen_kv、mtp、row、rows_all、q_heads_per_kv_head、g、scale_log2、
// scores_max/scores_sum/acc_o
#define PA_GFX92A_RS_ROWSPLIT_CHUNK(NT_, MTP_, QREG, FIRST) \
{                                                                                                                        \
    float4_t s_reg[1][NT_];                                                                                              \
    _Pragma("unroll")                                                                                                    \
    for (int t = 0; t < NT_; ++t) s_reg[0][t] = {0.0f, 0.0f, 0.0f, 0.0f};                                                \
    _Pragma("unroll")                                                                                                    \
    for (int h = 0; h < HEAD_SIZE / 64; ++h) {                                                                           \
        u32x4 k_raw[NT_];                                                                                                \
        _Pragma("unroll")                                                                                                \
        for (int t = 0; t < NT_; ++t) {                                                                                  \
            k_raw[t] = lds_load<u32x4>(k_base[h] + (16 * t * HEAD_SIZE));                                                \
        }                                                                                                                \
        if constexpr (q_e4m3) {                                                                                         \
            _Pragma("unroll")                                                                                           \
            for (int k = 0; k < 2; ++k) {                                                                               \
                _Pragma("unroll")                                                                                       \
                for (int part = 0; part < 2; ++part) {                                                                  \
                    const intx2 q_part = {static_cast<int>(QREG[h][k][2 * part]), static_cast<int>(QREG[h][k][2 * part + 1])}; \
                    _Pragma("unroll")                                                                                   \
                    for (int t = 0; t < NT_; ++t) {                                                                     \
                        const intx2 k8 = {static_cast<int>(k_raw[t][2 * k]), static_cast<int>(k_raw[t][2 * k + 1])};    \
                        builtin_amdgcn_mmac_fp8<true>(q_part, k8, s_reg[0][t]);                                         \
                    }                                                                                                   \
                }                                                                                                       \
            }                                                                                                           \
        } else {                                                                                                        \
        _Pragma("unroll")                                                                                                \
        for (int sub = 0; sub < 4; ++sub) {                                                                              \
            const x8_t q8 = __builtin_bit_cast(x8_t, QREG[h][sub / 2]);                                                  \
            const x4_t q_v4 = (sub % 2 == 0) ? __builtin_shufflevector(q8, q8, 0, 1, 2, 3)                               \
                                             : __builtin_shufflevector(q8, q8, 4, 5, 6, 7);                              \
            _Pragma("unroll")                                                                                            \
            for (int t = 0; t < NT_; ++t) {                                                                              \
                if constexpr (E4M3)                                                                                    \
                    builtin_amdgcn_mmac<x4_t, is_fp16>(q_v4, e4m3::decode_e4m3x4_b16<x4_t, is_fp16>(k_raw[t][sub]), s_reg[0][t]); \
                else                                                                                                    \
                    builtin_amdgcn_mmac<x4_t, is_fp16>(q_v4, decode_e5m2x4_b16<x4_t, is_fp16>(k_raw[t][sub]), s_reg[0][t]); \
            }                                                                                                            \
        }                                                                                                                \
        }                                                                                                                \
    }                                                                                                                    \
    const bool tail = token_base + 16 * NT_ > valid_seqlen_kv;                                                           \
    if (tail || (MTP_ && token_base + 16 * NT_ - 1 + mtp > valid_seqlen_kv)) {                                           \
        const int causal_offset = mtp - row / q_heads_per_kv_head;                                                       \
        _Pragma("unroll")                                                                                                \
        for (int t = 0; t < NT_; ++t) {                                                                                  \
            _Pragma("unroll")                                                                                            \
            for (int e = 0; e < 4; ++e) {                                                                                \
                const int token = token_base + 16 * t + g + 4 * e;                                                       \
                if (token >= valid_seqlen_kv ||                                                                          \
                    (MTP_ && row < rows_all && token + causal_offset > valid_seqlen_kv)) {                               \
                    (s_reg[0][t])[e] = -INFINITY;                                                                        \
                }                                                                                                        \
            }                                                                                                            \
        }                                                                                                                \
    }                                                                                                                    \
    if constexpr (E4M3)                                                                                                 \
        e4m3::direct_softmax<1, HEAD_SIZE, NT_, true, STABLE_SCORES>(s_reg, scores_max, scores_sum, acc_o, scale_log2, FIRST);           \
    else                                                                                                                \
        direct_softmax<1, HEAD_SIZE, NT_, true, STABLE_SCORES>(s_reg, scores_max, scores_sum, acc_o, scale_log2, FIRST);                \
    _Pragma("unroll")                                                                                                    \
    for (int t = 0; t < NT_; ++t) {                                                                                      \
        const half4_v p_reg[1] = {{(_Float16)(s_reg[0][t])[0], (_Float16)(s_reg[0][t])[1],                               \
                                   (_Float16)(s_reg[0][t])[2], (_Float16)(s_reg[0][t])[3]}};                             \
        uint32_t v_raw[4][HEAD_SIZE / 64];                                                                               \
        _Pragma("unroll")                                                                                                \
        for (int j = 0; j < 4; ++j) {                                                                                    \
            const uint32_t src = v_base[j] + (16 * t * HEAD_SIZE);                                                       \
            if constexpr (HEAD_SIZE == 256) {                                                                            \
                const u32x4 value = lds_load<u32x4>(src);                                                                \
                _Pragma("unroll")                                                                                        \
                for (int w = 0; w < 4; ++w) v_raw[j][w] = value[w];                                                      \
            } else {                                                                                                     \
                using u32x2 = uint32_t __attribute__((ext_vector_type(2)));                                              \
                const u32x2 value = lds_load<u32x2>(src);                                                                \
                v_raw[j][0] = value[0];                                                                                  \
                v_raw[j][1] = value[1];                                                                                  \
            }                                                                                                            \
        }                                                                                                                \
        if (tail) {                                                                                                      \
            _Pragma("unroll")                                                                                            \
            for (int j = 0; j < 4; ++j) {                                                                                \
                if (token_base + 16 * t + g + 4 * j >= valid_seqlen_kv) {                                                \
                    _Pragma("unroll")                                                                                    \
                    for (int w = 0; w < HEAD_SIZE / 64; ++w) v_raw[j][w] = 0;                                            \
                }                                                                                                        \
            }                                                                                                            \
        }                                                                                                                \
        if constexpr (E4M3) e4m3::pv_fp8_tile_f16<1, HEAD_SIZE>(v_raw, p_reg, acc_o);                                    \
        else pv_fp8_tile_f16<1, HEAD_SIZE>(v_raw, p_reg, acc_o);                                                         \
    }                                                                                                                    \
    _Pragma("unroll")                                                                                                    \
    for (int h = 0; h < HEAD_SIZE / 64; ++h) k_base[h] += stage_step;                                                    \
    _Pragma("unroll")                                                                                                    \
    for (int jj = 0; jj < 4; ++jj) v_base[jj] += stage_step;                                                             \
    stage_step = -stage_step;                                                                                            \
}

// The row-split kernel writes out this lane's row (row index row; each lane holds
// channels CH * (g + 4e) + q for q = 0..CH-1, normalized by INV). There is only one

// reduction (REDUCE is an LDS scratch of 8 uint32; BARRIER_FIRST: the scratch may
// overlap the Q area, so wait until every warp has read Q). q_bf16 becomes true
// when the dynamic range is too wide or Inf/NaN is present, keeping BF16 QK; the
// rule is the same as in commit_q_stage_fp16. The three macros below match the
// code that used to live in each kernel
#define PA_GFX92A_RS_Q_RANGE_REDUCE(BARRIER_FIRST, REDUCE) \
{                                                                                                         \
    _Pragma("unroll")                                                                                     \
    for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) {                                                 \
        max_bits = MAX_T(max_bits, static_cast<uint32_t>(__shfl_xor(static_cast<int>(max_bits), mask)));  \
        min_bits = MIN_T(min_bits, static_cast<uint32_t>(__shfl_xor(static_cast<int>(min_bits), mask)));  \
    }                                                                                                     \
    if (BARRIER_FIRST) lds_barrier();                                                                     \
    uint32_t *q_reduce = reinterpret_cast<uint32_t *>(REDUCE);                                            \
    if (lane_id == 0) {                                                                                   \
        q_reduce[warp_id] = max_bits;                                                                     \
        q_reduce[4 + warp_id] = min_bits;                                                                 \
    }                                                                                                     \
    lds_barrier();                                                                                        \
    _Pragma("unroll")                                                                                     \
    for (int w = 0; w < 4; ++w) {                                                                         \
        max_bits = MAX_T(max_bits, q_reduce[w]);                                                          \
        min_bits = MIN_T(min_bits, q_reduce[4 + w]);                                                      \
    }                                                                                                     \
    q_bf16 = max_bits != 0 && ((max_bits >> 7) == 255 || (max_bits >> 7) - (min_bits >> 7) > 31);         \
}
// Power-of-two scaling: put max|Q| in [2^14, 2^15), leaving an all-zero Q
// unscaled. q_mul is applied to Q and q_scale is its reciprocal, the correction
// factor for the softmax scale.
#define PA_GFX92A_RS_Q_FP16_SCALE() \
const int exponent = static_cast<int>(max_bits >> 7);                                     \
const int shift = max_bits == 0 ? 0 : MIN_T(MAX_T(exponent - 127 - 14, -126), 113);       \
const float q_mul = __builtin_bit_cast(float, static_cast<uint32_t>(127 - shift) << 23);  \
q_scale = __builtin_bit_cast(float, static_cast<uint32_t>(127 + shift) << 23);
// Multiply the in-register BF16 Q fragment QREG[HEAD_SIZE / 64][2] (u32x4) by
// q_mul and convert it to FP16.
#define PA_GFX92A_RS_Q_REG_TO_FP16(QREG) \
_Pragma("unroll")                                                                                           \
for (int h = 0; h < HEAD_SIZE / 64; ++h) {                                                                  \
    _Pragma("unroll")                                                                                       \
    for (int k = 0; k < 2; ++k) {                                                                           \
        _Pragma("unroll")                                                                                   \
        for (int w = 0; w < 4; ++w) {                                                                       \
            const uint32_t v = QREG[h][k][w];                                                               \
            const _Float16 lo = static_cast<_Float16>(__builtin_bit_cast(float, v << 16) * q_mul);          \
            const _Float16 hi = static_cast<_Float16>(__builtin_bit_cast(float, v & 0xffff0000u) * q_mul);  \
            QREG[h][k][w] = static_cast<uint32_t>(__builtin_bit_cast(uint16_t, lo)) |                       \
                            (static_cast<uint32_t>(__builtin_bit_cast(uint16_t, hi)) << 16);                \
        }                                                                                                   \
    }                                                                                                       \
}

// Main body only. It writes ordinary normalized BF16 partition outputs,
// FP32 sums and log2-scaled maxima. The argument is the effective scheduling
// budget; p.balanced_seq_len_tile alone defines the physical partial stride.
// No cooperative counters or external assembly jump targets are required.
template <typename C, int KV_DTYPE = PA_DTYPE_E5M2>
__device__ __forceinline__ void body(Paged_attention_kernel_params p, int budget) {
    static_assert(KV_DTYPE == PA_DTYPE_E5M2 || KV_DTYPE == PA_DTYPE_E4M3, "rowsplit KV format");
    constexpr bool E4M3 = KV_DTYPE == PA_DTYPE_E4M3;
    constexpr bool STABLE_SCORES = E4M3;
    using scalar_t = uint16_t;
    using scalarx4_t = uint16_t __attribute__((vector_size(8)));
    using scalarx8_t = uint16_t __attribute__((vector_size(16)));
    constexpr int HEAD_SIZE = C::HEAD_SIZE, RG = C::RG, S = C::S, CHUNK = C::CHUNK, NT = C::NT;
    constexpr int HALF_BYTES = C::HALF_BYTES, CHUNK_BYTES = C::CHUNK_BYTES;
    constexpr int STAGE_BYTES = C::STAGE_BYTES, STAGES = C::STAGES, CH = HEAD_SIZE / 16;
    extern __shared__ char shared_mem[];
    const int kv_head_idx = blockIdx.x, partition_idx = blockIdx.y, batch_idx = blockIdx.z;
    const int num_heads = p.num_heads, num_kv_heads = p.num_kv_heads, mtp = p.mtp;
    const int valid_seqlen_kv = __builtin_amdgcn_readfirstlane(p.seq_lens[batch_idx]);
    const int num_partitions = C::num_partitions(valid_seqlen_kv, budget);
    if (partition_idx >= num_partitions) return;
    const int warp_id = __builtin_amdgcn_readfirstlane(threadIdx.x / WARP_SIZE);
    const int lane_id = threadIdx.x % WARP_SIZE, n = lane_id & 15, g = lane_id >> 4;
    const int rg = warp_id % RG, stream = warp_id / RG;
    const int rows_all = num_heads / num_kv_heads;
    const int q_heads_per_kv_head = rows_all / mtp;
    const int row = rg * 16 + n;
    const bool warp_active = rg * 16 < rows_all;
    const auto *q = static_cast<const scalar_t *>(p.q);
    const float scale_softmax_log2 = p.scale * (p.q_scale ? *p.q_scale : 1.0f)
        * (p.k_scale ? *p.k_scale : 1.0f) * M_LOG2E;
    const float value_scale = p.v_scale ? *p.v_scale : 1.0f;
    const int chunks = DIVIDE_ROUND_UP(valid_seqlen_kv, CHUNK);
    const int my_chunks = partition_idx < chunks ? DIVIDE_ROUND_UP(chunks - partition_idx, num_partitions) : 0;
    const int my_iters = DIVIDE_ROUND_UP(my_chunks, S);
    const int *block_table = p.block_tables + batch_idx * p.max_num_blocks_per_seq;
    const uint8_t *k_head = static_cast<const uint8_t *>(p.k_cache) + kv_head_idx * (64 * HEAD_SIZE);
    const uint8_t *v_head = static_cast<const uint8_t *>(p.v_cache) + kv_head_idx * (64 * HEAD_SIZE);
    const int ring_address = static_cast<int>(reinterpret_cast<size_t>(shared_mem));
    auto issue_iter = [&](int it) {
        const int stage = ring_address + (it % STAGES) * STAGE_BYTES;
        if constexpr (C::STAGED_Q) {
            // Original D256 high-row stream: each warp issues K and V,
            // keeping their two 2KB loads adjacent and prefetching both stages.
            const int c = partition_idx + it * num_partitions;
            const int64_t physical = static_cast<int64_t>(block_table[c >> 1]);
            const int within = (c & 1) * HALF_BYTES + warp_id * 2048;
            issue_2kb(k_head + physical * p.k_block_stride + within, stage + warp_id * 2048);
            issue_2kb(v_head + physical * p.v_block_stride + within, stage + warp_id * 2048 + HALF_BYTES);
        } else {
#pragma unroll
            for (int k = 0; k < C::LOADS_PER_WARP; ++k) {
                const int part = (warp_id * C::LOADS_PER_WARP + k) * 2048;
                const int s = part / CHUNK_BYTES, within = part % CHUNK_BYTES;
                const int j = S * it + s;
                if (j < my_chunks) {
                    constexpr int CHUNKS_PER_PAGE = 64 / CHUNK;
                    const int c = partition_idx + j * num_partitions;
                    const int64_t physical = static_cast<int64_t>(block_table[c / CHUNKS_PER_PAGE]);
                    const int half = (c % CHUNKS_PER_PAGE) * HALF_BYTES;
                    if (within < HALF_BYTES)
                        issue_2kb(k_head + physical * p.k_block_stride + half + within, stage + part);
                    else
                        issue_2kb(v_head + physical * p.v_block_stride + half + within - HALF_BYTES, stage + part);
                }
            }
        }
    };
    u32x4 q_reg[HEAD_SIZE / 64][2];
    bool q_bf16 = true;
    float q_scale = 1.0f;
    if constexpr (C::STAGED_Q) {
        // Preserve old D256-high QStage -> power-of-two FP16 or E4M3 hi/lo conversion
        // before any KV issue; Q and the 32KB ring deliberately overlap.
        QStage<scalarx8_t, HEAD_SIZE, 256, C::MAX_ROWS> stage;
        issue_q_stage<scalarx8_t, scalar_t, HEAD_SIZE, 256, C::MAX_ROWS>(
            stage, q, num_heads, num_kv_heads, mtp, kv_head_idx, batch_idx, p.q_stride, 0, rows_all);
        float recovery;
        if constexpr (E4M3)
            recovery = e4m3::commit_q_stage_e4m3x2<scalarx8_t, scalar_t, HEAD_SIZE, 256, C::MAX_ROWS, 0, true>(
                stage, reinterpret_cast<uint8_t *>(shared_mem), rows_all, reinterpret_cast<uint32_t *>(shared_mem));
        else
            recovery = commit_q_stage_fp16<scalarx8_t, scalar_t, HEAD_SIZE, 256, C::MAX_ROWS, 0, true>(
                stage, reinterpret_cast<_Float16 *>(shared_mem), rows_all, reinterpret_cast<uint32_t *>(shared_mem));
        q_bf16 = recovery < 0.0f;
        q_scale = fabsf(recovery);
#pragma unroll
        for (int h = 0; h < HEAD_SIZE / 64; ++h) {
#pragma unroll
            for (int k = 0; k < 2; ++k)
                q_reg[h][k] = row < rows_all
                    ? *reinterpret_cast<const u32x4 *>(shared_mem + (row * HEAD_SIZE + h * 64 + g * 16 + k * 8) * 2)
                    : u32x4{0, 0, 0, 0};
        }
        lds_barrier();
#pragma unroll
        for (int it = 0; it < STAGES; ++it) if (it < my_iters) issue_iter(it);
    } else {
        if constexpr (C::MATRIX_Q) {
            // Original aligned Q matrix load shares the first KV issue wait.
            const int q_token_bytes = q_heads_per_kv_head * HEAD_SIZE * 2;
            const int loads_per_token = q_token_bytes / 2048;
            const int q_loads = mtp * loads_per_token;
            const int q_heads = num_heads / mtp;
            const uint8_t *q_base = reinterpret_cast<const uint8_t *>(q + static_cast<int64_t>(batch_idx) * p.q_stride
                + q_heads_per_kv_head * kv_head_idx * HEAD_SIZE);
            for (int k = warp_id; k < q_loads; k += 4) {
                const int t = k / loads_per_token, within = (k % loads_per_token) * 2048;
                issue_2kb(q_base + static_cast<int64_t>(t) * q_heads * HEAD_SIZE * 2 + within,
                    ring_address + STAGE_BYTES + k * 2048);
            }
            if (my_iters > 0) issue_iter(0);
            asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier" ::: "memory");
            const char *q_lds = shared_mem + STAGE_BYTES;
#pragma unroll
            for (int h = 0; h < HEAD_SIZE / 64; ++h) {
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int o = (row / q_heads_per_kv_head) * q_token_bytes
                        + (row % q_heads_per_kv_head) * HEAD_SIZE * 2 + (h * 64 + g * 16 + k * 8) * 2;
                    q_reg[h][k] = row < rows_all ? *reinterpret_cast<const u32x4 *>(q_lds + lds_offset(o))
                                               : u32x4{0, 0, 0, 0};
                }
            }
        } else {
            // Original small-row long-sequence Q is loaded straight to VGPRs.
            const int q_heads = num_heads / mtp, r = MIN_T(row, rows_all - 1);
            const scalar_t *q_row = q + static_cast<int64_t>(batch_idx) * p.q_stride
                + static_cast<int64_t>(r / q_heads_per_kv_head) * q_heads * HEAD_SIZE
                + (q_heads_per_kv_head * kv_head_idx + r % q_heads_per_kv_head) * HEAD_SIZE;
#pragma unroll
            for (int h = 0; h < HEAD_SIZE / 64; ++h) {
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const u32x4 v = *reinterpret_cast<const u32x4 *>(q_row + h * 64 + g * 16 + k * 8);
                    q_reg[h][k] = row < rows_all ? v : u32x4{0, 0, 0, 0};
                }
            }
            if (my_iters > 0) issue_iter(0);
            asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier" ::: "memory");
        }
        if (my_iters > 1) {
            uint32_t max_bits = 0, min_bits = 0x7fffu;
#pragma unroll
            for (int h = 0; h < HEAD_SIZE / 64; ++h) {
#pragma unroll
                for (int k = 0; k < 2; ++k) {
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const uint32_t bits = (q_reg[h][k][w] >> (16 * e)) & 0x7fffu;
                            max_bits = MAX_T(max_bits, bits);
                            if (bits != 0) min_bits = MIN_T(min_bits, bits);
                        }
                    }
                }
            }
            PA_GFX92A_RS_Q_RANGE_REDUCE(C::HIGH128, shared_mem + C::RING_BYTES - 64);
            if (!q_bf16) {
                if constexpr (E4M3) {
                    // The original E4M3 path stores hi[8],lo[8] in the same
                    // 16 bytes as eight BF16 values. A wide range keeps BF16.
                    const int exponent = static_cast<int>(max_bits >> 7);
                    const int shift = max_bits == 0 ? 0 : MIN_T(MAX_T(exponent - 127 - 7, -126), 120);
                    const float q_mul = __builtin_bit_cast(float, static_cast<uint32_t>(127 - shift) << 23);
                    q_scale = __builtin_bit_cast(float, static_cast<uint32_t>(127 + shift) << 23);
#pragma unroll
                    for (int h = 0; h < HEAD_SIZE / 64; ++h) {
#pragma unroll
                        for (int k = 0; k < 2; ++k)
                            q_reg[h][k] = e4m3::bf16x8_to_e4m3_hi_lo(q_reg[h][k], q_mul);
                    }
                } else {
                PA_GFX92A_RS_Q_FP16_SCALE();
                PA_GFX92A_RS_Q_REG_TO_FP16(q_reg);
                }
            }
        }
    }
    const float scale_log2 = scale_softmax_log2 * q_scale;
    float scores_max[1], scores_sum[1];
    float4_t acc_o[1][HEAD_SIZE / 16];
    attention_initialize<1, HEAD_SIZE>(scores_max, scores_sum, acc_o);
    auto run_chunks = [&](auto query_scalar) {
        using qs_t = decltype(query_scalar);
        constexpr bool is_fp16 = std::is_same<qs_t, _Float16>::value;
        constexpr bool q_e4m3 = E4M3 && std::is_same<qs_t, uint8_t>::value;
        using x8_t = qs_t __attribute__((vector_size(8 * sizeof(qs_t))));
        using x4_t = qs_t __attribute__((vector_size(4 * sizeof(qs_t))));
        uint32_t k_base[HEAD_SIZE / 64], v_base[4];
        int stage_step = STAGE_BYTES;
        PA_GFX92A_RS_ROWSPLIT_LDS_BASES(static_cast<uint32_t>(reinterpret_cast<size_t>(shared_mem)) + stream * CHUNK_BYTES);
        bool first = true;
        for (int it = 0; it < my_iters; ++it) {
            if constexpr (C::STAGED_Q) {
                if (it == 0 && my_iters > 1) asm volatile("s_waitcnt vmcnt(2)\n\ts_barrier" ::: "memory");
                else asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier" ::: "memory");
                if (it >= 1 && it + 1 < my_iters) issue_iter(it + 1);
            } else {
                asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier" ::: "memory");
                if (it + 1 < my_iters) issue_iter(it + 1);
            }
            const int j = S * it + stream;
            if (!warp_active || j >= my_chunks) continue;
            const int token_base = (partition_idx + j * num_partitions) * CHUNK;
            PA_GFX92A_RS_ROWSPLIT_CHUNK(NT, true, q_reg, first);
            first = false;
        }
    };
    if (q_bf16) run_chunks(uint16_t{});
    else if constexpr (E4M3) run_chunks(uint8_t{});
    else run_chunks(_Float16{});
    direct_softmax_finish<1>(scores_sum);

    // Share only streams belonging to the same row group. Row-group warps
    // already own disjoint output rows, so S=1 needs no accumulator transpose.
    if constexpr (S > 1) {
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
        if (stream >= 1 && warp_active) {
            float *xch = reinterpret_cast<float *>(shared_mem)
                + ((rg * (S - 1) + stream - 1) * WARP_SIZE + lane_id) * C::XCH_FLOATS;
#pragma unroll
            for (int qq = 0; qq < HEAD_SIZE / 16; ++qq) *reinterpret_cast<float4_t *>(xch + qq * 4) = acc_o[0][qq];
            xch[C::ACC_FLOATS] = scores_max[0];
            xch[C::ACC_FLOATS + 1] = scores_sum[0];
        }
        lds_barrier();
    }
    const bool split = num_partitions > 1;
    if (stream == 0 && warp_active && row < rows_all) {
        float max_all = scores_max[0], sum_all = scores_sum[0], inv_sum;
        if constexpr (S == 2) {
            // Preserve old q32's order: normalize the two stream factors
            // before accumulating their V results.
            const float *xch = reinterpret_cast<const float *>(shared_mem)
                + (rg * WARP_SIZE + lane_id) * C::XCH_FLOATS;
            max_all = MAX_T(scores_max[0], xch[C::ACC_FLOATS]);
            const float f0 = direct_exp_difference(scores_max[0], max_all, scale_log2);
            const float f1 = direct_exp_difference(xch[C::ACC_FLOATS], max_all, scale_log2);
            sum_all = scores_sum[0] * f0 + xch[C::ACC_FLOATS + 1] * f1;
            const float inv = 1.0f / (sum_all + 1e-6f);
            const float w0 = f0 * inv, w1 = f1 * inv;
#pragma unroll
            for (int qq = 0; qq < HEAD_SIZE / 16; ++qq)
                acc_o[0][qq] = acc_o[0][qq] * w0 + *reinterpret_cast<const float4_t *>(xch + qq * 4) * w1;
            inv_sum = 1.0f;
        } else if constexpr (S > 2) {
#pragma unroll
            for (int s = 1; s < S; ++s) {
                const float *xch = reinterpret_cast<const float *>(shared_mem)
                    + ((rg * (S - 1) + s - 1) * WARP_SIZE + lane_id) * C::XCH_FLOATS;
                max_all = MAX_T(max_all, xch[C::ACC_FLOATS]);
            }
            const float f0 = direct_exp_difference(scores_max[0], max_all, scale_log2);
            sum_all = scores_sum[0] * f0;
#pragma unroll
            for (int qq = 0; qq < HEAD_SIZE / 16; ++qq) acc_o[0][qq] *= f0;
#pragma unroll
            for (int s = 1; s < S; ++s) {
                const float *xch = reinterpret_cast<const float *>(shared_mem)
                    + ((rg * (S - 1) + s - 1) * WARP_SIZE + lane_id) * C::XCH_FLOATS;
                const float fs = direct_exp_difference(xch[C::ACC_FLOATS], max_all, scale_log2);
                sum_all += xch[C::ACC_FLOATS + 1] * fs;
#pragma unroll
                for (int qq = 0; qq < HEAD_SIZE / 16; ++qq)
                    acc_o[0][qq] += *reinterpret_cast<const float4_t *>(xch + qq * 4) * fs;
            }
            inv_sum = 1.0f / (sum_all + 1e-6f);
        } else {
            inv_sum = 1.0f / (sum_all + 1e-6f);
        }
        const int head = batch_idx * num_heads + q_heads_per_kv_head * kv_head_idx
            + (row / q_heads_per_kv_head) * (num_kv_heads * q_heads_per_kv_head) + row % q_heads_per_kv_head;
        auto *out = static_cast<scalar_t *>(p.out);
        auto *tmp = static_cast<scalar_t *>(p.out_tmp);
        scalar_t *dst = split ? tmp + out_tmp_offset + static_cast<int64_t>(head) * (p.balanced_seq_len_tile * HEAD_SIZE) + partition_idx * HEAD_SIZE
                              : out + head * HEAD_SIZE;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
#pragma unroll
            for (int q4 = 0; q4 < CH / 4; ++q4) {
                scalarx4_t value;
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    value[k] = from_float<scalar_t>((acc_o[0][4 * q4 + k])[e] * inv_sum * value_scale);
                *reinterpret_cast<scalarx4_t *>(dst + CH * (g + 4 * e) + 4 * q4) = value;
            }
        }
        if (split && g == 0) {
            const int64_t offset = static_cast<int64_t>(head) * p.balanced_seq_len_tile + partition_idx;
            reinterpret_cast<float *>(tmp)[offset] = sum_all;
            reinterpret_cast<float *>(tmp + max_tmp_offset)[offset] = max_all * scale_log2;
        }
    }
}

// Source: old BHSD E5M2 W3 (bhsd.cu:5766-6105) and E4M3 W3 (fp8_gfx92a.h:5699-6056).
// Geometry/partitioning unchanged; all pointer/scalar inputs use current params.
constexpr int W3_MIN_TOKENS = 49152;

template <int KV_DTYPE, int Mloop, int HEAD_SIZE_V>
__device__ __forceinline__ void w3_softmax_rows(float4_t s_reg[Mloop][1], float scores_max[Mloop], float scores_sum[Mloop],
                                                    float4_t acc_o[Mloop][HEAD_SIZE_V / 16], float scale_log2)
{
    constexpr bool E4M3 = KV_DTYPE == PA_DTYPE_E4M3;
    constexpr float RESCALE_LOG2 = E4M3 ? e4m3::DIRECT_SOFTMAX_RESCALE_LOG2 : direct::DIRECT_SOFTMAX_RESCALE_LOG2;
    constexpr float P_SCALE_LOG2 = E4M3 ? e4m3::DIRECT_P_SCALE_LOG2 : 0.0f;
    #pragma unroll
    for (int m = 0; m < Mloop; ++m) {
        const float4_t partial = s_reg[m][0];
        float value = __builtin_fmaxf(__builtin_fmaxf(partial[0], partial[1]), __builtin_fmaxf(partial[2], partial[3]));
        value = __builtin_fmaxf(value, __shfl_xor_tmp(value, 32));
        value = __builtin_fmaxf(value, __shfl_swap16(value));
        const float row_max = __builtin_fmaxf(value, scores_max[m]);
        if ((row_max - scores_max[m]) * scale_log2 > RESCALE_LOG2) {
            const float factor = direct_exp_difference(scores_max[m], row_max, scale_log2);
            scores_sum[m] *= factor;
            #pragma unroll
            for (int i = 0; i < HEAD_SIZE_V / 16; ++i) acc_o[m][i] *= factor;
            scores_max[m] = row_max;
        }
    }
    #pragma unroll
    for (int m = 0; m < Mloop; ++m) {
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            (s_reg[m][0])[j] = direct_exp_difference_scaled((s_reg[m][0])[j], scores_max[m], scale_log2, P_SCALE_LOG2);
        const float4_t sum = s_reg[m][0];
        if constexpr (E4M3)
            scores_sum[m] = __builtin_fmaf((sum[0] + sum[1]) + (sum[2] + sum[3]), 0x1p-8f, scores_sum[m]);
        else
            scores_sum[m] += (sum[0] + sum[1]) + (sum[2] + sum[3]);
    }
}

// D128 / 48-row BHSD long sequences: warps 0..2 own their row group's
// first three token tiles; warp 3 handles the final tile for all three groups.
// Config, budget, and partial layout match the ordinary D128High path exactly.
template <int KV_DTYPE>
__device__ __forceinline__ void w3_body(Paged_attention_kernel_params p, int budget)
{
    static_assert(KV_DTYPE == PA_DTYPE_E5M2 || KV_DTYPE == PA_DTYPE_E4M3, "W3 FP8 type");
    using scalar_t = uint16_t;
    constexpr int HEAD_SIZE = 128, ROWS = 48;
    constexpr bool MTP_ENABLE = true, E4M3 = KV_DTYPE == PA_DTYPE_E4M3;
    constexpr bool STABLE_SCORES = true;
    using Geo = Config<HEAD_SIZE, ROWS, Mode::D128High>;
    const int num_heads = p.num_heads, num_kv_heads = p.num_kv_heads, mtp = p.mtp;
    const int max_num_blocks_per_seq = p.max_num_blocks_per_seq, q_stride = p.q_stride;
    const auto *q = static_cast<const scalar_t *>(p.q);
    const auto *k_cache = static_cast<const uint8_t *>(p.k_cache);
    const auto *v_cache = static_cast<const uint8_t *>(p.v_cache);
    const int *block_tables = p.block_tables, *seq_lens = p.seq_lens;
    const int k_block_stride = p.k_block_stride, v_block_stride = p.v_block_stride;
    const float value_scale = p.v_scale ? *p.v_scale : 1.0f;
    constexpr int HALF_BYTES = Geo::HALF_BYTES;
    constexpr int STAGE_BYTES = Geo::STAGE_BYTES;
    constexpr int CHUNK = Geo::CHUNK;
    constexpr int STAGES = Geo::STAGES;
    constexpr int NT = Geo::NT;
    constexpr int CH = HEAD_SIZE / 16;          // V channels held per lane, in bytes
    using scalarx8_t = __attribute__((__vector_size__(8 * sizeof(scalar_t)))) scalar_t;
    using scalarx4_t = __attribute__((__vector_size__(4 * sizeof(scalar_t)))) scalar_t;
    extern __shared__ char shared_mem[];
    const int kv_head_idx = blockIdx.x;
    const int partition_idx = blockIdx.y;
    const int batch_idx = blockIdx.z;
    const int valid_seqlen_kv = __builtin_amdgcn_readfirstlane(seq_lens[batch_idx]);
    const int num_partitions = Geo::num_partitions(valid_seqlen_kv, budget);
    if (partition_idx >= num_partitions) return;

    const int warp_id = __builtin_amdgcn_readfirstlane(threadIdx.x / WARP_SIZE);
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int n = lane_id & 15;
    const int g = lane_id >> 4;
    const int rows_all = num_heads / num_kv_heads;
    const int q_heads_per_kv_head = rows_all / mtp;
    const int row = warp_id * 16 + n;
    // D128 with 48 rows per group: three 16-row blocks times four 16-token tiles
    // per chunk, spread evenly over four warps. Warps 0..2 take tiles 0..2 of their
    // own row block and warp 3 takes tile 3 of all three row blocks, decoding the
    // K/V fragment once for three MMACs. Afterwards warp 3's partial is merged into
    // warps 0..2 through LDS.
    constexpr bool W3 = HEAD_SIZE == 128 && ROWS == 48;
    constexpr int MS = W3 ? 3 : 1;              // row-block slots per warp (warps 0..2 use slot 0 only)
    const bool w3 = W3 && warp_id == 3;
    const bool warp_active = W3 || warp_id * 16 < rows_all;
    const float scale_softmax_log2 = p.scale * (p.q_scale ? *p.q_scale : 1.0f)
        * (p.k_scale ? *p.k_scale : 1.0f) * M_LOG2E;

    // Q: global -> LDS, scaled by the block-wide max|Q| and split into E4M3FN
    // hi/lo (BF16 is kept when the dynamic range is too wide), then read into
    // registers.
    const int chunks = DIVIDE_ROUND_UP(valid_seqlen_kv, CHUNK);
    const int my_chunks = partition_idx < chunks ? DIVIDE_ROUND_UP(chunks - partition_idx, num_partitions) : 0;
    const int *block_table = block_tables + batch_idx * max_num_blocks_per_seq;
    const uint8_t *k_head = k_cache + kv_head_idx * (64 * HEAD_SIZE);
    const uint8_t *v_head = v_cache + kv_head_idx * (64 * HEAD_SIZE);
    const int ring_address = static_cast<int>(reinterpret_cast<size_t>(shared_mem));
    // Chunk i of this block goes into stage i % STAGES, K in the first half and V
    // in the second; each warp issues LOADS_PER_WARP loads of 2KB.
    auto issue_chunk = [&](int i) {
        const int c = partition_idx + i * num_partitions;
        constexpr int CHUNKS_PER_PAGE = 64 / CHUNK;
        const int64_t physical_block_number = static_cast<int64_t>(block_table[c / CHUNKS_PER_PAGE]);
        const int half = (c % CHUNKS_PER_PAGE) * HALF_BYTES;
        const int stage = ring_address + (i % STAGES) * STAGE_BYTES;
        #pragma unroll
        for (int k = 0; k < Geo::LOADS_PER_WARP; ++k) {
            const int part = (warp_id * Geo::LOADS_PER_WARP + k) * 2048;     // byte offset within the stage
            if (part < HALF_BYTES) {
                issue_2kb(k_head + physical_block_number * k_block_stride + half + part, stage + part);
            } else {
                issue_2kb(v_head + physical_block_number * v_block_stride + half + part - HALF_BYTES, stage + part);
            }
        }
    };
    // Q is issued together with the first round of K/V: it goes into the stage 1
    // area, which round 1's K/V only overwrites after the first loop barrier.
    const int q_token_bytes = q_heads_per_kv_head * HEAD_SIZE * static_cast<int>(sizeof(scalar_t));
    const int q_loads_per_token = q_token_bytes / 2048;
    const int q_loads = mtp * q_loads_per_token;
    const int num_q_heads = num_heads / mtp;
    const uint8_t *q_base = reinterpret_cast<const uint8_t *>(q + static_cast<int64_t>(batch_idx) * q_stride
                                                              + q_heads_per_kv_head * kv_head_idx * HEAD_SIZE);
    for (int k = warp_id; k < q_loads; k += 4) {
        const int t = k / q_loads_per_token;
        const int within = (k % q_loads_per_token) * 2048;
        issue_2kb(q_base + static_cast<int64_t>(t) * num_q_heads * HEAD_SIZE * sizeof(scalar_t) + within, ring_address + (STAGES - 1) * STAGE_BYTES + k * 2048);
    }
    #pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) {
        if (i < my_chunks) issue_chunk(i);
    }
    asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier" ::: "memory");
    const char *q_lds = shared_mem + (STAGES - 1) * STAGE_BYTES;
    // Rows of slot m: for warp 3 (W3) this is row block m, while the other warps
    // only have slot 0, their own row block. The range scan covers slot 0 alone,
    // which already spans every row.
    u32x4 q_reg[MS][HEAD_SIZE / 64][2];
    uint32_t max_bits = 0, min_bits = 0x7fffu;
    #pragma unroll
    for (int m = 0; m < MS; ++m) {
        const int q_row = w3 ? m * 16 + n : row;
        #pragma unroll
        for (int h = 0; h < HEAD_SIZE / 64; ++h) {
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                if ((m == 0 || w3) && q_row < rows_all) {
                    const int o = (q_row / q_heads_per_kv_head) * q_token_bytes + (q_row % q_heads_per_kv_head) * HEAD_SIZE * 2
                                  + (h * 64 + g * 16 + k * 8) * 2;
                    q_reg[m][h][k] = *reinterpret_cast<const u32x4 *>(q_lds + lds_offset(o));
                } else {
                    q_reg[m][h][k] = u32x4{0, 0, 0, 0};
                }
                if (m == 0) {
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        #pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const uint32_t bits = (q_reg[m][h][k][w] >> (16 * e)) & 0x7fffu;
                            max_bits = MAX_T(max_bits, bits);
                            if (bits != 0) min_bits = MIN_T(min_bits, bits);
                        }
                    }
                }
            }
        }
    }
    // With only one round per block, the fixed cost of Q's range scan and hi/lo
    // split (two barriers plus a per-element conversion) exceeds the extra decoding
    // of BF16 QK, so QK runs in BF16 directly, the same path taken when the dynamic
    // range is too wide.
    const bool q_short = my_chunks <= 1;
    bool q_bf16 = true;
    float q_scale = 1.0f;
    if (!q_short) {
        // The reduction scratch may overlap the Q area, since Q fills the last
        // stage, so wait until every warp has read Q.
        PA_GFX92A_RS_Q_RANGE_REDUCE(true, shared_mem + STAGES * STAGE_BYTES - 64);
        if (!q_bf16) {
            if constexpr (E4M3) {
                const int exponent = static_cast<int>(max_bits >> 7);
                const int shift = max_bits == 0 ? 0 : MIN_T(MAX_T(exponent - 127 - 7, -126), 120);
                const float q_mul = __builtin_bit_cast(float, static_cast<uint32_t>(127 - shift) << 23);
                q_scale = __builtin_bit_cast(float, static_cast<uint32_t>(127 + shift) << 23);
                #pragma unroll
                for (int m = 0; m < MS; ++m) {
                    if (m > 0 && !w3) continue;
                    #pragma unroll
                    for (int h = 0; h < HEAD_SIZE / 64; ++h) {
                        #pragma unroll
                        for (int k = 0; k < 2; ++k)
                            q_reg[m][h][k] = e4m3::bf16x8_to_e4m3_hi_lo(q_reg[m][h][k], q_mul);
                    }
                }
            } else {
                PA_GFX92A_RS_Q_FP16_SCALE();
                #pragma unroll
                for (int m = 0; m < MS; ++m) {
                    if (m > 0 && !w3) continue;
                    PA_GFX92A_RS_Q_REG_TO_FP16(q_reg[m]);
                }
            }
        }
    }
    const float scale_log2 = scale_softmax_log2 * q_scale;

    float scores_max[MS];
    float scores_sum[MS];
    float4_t acc_o[MS][HEAD_SIZE / 16];
    attention_initialize<MS, HEAD_SIZE>(scores_max, scores_sum, acc_o);

    auto run_chunks = [&](auto query_scalar) {
        using qs_t = decltype(query_scalar);
        constexpr bool is_fp16 = std::is_same<qs_t, _Float16>::value;
        constexpr bool q_e4m3 = std::is_same<qs_t, uint8_t>::value;   // Q is E4M3FN hi/lo and QK uses fp8 mmac
        using x8_t = __attribute__((__vector_size__(8 * sizeof(qs_t)))) qs_t;
        using x4_t = __attribute__((__vector_size__(4 * sizeof(qs_t)))) qs_t;
        // LDS read base for this round's stage: per-lane offsets for K (one per
        // 64-channel segment) and V (one per 4-token group) plus the ring base.
        // STAGE_BYTES is added or subtracted at the end of each round, so inside the
        // loop only compile-time constants (the 16-token tile offsets) are added.
        static_assert(STAGES == 2, "base toggling assumes a two-stage ring");
        uint32_t k_base[HEAD_SIZE / 64], v_base[4];
        int stage_step = STAGE_BYTES;
        PA_GFX92A_RS_ROWSPLIT_LDS_BASES(static_cast<uint32_t>(reinterpret_cast<size_t>(shared_mem)));
        if constexpr (W3) {
            if (w3) {
                // warp 3: tile NT - 1 of all three row blocks; its barriers and
                // issues line up round for round with the loop of warps 0..2 on the
                // two-stage ring.
                using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
                constexpr int T3 = NT - 1;
                for (int i = 0; i < my_chunks; ++i) {
                    asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier" ::: "memory");
                    if (i + STAGES - 1 < my_chunks) issue_chunk(i + STAGES - 1);
                    const int token_base = (partition_idx + i * num_partitions) * CHUNK + 16 * T3;
                    float4_t s_reg[MS][1];
                    #pragma unroll
                    for (int m = 0; m < MS; ++m) s_reg[m][0] = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int h = 0; h < HEAD_SIZE / 64; ++h) {
                        const u32x4 k_raw = lds_load<u32x4>(k_base[h] + (16 * T3 * HEAD_SIZE));
                        if constexpr (q_e4m3) {
                            #pragma unroll
                            for (int k = 0; k < 2; ++k) {
                                const intx2 k8 = {static_cast<int>(k_raw[2 * k]), static_cast<int>(k_raw[2 * k + 1])};
                                #pragma unroll
                                for (int part = 0; part < 2; ++part) {
                                    #pragma unroll
                                    for (int m = 0; m < MS; ++m) {
                                        const intx2 q_part = {static_cast<int>(q_reg[m][h][k][2 * part]),
                                                              static_cast<int>(q_reg[m][h][k][2 * part + 1])};
                                        builtin_amdgcn_mmac_fp8<true>(q_part, k8, s_reg[m][0]);
                                    }
                                }
                            }
                        } else {
                        #pragma unroll
                        for (int sub = 0; sub < 4; ++sub) {
                            x4_t k_fragment;
                            if constexpr (E4M3) k_fragment = e4m3::decode_e4m3x4_b16<x4_t, is_fp16>(k_raw[sub]);
                            else k_fragment = decode_e5m2x4_b16<x4_t, is_fp16>(k_raw[sub]);
                            #pragma unroll
                            for (int m = 0; m < MS; ++m) {
                                const x8_t q8 = __builtin_bit_cast(x8_t, q_reg[m][h][sub / 2]);
                                const x4_t q_v4 = (sub % 2 == 0) ? __builtin_shufflevector(q8, q8, 0, 1, 2, 3)
                                                                 : __builtin_shufflevector(q8, q8, 4, 5, 6, 7);
                                builtin_amdgcn_mmac<x4_t, is_fp16>(q_v4, k_fragment, s_reg[m][0]);
                            }
                        }
                        }
                    }
                    const bool tail = token_base + 16 > valid_seqlen_kv;
                    if (tail || (MTP_ENABLE && token_base + 16 - 1 + mtp > valid_seqlen_kv)) {
                        #pragma unroll
                        for (int m = 0; m < MS; ++m) {
                            const int m_row = m * 16 + n;
                            const int causal_offset = mtp - m_row / q_heads_per_kv_head;
                            #pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                const int token = token_base + g + 4 * e;
                                if (token >= valid_seqlen_kv ||
                                    (MTP_ENABLE && m_row < rows_all && token + causal_offset > valid_seqlen_kv)) {
                                    (s_reg[m][0])[e] = -INFINITY;
                                }
                            }
                        }
                    }
                    w3_softmax_rows<KV_DTYPE, MS, HEAD_SIZE>(s_reg, scores_max, scores_sum, acc_o, scale_log2);
                    half4_v p_reg[MS];
                    #pragma unroll
                    for (int m = 0; m < MS; ++m) {
                        p_reg[m] = half4_v{(_Float16)(s_reg[m][0])[0], (_Float16)(s_reg[m][0])[1],
                                           (_Float16)(s_reg[m][0])[2], (_Float16)(s_reg[m][0])[3]};
                    }
                    uint32_t v_raw[4][HEAD_SIZE / 64];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const u32x2 value = lds_load<u32x2>(v_base[j] + (16 * T3 * HEAD_SIZE));
                        v_raw[j][0] = value[0];
                        v_raw[j][1] = value[1];
                    }
                    if (tail) {
                        // V of tokens past the effective length may hold arbitrary
                        // bytes; zero them to avoid 0 * NaN.
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (token_base + g + 4 * j >= valid_seqlen_kv) {
                                v_raw[j][0] = 0;
                                v_raw[j][1] = 0;
                            }
                        }
                    }
                    if constexpr (E4M3) e4m3::pv_fp8_tile_f16<MS, HEAD_SIZE>(v_raw, p_reg, acc_o);
                    else pv_fp8_tile_f16<MS, HEAD_SIZE>(v_raw, p_reg, acc_o);
                    // The next round uses the other stage of the two-stage ring.
                    #pragma unroll
                    for (int h = 0; h < HEAD_SIZE / 64; ++h) k_base[h] += stage_step;
                    #pragma unroll
                    for (int jj = 0; jj < 4; ++jj) v_base[jj] += stage_step;
                    stage_step = -stage_step;
                }
                return;
            }
        }
        // warps 0..2 (W3) handle tiles 0..NT-2 only
        constexpr int NTA = W3 ? NT - 1 : NT;
        for (int i = 0; i < my_chunks; ++i) {
            // Chunk i issued by this warp has completed (at most STAGES - 2 chunks
            // were issued after it); past the barrier all of them have, and every
            // warp has finished with the stage holding chunk i - 1.
            asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier" ::: "memory");
            if (i + STAGES - 1 < my_chunks) issue_chunk(i + STAGES - 1);
            if (!warp_active) continue;
            const int token_base = (partition_idx + i * num_partitions) * CHUNK;
            PA_GFX92A_RS_ROWSPLIT_CHUNK(NTA, MTP_ENABLE, q_reg[0], i == 0);
        }
    };
    if (q_bf16) run_chunks(uint16_t{});
    else if constexpr (E4M3) run_chunks(uint8_t{});
    else run_chunks(_Float16{});
    if constexpr (W3) {
        // warp 3's partial (tile NT - 1 of all three row blocks) is merged into
        // warps 0..2 through LDS. The ring area is no longer in use: the last issue
        // happened in the second-to-last round and was awaited before the final
        // barrier. After one barrier warp 3 writes out acc and max/sum; after a
        // second one warps 0..2 read the copy for their row block and merge it. The
        // mapping from lane to (row, channel) is the same in every warp.
        using float2_v = float __attribute__((ext_vector_type(2)));
        constexpr int ACC_BYTES = MS * (HEAD_SIZE / 16) * WARP_SIZE * 16;
        static_assert(ACC_BYTES + MS * WARP_SIZE * 8 <= Geo::RING_BYTES, "merge buffer exceeds the ring");
        if (w3) direct_softmax_finish<MS>(scores_sum);
        else direct_softmax_finish<1>(scores_sum);
        lds_barrier();
        if (w3) {
            #pragma unroll
            for (int m = 0; m < MS; ++m) {
                #pragma unroll
                for (int k = 0; k < HEAD_SIZE / 16; ++k) {
                    *reinterpret_cast<float4_t *>(shared_mem + ((m * (HEAD_SIZE / 16) + k) * WARP_SIZE + lane_id) * 16) = acc_o[m][k];
                }
                *reinterpret_cast<float2_v *>(shared_mem + ACC_BYTES + (m * WARP_SIZE + lane_id) * 8) = {scores_max[m], scores_sum[m]};
            }
        }
        lds_barrier();
        if (!w3) {
            const float2_v other = *reinterpret_cast<const float2_v *>(shared_mem + ACC_BYTES + (warp_id * WARP_SIZE + lane_id) * 8);
            const float new_max = __builtin_fmaxf(scores_max[0], other[0]);
            const float factor_self = direct_exp_difference(scores_max[0], new_max, scale_log2);
            const float factor_other = direct_exp_difference(other[0], new_max, scale_log2);
            scores_sum[0] = scores_sum[0] * factor_self + other[1] * factor_other;
            scores_max[0] = new_max;
            #pragma unroll
            for (int k = 0; k < HEAD_SIZE / 16; ++k) {
                const float4_t value = *reinterpret_cast<const float4_t *>(shared_mem + ((warp_id * (HEAD_SIZE / 16) + k) * WARP_SIZE + lane_id) * 16);
                acc_o[0][k] = acc_o[0][k] * factor_self + value * factor_other;
            }
        }
    } else {
        direct_softmax_finish<1>(scores_sum);
    }
    const bool split = num_partitions > 1;
    if (!w3 && warp_active && row < rows_all) {

        const float inv_sum = 1.0f / (scores_sum[0] + 1e-6f);
        const int head = batch_idx * num_heads + q_heads_per_kv_head * kv_head_idx
            + (row / q_heads_per_kv_head) * (num_kv_heads * q_heads_per_kv_head) + row % q_heads_per_kv_head;
        auto *out = static_cast<scalar_t *>(p.out);
        auto *tmp = static_cast<scalar_t *>(p.out_tmp);
        scalar_t *dst = split
            ? tmp + out_tmp_offset + static_cast<int64_t>(head) * (p.balanced_seq_len_tile * HEAD_SIZE) + partition_idx * HEAD_SIZE
            : out + head * HEAD_SIZE;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            #pragma unroll
            for (int q4 = 0; q4 < CH / 4; ++q4) {
                scalarx4_t value;
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                    value[k] = from_float<scalar_t>((acc_o[0][4 * q4 + k])[e] * inv_sum * value_scale);
                *reinterpret_cast<scalarx4_t *>(dst + CH * (g + 4 * e) + 4 * q4) = value;
            }
        }
        if (split && g == 0) {
            const int64_t offset = static_cast<int64_t>(head) * p.balanced_seq_len_tile + partition_idx;
            reinterpret_cast<float *>(tmp)[offset] = scores_sum[0];
            reinterpret_cast<float *>(tmp + max_tmp_offset)[offset] = scores_max[0] * scale_log2;
        }
    }
}


template <typename C, int KV_DTYPE = PA_DTYPE_E5M2, bool DEFAULT_SCALES = false>
__global__ __launch_bounds__(256, C::CTAS_PER_CU) void kernel(Paged_attention_kernel_params p, int budget) {
    if constexpr (DEFAULT_SCALES) DefaultScale<C::HEAD_SIZE>::apply(p);
    if constexpr (C::HIGH128 && C::MAX_ROWS == 48) {
        const int length = __builtin_amdgcn_readfirstlane(p.seq_lens[blockIdx.z]);
        if (length >= W3_MIN_TOKENS) {
            w3_body<KV_DTYPE>(p, budget);
            return;
        }
    }
    body<C, KV_DTYPE>(p, budget);
}

#undef PA_GFX92A_RS_ROWSPLIT_LDS_BASES
#undef PA_GFX92A_RS_ROWSPLIT_CHUNK
#undef PA_GFX92A_RS_Q_RANGE_REDUCE
#undef PA_GFX92A_RS_Q_FP16_SCALE
#undef PA_GFX92A_RS_Q_REG_TO_FP16
} // namespace rowsplit
} // namespace pa_gfx92a
#endif
#endif // PAGED_ATTENTION_GFX92A_ROWSPLIT_H
