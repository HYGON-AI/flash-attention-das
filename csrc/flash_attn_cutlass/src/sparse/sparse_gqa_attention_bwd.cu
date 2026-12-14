// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include "sparse_attention.h"
#include <cmath>
#include <limits>
#include <type_traits>

namespace qsa_backward {

using sparse_attention_detail::mmac::bf16_prob;
using sparse_attention_detail::mmac::dot;
using sparse_attention_detail::mmac::Float4;
using sparse_attention_detail::mmac::Half4;
using sparse_attention_detail::mmac::transpose_dpp_from_lane;
using sparse_attention_detail::mmac::transpose_p;
using sparse_attention_detail::mmac::transpose_v_dpp;
using Bf16 = c10::BFloat16;

constexpr int kDim = 256;
constexpr int kDimTiles = kDim / 16;
constexpr int kBlock = 64;
constexpr int kWave = 64;
constexpr int kDkvWaves = 4;
template <int Heads> constexpr int kHeadChunk = Heads / kDkvWaves;
constexpr int kMaxLength = 16384;
// GQA stays 8:1. The head slice width controls how much scratch is live at once.
constexpr int kGroup = 8;
constexpr int kShortLength = 8192;
constexpr int kMaxBlocks = kMaxLength / kBlock;
// A 16-bit ordinal is enough even for all 256*256 pairs. Empty
// descriptors use zero live bits so ordinal 65535 remains representable.
static_assert(kMaxBlocks * kMaxBlocks <= 65536);

constexpr float kDefaultScale = 0.0625f;
constexpr float kLog2E = 1.4426950408889634f;

struct SparseBlocks {
    const int* count;
    const int* index;
    const int* full_count;
    const int* full_index;
};

struct Params {
    const Bf16* q;
    const Bf16* k;
    const Bf16* v;
    const Bf16* dout;
    const float* lse;
    float* delta;
    const uint8_t* mask;
    Bf16* dq;
    Bf16* dk;
    Bf16* dv;
    float* partials;
    SparseBlocks kv_blocks;
    SparseBlocks q_blocks;
    int q_len;
    int kv_heads;
    int v_stride;
    float scale;
};

__device__ __forceinline__ Half4 load4(const Bf16* base) {
    return *reinterpret_cast<const Half4*>(base);
}

__device__ __forceinline__ void store4(Bf16* base, Half4 value) {
    *reinterpret_cast<Half4*>(base) = value;
}

// Packed rows restart on a byte boundary, even when the last byte is partial.
template <bool Packed, bool Full>
__device__ __forceinline__ bool visible(const Params& p, int kv_len, int m, int n) {
    if (m >= p.q_len || n >= kv_len) return false;
    if constexpr (Full) return true;
    if constexpr (Packed) {
        return p.mask[m * ((kv_len + 7) / 8) + n / 8] & (1u << (n & 7));
    }
    return p.mask[m * kv_len + n] != 0;
}

// n is a 16-key boundary. Packed rows may have odd byte strides.
// Ignore unused high bits, including for a truncated full block.
template <bool Full>
__device__ __forceinline__ unsigned mask_word(const Params& p, int kv_len, int m, int n) {
    if (m >= p.q_len || n >= kv_len) return 0;
    const unsigned valid = 0xffffu >> max(0, n + 16 - kv_len);
    if constexpr (Full) return valid;
    const auto* ptr = p.mask + m * ((kv_len + 7) / 8) + n / 8;
    const unsigned hi = n + 8 < kv_len ? ptr[1] : 0;
    return (ptr[0] | (hi << 8)) & valid;
}

// Each lane holds scores for four columns separated by four keys.
template <bool Packed, bool Full, bool Bounds>
__device__ __forceinline__ unsigned active_scores(const Params& p, int kv_len, int m, int n, int r,
                                                  int g) {
    if constexpr (Full && !Bounds) return 15;
    if constexpr (Packed || Full) {
        const auto* words = reinterpret_cast<const uint16_t*>(p.mask);
        unsigned word =
            Bounds ? mask_word<Full>(p, kv_len, m + r, n) : words[(m + r) * (p.q_len / 16) + n / 16];
        word >>= g;
        return (word & 1u) | ((word >> 3) & 2u) | ((word >> 6) & 4u) | ((word >> 9) & 8u);
    }
    unsigned bits = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int k = n + g + 4 * e;
        const bool live =
            Bounds ? visible<false, false>(p, kv_len, m + r, k) : p.mask[(m + r) * p.q_len + k] != 0;
        bits |= unsigned(live) << e;
    }
    return bits;
}

// Factors use key-major order so dK/dV loads four query values with one
// aligned vector read. Each tile holds P then dS in separate BF16 planes.
template <int Heads, bool Bounds> struct FactorParams {
    Params p;
    int* map;
    Bf16* factors;
    Bf16* transposed;
    int capacity;
    int slice = 0;
    int kv_length = 0;
    int head_slice = 0;

    __host__ __device__ int kv_len() const { return Bounds ? kv_length : p.q_len; }
    __host__ __device__ int rows() const {
        return Bounds ? (p.q_len + kBlock - 1) / kBlock : p.q_len / kBlock;
    }
    __host__ __device__ int cols() const {
        return Bounds ? (kv_length + kBlock - 1) / kBlock : p.q_len / kBlock;
    }
};

// Recompute slice boundaries from the current counts on every Graph replay.
// Leave c-1 slots for a query row crossing a boundary. With all eight
// heads resident, the last c slots can hold FP32 partials between slices.
// In the long path these sums must survive a head slice change and live separately.
// At S=8192, 9 * 1025 covers 8256 causal pairs. At S=16384,
// 19 * 1793 covers 32896. One uncached pass handles larger noncausal lists.
template <int Heads> constexpr int kCachedSlices = Heads == kGroup ? 9 : 19;
struct QuerySpan {
    int begin, end, base;
};
template <int Heads> __host__ __device__ __forceinline__ int step_size(int c, int capacity) {
    const int step = capacity - (Heads == kGroup ? 2 : 1) * c + 1;
    return step > c ? step : c;
}
template <int Heads, bool Bounds>
__device__ __forceinline__ QuerySpan query_span(FactorParams<Heads, Bounds> f) {
    const int rows = f.rows(), cols = f.cols();
    const int* meta = f.map + rows * cols;
    const int pairs = meta[0];
    if (pairs <= f.capacity) return {0, f.slice ? 0 : rows, 0};
    const int step = step_size<Heads>(cols, f.capacity);
    if (f.slice * step >= pairs) return {0, 0, 0};
    const int* a = meta + 1 + 2 * f.slice;
    return {f.slice ? a[0] : 0,
            (f.slice == kCachedSlices<Heads> || (f.slice + 1) * step >= pairs) ? rows : a[2],
            f.slice ? a[1] : 0};
}

// One bit per 16x16 tile. Reverse and forward passes consult the same map.
template <bool Packed, int Heads, bool Bounds>
__device__ __forceinline__ unsigned live_tiles(FactorParams<Heads, Bounds> f, int row, int col,
                                               int lane) {
    const int m = row * kBlock + lane, n = col * kBlock;
    unsigned live = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        bool any;
        if constexpr (Bounds && Packed) {
            any = mask_word<false>(f.p, f.kv_len(), m, n + 16 * j) != 0;
        } else if constexpr (Bounds) {
            any = false;
#pragma unroll
            for (int i = 0; i < 16; ++i)
                any |= visible<Packed, false>(f.p, f.kv_len(), m, n + 16 * j + i);
        } else {
            const int offset = m * f.p.q_len + n;
            if constexpr (Packed) {
                any = reinterpret_cast<const uint16_t*>(f.p.mask + offset / 8)[j] != 0;
            } else {
                uint4 b = reinterpret_cast<const uint4*>(f.p.mask + offset)[j];
                any = (b.x | b.y | b.z | b.w) != 0;
            }
        }
        auto lanes = __ballot(any);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if ((lanes >> (16 * i)) & 0xffff) live |= 1u << (4 * i + j);
    }
    return live;
}

// Bits [31:16] mark live 16x16 subtiles, [15:0] hold the pair ordinal.
// The map is followed by total pairs and (first row, first pair) per slice.
// A row has at most c pairs, so at most one step boundary can be crossed.
__device__ __forceinline__ int pair_count(SparseBlocks b, int row, int c) {
    const int partial = max(0, min(b.count[row], c));
    return partial + max(0, min(b.full_count[row], c - partial));
}

template <bool Packed, int Heads, bool Bounds>
__global__ __launch_bounds__(256) void map_pairs(FactorParams<Heads, Bounds> f) {
    const int row = blockIdx.x, c = f.cols();
    const auto b = f.p.kv_blocks;
    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;
    // Independent wave prefixes avoid a second pass over the descriptors.
    int offset = 0;
    for (int i = lane; i < row; i += kWave)
        offset += pair_count(b, i, c);
#pragma unroll
    for (int step = kWave / 2; step > 0; step /= 2)
        offset += __shfl_xor(offset, step, kWave);
    for (int i = threadIdx.x; i < c; i += blockDim.x)
        f.map[row * c + i] = 0;
    __syncthreads();
    const int partial = max(0, min(b.count[row], c));
    const int full = pair_count(b, row, c) - partial;
    if (threadIdx.x == 0) {
        const int end = offset + partial + full, step = step_size<Heads>(c, f.capacity);
        if (row == f.rows() - 1) f.map[f.rows() * c] = end;
        const int bucket = end / step;
        if (bucket != offset / step) {
            f.map[f.rows() * c + 1 + 2 * bucket] = row + 1;
            f.map[f.rows() * c + 2 + 2 * bucket] = end;
        }
    }
    // A padded query block often points at a single sentinel key. Elide it
    // only if every upstream gradient bit in every head of this block is zero.
    if (Heads < kGroup && partial == 1 && !full && (!Bounds || (row + 1) * kBlock <= f.p.q_len)) {
        unsigned v = 0;
        const auto* x = reinterpret_cast<const uint4*>(f.p.dout + row * kBlock * kDim);
        for (int h = 0; h < f.p.kv_heads * kGroup; ++h) {
            for (int i = threadIdx.x; i < kBlock * kDim / 8; i += 256) {
                auto a = x[int64_t(h) * f.p.q_len * kDim / 8 + i];
                v |= a.x | a.y | a.z | a.w;
            }
        }
        if (!__syncthreads_or(v != 0)) return;
    }
    for (int i = threadIdx.x; i < full; i += blockDim.x) {
        const unsigned col = b.full_index[row * c + i];
        if (col < c) f.map[row * c + col] = int(0xffff0000u | (offset + partial + i));
    }
    for (int i = wave; i < partial; i += blockDim.x / kWave) {
        const unsigned col = b.index[row * c + i];
        if (col >= c) continue;
        const unsigned live = live_tiles<Packed>(f, row, col, lane);
        if (lane == 0) f.map[row * c + col] = int((live << 16) | (offset + i));
    }
}

// Store two consecutive MMAC fragments in each aligned 16-byte vector.
// Pad each 16-row tile to avoid a power-of-two stride.
constexpr int kPitch = 16 * 264;
using Half8 = __attribute__((vector_size(16))) _Float16;
__device__ __forceinline__ Half4 frag(const Bf16* p, int d) {
    auto h = *reinterpret_cast<const Half8*>(p + (d / 2) * kWave * 8);
    if (d & 1) return __builtin_shufflevector(h, h, 4, 5, 6, 7);
    return __builtin_shufflevector(h, h, 0, 1, 2, 3);
}

// Slots hold Q[Heads], dO[Heads], transposed K, K and V, in that order.
template <int Heads, bool Bounds>
__device__ __forceinline__ Bf16* packed_row(FactorParams<Heads, Bounds> f, int slot, int tile) {
    if constexpr (!Bounds)
        return f.transposed + (slot * (f.p.q_len / 16) + tile) * kPitch + (threadIdx.x % kWave) * 8;
    const int offset =
        slot < 2 * Heads ? slot * f.rows() : 2 * Heads * f.rows() + (slot - 2 * Heads) * f.cols();
    return f.transposed + (offset * 4 + tile) * kPitch + (threadIdx.x % kWave) * 8;
}

// Prepack the reused B operand in the wave's native MMAC lane layout.
template <int Heads, bool Bounds>
__global__ __launch_bounds__(256) void pack_b(FactorParams<Heads, Bounds> f, const Bf16* output) {
    const auto p = f.p;
    const int kind = blockIdx.y < 2 * Heads ? blockIdx.y / Heads : 2 + (blockIdx.y - 2 * Heads);
    const int h = kind < 2 ? blockIdx.y % Heads : 0;
    const Bf16* src = kind == 0 ? p.q : kind == 1 ? p.dout : kind == 2 ? p.k : p.v;
    const int row = blockIdx.x, lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;
    const int length = kind < 2 ? p.q_len : f.kv_len();
    if (Bounds && row >= 4 * (kind < 2 ? f.rows() : f.cols())) return;
    const int stride = kind == 3 ? p.v_stride : kDim;
    const int head_offset = h * p.q_len * kDim;
    // Compute DELTA while dO is already in registers. The four waves
    // cover disjoint feature columns of the same 16 query rows.
    __shared__ float partial[4][16];
    if (kind < 3) {
        float sum = 0.f;
        const int token = row * 16 + lane / 4;
        const bool valid = !Bounds || token < length;
        const Bf16* in = src + head_offset + (valid ? token : 0) * stride + lane % 4 * 4;
        Bf16* out = packed_row(f, kind * Heads + h, row);
        for (int i = wave; i < kDimTiles / 2; i += 4) {
            const int d = i * 2;
            auto x = valid ? load4(in + d * 16) : Half4{};
            auto y = valid ? load4(in + d * 16 + 16) : Half4{};
            auto a = transpose_v_dpp(x, lane / 16, lane % 16);
            auto b = transpose_v_dpp(y, lane / 16, lane % 16);
            if (kind == 1) {
                const Bf16* o = output + (in - src) + d * 16;
                Bf16 data[8];
                __builtin_memcpy(data, &x, 8);
                __builtin_memcpy(data + 4, &y, 8);
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    sum = fmaf(float(data[j]), float(o[(j / 4) * 16 + j % 4]), sum);
            }
            *reinterpret_cast<Half8*>(out + i * kWave * 8) =
                __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7);
        }
        if (kind == 1) {
            sum += __shfl_xor(sum, 1, 4);
            sum += __shfl_xor(sum, 2, 4);
            if (lane % 4 == 0) partial[wave][lane / 4] = sum;
            __syncthreads();
            if (threadIdx.x < 16 && (!Bounds || row * 16 + threadIdx.x < p.q_len)) {
                const int t = threadIdx.x;
                p.delta[h * p.q_len + row * 16 + t] =
                    (partial[0][t] + partial[1][t]) + (partial[2][t] + partial[3][t]);
            }
        }
    }
    if (kind >= 2) {
        const int token = row * 16 + lane % 16;
        const bool valid = !Bounds || token < length;
        const Bf16* in = src + (valid ? token : 0) * stride + lane / 16 * 4;
        const int slot = 2 * Heads + kind - 1;
        Bf16* out = packed_row(f, slot, row);
        for (int i = wave; i < kDimTiles / 2; i += 4) {
            const int d = i * 2;
            auto a = valid ? load4(in + d * 16) : Half4{};
            auto b = valid ? load4(in + d * 16 + 16) : Half4{};
            *reinterpret_cast<Half8*>(out + i * kWave * 8) =
                __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7);
        }
    }
}

// A factor tile has two 16x16 BF16 planes, P followed by dS.
constexpr int kPlane = 16 * 16;
template <int Heads, bool Bounds>
__device__ __forceinline__ Bf16* factor_tile(FactorParams<Heads, Bounds> f, int head, int pair, int m,
                                             int n) {
    const int tile = (pair * Heads + head) * 16 + m * 4 + n;
    return f.factors + tile * 2 * kPlane;
}

template <int Ways, bool Full, bool Packed, int Heads, bool Bounds>
__device__ __forceinline__ void
dq_write_factors(FactorParams<Heads, Bounds> f, const Half4 (&q)[kDimTiles],
                 const Half4 (&dout)[kDimTiles], int h, int m, int r, int g, const int* indices,
                 int count, float lse, float delta, int base, float score_scale,
                 Float4 (&acc)[kDimTiles]) {
    const auto p = f.p;
    const int c = f.cols();
    const int block_m = m / kBlock, tile_m = (m % kBlock) / 16;
    const auto* k = packed_row(f, 2 * Heads + 1, 0);
    const auto* v = packed_row(f, 2 * Heads + 2, 0);
    // Keep the first K fragments live across the score and dP products.
    // Transpose them in registers for dQ, and stream the rest from packed K.
    constexpr int retained = Ways == 1 ? 4 : 0;
    const int source = 4 * g + (r & 3) + 16 * (r >> 2);
    for (int i = Ways > 1 ? threadIdx.y : 0; i < count; i += Ways) {
        const unsigned block_n = indices[i];
        if (block_n >= c) continue;
        int pair = f.map[block_m * c + block_n];
        const unsigned micro = unsigned(pair) >> 16;
        if (!micro) continue;
        pair &= 65535;
        for (int tile_n = 0; tile_n < 4; ++tile_n) {
            const int n = block_n * kBlock + tile_n * 16;
            if (!(micro & (1u << (4 * tile_m + tile_n)))) continue;
            const unsigned live = active_scores<Packed, Full, Bounds>(p, f.kv_len(), m, n, r, g);
            Bf16* save = f.slice < kCachedSlices<Heads> ? factor_tile(f, h, pair - base, tile_m, tile_n)
                                                        : nullptr;
            const Bf16* kr = k + (n / 16) * kPitch;
            const Bf16* vr = v + (n / 16) * kPitch;
            Float4 score{}, dp{}, ds{};
            Half4 kt[kDimTiles];
#pragma unroll
            for (int d = 0; d < kDimTiles; ++d) {
                const auto key = frag(kr, d);
                dot(q[d], key, score);
                if (d < retained) kt[d] = key;
                dot(dout[d], frag(vr, d), dp);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const bool valid = live & (1u << e);
                const float prob = valid ? exp2f(score[e] * (score_scale * kLog2E) - lse) : 0.f;
                ds[e] = valid ? prob * (dp[e] - delta) : 0.f;
                if (save) {
                    auto* dst = save + r + g * 16;
                    dst[e * kWave] = Bf16(prob);
                    dst[kPlane + e * kWave] = Bf16(ds[e]);
                }
            }
            const Half4 ds_a = bf16_prob(transpose_p(ds, g));
            const Bf16* packed_k = packed_row(f, 2 * Heads, n / 16);
#pragma unroll
            for (int d = 0; d < kDimTiles; ++d)
                dot(ds_a, d < retained ? transpose_dpp_from_lane(kt[d], source, r) : frag(packed_k, d),
                    acc[d]);
        }
    }
}

template <int Ways, bool Packed, int Heads, bool Bounds>
__device__ __forceinline__ void dq_tile(FactorParams<Heads, Bounds> f, QuerySpan span, int id,
                                        float score_scale) {
    const auto p = f.p;
    const int r = threadIdx.x % 16, g = threadIdx.x / 16;
    const int m = span.begin * kBlock + (id / Heads) * 16;
    const int h = id % Heads;
    const bool valid = !Bounds || m + r < p.q_len;
    const int row = h * p.q_len + (valid ? m + r : 0);
    Half4 q_frag[kDimTiles], do_frag[kDimTiles];
    Float4 acc[kDimTiles]{};
#pragma unroll
    for (int d = 0; d < kDimTiles; ++d) {
        q_frag[d] = load4(p.q + row * kDim + d * 16 + g * 4);
        do_frag[d] = load4(p.dout + row * kDim + d * 16 + g * 4);
    }
    const int c = f.cols(), bm = m / kBlock;
    const auto b = p.kv_blocks;
    const float lse = p.lse[row] == -INFINITY ? 0.f : p.lse[row];
    const float delta = p.delta[row];
    dq_write_factors<Ways, false, Packed>(f, q_frag, do_frag, h, m, r, g, b.index + bm * c,
                                          min(b.count[bm], c), lse, delta, span.base, score_scale, acc);
    dq_write_factors<Ways, true, Packed>(f, q_frag, do_frag, h, m, r, g, b.full_index + bm * c,
                                         min(b.full_count[bm], c), lse, delta, span.base, score_scale,
                                         acc);

    // Long rows split the block list between waves. Only wave zero writes dQ.
    static_assert(Ways == 1 || Ways == 2);
    if constexpr (Ways == 2) {
        __shared__ Float4 buf[kDimTiles][kWave];
        if (threadIdx.y) {
#pragma unroll
            for (int d = 0; d < kDimTiles; ++d)
                buf[d][threadIdx.x] = acc[d];
        }
        __syncthreads();
        if (!threadIdx.y) {
#pragma unroll
            for (int d = 0; d < kDimTiles; ++d)
                acc[d] += buf[d][threadIdx.x];
        }
        __syncthreads();
    }
    if (Ways == 1 || !threadIdx.y) {
#pragma unroll
        for (int d = 0; d < kDimTiles; ++d) {
            const auto grad = bf16_prob(transpose_p(acc[d] * score_scale, g));
            if (valid) store4(p.dq + row * kDim + d * 16 + g * 4, grad);
        }
    }
}

template <int Ways, bool Packed, int Heads, bool DefaultScale, bool Bounds>
__global__ __launch_bounds__(kWave* Ways) void dq_factors(FactorParams<Heads, Bounds> f) {
    const float scale = DefaultScale ? kDefaultScale : f.p.scale;
    const auto span = query_span(f);
    if (span.begin >= span.end) return;
    const int count = (span.end - span.begin) * 4 * Heads;
    for (int id = blockIdx.x; id < count; id += gridDim.x)
        dq_tile<Ways, Packed>(f, span, id, scale);
}

template <bool Recompute, bool Packed, bool Full, int Heads, bool Bounds>
__device__ __forceinline__ void dkv_read_factors(FactorParams<Heads, Bounds> f, bool value,
                                                 QuerySpan span, int h, int n, int r, int g,
                                                 const int* indices, int count, float score_scale,
                                                 Float4 (&acc0)[kDimTiles], Float4 (&acc1)[kDimTiles]) {
    const int c = f.cols();
    const int block_n = n / kBlock, tile_n = (n % kBlock) / 16;
    for (int i = 0; i < count; ++i) {
        const unsigned block_m = indices ? indices[i] : span.begin + i;
        if (block_m < unsigned(span.begin) || block_m >= unsigned(span.end)) continue;
        int pair = f.map[block_m * c + block_n];
        const unsigned micro = unsigned(pair) >> 16;
        if (!micro) continue;
        pair &= 65535;
        for (int tile_m = 0; tile_m < 4; ++tile_m) {
            const unsigned alive = (micro >> (4 * tile_m + tile_n)) & (Recompute ? 1u : 3u);
            if (!alive) continue;
            const int m = block_m * kBlock + tile_m * 16;
            if constexpr (Recompute) {
                const auto p = f.p;
                // Evaluate K Q^T and V dO^T in key order for the uncached tail.
                const int row = h * p.q_len + m;
                const int load_row = (Bounds && m + r >= p.q_len) ? 0 : row + r;
                const Bf16* kr = packed_row(f, 2 * Heads + 1, n / 16);
                const Bf16* vr = packed_row(f, 2 * Heads + 2, n / 16);
                Float4 score{}, dp{}, prob{}, ds{};
#pragma unroll 4
                for (int d = 0; d < kDimTiles; ++d) {
                    const int off = d * 16 + g * 4;
                    dot(frag(kr, d), load4(p.q + load_row * kDim + off), score);
                    dot(frag(vr, d), load4(p.dout + load_row * kDim + off), dp);
                }
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int j = g + 4 * e;
                    const bool live = visible<Packed, Full>(p, f.kv_len(), m + j, n + r);
                    if (live) {
                        const float lse = p.lse[row + j];
                        prob[e] =
                            exp2f(score[e] * (score_scale * kLog2E) - (lse == -INFINITY ? 0.f : lse));
                        ds[e] = prob[e] * (dp[e] - p.delta[row + j]);
                    }
                }
                const auto p_a = bf16_prob(transpose_p(prob, g));
                const auto ds_a = bf16_prob(transpose_p(ds, g));
                const Bf16* qp = packed_row(f, h, m / 16);
                const Bf16* dop = packed_row(f, Heads + h, m / 16);
#pragma unroll
                for (int d = 0; d < kDimTiles; ++d) {
                    dot(ds_a, frag(qp, d), acc0[d]);
                    dot(p_a, frag(dop, d), acc1[d]);
                }
            } else {
                // Each CTA computes one gradient for two adjacent key tiles.
                // Both tiles use the same Q (dK) or dO (dV) fragment.
                const Bf16* qp = packed_row(f, (value ? Heads : 0) + h, m / 16);
                Half4 a[2]{};
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    // Only live tiles were written. Redirect the load for an
                    // absent neighbor to the live tile, then keep a zero operand.
                    const bool present = alive & (1u << j);
                    const int col = tile_n + (present ? j : 1 - j);
                    const auto* buf = factor_tile(f, h, pair - span.base, tile_m, col);
                    const auto data = load4(buf + (value ? 0 : kPlane) + r * 16 + g * 4);
                    if (present) a[j] = data;
                }
#pragma unroll
                for (int d = 0; d < kDimTiles; ++d) {
                    auto v = frag(qp, d);
                    dot(a[0], v, acc0[d]);
                    dot(a[1], v, acc1[d]);
                }
            }
        }
    }
}

template <bool Recompute, bool Packed, int Heads, bool Bounds>
__device__ __forceinline__ void dkv_tile(FactorParams<Heads, Bounds> f, QuerySpan span, int id,
                                         float score_scale) {
    const auto p = f.p;
    const int r = threadIdx.x % 16, g = threadIdx.x / 16;
    const int wave = threadIdx.y;
    // The uncached tail instead computes dK and dV for one tile.
    const bool value = !Recompute && (id & 1);
    const int n = Recompute ? id * 16 : (id / 2) * 32;
    const int first_h = wave * kHeadChunk<Heads>;

    const int c = f.rows(), bn = n / kBlock;
    const auto b = p.q_blocks;
    Float4 acc0[kDimTiles]{}, acc1[kDimTiles]{};
    for (int h = first_h; h < first_h + kHeadChunk<Heads>; ++h) {
        // For a row slice, visit its compact interval directly. The same
        // map masks absent pairs without rescanning the full reverse lists.
        const bool walk = !Recompute && (span.begin || span.end != c);
        dkv_read_factors<Recompute, Packed, false>(
            f, value, span, h, n, r, g, walk ? nullptr : b.index + bn * c,
            walk ? span.end - span.begin : min(b.count[bn], c), score_scale, acc0, acc1);
        if (!walk)
            dkv_read_factors<Recompute, Packed, true>(f, value, span, h, n, r, g, b.full_index + bn * c,
                                                      min(b.full_count[bn], c), score_scale, acc0,
                                                      acc1);
    }
    const int stride = (Bounds ? f.cols() * kBlock : p.q_len) * kDim;
    // Each wave owns one or two Q heads. Exchange four feature tiles at a time
    // through LDS. The second batch starts from the exact FP32 sum of the first.
    __shared__ Float4 temp[2][kDkvWaves][kDkvWaves][kWave];
    const int lane = threadIdx.x;

#pragma unroll
    for (int i = 0; i < kDimTiles; i += kDkvWaves) {
        if (i) __syncthreads();
#pragma unroll
        for (int j = 0; j < kDkvWaves; ++j) {
            temp[0][wave][j][lane] = acc0[i + j];
            temp[1][wave][j][lane] = acc1[i + j];
        }
        __syncthreads();
        const int d = i + wave;
        const int pos = n * kDim + d * kWave * 4 + lane * 4;
        auto* partial0 = reinterpret_cast<Float4*>(p.partials + (value ? stride : 0) + pos);
        auto* partial1 = partial0 + (Recompute ? stride : 16 * kDim) / 4;
        Float4 sum0{}, sum1{};
        if (span.begin || (Heads < kGroup && f.head_slice)) {
            sum0 = *partial0;
            sum1 = *partial1;
        }
#pragma unroll
        for (int z = 0; z < kDkvWaves; ++z) {
            sum0 += temp[0][z][wave][lane];
            sum1 += temp[1][z][wave][lane];
        }
        if (span.end == c && (Heads == kGroup || f.head_slice == kGroup / Heads - 1)) {
            // In the tail, the second accumulator is dV for the same key.
            // Otherwise both accumulators target the same gradient, 16 keys apart.
            const int off = d * 16 + g * 4;
            auto* dst = value ? p.dv : p.dk;
            const int pitch = value ? p.v_stride : kDim;
            const float scale = value ? 1.f : score_scale;
            const auto grad0 = bf16_prob(transpose_p(sum0, g) * scale);
            const auto grad1 = bf16_prob(transpose_p(sum1, g) * (Recompute ? 1.f : scale));
            if (!Bounds || n + r < f.kv_len()) {
                store4(dst + (n + r) * pitch + off, grad0);
                if constexpr (Recompute) store4(p.dv + (n + r) * p.v_stride + off, grad1);
            }
            if constexpr (!Recompute) {
                if (!Bounds || n + r + 16 < f.kv_len()) store4(dst + (n + r + 16) * pitch + off, grad1);
            }
        } else {
            *partial0 = sum0;
            *partial1 = sum1;
        }
    }
    __syncthreads();
}

template <bool Recompute, bool Packed, int Heads, bool DefaultScale, bool Bounds>
__global__ __launch_bounds__(256) void dkv_factors(FactorParams<Heads, Bounds> f) {
    const float scale = DefaultScale ? kDefaultScale : f.p.scale;
    const auto span = query_span(f);
    if (span.begin >= span.end) return;
    for (int id = blockIdx.x; id < (Bounds ? f.cols() * 4 : f.p.q_len / 16); id += gridDim.x)
        dkv_tile<Recompute, Packed>(f, span, id, scale);
}

template <bool Packed, bool DefaultScale, int Heads, bool Bounds>
hipError_t launch_factors(FactorParams<Heads, Bounds> base, hipStream_t stream, const Bf16* out,
                          int64_t v_head_stride) {
    const int rows = base.rows(), cols = base.cols(), step = step_size<Heads>(cols, base.capacity);
    const int pairs = rows * cols;
    const int passes =
        pairs <= base.capacity ? 1 : std::min((pairs + step - 1) / step, kCachedSlices<Heads> + 1);
    hipLaunchKernelGGL((map_pairs<Packed, Heads, Bounds>), dim3(rows), dim3(256), 0, stream, base);

    // All groups share the mask. Reuse the same workspace on this stream.
    for (int kv = 0; kv < base.p.kv_heads; ++kv) {
        for (int head_slice = 0; head_slice < kGroup / Heads; ++head_slice) {
            auto f = base;
            f.head_slice = head_slice;
            auto& p = f.p;
            const int64_t row_offset = (int64_t(kv) * kGroup + head_slice * Heads) * p.q_len;
            const int64_t q_offset = row_offset * kDim;
            p.q += q_offset;
            p.dout += q_offset;
            p.dq += q_offset;
            p.lse += row_offset;
            p.k += int64_t(kv) * f.kv_len() * kDim;
            p.dk += int64_t(kv) * f.kv_len() * kDim;
            p.v += kv * v_head_stride;
            p.dv += kv * v_head_stride;
            // K and V are shared by both head slices.
            hipLaunchKernelGGL((pack_b<Heads, Bounds>),
                               dim3(std::max(rows, cols) * 4, 2 * Heads + (head_slice ? 0 : 2)),
                               dim3(256), 0, stream, f, out + q_offset);
            for (int i = 0; i < passes; ++i) {
                f.slice = i;
                // Limit the cost of idle launches while retaining enough CTAs
                // for the overflow path. Both kernels use grid-stride loops.
                // Later long slices have fewer Q rows and benefit from two waves per dQ tile.
                const bool late = Heads < kGroup && i >= 4;
                const int q_limit = Heads == kGroup ? 512 : (late ? 256 : 768);
                const int q_grid = i ? std::min(q_limit, rows * 4 * Heads) : rows * 4 * Heads;
                const int kv_grid = i ? std::min(late ? 128 : 512, cols * 4) : cols * 4;
                if (!late || i == kCachedSlices<Heads>) {
                    hipLaunchKernelGGL((dq_factors<1, Packed, Heads, DefaultScale, Bounds>),
                                       dim3(q_grid), dim3(kWave), 0, stream, f);
                } else if constexpr (Heads < kGroup) {
                    hipLaunchKernelGGL((dq_factors<2, Packed, Heads, DefaultScale, Bounds>),
                                       dim3(q_grid), dim3(kWave, 2), 0, stream, f);
                }
                if (i == kCachedSlices<Heads>) {
                    hipLaunchKernelGGL((dkv_factors<true, Packed, Heads, DefaultScale, Bounds>),
                                       dim3(kv_grid), dim3(kWave, kDkvWaves), 0, stream, f);
                } else {
                    hipLaunchKernelGGL((dkv_factors<false, false, Heads, DefaultScale, Bounds>),
                                       dim3(kv_grid), dim3(kWave, kDkvWaves), 0, stream, f);
                }
            }
        }
    }
    return hipGetLastError();
}

} // namespace qsa_backward

// FlexAttention-compatible backward for batched BF16 G8/D256 rows.
// The partial and full lists are unique, disjoint, and transposes of each
// other. Mask entries are used only for partial 64x64 blocks.
std::vector<at::Tensor> sparse_gqa_attention_backward(const at::Tensor& q, const at::Tensor& k,
                                                      const at::Tensor& v, const at::Tensor& out,
                                                      const at::Tensor& lse, const at::Tensor& dout,
                                                      const std::vector<at::Tensor>& kv_blocks,
                                                      const std::vector<at::Tensor>& q_blocks,
                                                      const at::Tensor& mask, double scale) {
    using namespace qsa_backward;
    TORCH_CHECK(q.is_cuda() && q.dim() == 4 && q.size(0) > 0 && q.size(3) == kDim && q.size(1) > 0 &&
                    q.size(1) % kGroup == 0,
                "q must have shape [B, 8 * Hkv, S, 256] with positive B and Hkv");
    TORCH_CHECK(k.dim() == 4, "k must be [B, Hkv, Sk, 256]");
    const int64_t batches = q.size(0), heads = q.size(1), q_len = q.size(2), kv_len = k.size(2);
    const int64_t kv_heads = heads / kGroup;
    TORCH_CHECK(q_len > 0 && q_len <= kMaxLength && kv_len > 0 && kv_len <= kMaxLength,
                "QSA backward requires Q and KV lengths in [1, 16384]");
    TORCH_CHECK(std::isfinite(static_cast<float>(scale)), "scale must be finite in FP32");
    const int64_t rows = (q_len + kBlock - 1) / kBlock;
    const int64_t cols = (kv_len + kBlock - 1) / kBlock;
    const bool aligned_square = q_len == kv_len && q_len % kBlock == 0;
    const auto check = [&](const at::Tensor& x, at::ScalarType dtype, const char* name,
                           size_t alignment = 16) {
        TORCH_CHECK(x.device() == q.device() && x.scalar_type() == dtype &&
                        reinterpret_cast<uintptr_t>(x.data_ptr()) % alignment == 0,
                    name, " has an unsupported device, dtype or alignment");
    };
    const auto contiguous = [&](const at::Tensor& x, at::IntArrayRef shape, at::ScalarType dtype,
                                const char* name) {
        check(x, dtype, name);
        TORCH_CHECK(x.sizes() == shape && x.is_contiguous(), name,
                    " has an unsupported shape or stride");
    };
    contiguous(q, {batches, heads, q_len, kDim}, at::kBFloat16, "q");
    contiguous(k, {batches, kv_heads, kv_len, kDim}, at::kBFloat16, "k");
    contiguous(out, q.sizes(), at::kBFloat16, "out");
    contiguous(dout, q.sizes(), at::kBFloat16, "dout");
    contiguous(lse, {batches, heads, q_len}, at::kFloat, "lse");
    check(v, at::kBFloat16, "v");
    TORCH_CHECK(v.sizes() == k.sizes() && (v.is_contiguous() || v.transpose(1, 2).is_contiguous()),
                "v must be [B, Hkv, S, 256] with contiguous or token-major storage");
    // Intra-sample device offsets are 32-bit. Batch and head offsets on the host are 64-bit.
    TORCH_CHECK(heads <= std::numeric_limits<int>::max() &&
                    v.stride(2) <= std::numeric_limits<int>::max() / kv_len,
                "V token stride or head count exceeds the kernel index range");
    const bool bitpacked = mask.scalar_type() == at::kByte;
    check(mask, bitpacked ? at::kByte : at::kBool, "mask");
    const int64_t mask_size = q_len * (bitpacked ? (kv_len + 7) / 8 : kv_len);
    TORCH_CHECK(mask.is_contiguous() &&
                    (mask.numel() == mask_size || mask.numel() == batches * mask_size),
                "mask requires one shared or B contiguous per-sample masks");
    if (bitpacked) {
        TORCH_CHECK(mask.dim() == 3 && mask.size(1) == q_len && mask.size(2) == (kv_len + 7) / 8,
                    "bitpacked mask must be uint8 [B or 1, Sq, ceil(Sk/8)]");
    }
    // KV lists have one row per query block. Reverse lists swap the two axes.
    const auto check_blocks = [&](const std::vector<at::Tensor>& blocks, int64_t count, int64_t width) {
        TORCH_CHECK(blocks.size() == 4,
                    "block metadata requires (count, index, full_count, full_index)");
        const auto size = blocks[0].numel();
        TORCH_CHECK(size == count || size == batches * count,
                    "expected shared or per-sample 64-token block counts");
        for (size_t i = 0; i < blocks.size(); ++i) {
            check(blocks[i], at::kInt, "block metadata", alignof(int));
            TORCH_CHECK(blocks[i].is_contiguous() && blocks[i].numel() == size * (i % 2 ? width : 1),
                        "block metadata does not match the Q x KV block grid");
        }
        return size == count;
    };
    const bool shared = check_blocks(kv_blocks, rows, cols);
    TORCH_CHECK(shared == check_blocks(q_blocks, cols, rows),
                "both block directions must cover the same batch");
    const auto block_view = [&](const std::vector<at::Tensor>& blocks, int64_t b, int64_t count) {
        const auto row = shared ? 0 : b * count;
        const auto index = shared ? 0 : b * rows * cols;
        return SparseBlocks{blocks[0].data_ptr<int>() + row, blocks[1].data_ptr<int>() + index,
                            blocks[2].data_ptr<int>() + row, blocks[3].data_ptr<int>() + index};
    };
    at::hip::HIPGuardMasqueradingAsCUDA guard{static_cast<char>(q.get_device())};
    hipDeviceProp_t properties{};
    C10_HIP_CHECK(hipGetDeviceProperties(&properties, q.get_device()));
    const std::string arch(properties.gcnArchName);
    TORCH_CHECK(arch.compare(0, 6, "gfx938") == 0 || arch.compare(0, 6, "gfx936") == 0,
                "QSA backward supports gfx936 and gfx938");
    const auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
    const bool short_seq = std::max(q_len, kv_len) <= kShortLength;
    const int width = short_seq ? kGroup : kGroup / 2;
    // Size scratch from the longer axis to avoid unnecessary recomputation
    // on tall grids, bounded by the number of actual pairs.
    const int capacity = std::min(rows * cols, std::max(rows, cols) * (short_seq ? 10 : 8));
    auto dq = at::empty_like(q);
    auto dk = at::empty_like(k);
    auto dv = at::empty_strided(v.sizes(), v.strides(), v.options());
    auto delta = at::empty({width * q_len}, lse.options());
    auto map = at::empty({rows * cols + 1 + 2 * (rows + 1)}, kv_blocks[0].options());
    auto packed = at::empty({(2 * width * rows + 3 * cols) * 4 * kPitch}, q.options());
    // A pair of BF16 factors occupies one FP32 slot. Short sequences reuse the
    // tail for partials only when split, long sequences carry them across batches.
    const auto slots = int64_t(width) * capacity * kBlock * kBlock;
    const auto sums = 2 * cols * kBlock * kDim;
    auto scratch = at::empty({slots + (short_seq ? 0 : sums)}, lse.options());
    auto* partials = scratch.data_ptr<float>() + (scratch.numel() - sums);
    // Reuse one sample's workspace on the current stream. No device-wide
    // synchronization, Python loop or per-sample allocations are needed.
    const int64_t mask_stride = mask.numel() == mask_size ? 0 : mask_size;

    // One pipeline for all shapes. Compile out tail predicates and keep
    // the usual scale constant for aligned square inputs.
    const auto run = [&](auto size, auto use_default, auto bounds) {
        constexpr bool Bounds = decltype(bounds)::value;
        constexpr bool DefaultScale = decltype(use_default)::value;
        constexpr int Heads = decltype(size)::value;
        for (int64_t b = 0; b < batches; ++b) {
            const int64_t q_base = b * heads * q_len * kDim;
            const int64_t k_base = b * kv_heads * kv_len * kDim;
            const Params p{q.data_ptr<Bf16>() + q_base,
                           k.data_ptr<Bf16>() + k_base,
                           v.data_ptr<Bf16>() + k_base,
                           dout.data_ptr<Bf16>() + q_base,
                           lse.data_ptr<float>() + b * heads * q_len,
                           delta.data_ptr<float>(),
                           static_cast<const uint8_t*>(mask.data_ptr()) + b * mask_stride,
                           dq.data_ptr<Bf16>() + q_base,
                           dk.data_ptr<Bf16>() + k_base,
                           dv.data_ptr<Bf16>() + k_base,
                           partials,
                           block_view(kv_blocks, b, rows),
                           block_view(q_blocks, b, cols),
                           int(q_len),
                           int(kv_heads),
                           int(v.stride(2)),
                           float(scale)};
            FactorParams<Heads, Bounds> f{p, map.data_ptr<int>(),
                                          reinterpret_cast<Bf16*>(scratch.data_ptr<float>()),
                                          packed.data_ptr<Bf16>(), capacity};
            f.kv_length = int(kv_len);
            const auto* output = out.data_ptr<Bf16>() + q_base;
            const auto status =
                bitpacked
                    ? launch_factors<true, DefaultScale>(f, stream.stream(), output, v.stride(1))
                    : launch_factors<false, DefaultScale>(f, stream.stream(), output, v.stride(1));
            C10_HIP_CHECK(status);
        }
    };
    const auto dispatch = [&](auto size) {
        if (!aligned_square)
            run(size, std::false_type{}, std::true_type{});
        else if (scale == kDefaultScale)
            run(size, std::true_type{}, std::false_type{});
        else
            run(size, std::false_type{}, std::false_type{});
    };
    if (short_seq) {
        dispatch(std::integral_constant<int, kGroup>{});
    } else {
        dispatch(std::integral_constant<int, kGroup / 2>{});
    }
    return {dq, dk, dv};
}
