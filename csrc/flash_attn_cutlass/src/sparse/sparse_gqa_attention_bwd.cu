// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include "sparse_attention.h"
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
// GQA stays 8:1. The batch width controls how much scratch is live at once.
constexpr int kGroup = 8;
constexpr int kShortLength = 8192;
constexpr int kMaxBlocks = kMaxLength / kBlock;
// A 16-bit ordinal is enough even for all 256*256 pairs. Empty
// descriptors use zero live bits so ordinal 65535 remains representable.
static_assert(kMaxBlocks * kMaxBlocks <= 65536);

constexpr float kLog2E = 1.4426950408889634f;
constexpr float kScale = 0.0625f;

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
    int length;
    int kv_heads;
    int v_stride;
};

__device__ __forceinline__ Half4 load4(const Bf16* base) {
    return *reinterpret_cast<const Half4*>(base);
}

__device__ __forceinline__ void store4(Bf16* base, Half4 value) {
    *reinterpret_cast<Half4*>(base) = value;
}

// Each lane holds scores for four columns separated by four keys.
template <bool Packed>
__device__ __forceinline__ unsigned active_scores(const Params& p, int m, int n, int r, int g) {
    if constexpr (Packed) {
        // 16 consecutive keys start at an aligned byte pair. The MMAC
        // scores of this lane use bits g, g+4, g+8 and g+12.
        const auto* words = reinterpret_cast<const uint16_t*>(p.mask);
        const unsigned word = words[(m + r) * (p.length / 16) + n / 16] >> g;
        return (word & 1u) | ((word >> 3) & 2u) | ((word >> 6) & 4u) | ((word >> 9) & 8u);
    }
    unsigned bits = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e)
        bits |= unsigned(p.mask[(m + r) * p.length + n + g + 4 * e] != 0) << e;
    return bits;
}

// Factors use key-major order so dK/dV loads four query values with one
// aligned vector read. Each tile holds P then dS in separate BF16 planes.
template <int Heads> struct FactorParams {
    Params p;
    int* map;
    Bf16* factors;
    Bf16* transposed;
    int capacity;
    int slice = 0;
    int base = 0;
    int batch = 0;
};

// Recompute slice boundaries from the current counts on every Graph replay.
// Leave c-1 slots for a query row crossing a boundary. With all eight
// heads resident, the last c slots can hold FP32 partials between slices.
// In the long path these sums must survive a batch change and live separately.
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
template <int Heads> __device__ __forceinline__ QuerySpan query_span(FactorParams<Heads> f) {
    const int c = f.p.length / kBlock;
    const int* meta = f.map + c * c;
    const int pairs = meta[0];
    if (pairs <= f.capacity) return {0, f.slice ? 0 : c, 0};
    const int step = step_size<Heads>(c, f.capacity);
    if (f.slice * step >= pairs) return {0, 0, 0};
    const int* a = meta + 1 + 2 * f.slice;
    return {f.slice ? a[0] : 0,
            (f.slice == kCachedSlices<Heads> || (f.slice + 1) * step >= pairs) ? c : a[2],
            f.slice ? a[1] : 0};
}

// One bit per 16x16 tile. Reverse and forward passes consult the same map.
template <bool Packed, int Heads>
__device__ __forceinline__ unsigned live_tiles(FactorParams<Heads> f, int row, int col, int lane) {
    const int offset = (row * kBlock + lane) * f.p.length + col * kBlock;
    const auto* bits = f.p.mask + (Packed ? offset / 8 : offset);
    unsigned live = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        bool any;
        if constexpr (Packed) {
            any = reinterpret_cast<const uint16_t*>(bits)[j] != 0;
        } else {
            uint4 b = reinterpret_cast<const uint4*>(bits)[j];
            any = (b.x | b.y | b.z | b.w) != 0;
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

template <bool Packed, int Heads>
__global__ __launch_bounds__(256) void map_pairs(FactorParams<Heads> f) {
    const int row = blockIdx.x, c = f.p.length / kBlock;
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
        if (row == c - 1) f.map[c * c] = end;
        const int bucket = end / step;
        if (bucket != offset / step) {
            f.map[c * c + 1 + 2 * bucket] = row + 1;
            f.map[c * c + 2 + 2 * bucket] = end;
        }
    }
    // A padded query block often points at a single sentinel key. Elide it
    // only if every upstream gradient bit in every head of this block is zero.
    if (Heads < kGroup && partial == 1 && !full) {
        unsigned v = 0;
        const auto* x = reinterpret_cast<const uint4*>(f.p.dout + row * kBlock * kDim);
        for (int h = 0; h < f.p.kv_heads * kGroup; ++h) {
            for (int i = threadIdx.x; i < kBlock * kDim / 8; i += 256) {
                auto a = x[h * f.p.length * kDim / 8 + i];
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
template <int Heads>
__device__ __forceinline__ Bf16* packed_row(FactorParams<Heads> f, int slot, int tile) {
    return f.transposed + (slot * (f.p.length / 16) + tile) * kPitch + (threadIdx.x % kWave) * 8;
}

// Prepack the reused B operand in the wave's native MMAC lane layout.
template <int Heads>
__global__ __launch_bounds__(256) void pack_b(FactorParams<Heads> f, const Bf16* output) {
    const auto p = f.p;
    const int kind = blockIdx.y < 2 * Heads ? blockIdx.y / Heads : 2 + (blockIdx.y - 2 * Heads);
    const int h = kind < 2 ? blockIdx.y % Heads : 0;
    const Bf16* src = kind == 0 ? p.q : kind == 1 ? p.dout : kind == 2 ? p.k : p.v;
    const int row = blockIdx.x, lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;
    const int stride = kind == 3 ? p.v_stride : kDim;
    const int head_offset = h * p.length * kDim;
    // Compute DELTA while dO is already in registers. The four waves
    // cover disjoint feature columns of the same 16 query rows.
    __shared__ float partial[4][16];
    if (kind < 3) {
        float sum = 0.f;
        const Bf16* in = src + head_offset + (row * 16 + lane / 4) * stride + lane % 4 * 4;
        Bf16* out = packed_row(f, kind * Heads + h, row);
        for (int i = wave; i < kDimTiles / 2; i += 4) {
            const int d = i * 2;
            auto x = load4(in + d * 16), y = load4(in + d * 16 + 16);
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
            if (threadIdx.x < 16) {
                const int t = threadIdx.x;
                p.delta[h * p.length + row * 16 + t] =
                    (partial[0][t] + partial[1][t]) + (partial[2][t] + partial[3][t]);
            }
        }
    }
    if (kind >= 2) {
        const Bf16* in = src + (row * 16 + lane % 16) * stride + lane / 16 * 4;
        const int slot = 2 * Heads + kind - 1;
        Bf16* out = packed_row(f, slot, row);
        for (int i = wave; i < kDimTiles / 2; i += 4) {
            const int d = i * 2;
            auto a = load4(in + d * 16), b = load4(in + d * 16 + 16);
            *reinterpret_cast<Half8*>(out + i * kWave * 8) =
                __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7);
        }
    }
}

// A factor tile has two 16x16 BF16 planes, P followed by dS.
constexpr int kPlane = 16 * 16;
template <int Heads>
__device__ __forceinline__ Bf16* factor_tile(FactorParams<Heads> f, int head, int pair, int m, int n) {
    const int tile = ((pair - f.base) * Heads + head) * 16 + m * 4 + n;
    return f.factors + tile * 2 * kPlane;
}

template <int Ways, bool Full, bool Packed, int Heads>
__device__ __forceinline__ void dq_write_factors(FactorParams<Heads> f, const Half4 (&q)[kDimTiles],
                                                 const Half4 (&dout)[kDimTiles], int h, int m, int r,
                                                 int g, const int* indices, int count, float lse,
                                                 float delta, Float4 (&acc)[kDimTiles]) {
    const auto p = f.p;
    const int c = p.length / kBlock;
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
            unsigned live = 15;
            if constexpr (!Full) live = active_scores<Packed>(p, m, n, r, g);
            Bf16* save =
                f.slice < kCachedSlices<Heads> ? factor_tile(f, h, pair, tile_m, tile_n) : nullptr;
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
                const bool valid = Full || (live & (1u << e));
                const float prob = valid ? exp2f(score[e] * (kScale * kLog2E) - lse) : 0.f;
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

template <int Ways, bool Packed, int Heads>
__device__ __forceinline__ void dq_tile(FactorParams<Heads> f, QuerySpan span, int id) {
    const auto p = f.p;
    const int r = threadIdx.x % 16, g = threadIdx.x / 16;
    const int m = span.begin * kBlock + (id / Heads) * 16;
    const int h = id % Heads;
    f.base = span.base;
    const int row = h * p.length + m + r;
    Half4 q_frag[kDimTiles], do_frag[kDimTiles];
    Float4 acc[kDimTiles]{};
#pragma unroll
    for (int d = 0; d < kDimTiles; ++d) {
        q_frag[d] = load4(p.q + row * kDim + d * 16 + g * 4);
        do_frag[d] = load4(p.dout + row * kDim + d * 16 + g * 4);
    }
    const int c = p.length / kBlock, bm = m / kBlock;
    const auto b = p.kv_blocks;
    const float lse = p.lse[row] == -INFINITY ? 0.f : p.lse[row];
    const float delta = p.delta[row];
    dq_write_factors<Ways, false, Packed>(f, q_frag, do_frag, h, m, r, g, b.index + bm * c,
                                          min(b.count[bm], c), lse, delta, acc);
    dq_write_factors<Ways, true, Packed>(f, q_frag, do_frag, h, m, r, g, b.full_index + bm * c,
                                         min(b.full_count[bm], c), lse, delta, acc);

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
        for (int d = 0; d < kDimTiles; ++d)
            store4(p.dq + row * kDim + d * 16 + g * 4, bf16_prob(transpose_p(acc[d] * kScale, g)));
    }
}

template <int Ways, bool Packed, int Heads>
__global__ __launch_bounds__(kWave* Ways) void dq_factors(FactorParams<Heads> f) {
    const auto span = query_span(f);
    if (span.begin >= span.end) return;
    const int count = (span.end - span.begin) * 4 * Heads;
    for (int id = blockIdx.x; id < count; id += gridDim.x)
        dq_tile<Ways, Packed>(f, span, id);
}

template <bool Recompute, bool Packed, bool Full, int Heads>
__device__ __forceinline__ void
dkv_read_factors(FactorParams<Heads> f, bool value, QuerySpan span, int h, int n, int r, int g,
                 const int* indices, int count, Float4 (&acc0)[kDimTiles], Float4 (&acc1)[kDimTiles]) {
    const int c = f.p.length / kBlock;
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
                const int row = h * p.length + m;
                const Bf16* kr = packed_row(f, 2 * Heads + 1, n / 16);
                const Bf16* vr = packed_row(f, 2 * Heads + 2, n / 16);
                Float4 score{}, dp{}, prob{}, ds{};
#pragma unroll 4
                for (int d = 0; d < kDimTiles; ++d) {
                    const int off = d * 16 + g * 4;
                    dot(frag(kr, d), load4(p.q + (row + r) * kDim + off), score);
                    dot(frag(vr, d), load4(p.dout + (row + r) * kDim + off), dp);
                }
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int j = g + 4 * e;
                    const int addr = (m + j) * p.length + n + r;
                    bool live =
                        Full || (Packed ? (p.mask[addr >> 3] & (1u << (addr & 7))) : p.mask[addr]);
                    const float lse = p.lse[row + j];
                    if (live) {
                        prob[e] = exp2f(score[e] * (kScale * kLog2E) - (lse == -INFINITY ? 0.f : lse));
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
                    const auto* buf = factor_tile(f, h, pair, tile_m, col);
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

template <bool Recompute, bool Packed, int Heads>
__device__ __forceinline__ void dkv_tile(FactorParams<Heads> f, QuerySpan span, int id) {
    const auto p = f.p;
    const int r = threadIdx.x % 16, g = threadIdx.x / 16;
    const int wave = threadIdx.y;
    // The uncached tail instead computes dK and dV for one tile.
    const bool value = !Recompute && (id & 1);
    const int n = Recompute ? id * 16 : (id / 2) * 32;
    const int first_h = wave * kHeadChunk<Heads>;

    f.base = span.base;
    const int c = p.length / kBlock, bn = n / kBlock;
    const auto b = p.q_blocks;
    Float4 acc0[kDimTiles]{}, acc1[kDimTiles]{};
    for (int h = first_h; h < first_h + kHeadChunk<Heads>; ++h) {
        // For a row slice, visit its compact interval directly. The same
        // map masks absent pairs without rescanning the full reverse lists.
        const bool walk = !Recompute && (span.begin || span.end != c);
        dkv_read_factors<Recompute, Packed, false>(
            f, value, span, h, n, r, g, walk ? nullptr : b.index + bn * c,
            walk ? span.end - span.begin : min(b.count[bn], c), acc0, acc1);
        if (!walk)
            dkv_read_factors<Recompute, Packed, true>(f, value, span, h, n, r, g, b.full_index + bn * c,
                                                      min(b.full_count[bn], c), acc0, acc1);
    }
    const int stride = p.length * kDim;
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
        if (span.begin || (Heads < kGroup && f.batch)) {
            sum0 = *partial0;
            sum1 = *partial1;
        }
#pragma unroll
        for (int z = 0; z < kDkvWaves; ++z) {
            sum0 += temp[0][z][wave][lane];
            sum1 += temp[1][z][wave][lane];
        }
        if (span.end == c && (Heads == kGroup || f.batch == kGroup / Heads - 1)) {
            // In the tail, the second accumulator is dV for the same key.
            // Otherwise both accumulators target the same gradient, 16 keys apart.
            const int off = d * 16 + g * 4;
            auto* dst = value ? p.dv : p.dk;
            const int pitch = value ? p.v_stride : kDim;
            const float scale = value ? 1.f : kScale;
            store4(dst + (n + r) * pitch + off, bf16_prob(transpose_p(sum0, g) * scale));
            if constexpr (Recompute)
                store4(p.dv + (n + r) * p.v_stride + off, bf16_prob(transpose_p(sum1, g)));
            else
                store4(dst + (n + r + 16) * pitch + off, bf16_prob(transpose_p(sum1, g) * scale));
        } else {
            *partial0 = sum0;
            *partial1 = sum1;
        }
    }
    __syncthreads();
}

template <bool Recompute, bool Packed, int Heads>
__global__ __launch_bounds__(256) void dkv_factors(FactorParams<Heads> f) {
    const auto span = query_span(f);
    if (span.begin >= span.end) return;
    for (int id = blockIdx.x; id < f.p.length / 16; id += gridDim.x)
        dkv_tile<Recompute, Packed>(f, span, id);
}

template <bool Packed, int Heads>
hipError_t launch_factors(FactorParams<Heads> base, hipStream_t stream, const Bf16* out) {
    const int c = base.p.length / kBlock, step = step_size<Heads>(c, base.capacity);
    const int passes =
        c * c <= base.capacity ? 1 : std::min((c * c + step - 1) / step, kCachedSlices<Heads> + 1);
    hipLaunchKernelGGL((map_pairs<Packed, Heads>), dim3(c), dim3(256), 0, stream, base);

    // All groups share the mask. Reuse the same workspace on this stream.
    for (int kv = 0; kv < base.p.kv_heads; ++kv) {
        for (int batch = 0; batch < kGroup / Heads; ++batch) {
            auto f = base;
            f.batch = batch;
            auto& p = f.p;
            const int row_offset = (kv * kGroup + batch * Heads) * p.length;
            const int q_offset = row_offset * kDim;
            p.q += q_offset;
            p.dout += q_offset;
            p.dq += q_offset;
            p.lse += row_offset;
            p.k += kv * p.length * kDim;
            p.dk += kv * p.length * kDim;
            p.v += kv * kDim;
            p.dv += kv * kDim;
            // K and V are shared by both batches.
            hipLaunchKernelGGL((pack_b<Heads>), dim3(p.length / 16, 2 * Heads + (batch ? 0 : 2)),
                               dim3(256), 0, stream, f, out + q_offset);
            for (int i = 0; i < passes; ++i) {
                f.slice = i;
                // Limit the cost of idle launches while retaining enough CTAs
                // for the overflow path. Both kernels use grid-stride loops.
                // Later long slices have fewer Q rows and benefit from two waves per dQ tile.
                const bool late = Heads < kGroup && i >= 4;
                const int q_limit = Heads == kGroup ? 512 : (late ? 256 : 768);
                const int q_grid = i ? std::min(q_limit, c * 4 * Heads) : c * 4 * Heads;
                const int kv_grid = i ? std::min(late ? 128 : 512, p.length / 16) : p.length / 16;
                if (!late || i == kCachedSlices<Heads>) {
                    hipLaunchKernelGGL((dq_factors<1, Packed, Heads>), dim3(q_grid), dim3(kWave), 0,
                                       stream, f);
                } else if constexpr (Heads < kGroup) {
                    hipLaunchKernelGGL((dq_factors<2, Packed, Heads>), dim3(q_grid), dim3(kWave, 2), 0,
                                       stream, f);
                }
                if (i == kCachedSlices<Heads>) {
                    hipLaunchKernelGGL((dkv_factors<true, Packed, Heads>), dim3(p.length / 16),
                                       dim3(kWave, kDkvWaves), 0, stream, f);
                } else {
                    hipLaunchKernelGGL((dkv_factors<false, false, Heads>), dim3(kv_grid),
                                       dim3(kWave, kDkvWaves), 0, stream, f);
                }
            }
        }
    }
    return hipGetLastError();
}

} // namespace qsa_backward

// FlexAttention-compatible backward for packed B=1 BF16 G8/D256 rows.
// The partial and full lists are unique, disjoint, and transposes of each
// other. Mask entries are used only for partial 64x64 blocks.
std::vector<at::Tensor> sparse_gqa_attention_backward(const at::Tensor& q, const at::Tensor& k,
                                                      const at::Tensor& v, const at::Tensor& out,
                                                      const at::Tensor& lse, const at::Tensor& dout,
                                                      const std::vector<at::Tensor>& kv_blocks,
                                                      const std::vector<at::Tensor>& q_blocks,
                                                      const at::Tensor& mask) {
    using namespace qsa_backward;
    TORCH_CHECK(q.is_cuda() && q.dim() == 4 && q.size(0) == 1 && q.size(3) == kDim &&
                    (q.size(1) == 8 || q.size(1) == 16),
                "q must be a GPU tensor of shape [1, 8 or 16, S, 256]");
    const int64_t length = q.size(2);
    const int64_t heads = q.size(1);
    const int64_t kv_heads = heads / kGroup;
    TORCH_CHECK(length >= kBlock && length <= kMaxLength && length % kBlock == 0,
                "QSA backward requires S divisible by 64 and at most 16384");
    const int64_t coarse = length / kBlock;
    const auto check = [&](const at::Tensor& x, at::ScalarType dtype, const char* name) {
        TORCH_CHECK(x.device() == q.device() && x.scalar_type() == dtype &&
                        reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
                    name, " has an unsupported device, dtype or alignment");
    };
    const auto contiguous = [&](const at::Tensor& x, at::IntArrayRef shape, at::ScalarType dtype,
                                const char* name) {
        check(x, dtype, name);
        TORCH_CHECK(x.sizes() == shape && x.is_contiguous(), name,
                    " has an unsupported shape or stride");
    };
    contiguous(q, {1, heads, length, kDim}, at::kBFloat16, "q");
    contiguous(k, {1, kv_heads, length, kDim}, at::kBFloat16, "k");
    contiguous(out, q.sizes(), at::kBFloat16, "out");
    contiguous(dout, q.sizes(), at::kBFloat16, "dout");
    contiguous(lse, {1, heads, length}, at::kFloat, "lse");
    check(v, at::kBFloat16, "v");
    TORCH_CHECK(v.sizes() == k.sizes() && v.stride(1) == kDim && v.stride(2) == kv_heads * kDim &&
                    v.stride(3) == 1,
                "v must use [1, Hkv, S, 256] with token-major storage");
    const bool bitpacked = mask.scalar_type() == at::kByte;
    if (bitpacked) {
        contiguous(mask, {1, length, length / 8}, at::kByte, "bitpacked mask");
    } else {
        check(mask, at::kBool, "mask");
        TORCH_CHECK(mask.is_contiguous() && mask.numel() == length * length,
                    "mask must be contiguous bool with S*S entries or uint8 [1,S,S/8]");
    }
    const auto block_view = [&](const std::vector<at::Tensor>& blocks) {
        TORCH_CHECK(blocks.size() == 4,
                    "block metadata requires (count, index, full_count, full_index)");
        for (size_t i = 0; i < blocks.size(); ++i) {
            check(blocks[i], at::kInt, "block metadata");
            TORCH_CHECK(blocks[i].is_contiguous() &&
                            blocks[i].numel() == (i % 2 ? coarse * coarse : coarse),
                        "block metadata does not match the 64-token block grid");
        }
        return SparseBlocks{blocks[0].data_ptr<int>(), blocks[1].data_ptr<int>(),
                            blocks[2].data_ptr<int>(), blocks[3].data_ptr<int>()};
    };
    const auto kv = block_view(kv_blocks), reverse = block_view(q_blocks);
    at::hip::HIPGuardMasqueradingAsCUDA guard{static_cast<char>(q.get_device())};
    hipDeviceProp_t properties{};
    C10_HIP_CHECK(hipGetDeviceProperties(&properties, q.get_device()));
    const std::string arch(properties.gcnArchName);
    TORCH_CHECK(arch.compare(0, 6, "gfx938") == 0 || arch.compare(0, 6, "gfx936") == 0,
                "QSA backward supports gfx936 and gfx938");
    const auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
    const bool short_seq = length <= kShortLength;
    const int width = short_seq ? kGroup : kGroup / 2;
    const int capacity = coarse * std::min<int64_t>(short_seq ? 10 : 8, coarse);
    auto dq = at::empty_like(q);
    auto dk = at::empty_like(k);
    auto dv = at::empty_strided(v.sizes(), v.strides(), v.options());
    auto delta = at::empty({width * length}, lse.options());
    auto map = at::empty({coarse * coarse + 1 + 2 * (coarse + 1)}, kv_blocks[0].options());
    auto packed = at::empty({(2 * width + 3) * (length / 16) * kPitch}, q.options());
    // A pair of BF16 factors occupies one FP32 slot. Short sequences reuse the
    // tail for partials only when split, long sequences carry them across batches.
    const auto slots = int64_t(width) * capacity * kBlock * kBlock;
    const auto sums = 2 * length * kDim;
    auto scratch = at::empty({slots + (short_seq ? 0 : sums)}, lse.options());
    auto* partials = scratch.data_ptr<float>() + (scratch.numel() - sums);
    const Params p{q.data_ptr<Bf16>(),
                   k.data_ptr<Bf16>(),
                   v.data_ptr<Bf16>(),
                   dout.data_ptr<Bf16>(),
                   lse.data_ptr<float>(),
                   delta.data_ptr<float>(),
                   static_cast<const uint8_t*>(mask.data_ptr()),
                   dq.data_ptr<Bf16>(),
                   dk.data_ptr<Bf16>(),
                   dv.data_ptr<Bf16>(),
                   partials,
                   kv,
                   reverse,
                   int(length),
                   int(kv_heads),
                   int(kv_heads * kDim)};
    auto run = [&](auto size) {
        constexpr int Heads = decltype(size)::value;
        const FactorParams<Heads> f{p, map.data_ptr<int>(),
                                    reinterpret_cast<Bf16*>(scratch.data_ptr<float>()),
                                    packed.data_ptr<Bf16>(), capacity};
        return bitpacked ? launch_factors<true>(f, stream.stream(), out.data_ptr<Bf16>())
                         : launch_factors<false>(f, stream.stream(), out.data_ptr<Bf16>());
    };
    C10_HIP_CHECK(short_seq ? run(std::integral_constant<int, kGroup>{})
                            : run(std::integral_constant<int, kGroup / 2>{}));
    return {dq, dk, dv};
}
