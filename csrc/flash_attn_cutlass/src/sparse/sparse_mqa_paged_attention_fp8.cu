// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include "sparse_attention.h"
#include <climits>
#include <type_traits>

namespace {
namespace msa2 {
using namespace sparse_attention_detail::mmac;
using BF = c10::BFloat16;
using U4 = __attribute__((vector_size(16))) uint32_t;
constexpr int Page = 16, D = 256, V = 192;

constexpr int kBlocks = 128, kParts = 8, kWideParts = 6, kDecodeParts = 32;
constexpr int kLargeHeadParts = 16;
constexpr int kPackHeads = 4;  // Q preprocessing only
constexpr int kPageBytes = Page * D;

// MSA2 loads one token across four lanes, unlike the contiguous GQA reader.
__device__ __forceinline__ int value_lane(int r, int g) {
    return (r >> 2) * 16 + 4 * (r & 3) + g;
}

// page_ids is a sorted resident list, not a dense logical-to-physical table.
// Pack the slot and the inclusive causal end into one int, once per query/block.
template <bool Packed>
__device__ __forceinline__ void map_blocks(const int* blocks, int64_t stride, const int64_t* pos,
                                           const int* ids, int n, int k, int count, int* mapped) {
    // Stage short sorted page lists before the first bounds return.
    // Decode usually needs only one ID per thread. Larger tables retain
    // the binary search without a fixed capacity constraint.
    constexpr int max_ids = 4 * kBlocks;
    __shared__ unsigned resident[max_ids];
    const bool staged = !Packed && n <= max_ids;
    if (staged) {
        int t = threadIdx.x;
        resident[t] = t < n ? unsigned(ids[t]) : UINT_MAX;
        if (n > kBlocks) {
#pragma unroll
            for (int offset = kBlocks; offset < max_ids; offset += kBlocks) {
                int j = t + offset;
                resident[j] = j < n ? unsigned(ids[j]) : UINT_MAX;
            }
        }
        __syncthreads();
    }
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int row = i / k, b = blocks[row * stride + i % k];
    int64_t position = pos[row];
    int result = -1;
    if (b >= 0 && position >= int64_t(b) * Page) {
        int64_t end = position - int64_t(b) * Page;
        int l = 0;
        bool found = false;
        if (staged) {
            if (n > kBlocks) {
                if (resident[2 * kBlocks] <= unsigned(b)) l += 2 * kBlocks;
                if (resident[l + kBlocks] <= unsigned(b)) l += kBlocks;
            }
#pragma unroll
            for (int step = kBlocks / 2; step > 0; step >>= 1)
                if (resident[l + step] <= unsigned(b)) l += step;
            found = resident[l] == unsigned(b);
        } else {
            int h = n;
            while (l < h) {
                int mid = l + (h - l) / 2;
                if (ids[mid] < b)
                    l = mid + 1;
                else
                    h = mid;
            }
            found = l < n && ids[l] == b;
        }
        if (found) result = l * Page + int(end < 15 ? end : 15);
    }
    mapped[i] = result;
}

__device__ __forceinline__ Float4 unpack(uint32_t x) {
    Float4 a{};
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx938__)
    auto lo = __builtin_amdgcn_cvt_pk_f32_fp8(x, false);
    auto hi = __builtin_amdgcn_cvt_pk_f32_fp8(x, true);
    __builtin_memcpy(&a, &lo, 8);
    __builtin_memcpy(reinterpret_cast<char*>(&a) + 8, &hi, 8);
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
    // Embed each magnitude at half bit 7. A factor of 256 restores the
    // exponent bias, including subnormals. Only 0x7f and 0xff are NaNs.
    const uint32_t lo = (x << 7) & 0x80808080u;
    const uint32_t hi = ((x >> 1) & 0x3f3f3f3fu) | (x & 0x80808080u);
    Words2 w = {__builtin_amdgcn_perm(hi, lo, 0x05010400u),
                __builtin_amdgcn_perm(hi, lo, 0x07030602u)};
    a = __builtin_convertvector(__builtin_bit_cast(Half4, w), Float4) * 256.f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (((x >> (8 * i)) & 127u) == 127u) a[i] = __uint_as_float(0x7fc00000u);
#endif
    return a;
}

// Every finite E4M3FN value is exactly representable in BF16.
__device__ __forceinline__ Half4 narrow_exact(Float4 f) {
    const U4 u = __builtin_bit_cast(U4, f);
    Words2 w = {(u[0] >> 16) | u[1], (u[2] >> 16) | u[3]};
    return __builtin_bit_cast(Half4, w);
}

// Softmax probabilities and their signed rounding errors are bounded.
// Round four lanes to BF16 with round-to-nearest-even, keeping the FP32
// bit positions so the same rounded value can be subtracted for the tail.
__device__ __forceinline__ Float4 round_probability(Float4 x) {
    U4 u = __builtin_bit_cast(U4, x);
    u += 0x7fffu + ((u >> 16) & 1u);
    return __builtin_bit_cast(Float4, u & 0xffff0000u);
}

template <class T> using Frag = std::conditional_t<std::is_same_v<T, BF>, Half4, Float4>;
template <class T> __device__ __forceinline__ void accumulate(Frag<T> a, uint32_t b, Float4& result) {
    Float4 f = unpack(b);
    if constexpr (std::is_same_v<T, BF>) {
        dot(a, narrow_exact(f), result);
    } else {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx938__) || defined(__gfx936__))
#pragma unroll
        for (int i = 0; i < 4; i++)
            result = __builtin_hcu_mmac_f32_16x16x4f32(a[i], f[i], result);
#endif
    }
}

template <class T> __device__ __forceinline__ void write_result(T* dst, int j, Float4 value) {
    // Undo the lane-major layout used for coalesced float4 partials.
    int col = (j / 16) * 64 + (j % 16) / 4 * 16 + j % 4;
#pragma unroll
    for (int i = 0; i < 4; i++)
        dst[col + 4 * i] = T(value[i]);
}

// Only gfx938 consumes FP8 K directly. gfx936 widens K once per resident
// page instead of once per query tile. Both targets share transposed BF16 V.
#if defined(__gfx936__)
constexpr bool kExpandK = true;
#else
constexpr bool kExpandK = false;
#endif
__host__ __device__ constexpr int key_chunks(bool expand) { return expand ? 8 : 4; }
__host__ __device__ constexpr int page_chunks(bool expand) { return key_chunks(expand) + 6; }
constexpr int kKeyChunks = key_chunks(kExpandK);
constexpr int kPageChunks = page_chunks(kExpandK);
constexpr int kPageVectors = kPageChunks * 64;

// Keep independent panel loads together ahead of dependent MMACs on clang 18.
#if (defined(__gfx936__) || defined(__gfx938__)) && __clang_major__ >= 18
constexpr bool kGroupLoads = true;
#else
constexpr bool kGroupLoads = false;
#endif
using Bits4 = __attribute__((vector_size(8))) uint16_t;
struct Panel {
    U4 *high, *low, *kv;
    float* scale;
    const int* ids;
    const int64_t* position;
    int count;
};

__device__ __forceinline__ uint32_t to_e4m3(Float4 x) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx938__)
    const auto lo = __builtin_hcu_cvt_pk_fp8_f32(x[0], x[1], 0, false);
    return __builtin_hcu_cvt_pk_fp8_f32(x[2], x[3], lo, true);
#else
    return 0;
#endif
}

__device__ __forceinline__ void dot_fp8(Words2 x, Words2 y, Float4& acc) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx938__)
    using Bytes8 = __attribute__((vector_size(8))) signed char;
    auto a = __builtin_bit_cast(Bytes8, x), b = __builtin_bit_cast(Bytes8, y);
#if __has_builtin(__builtin_hcu_mmac_f32_16x16x32_fp8_fp8)
    acc = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8(a, b, acc);
#else
    acc = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(a, b, acc, 0, 0);
#endif
#endif
}

// Four interleaved heads per wave. A lane reads 16 contiguous BF16s
// and writes two aligned vectors in the layout consumed by the QK MMAC.
__device__ __forceinline__ void prepare_query(int batch, const BF* q, Panel p) {
    const int lane = threadIdx.x;
    const int h = batch * kPackHeads + lane % kPackHeads;
    const int chunk = lane / kPackHeads;
    Bits4 bits[4];
    int top = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        bits[i] = reinterpret_cast<const Bits4*>(q)[h * 64 + chunk * 4 + i];
#pragma unroll
        for (int j = 0; j < 4; j++) top = max(top, int(bits[i][j] & 0x7fff));
    }
#pragma unroll
    for (int i = 32; i >= kPackHeads; i /= 2)
        top = max(top, __shfl_xor(top, i, 64));

    // Only use FP8 when both terms reconstruct Q exactly on the whole wave.
    int shift = min(110, max(-110, 134 - (top >> 7)));
    float factor = __uint_as_float(uint32_t(127 + shift) << 23);
    bool valid = top <= 0x4180; // abs(Q) <= 16
    U4 high, low;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        Float4 v;
#pragma unroll
        for (int j = 0; j < 4; j++) v[j] = __uint_as_float(uint32_t(bits[i][j]) << 16);
        Float4 z = v * factor;
        high[i] = to_e4m3(z);
        Float4 diff = z - unpack(high[i]);
        low[i] = to_e4m3(diff * 32.f);
        Float4 err = diff - unpack(low[i]) * (1.f / 32);
#pragma unroll
        for (int j = 0; j < 4; j++) valid &= err[j] == 0.f;
    }
    int index = (h / 16) * 256 + chunk * 16 + h % 16;
    p.high[index] = high;
    p.low[index] = low;
    // The 16 lanes of each head are four lanes apart.
    auto bad = __ballot(!valid);
    if (lane < kPackHeads) {
        bool fallback = (bad & (0x1111111111111111ULL << lane)) != 0;
        p.scale[h] = fallback ? 0.f : __uint_as_float(uint32_t(127 - shift) << 23);
    }
}

// Convert each resident page once for all heads and rows.
// V aliases K[64:256], so the page is read only once before both stores.
__device__ __forceinline__ void prepare_page(int page, const uint8_t* pages, Panel p) {
    int lane = threadIdx.x, r = lane % 16, g = lane / 16;
    const U4* src = reinterpret_cast<const U4*>(pages + int64_t(page) * kPageBytes + r * D + 16 * g);
    U4* dst = p.kv + page * kPageVectors + lane;
    U4 data[4];
#pragma unroll
    for (int c = 0; c < 4; c++)
        data[c] = src[c * 4];
#if __has_builtin(__builtin_amdgcn_sched_barrier)
    if constexpr (kExpandK && kGroupLoads) __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
    for (int c = 0; c < 4; c++) {
        if constexpr (kExpandK) {
#pragma unroll
            for (int j = 0; j < 2; j++) {
                Vec8 key = {narrow_exact(unpack(data[c][2 * j])),
                            narrow_exact(unpack(data[c][2 * j + 1]))};
                dst[(2 * c + j) * 64] = __builtin_bit_cast(U4, key);
                if (c > 0) {
                    const int source = value_lane(r, g);
                    Vec8 v = {transpose_dpp_from_lane(key.x, source, r),
                              transpose_dpp_from_lane(key.y, source, r)};
                    dst[(kKeyChunks + (c - 1) * 2 + j) * 64] = __builtin_bit_cast(U4, v);
                }
            }
        } else
            dst[c * 64] = data[c];
    }
    if constexpr (kExpandK) return;
#pragma unroll
    for (int c = 0; c < 3; c++) {
        Half4 v[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            uint32_t word =
                transpose_v_fp8_from_lane(data[1 + c][j], value_lane(r, g), r);
            v[j] = narrow_exact(unpack(word));
        }
#pragma unroll
        for (int j = 0; j < 2; j++) {
            Vec8 vec = {v[j * 2], v[j * 2 + 1]};
            dst[(kKeyChunks + c * 2 + j) * 64] = __builtin_bit_cast(U4, vec);
        }
    }
}

// Disjoint waves prepare indices, queries and resident pages in one launch.
template <bool Packed>
__global__ void prepare(const int* blocks, int64_t stride, const int64_t* positions,
                        const int* page_ids, int n, int k, int count, int* mapped, int staged_pages,
                        const BF* q, const uint8_t* pages, Panel panel) {
    if constexpr (Packed) {
        int index = int(blockIdx.x) - int((int64_t(count) + 63) / 64);
        if (index >= 0) {
            if (index < staged_pages)
                prepare_page(index, pages, panel);
            else if constexpr (!kExpandK)
                prepare_query(index - staged_pages, q, panel);
            return;
        }
    }
    map_blocks<Packed>(blocks, stride, positions, page_ids, n, k, count, mapped);
}

// One wave owns 16 heads in both schedules. The packed schedule consumes
// two pages per update. Decode keeps a single page with one-page lookahead.
template <class T, bool Split, int PackedParts, bool CacheKV>
__global__ __launch_bounds__(64) void attend(const T* q, int64_t qs0, int64_t qs1, const uint8_t* pages,
                                             const int* mapped, int heads, int width, int parts, T* out,
                                             Float4* partial, float* lse, Panel panel) {
    int lane = threadIdx.x, r = lane & 15, g = lane >> 4;
    constexpr bool Packed = PackedParts != 0;
    constexpr int N = Packed ? 2 : 1;
    int splits = Packed ? PackedParts : parts, k = Packed ? kBlocks : width;
    int part = blockIdx.x % splits, tile = blockIdx.x / splits;
    int row = tile / (heads / 16), head = tile * 16 + r;
    const T* qh = q + (Packed ? int64_t(head) * D : row * qs0 + (head % heads) * qs1);
    Float4 pv[12] = {};
    float m = -INFINITY, sum = 0;
    // Partition whole page pairs. Six splits have unequal lengths.
    auto boundary = [&](int p) {
        if constexpr (Packed) return (p * (kBlocks / N) / PackedParts) * N;
        return int(int64_t(p) * k / splits);
    };
    int begin = boundary(part), finish = boundary(part + 1);
    const int* meta = mapped + int64_t(row) * k;
    // A single query with a short table can resolve its two to four
    // block IDs per split in registers, without a mapping kernel.
    int lower = -1, upper = -1;
    int64_t position = -1;
    if (!Packed && panel.ids) {
        if (lane < panel.count) lower = panel.ids[lane];
        if (lane + 64 < panel.count) upper = panel.ids[lane + 64];
        position = *panel.position;
    }
    auto descriptor = [&](int t) {
        int b = meta[t];
        if (Packed || !panel.ids) return b;
        auto first = __ballot(lower == b);
        auto last = __ballot(upper == b);
        if (b < 0 || !(first | last) || position < int64_t(b) * Page) return -1;
        int slot = first ? __ffsll(first) - 1 : __ffsll(last) + 63;
        int64_t end = position - int64_t(b) * Page;
        return slot * Page + int(end < 15 ? end : 15);
    };
    auto compute = [&](auto native) {
        constexpr bool Native = decltype(native)::value;
        Frag<T> query[16];
        U4 hi[4], lo[4];
        if constexpr (Native) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                hi[j] = panel.high[tile * 256 + 64 * j + lane];
                lo[j] = panel.low[tile * 256 + 64 * j + lane];
            }
        } else {
#pragma unroll
            for (int d = 0; d < 16; d++)
                __builtin_memcpy(&query[d], qh + (d / 4) * 64 + 16 * g + 4 * (d % 4), sizeof(Frag<T>));
        }
        auto read_page = [&](int desc, U4* dest) {
            if constexpr (CacheKV) {
                const U4* base = panel.kv + (unsigned(desc) / Page) * kPageVectors + lane;
#pragma unroll
                for (int c = 0; c < kPageChunks; c++)
                    dest[c] = base[c * 64];
            } else {
                const auto* base = pages + int64_t(desc / Page) * kPageBytes + r * D + g * 16;
#pragma unroll
                for (int c = 0; c < 4; c++)
                    dest[c] = *reinterpret_cast<const U4*>(base + 64 * c);
            }
        };
        U4 prefetched[4] = {};
        int next = -1;
        if constexpr (!Packed) {
            next = descriptor(begin);
            if (next >= 0) read_page(next, prefetched);
        }
#pragma unroll 1
        for (int t = begin; t < finish; t += N) {
            U4 raw[N][CacheKV ? kPageChunks : 4];
            int desc[N];
            if constexpr (Packed) {
                desc[0] = meta[t];
                desc[1] = meta[t + 1];
                if ((desc[0] & desc[1]) < 0) continue;
                read_page(desc[0] < 0 ? desc[1] : desc[0], raw[0]);
                read_page(desc[1] < 0 ? desc[0] : desc[1], raw[1]);
#if __has_builtin(__builtin_amdgcn_sched_barrier)
                // Issue both pages before QK. This constrains instruction
                // scheduling only and does not synchronize waves.
                if constexpr (CacheKV && kGroupLoads) __builtin_amdgcn_sched_barrier(0);
#endif
            } else {
                desc[0] = next;
#pragma unroll
                for (int c = 0; c < 4; c++)
                    raw[0][c] = prefetched[c];
                next = t + 1 < finish ? descriptor(t + 1) : -1;
                if (next >= 0) read_page(next, prefetched);
                if (desc[0] < 0) continue;
            }
            // The direct BF16 path can reuse K[64:256] in registers on
            // gfx936. No second FP8 conversion or global scratch is needed.
            constexpr bool reuse_v = kExpandK && !Packed && std::is_same_v<T, BF>;
            Half4 shared_v[12];
            Float4 w[N];
            float mx = -INFINITY;
#pragma unroll
            for (int u = 0; u < N; u++) {
                Float4 score{};
                if constexpr (Native) {
                    Float4 error{};
#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        int c = i / 2, d = (i % 2) * 2;
                        Words2 key = {raw[u][c][d], raw[u][c][d + 1]};
                        dot_fp8(Words2{hi[c][d], hi[c][d + 1]}, key, score);
                        dot_fp8(Words2{lo[c][d], lo[c][d + 1]}, key, error);
                    }
                    score = (score + error * (1.f / 32)) * panel.scale[head];
                } else {
#pragma unroll
                    for (int d = 0; d < 16; d++) {
                        if constexpr (CacheKV && kExpandK) {
                            Vec8 key = __builtin_bit_cast(Vec8, raw[u][d / 2]);
                            dot(query[d], (d & 1) ? key.y : key.x, score);
                        } else if constexpr (reuse_v) {
                            Half4 key = narrow_exact(unpack(raw[u][d / 4][d % 4]));
                            if (d >= 4) shared_v[d - 4] = key;
                            dot(query[d], key, score);
                        } else
                            accumulate<T>(query[d], raw[u][d / 4][d % 4], score);
                    }
                }
#pragma unroll
                for (int e = 0; e < 4; e++)
                    score[e] = desc[u] >= 0 && g + 4 * e <= (desc[u] & 15)
                                   ? score[e] * (1.4426950408889634f / 16.f)
                                   : -INFINITY;
                mx = fmaxf(mx, fmaxf(fmaxf(score[0], score[1]), fmaxf(score[2], score[3])));
                w[u] = score;
            }
            mx = fmaxf(mx, __shfl_xor(mx, 16, 64));
            mx = fmaxf(mx, __shfl_xor(mx, 32, 64));
            mx = fmaxf(mx, m);
            float a = exp2f(m - mx);
            m = mx;
            float ws = 0.f;
#pragma unroll
            for (int u = 0; u < N; u++) {
#pragma unroll
                for (int e = 0; e < 4; e++)
                    w[u][e] = exp2f(w[u][e] - mx);
                ws += (w[u][0] + w[u][1]) + (w[u][2] + w[u][3]);
            }
            ws += __shfl_xor(ws, 16, 64);
            ws += __shfl_xor(ws, 32, 64);
            sum = sum * a + ws;
            // Preserve the probability rounding residual for signed V.
            Half4 p[N], residual[N];
            if constexpr (std::is_same_v<T, BF>) {
#pragma unroll
                for (int u = 0; u < N; u++) {
                    Float4 hi = round_probability(w[u]);
                    p[u] = narrow_exact(hi);
                    residual[u] = narrow_exact(round_probability(w[u] - hi));
                }
            }
#pragma unroll
            for (int d = 0; d < 12; d++) {
                pv[d] *= a;
#pragma unroll
                for (int u = 0; u < N; u++) {
                    Half4 v;
                    uint32_t val;
                    if constexpr (CacheKV) {
                        Vec8 vec = __builtin_bit_cast(Vec8, raw[u][kKeyChunks + d / 2]);
                        v = (d & 1) ? vec.y : vec.x;
                    } else if constexpr (reuse_v) {
                        v = transpose_dpp_from_lane(shared_v[d], value_lane(r, g), r);
                    } else {
                        val = transpose_v_fp8_from_lane(raw[u][1 + d / 4][d % 4], value_lane(r, g), r);
                        if constexpr (std::is_same_v<T, BF>) v = narrow_exact(unpack(val));
                    }
                    if constexpr (std::is_same_v<T, BF>) {
                        dot(p[u], v, pv[d]);
                        dot(residual[u], v, pv[d]);
                    } else
                        accumulate<T>(w[u], val, pv[d]);
                }
            }
        }
    };
    // Unsplit grids load Q directly to avoid a temporary proportional to rows * heads.
    if constexpr (Packed && Split && !kExpandK) {
        // Both MMAC variants need all 64 lanes. Any inexact Q component
        // sends the wave to the original BF16 dot, including Graph replays.
        if (__ballot(panel.scale[head] == 0.f) == 0)
            compute(std::true_type{});
        else
            compute(std::false_type{});
    } else
        compute(std::false_type{});
    int64_t offset = int64_t(head) * splits + part;
    if constexpr (Split) {
        if (g == 0) lse[offset] = sum == 0 ? -INFINITY : m + log2f(sum);
    }
    float inv = sum == 0 && Split ? 0.f : 1.f / sum;
#pragma unroll
    for (int c = 0; c < 3; c++) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
            int j = c * 16 + 4 * e + g;
            Float4 x = Float4{pv[4 * c][e], pv[4 * c + 1][e], pv[4 * c + 2][e], pv[4 * c + 3][e]} * inv;
            if constexpr (Split)
                partial[offset * 48 + j] = x;
            else
                write_result(out + int64_t(head) * V, j, x);
        }
    }
}

// Six- and eight-way reductions share the same eight-lane shuffle tree.
// The last two lanes of each group are neutral when there are six parts.
template <class T, int FixedParts, int MaxBatch = 8>
__global__ __launch_bounds__(64) void merge(const Float4* partial, const float* lse, T* out,
                                            int parts) {
    // A six-way merge otherwise bypasses the batched load loop entirely.
    constexpr int Batch = kGroupLoads && FixedParts ? FixedParts : MaxBatch;
    int splits = FixedParts ? FixedParts : parts;
    int64_t h = blockIdx.x;
    int lane = threadIdx.x;
    constexpr int group = FixedParts == 0 ? 64 : (FixedParts <= kParts ? kParts : kLargeHeadParts);
    int src = lane & (group - 1);
    float local = src < splits ? lse[h * splits + src] : -INFINITY;
    float mx = local;
#pragma unroll
    for (int i = group / 2; i > 0; i /= 2)
        mx = fmaxf(mx, __shfl_xor(mx, i, 64));
    float w = exp2f(local - mx);
    float denom = w;
#pragma unroll
    for (int i = group / 2; i > 0; i /= 2)
        denom += __shfl_xor(denom, i, 64);
    Float4 acc{};
    int s = 0;
    // Load more independent values before the first dependent FMA
    // on long reductions, particularly the 32/64-way Decode cases.
    for (; s + Batch <= splits; s += Batch) {
        Float4 x[Batch];
#pragma unroll
        for (int j = 0; j < Batch; j++)
            x[j] = lane < 48 ? partial[(h * splits + s + j) * 48 + lane] : Float4{};
#pragma unroll
        for (int j = 0; j < Batch; j++)
            acc += x[j] * __shfl(w, s + j, 64);
    }
    for (; s < splits; s++) {
        Float4 x = lane < 48 ? partial[(h * splits + s) * 48 + lane] : Float4{};
        acc += x * __shfl(w, s, 64);
    }
    if (lane < 48) write_result(out + h * V, lane, acc * (1.f / denom));
}

// Paged KV staging amortizes conversion across query tiles. One tile covers
// 16 heads of a single row. A whole request can be passed at any row count.
int packed_parts(bool gfx936, int tiles, int heads, bool decode) {
    if (decode) return heads == 128 ? kLargeHeadParts : kDecodeParts;
    if (tiles == 128 || (!gfx936 && tiles > 256 && tiles <= 384)) return kWideParts;
    return tiles > 256 ? 1 : kParts;
}

int direct_parts(int tiles, int width) {
    const int target = tiles <= 2 ? 64 : tiles <= 8 ? 32 : tiles <= 32 ? 16 :
                       tiles <= 256 ? 8 : tiles <= 1024 ? 4 : tiles <= 2048 ? 2 : 1;
    return std::min(target, std::max(1, width / 2));
}
} // namespace msa2
} // namespace

at::Tensor sparse_mqa_paged_attention_fp8(const at::Tensor& q, const at::Tensor& pages,
                                          const at::Tensor& block_ids, const at::Tensor& positions,
                                          const at::Tensor& page_ids) {
    using namespace msa2;
    using namespace sparse_attention_detail;
    TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.size(2) == D && q.size(1) > 0 && q.size(1) % 16 == 0 &&
                    q.stride(2) == 1 &&
                    (q.scalar_type() == at::kBFloat16 || q.scalar_type() == at::kFloat),
                "expected BF16 or FP32 Q [rows, 16*n, 256] with contiguous last dimension");
    check_device(pages, q, "pages");
    check_i32(block_ids, q, "block_ids");
    check_i32(page_ids, q, "page_ids");
    check_device(positions, q, "positions");
    TORCH_CHECK((pages.scalar_type() == at::kByte || pages.scalar_type() == at::kFloat8_e4m3fn) &&
                    pages.dim() == 3 && pages.size(1) == Page && pages.size(2) == D &&
                    pages.is_contiguous() && reinterpret_cast<uintptr_t>(pages.data_ptr()) % 16 == 0,
                "expected 16-byte aligned, contiguous E4M3FN pages [P,16,256], FP8 or byte storage");
    TORCH_CHECK(page_ids.dim() == 1 && page_ids.size(0) == pages.size(0) && page_ids.is_contiguous() &&
                    pages.size(0) <= INT_MAX / Page,
                "expected one sorted logical page ID per slot");
    TORCH_CHECK(positions.scalar_type() == at::kLong && positions.dim() == 1 &&
                    positions.size(0) == q.size(0) && positions.is_contiguous(),
                "expected int64 positions [rows]");
    TORCH_CHECK(block_ids.dim() == 2 && block_ids.size(0) == q.size(0) && block_ids.size(1) > 0 &&
                    block_ids.stride(1) == 1 && block_ids.numel() <= INT_MAX &&
                    q.numel() / D <= INT_MAX,
                "expected int32 block_ids [rows, topk] with contiguous last dimension");
    at::hip::HIPGuardMasqueradingAsCUDA guard{static_cast<char>(q.get_device())};
    hipDeviceProp_t prop{};
    C10_HIP_CHECK(hipGetDeviceProperties(&prop, q.get_device()));
    const std::string arch(prop.gcnArchName);
    const bool gfx936 = arch.compare(0, 6, "gfx936") == 0;
    TORCH_CHECK(gfx936 || arch.compare(0, 6, "gfx938") == 0, "MSA2 requires gfx936 or gfx938");
    auto rows = q.size(0), heads = q.size(1), k = block_ids.size(1);
    auto out = at::empty({rows, int64_t(heads) * V}, q.options());
    if (!rows) return out;
    const int tiles = int(rows * heads / 16);
    const int generic_parts = direct_parts(tiles, int(k));
    const bool short_table = rows == 1 && k <= kBlocks && generic_parts >= kDecodeParts &&
                             pages.size(0) > 0 && pages.size(0) <= kBlocks;
    // A single gfx936 decode row can also reuse the expanded page panel.
    const bool decode = gfx936 && short_table;
    const int limit = gfx936 ? 1536 : int(std::min<int64_t>(1024, 16LL * tiles));
    const bool cache_kv = pages.size(0) <= limit;
    const bool packed = q.scalar_type() == at::kBFloat16 && q.is_contiguous() &&
                        is_pointer_aligned_8(q) && k == kBlocks && pages.size(0) > 0 &&
                        (decode || tiles >= 32) && (cache_kv || (!gfx936 && tiles == 128));
    const int splits = packed ? packed_parts(gfx936, tiles, int(heads), decode) : generic_parts;
    const bool pack_q = packed && !gfx936 && splits > 1;
    const int staged_pages = packed && cache_kv ? int(pages.size(0)) : 0;
    const bool direct = short_table && !packed;
    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
    auto mapped = direct ? block_ids : at::empty({rows, k}, block_ids.options());
    Panel panel{};
    at::Tensor workspace;
    if (packed) {
        const int64_t nh = rows * heads;
        const int64_t q_bytes = pack_q ? nh * (2 * D + 4) : 0;
        const int64_t kv_bytes =
            int64_t(staged_pages) * page_chunks(gfx936) * 64 * sizeof(U4);
        workspace = at::empty({q_bytes + kv_bytes}, q.options().dtype(at::kByte));
        panel.kv = reinterpret_cast<U4*>(workspace.data_ptr<uint8_t>());
        if (pack_q) {
            panel.high = panel.kv;
            panel.low = panel.high + nh * 16;
            panel.kv = panel.low + nh * 16;
            panel.scale = reinterpret_cast<float*>(panel.kv + kv_bytes / sizeof(U4));
        }
    }
    auto prepare_inputs = [&](auto tag) {
        constexpr bool Packed = decltype(tag)::value;
        constexpr int threads = Packed ? 64 : kBlocks;
        int64_t grid = (mapped.numel() + threads - 1) / threads;
        if constexpr (Packed) grid += staged_pages + (pack_q ? rows * heads / kPackHeads : 0);
        prepare<Packed><<<grid, threads, 0, stream>>>(
            block_ids.data_ptr<int>(), block_ids.stride(0), positions.data_ptr<int64_t>(),
            page_ids.data_ptr<int>(), page_ids.numel(), k, mapped.numel(), mapped.data_ptr<int>(),
            staged_pages, Packed ? q.data_ptr<BF>() : nullptr,
            static_cast<const uint8_t*>(pages.data_ptr()), panel);
        C10_HIP_KERNEL_LAUNCH_CHECK();
    };
    if (direct) {
        panel.ids = page_ids.data_ptr<int>();
        panel.position = positions.data_ptr<int64_t>();
        panel.count = page_ids.numel();
    } else if (packed) {
        prepare_inputs(std::true_type{});
    } else {
        prepare_inputs(std::false_type{});
    }
    auto launch = [&]<class T, bool Split, int PackedParts = 0, bool CacheKV = (PackedParts != 0)>() {
        at::Tensor partial, lse;
        if constexpr (Split) {
            partial = at::empty({rows, heads, splits, V}, q.options().dtype(at::kFloat));
            lse = at::empty({rows, heads, splits}, partial.options());
        }
        const auto grid = checked_grid_extent(int64_t(tiles) * splits);
        attend<T, Split, PackedParts, CacheKV><<<grid, 64, 0, stream>>>(
            q.data_ptr<T>(), q.stride(0), q.stride(1), static_cast<const uint8_t*>(pages.data_ptr()),
            mapped.data_ptr<int>(), heads, k, splits, out.data_ptr<T>(),
            Split ? reinterpret_cast<Float4*>(partial.data_ptr()) : nullptr,
            Split ? lse.data_ptr<float>() : nullptr, panel);
        C10_HIP_KERNEL_LAUNCH_CHECK();
        if constexpr (Split) {
            const auto* data = reinterpret_cast<const Float4*>(partial.data_ptr());
            auto reduce = [&]<int Fixed = 0, int Batch = 8>() {
                merge<T, Fixed, Batch><<<rows * heads, 64, 0, stream>>>(
                    data, lse.data_ptr<float>(), out.data_ptr<T>(), splits);
            };
            if constexpr (PackedParts && PackedParts <= kLargeHeadParts)
                reduce.template operator()<PackedParts>();
            else if (splits == kParts)
                reduce.template operator()<kParts>();
            else if (splits >= 32)
                reduce.template operator()<0, 16>();
            else
                reduce();
            C10_HIP_KERNEL_LAUNCH_CHECK();
        }
    };
    if (!packed) {
        auto direct_launch = [&](auto elem) {
            if (splits == 1) launch.template operator()<decltype(elem), false>();
            else launch.template operator()<decltype(elem), true>();
        };
        if (q.scalar_type() == at::kBFloat16) direct_launch(BF{});
        else direct_launch(float{});
    } else if (!cache_kv) {
        // gfx938 can pack only Q when the KV panel would exceed its limit.
        launch.template operator()<BF, true, kWideParts, false>();
    } else {
        switch (splits) {
        case 1:               launch.template operator()<BF, false, 1>(); break;
        case kWideParts:      launch.template operator()<BF, true, kWideParts>(); break;
        case kParts:          launch.template operator()<BF, true, kParts>(); break;
        case kLargeHeadParts: launch.template operator()<BF, true, kLargeHeadParts>(); break;
        case kDecodeParts:    launch.template operator()<BF, true, kDecodeParts>(); break;
        default: TORCH_INTERNAL_ASSERT(false, "invalid packed MSA2 split count");
        }
    }
    return out;
}
