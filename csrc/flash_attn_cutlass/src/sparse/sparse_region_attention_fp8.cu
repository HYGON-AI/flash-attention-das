// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

// Region FP8 implementation: codecs, per-call preparation, route selection and public entries.
// Shared BF16 launchers and final-state merge are linked from sparse_region_attention.cu.
// E4M3FN KV support for both sparse-region public attention interfaces.
#include "sparse_region_attention.h"
#include <rocprim/block/block_radix_sort.hpp>
#include <cstring>

namespace sparse_region_detail {
// E4M3FN cache bytes widen exactly to BF16 MMAC operands. gfx938 and gfx92a have
// a packed converter; gfx936 uses the exact software mapping (including signed
// zero and the two NaN encodings) rather than uint82half's E4M3 fallback.
__device__ __forceinline__ sparse_attention_detail::mmac::Half4 region_decode_fp8x4(uint32_t bits) {
    uint32_t words[4];
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx938__) || defined(__gfx92a__))
    const auto lo = __builtin_amdgcn_cvt_pk_f32_fp8(bits, false);
    const auto hi = __builtin_amdgcn_cvt_pk_f32_fp8(bits, true);
    __builtin_memcpy(words, &lo, 8);
    __builtin_memcpy(words + 2, &hi, 8);
#else
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t byte = static_cast<uint8_t>(bits >> (8 * i));
        const uint32_t magnitude = byte & 0x7fu;
        const uint32_t encoded = magnitude << 20;
        float value;
        __builtin_memcpy(&value, &encoded, sizeof(value));
        value *= 0x1p120f;
        uint32_t raw;
        __builtin_memcpy(&raw, &value, sizeof(raw));
        raw |= (byte & 0x80u) << 24;
        if (magnitude == 0x7fu) raw = 0x7fc00000u;
        words[i] = raw;
    }
#endif
    const sparse_attention_detail::mmac::Words2 packed = {
        (words[0] >> 16) | (words[1] & 0xffff0000u),
        (words[2] >> 16) | (words[3] & 0xffff0000u)};
    sparse_attention_detail::mmac::Half4 result;
    __builtin_memcpy(&result, &packed, sizeof(result));
    return result;
}

__device__ __forceinline__ uint32_t region_load_fp8x4(const void *base, int64_t offset) {
    uint32_t bits;
    __builtin_memcpy(&bits, static_cast<const uint8_t*>(base) + offset, sizeof(bits));
    return bits;
}

template<>
__device__ __forceinline__ RegionV4<true> region_load_v4<true>(const void *base, int64_t offset) {
    return region_load_fp8x4(base, offset);
}
template<>
__device__ __forceinline__ RegionK8<true> region_load_k8<true>(const void *base, int64_t offset) {
    return {region_load_fp8x4(base, offset), region_load_fp8x4(base, offset + 4)};
}
template<>
__device__ __forceinline__ sparse_attention_detail::mmac::Vec8 region_shuffle_k8<true>(RegionK8<true> value, int source) {
    const uint32_t lo = __shfl(value[0], source, 64);
    const uint32_t hi = __shfl(value[1], source, 64);
    return {region_decode_fp8x4(lo), region_decode_fp8x4(hi)};
}
template<>
__device__ __forceinline__ sparse_attention_detail::mmac::Half4 region_transpose_v4<true>(
    RegionV4<true> value, int g, int r) {
    return region_decode_fp8x4(sparse_attention_detail::mmac::transpose_v_fp8(value, g, r));
}

// Same exact widening as region_decode_fp8x4. Every E4M3FN value, NaN
// included, widens to an FP32 word with zero low 16 bits, so the odd word
// needs no mask: one v_or_b32_sdwa per pair. (v_perm_b32 on bit_cast float2
// elements was miscompiled by DTK: both operands became the even word.)
__device__ __forceinline__ sparse_attention_detail::mmac::Half4 region_decode_fp8x4_perm(uint32_t bits) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx938__) || defined(__gfx92a__))
    uint32_t words[4];
    const auto lo = __builtin_amdgcn_cvt_pk_f32_fp8(bits, false);
    const auto hi = __builtin_amdgcn_cvt_pk_f32_fp8(bits, true);
    __builtin_memcpy(words, &lo, 8);
    __builtin_memcpy(words + 2, &hi, 8);
    const sparse_attention_detail::mmac::Words2 packed = {
        (words[0] >> 16) | words[1], (words[2] >> 16) | words[3]};
    sparse_attention_detail::mmac::Half4 result;
    __builtin_memcpy(&result, &packed, sizeof(result));
    return result;
#else
    return region_decode_fp8x4(bits);
#endif
}

template<int Opt>
__device__ __forceinline__ sparse_attention_detail::mmac::Half4 region_decode_fp8x4_opt(uint32_t bits) {
    if constexpr ((Opt & kFp8Perm) != 0) return region_decode_fp8x4_perm(bits);
    else return region_decode_fp8x4(bits);
}

template<int Opt>
__device__ sparse_attention_detail::mmac::Vec8 region_fp8_key(sparse_attention_detail::mmac::Words2 value, int source) {
    value[0] = __shfl(value[0], source, 64);
    value[1] = __shfl(value[1], source, 64);
    return {region_decode_fp8x4_opt<Opt>(value[0]), region_decode_fp8x4_opt<Opt>(value[1])};
}

// Element j of each operand is tile token g+4j. Pair skips the byte perm by
// pairing the converted tokens directly.
template<int K, bool Pair>
__device__ __forceinline__ void region_fp8_lane_values(const uint32_t (&words)[12],
    sparse_attention_detail::mmac::Half4 (&out)[4]) {
    sparse_attention_detail::mmac::Words2 packed[4];
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx938__) || defined(__gfx92a__))
    if constexpr (Pair) {
        // f[j][b]: FP32 word of token g+4j, dim 12r+4K+b (low 16 bits zero).
        uint32_t f[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto lo = __builtin_amdgcn_cvt_pk_f32_fp8(words[3 * j + K], false);
            const auto hi = __builtin_amdgcn_cvt_pk_f32_fp8(words[3 * j + K], true);
            __builtin_memcpy(f[j], &lo, 8);
            __builtin_memcpy(f[j] + 2, &hi, 8);
        }
#pragma unroll
        for (int b = 0; b < 4; ++b)
            packed[b] = {(f[0][b] >> 16) | f[1][b], (f[2][b] >> 16) | f[3][b]};
    } else {
#endif
    uint16_t h[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const sparse_attention_detail::mmac::Half4 half = region_decode_fp8x4(words[3 * j + K]);
        __builtin_memcpy(h[j], &half, sizeof(half));
    }
#pragma unroll
    for (int b = 0; b < 4; ++b)
        packed[b] = {h[0][b] | (uint32_t(h[1][b]) << 16), h[2][b] | (uint32_t(h[3][b]) << 16)};
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx938__) || defined(__gfx92a__))
    }
#endif
    __builtin_memcpy(out, packed, sizeof(packed));
}
} // namespace sparse_region_detail

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
namespace {
using namespace sparse_region_detail;
__global__ void region_predecode_fp8_kv_kernel(const uint32_t *k, const uint32_t *v,
    sparse_attention_detail::mmac::Half4 *decoded_k, sparse_attention_detail::mmac::Half4 *decoded_v,
    int64_t words) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < words) {
        decoded_k[i] = region_decode_fp8x4(k[i]);
        decoded_v[i] = region_decode_fp8x4(v[i]);
    }
}

bool try_predecode_fp8_kv(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
    at::Tensor &decoded_k, at::Tensor &decoded_v, hipStream_t stream) {
    try {
        decoded_k = at::empty(k.sizes(), q.options());
        decoded_v = at::empty(v.sizes(), q.options());
    } catch (const c10::OutOfMemoryError&) {
        return false;
    }
    const int64_t words = k.numel() / 4;
    using sparse_attention_detail::mmac::Half4;
    region_predecode_fp8_kv_kernel<<<sparse_attention_detail::checked_grid_extent((words + 255) / 256),
                                    256, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(k.data_ptr()),
        reinterpret_cast<const uint32_t*>(v.data_ptr()),
        reinterpret_cast<Half4*>(decoded_k.data_ptr()),
        reinterpret_cast<Half4*>(decoded_v.data_ptr()), words);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
}

} // namespace
#endif

// ---- Address-safety guard: retain wide-address fallback ----
// Offset32 needs u24 token/stride products and 32-bit byte offsets.
static bool region_fp8_offset32_fits(const sparse_region_detail::RegionArgs &a) {
    constexpr int64_t kU24 = int64_t{1} << 24, kU32 = int64_t{1} << 32;
    return a.kv_capacity_tokens < kU24 && a.ks0 >= 0 && a.ks0 < kU24 && a.vs0 >= 0 && a.vs0 < kU24 &&
           a.kv_capacity_tokens * a.ks0 + 256 <= kU32 && a.kv_capacity_tokens * a.vs0 + 256 <= kU32;
}

static bool is_interleaved_prefill(const sparse_region_detail::RegionArgs &a) {
    return a.num_internal_splits == 1 && a.region == 8 && a.heads_per_group == 16 &&
           a.rows >= 4096 && a.max_region_slots >= 256 && a.num_kv_heads == 4 &&
           a.ks1 == 2 * sparse_region_detail::kRegionHeadDim && a.vs1 == a.ks1 &&
           a.ks0 == a.num_kv_heads * a.ks1 && a.vs0 == a.ks0;
}

template<bool Decode>
static void launch_fp8_opt(sparse_region_detail::RegionArgs a, dim3 grid, hipStream_t stream) {
    using namespace sparse_region_detail;
    const auto *properties = at::cuda::getCurrentDeviceProperties();
    const bool native_fp8_arch = std::strncmp(properties->gcnArchName, "gfx938", 6) == 0 ||
                                 std::strncmp(properties->gcnArchName, "gfx92a", 6) == 0;
#if !defined(__HIP_DEVICE_COMPILE__) || (!defined(__gfx936__) && !defined(__gfx938__) && !defined(__gfx92a__))
    if (!native_fp8_arch && std::strncmp(properties->gcnArchName, "gfx936", 6) != 0) {
        launch_region_kernel<Decode, true>(a, grid, stream);
        return;
    }
#endif
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
    constexpr int Opt = kFp8Opt | (Decode ? 0 : kFp8EarlyV);
    const bool offset32 = region_fp8_offset32_fits(a);
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__) || defined(__gfx92a__)
    if (native_fp8_arch) {
        // A/B control for model trials. Both settings accept the same FP8 KV tensors.
        if (region_native_fp8_enabled()) {
            constexpr int NativeOpt = Opt | kFp8NativeMmac;
            if constexpr (!Decode) {
                if (offset32 && is_interleaved_prefill(a) &&
                    std::strncmp(properties->gcnArchName, "gfx938", 6) == 0) {
                    constexpr int PrefillOpt = NativeOpt | kFp8UniformRegions | kFp8PermuteNativeV;
                    sparse_region_attention_kernel<false, false, true, true, PrefillOpt>
                        <<<grid, 64, 0, stream>>>(a);
                    return;
                }
            }
            if constexpr (Decode) {
                if (a.num_internal_splits > 1 && offset32 && a.region == 8 && a.heads_per_group == 16 && a.rows <= 65535 &&
                    std::strncmp(properties->gcnArchName, "gfx938", 6) == 0) {
                    const dim3 clustered(grid.y, grid.z, grid.x);
                    sparse_region_attention_kernel<true, true, true, true, NativeOpt | kFp8UniformRegions>
                        <<<clustered, 64, 0, stream>>>(a);
                    return;
                }
            }
            if (offset32)
                launch_region_kernel<Decode, true, NativeOpt>(a, grid, stream);
            else
                launch_region_kernel<Decode, true, NativeOpt & ~kFp8Offset32>(a, grid, stream);
            return;
        }
        if constexpr (Decode) {
            // Full-tile scoring is enabled on gfx938 and gfx92a. Use the V1 score path
            // for tiny parts, where the extra branch is not amortized.
            const int64_t max_tiles = (a.max_region_slots * a.region + 15) / 16;
            if (a.region == 8 && a.heads_per_group == 16 && a.kv_capacity_tokens <= INT32_MAX &&
                a.num_internal_splits > 1 && max_tiles <= int64_t(a.num_internal_splits) * 4) {
                constexpr int TinyOpt = Opt & ~kFp8FullTileScore;
                if (offset32)
                    sparse_region_attention_kernel<true, true, true, true, TinyOpt><<<grid, 64, 0, stream>>>(a);
                else
                    sparse_region_attention_kernel<true, true, true, true, TinyOpt & ~kFp8Offset32><<<grid, 64, 0, stream>>>(a);
                return;
            }
        }
    }
#endif
    if (offset32)
        launch_region_kernel<Decode, true, Opt>(a, grid, stream);
    else
        launch_region_kernel<Decode, true, Opt & ~kFp8Offset32>(a, grid, stream);
#endif
}

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__) || defined(__gfx92a__)
// ---- Per-call group-major layout and its performance/safety eligibility ----
using sparse_region_detail::kRegionHeadDim;
// Exact E4M3FN byte transpose, rebuilt on every public invocation.
// Input alignment remains 8 bytes; memcpy avoids imposing a 16-byte contract.
__global__ void region_pack_group_major(const uint8_t* k, const uint8_t* v,
    uint8_t* ko, uint8_t* vo, int64_t tokens, int64_t groups, int64_t chunks) {
    const int64_t chunk = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (chunk >= chunks) return;
    const int64_t col = (chunk % 12) * 16;
    const int64_t token_group = chunk / 12;
    const int64_t token = token_group % tokens;
    const int64_t group = token_group / tokens;
    const int64_t src = (token * groups + group) * kRegionHeadDim + col;
    uint4 a,b;
    __builtin_memcpy(&a, __builtin_assume_aligned(k+src, 8), 16);
    __builtin_memcpy(&b, __builtin_assume_aligned(v+src, 8), 16);
    *reinterpret_cast<uint4*>(ko+chunk*16)=a;
    *reinterpret_cast<uint4*>(vo+chunk*16)=b;
}

// Each bit covers a band of 512 regions. The 192 MiB budget bounds the window to 32 bands.
__device__ __forceinline__ unsigned region_window_band(unsigned relative_id) {
    return 1u << ((relative_id >> 9) & 31u);
}

__global__ void region_window_init(sparse_region_detail::RegionArgs a, int *bounds, int capacity, bool paired_pv) {
    // A wide pair is sufficient proof that this invocation cannot use this window.
    // The device recomputes the bound for every graph replay.
    const int lane=threadIdx.x & 63, group=threadIdx.x >> 6;
    const auto *words=static_cast<const int32_t*>(a.packed);
    int first=0x7fffffff, last=-1;
    int sampled=0, increasing=0;
    for (int probe=0; probe<4; ++probe) {
        const int64_t row=group*a.rows+(a.rows/4)*probe;
        const int64_t n=min(int64_t(a.counts[row]),a.max_region_slots);
        int here=-1;
        int64_t slot=0;
        if (n>0) {
            slot=(lane*(n-1))/63;
            const int word=words[row*a.ps0+slot], id=word&0x00ffffff;
            if ((word>>24)>=8 && int64_t(id)*8+7<a.kv_capacity_tokens) {
                first=min(first,id); last=max(last,id); here=id;
            }
        }
        const int prior=__shfl_up(here,1,64);
        const bool pair=lane>0 && here>=0 && prior>=0 && slot>((lane-1)*(n-1))/63;
        sampled += __popcll(__ballot(pair));
        increasing += __popcll(__ballot(pair && here>prior));
    }
    for (int delta=32; delta>0; delta/=2) {
        first=min(first,__shfl_down(first,delta,64));
        last=max(last,__shfl_down(last,delta,64));
    }
    __shared__ int span_min[4], span_max[4], pairs[4], ordered[4];
    if (lane==0) {span_min[group]=first;span_max[group]=last;pairs[group]=sampled;ordered[group]=increasing;}
    __syncthreads();
    if (threadIdx.x==0) {
        first=0x7fffffff;last=-1;sampled=0;increasing=0;
#pragma unroll
        for (int i=0; i<4; ++i) {first=min(first,span_min[i]);last=max(last,span_max[i]);sampled+=pairs[i];increasing+=ordered[i];}
        const bool wide=first<=last && last-first>=capacity;
        // Paired PV can also reuse bounded, unordered windows. Slot order is never changed.
        // Other unordered inputs retain the exact live-region map.
        const bool mostly_ordered = increasing * 16 >= sampled * 15;
        const bool direct = wide || sampled < 128 || mostly_ordered || paired_pv;
        bounds[0] = direct ? 0 : 0x7fffffff;
        bounds[1] = -1;
        // One 32-bit band mask per KV group, reset on each replay.
        bounds[3] = bounds[4] = bounds[5] = bounds[6] = 0;
        bounds[2] = direct ? 1 : 0;
        if (direct && !wide && first <= last && sampled >= 128) {
            const int padding = min(128, (capacity - (last - first + 1)) / 2);
            const int lo = max(0, first - padding);
            const int hi = min(int(a.kv_capacity_tokens / 8) - 1, min(lo + capacity - 1, last + padding));
            if (lo <= hi) {
                bounds[0] = lo;
                bounds[1] = hi;
                bounds[2] = 2;
            }
        }
    }
}

__global__ void region_window_bounds(sparse_region_detail::RegionArgs a, int *bounds,
    unsigned int *live, int words_per_group) {
    if (bounds[2] == 2) {
        // Scan all slots. Inactive slots can add work but cannot hide a live region.
        // For strided or large metadata, avoid a full scan and pack the whole bounded window.
        const int group = blockIdx.x & 3;
        const auto *src = static_cast<const int32_t *>(a.packed) + int64_t(group) * a.rows * a.ps0;
        const int64_t count = a.rows * a.max_region_slots;
        constexpr int64_t kMaxScanWords = (32LL << 20) / sizeof(int32_t);
        unsigned used = 0xffffffffu;
        if (a.ps0 == a.max_region_slots && count <= kMaxScanWords && !(count & 3) && !(uintptr_t(src) & 15)) {
            const unsigned first = bounds[0];
            const unsigned start = (blockIdx.x >> 2) * blockDim.x + threadIdx.x;
            const unsigned step = (gridDim.x >> 2) * blockDim.x;
            used = 0;
            for (int64_t i = start; i < count / 4; i += step) {
                uint32_t words[4];
                __builtin_memcpy(words, __builtin_assume_aligned(src + 4 * i, 16), 16);
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    used |= region_window_band((words[k] & 0x00ffffffu) - first);
            }
        }
        for (int step = 32; step > 0; step /= 2) used |= __shfl_down(used, step, 64);
        if ((threadIdx.x & 63) == 0) atomicOr(reinterpret_cast<unsigned *>(bounds + 3 + group), used);
        return;
    }
    if (bounds[2] != 0) return;
    const auto *words = static_cast<const int32_t*>(a.packed);
    int first = 0x7fffffff, last = -1;
    for (int64_t row = blockIdx.x; row < a.rows * a.num_kv_heads; row += gridDim.x) {
        const int64_t slots = min(a.max_region_slots, int64_t(a.counts[row]));
        unsigned int *row_live = live + (row/a.rows)*words_per_group;
        for (int64_t slot = threadIdx.x; slot < slots; slot += blockDim.x) {
            const int word = words[row*a.ps0 + slot], id = word & 0xffffff;
            if ((word >> 24) >= 8 && int64_t(id)*8 + 7 < a.kv_capacity_tokens) {
                atomicOr(row_live + id/32, 1u << (id & 31));
                first = min(first,id);
                last = max(last,id);
            }
        }
    }
    for (int step=32; step>0; step/=2) {
        first = min(first, __shfl_down(first,step,64));
        last = max(last, __shfl_down(last,step,64));
    }
    if ((threadIdx.x & 63) == 0 && last >= first) {
        atomicMin(bounds,first);
        atomicMax(bounds+1,last);
    }
}

template <bool PairedPv>
__device__ __forceinline__ void region_pack_mmac_window(sparse_region_detail::RegionArgs a, const int *bounds,
                                                        uint8_t *out_k, uint8_t *out_v, int regions,
                                                        unsigned schedule_blocks) {

    const int first = bounds[0], last = bounds[1];
    if (first > last) return;
    const int span = last - first + 1;
    const int lane = threadIdx.x & 63;
    const auto *k = static_cast<const uint8_t *>(a.k);
    const auto *v = static_cast<const uint8_t *>(a.v);
    for (int x = ((blockIdx.x - schedule_blocks) * blockDim.x + threadIdx.x) / 64; x < a.num_kv_heads * span;
         x += (gridDim.x - schedule_blocks) * (blockDim.x / 64)) {
        const int group = x / span, region = x - group * span, id = first + region;
        if ((unsigned(bounds[3 + group]) & region_window_band(region)) == 0) continue;
        const int groups_per_buffer = 2;
        uint8_t *window = group < groups_per_buffer ? out_k : out_v;
        const int dest = ((group % groups_per_buffer) * regions + region) * 3072;
        // Each K slice places the two adjacent K32 operands in one 16-byte load.
        const int i0 = lane >> 5, kg = (lane >> 3) & 3, t = lane & 7;
        const uint8_t *src = k + (int64_t(id) * 8 + t) * a.ks0 + group * a.ks1 + kg * 8;
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            int i = i0 + 2 * p;
            uint64_t frag;
            __builtin_memcpy(&frag, __builtin_assume_aligned(src + i * 32, 8), 8);
            __builtin_memcpy(
                __builtin_assume_aligned(window + dest + (i / 2) * 512 + (lane & 31) * 16 + (i & 1) * 8, 8),
                &frag, 8);
        }
        if constexpr (!PairedPv) {
            // Pair tokens g and g+4 within this region. Write bounded 16- and 8-byte
            // fragments for each lane, leaving cross-region pairing to the consumer.
            const int g = lane >> 4, r = lane & 15;
            const uint8_t *lo = v + (int64_t(id) * 8 + g) * a.vs0 + group * a.vs1 + r * 12;
            uint32_t vl[3], vh[3], pairs[6];
            __builtin_memcpy(vl, __builtin_assume_aligned(lo, 4), 12);
            __builtin_memcpy(vh, __builtin_assume_aligned(lo + 4 * a.vs0, 4), 12);
#pragma unroll
            for (int k = 0; k < 3; ++k) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx938__)
                pairs[2 * k] = __builtin_amdgcn_perm(vh[k], vl[k], 0x05010400u);
                pairs[2 * k + 1] = __builtin_amdgcn_perm(vh[k], vl[k], 0x07030602u);
#else
                pairs[2 * k] = pairs[2 * k + 1] = 0;
#endif
            }
            __builtin_memcpy(__builtin_assume_aligned(window + dest + 1536 + lane * 16, 16), pairs, 16);
            __builtin_memcpy(__builtin_assume_aligned(window + dest + 1536 + 1024 + lane * 8, 8), pairs + 4, 8);
            continue;
        }
        // Pack each four-byte PV operand so consumer half-waves select adjacent regions.
        if (lane < 32) {
            const int token = (lane >> 4);
            const auto *vbase = v + (int64_t(id) * 8 + token) * a.vs0 + group * a.vs1 + (lane & 15) * 12;
            uint32_t rows[4][3];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int vt = (i / 2) * 2 + (i % 2) * 4;
                __builtin_memcpy(rows[i], __builtin_assume_aligned(vbase + vt * a.vs0, 4), 12);
            }
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                uint32_t vals[4];
#pragma unroll
                for (int byte = 0; byte < 4; ++byte) {
                    uint32_t word = 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        word |= ((rows[i][j] >> (8 * byte)) & 255u) << (8 * i);
                    vals[byte] = word;
                }
                __builtin_memcpy(__builtin_assume_aligned(window + dest + 1536 + j * 512 + lane * 16, 16), vals,
                                 16);
            }
        }
    }
}

// Sort whole queries by the early and middle slots. The dense tail already has high reuse.
// The per-row slot and reduction order is unchanged.
__device__ __forceinline__ void region_schedule_prefill_rows(sparse_region_detail::RegionArgs a,
                                                             int *offsets, int block, int group) {
    constexpr int threads = 256, items = 4;
    using Sort = rocprim::block_radix_sort<uint32_t, threads, items, int>;
    __shared__ typename Sort::storage_type scratch;
    uint32_t keys[items];
    int values[items];
    const int64_t base = int64_t(block) * threads * items;
    const int64_t group_base = int64_t(group) * a.rows;
#pragma unroll
    for (int j = 0; j < items; ++j) {
        const int offset = threadIdx.x + j * threads;
        const int64_t row = base + offset;
        values[j] = offset;
        keys[j] = 0xffffffffu;
        if (row >= a.rows) continue;
        const int64_t meta_row = group_base + row;
        const int64_t n = min(a.max_region_slots, max(int64_t{0}, int64_t(a.counts[meta_row])));
        uint32_t key = 0;
        if (n > 0) {
            const auto *words = static_cast<const int32_t *>(a.packed) + meta_row * a.ps0;
#pragma unroll
            for (int k = 2; k <= 9; ++k) {
                const uint32_t region = uint32_t(words[n * k / 16]) & 0xffffffu;
                key += (region >> 4) * k;
            }
        }
        // The weighted sum fits in 26 bits, leaving UINT32_MAX for padding.
        keys[j] = key;
    }
    Sort().sort(keys, values, scratch);
#pragma unroll
    for (int j = 0; j < items; ++j) {
        const int64_t row = base + threadIdx.x * items + j;
        if (row < a.rows) offsets[group_base + row] = values[j];
    }
}

template <bool PairedPv>
__global__ void region_pack_window(sparse_region_detail::RegionArgs a, const int *bounds, unsigned int *live,
                                   int words_per_group, uint8_t *out_k, uint8_t *out_v, int regions,
                                   unsigned schedule_blocks) {
    if (bounds[2] != 0) {
        if (bounds[2] == 2) {
            // The MMAC route stores its band masks in bounds, leaving the live map free
            // for row offsets. Disjoint blocks sort queries and pack the KV window concurrently.
            if (blockIdx.x < schedule_blocks) {
                region_schedule_prefill_rows(a, reinterpret_cast<int *>(live), blockIdx.x / 4, blockIdx.x % 4);
            } else {
                region_pack_mmac_window<PairedPv>(a, bounds, out_k, out_v, regions, schedule_blocks);
            }
        }
        return;
    }
    if constexpr (PairedPv) return;
    const int first=bounds[0], last=bounds[1];
    if (first > last || last-first >= regions) return;
    const int span=last-first+1;
    const int lane=threadIdx.x & 63;
    const auto *k=static_cast<const uint8_t*>(a.k);
    const auto *v=static_cast<const uint8_t*>(a.v);
    for (int x=(blockIdx.x*blockDim.x + threadIdx.x)/64; x < a.num_kv_heads*span;
         x+=gridDim.x*(blockDim.x/64)) {
        const int group=x/span, region=x-group*span, id=first+region;
        if ((live[group*words_per_group+id/32] & (1u << (id&31))) == 0) continue;
        const uint32_t dest=(group*regions+region)*1536u;
        // Each wave copies exactly the complete selected region from both independent tensors.
        // The destination is contiguous [group, region, token, dim] in each scratch.
#pragma unroll
        for (int pass=0; pass<2; ++pass) {
            const int chunk=lane+64*pass;
            if (chunk<96) {
                const int token=chunk/12, col=(chunk%12)*16;
                const int64_t pt=int64_t(id)*8+token;
                uint4 a_k,a_v;
                __builtin_memcpy(&a_k,__builtin_assume_aligned(k+pt*a.ks0+group*a.ks1+col,8),16);
                __builtin_memcpy(&a_v,__builtin_assume_aligned(v+pt*a.vs0+group*a.vs1+col,8),16);
                reinterpret_cast<uint4*>(out_k+dest)[chunk]=a_k;
                reinterpret_cast<uint4*>(out_v+dest)[chunk]=a_v;
            }
        }
    }
}

static bool try_launch_window_prefill(sparse_region_detail::RegionArgs a, dim3 grid,
    hipStream_t stream) {
    using namespace sparse_region_detail;
    if (!is_interleaved_prefill(a) || !region_fp8_offset32_fits(a) || !region_native_fp8_enabled() ||
        std::strncmp(at::cuda::getCurrentDeviceProperties()->gcnArchName,"gfx938",6)!=0)
        return false;
    constexpr int64_t budget = 192LL<<20;
    const int capacity = std::min((a.kv_capacity_tokens + 7) / 8, budget / (2 * a.num_kv_heads * 8 * kRegionHeadDim));
    if (capacity<=0) return false;
    constexpr int kMaxPairedRegionSlots = 512 + 1;
    const bool paired_pv = a.v_scale == 1.0f && a.max_region_slots <= kMaxPairedRegionSlots;
    // Paired PV needs row offsets, but never the live-region bitmap.
    const int words_per_group = paired_pv ? 0 : (a.kv_capacity_tokens + 255) / 256;
    const int64_t map_words = a.num_kv_heads * words_per_group;
    at::Tensor k, v, bounds, map;
    try {
        const auto opts=at::TensorOptions().dtype(at::kByte).device(at::kCUDA);
        k = at::empty({a.num_kv_heads, capacity * 8, kRegionHeadDim}, opts);
        v=at::empty_like(k);
        // Inclusive bounds, route, and one band mask per KV group.
        bounds = at::empty({3 + a.num_kv_heads}, opts.dtype(at::kInt));
        map=at::empty({std::max(map_words, a.num_kv_heads * a.rows)},opts.dtype(at::kInt));
    } catch (const c10::OutOfMemoryError&) { return false; }
    auto *range=bounds.data_ptr<int>();
    auto *live=reinterpret_cast<unsigned int*>(map.data_ptr<int>());
    if (map_words) C10_HIP_CHECK(hipMemsetAsync(live, 0, map_words * sizeof(unsigned int), stream));
    region_window_init<<<1, 256, 0, stream>>>(a, range, capacity, paired_pv);
    region_window_bounds<<<1024, 256, 0, stream>>>(a, range, live, words_per_group);
    const unsigned schedule_blocks = a.num_kv_heads * ((a.rows + 1023) / 1024);
    if (paired_pv) {
        region_pack_window<true><<<4096 + schedule_blocks, 256, 0, stream>>>(
            a, range, live, words_per_group, k.data_ptr<uint8_t>(), v.data_ptr<uint8_t>(), capacity, schedule_blocks);
    } else {
        region_pack_window<false><<<1024 + schedule_blocks, 256, 0, stream>>>(
            a, range, live, words_per_group, k.data_ptr<uint8_t>(), v.data_ptr<uint8_t>(), capacity, schedule_blocks);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    RegionWindowArgs window{a,range,k.data_ptr<uint8_t>(),v.data_ptr<uint8_t>(),capacity,map.data_ptr<int>()};
    constexpr int Direct = kFp8Opt | kFp8EarlyV | kFp8NativeMmac | kFp8UniformRegions |
                           kFp8PermuteNativeV | kFp8AdaptiveDirect;
    if (paired_pv) {
        sparse_region_attention_kernel<false, false, true, true, Direct | kFp8PairedPv>
            <<<grid, 64, 0, stream>>>(window);
    } else {
        sparse_region_attention_kernel<false, false, true, true, Direct><<<grid, 64, 0, stream>>>(window);
    }
    return true;
}

static bool try_launch_group_major_prefill(sparse_region_detail::RegionArgs a, dim3 grid,
    hipStream_t stream) {
    // A temporary exact byte layout is worthwhile once the interleaved
    // working set exceeds the small-cache regime. This bounded policy was
    // validated on G16/R8 prefill; all other layouts keep the direct path.
    if (a.num_internal_splits != 1 || a.rows < 4096 || a.num_kv_heads != 2 ||
        a.heads_per_group != 16 || a.region != 8 || a.max_region_slots < 256 ||
        a.kv_capacity_tokens < ((32LL << 20) + 767) / 768 || a.kv_capacity_tokens > (256LL << 20) / 768 ||
        a.ks0 != a.num_kv_heads * kRegionHeadDim || a.vs0 != a.ks0 ||
        a.ks1 != kRegionHeadDim || a.vs1 != a.ks1)
        return false;
    // The shape and capacity bounds imply a reuse estimate of at least 24.
    int device=0;
    C10_HIP_CHECK(hipGetDevice(&device));
    hipDeviceProp_t properties{};
    C10_HIP_CHECK(hipGetDeviceProperties(&properties,device));
    if (std::strncmp(properties.gcnArchName, "gfx938", 6) != 0 &&
        std::strncmp(properties.gcnArchName, "gfx92a", 6) != 0) return false;
    at::Tensor kb,vb;
    try {
        const auto options=at::TensorOptions().dtype(at::kByte).device(at::kCUDA);
        kb = at::empty({a.num_kv_heads, a.kv_capacity_tokens, kRegionHeadDim}, options);
        vb = at::empty_like(kb);
    } catch (const c10::OutOfMemoryError&) { return false; }
    const int64_t chunks=a.num_kv_heads*a.kv_capacity_tokens*12;
    region_pack_group_major<<<sparse_attention_detail::checked_grid_extent((chunks+255)/256),256,0,stream>>>(
        static_cast<const uint8_t*>(a.k),static_cast<const uint8_t*>(a.v),
        kb.data_ptr<uint8_t>(),vb.data_ptr<uint8_t>(),a.kv_capacity_tokens,a.num_kv_heads,chunks);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    a.k = kb.data_ptr();
    a.v = vb.data_ptr();
    a.ks0 = a.vs0 = kRegionHeadDim;
    a.ks1 = a.vs1 = a.kv_capacity_tokens * kRegionHeadDim;
    if (std::strncmp(properties.gcnArchName, "gfx938", 6) == 0 && sparse_region_detail::region_native_fp8_enabled()) {
        using namespace sparse_region_detail;
        constexpr int Opt = kFp8Opt | kFp8EarlyV | kFp8NativeMmac | kFp8UniformRegions;
        sparse_region_attention_kernel<false, false, true, true, Opt><<<grid, 64, 0, stream>>>(a);
    } else {
        launch_fp8_opt<false>(a, grid, stream);
    }
    return true;
}
#endif

static void launch_prefill_fp8(
    sparse_region_detail::RegionArgs a, dim3 grid, hipStream_t stream) {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__) || defined(__gfx92a__)
    if (try_launch_window_prefill(a, grid, stream)) return;
    if (try_launch_group_major_prefill(a, grid, stream)) return;
#endif
    launch_fp8_opt<false>(a, grid, stream);
}

// ---- Public FP8 entries: preserve validation, scales and temporary owner lifetime ----
std::vector<at::Tensor> fa_sparse_attention_prefill_fp8(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
    const at::Tensor &packed, const at::Tensor &counts, int64_t groups,
    int64_t region, c10::optional<double> scale, double k_scale, double v_scale) {
    using namespace sparse_region_detail;
    TORCH_CHECK(k.scalar_type() == at::ScalarType::Float8_e4m3fn &&
                v.scalar_type() == at::ScalarType::Float8_e4m3fn, "FP8 attention requires E4M3FN K/V");
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
    // gfx936 benefits from decoding a heavily reused FP8 cache once. Bound
    // the temporary BF16 K/V storage and retain the direct path on OOM.
    if (q.is_cuda() && k.is_cuda() && v.is_cuda() &&
        q.device() == k.device() && q.device() == v.device() &&
        q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && packed.dim() == 2 &&
        q.size(0) >= 4096 &&
        q.scalar_type() == at::kBFloat16 && q.size(2) == kRegionHeadDim &&
        k.sizes() == v.sizes() && k.is_contiguous() && v.is_contiguous() &&
        k.numel() > 0 && k.numel() % 4 == 0 &&
        k.numel() <= (64LL << 20) / 4 &&
        double(q.size(0)) * double(std::min<int64_t>(k.size(0), packed.size(1) * region)) >=
            double(k.size(0)) * 16.0 &&
        k_scale == 1.0 && v_scale == 1.0) {
        at::hip::HIPGuardMasqueradingAsCUDA guard{static_cast<char>(q.get_device())};
        hipDeviceProp_t properties{};
        C10_HIP_CHECK(hipGetDeviceProperties(&properties, q.get_device()));
        if (std::strncmp(properties.gcnArchName, "gfx936", 6) == 0) {
            at::Tensor decoded_k, decoded_v;
            const auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
            if (try_predecode_fp8_kv(q, k, v, decoded_k, decoded_v, stream)) {
                return run_region_attention<false>(q, decoded_k, decoded_v, packed, counts,
                    c10::nullopt, groups, region, scale, 1.0, 1.0,
                    launch_prefill_bf16, region_default_parts);
            }
        }
    }
#endif
    return run_region_attention<true>(q, k, v, packed, counts, c10::nullopt, groups, region,
        scale, k_scale, v_scale, launch_prefill_fp8, region_default_parts);
}

std::vector<at::Tensor> fa_sparse_attention_decode_fp8(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
    const at::Tensor &packed, const at::Tensor &counts, const at::Tensor &seqlens,
    int64_t groups, int64_t region, c10::optional<double> scale, int64_t /*num_splits*/,
    double k_scale, double v_scale) {
    using namespace sparse_region_detail;
    // Run inside the validated launcher so a temporary BF16 cache cannot hide
    // an invalid original dtype, shape, alignment, scale or metadata layout.
    const auto launch = [&](RegionArgs a, dim3 grid, hipStream_t stream) {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
        // gfx936's software E4 decoder can dominate a heavily reused cache.
        // Use only static shape information; never read device metadata on host.
        // Keep small batches, sparse/large pools, non-unit scales and strided KV
        // on the direct path. The combined temporary K/V storage is <=64 MiB.
        const bool reuse_cache = a.rows >= 128 && a.heads_per_group == 16 && a.region == 8 &&
            k_scale == 1.0 && v_scale == 1.0 && k.is_contiguous() && v.is_contiguous() &&
            k.numel() > 0 && k.numel() <= (64LL << 20) / 4 &&
            double(a.rows) * std::min(double(a.kv_capacity_tokens), double(a.max_region_slots) * a.region) >=
                double(a.kv_capacity_tokens) * 8.0;
        if (reuse_cache) {
            hipDeviceProp_t properties{};
            C10_HIP_CHECK(hipGetDeviceProperties(&properties, q.get_device()));
            if (std::strncmp(properties.gcnArchName, "gfx936", 6) == 0) {
                at::Tensor decoded_k, decoded_v;
                if (try_predecode_fp8_kv(q, k, v, decoded_k, decoded_v, stream)) {
                    // Storage changes, but unit scales and exact E4->BF16
                    // widening preserve the attention math and split plan.
                    a.k = decoded_k.data_ptr();
                    a.v = decoded_v.data_ptr();
                    launch_decode_bf16(a, grid, stream);
                    return;
                }
            }
        }
#endif
        launch_fp8_opt<true>(a, grid, stream);
    };
    return run_region_attention<true>(q, k, v, packed, counts, seqlens, groups, region,
        scale, k_scale, v_scale, launch, region_decode_parts);
}
