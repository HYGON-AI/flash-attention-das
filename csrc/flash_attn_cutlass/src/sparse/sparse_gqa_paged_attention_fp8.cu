// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

// Paged FP8 codecs, private cache preparation, G8/G12 readers and FP8 dispatch.
// The shared MMAC and generic kernels live in sparse_gqa_paged_attention.h.
// Scales remain device pointers, including during graph replay.
#include "sparse_gqa_paged_attention.h"
#include "sparse_gqa_paged_g8.h"
#include <c10/util/Float8_e4m3fn.h>
#include <c10/util/Float8_e5m2.h>
#include <hip/hip_fp16.h>
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx936__) || defined(__gfx92a__))
#include <rocprim/block/block_radix_sort.hpp>
#endif

namespace sparse_gqa_paged_detail {

// Canonicalize once while preparing private E5 K bytes; all other encodings
// remain bit-identical. The private decoder can then omit repeated NaN tests.
__device__ __forceinline__ uint32_t paged_canonical_e5_word(uint32_t bits) {
    const uint32_t nan_high = ((bits & 0x7f7f7f7fu) + 0x03030303u) & 0x80808080u;
    const uint32_t nan_mask = (nan_high >> 7) * 0xffu;
    return (bits & ~nan_mask) | (0x7e7e7e7eu & nan_mask);
}

// The format-specific codec only supplies decode_words4. Both readers use
// identical BF16 packing and the same in-lane V operand layout.
template <class Codec>
__device__ __forceinline__ sparse_attention_detail::mmac::Half4 paged_decode4(uint32_t bits) {
    uint32_t words[4];
    Codec::decode_words4(bits, words);
    // Exact widening and canonical NaNs leave the low FP32 halfwords zero.
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx938__) || defined(__gfx936__) || defined(__gfx92a__))
    const sparse_attention_detail::mmac::Words2 packed = {
        (words[0] >> 16) | words[1], (words[2] >> 16) | words[3]};
#else
    const sparse_attention_detail::mmac::Words2 packed = {
        (words[0] >> 16) | (words[1] & 0xffff0000u),
        (words[2] >> 16) | (words[3] & 0xffff0000u)};
#endif
    sparse_attention_detail::mmac::Half4 result;
    __builtin_memcpy(&result, &packed, sizeof(result));
    return result;
}

template <class Codec>
__device__ __forceinline__ sparse_attention_detail::mmac::Half4 paged_lane_v(
    const uint32_t *values, int d) {
    const int chunk = d / 4;
    // Decode directly into token pairs for the raw-P MMAC operand.
    // Preserve signed zero/Inf and canonicalize every NaN before packing.
    uint32_t words[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        Codec::decode_words4(values[4 * j + chunk], words[j]);
    const int c = d % 4;
    const sparse_attention_detail::mmac::Words2 packed = {
        (words[0][c] >> 16) | words[1][c],
        (words[2][c] >> 16) | words[3][c]};
    sparse_attention_detail::mmac::Half4 result;
    __builtin_memcpy(&result, &packed, 8);
    return result;
}

template<bool E5M2>
struct Fp8Cache {
    using Element = uint8_t;
    using KElement = Element;
    using VElement = Element;
    using KFragment = sparse_attention_detail::mmac::Words2;
    using VFragment = uint32_t;
    static constexpr bool fp8 = true;
    static constexpr bool packed_nan = false;
    static constexpr bool shared_offsets = false;
    static constexpr bool e5 = E5M2;
    static constexpr bool mixed_predecoded = false;

    __device__ static __forceinline__ float decode(uint8_t byte) {
        if constexpr (E5M2) {
            return float(c10::Float8_e5m2(byte, c10::Float8_e5m2::from_bits()));
        } else {
            return float(c10::Float8_e4m3fn(byte, c10::Float8_e4m3fn::from_bits()));
        }
    }

    __device__ static __forceinline__ void decode_words4(uint32_t bits, uint32_t *words) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx938__) || defined(__gfx92a__))
        using Float2 = __attribute__((ext_vector_type(2))) float;
        Float2 lo, hi;
        if constexpr (E5M2) {
            lo = __builtin_amdgcn_cvt_pk_f32_bf8(bits, false);
            hi = __builtin_amdgcn_cvt_pk_f32_bf8(bits, true);
        } else {
            lo = __builtin_amdgcn_cvt_pk_f32_fp8(bits, false);
            hi = __builtin_amdgcn_cvt_pk_f32_fp8(bits, true);
        }
        __builtin_memcpy(words, &lo, 8);
        __builtin_memcpy(words + 2, &hi, 8);
        // Exhaustive gfx938 probe: finite/Inf codes are exact and every NaN
        // code yields a quiet NaN with a zero low halfword, so BF16 packing
        // keeps NaN without the per-byte canonicalization below.
#else
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t byte = static_cast<uint8_t>(bits >> (8 * i));
            if constexpr (E5M2) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
                // Exact E5M2 -> FP32 mapping, including subnormals and signed zero.
                // Multiplying by 2^112 adjusts the bit-constructed exponent bias.
                const uint32_t magnitude = byte & 0x7fu;
                const uint32_t encoded = magnitude << 21;
                float value;
                __builtin_memcpy(&value, &encoded, sizeof(value));
                value *= 0x1p112f;
                __builtin_memcpy(words + i, &value, sizeof(value));
                words[i] |= (uint32_t(byte) & 0x80u) << 24;
                if (magnitude >= 0x7cu)
                    words[i] = magnitude == 0x7cu
                                   ? (0x7f800000u | ((uint32_t(byte) & 0x80u) << 24))
                                   : 0x7fc00000u;
#else
                const float value = decode(byte);
                __builtin_memcpy(words + i, &value, sizeof(value));
#endif
            } else {
                // Region operator's exact software E4M3FN mapping (signed zero/NaN).
                const uint32_t magnitude = byte & 0x7fu;
                const uint32_t encoded = magnitude << 20;
                float value;
                __builtin_memcpy(&value, &encoded, sizeof(value));
                value *= 0x1p120f;
                __builtin_memcpy(words + i, &value, sizeof(value));
                words[i] |= (uint32_t(byte) & 0x80u) << 24;
                if (magnitude == 0x7fu) words[i] = 0x7fc00000u;
            }
        }
        // Finite FP8 values are exactly representable in BF16. Preserve NaNs
        // even when the FP32 decoder places their payload in the lower bits.
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t byte = static_cast<uint8_t>(bits >> (8 * i));
            if (E5M2 ? ((byte & 0x7fu) > 0x7cu) : ((byte & 0x7fu) == 0x7fu))
                words[i] = 0x7fc00000u;
        }
#endif
    }

    __device__ static __forceinline__ sparse_attention_detail::mmac::Half4 decode4(uint32_t bits) {
        return paged_decode4<Fp8Cache>(bits);
    }

    __device__ static __forceinline__ KFragment load_k(const Element *p) {
        KFragment result;
        __builtin_memcpy(&result, p, sizeof(result));
        return result;
    }
    __device__ static __forceinline__ sparse_attention_detail::mmac::Vec8 shuffle_k(KFragment k, int lane) {
        return {decode4(__shfl(k[0], lane, 64)), decode4(__shfl(k[1], lane, 64))};
    }
    __device__ static __forceinline__ sparse_attention_detail::mmac::Half4 lane_v(
        const VFragment *values, int d) {
        return paged_lane_v<Fp8Cache>(values, d);
    }
};

// E5M2 bytes embed exactly in binary16 as byte << 8.
__device__ __forceinline__ void paged_widen_e5(uint32_t bits, uint32_t *words) {
    static_assert(sizeof(__half2) == 4, "two packed binary16 values required");
    static_assert(sizeof(float2) == 8, "two packed FP32 values required");
    const auto halves = paged_e5_half4(bits);
    __half2 lo_half, hi_half;
    __builtin_memcpy(&lo_half, &halves, 4);
    __builtin_memcpy(&hi_half, reinterpret_cast<const char *>(&halves) + 4, 4);
    const float2 lo = __half22float2(lo_half);
    const float2 hi = __half22float2(hi_half);
    __builtin_memcpy(words, &lo, 8);
    __builtin_memcpy(words + 2, &hi, 8);
}

// Use original E5 bytes to identify NaNs, independent of the widened payload.
template<bool PackedNan>
__device__ __forceinline__ void paged_e5_half_words4(uint32_t bits, uint32_t *words) {
    if constexpr (PackedNan) bits = paged_canonical_e5_word(bits);
    paged_widen_e5(bits, words);
    if constexpr (!PackedNan) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t magnitude = (bits >> (8 * i)) & 0x7fu;
            if (magnitude > 0x7cu) words[i] = 0x7fc00000u;
        }
    }
}

// Exact E4M3FN -> binary16 -> FP32 mapping.
// Magnitude bits embed at half bit 7; scaling by 2^8 restores the E4 bias.
// Bytes 01..07/81..87 become half subnormals: exhaustive device tests are required.
__device__ __forceinline__ void paged_e4_half_words4(uint32_t bits, uint32_t *words) {
    static_assert(sizeof(__half2) == 4, "two packed binary16 values required");
    static_assert(sizeof(float2) == 8, "two packed FP32 values required");
    using Float2 = __attribute__((ext_vector_type(2))) float;
    // For each FP8 byte x, the half bytes are [(x&1)<<7, ((x>>1)&0x3f)|(x&0x80)].
    // Build all four byte bit-planes together before the two lane-local V_PERMs.
    const uint32_t low_bytes = (bits << 7) & 0x80808080u;
    const uint32_t high_bytes = ((bits >> 1) & 0x3f3f3f3fu) | (bits & 0x80808080u);
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__))
    // V_PERM selectors 4..7 name src0, 0..3 name src1.
    const uint32_t lo_bits = __builtin_amdgcn_perm(high_bytes, low_bytes, 0x05010400u);
    const uint32_t hi_bits = __builtin_amdgcn_perm(high_bytes, low_bytes, 0x07030602u);
#else
    const uint32_t lo_bits = (low_bytes & 0xffu) | ((high_bytes & 0xffu) << 8) |
                             ((low_bytes & 0xff00u) << 8) | ((high_bytes & 0xff00u) << 16);
    const uint32_t hi_bits = ((low_bytes >> 16) & 0xffu) | ((high_bytes >> 8) & 0xff00u) |
                             ((low_bytes >> 8) & 0xff0000u) | (high_bytes & 0xff000000u);
#endif
    __half2 lo_half, hi_half;
    __builtin_memcpy(&lo_half, &lo_bits, 4);
    __builtin_memcpy(&hi_half, &hi_bits, 4);
    const float2 lo_decoded = __half22float2(lo_half);
    const float2 hi_decoded = __half22float2(hi_half);
    Float2 lo, hi;
    __builtin_memcpy(&lo, &lo_decoded, 8);
    __builtin_memcpy(&hi, &hi_decoded, 8);
    const Float2 scale = {0x1p8f, 0x1p8f};
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_hcu_pk_mul_f32) && \
    (defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__))
    lo = __builtin_hcu_pk_mul_f32(lo, scale);
    hi = __builtin_hcu_pk_mul_f32(hi, scale);
#else
    lo *= scale;
    hi *= scale;
#endif
    __builtin_memcpy(words, &lo, 8);
    __builtin_memcpy(words + 2, &hi, 8);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        // E4 NaN embeds as finite half +/-1.875, not as half NaN.
        const uint32_t magnitude = (bits >> (8 * i)) & 0x7fu;
        if (magnitude == 0x7fu) words[i] = 0x7fc00000u;
    }
}

// Private mixed storage: K keeps E5 bytes with NaNs canonicalized once to
// 0x7e; finite/Inf/signed-zero values are unchanged. V alone widens to BF16.
// PV uses BF16 MMAC with FP32 accumulation. The gfx936 specialization may
// use FP16 QK only after proving that Q converts exactly; K E5 values embed
// exactly in FP16. Public Q/output remain BF16 and public K/V remain FP8.
// Both compact owners have identical *element*
// strides, so a shared numeric offset remains valid for both typed pointers.
// Semantic K/V scales remain at their original score/output sites.
template<class SourceCache>
struct MixedPagedCache : SourceCache {
    using KElement = typename SourceCache::KElement;
    using VElement = at::BFloat16;
    using VFragment = Bf16Cache::VFragment;
    static constexpr bool mixed_predecoded = true;
    static constexpr bool shared_offsets = true;
    // The private prepass canonicalizes every E5 NaN byte once. Avoid
    // repeating that four-byte classification on every attention tile.
    __device__ static __forceinline__ sparse_attention_detail::mmac::Vec8 shuffle_k(
        typename SourceCache::KFragment key, int lane) {
        return {SourceCache::decode4_canonical(__shfl(key[0], lane, 64)),
                SourceCache::decode4_canonical(__shfl(key[1], lane, 64))};
    }
    __device__ static __forceinline__ VFragment lane_v(const VFragment *values, int d) {
        return Bf16Cache::lane_v(values, d);
    }
    using SourceCache::decode;
    __device__ static __forceinline__ float decode(VElement value) { return float(value); }
};

template <class SourceCache> struct CompactVPagedCache : MixedPagedCache<SourceCache> {
    static_assert(SourceCache::fp8 && SourceCache::e5 && SourceCache::packed_nan,
                  "compact private V is a canonical E5-only policy");
    using VElement = uint8_t;
    using VFragment = uint32_t;
    // Exact old E5->BF16 operand path, used when even one rounded P cannot
    // make a finite/exact half roundtrip. Do not change P's BF16 rounding.
    __device__ static __forceinline__ sparse_attention_detail::mmac::Half4 lane_v(const VFragment* values,
                                                                                  int d) {
        const int chunk = d / 4, component = d % 4;
        const uint32_t packed = paged_pack_v_column(values[chunk], values[4 + chunk],
                                                   values[8 + chunk], values[12 + chunk], component);
        // Private preparation already canonicalized every NaN byte. Decode
        // exactly four selected values once, rather than four complete words.
        return SourceCache::decode4_canonical(packed);
    }
};

template <class Cache> struct PagedCompactV : std::false_type {};
template <class SourceCache> struct PagedCompactV<CompactVPagedCache<SourceCache>> : std::true_type {};

// Exact half-based decoding on gfx936; other targets retain their decoder.
template<bool E5M2, bool PackedNan = false, bool SharedOffsets = false>
struct Fp8CacheViaHalf : Fp8Cache<E5M2> {
    static constexpr bool packed_nan = PackedNan;
    static constexpr bool shared_offsets = SharedOffsets;
    // Preparation gives both owners identical element strides.
    using PreparedCache = MixedPagedCache<Fp8CacheViaHalf<E5M2, PackedNan, true>>;
    using Element = typename Fp8Cache<E5M2>::Element;
    using KFragment = typename Fp8Cache<E5M2>::KFragment;
    using VFragment = typename Fp8Cache<E5M2>::VFragment;
    __device__ static __forceinline__ void decode_words4(uint32_t bits, uint32_t *words) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
        if constexpr (E5M2) paged_e5_half_words4<PackedNan>(bits, words);
        else paged_e4_half_words4(bits, words);
#else
        Fp8Cache<E5M2>::decode_words4(bits, words);
#endif
    }

    __device__ static __forceinline__ sparse_attention_detail::mmac::Half4 decode4(uint32_t bits) {
        return paged_decode4<Fp8CacheViaHalf>(bits);
    }

    // Private Mixed K only: the producer already mapped all NaNs to 0x7e.
    // E5 finite/Inf/zero embed exactly in half as byte<<8; canonical half
    // 0x7e00 widens to FP32 0x7fc00000, hence BF16 0x7fc0. No reclassification.
    __device__ static __forceinline__ sparse_attention_detail::mmac::Half4 decode4_canonical(
        uint32_t bits) {
        static_assert(E5M2, "precanonicalized K is an E5-only private policy");
        uint32_t words[4];
        paged_widen_e5(bits, words);
        const sparse_attention_detail::mmac::Words2 packed = {
            (words[0] >> 16) | words[1], (words[2] >> 16) | words[3]};
        sparse_attention_detail::mmac::Half4 result;
        __builtin_memcpy(&result, &packed, sizeof(result));
        return result;
    }

    __device__ static __forceinline__ sparse_attention_detail::mmac::Vec8 shuffle_k(KFragment k, int lane) {
        return {decode4(__shfl(k[0], lane, 64)), decode4(__shfl(k[1], lane, 64))};
    }

    __device__ static __forceinline__ sparse_attention_detail::mmac::Half4 lane_v(
        const VFragment *values, int d) {
        return paged_lane_v<Fp8CacheViaHalf>(values, d);
    }
};

// ---- Private FP8 preparation: metadata and KV stay on the current stream ----
constexpr int kPagedRouteWaves = 4;
constexpr int kPagedSummaryWaves = 4;

// Canonicalize K NaNs once and exactly widen V for each logical page, independently
// of the potentially huge, mixed-layer physical cache backing. Repeated table
// pages may be duplicated; invalid source pages are never dereferenced.
// One block page axis and one wave per token/head remove per-element INT64
// divisions. Invalid pages only write their -1 table entry: attention masks
// that page, so zero-filling its unused temporary storage is unnecessary.
template<class Cache>
__global__ void sparse_gqa_paged_attention_predecode_kernel(
    const typename Cache::KElement *k, const typename Cache::VElement *v,
    const int32_t *table, uint8_t *compact_k, at::BFloat16 *decoded_v,
    int32_t *decoded_table, int token_heads, int page_size, int kv_heads,
    int64_t source_pages, int64_t ts0, CacheStrides ks, CacheStrides vs,
    hytlass::FastDivmod table_divmod, hytlass::FastDivmod head_divmod,
    const int32_t *active_limits) {
#if defined(__gfx936__)
    const int logical_page = blockIdx.y;
    int table_column = 0;
    const int request = table_divmod.divmod(table_column, logical_page);
    // All threads in the block read the same entry and take the same page
    // validity branch. Table initialization is performed by exactly one lane.
    // Prefix bound is rebuilt from this call's valid selected indices.
    // Still launch every table slot so inactive entries are rewritten to -1.
    const bool active = !active_limits || table_column <= active_limits[request];
    const int32_t source_page = active
        ? table[int64_t(request) * ts0 + table_column] : -1;
    const bool valid = source_page >= 0 && int64_t(source_page) < source_pages;
    if (blockIdx.x == 0 && threadIdx.x == 0)
        decoded_table[logical_page] = valid ? int32_t(logical_page) : -1;
    if (!valid) return;
    const int token_head = int(blockIdx.x) * 4 + int(threadIdx.x) / 64;
    if (token_head >= token_heads) return;
    int head = 0;
    const int token = head_divmod.divmod(head, token_head);
    const int column = (int(threadIdx.x) & 63) * 4;
    const int64_t k_base = int64_t(source_page) * ks.block + int64_t(token) * ks.token +
                           int64_t(head) * ks.head;
    const int64_t v_base = int64_t(source_page) * vs.block + int64_t(token) * vs.token +
                           int64_t(head) * vs.head;
    uint32_t kb, vb;
    __builtin_memcpy(&kb, k + k_base + column, sizeof(kb));
    __builtin_memcpy(&vb, v + v_base + column, sizeof(vb));
    // Preserve every finite/Inf/zero byte; map only E5 NaNs to positive
    // canonical 0x7e, exactly matching the direct K decoder's old behavior.
    kb = paged_canonical_e5_word(kb);
    const auto value = Cache::decode4(vb);
    // Two owning tensors avoid dtype-reinterpreted or non-owning views.  They
    // share head-major logical element coordinates, not storage or byte stride.
    const int64_t destination = ((int64_t(logical_page) * kv_heads + head) * page_size +
                                 token) * 256 + column;
    __builtin_memcpy(compact_k + destination, &kb, sizeof(kb));
    __builtin_memcpy(decoded_v + destination, &value, sizeof(value));
#endif
}

// Persistent prefix preparation: one request axis plus shape-only LP slices.
// Routed calls pack the selected prefixes into a bounded private workspace.
// The decoded table is cleared to -1 before every call/replay.
template<class Cache, bool Routed, bool CompactV>
__global__ void sparse_gqa_paged_attention_predecode_prefix_kernel(
    const typename Cache::KElement *k, const typename Cache::VElement *v,
    const int32_t *table, uint8_t *compact_k, std::conditional_t<CompactV, uint8_t, at::BFloat16> *decoded_v,
    int32_t *decoded_table, int token_heads, int page_size, int kv_heads,
    int64_t source_pages, int64_t table_width, int64_t ts0,
    CacheStrides ks, CacheStrides vs, hytlass::FastDivmod head_divmod,
    const int32_t *active_limits, const int32_t *mixed_route = nullptr) {
#if defined(__gfx936__)
    if constexpr (Routed) {
        if (!*mixed_route) return;
    }
    const int64_t request = blockIdx.y;
    int64_t destination_page = request * table_width;
    if constexpr (Routed)
        destination_page = mixed_route[request + 1];
    const int token_head = int(blockIdx.x) * 4 + int(threadIdx.x) / 64;
    if (token_head >= token_heads) return;
    int head = 0;
    const int token = head_divmod.divmod(head, token_head);
    const int column = (int(threadIdx.x) & 63) * 4;
    const int64_t destination_within =
        (int64_t(head) * page_size + token) * 256 + column;
    const int limit = active_limits[request];
    // Shape-only LP partitions keep small-page calls from becoming a handful
    // of long-lived CTAs. Each logical page belongs to exactly one z slice.
    // INT64 increment also protects a last column near INT32_MAX.
    for (int64_t logical_column = blockIdx.z; logical_column <= int64_t(limit);
         logical_column += int64_t(gridDim.z)) {
        const int32_t source_page = table[request * ts0 + logical_column];
        if (source_page < 0 || int64_t(source_page) >= source_pages)
            continue;
        const int64_t table_entry = request * table_width + logical_column;
        const int64_t private_page = destination_page + logical_column;
        if (blockIdx.x == 0 && threadIdx.x == 0)
            decoded_table[table_entry] = int32_t(private_page);
        const int64_t k_base =
            int64_t(source_page) * ks.block + int64_t(token) * ks.token +
            int64_t(head) * ks.head + column;
        const int64_t v_base =
            int64_t(source_page) * vs.block + int64_t(token) * vs.token +
            int64_t(head) * vs.head + column;
        uint32_t kb, vb;
        __builtin_memcpy(&kb, k + k_base, sizeof(kb));
        __builtin_memcpy(&vb, v + v_base, sizeof(vb));
        kb = paged_canonical_e5_word(kb);

        const int64_t destination =
            private_page * int64_t(kv_heads) * page_size * 256 + destination_within;
        __builtin_memcpy(compact_k + destination, &kb, sizeof(kb));
        if constexpr (CompactV) {
            vb = paged_canonical_e5_word(vb);
            __builtin_memcpy(decoded_v + destination, &vb, sizeof(vb));
        } else {
            const auto value = Cache::decode4(vb);
            __builtin_memcpy(decoded_v + destination, &value, sizeof(value));
        }
    }
#endif
}

// Route using the currently selected prefix, which is rebuilt every replay.
// Slot zero is the route flag. The remaining slots hold the starting page of
// each request in the private K/V owners, used only when Mixed was selected.
template <int Unused = 0>
__global__ void sparse_gqa_paged_attention_choose_route_kernel(
    const int32_t* active_limits, int32_t* mixed_route, int64_t requests, int64_t page_size, int64_t kv_heads,
    const int32_t* indices, int64_t rows, int64_t width, int64_t row_stride, const int32_t* direct_proof, bool wide_e5_rows) {
#if defined(__gfx936__)
    const uint32_t budget_pages = paged_mixed_budget_pages(page_size, kv_heads);
    const uint32_t rejected = budget_pages + 1;
    __shared__ int local_rows_by_wave[kPagedRouteWaves];
    __shared__ int wide_stats_by_wave[kPagedRouteWaves];
    const int wave = threadIdx.x / 64;
    const int lane = threadIdx.x % 64;
    uint32_t pages = rejected;
    // A direct-only reader can reuse the locality probe without a prefix scan.
    if (active_limits && (!direct_proof || !*direct_proof)) {
        pages = 0;
        for (int64_t request = lane; request < requests; request += 64) {
            const int32_t limit = active_limits[request];
            if (limit >= 0)
                pages = min(rejected, pages + uint32_t(limit) + 1);
        }
#pragma unroll
        for (int delta = 32; delta > 0; delta /= 2) {
            pages = min(rejected, pages + __shfl_xor(pages, delta, 64));
        }
    }
    // Raw readers trade register pressure for arithmetic throughput. Estimate
    // locality using a bounded, graph-replay-safe sample of logical index rows.
    // Only the choice of reader changes. Both consume every valid index.
    if (pages > budget_pages) {
        int local_rows = 0;
        int wide_stats = 0;
        if (width >= 64) {
            for (int sample = wave; sample < 8; sample += kPagedRouteWaves) {
                const int64_t row = (rows / 8) * sample + rows / 16;
                const int token = indices[row * row_stride + lane];
                // Direct-only calls already selected the raw reader. Only the width vote matters.
                if (active_limits) {
                    const int next = __shfl_down(token, 1, 64);
                    const int near = lane < 63 && token >= 0 && next >= 0 && (token >> 8) == (next >> 8);
                    bool overlap = false;
#pragma unroll
                    for (int j = 32; j < 64; ++j) {
                        const int other = __shfl(token, j, 64);
                        overlap |= token >= 0 && other >= 0 && (token >> 10) == (other >> 10);
                    }
                    const int matches = __popcll(__ballot(lane < 32 && overlap));
                    const int neighbors = __popcll(__ballot(near));
                    local_rows += matches >= 11 || neighbors >= 30;
                }
                if (wide_e5_rows) {
                    // Low four-token-group locality favors more simultaneous
                    // rows. Dense, fully ordered or non-grouped samples retain
                    // the original schedule. Recompute on every Graph replay.
                    const int group_base = __shfl(token, lane & ~3, 64);
                    const int next_group = __shfl_down(token, 4, 64);
                    const bool leader = (lane & 3) == 0 && lane < 60;
                    const bool grouped = group_base >= 0 && (group_base & 3) == 0 &&
                        uint32_t(token) == uint32_t(group_base) + (lane & 3);
                    const int nearby_groups = __popcll(__ballot(leader && (token >> 8) == (next_group >> 8)));
                    const bool unordered = __ballot(leader && next_group < token) != 0;
                    wide_stats += nearby_groups + ((unordered && __all(grouped)) ? 256 : 0);
                }
            }
        }
        if (lane == 0) {
            if (active_limits) local_rows_by_wave[wave] = local_rows;
            if (wide_e5_rows) wide_stats_by_wave[wave] = wide_stats;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int selected = 1;
            if (active_limits) {
                int total = 0;
#pragma unroll
                for (int j = 0; j < kPagedRouteWaves; ++j) total += local_rows_by_wave[j];
                selected = total >= 4;
            }
            if (wide_e5_rows && selected) {
                int sum = 0;
#pragma unroll
                for (int j = 0; j < kPagedRouteWaves; ++j) sum += wide_stats_by_wave[j];
                if ((sum >> 8) == 8 && (sum & 255) <= 40) selected = 2;
            }
            mixed_route[1] = selected;
        }
    }
    if (threadIdx.x == 0) {
        // Saturation also handles enormous INT32 limits without overflowing
        // sums; rejected<=49153, and its sum with any positive INT32 limit
        // or another rejected counter stays within UINT32.
        const bool use_mixed = pages <= budget_pages;
        *mixed_route = use_mixed ? 1 : 0;
        if (use_mixed) {
            int32_t next_page = 0;
            for (int64_t request = 0; request < requests; ++request) {
                mixed_route[request + 1] = next_page;
                next_page += active_limits[request] + 1;
            }
        }
    }
#endif
}

// Explicit private initialization keeps both metadata resets in the measured
// paged GPU sequence and avoids separate generic Tensor fill launches.
template <int Unused = 0>
__global__ void sparse_gqa_paged_attention_initialize_kernel(int32_t* decoded_table, int32_t* active_limits,
                                                             int64_t table_entries, int64_t requests,
                                                             int32_t* direct_proof, const int32_t* indices,
                                                             int64_t rows, int64_t width, int64_t is0,
                                                             const int32_t* table, int64_t ts0, int64_t tw,
                                                             int64_t pages, const int32_t* row_request,
                                                             hytlass::FastDivmod div, int budget_pages) {
#if defined(__gfx936__)
    // One valid token whose logical page starts beyond the entire private
    // budget proves the direct route. A miss still runs the full summary.
    if (direct_proof && blockIdx.x == 0 && threadIdx.x < 64) {
        const int lane = threadIdx.x;
        bool rejected = false;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int64_t row = (rows / 4) * i + rows / 8;
            const int req = row_request[row];
            const int tok = indices[row * is0 + (width / 4) * i + lane];
            if (req >= 0 && req < requests && tok >= 0) {
                const int logical = div.div(tok);
                if (logical >= budget_pages && logical < tw) {
                    const int physical = table[int64_t(req) * ts0 + logical];
                    rejected |= physical >= 0 && int64_t(physical) < pages;
                }
            }
        }
        bool proof = __ballot(rejected) != 0;
        if (!lane)
            *direct_proof = int(proof);
    }
    for (int64_t slot = int64_t(blockIdx.x) * 256 + threadIdx.x; slot < table_entries;
         slot += int64_t(gridDim.x) * 256) {
        decoded_table[slot] = -1;
        if (slot < requests)
            active_limits[slot] = -1;
    }
#endif
}

// Per-row work bound; unlike expanded metadata, this writes only M ints.
// The routed gfx936 reader can also use a negative entry as a proved prefix
// length. Nonnegative entries retain the original tile-count meaning.
template<int ProvePrefix = 0>
__global__ void sparse_gqa_paged_attention_last_tile_kernel(
    const int32_t *indices, const int32_t *table, const int32_t *requests,
    int32_t *row_tiles, int32_t *active_limits, int64_t topk, int64_t is0, int64_t ts0,
    int64_t num_requests, int64_t table_width, int64_t source_pages,
    hytlass::FastDivmod page_lookup, const int32_t* direct_proof, int64_t rows) {
#if defined(__gfx936__)
    if (direct_proof && *direct_proof) return;
    const int lane = threadIdx.x % 64;
    for (int64_t row = int64_t(blockIdx.x) * kPagedSummaryWaves + threadIdx.x / 64;
         row < rows; row += int64_t(gridDim.x) * kPagedSummaryWaves) {
        const int32_t request = requests[row];
        int local_last = -1, local_page = -1;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
        constexpr bool CheckPrefix = ProvePrefix != 0;
#else
        constexpr bool CheckPrefix = false;
#endif
        int local_valid = 0;
        if (request >= 0 && int64_t(request) < num_requests) {
            // The per-token validity test reads only (request, logical_page), and a
            // block owns one row hence one request, so it has at most table_width
            // distinct answers here. One wave vote per 64 pages resolves all of
            // them up front and the hot loop tests a bit, instead of issuing one
            // divergent table[] gather per token. Wider tables keep the gather.
            constexpr int MaskWords = 4;
            constexpr int MaskPages = MaskWords * 64;
            const int32_t *const trow = table + int64_t(request) * ts0;
            const bool voted = table_width <= int64_t(MaskPages);
            uint64_t valid[MaskWords];
            int high_page = -1, valid_pages = 0;
            if (voted) {
#pragma unroll
                for (int w = 0; w < MaskWords; ++w) {
                    const int page = w * 64 + lane;
                    bool ok = false;
                    if (int64_t(page) < table_width) {
                        const int32_t physical_page = trow[page];
                        ok = physical_page >= 0 && int64_t(physical_page) < source_pages;
                    }
                    valid[w] = __ballot(ok);
                    valid_pages += __popcll(valid[w]);
                    if (valid[w] != 0ull) high_page = w * 64 + 63 - __clzll(valid[w]);
                }
            }
            // Valid pages equal to the prefix [0, high_page] -- a densely filled
            // block_table -- make validity one token compare, since
            // token/page_size <= high_page iff token < (high_page+1)*page_size.
            // The page number then matters only for max(logical_page), and
            // dividing by a positive page size is monotone non-decreasing, so
            // max(token)/page_size == max(token/page_size) over the same set. The
            // divide therefore leaves the loop and runs once on the survivor.
            const bool prefix_pages = voted && valid_pages == high_page + 1 &&
                topk <= int64_t(0x40000000);
            const int32_t *const irow = indices + row * is0;
            if (prefix_pages) {
                const int64_t token_limit =
                    (int64_t(high_page) + 1) * int64_t(page_lookup.divisor);
                const int topk_slots = int(topk);
                int local_token = -1;
                for (int slot = lane; slot < topk_slots; slot += 64) {
                    const int32_t token = irow[slot];
                    if (token >= 0 && int64_t(token) < token_limit) {
                        local_last = slot;
                        local_token = max(local_token, token);
                        if constexpr (CheckPrefix) ++local_valid;
                    }
                }
                if (local_token >= 0) {
                    int offset = 0;
                    local_page = page_lookup.divmod(offset, local_token);
                }
            } else {
                for (int64_t slot = lane; slot < topk; slot += 64) {
                    const int32_t token = irow[slot];
                    if (token >= 0) {
                        int offset = 0;
                        const int logical_page = page_lookup.divmod(offset, token);
                        bool ok = false;
                        if (voted) {
                            if (unsigned(logical_page) < unsigned(MaskPages)) {
                                uint64_t word = 0;
#pragma unroll
                                for (int w = 0; w < MaskWords; ++w)
                                    if ((logical_page >> 6) == w) word = valid[w];
                                ok = ((word >> (logical_page & 63)) & 1ull) != 0ull;
                            }
                        } else if (int64_t(logical_page) < table_width) {
                            const int32_t physical_page = trow[logical_page];
                            ok = physical_page >= 0 && int64_t(physical_page) < source_pages;
                        }
                        if (ok) {
                            local_last = int(slot);
                            local_page = max(local_page, logical_page);
                            if constexpr (CheckPrefix) ++local_valid;
                        }
                    }
                }
            }
        }
        // All 64 threads reconverge here, including threads with no input slot.
        // Exact wave max replaces shared arrays and eight block barriers.
#pragma unroll
        for (int delta = 32; delta > 0; delta /= 2) {
            local_last = max(local_last, __shfl_xor(local_last, delta, 64));
            local_page = max(local_page, __shfl_xor(local_page, delta, 64));
            if constexpr (CheckPrefix) local_valid += __shfl_xor(local_valid, delta, 64);
        }
        if (lane == 0) {
            int32_t row_work = int32_t((int64_t(local_last) + 16) / 16);
            if constexpr (CheckPrefix) {
                // Each slot is counted once, after validating request, token,
                // logical page and its physical mapping. Equality rules out holes.
                if (local_valid != 0 && local_valid == local_last + 1)
                    row_work = -local_valid;
            }
            row_tiles[row] = row_work;
            if (request >= 0 && int64_t(request) < num_requests && local_page >= 0)
                atomicMax(active_limits + request, local_page);
        }
    }
#endif
}

// ---- G8 ordering and the independent G8/G12 wave reader ----
// Sample locality and adjacent queries to select a candidate reader.
// Samples are scheduling hints only. Both paired readers recheck the full input.
// A complete grouped wave resolves 64 four-token runs. For short pages
// the compact reader uses one independent address per lane instead.
constexpr int kGroupedAddressSpan = 64 * 4;
template<class Reader> struct G8CompactReader : Reader {};
template<class Reader> inline constexpr bool kG8Compact = false;
template<class Reader> inline constexpr bool kG8Compact<G8CompactReader<Reader>> = true;
constexpr int kOrderWaves = 8;
static_assert(kMinHalfSlots >= 4 * 64, "G8 order probe reads four slots per lane");
template <int Unused = 0>
__global__ __launch_bounds__(64 * kOrderWaves) void g8_order_probe(const int *ids, const int *requests, int64_t rows,
                               int64_t stride, int *policy, bool try_packed, bool long_context,
                               const g8_pair::RequestSpan *span) {
#if defined(__gfx936__)
    if (span) {
        if (!span->use_order_probe) {
            if (!threadIdx.x) *policy = 0;
            return;
        }
        const int64_t start = span->start;
        ids += start * stride;
        requests += start;
        rows = span->rows;
    }
    const int wave = threadIdx.x / 64, lane = threadIdx.x % 64;
    const int64_t row = 2 * ((2 * wave + 1) * (rows / 2) / (2 * kOrderWaves));
    __shared__ int votes[kOrderWaves];
    const int *a = ids + row * stride, *b = a + stride;
    const int pa = __shfl(try_packed && !lane ? g8_pair::descending_prefix(a) : -1, 0, 64);
    const int pb = __shfl(try_packed && !lane ? g8_pair::descending_prefix(b) : -1, 0, 64);
    const int base = 4 * lane;
    const int l = a[g8_pair::quad_slot(base, 0, pa)], r = b[g8_pair::quad_slot(base, 0, pb)];
    const bool grouped = l >= 0 && r >= 0 && ((l | r) & 3) == 0 &&
                         uint32_t(a[g8_pair::quad_slot(base, 3, pa)]) == uint32_t(l) + 3 &&
                         uint32_t(b[g8_pair::quad_slot(base, 3, pb)]) == uint32_t(r) + 3;
    const int prev = __shfl_up(l, 1, 64);
    const int near = __popcll(__ballot(lane > 0 && (prev >> 8) == (l >> 8)));
    bool hit = false;
#pragma unroll
    for (int i = 0; i < 64; ++i) hit |= l == __shfl(r, i, 64);
    const int common = __popcll(__ballot(hit));
    const bool ok = __ballot(!grouped) == 0 && requests[row] == requests[row + 1];
    // Prefer striding when each list has locality but the two lists
    // have little in common. Preserve the usual order if inconclusive.
    const bool low = ok && near >= 8 && common <= 8;
    const bool aligned_pair = __ballot(l != r) == 0 && pa == pb &&
                              a[0] == b[0] && requests[row] == requests[row + 1];
    if (!lane) votes[wave] = aligned_pair ? 2 : (low ? 1 : (ok ? g8_pair::kPolicy : 0));
    __syncthreads();
    if (threadIdx.x == 0) {
        int spread = 0, matched = 0, grouped_pairs = 0;
#pragma unroll
        for (int i = 0; i < kOrderWaves; ++i) {
            spread += votes[i] == 1;
            matched += votes[i] == 2;
            grouped_pairs += votes[i] == g8_pair::kPolicy;
        }
        // A sample is only a hint. The paired reader rechecks every slot.
        if (matched >= kOrderWaves - 1) *policy = 2;
        else if (long_context && try_packed && grouped_pairs + spread >= kOrderWaves / 2)
            *policy = g8_pair::kPolicy;
        else if (spread >= kOrderWaves - 1) *policy = 1;
        else *policy = try_packed && grouped_pairs >= kOrderWaves / 2 ? g8_pair::kPolicy : 0;
    }
#endif
}

// Sampled G8 prefill uses a request span instead of routed tile counts.
template<bool SampleOrder>
using HalfReaderRowMetadata = std::conditional_t<SampleOrder, g8_pair::RequestSpan, int32_t>;

// Independent G12/G8 query waves on gfx936. Bounded private caches can
// use 32-bit offsets; raw pages retain the public table and 64-bit strides.
template<class Cache, class PageLookup = hytlass::FastDivmod, bool ProvedRoute = false, int Rows = 4,
         int Group = kGroup, bool Split = false, bool SampleOrder = false, bool SharePair = false>
__global__ __launch_bounds__(Rows * 64) void sparse_gqa_paged_attention_half_qk_kernel(
    const at::BFloat16 *q, const typename Cache::KElement *k, const typename Cache::VElement *v,
    const int32_t *indices, const int32_t *table, const int32_t *requests, PagedOutput out,
    int64_t rows, int64_t pages, int64_t table_width, int64_t num_requests, int64_t topk,
    int64_t qs0, int64_t qs1, CacheStrides ks, int64_t is0, int64_t ts0,
    int64_t os0, int64_t os1, const float *k_scale_ptr, const float *v_scale_ptr,
    PageLookup page_lookup, const HalfReaderRowMetadata<SampleOrder> *row_metadata,
    const int32_t *mixed_route, const int32_t *index_order,
    float *partial = nullptr, float *lse = nullptr) {
#if defined(__gfx936__)
    constexpr bool Raw = !Cache::mixed_predecoded;
    static_assert(Cache::fp8 && ((Cache::e5 && Cache::packed_nan && Cache::shared_offsets) ||
                                 (!Cache::e5 && Group == 8)),
                  "the gfx936 E5 reader requires shared K/V element strides");
    if (mixed_route && (Raw ? *mixed_route != 0 : *mixed_route == 0)) return;
    if constexpr (Raw && !Split) {
        if (mixed_route && mixed_route[1] != (Rows == 8 ? 2 : 1)) return;
    }
    using namespace sparse_attention_detail::mmac;
    static_assert(Group == kGroup || (Group == 8 && Raw && !ProvedRoute));
    const int lane = threadIdx.x % 64;
    const int r = lane % 16, g = lane / 16;
    int64_t row = int64_t(blockIdx.x) * Rows + threadIdx.x / 64;
    constexpr bool Compact = SampleOrder && kG8Compact<Cache>;
    constexpr bool SingleReader = SampleOrder && !SharePair && !Compact;
    int policy = 0;
    if constexpr (SampleOrder) {
        static_assert(Raw && Cache::e5 && !Split && Rows == 1 && Group == 8);
        // G8 reads a scalar here. Only the G12 reader uses a reordered list.
        policy = *index_order;
        const auto *span = row_metadata;
        if (span) {
            const int64_t start = span->start;
            rows = span->rows;
            q += start * qs0;
            indices += start * is0;
            requests += start;
            g8_pair::offset_output(out, start, os0);
        }
        if constexpr (SharePair) {
            if (policy != 2 || 2 * row >= rows) return;
            const int64_t flag = 1 + row * gridDim.y + blockIdx.y;
            if (!lane) const_cast<int32_t*>(index_order)[flag] = 0;
            row *= 2;
            if (row+1 >= rows || requests[row] != requests[row+1]) return;
            const auto *x = indices + row * is0;
            const auto *y = x + is0;
            int mismatch = 0;
            for (int i=lane; i<topk; i+=64) mismatch |= x[i]^y[i];
            if (__ballot(mismatch != 0)) return;
        } else {
            if (row >= rows) return;
            if (!Compact && (policy == 2 || policy == g8_pair::kPolicy) &&
                index_order[1 + (row / 2) * gridDim.y + blockIdx.y]) return;
        }
        if (policy == 1) {
            // Transpose complete groups of rows. Keep a short tail in place.
            constexpr int Step = 4;
            const int64_t per = rows / Step;
            if (row < per * Step) row = (row % per) * Step + row / per;
        }
    }
    if (row >= rows) return;
    const int64_t kv_head = blockIdx.y;
    const int64_t first_head = kv_head * Group;
    const int64_t request = requests[row];
    const bool request_valid = request >= 0 && request < num_requests;
    const float k_scale = *k_scale_ptr;
    int64_t tiles = (topk + 15) / 16;
    int64_t slot_limit = topk;
    bool proved_prefix = false;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
    constexpr bool ReadProvedPrefix = ProvedRoute;
#else
    constexpr bool ReadProvedPrefix = false;
#endif
    if constexpr (!SampleOrder) {
        if (row_metadata) {
            int32_t row_work = row_metadata[row];
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
            if constexpr (ReadProvedPrefix)
                row_work = __builtin_amdgcn_readfirstlane(row_work);
#endif
            if constexpr (ReadProvedPrefix) {
                proved_prefix = row_work < 0;
                if (proved_prefix) slot_limit = -int64_t(row_work);
                tiles = proved_prefix ? (slot_limit + 15) / 16 : row_work;
            } else {
                tiles = row_work;
            }
        }
    }
    // Pair adjacent 8-element K fragments and permute Q identically.
    // Wide prefill, unsplit G8 and two-wave decode load contiguous 64-byte K fragments.
    constexpr bool DirectK = Raw && Cache::e5 && (Rows == 8 || (Split && Rows == 2) || (Rows == 1 && Group == 8));
    constexpr bool PairK = Raw && Cache::e5 && Rows == 1 && !DirectK;
    const int key_lane = DirectK ? lane : r * 4 + g;
    // For unsplit G8 single-wave blocks DirectK places K in the consuming
    // lane. Start V first to overlap its loads with local K conversion.
    constexpr bool LocalK = DirectK && !Split && Rows == 1 && Group == 8;
    auto half_key = [](typename Cache::KFragment bits, int lane) -> Vec8 {
        if constexpr (LocalK) return sparse_local_half_key(bits[0], bits[1]);
        else if constexpr (Cache::e5) return paged_half_fragment(bits, lane);
        else return {Cache::unpack_half(__shfl(bits[0], lane, 64)),
                     Cache::unpack_half(__shfl(bits[1], lane, 64))};
    };
    auto bf16_key = [](typename Cache::KFragment bits, int lane) -> Vec8 {
        if constexpr (LocalK) return {Cache::decode4(bits[0]), Cache::decode4(bits[1])};
        else return Cache::shuffle_k(bits, lane);
    };
    auto half_v = [](const auto *v, int d) -> Half4 {
        if constexpr (Cache::e5) return sparse_direct_lane_v_half(v, d);
        else return Cache::unpack_half(Cache::gather_v(v, d));
    };
    auto column = [](int i, int part) {
        if constexpr (DirectK) return part * 64 + i * 8;
        else if constexpr (PairK) return (i / 2) * 64 + part * 16 + (i % 2) * 8;
        else return i * 32 + part * 8;
    };
    const int64_t qrow = row + (SharePair ? r / 8 : 0);
    const int64_t qhead = first_head + (SharePair ? r % 8 : (r < Group ? r : 0));
    Vec8 query[8];
    auto load_query = [&] {
#pragma unroll
        for (int i = 0; i < 8; ++i)
            // Padded MMAC rows never store output. Duplicating head0
            // avoids a zero-object address and preserves the any-failure gate.
            query[i] = load8(q + qrow * qs0 + qhead * qs1 + column(i, g));
    };
    const int32_t* row_indices = indices + row*is0;
    if constexpr (Raw && Group == kGroup) {
        if (index_order && __builtin_amdgcn_readfirstlane(index_order[row*topk]) != kPagedReorderKeepOrder)
            row_indices = index_order + row*topk;
    }
    int64_t begin = 0;
    if constexpr (Split) {
        const int shift = __ffs(gridDim.z) - 1;
        begin = (tiles * blockIdx.z) >> shift;
        tiles = (tiles * (blockIdx.z + 1)) >> shift;
    }
    auto fetch_token = [&](int64_t tile) {
        return g == 0 && tile < tiles && tile * 16 + r < slot_limit && request_valid
            ? row_indices[tile * 16 + r] : -1;
    };
    int32_t private_base = 0;
    if constexpr (ReadProvedPrefix) {
        if (proved_prefix) private_base = mixed_route[request + 1];
    }
    // One wave per block on this path. Cache a short prefix of page IDs,
    // never K/V data. A larger logical page still uses the normal lookup.
    constexpr int PagePrefix = 64;
    __shared__ int32_t page_cache[SampleOrder ? PagePrefix : 1];
    if constexpr (SampleOrder) {
#pragma unroll
        for (int pos = lane; pos < PagePrefix; pos += 64) {
            page_cache[pos] = request_valid && pos < table_width ? table[request * ts0 + pos] : -1;
        }
        __syncthreads();
    }
    auto lookup_page = [&](int token, int &offset) {
        int page = -1;
        offset = 0;
        if (token >= 0) {
            const int logical_page = page_lookup.divmod(offset, token);
            if constexpr (ReadProvedPrefix) {
                // Each active logical prefix was copied to its private base.
                if (proved_prefix) return private_base + logical_page;
            }
            if constexpr (SampleOrder) {
                if (logical_page < PagePrefix) return page_cache[logical_page];
            }
            if (logical_page < table_width) page = table[request * ts0 + logical_page];
        }
        return page;
    };
    // A single wave can look up four tiles at once. The raw reader
    // needs 64-bit offsets because physical pages may be far apart.
    constexpr bool BatchIndices = PairK && !Split;
    auto resolve = [&](int64_t tile) {
        const int64_t col = tile * 16 + lane;
        const int token = request_valid && col < slot_limit && col < tiles * 16 ? row_indices[col] : -1;
        int off = 0;
        const int pg = lookup_page(token, off);
        return pg >= 0 && pg < pages ? int64_t(pg) * ks.block + off * ks.token + kv_head * ks.head
                                      : int64_t(-1);
    };
    int ahead_offset = 0, ahead_page = -1, ahead_token = -1;
    int64_t pending = -1;
    __shared__ int64_t wave_offsets[Compact ? 64 : (SampleOrder ? kGroupedAddressSpan : 1)];
    if constexpr (BatchIndices) pending = resolve(begin);
    else if constexpr (!SampleOrder) {
        ahead_page = lookup_page(fetch_token(begin), ahead_offset);
        ahead_token = fetch_token(begin + 1);
    }
    load_query();
    // The selected compile-time QK body owns recurrence and output; no PV,
    // row max or row sum is live across a runtime precision-loop merge.
    auto consume_tiles = [&](auto half_tag) {
        Float4 pv[16];
#pragma unroll
        for (int d = 0; d < 16; ++d) pv[d] = {0, 0, 0, 0};
        float row_max = -1.0e20f, row_sum = 0.0f;
        using Offset = std::conditional_t<ReadProvedPrefix, int32_t, int64_t>;
        Offset token_base = -1;
        uint64_t mask = 0;
        bool quads = false;
        // G8: keep PV in units of 2^14 while BF16-rounded P*2^14 fits
        // normal binary16 exactly. A uniform flag belongs to this wave
        // only. Never rescale the online softmax denominator inside the loop.
        bool scaled_pv = SampleOrder;
        int64_t pv_fallbacks = 0;
        for (int64_t tile = begin; tile < tiles; ++tile) {
            int first = 0;
            uint64_t live_mask;
            if constexpr (Compact) {
                first = int(tile & 3) * 16;
                if (!first) {
                    const int64_t resolved = resolve(tile);
                    __syncthreads();
                    wave_offsets[lane] = resolved;
                    mask = __ballot(resolved >= 0);
                    __syncthreads();
                }
                live_mask = (mask >> first) & 0xffff;
                if (live_mask == 0) continue;
            } else if constexpr (SampleOrder) {
                // Inspect exactly 256 in-bounds selections per wave. Require
                // all four IDs consecutive, in the same valid physical page.
                // A failed proof or short tail runs the unrestricted reader.
                first = int(tile & 15) * 16;
                if (!first) {
                    quads = false;
                    if (request_valid && tiles - tile >= 16 && slot_limit - tile * 16 >= 256) {
                        int32_t idx[4];
                        __builtin_memcpy(idx, row_indices + tile * 16 + 4 * lane, sizeof(idx));
                        int off = 0;
                        const int pg = lookup_page(idx[0], off);
                        const bool valid = idx[0] >= 0 && pg >= 0 && pg < pages &&
                            uint32_t(off) + 3u < uint32_t(page_lookup.divisor) &&
                            uint32_t(idx[1]) == uint32_t(idx[0]) + 1u &&
                            uint32_t(idx[2]) == uint32_t(idx[0]) + 2u &&
                            uint32_t(idx[3]) == uint32_t(idx[0]) + 3u && idx[3] >= 0;
                        quads = __ballot(!valid) == 0;
                        if (quads) {
                            const int64_t start = int64_t(pg) * ks.block + off * ks.token + kv_head * ks.head;
                            __syncthreads();
#pragma unroll
                            for (int k4 = 0; k4 < 4; ++k4)
                                wave_offsets[lane * 4 + k4] = start + k4 * ks.token;
                            __syncthreads();
                        }
                    }
                }
                live_mask = 0xffff;
                if (!quads) {
                    first &= 63;
                    if (!first) {
                        const int64_t base = resolve(tile);
                        __syncthreads();
                        wave_offsets[lane] = base;
                        mask = __ballot(base >= 0);
                        __syncthreads();
                    }
                    live_mask = (mask >> first) & 0xffff;
                    if (live_mask == 0) continue;
                }
            } else if constexpr (BatchIndices) {
                first = int(tile & 3) * 16;
                if (!first) {
                    token_base = pending;
                    pending = resolve(tile + 4);
                    mask = __ballot(token_base >= 0);
                }
                live_mask = (mask >> first) & 0xffff;
                if (live_mask == 0) continue;
            } else {
                const int page = ahead_page >= 0 && ahead_page < pages ? ahead_page : -1;
                const int offset = ahead_offset;
                ahead_page = lookup_page(ahead_token, ahead_offset);
                ahead_token = fetch_token(tile + 2);
                live_mask = __ballot(page >= 0);
                if (live_mask == 0) continue;
                token_base = page < 0 ? -1 : int64_t(page) * ks.block + offset * ks.token + kv_head * ks.head;
            }
            // Read staged bases in the K and V lane layouts. Keep the
            // unfused path on its original lane broadcast schedule.
            int64_t kb, v_lane[4];
            if constexpr (SampleOrder) {
                static_assert(Rows == 1 && DirectK && !BatchIndices);
                kb = wave_offsets[first + r];
#pragma unroll
                for (int j = 0; j < 4; ++j) v_lane[j] = wave_offsets[first + g + 4 * j];
            } else {
                kb = __shfl(token_base, first + (DirectK ? r : lane / 4), 64);
#pragma unroll
                for (int j = 0; j < 4; ++j) v_lane[j] = __shfl(token_base, first + g + 4 * j, 64);
            }
            const bool valid = kb >= 0;
            typename Cache::VFragment values[16];
            Float4 scores = {0, 0, 0, 0};
            // Share the QK body, but specialize masked loads at compile time.
            auto qk_tile = [&](auto mask_tag) {
                constexpr bool Masked = decltype(mask_tag)::value;
                typename Cache::KFragment window[8];
                if constexpr (LocalK) paged_load_lane_bases<Cache, Masked>(v, v_lane, r, values);
                // Full G8 tiles issue V first, then K in consumption order.
                // Compiler scheduling boundaries do not wait for memory.
                if constexpr (SingleReader && !Masked) __builtin_amdgcn_sched_barrier(0);
                if constexpr (DirectK) {
#pragma unroll
                    for (int i = 0; i < 8; i += 2) {
                        if (!Masked || valid) {
                            __builtin_memcpy(window + i, k + kb + column(i, g), 2 * sizeof(window[0]));
                            if constexpr (SingleReader && !Masked) __builtin_amdgcn_sched_barrier(0);
                        } else
                            window[i] = window[i + 1] = typename Cache::KFragment{};
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        window[i] = (!Masked || valid) ? Cache::load_k(k + kb + column(i, lane % 4))
                                                       : typename Cache::KFragment{};
                }
                if constexpr (Raw && !LocalK) paged_load_lane_bases<Cache, Masked>(v, v_lane, r, values);
                if constexpr (SingleReader && decltype(half_tag)::value) {
                    // Prepare two E5M2 fragments before issuing their dependent MMACs.
                    // Empty input-only asm constrains scheduling without a wave barrier.
#pragma unroll
                    for (int i = 0; i < 8; i += 2) {
                        const Vec8 a = half_key(window[i], key_lane);
                        const Vec8 b = half_key(window[i + 1], key_lane);
                        asm volatile("" : : "v"(a.x), "v"(a.y), "v"(b.x), "v"(b.y));
                        sparse_half_qk_dot(query[i].x, a.x, scores);
                        sparse_half_qk_dot(query[i].y, a.y, scores);
                        sparse_half_qk_dot(query[i + 1].x, b.x, scores);
                        sparse_half_qk_dot(query[i + 1].y, b.y, scores);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const auto natural = window[i];
                        if constexpr (decltype(half_tag)::value) {
                            const Vec8 key = half_key(natural, key_lane);
                            sparse_half_qk_dot(query[i].x, key.x, scores);
                            sparse_half_qk_dot(query[i].y, key.y, scores);
                        } else {
                            const Vec8 key = bf16_key(natural, key_lane);
                            dot(query[i].x, key.x, scores);
                            dot(query[i].y, key.y, scores);
                        }
                    }
                }
                if constexpr (!Raw) paged_load_lane_bases<Cache, Masked>(v, v_lane, r, values);
            };
            if (live_mask == uint64_t{0xffff}) qk_tile(std::false_type{});
            else qk_tile(std::true_type{});
#pragma unroll
            for (int e = 0; e < 4; ++e)
                scores[e] = v_lane[e] >= 0
                    ? scores[e] * ((0.0625f * kLog2E) * k_scale) : -1.0e20f;
            float maximum = fmaxf(fmaxf(scores[0], scores[1]), fmaxf(scores[2], scores[3]));
            // A wave votes to keep the previous finite shift. If any lane
            // cannot prove stability, run the original online max recurrence.
            float alpha;
            if (SampleOrder && __ballot(!(maximum <= row_max && __builtin_isfinite(row_max))) == 0) {
                maximum = row_max;
                alpha = 1.0f;
            } else {
                maximum = fmaxf(maximum, paged_xor16<ReadProvedPrefix || SampleOrder>(maximum));
                maximum = fmaxf(maximum, __shfl_xor(maximum, 32, 64));
                maximum = fmaxf(maximum, row_max);
                alpha = sparse_attention_detail::mmac::exp2(row_max - maximum);
            }
            Float4 probabilities;
#pragma unroll
            for (int e = 0; e < 4; ++e)
                probabilities[e] = v_lane[e] >= 0
                    ? sparse_attention_detail::mmac::exp2(scores[e] - maximum) : 0.0f;
            float sum = (probabilities[0] + probabilities[1]) + (probabilities[2] + probabilities[3]);
            row_sum = row_sum * alpha + sum;
            row_max = maximum;
            if constexpr (Raw) {
                // BF16 RNE followed by an exact change of exponent bias for normal half values.
                // Tiny or exceptional probabilities keep the original BF16 computation.
                uint32_t h[4], bad = 0;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint32_t u = __float_as_uint(probabilities[e]);
                    const uint32_t p = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
                    if constexpr (SampleOrder) {
                        // Positive BF16 encodings for 2^-28 and 2^-14.
                        // Subtracting the lower endpoint also rejects zero
                        // and values outside [lower,1] via unsigned wrap.
                        const uint32_t low = scaled_pv ? 0x3180u : 0x3880u;
                        const uint32_t delta = p - low;
                        bad |= uint32_t(delta > 0x3f80u - low);
                        h[e] = (delta + 0x80u) << 3;
                    } else {
                        bad |= uint32_t(p < 0x3880u || p > 0x3f80u);
                        h[e] = (p - 0x3800u) << 3;
                    }
                }
                if constexpr (SharePair) {
                    // Both rows keep independent probability units. When their
                    // PV types differ, evaluate both MMACs for this tile only
                    // and retain the accumulator of the requested type.
                    const uint64_t vbad = __ballot(bad != 0);
                    constexpr uint64_t lo = 0x00ff00ff00ff00ffULL;
                    if (bool(vbad & lo) != bool(vbad & ~lo)) {
                        const bool bf = (vbad & ((r < 8) ? lo : ~lo)) != 0;
                        if (__ballot(alpha != 1.0f)) {
#pragma unroll
                            for (int d = 0; d < 16; ++d) pv[d] *= alpha;
                        }
                        if (bf && scaled_pv) {
#pragma unroll
                            for (int d = 0; d < 16; ++d) pv[d] *= 0x1p-14f;
                            ++pv_fallbacks;
                            scaled_pv = pv_fallbacks * 2 < (tile - begin + 1);
                        }
                        const Words2 pair_bits = bf ? Words2{} :
                            Words2{h[0] | (h[1] << 16), h[2] | (h[3] << 16)};
                        Half4 prob_half;
                        __builtin_memcpy(&prob_half, &pair_bits, sizeof(prob_half));
                        const Half4 prob_bf = paged_probability<true>(probabilities);
#pragma unroll
                        for (int d = 0; d < 16; ++d) {
                            Float4 ph = pv[d], pb = pv[d];
                            sparse_half_qk_dot(prob_half, half_v(values,d),ph);
                            dot(prob_bf, Cache::lane_v(values,d),pb);
                            pv[d] = bf ? pb : ph;
                        }
                        if (bf && scaled_pv) {
#pragma unroll
                            for (int d = 0; d < 16; ++d) pv[d] *= 0x1p14f;
                        }
                        continue;
                    }
                }
                const bool stable = __ballot(alpha != 1.0f || bad) == 0;
                if (!stable && __ballot(alpha != 1.0f)) {
#pragma unroll
                    for (int d = 0; d < 16; ++d) pv[d] *= alpha;
                }
                if (stable || __ballot(bad) == 0) {
                    const Words2 packed = {h[0] | (h[1] << 16), h[2] | (h[3] << 16)};
                    Half4 prob;
                    __builtin_memcpy(&prob, &packed, sizeof(prob));
                    if constexpr (SingleReader) {
                        // Four V operands share the same packed input words.
#pragma unroll
                        for (int d = 0; d < 16; d += 4) {
                            const Half4 a = half_v(values, d);
                            const Half4 b = half_v(values, d + 1);
                            const Half4 c = half_v(values, d + 2);
                            const Half4 e = half_v(values, d + 3);
                            asm volatile("" : : "v"(a), "v"(b), "v"(c), "v"(e));
                            sparse_half_qk_dot(prob, a, pv[d]);
                            sparse_half_qk_dot(prob, b, pv[d + 1]);
                            sparse_half_qk_dot(prob, c, pv[d + 2]);
                            sparse_half_qk_dot(prob, e, pv[d + 3]);
                        }
                    } else {
#pragma unroll
                        for (int d = 0; d < 16; ++d)
                            sparse_half_qk_dot(prob, half_v(values, d), pv[d]);
                    }
                } else {
                    if constexpr (SampleOrder) {
                        if (scaled_pv) {
#pragma unroll
                            for (int d = 0; d < 16; ++d) pv[d] *= 0x1p-14f;
                            // Return to the original PV units before BF16 MMAC.
                            // Once at least half of visited tiles needed this
                            // conversion, keep the original units for this row.
                            ++pv_fallbacks;
                            scaled_pv = pv_fallbacks * 2 < (tile - begin + 1);
                        }
                    }
                    const Half4 probability = paged_probability<true>(probabilities);
#pragma unroll
                    for (int d = 0; d < 16; ++d)
                        dot(probability, Cache::lane_v(values, d), pv[d]);
                    if constexpr (SampleOrder) {
                        if (scaled_pv) {
#pragma unroll
                            for (int d = 0; d < 16; ++d) pv[d] *= 0x1p14f;
                        }
                    }
                }
            } else if constexpr (PagedCompactV<Cache>::value) {
                const Half4 probability = paged_probability<true>(probabilities);
                const uint32_t bad = sparse_probability_half_bad(probability);
                // Usually the online maximum is stable and P is half-exact:
                // one vote proves both no rescale and the FP16 PV branch.
                const bool stable_half_pv = __ballot(bad != 0u || alpha != 1.0f) == 0;
                if (!stable_half_pv && __ballot(alpha != 1.0f) != 0) {
#pragma unroll
                    for (int d = 0; d < 16; ++d) pv[d] *= alpha;
                }
                // Slow tiles retain both ORIGINAL decisions, including the exact
                // rescale condition for exceptional accumulator values.
                if (stable_half_pv || __ballot(bad != 0u) == 0) {
                    const Half4 half_probability = sparse_probability_half_proved(probability);
#pragma unroll
                    for (int d = 0; d < 16; ++d)
                        sparse_half_qk_dot(half_probability, half_v(values, d), pv[d]);
                } else {
#pragma unroll
                    for (int d = 0; d < 16; ++d)
                        dot(probability, Cache::lane_v(values, d), pv[d]);
                }
            } else {
                const Half4 probability = paged_probability<true>(probabilities);
                if (__ballot(alpha != 1.0f) != 0) {
#pragma unroll
                    for (int d = 0; d < 16; ++d) pv[d] *= alpha;
                }
#pragma unroll
                for (int d = 0; d < 16; ++d) dot(probability, Cache::lane_v(values, d), pv[d]);
            }
        }
        row_sum += paged_xor16<ReadProvedPrefix || SampleOrder>(row_sum);
        row_sum += __shfl_xor(row_sum, 32, 64);
        // Undo the PV scale exactly once, at final normalization.
        if (scaled_pv) row_sum *= 0x1p14f;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
#pragma unroll
            for (int e = 0; e < 4; ++e)
                pv[d][e] = row_sum > 0 ? pv[d][e] / row_sum : 0.0f;
        }
        const float v_scale = *v_scale_ptr;
        if constexpr (SharePair) {
            if (!lane) const_cast<int32_t*>(index_order)[1 + (row/2)*gridDim.y + blockIdx.y] = 1;
        }
        if (SharePair || r < Group) {
            const int64_t part = (int64_t(blockIdx.z) * rows + row) * gridDim.y * Group + first_head + r;
            if constexpr (!Split && Group == 8 && Raw && Cache::e5) {
                // Read the gate in contiguous 16-byte pieces for the active heads.
                if (out.gate && ((reinterpret_cast<uintptr_t>(out.gate) |
                     ((out.gs0 | out.gs1) * sizeof(at::BFloat16))) & 15) == 0) {
                    const auto *gate = out.gate + qrow * out.gs0 + qhead * out.gs1;
                    auto *dst = out.data + qrow * os0 + qhead * os1;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
#pragma unroll
                        for (int c = 0; c < 16; c += 8) {
                            const int col = 16 * (g + 4 * e) + c;
                            const auto *src = __builtin_assume_aligned(gate + col, 16);
                            at::BFloat16 gates[8], result[8];
                            __builtin_memcpy(gates, src, sizeof(gates));
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const auto y = at::BFloat16(pv[c + i][e] * v_scale);
                                result[i] = PagedOutput::gated(y, gates[i]);
                            }
                            __builtin_memcpy(dst + col, result, sizeof(result));
                        }
                    }
                    return;
                }
            }
            if constexpr (Split) {
                if (g == 0) lse[part] = isnan(row_sum) ? __int_as_float(0x7fc00000) :
                    (row_sum > 0.0f ? row_max + log2f(row_sum) : -INFINITY);
            }
#pragma unroll
            for (int chunk = 0; chunk < 4; ++chunk) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const Float4 value = Float4{pv[4 * chunk][e], pv[4 * chunk + 1][e],
                        pv[4 * chunk + 2][e], pv[4 * chunk + 3][e]} * v_scale;
                    const int column = 16 * (g + 4 * e) + 4 * chunk;
                    if constexpr (Split) {
                        *reinterpret_cast<Float4*>(partial + part * 256 + column) = value;
                    } else {
                        const Half4 packed = paged_probability<true>(value);
                        out.store4(qrow, qhead, column, os0, os1, packed);
                    }
                }
            }
        }
    };
    if (sparse_try_half_query(query)) {
        consume_tiles(std::true_type{});
        return;
    }
    // A mixed Q precision pair is retried independently.
    if constexpr (!SharePair) {
        load_query();
        consume_tiles(std::false_type{});
    }
#endif
}

// ---- Direct FP8 execution for G4/G8 and the G12 decode path ----
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__) || defined(__gfx938__)
template<class Cache>
void Fp8Launch::launch_direct(SmallGroupPagedSchedule schedule, bool use_half, bool arch936,
                              bool probe_g8, bool allow_auto_spans) const {
    using namespace sparse_attention_detail;
    const int splits = schedule.splits;
    // Partition only a large unsplit G8 prefill grid. The regular reader sees
    // the original owner IDs and table even when a captured span goes stale.
    if (probe_g8 && use_half && Cache::e5 && group == 8 && splits == 1 &&
        (!query_lengths.empty() || q.size(0) > g8_pair::kRowsPerPlan) && g8_pair::eligible(*this)) {
        const auto launch_span = [&](int64_t start, int64_t rows, int64_t first, int64_t count) {
            const auto sub_q = q.narrow(0, start, rows);
            const auto sub_ids = logical_indices.narrow(0, start, rows);
            const auto sub_owners = token_to_req.narrow(0, start, rows);
            const auto sub_out = out.narrow(0, start, rows);
            PagedOutput dst = output;
            dst.data = sub_out.data_ptr<at::BFloat16>();
            if (dst.gate) dst.gate += start * dst.gs0;
            const Fp8Launch span{sub_q, k_cache, v_cache, sub_ids, block_table, sub_owners,
                sub_out, dst, k_scale_ptr, v_scale_ptr, stream, rows * k_cache.size(2), group,
                device_cus, grid_limits, false, context_lengths, {}, first, count};
            span.launch_direct<Cache>(schedule, use_half, arch936, true, /*allow_auto_spans=*/false);
        };
        g8_pair::for_each_span(*this, launch_span);
        return;
    }
    const PagedSplitWorkspace split_state(q, splits);
    auto launch_small_group = [&](auto group_tag, auto wave_tag, auto split_tag,
                                  auto density_tag) {
        constexpr int Group = decltype(group_tag)::value;
        constexpr int Waves = decltype(wave_tag)::value;
        constexpr bool Grid3D = Waves == 4;
        const dim3 grid = Grid3D ? dim3(q.size(0), k_cache.size(2), splits)
                                 : dim3(checked_grid_extent(programs * splits));
        const int shared_bytes = paged_wave_merge_bytes<Waves, Group, Cache::packed_nan || Group == 8>(arch936);
        sparse_gqa_paged_attention_mmac_kernel<Cache, Waves, decltype(split_tag)::value,
            false, Grid3D, false, hytlass::FastDivmod, 1, 0, false, false,
            Group, decltype(density_tag)::value>
            <<<grid, Waves * 64, shared_bytes, stream>>>(
            q.data_ptr<at::BFloat16>(),
            reinterpret_cast<const typename Cache::KElement *>(k_cache.data_ptr()),
            reinterpret_cast<const typename Cache::VElement *>(v_cache.data_ptr()),
            logical_indices.data_ptr<int32_t>(), block_table.data_ptr<int32_t>(),
            token_to_req.data_ptr<int32_t>(), output,
            split_state.partial_ptr, split_state.lse_ptr, q.size(0), q.size(1), k_cache.size(2), k_cache.size(0),
            block_table.size(1), block_table.size(0), logical_indices.size(1), q.stride(0),
            q.stride(1), cache_strides(k_cache), cache_strides(v_cache),
            logical_indices.stride(0), block_table.stride(0), out.stride(0), out.stride(1),
            splits, k_scale_ptr, v_scale_ptr, hytlass::FastDivmod(int(k_cache.size(1))),
            /*row_tile_counts=*/nullptr);
    };
    auto launch_for_group = [&](auto group_tag) {
        auto launch_for_waves = [&](auto wave_tag) {
            if (splits > 1)
                launch_small_group(group_tag, wave_tag, std::true_type{}, std::false_type{});
            else
                launch_small_group(group_tag, wave_tag, std::false_type{}, std::false_type{});
        };
        if (schedule.check_split_density)
            launch_small_group(group_tag, std::integral_constant<int, 1>{},
                               std::true_type{}, std::true_type{});
        else if (schedule.four_waves)
            launch_for_waves(std::integral_constant<int, 4>{});
        else
            launch_for_waves(std::integral_constant<int, 1>{});
    };
    if (use_half) {
        if constexpr (supports_half_reader<Cache>) {
            at::Tensor route;
            if (group == 8 && wide_e5_rows) {
                route = at::empty({2}, block_table.options());
                sparse_gqa_paged_attention_choose_route_kernel<><<<1, 64 * kPagedRouteWaves, 0, stream>>>(
                    nullptr, route.data_ptr<int32_t>(), 0, k_cache.size(1), k_cache.size(2),
                    logical_indices.data_ptr<int32_t>(), q.size(0), logical_indices.size(1),
                    logical_indices.stride(0), nullptr, true);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
            auto launch = [&](auto group_tag, auto split_tag, auto rows_tag) {
                constexpr int Rows = decltype(rows_tag)::value;
                const dim3 grid((q.size(0) + Rows - 1) / Rows, k_cache.size(2), splits);
                using Reader = std::conditional_t<Cache::e5, Cache, PagedG8E4Cache<Cache>>;
                auto emit = [&](auto sample, auto compact, auto paired, const int32_t *index_order,
                                const g8_pair::RequestSpan *span = nullptr, int64_t max_rows = 0) {
                    dim3 launch_grid = grid;
                    if constexpr (decltype(paired)::value)
                        launch_grid.x = ((span ? max_rows : q.size(0)) + 1) / 2;
                    else if (span)
                        launch_grid.x = max_rows;
                    constexpr bool SampleOrder = decltype(sample)::value;
                    const HalfReaderRowMetadata<SampleOrder> *row_metadata = nullptr;
                    if constexpr (SampleOrder) row_metadata = span;
                    sparse_gqa_paged_attention_half_qk_kernel<
                        std::conditional_t<decltype(compact)::value, G8CompactReader<Reader>, Reader>,
                        hytlass::FastDivmod, false, Rows, decltype(group_tag)::value, decltype(split_tag)::value,
                        SampleOrder, decltype(paired)::value>
                        <<<launch_grid, Rows * 64, 0, stream>>>(
                            q.data_ptr<at::BFloat16>(),
                            reinterpret_cast<const typename Cache::KElement *>(k_cache.data_ptr()),
                            reinterpret_cast<const typename Cache::VElement *>(v_cache.data_ptr()),
                            logical_indices.data_ptr<int32_t>(), block_table.data_ptr<int32_t>(),
                            token_to_req.data_ptr<int32_t>(), output,
                            q.size(0), k_cache.size(0), block_table.size(1), block_table.size(0),
                            logical_indices.size(1), q.stride(0), q.stride(1), cache_strides(k_cache),
                            logical_indices.stride(0), block_table.stride(0), out.stride(0), out.stride(1),
                            k_scale_ptr, v_scale_ptr, hytlass::FastDivmod(int(k_cache.size(1))),
                            row_metadata, route.defined() ? route.data_ptr<int32_t>() : nullptr,
                            index_order, split_state.partial_ptr, split_state.lse_ptr);
                };
                if constexpr (Cache::e5 && Cache::shared_offsets && Cache::packed_nan &&
                              Rows == 1 && decltype(group_tag)::value == 8 && !decltype(split_tag)::value) {
                    if (probe_g8) {
                        const auto launch_ordered = [&](g8_pair::QuadLayout layout,
                                                        const g8_pair::RequestSpan *span,
                                                        int64_t max_rows, int64_t raw_rows) {
                            const bool try_packed = layout.count != 0;
                            const bool compact = !try_packed && k_cache.size(1) < kGroupedAddressSpan;
                            // Compact reads only the policy. The other paths flag each pair and head.
                            const int64_t flags = compact ? 0 : ((max_rows + 1) / 2) * k_cache.size(2);
                            auto order = at::empty({1 + flags}, logical_indices.options());
                            auto *data = order.data_ptr<int32_t>();
                            g8_order_probe<><<<1, kOrderWaves * 64, 0, stream>>>(
                                logical_indices.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(),
                                q.size(0), logical_indices.stride(0), data, try_packed,
                                layout.words * 32 > g8_pair::kDefaultQuads, span);
                            C10_CUDA_KERNEL_LAUNCH_CHECK();
                            if (compact) {
                                emit(std::true_type{}, std::true_type{}, std::false_type{}, data);
                                return;
                            }
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
                            if (try_packed) g8_pair::launch(*this, data, layout, span, max_rows);
#endif
                            emit(std::true_type{}, std::false_type{}, std::true_type{}, data,
                                 span, max_rows);
                            C10_CUDA_KERNEL_LAUNCH_CHECK();
                            emit(std::true_type{}, std::false_type{}, std::false_type{}, data,
                                 span, raw_rows);
                        };
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
                        auto layout = allow_auto_spans ? g8_pair::auto_layout(*this) : g8_pair::QuadLayout{};
                        if (layout.count) {
                            auto storage = at::empty(
                                {request_count, int64_t(sizeof(g8_pair::RequestSpan))}, q.options().dtype(at::kByte));
                            auto *spans = reinterpret_cast<g8_pair::RequestSpan *>(storage.data_ptr<uint8_t>());
                            g8_pair::find_request_spans<<<1, 256, 0, stream>>>(
                                token_to_req.data_ptr<int32_t>(), q.size(0), request_count, spans);
                            C10_CUDA_KERNEL_LAUNCH_CHECK();
                            const int64_t max_rows = q.size(0) - (request_count - 1) * g8_pair::kMinSpanRows;
                            for (int i = 0; i < request_count; ++i) {
                                layout.first = first_request + i;
                                launch_ordered(layout, spans + i, max_rows, i ? max_rows : q.size(0));
                                C10_CUDA_KERNEL_LAUNCH_CHECK();
                            }
                            return;
                        }
#endif
                        launch_ordered(g8_pair::make_layout(*this), nullptr, q.size(0), q.size(0));
                        return;
                    }
                }
                emit(std::false_type{}, std::false_type{}, std::false_type{}, nullptr);
            };
            auto dispatch = [&](auto heads) {
                if (splits > 1) {
                    // A short grid favors four query waves per CTA.
                    // Larger E5 grids use the paired K reader with two.
                    if constexpr (Cache::e5) {
                        if (programs > device_cus / 2) {
                            launch(heads, std::true_type{}, std::integral_constant<int, 2>{});
                            return;
                        }
                    }
                    launch(heads, std::true_type{}, std::integral_constant<int, 4>{});
                } else if constexpr (Cache::e5 && decltype(heads)::value == 8) {
                    if (programs > 8 * device_cus) {
                        launch(heads, std::false_type{}, std::integral_constant<int, 1>{});
                        if (wide_e5_rows)
                            launch(heads, std::false_type{}, std::integral_constant<int, 8>{});
                    } else
                        launch(heads, std::false_type{}, std::integral_constant<int, 4>{});
                } else {
                    launch(heads, std::false_type{}, std::integral_constant<int, 4>{});
                }
            };
            if (group == 8) dispatch(std::integral_constant<int, 8>{});
            else if constexpr (Cache::e5) dispatch(std::integral_constant<int, kGroup>{});
        }
    } else if (group == 4)
        launch_for_group(std::integral_constant<int, 4>{});
    else
        launch_for_group(std::integral_constant<int, 8>{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (splits > 1) {
        launch_merge_with_nan_lse(split_state.partial_ptr, split_state.lse_ptr, output,
                                  q.size(0), q.size(1), splits, out.stride(0),
                                  out.stride(1), stream, schedule.check_split_density);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}
#endif

// ---- G12 private KV preparation and complementary direct replay ----
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
template<class Cache>
at::Tensor Fp8Launch::try_predecode(const c10::optional<at::Tensor> &gate,
                                   const hipDeviceProp_t *known_props, bool native_single_kv) const {
    using namespace sparse_attention_detail;
    const int64_t dim = q.size(2);
    // Unsupported grids and unrepresentable workspace sizes fall through to the direct path.
    constexpr int64_t index_limit = std::numeric_limits<int32_t>::max();
    const int64_t max_table_entries = std::min<int64_t>(
        index_limit, grid_limits[1]);
    const bool can_summarize = logical_indices.size(1) < index_limit &&
                               q.size(0) <= grid_limits[0];
    const bool can_route = can_summarize && k_cache.size(2) <= grid_limits[1] &&
                           grid_limits[2] >= 1;
    const int64_t budget_pages = paged_mixed_budget_pages(k_cache.size(1), k_cache.size(2));
    if ((can_route && budget_pages == 0) ||
        block_table.size(0) > max_table_entries / block_table.size(1) ||
        k_cache.size(1) > index_limit / k_cache.size(2))
        return {};

    const int64_t table_entries = block_table.size(0) * block_table.size(1);
    const int64_t table_bytes = table_entries * sizeof(int32_t);
    // Prove the aggregate byte count fits INT64 before multiplying.
    // This is an integer-safety bound, not a tunable memory budget.
    const int64_t cache_element_limit =
        (std::numeric_limits<int64_t>::max() - table_bytes) /
        (sizeof(uint8_t) + sizeof(at::BFloat16));
    const int64_t private_pages = can_route ? std::min(table_entries, budget_pages)
                                            : table_entries;
    int64_t cache_elements = private_pages;
    for (const int64_t extent : {k_cache.size(1), k_cache.size(2), dim}) {
        if (cache_elements > cache_element_limit / extent) return {};
        cache_elements *= extent;
    }
    if ((k_cache.size(1) * k_cache.size(2) + 3) / 4 > grid_limits[0]) return {};

    // Per-call owners are rebuilt on the current stream, including during graph replay.
    // The two private views share element strides. Routed V may retain canonical E5 bytes.
    const int64_t width = logical_indices.size(1);
    const int64_t logical_token_limit = std::min<int64_t>(
        block_table.size(1) * k_cache.size(1), int64_t{1} << 31);
    // Keep the index workspace off calls with a small address span
    // per request. The page table gives an upper bound without a
    // host read of indices. The device route still decides Mixed.
    const bool wide_address_span = block_table.size(1) > 2 * budget_pages;
    const bool can_reorder = can_route && wide_address_span &&
        width >= kPagedReorderMinSlots && width <= kPagedReorderMaxSlots &&
        logical_token_limit > (1 << kPagedReorderBucketBit);
    auto prepare = [&](auto compact_tag) -> at::Tensor {
        constexpr bool CompactV = decltype(compact_tag)::value;
        using Prepared = std::conditional_t<CompactV, CompactVPagedCache<Cache>,
                                            typename Cache::PreparedCache>;
        using PreparedV = typename Prepared::VElement;
        at::Tensor compact_k_owner, decoded_v_owner, ordered;
        if (can_reorder) {
            // The two routes run on this stream and use disjoint lifetimes.
            // Allocate only the larger of decoded K/V and reordered indices.
            const int64_t sort_bytes = q.size(0) * width * sizeof(int32_t);
            const int64_t v_bytes = cache_elements * sizeof(PreparedV);
            auto arena = at::empty({std::max(sort_bytes, cache_elements + v_bytes)},
                                   q.options().dtype(at::kByte));
            compact_k_owner = arena.narrow(0, 0, cache_elements);
            decoded_v_owner = arena.narrow(0, cache_elements, v_bytes)
                                  .view(CompactV ? at::kByte : at::kBFloat16);
            ordered = arena.narrow(0, 0, sort_bytes).view(at::kInt).view({q.size(0), width});
        } else {
            compact_k_owner = at::empty({private_pages, k_cache.size(2), k_cache.size(1), dim},
                                        q.options().dtype(at::kByte));
            decoded_v_owner = at::empty({private_pages, k_cache.size(2), k_cache.size(1), dim},
                                        q.options().dtype(CompactV ? at::kByte : at::kBFloat16));
        }
        const int64_t token_stride = dim;
        const int64_t head_stride = k_cache.size(1) * token_stride;
        const int64_t page_stride = k_cache.size(2) * head_stride;
        const std::vector<int64_t> decoded_shape = {private_pages, k_cache.size(1),
                                                    k_cache.size(2), dim};
        const std::vector<int64_t> decoded_strides = {page_stride, token_stride, head_stride, 1};
        auto compact_k = compact_k_owner.as_strided(decoded_shape, decoded_strides, 0);
        auto decoded_v = decoded_v_owner.as_strided(decoded_shape, decoded_strides);
        auto decoded_table =
            at::empty({block_table.size(0), block_table.size(1)}, block_table.options());
        at::Tensor row_tiles, active_limits, route_owner;
        const int32_t* route_ptr = nullptr;
        const int32_t *row_tiles_ptr = nullptr, *active_limits_ptr = nullptr;
        if (can_summarize) {
            row_tiles = at::empty({q.size(0)}, block_table.options());
            const bool check_direct = CompactV && can_reorder;
            active_limits =
                at::empty({block_table.size(0) + int(check_direct)}, block_table.options());
            int32_t* direct_proof =
                check_direct ? active_limits.data_ptr<int32_t>() + block_table.size(0) : nullptr;
            const int64_t init_blocks =
                std::min<int64_t>((table_entries + 255) / 256, grid_limits[0]);
            sparse_gqa_paged_attention_initialize_kernel<><<<init_blocks, 256, 0, stream>>>(
                decoded_table.data_ptr<int32_t>(), active_limits.data_ptr<int32_t>(),
                table_entries, block_table.size(0), direct_proof,
                logical_indices.data_ptr<int32_t>(), q.size(0), width, logical_indices.stride(0),
                block_table.data_ptr<int32_t>(), block_table.stride(0), block_table.size(1),
                k_cache.size(0), token_to_req.data_ptr<int32_t>(),
                hytlass::FastDivmod(int(k_cache.size(1))), int(budget_pages));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            int64_t summary_blocks = (q.size(0) + kPagedSummaryWaves - 1) / kPagedSummaryWaves;
            if (can_route && native_single_kv)
                summary_blocks = std::min<int64_t>(summary_blocks, int64_t(device_cus) * 4);
            auto summarize = [&](auto prefix_tag) {
                sparse_gqa_paged_attention_last_tile_kernel<decltype(prefix_tag)::value>
                    <<<summary_blocks,
                       64 * kPagedSummaryWaves, 0, stream>>>(
                        logical_indices.data_ptr<int32_t>(), block_table.data_ptr<int32_t>(),
                        token_to_req.data_ptr<int32_t>(), row_tiles.data_ptr<int32_t>(),
                        active_limits.data_ptr<int32_t>(), logical_indices.size(1),
                        logical_indices.stride(0), block_table.stride(0), block_table.size(0),
                        block_table.size(1), k_cache.size(0),
                        hytlass::FastDivmod(int(k_cache.size(1))), direct_proof, q.size(0));
            };
            if (can_route)
                summarize(std::integral_constant<int, 1>{});
            else
                summarize(std::integral_constant<int, 0>{});
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            row_tiles_ptr = row_tiles.data_ptr<int32_t>();
            active_limits_ptr = active_limits.data_ptr<int32_t>();
            // Routed attention is only instantiated for the exact
            // unsplit W1 3D grid. Other grids use the direct reader.
            // A W1 unsplit reader of the signed encoding has the
            // validated 3D grid, Rows4 and route 1. Split or W4 Mixed
            // readers do not consume row_tiles at all.
            if (can_route) {
                route_owner = at::empty({1 + block_table.size(0)}, block_table.options());
                sparse_gqa_paged_attention_choose_route_kernel<><<<1, 64 * kPagedRouteWaves, 0, stream>>>(
                    active_limits_ptr, route_owner.data_ptr<int32_t>(), block_table.size(0),
                    k_cache.size(1), k_cache.size(2), logical_indices.data_ptr<int32_t>(),
                    q.size(0), logical_indices.size(1), logical_indices.stride(0), direct_proof, wide_e5_rows);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                route_ptr = route_owner.data_ptr<int32_t>();
            }
        }
        // Preparation follows the metadata scan and prefix routing on this stream.
        const int token_heads = int(k_cache.size(1) * k_cache.size(2));
        const dim3 predecode_grid((int64_t(token_heads) + 3) / 4, table_entries);
        if (active_limits_ptr) {
            const int64_t token_head_blocks = (int64_t(token_heads) + 3) / 4;
            const int64_t base_prefix_ctas = token_head_blocks * block_table.size(0);
            // Two CTA rounds when the table/grid permit. No fixed page
            // values or device metadata reads participate in selection.
            const int64_t target_prefix_ctas = 2 * int64_t(device_cus);
            const int64_t desired_parts = 1 + (target_prefix_ctas - 1) / base_prefix_ctas;
            const int64_t prefix_parts = std::min<int64_t>(
                block_table.size(1), std::min<int64_t>(grid_limits[2], desired_parts));
            const dim3 prefix_grid(token_head_blocks, block_table.size(0), prefix_parts);
            auto emit_predecode = [&](auto routed_tag) {
                sparse_gqa_paged_attention_predecode_prefix_kernel<
                    Cache, decltype(routed_tag)::value, CompactV>
                    <<<prefix_grid, 256, 0, stream>>>(
                        reinterpret_cast<const typename Cache::KElement*>(k_cache.data_ptr()),
                        reinterpret_cast<const typename Cache::VElement*>(v_cache.data_ptr()),
                        block_table.data_ptr<int32_t>(), compact_k.data_ptr<uint8_t>(),
                        decoded_v.data_ptr<PreparedV>(), decoded_table.data_ptr<int32_t>(),
                        token_heads, int(k_cache.size(1)), int(k_cache.size(2)), k_cache.size(0),
                        block_table.size(1), block_table.stride(0), cache_strides(k_cache),
                        cache_strides(v_cache), hytlass::FastDivmod(int(k_cache.size(2))),
                        active_limits_ptr, route_ptr);
            };
            if (route_ptr)
                emit_predecode(std::true_type{});
            else
                emit_predecode(std::false_type{});
        } else {
            sparse_gqa_paged_attention_predecode_kernel<Cache>
                <<<predecode_grid, 256, 0, stream>>>(
                    reinterpret_cast<const typename Cache::KElement*>(k_cache.data_ptr()),
                    reinterpret_cast<const typename Cache::VElement*>(v_cache.data_ptr()),
                    block_table.data_ptr<int32_t>(), compact_k.data_ptr<uint8_t>(),
                    decoded_v.data_ptr<at::BFloat16>(), decoded_table.data_ptr<int32_t>(),
                    token_heads, int(k_cache.size(1)), int(k_cache.size(2)), k_cache.size(0),
                    block_table.stride(0), cache_strides(k_cache), cache_strides(v_cache),
                    hytlass::FastDivmod(int(block_table.size(1))),
                    hytlass::FastDivmod(int(k_cache.size(2))), active_limits_ptr);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        // Row and prefix summaries are owning locals and rebuilt every
        // call/replay; no data-dependent CPU read or persistent cache.
        run_paged_attention<Prepared>(q, compact_k, decoded_v, logical_indices, decoded_table,
                                      token_to_req, out, gate, k_scale_ptr, v_scale_ptr, known_props,
                                      row_tiles_ptr, route_ptr);
        if (!route_ptr)
            return out;
        if (ordered.defined())
            launch_paged_index_reorder(logical_indices, ordered, logical_token_limit, route_ptr,
                                       stream);
        // Mixed and the direct path are complementary, including on
        // graph replay. The sorter only writes when direct was chosen.
        return run_paged_attention<Cache>(
            q, k_cache, v_cache, logical_indices, block_table, token_to_req, out, gate, k_scale_ptr,
            v_scale_ptr, known_props, nullptr, route_ptr, true,
            ordered.defined() ? ordered.data_ptr<int32_t>() : nullptr);
    };
    if (can_route && programs > 16LL * device_cus)
        return prepare(std::true_type{});
    return prepare(std::false_type{});
}

template<class Cache, class PageLookup>
void Fp8Launch::launch_routed_half(PageLookup page_lookup, const int32_t *row_tile_counts,
                                    const int32_t *mixed_route, const int32_t *ordered_indices) const {
    using namespace sparse_attention_detail;
    auto emit_half = [&](auto rows_per_cta) {
        constexpr int Rows = decltype(rows_per_cta)::value;
        const dim3 half_grid((q.size(0) + Rows - 1) / Rows, k_cache.size(2), 1);
        sparse_gqa_paged_attention_half_qk_kernel<Cache, PageLookup, Cache::mixed_predecoded, Rows>
          <<<half_grid, Rows * 64, 0, stream>>>(
            q.data_ptr<at::BFloat16>(),
            reinterpret_cast<const typename Cache::KElement *>(k_cache.data_ptr()),
            reinterpret_cast<const typename Cache::VElement *>(v_cache.data_ptr()),
            logical_indices.data_ptr<int32_t>(), block_table.data_ptr<int32_t>(),
            token_to_req.data_ptr<int32_t>(), output,
            q.size(0), k_cache.size(0), block_table.size(1), block_table.size(0),
            logical_indices.size(1), q.stride(0), q.stride(1), cache_strides(k_cache),
            logical_indices.stride(0), block_table.stride(0), out.stride(0), out.stride(1),
            k_scale_ptr, v_scale_ptr, page_lookup, row_tile_counts, mixed_route, ordered_indices);
    };
    emit_half(std::integral_constant<int, Cache::mixed_predecoded ? 4 : 1>{});
    if constexpr (!Cache::mixed_predecoded) {
        if (wide_e5_rows) emit_half(std::integral_constant<int, 8>{});
    }
}
#endif

const float *checked_scale(const c10::optional<at::Tensor> &scale,
                           const at::Tensor &q, const char *name) {
    TORCH_CHECK(scale.has_value(), name, " must be a device FP32 tensor (use a tensor containing 1 for unit scale)");
    sparse_attention_detail::check_device(*scale, q, name);
    TORCH_CHECK(scale->scalar_type() == at::kFloat && scale->is_contiguous() && scale->numel() == 1,
                name, " must be contiguous FP32 with numel == 1");
    // Value validation belongs to the writer/model; no D2H or host scalar copy.
    return scale->data_ptr<float>();
}
} // namespace sparse_gqa_paged_detail

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__) || defined(__gfx92a__)
namespace {
__global__ __launch_bounds__(sparse_gqa_paged_detail::kPagedReorderThreads)
void sparse_gqa_paged_attention_reorder_kernel(
    const int32_t *indices, int32_t *ordered, int64_t is0, int width,
    int last_bit, int64_t logical_token_limit, const int32_t *mixed_route) {
#if defined(__gfx936__) || defined(__gfx92a__)
    using namespace sparse_gqa_paged_detail;
    if (mixed_route && *mixed_route)
        return;

    constexpr int threads = kPagedReorderThreads;
    constexpr int items = kPagedReorderSlotsPerThread;
    using Sort = rocprim::block_radix_sort<uint32_t, threads, items>;
    constexpr uint32_t invalid = ~uint32_t{0};
    const auto row = int64_t(blockIdx.x);
    const int lane = int(threadIdx.x);
    const auto *in = indices + row * is0;
    auto *out = ordered + row * width;

    const uint32_t first_token = static_cast<uint32_t>(in[lane]);
    __shared__ bool keep_order;
    if (lane < 64) {
        const auto token = first_token;
        const auto next = __shfl_down(token, 1, 64);
        const bool nearby = lane < 63 && int64_t(token) < logical_token_limit &&
            int64_t(next) < logical_token_limit &&
            (token >> kPagedReorderBucketBit) == (next >> kPagedReorderBucketBit);
        const bool keep = __popcll(__ballot(nearby)) >= 30;
        if (lane == 0) keep_order = keep;
    }
    __syncthreads();
    if (keep_order) {
        if (lane == 0) out[0] = kPagedReorderKeepOrder;
        return;
    }

    __shared__ typename Sort::storage_type storage;
    uint32_t keys[items];
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const int slot = i * threads + lane;
        const auto token = slot < width ? (i == 0 ? first_token : static_cast<uint32_t>(in[slot])) : invalid;
        keys[i] = int64_t(token) < logical_token_limit ? token : invalid;
    }
    // Bucket by the logical token's high bits. Duplicate valid tokens are
    // retained, and the sentinel bucket sorts after all valid token IDs.
    int first_bit = kPagedReorderBucketBit;
#if defined(__gfx936__)
    // Long rows with diffuse E5 access benefit from fewer radix passes.
    // Keep enough buckets to maintain locality of the sorted token reads.
    if (mixed_route && !mixed_route[1])
        first_bit = max(first_bit, last_bit - 7);
#endif
    // A padding key must sort strictly after every valid token. This also
    // covers a final partial bucket whose bits would otherwise match padding.
    const uint32_t last_bucket = uint32_t((logical_token_limit - 1) >> first_bit);
    last_bit = first_bit + 32 - __clz(last_bucket + 1);
    Sort().sort_to_striped(keys, storage, first_bit, last_bit);
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const int slot = i * threads + lane;
        if (slot < width)
            out[slot] = keys[i] == invalid ? -1 : static_cast<int32_t>(keys[i]);
    }
#endif
}
} // namespace

void sparse_gqa_paged_detail::launch_paged_index_reorder(
    const at::Tensor &indices, at::Tensor &ordered, int64_t logical_token_limit,
    const int32_t *mixed_route, hipStream_t stream) {
    const int last_bit = 64 - __builtin_clzll(uint64_t(logical_token_limit));
    sparse_gqa_paged_attention_reorder_kernel
        <<<indices.size(0), kPagedReorderThreads, 0, stream>>>(
            indices.data_ptr<int32_t>(), ordered.data_ptr<int32_t>(), indices.stride(0),
            static_cast<int>(indices.size(1)), last_bit, logical_token_limit, mixed_route);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif

// ---- Public FP8 entry: format/scale contract and cache-policy selection ----
at::Tensor sparse_gqa_paged_attention_fp8(
    const at::Tensor &q, const at::Tensor &k_cache, const at::Tensor &v_cache,
    const at::Tensor &logical_indices, const at::Tensor &block_table,
    const at::Tensor &token_to_req, c10::optional<at::Tensor> out,
    c10::optional<at::Tensor> k_scale, c10::optional<at::Tensor> v_scale,
    c10::optional<std::string> kv_cache_dtype, c10::optional<at::Tensor> gate,
    const c10::optional<std::vector<int64_t>>& context_lengths,
    const c10::optional<std::vector<int64_t>>& query_lengths) {
    using namespace sparse_gqa_paged_detail;
    TORCH_CHECK(q.is_cuda(), "Q must be on the accelerator");
    TORCH_CHECK(k_cache.scalar_type() == v_cache.scalar_type(), "K/V must have the same dtype");
    const auto dtype = k_cache.scalar_type();
    int format = 0;
    if (dtype == at::ScalarType::Float8_e4m3fn) format = 1;
    else if (dtype == at::ScalarType::Float8_e5m2) format = 2;
    else TORCH_CHECK(dtype == at::kByte, "K/V must be E4M3FN, E5M2 or explicitly formatted uint8");
    if (kv_cache_dtype.has_value()) {
        const auto &name = *kv_cache_dtype;
        const int requested = (name == "fp8" || name == "fp8_e4m3") ? 1 : (name == "fp8_e5m2" ? 2 : 0);
        TORCH_CHECK(requested != 0, "kv_cache_dtype must be fp8_e4m3 or fp8_e5m2");
        TORCH_CHECK(format == 0 || format == requested, "kv_cache_dtype disagrees with native K/V dtype");
        format = requested;
    }
    TORCH_CHECK(format != 0, "uint8 K/V require explicit kv_cache_dtype; FP8 format cannot be inferred from bytes");
    const float *ks = checked_scale(k_scale, q, "k_scale");
    const float *vs = checked_scale(v_scale, q, "v_scale");
    const at::IntArrayRef lengths = context_lengths ? at::IntArrayRef(*context_lengths) : at::IntArrayRef{};
    if (context_lengths) {
        TORCH_CHECK(block_table.dim() == 2 && int64_t(lengths.size()) == block_table.size(0),
                    "context_lengths must have one host length per block_table row");
        for (const int64_t length : lengths)
            TORCH_CHECK(length >= 0, "context_lengths must be nonnegative");
    }
    const at::IntArrayRef spans = query_lengths ? at::IntArrayRef(*query_lengths) : at::IntArrayRef{};
    if (query_lengths) {
        TORCH_CHECK(q.dim() == 3 && block_table.dim() == 2 && int64_t(spans.size()) == block_table.size(0),
                    "query_lengths must have one host length per block_table row");
        int64_t remaining = q.size(0);
        for (const int64_t rows : spans) {
            TORCH_CHECK(rows >= 0 && rows <= remaining, "query_lengths must be nonnegative and sum to the row count");
            remaining -= rows;
        }
        TORCH_CHECK(!remaining, "query_lengths must sum to the row count");
    }
    // Query architecture once. run_paged_attention<> validates the common tensor contract;
    // cache policy, workload and validated strides select the reader.
    hipDeviceProp_t props{};
    C10_HIP_CHECK(hipGetDeviceProperties(&props, q.get_device()));
    const auto run = [&](auto cache) {
        return run_paged_attention<decltype(cache)>(q, k_cache, v_cache, logical_indices,
                                                    block_table, token_to_req, out, gate, ks, vs, &props,
                                                    nullptr, nullptr, false, nullptr, lengths, spans);
    };
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
    if (std::string(props.gcnArchName).compare(0, 6, "gfx936") == 0) {
        if (format == 2) {
            if (k_cache.dim() == 4 && v_cache.dim() == 4 && shared_cache_offsets(k_cache, v_cache))
                return run(Fp8CacheViaHalf<true, true, true>{});
            return run(Fp8CacheViaHalf<true, true>{});
        }
        // E4 half conversion helps populated grids; tiny grids retain the decoder.
        if (q.dim() == 3 && k_cache.dim() == 4 && k_cache.size(2) > 0 &&
            q.size(0) >= 1 + 127 / k_cache.size(2))
            return run(Fp8CacheViaHalf<false>{});
    }
#endif
    if (format == 2) return run(Fp8CacheViaHalf<true>{});
    return run(Fp8Cache<false>{});
}
