// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once
// Paged GQA: shared storage, MMAC kernels and dispatch for BF16 and FP8.
// The main CU owns split merges. The FP8 CU owns its readers and private cache preparation.
#include "sparse_attention.h"
#include "hytlass/fast_math.h"
#include <type_traits>

namespace sparse_gqa_paged_detail {

// Keep BF16 storage on its original conversion path. gfx938 FP8 uses the
// measured packed RNE conversion for probabilities and vectorized output.
template<bool Fp8>
__device__ __forceinline__ sparse_attention_detail::mmac::Half4 paged_probability(
    sparse_attention_detail::mmac::Float4 values) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx938__) || defined(__gfx92a__))
    if constexpr (Fp8) {
        using F2 = __attribute__((ext_vector_type(2))) float;
        using B2 = __attribute__((ext_vector_type(2))) __bf16;
        // Match c10 BF16 RNE, including its sign-independent canonical NaN.
        // Native conversion otherwise preserves a NaN payload/sign.
        const F2 a = {__builtin_isnan(values[0]) ? __builtin_nanf("") : values[0],
                      __builtin_isnan(values[1]) ? __builtin_nanf("") : values[1]};
        const F2 b = {__builtin_isnan(values[2]) ? __builtin_nanf("") : values[2],
                      __builtin_isnan(values[3]) ? __builtin_nanf("") : values[3]};
        const B2 lo = __builtin_convertvector(a, B2);
        const B2 hi = __builtin_convertvector(b, B2);
        sparse_attention_detail::mmac::Half4 result;
        __builtin_memcpy(&result, &lo, 4);
        __builtin_memcpy(reinterpret_cast<char*>(&result) + 4, &hi, 4);
        return result;
    }
#endif
    return sparse_attention_detail::mmac::bf16_prob(values);
}

// ---- Half operands and E5M2 widening used by the paged readers ----
// Packed exact-Q gate: all temporaries are first-class vectors. No uint16
// arrays, scalar 2-byte memcpy or short-circuit classification reaches lowering.
using SparseHalfQueryBits = __attribute__((vector_size(16))) uint32_t;

__device__ __forceinline__ SparseHalfQueryBits sparse_query_half_vector(
    sparse_attention_detail::mmac::Half4 source) {
    using namespace sparse_attention_detail::mmac;
    Words2 packed;
    __builtin_memcpy(&packed, &source, 8);
    const SparseHalfQueryBits original = {
        packed[0] << 16, packed[0] & 0xffff0000u,
        packed[1] << 16, packed[1] & 0xffff0000u};
    Float4 value;
    __builtin_memcpy(&value, &original, 16);
    const Half4 half = __builtin_convertvector(value, Half4);
    const Float4 roundtrip = __builtin_convertvector(half, Float4);
    SparseHalfQueryBits restored;
    __builtin_memcpy(&restored, &roundtrip, 16);
    const uint32_t mismatch = (original[0] ^ restored[0]) |
        (original[1] ^ restored[1]) | (original[2] ^ restored[2]) |
        (original[3] ^ restored[3]) |
        uint32_t((original[0] & 0x7fffffffu) >= 0x7f800000u) |
        uint32_t((original[1] & 0x7fffffffu) >= 0x7f800000u) |
        uint32_t((original[2] & 0x7fffffffu) >= 0x7f800000u) |
        uint32_t((original[3] & 0x7fffffffu) >= 0x7f800000u);
    Words2 converted;
    __builtin_memcpy(&converted, &half, 8);
    return {converted[0], converted[1], mismatch, 0};
}

__device__ __forceinline__ bool sparse_try_half_query(
    sparse_attention_detail::mmac::Vec8 (&query)[8]) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
    using namespace sparse_attention_detail::mmac;
    uint32_t mismatch = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const SparseHalfQueryBits x = sparse_query_half_vector(query[i].x);
        const SparseHalfQueryBits y = sparse_query_half_vector(query[i].y);
        const Words2 x_bits = {x[0], x[1]};
        const Words2 y_bits = {y[0], y[1]};
        __builtin_memcpy(&query[i].x, &x_bits, 8);
        __builtin_memcpy(&query[i].y, &y_bits, 8);
        mismatch |= x[2] | y[2];
    }
    return __ballot(mismatch != 0) == 0;
#else
    return false;
#endif
}

__device__ __forceinline__ void sparse_half_qk_dot(
    sparse_attention_detail::mmac::Half4 a, sparse_attention_detail::mmac::Half4 b,
    sparse_attention_detail::mmac::Float4 &accumulator) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
    accumulator = __builtin_hcu_mmac_f32_16x16x16_f16(a, b, accumulator);
#else
    sparse_attention_detail::mmac::dot(a, b, accumulator);
#endif
}

// An E5M2 byte is the high byte of an exact binary16 representation.
// Keep byte placement identical for the direct, prepared and paired readers.
__device__ __forceinline__ sparse_attention_detail::mmac::Half4 paged_e5_half4(uint32_t bits) {
    using namespace sparse_attention_detail::mmac;
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__))
    const Words2 packed = {__builtin_amdgcn_perm(bits, 0u, 0x05000400u),
                           __builtin_amdgcn_perm(bits, 0u, 0x07000600u)};
#else
    const Words2 packed = {((bits & 0xffu) << 8) | ((bits & 0xff00u) << 16),
                           ((bits >> 8) & 0xff00u) | (bits & 0xff000000u)};
#endif
    Half4 result;
    __builtin_memcpy(&result, &packed, sizeof(result));
    return result;
}

__device__ __forceinline__ sparse_attention_detail::mmac::Vec8 sparse_local_half_key(
    uint32_t lo, uint32_t hi) {
    return {paged_e5_half4(lo), paged_e5_half4(hi)};
}

// One column from four token words, in token order.
__device__ __forceinline__ uint32_t paged_pack_v_column(
    uint32_t a, uint32_t b, uint32_t c, uint32_t d, int component) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx936__) || defined(__gfx938__))
    const uint32_t selector = uint32_t(component) | (uint32_t(component + 4) << 8);
    const uint32_t ab = __builtin_amdgcn_perm(b, a, selector);
    const uint32_t cd = __builtin_amdgcn_perm(d, c, selector);
    return __builtin_amdgcn_perm(cd, ab, 0x05040100u);
#else
    const int shift = component * 8;
    return ((a >> shift) & 0xffu) | (((b >> shift) & 0xffu) << 8) |
           (((c >> shift) & 0xffu) << 16) | (((d >> shift) & 0xffu) << 24);
#endif
}

__device__ __forceinline__ sparse_attention_detail::mmac::Half4 sparse_direct_lane_v_half(
    const uint32_t *values, int d) {
    using namespace sparse_attention_detail::mmac;
    const int chunk = d / 4, component = d % 4;
    const uint32_t a = values[chunk], b = values[4 + chunk];
    const uint32_t c = values[8 + chunk], e = values[12 + chunk];
    Words2 packed;
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__))
    const uint32_t selector = 0x040c000cu + uint32_t(component) * 0x01000100u;
    packed = {__builtin_amdgcn_perm(b, a, selector),
              __builtin_amdgcn_perm(e, c, selector)};
#else
    const int shift = component * 8;
    packed = {(((a >> shift) & 0xffu) << 8) | (((b >> shift) & 0xffu) << 24),
              (((c >> shift) & 0xffu) << 8) | (((e >> shift) & 0xffu) << 24)};
#endif
    sparse_attention_detail::mmac::Half4 result;
    __builtin_memcpy(&result, &packed, sizeof(result));
    return result;
}

// Nonzero when any bf16 probability lane would not convert exactly to f16.
__device__ __forceinline__ uint32_t sparse_probability_half_bad(
    sparse_attention_detail::mmac::Half4 bf16_probability) {
    using namespace sparse_attention_detail::mmac;
    Words2 packed;
    __builtin_memcpy(&packed, &bf16_probability, sizeof(packed));
    const uint32_t a = packed[0] & 0xffffu, b = packed[0] >> 16;
    const uint32_t c = packed[1] & 0xffffu, d = packed[1] >> 16;
    // P = exp2(scores - maximum) with maximum built by fmaxf over those same
    // scores, so P <= 1.0 exactly and the bf16 pattern never exceeds 0x3f80.
    // The overflow half of the original wrap test is therefore unreachable and
    // one unsigned compare per lane suffices. Masked lanes are exactly 0.0f.
    return uint32_t(a != 0u && a < 0x3700u) |
        uint32_t(b != 0u && b < 0x3700u) |
        uint32_t(c != 0u && c < 0x3700u) |
        uint32_t(d != 0u && d < 0x3700u);
}

__device__ __forceinline__ sparse_attention_detail::mmac::Half4
sparse_probability_half_proved(sparse_attention_detail::mmac::Half4 bf16_probability) {
    using namespace sparse_attention_detail::mmac;
    Words2 packed;
    __builtin_memcpy(&packed, &bf16_probability, sizeof(packed));
    const SparseHalfQueryBits bits = {packed[0] << 16, packed[0] & 0xffff0000u,
                                    packed[1] << 16, packed[1] & 0xffff0000u};
    Float4 value;
    __builtin_memcpy(&value, &bits, sizeof(value));
    return __builtin_convertvector(value, Half4);
}

// Keep fragment indexing dependent until the half-tag branch is instantiated.
// Other storage policies (e.g. Bf16Cache::Vec8) have no operator[].
template<class Fragment>
__device__ __forceinline__ sparse_attention_detail::mmac::Vec8 paged_half_fragment(
    const Fragment &fragment, int lane) {
    return sparse_local_half_key(__shfl(fragment[0], lane, 64), __shfl(fragment[1], lane, 64));
}

// G8 on gfx936: decode a whole E4M3FN word before forming MMAC
// operands. All finite FP8 values (including subnormals) widen exactly.
template <class Base>
struct PagedG8E4Cache : Base {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
    using KFragment = typename Base::KFragment;
    using VFragment = typename Base::VFragment;
    using Half4 = sparse_attention_detail::mmac::Half4;
    __device__ static __forceinline__ Half4 unpack_half(uint32_t x) {
        using namespace sparse_attention_detail::mmac;
        // Each magnitude is <=127. Adding 1 raises bit 7 only for the
        // two NaN encodings, so set the missing half exponent bit there.
        const uint32_t nan = ((x & 0x7f7f7f7fu) + 0x01010101u) & 0x80808080u;
        const uint32_t hi = (x & 0x80808080u) | (((x & 0x7e7e7e7eu) | nan) >> 1);
        const uint32_t lo = (x << 7) & 0x80808080u;
        const Words2 packed = {__builtin_amdgcn_perm(hi, lo, 0x05010400u),
                               __builtin_amdgcn_perm(hi, lo, 0x07030602u)};
        Half4 h;
        __builtin_memcpy(&h, &packed, sizeof(h));
        // Correct the exponent bias in packed half precision. Each widened
        // float's upper halfword is the exact BF16 encoding.
        return h * Half4{256, 256, 256, 256};
    }
    __device__ static __forceinline__ Half4 unpack(uint32_t x) {
        using namespace sparse_attention_detail::mmac;
        const Float4 decoded = __builtin_convertvector(unpack_half(x), Float4);
        uint32_t u[4];
        __builtin_memcpy(u, &decoded, sizeof(u));
        const Words2 bf = {__builtin_amdgcn_perm(u[1], u[0], 0x07060302u),
                           __builtin_amdgcn_perm(u[3], u[2], 0x07060302u)};
        Half4 result;
        __builtin_memcpy(&result, &bf, sizeof(result));
        return result;
    }
    __device__ static __forceinline__ sparse_attention_detail::mmac::Vec8 shuffle_k(
        KFragment key, int lane) {
        return {unpack(__shfl(key[0], lane, 64)), unpack(__shfl(key[1], lane, 64))};
    }
    __device__ static __forceinline__ uint32_t gather_v(const VFragment *values, int d) {
        // Reuse each pair of byte permutations for two adjacent columns.
        // Assemble one byte from each of four tokens before decoding.
        const int chunk = d / 4;
        const uint32_t selector = (d & 2) ? 0x07030602u : 0x05010400u;
        const uint32_t ab = __builtin_amdgcn_perm(values[chunk + 4], values[chunk], selector);
        const uint32_t cd = __builtin_amdgcn_perm(values[chunk + 12], values[chunk + 8], selector);
        return __builtin_amdgcn_perm(cd, ab, (d & 1) ? 0x07060302u : 0x05040100u);
    }
    __device__ static __forceinline__ Half4 lane_v(const VFragment *values, int d) {
        return unpack(gather_v(values, d));
    }
#endif
};

// XOR16 stays within each 32-lane half-wave. The bitmode immediate
// ((lane & 31) ^ 16) is 0x401f. XOR32 still uses the original cross-half
// shuffle. The proved-prefix and fixed-layout gfx936 specializations opt in.
template<bool Enabled>
__device__ __forceinline__ float paged_xor16(float value) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
    if constexpr (Enabled) {
        int bits;
        __builtin_memcpy(&bits, &value, sizeof(bits));
        bits = __builtin_amdgcn_ds_swizzle(bits, 0x401f);
        __builtin_memcpy(&value, &bits, sizeof(value));
        return value;
    }
#endif
    return __shfl_xor(value, 16, 64);
}

constexpr int kGroup = 12;
// The fixed-layout reader embeds these values in its address arithmetic.
// Keep its host eligibility checks and device offsets in sync.
constexpr uint32_t kNativePageSize = 3200;
constexpr int64_t kNativeTokenStride = 512;

// Keep constant division on the original layout, sharing the wide reader with dynamic pages.
struct NativePageLookup {
    __device__ __forceinline__ int divmod(int& offset, int token) const {
        offset = uint32_t(token) % kNativePageSize;
        return uint32_t(token) / kNativePageSize;
    }
};
constexpr int kGfx936TunedCUs = 80;
constexpr int kMinHalfSlots = 2048;
template<class Cache>
inline constexpr bool supports_half_reader = !Cache::e5 || (Cache::packed_nan && Cache::shared_offsets);

// Split medium grids to keep enough waves in flight. E4 decoding needs
// more parallel work to cover its extra instructions. All counts are powers of two.
inline int gfx936_long_row_splits(int64_t programs, int64_t cus, bool e5) {
    if (programs <= 3 * cus / 2) return 8;
    if (programs <= (e5 ? 3 : 4) * cus) return 4;
    return programs <= 6 * cus ? 2 : 1;
}

inline bool gfx936_tiny_four_wave_grid(int64_t programs, int64_t tiles) {
    return programs <= 2 && tiles >= 128 && tiles <= 256;
}

// A four-wave CTA handles a short span. Keep about one CTA per CU for the
// small grid, with extra partitions for a decode row that would underfill it.
inline int gfx936_four_wave_splits(int64_t programs, int64_t tiles, int64_t device_cus) {
    if (gfx936_tiny_four_wave_grid(programs, tiles)) return 32;
    if (programs <= 2 || programs > device_cus) return 0;
    int splits = 1;
    const int64_t cap = std::min<int64_t>(32, std::max<int64_t>(1, tiles / 4));
    while (splits * 2 <= cap && programs <= device_cus / (splits * 2))
        splits *= 2;
    return splits;
}

inline int paged_one_wave_splits(int64_t programs, int64_t tiles, int64_t device_cus,
                                bool native_fp8_arch) {
    const bool populated = programs >= device_cus;
    const int64_t cap = std::min<int64_t>(populated ? 8 : 64, std::max<int64_t>(1, tiles / 2));
    int splits = 1;
    if (native_fp8_arch && populated && programs <= 4 * device_cus) {
        // Round up to fill eight CTA waves per CU on neighboring grid sizes.
        const int64_t target = 1 + (8 * device_cus - 1) / programs;
        while (splits < target && splits * 2 <= cap)
            splits *= 2;
    } else {
        const int64_t target = (populated ? 32 : 8) * device_cus;
        while (splits * 2 <= cap && programs <= target / (splits * 2))
            splits *= 2;
    }
    return splits;
}

inline int paged_four_wave_splits(int64_t programs, int64_t tiles) {
    const int64_t cap = std::min<int64_t>(32, std::max<int64_t>(1, tiles / 4));
    const int64_t target = 1 + 127 / programs;
    int splits = 1;
    while (splits < target && splits * 2 <= cap)
        splits *= 2;
    return splits;
}

struct SmallGroupPagedSchedule {
    int splits;
    bool four_waves;
    bool check_split_density;
};

inline SmallGroupPagedSchedule choose_small_group_paged_schedule(
    int64_t rows, int64_t kv_heads, int64_t index_slots, int device_cus,
    const int (&grid_limits)[3], bool arch936, bool one_wave, bool group8, bool e5) {
    const int64_t programs = rows * kv_heads;
    const int64_t tiles = (index_slots + 15) / 16;
    const bool tuned_gfx936 = arch936 && device_cus == kGfx936TunedCUs;
    const bool wide = tiles >= 128 && tiles <= 256;
    const bool use_shared_schedule = tuned_gfx936 && group8 && !e5 &&
        wide && programs > device_cus && programs < 512;
    const int four_splits = use_shared_schedule
        ? (one_wave ? 0 : paged_four_wave_splits(programs, tiles))
        : (arch936 && wide ? gfx936_four_wave_splits(programs, tiles, device_cus) : 0);
    const bool four_waves = four_splits > 0 && rows <= grid_limits[0] &&
        kv_heads <= grid_limits[1] && four_splits <= grid_limits[2];
    int splits = four_waves ? four_splits : 1;
    if (!four_waves) {
        if (use_shared_schedule) {
            splits = paged_one_wave_splits(programs, tiles, device_cus, false);
        } else {
            while (splits < 16 && programs <= int64_t(device_cus) / (2 * splits) &&
                   index_slots / (2 * splits) >= 128)
                splits *= 2;
        }
    }
    // Extra partitions hide latency when the mid-size grid has long index rows.
    const bool check_split_density = tuned_gfx936 && !four_waves && wide &&
        programs >= 512 && programs <= 2048;
    if (check_split_density)
        splits = programs <= 1024 ? 4 : 2;
    return {splits, four_waves, check_split_density};
}

// ---- Shared cross-TU merge declarations; definitions exist once in the main CU ----
constexpr int kPagedDirectOutputLseBits = 0x7fc00001;

// Apply the optional gate only at the final store. Keep the same BF16
// rounding boundary as BF16 attention followed by an FP32 sigmoid and product.
struct PagedOutput {
    at::BFloat16* data;
    const at::BFloat16* gate;
    int64_t gs0, gs1;

    __device__ __forceinline__ static at::BFloat16 gated(at::BFloat16 x, at::BFloat16 g) {
        return at::BFloat16(float(x) * (1.0f / (1.0f + expf(-float(g)))));
    }

    __device__ __forceinline__ void store(int64_t row, int64_t head, int64_t col,
                                          int64_t os0, int64_t os1, float value) const {
        at::BFloat16 y(value);
        if (gate) y = gated(y, gate[row * gs0 + head * gs1 + col]);
        data[row * os0 + head * os1 + col] = y;
    }

    __device__ __forceinline__ void store4(int64_t row, int64_t head, int col,
            int64_t os0, int64_t os1, sparse_attention_detail::mmac::Half4 packed) const {
        if (gate) {
            at::BFloat16 y[4], g[4];
            __builtin_memcpy(y, &packed, sizeof(y));
            __builtin_memcpy(g, gate + row * gs0 + head * gs1 + col, sizeof(g));
#pragma unroll
            for (int i = 0; i < 4; ++i) y[i] = gated(y[i], g[i]);
            __builtin_memcpy(&packed, y, sizeof(y));
        }
        __builtin_memcpy(data + row * os0 + head * os1 + col, &packed, sizeof(packed));
    }
};

void launch_merge(const float *partial, const float *lse, PagedOutput out, int64_t rows,
                  int64_t heads, int splits, int64_t os0, int64_t os1, hipStream_t stream);

void launch_merge_with_nan_lse(const float *partial, const float *lse, PagedOutput out, int64_t rows,
                               int64_t heads, int splits, int64_t os0, int64_t os1,
                               hipStream_t stream, bool check_direct_output = false);

void launch_merge_tiny32(const float *partial, const float *lse, PagedOutput out,
                          int64_t rows, int64_t heads, int64_t os0, int64_t os1,
                          hipStream_t stream);

// Reorder long E5 index rows on the gfx936 and gfx92a direct paths.
constexpr int kPagedReorderMinSlots = 1024;
constexpr int kPagedReorderThreads = 256;
constexpr int kPagedReorderSlotsPerThread = 9;
constexpr int kPagedReorderMaxSlots = kPagedReorderThreads * kPagedReorderSlotsPerThread;
constexpr int kPagedReorderBucketBit = 8;
constexpr int32_t kPagedReorderKeepOrder = -2;

void launch_paged_index_reorder(const at::Tensor &indices, at::Tensor &ordered,
                                int64_t logical_token_limit, const int32_t *mixed_route,
                                hipStream_t stream);

// ---- Storage policies: BF16 access is also reused by mixed FP8 preparation ----
__device__ __forceinline__ sparse_attention_detail::mmac::Half4 assemble_inlane_value_operand(
    sparse_attention_detail::mmac::Half4 a, sparse_attention_detail::mmac::Half4 b,
    sparse_attention_detail::mmac::Half4 c, sparse_attention_detail::mmac::Half4 d, int component) {
    using namespace sparse_attention_detail::mmac;
    Words2 words[4];
    __builtin_memcpy(&words[0], &a, 8);
    __builtin_memcpy(&words[1], &b, 8);
    __builtin_memcpy(&words[2], &c, 8);
    __builtin_memcpy(&words[3], &d, 8);
    const int half = component / 2;
    Words2 packed;
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx938__) || defined(__gfx936__) || defined(__gfx92a__))
    const uint32_t selector = (component & 1) ? 0x07060302u : 0x05040100u;
    packed = {__builtin_amdgcn_perm(words[1][half], words[0][half], selector),
              __builtin_amdgcn_perm(words[3][half], words[2][half], selector)};
#else
    packed = (component & 1)
        ? Words2{(words[0][half] >> 16) | (words[1][half] & 0xffff0000u),
                 (words[2][half] >> 16) | (words[3][half] & 0xffff0000u)}
        : Words2{(words[0][half] & 0xffffu) | (words[1][half] << 16),
                 (words[2][half] & 0xffffu) | (words[3][half] << 16)};
#endif
    Half4 result;
    __builtin_memcpy(&result, &packed, 8);
    return result;
}

struct Bf16Cache {
    using Element = at::BFloat16;
    using KElement = Element;
    using VElement = Element;
    using KFragment = sparse_attention_detail::mmac::Vec8;
    using VFragment = sparse_attention_detail::mmac::Half4;
    static constexpr bool fp8 = false;
    static constexpr bool packed_nan = false;
    static constexpr bool shared_offsets = false;
    static constexpr bool e5 = false;
    static constexpr bool mixed_predecoded = false;
    __device__ static __forceinline__ KFragment load_k(const Element *p) {
        return sparse_attention_detail::mmac::load8(p);
    }
    __device__ static __forceinline__ KFragment shuffle_k(KFragment k, int lane) {
        return sparse_attention_detail::mmac::shuffle8(k, lane);
    }
    __device__ static __forceinline__ VFragment lane_v(const VFragment *values, int d) {
        const int chunk = d / 4;
        return assemble_inlane_value_operand(values[chunk], values[4 + chunk],
                                  values[8 + chunk], values[12 + chunk], d % 4);
    }
    __device__ static __forceinline__ float decode(Element v) { return float(v); }
};

using sparse_attention_detail::CacheStrides;
constexpr int kThreads = 64;
constexpr int kOutputTile = 256;
constexpr int kSharedStride = 260;

template<int Waves, int Group, bool PackedNan>
constexpr int paged_wave_merge_bytes(bool gfx936) {
    if constexpr (Waves == 1) return 0;
    if (gfx936) {
        return ((Waves - (PackedNan ? 1 : 0)) * kSharedStride +
                 Waves * (PackedNan ? 2 : 1)) * Group * sizeof(float);
    }
    return Waves * Group * (kSharedStride + 1) * sizeof(float);
}
constexpr float kLog2E = 1.4426950408889634f;

__host__ __device__ constexpr uint32_t paged_mixed_budget_pages(int64_t page_size, int64_t kv_heads) {
    return uint32_t((uint64_t(24) * 1024u * 1024u) / uint64_t(page_size) / uint64_t(kv_heads) / 256u / 2u);
}

template<class Cache, bool Masked>
__device__ __forceinline__ void paged_load_lane_values(
    const typename Cache::VElement *v, int page, int offset, int g, int r,
    int64_t kv_head, CacheStrides strides, typename Cache::VFragment *values) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int token_page = __shfl(page, g + 4 * j, 64);
        const int token_offset = __shfl(offset, g + 4 * j, 64);
        if (!Masked || token_page >= 0) {
            const int64_t base = int64_t(token_page) * strides.block +
                                int64_t(token_offset) * strides.token + kv_head * strides.head;
            __builtin_memcpy(values + 4 * j, v + base + 16 * r,
                             4 * sizeof(typename Cache::VFragment));
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) values[4 * j + i] = typename Cache::VFragment{};
        }
    }
}

template<class Cache, bool Masked>
__device__ __forceinline__ void paged_load_lane_bases(
    const typename Cache::VElement *v, const int64_t *bases, int r,
    typename Cache::VFragment *values) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (!Masked || bases[j] >= 0) {
            __builtin_memcpy(values + 4 * j, v + bases[j] + 16 * r,
                             4 * sizeof(typename Cache::VFragment));
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) values[4 * j + i] = typename Cache::VFragment{};
        }
    }
}

// One wave needs no LDS merge; gfx936 BF16/small-FP8 use four-wave token partitioning.
// Reuse each K/V tile across Group query heads in the same 16-row MMAC tile.
// FP8 and split kernels take the tuned metadata path; Ahead adds lookahead to
// the gfx936 group-12 BF16 unsplit kernel on small grids.
// ---- Shared attention kernels ----
template <class Storage, int Waves, bool Split = false, bool Ahead = false,
          bool Grid3D = false, bool TileRows = false, class PageLookup = hytlass::FastDivmod,
          int RowsPerCTA = 1, int Routing = 0, bool WideSingleKV = false, bool RetryOnly = false,
          int Group = kGroup, bool CheckSplitDensity = false>
__global__ __launch_bounds__(Waves * 64 * RowsPerCTA) void sparse_gqa_paged_attention_mmac_kernel(
    const at::BFloat16 *q, const typename Storage::KElement *k, const typename Storage::VElement *v,
    const int32_t *indices, const int32_t *table, const int32_t *requests, PagedOutput out,
    float *partial, float *lse, int64_t rows, int64_t heads, int64_t kv_heads, int64_t pages,
    int64_t table_width, int64_t num_requests, int64_t topk, int64_t qs0,
    int64_t qs1, CacheStrides ks, CacheStrides vs, int64_t is0, int64_t ts0, int64_t os0,
    int64_t os1, int splits, const float *k_scale_ptr, const float *v_scale_ptr,
    PageLookup page_lookup, const int32_t *row_tile_counts,
    const int32_t *mixed_route = nullptr, const int32_t *ordered_indices = nullptr,
    uint8_t *bf16_retry = nullptr) {
#if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
#if defined(__gfx936__)
    using Cache = std::conditional_t<Group == 8 && Storage::fp8 && !Storage::e5,
                                     PagedG8E4Cache<Storage>, Storage>;
#else
    using Cache = Storage;
#endif
    static_assert(Routing == 0 || (Waves == 1 && !Split && Grid3D && !TileRows),
                  "dynamic route requires the unsplit one-wave 3D path");
    // Route 0 is the original kernel, without even a scalar metadata load.
    // Route 1 owns Mixed output, route 2 owns direct output, never both.
    if constexpr (Routing != 0) {
        const bool use_mixed = *mixed_route != 0;
        if (use_mixed != (Routing == 1)) return;
    }
    using namespace sparse_attention_detail::mmac;
    static_assert(Group == kGroup || Group == 8 || Group == 4);
    // Wide K readers: one 16-byte load covers two MMAC k-steps per lane; Q uses
    // the same dimension permutation so every product pairs matching dims.
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx938__) || defined(__gfx92a__))
    constexpr bool WideK = Cache::fp8 && sizeof(typename Cache::KElement) == 1;
#else
    constexpr bool WideK = WideSingleKV;
#endif
    using Words4 = __attribute__((vector_size(16))) uint32_t;
    const float k_scale = Cache::fp8 ? *k_scale_ptr : 1.0f;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
    // W1 target split uses LateV; W4 tiny grids retain EarlyV.
    constexpr bool load_v_first = (Cache::packed_nan && Waves == 1)
        ? false : Split || !Cache::fp8;
#else
    constexpr bool load_v_first = Split;
#endif
    // Several independent query waves may share a CTA. Waves remains the
    // number collaborating on one query and is one for independent rows.
    const int lane = threadIdx.x % 64;
    const int wave = RowsPerCTA > 1 ? 0 : threadIdx.x / 64;
    const int r = lane % 16, g = lane / 16;
    static_assert(!TileRows || Grid3D, "row tiling requires the 3D grid");
    static_assert(RowsPerCTA == 1 || (Waves == 1 && !Split && Grid3D && !TileRows),
                  "independent query CTAs require unsplit one-wave 3D mapping");
    const int64_t row = RowsPerCTA > 1
        ? int64_t(blockIdx.x) * RowsPerCTA + threadIdx.x / 64
        : (TileRows ? int64_t(blockIdx.y) * 8 + (blockIdx.x & 7)
                    : (Grid3D ? blockIdx.x : blockIdx.x % rows));
    // No block barrier/merge exists in the RowsPerCTA>1 instantiation. Tail
    // waves may return without preventing any live wave from making progress.
    if constexpr (RowsPerCTA > 1) {
        if (row >= rows) return;
    }
    const int64_t kv_head = WideSingleKV ? 0 : TileRows ? blockIdx.x >> 3
                                    : (Grid3D ? blockIdx.y : (blockIdx.x / rows) % kv_heads);
    const int split = WideSingleKV ? 0 : Grid3D ? blockIdx.z : blockIdx.x / rows / kv_heads;
    if constexpr (RetryOnly) {
        static_assert(!Cache::fp8 && Waves == 4 && !Split && RowsPerCTA == 1,
                      "exceptional rows use the original four-way reduction");
        if (!bf16_retry[row * kv_heads + kv_head]) return;
    }
    const int64_t request = requests[row];
    const bool request_valid = request >= 0 && request < num_requests;
    bool is_split = Split;
    if constexpr (CheckSplitDensity) {
        static_assert(Cache::fp8 && Group != kGroup && Waves == 1 && Split);
        // This probe only selects a schedule. Direct output still visits every slot.
        is_split = request_valid && indices[row * is0 + (topk * 3) / 4 - 1] >= 0;
        if (!is_split && split != 0) return;
    }
    const int64_t first_head = kv_head * Group;
    const Vec8 zero = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    Vec8 query[8];
    Float4 pv[16];
    uint32_t large_v_bits = 0;
    bool query_loaded = false;
    float row_max = -1.0e20f, row_sum = 0.0f;
    int64_t tiles = (topk + 15) / 16;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
    constexpr bool ReadProvedPrefix = Cache::mixed_predecoded && Cache::fp8 &&
        Cache::e5 && Cache::packed_nan && Routing == 1 && Waves == 1 && !Split &&
        Grid3D && !TileRows && RowsPerCTA == 4;
#else
    constexpr bool ReadProvedPrefix = false;
#endif
    bool proved_prefix = false;
    int64_t slot_limit = topk;
    if constexpr (Cache::mixed_predecoded && Waves == 1 && !Split) {
        if (row_tile_counts) {
            int32_t row_work = row_tile_counts[row];
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
            // Rows4 assigns a complete wave to one query, including tail CTAs.
            // Make its already uniform proof a scalar before choosing the path.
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
    using TileIndex = std::conditional_t<WideSingleKV, int, int64_t>;
    static_assert(!WideSingleKV || (RowsPerCTA == 4 && Waves == 1 && !Split));
    const int row_splits = CheckSplitDensity && !is_split ? 1 : splits;
    const int shift = WideSingleKV ? 0 : __ffs(row_splits * Waves) - 1;
    const TileIndex first = WideSingleKV ? 0
        : (((split * Waves + wave) * tiles) >> shift);
    const TileIndex last = WideSingleKV
        ? (static_cast<TileIndex>(topk) + 15) / 16
        : (((split * Waves + wave + 1) * tiles) >> shift);
    // gfx938: FP8 and BF16 split kernels only; its BF16 unsplit (prefill)
    // kernel measured slower with these and keeps the per-tile form.
    // gfx936 group 12: every kernel. Lookahead costs its BF16 unsplit kernel
    // above eight CTAs per CU, so the host enables it there through Ahead.
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx938__) || defined(__gfx92a__))
    constexpr bool Tuned = Cache::fp8 || Split;
    constexpr bool Lookahead = Tuned;
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
    constexpr bool Tuned = true;
    constexpr bool Lookahead = Cache::fp8 || Split || Ahead;
#else
    constexpr bool Tuned = false;
    constexpr bool Lookahead = false;
#endif
    // Tuned kernels form each token's 64-bit K/V offsets in lanes 0..15
    // (-1 when masked), then shuffle those instead of redoing page math.
    // Lookahead overlaps index(t+2) and table(t+1) loads with tile t's K/V.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
    // The remaining four MMAC head rows never contribute to an output.
    // Wave reductions preserve r, so their local score/P values need no mask.
    constexpr bool UnmaskedHeads = Cache::packed_nan || (Group == 8 && Waves == 4);
#else
    constexpr bool UnmaskedHeads = false;
#endif
    // gfx936 uses half operands only for the routed direct-output reader.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
    constexpr bool HalfOperands = Cache::fp8 && Cache::e5 && Cache::packed_nan &&
        !Cache::mixed_predecoded && Routing == 2 && Waves == 1 && !Split &&
        Grid3D && !TileRows && RowsPerCTA == 4;
#else
    constexpr bool HalfOperands = false;
#endif
    if constexpr (HalfOperands && Cache::shared_offsets)
        if (mixed_route[1]) return;
    constexpr int KWindow = UnmaskedHeads ? 8 : 4;
    // The permuted WideK Q layout is only produced by the up-front load.
    static_assert(!WideK || Lookahead, "WideK requires the up-front Q load");
    const int32_t *index_row = indices + row * is0;
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx936__) || defined(__gfx92a__))
#if defined(__gfx92a__)
    constexpr bool ReadReorderedIndices = Cache::fp8 && Cache::e5 && !Split && Waves == 1;
#else
    constexpr bool ReadReorderedIndices = HalfOperands;
#endif
    if constexpr (ReadReorderedIndices) {
        if (ordered_indices) {
            const int32_t *ordered_row = ordered_indices + row * topk;
            // An early exit in the reorder kernel produced just this marker.
            if (__builtin_amdgcn_readfirstlane(ordered_row[0]) != kPagedReorderKeepOrder)
                index_row = ordered_row;
        }
    }
#endif
    auto fetch_token = [&](TileIndex t) {
        return g == 0 && t < last && t * 16 + r < static_cast<TileIndex>(slot_limit) && request_valid
                   ? index_row[t * 16 + r] : -1;
    };
    // Returns the raw table entry; the consuming tile range-checks it so the
    // load is not waited on (vmcnt is in order) in the tile that issues it.
    int32_t private_base = 0;
    if constexpr (ReadProvedPrefix) {
        if (proved_prefix) private_base = mixed_route[request + 1];
    }
    auto lookup_page = [&](int token, int &offset) {
        int page = -1;
        offset = 0;
        if (token >= 0) {
            const int logical_page = page_lookup.divmod(offset, token);
            if constexpr (ReadProvedPrefix) {
                // The row summary proved each slot in this prefix valid.
                if (proved_prefix) return private_base + logical_page;
            }
            if (logical_page < table_width)
                page = table[request * ts0 + logical_page];
        }
        return page;
    };
    auto load_query = [&] {
#pragma unroll
        for (int i = 0; i < 8; ++i)
            query[i] =
                r < Group ? load8(q + row * qs0 + (first_head + r) * qs1 +
                                  (WideK ? (i / 2) * 64 + g * 16 + (i % 2) * 8 : i * 32 + g * 8))
                          : zero;
#pragma unroll
        for (int d = 0; d < 16; ++d)
            pv[d] = {0, 0, 0, 0};
        query_loaded = true;
    };
    bool half_operands = false;
    int ahead_token = -1, ahead_page = -1, ahead_offset = 0;
    if constexpr (Lookahead) {
        ahead_page = lookup_page(fetch_token(first), ahead_offset);
        ahead_token = fetch_token(first + 1);
        // Q up front: loaded inside the loop it is waited on with the
        // lookahead loads (vmcnt is in order) on every tile.
        load_query();
        // sparse_try_half_query rewrites query[] in place to f16 UNCONDITIONALLY
        // and only reports whether every lane roundtripped exactly. When it
        // reports false the f16 bits must be discarded and Q reloaded as BF16,
        // or the bf16 MMAC below would consume f16 operands. half_qk_kernel
        // does the same reload; omitting it is silently wrong only for inputs
        // that leave the f16 range, which is why guard_qsa.py caught it.
        if constexpr (HalfOperands) {
            half_operands = sparse_try_half_query(query);
            if (!half_operands) load_query();
        }
    }
    for (TileIndex tile = first; tile < last; ++tile) {
        int page = -1, offset = 0;
        if constexpr (Lookahead) {
            page = ahead_page >= 0 && ahead_page < pages ? ahead_page : -1;
            offset = ahead_offset;
            ahead_page = lookup_page(ahead_token, ahead_offset);
            ahead_token = fetch_token(tile + 2);
        } else if (g == 0 && tile * 16 + r < topk && request_valid) {
            const int token = indices[row * is0 + tile * 16 + r];
            page = lookup_page(token, offset);
            if (page < 0 || page >= pages)
                page = -1;
        }
        if constexpr (!Tuned) {
            page = __shfl(page, r, 64);
            offset = __shfl(offset, r, 64);
        }
        const uint64_t live_mask = __ballot(page >= 0);
        if (live_mask == 0)
            continue;
        if (!query_loaded) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
                query[i] =
                    r < Group ? load8(q + row * qs0 + (first_head + r) * qs1 + i * 32 + g * 8) : zero;
#pragma unroll
            for (int d = 0; d < 16; ++d)
                pv[d] = {0, 0, 0, 0};
            query_loaded = true;
        }
        bool valid;
        int64_t kb, v_lane[4];
        if constexpr (Tuned) {
            int64_t k_token = -1, v_token = -1;
            if (page >= 0) {
                if constexpr (WideSingleKV) {
                    k_token = int64_t(page) * ks.block + int64_t(offset) * kNativeTokenStride;
                } else {
                    k_token = int64_t(page) * ks.block + offset * ks.token + kv_head * ks.head;
                }
                if constexpr (UnmaskedHeads && Cache::shared_offsets)
                    v_token = k_token;
                else
                    v_token = int64_t(page) * vs.block + offset * vs.token + kv_head * vs.head;
            }
            kb = __shfl(k_token, lane / 4, 64);
            valid = kb >= 0;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                v_lane[j] = __shfl(v_token, g + 4 * j, 64);
        } else {
            const int natural_page = __shfl(page, lane / 4, 64);
            const int natural_offset = __shfl(offset, lane / 4, 64);
            valid = natural_page >= 0;
            kb = valid ? static_cast<int64_t>(natural_page) * ks.block +
                             natural_offset * ks.token + kv_head * ks.head
                       : 0;
        }
        typename Cache::VFragment values[16];
        Float4 scores = {0, 0, 0, 0};
        if (live_mask == (Tuned ? uint64_t{0xffff} : ~uint64_t{0})) {
            if (load_v_first) {
                if constexpr (Tuned) {
                    paged_load_lane_bases<Cache, false>(v, v_lane, r, values);
                } else {
                    paged_load_lane_values<Cache, false>(v, page, offset, g, r, kv_head, vs, values);
                }
            }
            if constexpr (WideK) {
                constexpr int window_size = WideSingleKV ? 4 : 2;
                Words4 wide[window_size];
#pragma unroll
                for (int i = 0; i < window_size; ++i)
                    __builtin_memcpy(wide + i, k + kb + i * 64 + (lane % 4) * 16, 16);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if constexpr (WideSingleKV) {
                        if (i == 1) __builtin_memcpy(values, v + v_lane[0] + 16 * r, 16);
                        if (i == 2) __builtin_memcpy(values + 4, v + v_lane[1] + 16 * r, 16);
                    }
                    const Words4 natural = wide[i % window_size];
                    if (i + window_size < 4)
                        __builtin_memcpy(wide + i % window_size,
                                         k + kb + (i + window_size) * 64 + (lane % 4) * 16, 16);
                    if constexpr (WideSingleKV) {
                        if (half_operands) {
                            // Convert both K fragments before consuming either. Keep the QK
                            // accumulation order identical to the scalar fragment loop below.
                            const int src_lane = r * 4 + g;
                            const Vec8 first_key = paged_half_fragment(
                                typename Cache::KFragment{natural[0], natural[1]}, src_lane);
                            const Vec8 second_key = paged_half_fragment(
                                typename Cache::KFragment{natural[2], natural[3]}, src_lane);
                            sparse_half_qk_dot(query[2 * i].x, first_key.x, scores);
                            sparse_half_qk_dot(query[2 * i].y, first_key.y, scores);
                            sparse_half_qk_dot(query[2 * i + 1].x, second_key.x, scores);
                            sparse_half_qk_dot(query[2 * i + 1].y, second_key.y, scores);
                            continue;
                        }
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const typename Cache::KFragment packed = {natural[2 * h], natural[2 * h + 1]};
                        const Vec8 key = Cache::shuffle_k(packed, r * 4 + g);
                        dot(query[2 * i + h].x, key.x, scores);
                        dot(query[2 * i + h].y, key.y, scores);
                    }
                }
            } else {
            typename Cache::KFragment window[KWindow];
#pragma unroll
            for (int i = 0; i < KWindow; ++i)
                window[i] = Cache::load_k(k + kb + i * 32 + (lane % 4) * 8);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if constexpr (HalfOperands && Cache::shared_offsets) {
                    // Issue the first V fragment while QK still has work in flight.
                    if (i == 2) __builtin_memcpy(values, v + v_lane[0] + 16 * r, 16);
                }
                const auto natural = window[i % KWindow];
                if (i + KWindow < 8)
                    window[i % KWindow] = Cache::load_k(k + kb + (i + KWindow) * 32 + (lane % 4) * 8);
                if constexpr (HalfOperands) {
                    if (half_operands) {
                        const Vec8 key = paged_half_fragment(natural, r * 4 + g);
                        sparse_half_qk_dot(query[i].x, key.x, scores);
                        sparse_half_qk_dot(query[i].y, key.y, scores);
                        continue;
                    }
                }
                const Vec8 key = Cache::shuffle_k(natural, r * 4 + g);
                dot(query[i].x, key.x, scores);
                dot(query[i].y, key.y, scores);
            }
            }
            if (!load_v_first) {
                if constexpr (Tuned) {
                    if constexpr (HalfOperands && Cache::shared_offsets) {
#pragma unroll
                        for (int j = WideSingleKV ? 2 : 1; j < 4; ++j)
                            __builtin_memcpy(values + 4 * j, v + v_lane[j] + 16 * r, 16);
                    } else {
                        paged_load_lane_bases<Cache, false>(v, v_lane, r, values);
                    }
                } else {
                    paged_load_lane_values<Cache, false>(v, page, offset, g, r, kv_head, vs, values);
                }
            }
        } else {
            if (load_v_first) {
                if constexpr (Tuned) {
                    paged_load_lane_bases<Cache, true>(v, v_lane, r, values);
                } else {
                    paged_load_lane_values<Cache, true>(v, page, offset, g, r, kv_head, vs, values);
                }
            }
            if constexpr (WideK) {
                Words4 wide[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    wide[i] = Words4{};
                    if (valid)
                        __builtin_memcpy(wide + i, k + kb + i * 64 + (lane % 4) * 16, 16);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const Words4 natural = wide[i % 2];
                    if (i + 2 < 4) {
                        wide[i % 2] = Words4{};
                        if (valid)
                            __builtin_memcpy(wide + i % 2, k + kb + (i + 2) * 64 + (lane % 4) * 16, 16);
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const typename Cache::KFragment packed = {natural[2 * h], natural[2 * h + 1]};
                        if constexpr (HalfOperands && WideSingleKV) {
                            if (half_operands) {
                                const Vec8 key = paged_half_fragment(packed, r * 4 + g);
                                sparse_half_qk_dot(query[2 * i + h].x, key.x, scores);
                                sparse_half_qk_dot(query[2 * i + h].y, key.y, scores);
                                continue;
                            }
                        }
                        const Vec8 key = Cache::shuffle_k(packed, r * 4 + g);
                        dot(query[2 * i + h].x, key.x, scores);
                        dot(query[2 * i + h].y, key.y, scores);
                    }
                }
            } else {
            typename Cache::KFragment window[KWindow];
#pragma unroll
            for (int i = 0; i < KWindow; ++i)
                window[i] = valid ? Cache::load_k(k + kb + i * 32 + (lane % 4) * 8)
                                  : typename Cache::KFragment{};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const auto natural = window[i % KWindow];
                if (i + KWindow < 8)
                    window[i % KWindow] = valid ? Cache::load_k(k + kb + (i + KWindow) * 32 + (lane % 4) * 8)
                                          : typename Cache::KFragment{};
                if constexpr (HalfOperands) {
                    if (half_operands) {
                        const Vec8 key = paged_half_fragment(natural, r * 4 + g);
                        sparse_half_qk_dot(query[i].x, key.x, scores);
                        sparse_half_qk_dot(query[i].y, key.y, scores);
                        continue;
                    }
                }
                const Vec8 key = Cache::shuffle_k(natural, r * 4 + g);
                dot(query[i].x, key.x, scores);
                dot(query[i].y, key.y, scores);
            }
            }
            if (!load_v_first) {
                if constexpr (Tuned) {
                    paged_load_lane_bases<Cache, true>(v, v_lane, r, values);
                } else {
                    paged_load_lane_values<Cache, true>(v, page, offset, g, r, kv_head, vs, values);
                }
            }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const bool live = Tuned ? v_lane[e] >= 0 : __shfl(page, g + e * 4, 64) >= 0;
            scores[e] =
                (UnmaskedHeads || r < Group) && live
                    ? scores[e] * (Cache::fp8 ? (0.0625f * kLog2E) * k_scale : (0.0625f * kLog2E))
                    : -1.0e20f;
        }
        float maximum = fmaxf(fmaxf(scores[0], scores[1]), fmaxf(scores[2], scores[3]));
        maximum = fmaxf(maximum, paged_xor16<ReadProvedPrefix || WideSingleKV>(maximum));
        maximum = fmaxf(maximum, __shfl_xor(maximum, 32, 64));
        maximum = fmaxf(maximum, row_max);
        const float alpha = sparse_attention_detail::mmac::exp2(row_max - maximum);
        Float4 probabilities;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const bool live = Tuned ? v_lane[e] >= 0 : __shfl(page, g + e * 4, 64) >= 0;
            probabilities[e] = (UnmaskedHeads || r < Group) && live
                                   ? sparse_attention_detail::mmac::exp2(scores[e] - maximum)
                                   : 0.0f;
        }
        float sum = (probabilities[0] + probabilities[1]) + (probabilities[2] + probabilities[3]);
        sum += paged_xor16<ReadProvedPrefix || WideSingleKV>(sum);
        sum += __shfl_xor(sum, 32, 64);
        row_sum = row_sum * alpha + sum;
        row_max = maximum;
        const Half4 p = paged_probability<Cache::fp8>(probabilities);
        if constexpr (Tuned) {
            // One wave-uniform branch around all 32 multiplies; the per-d form is
            // if-converted into unconditional multiplies by alpha or 1.0.
            if (__ballot(alpha != 1.0f) != 0) {
#pragma unroll
                for (int d = 0; d < 16; ++d)
                    pv[d] *= alpha;
            }
        }
        // One wave-uniform proof per tile decides the PV operand width; the
        // alpha rescale above is untouched so both paths rescale identically.
        Half4 half_p = p;
        bool half_pv = false;
        if constexpr (HalfOperands) {
            if (half_operands && __ballot(sparse_probability_half_bad(p) != 0u) == 0) {
                half_pv = true;
                half_p = sparse_probability_half_proved(p);
                // No canonicalisation: the validated f16 K path consumes raw
                // E5M2 the same way, and byte<<8 already yields an f16 NaN.
            }
        }
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            if constexpr (!Tuned) {
                if (__ballot(alpha != 1.0f) != 0)
                    pv[d] *= alpha;
            }
            if constexpr (!Cache::fp8 && RowsPerCTA == 8) {
                // BF16 magnitude >= 2^65 has exponent bits 14 and 13 set.
                // With at most 2051 probabilities <= 1, smaller values cannot
                // overflow any legacy FP32 partial. Detect even masked/cancelled
                // extremes that leave the new row's final accumulator finite.
                Words2 words;
                __builtin_memcpy(&words, &values[d], sizeof(words));
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
                const uint32_t high = __builtin_amdgcn_perm(words[1], words[0], 0x07050301u);
                large_v_bits |= high & (high << 1);
#else
                large_v_bits |= ((words[0] & (words[0] << 1)) |
                                 (words[1] & (words[1] << 1))) >> 8;
#endif
            }
            if constexpr (HalfOperands) {
                if (half_pv) {
                    sparse_half_qk_dot(half_p, sparse_direct_lane_v_half(values, d), pv[d]);
                    continue;
                }
            }
            dot(p, Cache::lane_v(values, d), pv[d]);
        }
    }
    if (!query_loaded) {
#pragma unroll
        for (int d = 0; d < 16; ++d)
            pv[d] = {0, 0, 0, 0};
    }
    if constexpr (!Cache::fp8 && RowsPerCTA == 8) {
        // A nonfinite score can invalidate just one of the four partial states
        // in the original reduction. Recompute exceptional rows with that exact
        // partitioning before publishing the output.
        bool exceptional = !isfinite(row_sum) || (large_v_bits & 0x40404040u) != 0;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
#pragma unroll
            for (int e = 0; e < 4; ++e) exceptional |= !isfinite(pv[d][e]);
        }
        const bool retry = __ballot(exceptional) != 0;
        if (lane == 0) bf16_retry[row * kv_heads + kv_head] = retry;
        if (retry) return;
    }
    constexpr bool RawWaveMerge = UnmaskedHeads && Waves > 1;
    float final_lse;
    if constexpr (RawWaveMerge)
        final_lse = row_sum > 0 ? row_max : -INFINITY;
    else
        final_lse = row_sum > 0 ? row_max + log2f(row_sum) : -INFINITY;
    if constexpr (RawWaveMerge) {
        if (!(row_sum > 0)) {
#pragma unroll
            for (int d = 0; d < 16; ++d) pv[d] = {0, 0, 0, 0};
        }
    } else {
#pragma unroll
        for (int d = 0; d < 16; ++d) {
#pragma unroll
            for (int e = 0; e < 4; ++e)
                pv[d][e] = row_sum > 0 ? pv[d][e] / row_sum : 0.0f;
        }
    }
    if constexpr (Waves > 1) {
        constexpr int stride = kSharedStride;
        constexpr bool KeepWaveZero = UnmaskedHeads;
        constexpr int SharedWaves = Waves - (KeepWaveZero ? 1 : 0);
        extern __shared__ float shared[];
        float *shared_lse = shared + SharedWaves * Group * stride;
        float *shared_sum = shared_lse + Waves * Group;
        if (r < Group) {
#pragma unroll
            for (int d = 0; d < 16; ++d) {
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    if (!KeepWaveZero || wave != 0)
                        shared[((wave - (KeepWaveZero ? 1 : 0)) * Group + r) * stride +
                               (16 * (g + 4 * e) + d)] = pv[d][e];
            }
            if (g == 0) {
                shared_lse[wave * Group + r] = final_lse;
                // A poisoned QK state is different from an empty wave.
                if constexpr (Group != kGroup) {
                    if (isnan(row_sum))
                        shared_lse[wave * Group + r] = __int_as_float(0x7fc00000);
                }
                if constexpr (RawWaveMerge)
                    shared_sum[wave * Group + r] = row_sum > 0 ? row_sum : 0.0f;
            }
        }
        __syncthreads();
        if (wave != 0)
            return;
        if (r < Group) {
            float maximum = -INFINITY, denominator = 0;
            float weights[Waves];
#pragma unroll
            for (int w = 0; w < Waves; ++w)
                maximum = fmaxf(maximum, shared_lse[w * Group + r]);
#pragma unroll
            for (int w = 0; w < Waves; ++w) {
                weights[w] =
                    maximum > -INFINITY
                        ? sparse_attention_detail::mmac::exp2(shared_lse[w * Group + r] - maximum)
                        : 0;
                if constexpr (RawWaveMerge)
                    denominator += weights[w] * shared_sum[w * Group + r];
                else
                    denominator += weights[w];
            }
            bool bad_qk = false;
            if constexpr (Group != kGroup) {
#pragma unroll
                for (int w = 0; w < Waves; ++w)
                    bad_qk |= isnan(shared_lse[w * Group + r]);
                if (bad_qk) denominator = 0.0f;
            }
#pragma unroll
            for (int d = 0; d < 16; ++d) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float value = 0;
#pragma unroll
                    for (int w = 0; w < Waves; ++w) {
                        const float state = (KeepWaveZero && w == 0)
                            ? pv[d][e]
                            : shared[((w - (KeepWaveZero ? 1 : 0)) * Group + r) * stride +
                                     (16 * (g + 4 * e) + d)];
                        value += state * weights[w];
                    }
                    pv[d][e] = denominator > 0 ? value / denominator : 0;
                }
            }
            final_lse = denominator > 0 ? maximum + log2f(denominator) : -INFINITY;
            if constexpr (Group != kGroup) {
                if (bad_qk) final_lse = __int_as_float(0x7fc00000);
            }
        }
    }
    const int64_t pr = (static_cast<int64_t>(split) * rows + row) * heads + first_head + r;
    const float vs_out = Cache::fp8 ? *v_scale_ptr : 1.0f;
    if (r < Group) {
#pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const Float4 value = Float4{pv[4 * chunk][e], pv[4 * chunk + 1][e],
                                           pv[4 * chunk + 2][e], pv[4 * chunk + 3][e]} * vs_out;
                const int column = 16 * (g + 4 * e) + 4 * chunk;
                if (is_split) {
                    *reinterpret_cast<Float4 *>(partial + pr * 256 + column) = value;
                } else {
                    const Half4 packed = paged_probability<Cache::fp8>(value);
                    out.store4(row, first_head + r, column, os0, os1, packed);
                }
            }
        }
    }
    if (r < Group && is_split && g == 0) {
        // A bad QK score poisons the full head, including across splits.
        // Keep that state distinct from a split with no valid tokens.
        if constexpr (Group == 4 || Group == 8) {
            if (isnan(row_sum)) final_lse = __int_as_float(0x7fc00000);
        }
        lse[pr] = final_lse;
    }
    if constexpr (CheckSplitDensity) {
        if (r < Group && !is_split && g == 0) {
            // Split zero wrote the final output. Other partials are unwritten.
            lse[pr] = __int_as_float(kPagedDirectOutputLseBits);
        }
    }
#endif
}

// Compatibility path for other groups, head dimensions or alignments; no split workspace.
template <class Cache>
__global__ void sparse_gqa_paged_attention_generic_kernel(
    const at::BFloat16 *q, const typename Cache::KElement *k, const typename Cache::VElement *v,
    const int32_t *indices, const int32_t *table, const int32_t *requests, PagedOutput out,
    int64_t heads, int64_t group, int64_t dim, int64_t pages, int64_t page_size,
    int64_t table_width, int64_t num_requests, int64_t topk, int64_t qs0, int64_t qs1,
    CacheStrides ks, CacheStrides vs, int64_t is0, int64_t ts0, int64_t os0, int64_t os1,
    float scale_log2, const float *k_scale_ptr, const float *v_scale_ptr) {
    if constexpr (Cache::fp8)
        scale_log2 *= *k_scale_ptr;
    constexpr int block_n = 64;
    const int64_t dim_tiles = (dim + kOutputTile - 1) / kOutputTile;
    int64_t program = blockIdx.x;
    const int64_t dim_start = (program % dim_tiles) * kOutputTile;
    program /= dim_tiles;
    const int64_t head = program % heads;
    program /= heads;
    const int64_t row = program;
    const int lane = threadIdx.x;
    const int64_t kv_head = head / group;
    const int64_t request = requests[row];
    const bool request_valid = request >= 0 && request < num_requests;
    const int64_t tiles = (topk + block_n - 1) / block_n;
    __shared__ float scores[64];
    __shared__ at::BFloat16 probabilities[64];
    __shared__ int64_t physical_pages[64];
    __shared__ int64_t offsets[64];
    __shared__ float maximum, normalizer, alpha;
    if (lane == 0) {
        maximum = -1.0e20f;
        normalizer = 0.0f;
    }
    float acc[4] = {0, 0, 0, 0};
    __syncthreads();
    for (int64_t tile = 0; tile < tiles; ++tile) {
        if (lane < block_n) {
            const int64_t column = tile * block_n + lane;
            const int64_t token = column < topk ? indices[row * is0 + column] : -1;
            const bool valid = request_valid && token >= 0 && token / page_size < table_width;
            int64_t page = valid ? table[request * ts0 + token / page_size] : -1;
            if (page < 0 || page >= pages)
                page = -1;
            physical_pages[lane] = page;
            offsets[lane] = token >= 0 ? token % page_size : 0;
            float dot = 0.0f;
            if (page >= 0) {
                const int64_t kb = page * ks.block + offsets[lane] * ks.token + kv_head * ks.head;
                for (int64_t d = 0; d < dim; ++d)
                    dot += static_cast<float>(q[row * qs0 + head * qs1 + d]) *
                           Cache::decode(k[kb + d]);
            }
            scores[lane] = page >= 0 ? dot * scale_log2 : -1.0e20f;
        }
        __syncthreads();
        if (lane == 0) {
            float next_max = maximum;
            for (int t = 0; t < block_n; ++t)
                next_max = fmaxf(next_max, scores[t]);
            alpha = exp2f(maximum - next_max);
            float sum = 0;
            for (int t = 0; t < block_n; ++t) {
                const float p = physical_pages[t] >= 0 ? exp2f(scores[t] - next_max) : 0.0f;
                sum += p;
                probabilities[t] = at::BFloat16(p);
            }
            normalizer = normalizer * alpha + sum;
            maximum = next_max;
        }
        __syncthreads();
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            const int64_t d = dim_start + lane + part * kThreads;
            if (d < dim) {
                acc[part] *= alpha;
                for (int t = 0; t < block_n; ++t) {
                    const int64_t page = physical_pages[t];
                    if (page >= 0) {
                        const int64_t vb =
                            page * vs.block + offsets[t] * vs.token + kv_head * vs.head;
                        acc[part] +=
                            static_cast<float>(probabilities[t]) * Cache::decode(v[vb + d]);
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int part = 0; part < 4; ++part) {
        const int64_t d = dim_start + lane + part * kThreads;
        if (d < dim) {
            float value = normalizer > 0 ? acc[part] / fmaxf(normalizer, 1.0e-20f) : 0.0f;
            if constexpr (Cache::fp8)
                value *= *v_scale_ptr;
            out.store(row, head, d, os0, os1, value);
        }
    }
}

// Strides are measured in elements. The input contract checks stride(3) separately.
inline bool shared_cache_offsets(const at::Tensor &k, const at::Tensor &v) {
    return k.stride(0) == v.stride(0) && k.stride(1) == v.stride(1) && k.stride(2) == v.stride(2);
}

// Host input contract only; allocation and current-stream work stay in run_paged_attention.
inline void validate_paged_attention_inputs(const at::Tensor &q, const at::Tensor &k_cache,
    const at::Tensor &v_cache, const at::Tensor &logical_indices,
    const at::Tensor &block_table, const at::Tensor &token_to_req) {
    using namespace sparse_attention_detail;
    TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.size(1) > 0,
                "q must be [rows, heads, head_dim] on the accelerator");
    check_device(k_cache, q, "k_cache");
    check_device(v_cache, q, "v_cache");
    TORCH_CHECK(q.scalar_type() == at::kBFloat16, "paged sparse GQA requires BF16 Q");
    TORCH_CHECK(k_cache.dim() == 4 && v_cache.sizes() == k_cache.sizes(),
                "K/V must have matching [pages, page_size, kv_heads, head_dim] shapes");
    TORCH_CHECK(k_cache.size(0) > 0 && k_cache.size(1) > 0 && k_cache.size(2) > 0,
                "K/V cache must be nonempty");
    const int64_t dim = q.size(2);
    TORCH_CHECK(dim >= 16 && (dim & (dim - 1)) == 0 && k_cache.size(3) == dim,
                "head_dim must match K/V and be a power of two >= 16");
    TORCH_CHECK(q.size(1) % k_cache.size(2) == 0,
                "paged sparse GQA requires query_heads divisible by kv_heads (got ",
                q.size(1), " and ", k_cache.size(2), ")");
    check_i32(logical_indices, q, "logical_indices");
    check_i32(block_table, q, "block_table");
    check_i32(token_to_req, q, "token_to_req");
    TORCH_CHECK(k_cache.size(1) <= int64_t(std::numeric_limits<int>::max()),
                "k_cache page size must fit in int32 (got ", k_cache.size(1), ")");
    TORCH_CHECK(logical_indices.dim() == 2 && logical_indices.size(0) == q.size(0) &&
                    logical_indices.size(1) > 0,
                "logical_indices must be [rows, positive_topk]");
    TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) > 0 && block_table.size(1) > 0,
                "block_table must be nonempty and two-dimensional");
    TORCH_CHECK(token_to_req.dim() == 1 && token_to_req.numel() == q.size(0) &&
                    token_to_req.stride(0) == 1,
                "token_to_req must be contiguous [rows]");
    TORCH_CHECK(q.stride(2) == 1 && k_cache.stride(3) == 1 && v_cache.stride(3) == 1 &&
                    logical_indices.stride(1) == 1 && block_table.stride(1) == 1,
                "Q/K/V head dimensions and metadata columns must be contiguous");
}

// Paged GQA stores partial outputs and log-sum-exp in split-major FP32 tensors.
// Keep the owners alive through the merge on the current stream.
struct PagedSplitWorkspace {
    at::Tensor partial, lse;
    float *partial_ptr = nullptr, *lse_ptr = nullptr;

    PagedSplitWorkspace(const at::Tensor &q, int splits) {
        if (splits <= 1) return;
        const auto opts = q.options().dtype(at::kFloat);
        partial = at::empty({splits, q.size(0), q.size(1), q.size(2)}, opts);
        lse = at::empty({splits, q.size(0), q.size(1)}, opts);
        partial_ptr = partial.data_ptr<float>();
        lse_ptr = lse.data_ptr<float>();
    }
};

// FP8-only dispatch is defined in sparse_gqa_paged_attention_fp8.cu.
// Borrow validated tensors for this call only. Workspace owners stay in the launch that uses them.
struct Fp8Launch {
    const at::Tensor &q, &k_cache, &v_cache, &logical_indices, &block_table, &token_to_req, &out;
    const PagedOutput &output;
    const float *k_scale_ptr, *v_scale_ptr;
    hipStream_t stream;
    int64_t programs, group;
    int device_cus;
    const int (&grid_limits)[3];
    bool wide_e5_rows;
    at::IntArrayRef context_lengths, query_lengths;
    int64_t first_request, request_count;

    template<class Cache>
    void launch_direct(SmallGroupPagedSchedule schedule, bool use_half, bool arch936,
                       bool probe_g8, bool allow_auto_spans = true) const;

    template<class Cache>
    at::Tensor try_predecode(const c10::optional<at::Tensor> &gate, const hipDeviceProp_t *known_props,
                             bool native_single_kv) const;

    template<class Cache, class PageLookup>
    void launch_routed_half(PageLookup page_lookup, const int32_t *row_tile_counts,
                            const int32_t *mixed_route, const int32_t *ordered_indices) const;
};

// ---- Host orchestration: preserve validation order and workspace lifetime ----
template <class Cache>
at::Tensor run_paged_attention(const at::Tensor &q, const at::Tensor &k_cache, const at::Tensor &v_cache,
               const at::Tensor &logical_indices, const at::Tensor &block_table,
               const at::Tensor &token_to_req, c10::optional<at::Tensor> out_,
               const c10::optional<at::Tensor>& gate,
               const float *k_scale_ptr = nullptr, const float *v_scale_ptr = nullptr,
               const hipDeviceProp_t *known_props = nullptr,
               const int32_t *row_tile_counts = nullptr,
               const int32_t *mixed_route = nullptr, bool skip_prepare = false,
               const int32_t *ordered_indices = nullptr, at::IntArrayRef context_lengths = {},
               at::IntArrayRef query_lengths = {}) {
    using namespace sparse_attention_detail;
    validate_paged_attention_inputs(q, k_cache, v_cache, logical_indices, block_table, token_to_req);
    const int64_t dim = q.size(2);
    at::hip::HIPGuardMasqueradingAsCUDA guard{static_cast<char>(q.get_device())};
    auto out = out_.has_value() ? *out_ : at::empty_like(q);
    check_device(out, q, "out");
    TORCH_CHECK(out.sizes() == q.sizes() && out.scalar_type() == q.scalar_type() &&
                    out.stride(2) == 1,
                "out must match Q shape/dtype/device with contiguous head dimension");
    PagedOutput output{out.data_ptr<at::BFloat16>(), nullptr, 0, 0};
    if (gate) {
        TORCH_CHECK(gate->device() == q.device() && gate->scalar_type() == q.scalar_type() &&
                    gate->sizes() == q.sizes() && gate->stride(2) == 1,
                    "gate must match Q shape/dtype/device with contiguous channels");
        output.gate = gate->data_ptr<at::BFloat16>();
        output.gs0 = gate->stride(0);
        output.gs1 = gate->stride(1);
    }
    if (q.size(0) == 0)
        return out;
    const int64_t programs = q.size(0) * k_cache.size(2);
    const int64_t tiles = (logical_indices.size(1) + 15) / 16;
    const int64_t group = q.size(1) / k_cache.size(2);
    // Eight independent rows per CTA trade inter-row cache reuse for more
    // memory-level parallelism. Limit this schedule to the measured raw E5 layout.
    const bool native_pages = k_cache.size(1) == kNativePageSize;
    const bool native_layout = native_pages && k_cache.stride(1) == kNativeTokenStride;
    const bool single_kv_512 = k_cache.stride(1) == kNativeTokenStride && k_cache.size(2) == 1;
    const bool large_prefill = q.size(0) >= 4096;
    const bool wide_e5_rows = Cache::fp8 && Cache::e5 && Cache::shared_offsets &&
        Cache::packed_nan && !Cache::mixed_predecoded && large_prefill &&
        dim == 256 && native_layout &&
        logical_indices.size(1) == 2051;
    const auto aligned_cache = [](const at::Tensor &t) {
        return sparse_attention_detail::is_pointer_aligned_8(t) &&
            t.stride(0) % 8 == 0 && t.stride(1) % 8 == 0 && t.stride(2) % 8 == 0;
    };
    const bool supported_tile = dim == 256 && is_pointer_aligned_8(q) &&
        aligned_cache(k_cache) && aligned_cache(v_cache) &&
        q.stride(0) % 8 == 0 && q.stride(1) % 8 == 0;
    bool fast = group == kGroup && supported_tile;
    const bool small_group_fp8 = Cache::fp8 && !Cache::mixed_predecoded &&
        (group == 4 || group == 8) && supported_tile;
    bool one_wave = true;
    bool native_fp8_arch = false;
    bool arch936 = false;
    bool arch92a = false;
    int device_cus = 1;
    int grid_limits[3] = {0, 0, 0};
    // Other targets use the scalar kernel when the MMAC body is unavailable.
    if (fast || small_group_fp8) {
        hipDeviceProp_t props{};
        if (known_props)
            props = *known_props;
        else
            C10_HIP_CHECK(hipGetDeviceProperties(&props, q.get_device()));
        const std::string arch(props.gcnArchName);
        // gfx936 BF16 and mid-size FP8 grids favor four waves in the paired sweep;
        // group-12 FP8 grids of at most four programs split wider with one wave.
        arch92a = arch.compare(0, 6, "gfx92a") == 0;
        native_fp8_arch = arch.compare(0, 6, "gfx938") == 0 || arch92a;
        arch936 = arch.compare(0, 6, "gfx936") == 0;
        fast = fast && (arch936 || native_fp8_arch);
        one_wave = (Cache::fp8 && (programs >= 128 || programs <= 4)) || native_fp8_arch;
        device_cus = std::max(1, props.multiProcessorCount);
        for (int i = 0; i < 3; ++i) grid_limits[i] = props.maxGridSize[i];
    }
    const auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
    if constexpr (Cache::mixed_predecoded)
        TORCH_CHECK(fast && arch936,
                    "private mixed K/V workspace requires the validated gfx936 MMAC path");
    [[maybe_unused]] const Fp8Launch fp8{
        q, k_cache, v_cache, logical_indices, block_table, token_to_req, out, output,
        k_scale_ptr, v_scale_ptr, stream, programs, group, device_cus, grid_limits, wide_e5_rows,
        context_lengths, query_lengths, 0, block_table.size(0)};

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__) || defined(__gfx938__)
    if constexpr (Cache::fp8 && !Cache::mixed_predecoded) {
        // E5 long rows share the same direct reader on G8 and G12 decode.
        // Keep tiny grids on the existing cooperative schedule and preserve
        // the adaptive G12 prefill reader (including its device-side routing).
        const bool use_half = supports_half_reader<Cache> && supported_tile && arch936 &&
            device_cus == kGfx936TunedCUs && logical_indices.size(1) >= kMinHalfSlots &&
            logical_indices.size(1) <= 2051 && programs > (Cache::e5 ? device_cus / 4 : device_cus) &&
            (group == 8 || (Cache::e5 && group == kGroup && q.size(0) <= 256)) &&
            q.size(0) <= grid_limits[0] && k_cache.size(2) <= grid_limits[1] &&
            (Cache::e5 || shared_cache_offsets(k_cache, v_cache));
        if (use_half || (small_group_fp8 && (arch936 || (native_fp8_arch && !arch92a)))) {
            const auto schedule = use_half
                ? SmallGroupPagedSchedule{gfx936_long_row_splits(programs, device_cus, Cache::e5), false, false}
                : choose_small_group_paged_schedule(q.size(0), k_cache.size(2), logical_indices.size(1),
                                                    device_cus, grid_limits, arch936, one_wave, group == 8, Cache::e5);
            fp8.launch_direct<Cache>(schedule, use_half, arch936, large_prefill && !native_pages);
            return out;
        }
    }
#endif
    if (!fast) {
        const int64_t grid = q.size(0) * q.size(1) * ((dim + kOutputTile - 1) / kOutputTile);
        sparse_gqa_paged_attention_generic_kernel<Cache><<<checked_grid_extent(grid), kThreads, 0, stream>>>(
            q.data_ptr<at::BFloat16>(),
            reinterpret_cast<const typename Cache::KElement *>(k_cache.data_ptr()),
            reinterpret_cast<const typename Cache::VElement *>(v_cache.data_ptr()),
            logical_indices.data_ptr<int32_t>(), block_table.data_ptr<int32_t>(),
            token_to_req.data_ptr<int32_t>(), output, q.size(1),
            group, dim, k_cache.size(0), k_cache.size(1), block_table.size(1),
            block_table.size(0), logical_indices.size(1), q.stride(0), q.stride(1),
            cache_strides(k_cache), cache_strides(v_cache), logical_indices.stride(0),
            block_table.stride(0), out.stride(0), out.stride(1),
            kLog2E / std::sqrt(static_cast<float>(dim)), k_scale_ptr, v_scale_ptr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out;
    }
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__)
    // G12 can prepare a private cache once. Recursive direct calls skip this step.
    if constexpr (Cache::fp8 && Cache::e5 && Cache::packed_nan &&
                  sizeof(typename Cache::KElement) == 1 && !Cache::mixed_predecoded) {
        if (!skip_prepare && arch936 && large_prefill) {
            auto prepared = fp8.try_predecode<Cache>(gate, known_props, native_pages && single_kv_512);
            if (prepared.defined()) return prepared;
        }
    }

// ---- Family performance policy: choose waves and private splits without changing the API ----
    const bool target936 = arch936 && Cache::packed_nan;
    // FP8 on gfx938/gfx92a: 129-tile tiny grids
    // favor four waves and smaller external merge fan-in. Keep V8
    // scheduling when the four-wave split CTAs exceed one per CU.
    if (Cache::fp8 && native_fp8_arch && tiles == 129) {
        if (programs <= device_cus / paged_four_wave_splits(programs, tiles))
            one_wave = false;
    }
    int splits = one_wave ? paged_one_wave_splits(programs, tiles, device_cus, native_fp8_arch)
                          : paged_four_wave_splits(programs, tiles);
    // E5 group-12 grids between two and four CTAs/CU: eight external
    // partitions increase partial/merge traffic without reducing main-kernel
    // latency. Four partitions won the paired full-interface sweep.
    if (arch936 && Cache::e5 &&
        programs > 2 * int64_t(device_cus) && programs <= 4 * int64_t(device_cus))
        splits = std::min(splits, 4);
    // Target G12 W4 keeps wave0 in registers. Raw merge state uses
    // 37824 bytes of LDS, still at most one CTA per 64-KiB CU.
    // Retain the measured one-CTA-round schedule below and the historical
    // schedule above one base CTA/CU (81..112 programs regressed).
    if (target936) {
        const int four_splits = gfx936_four_wave_splits(programs, tiles, device_cus);
        if (four_splits > 0) {
            one_wave = false;
            splits = four_splits;
        }
    }
    at::Tensor reordered;
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx92a__)
    if constexpr (Cache::fp8 && Cache::e5 && !Cache::mixed_predecoded) {
        // gfx92a reorders the direct FP8 reader without a Mixed workspace.
        const int64_t width = logical_indices.size(1);
        constexpr int64_t max_reorder_bytes = 64LL * 1024 * 1024;
        if (arch92a && one_wave && splits == 1 && large_prefill &&
            q.size(0) <= grid_limits[0] &&
            width >= kPagedReorderMinSlots && width <= kPagedReorderMaxSlots &&
            q.size(0) <= max_reorder_bytes / width / sizeof(int32_t) &&
            block_table.size(1) > 2LL * paged_mixed_budget_pages(k_cache.size(1), k_cache.size(2))) {
            constexpr int64_t max_tokens = int64_t{1} << 31;
            const int64_t page_size = k_cache.size(1);
            const int64_t token_limit = block_table.size(1) > max_tokens / page_size
                ? max_tokens : block_table.size(1) * page_size;
            if (token_limit > (1 << kPagedReorderBucketBit)) {
                try {
                    reordered = at::empty({q.size(0), width}, logical_indices.options());
                } catch (const c10::OutOfMemoryError &) {
                    // The direct reader can use the original indices.
                }
                if (reordered.defined()) {
                    launch_paged_index_reorder(logical_indices, reordered, token_limit, nullptr, stream);
                    ordered_indices = reordered.data_ptr<int32_t>();
                }
            }
        }
    }
#endif
    const PagedSplitWorkspace split_state(q, splits);
    // Reaching this point requires the G12, D256 fast path.
    // The dense two-head cache has enough queries to keep eight independent
    // waves occupied. Single-wave query reductions avoid the inter-wave LDS merge.
    const bool eligible_bf16_rows = !Cache::fp8 && arch936 && splits == 1 &&
        large_prefill && q.size(0) <= grid_limits[0] && native_layout && k_cache.size(2) == 2 &&
        k_cache.stride(0) == 2 * kNativePageSize * kNativeTokenStride &&
        k_cache.stride(2) == kNativePageSize * kNativeTokenStride &&
        q.is_contiguous() && k_cache.strides() == v_cache.strides() &&
        logical_indices.size(1) == 2051 && logical_indices.is_contiguous();
    at::Tensor retry_storage;
    uint8_t *bf16_retry = nullptr;
    if (eligible_bf16_rows) {
        try {
            retry_storage = at::empty({q.size(0), k_cache.size(2)}, q.options().dtype(at::kByte));
        } catch (const c10::OutOfMemoryError &) {
            // The original reduction needs no per-row flags.
        }
        if (retry_storage.defined()) bf16_retry = retry_storage.data_ptr<uint8_t>();
    }
    const bool independent_bf16_rows = bf16_retry != nullptr;
    if (independent_bf16_rows) one_wave = true;
    const bool grid3d = target936 &&
                        q.size(0) <= grid_limits[0] &&
                        k_cache.size(2) <= grid_limits[1] && splits <= grid_limits[2];
    const bool row8_grid = target936 && splits > 1 && q.size(0) % 8 == 0 &&
                           k_cache.size(2) <= grid_limits[0] / 8 &&
                           q.size(0) / 8 <= grid_limits[1] && splits <= grid_limits[2];
    const auto flat_grid = checked_grid_extent(programs * splits);
    const dim3 grid = row8_grid ? dim3(k_cache.size(2) * 8, q.size(0) / 8, splits)
                               : (grid3d ? dim3(q.size(0), k_cache.size(2), splits)
                                         : dim3(flat_grid));
    auto launch = [&](auto wave_tag, auto split_tag, auto ahead_tag, auto page_lookup) {
        constexpr int Waves = decltype(wave_tag)::value;
        const int shared_bytes = paged_wave_merge_bytes<Waves, kGroup, Cache::packed_nan>(arch936);
        auto launch_grid = [&](auto grid_tag, auto tile_tag) {
          auto emit = [&](auto rows_tag) {
            constexpr int RowsPerCTA = decltype(rows_tag)::value;
            const dim3 kernel_grid = RowsPerCTA > 1
                ? dim3((q.size(0) + RowsPerCTA - 1) / RowsPerCTA, k_cache.size(2), 1)
                : grid;
            auto emit_route = [&](auto routing_tag) {
              if constexpr (Cache::shared_offsets && Cache::fp8 && Cache::e5 &&
                            Cache::packed_nan && Waves == 1 && !decltype(split_tag)::value &&
                            decltype(grid_tag)::value && !decltype(tile_tag)::value &&
                            RowsPerCTA == 4 && decltype(routing_tag)::value == (Cache::mixed_predecoded ? 1 : 2)) {
                if (arch936) {
                  fp8.launch_routed_half<Cache>(page_lookup, row_tile_counts, mixed_route, ordered_indices);
                  if constexpr (Cache::mixed_predecoded) return;
                }
              }
              auto launch = [&](auto wide_single_kv, auto lookup) {
                  auto emit_mmac = [&](auto retry_tag) {
                  sparse_gqa_paged_attention_mmac_kernel<Cache, Waves, decltype(split_tag)::value,
                                                      decltype(ahead_tag)::value,
                                                      decltype(grid_tag)::value,
                                                      decltype(tile_tag)::value, decltype(lookup),
                                                      RowsPerCTA, decltype(routing_tag)::value, decltype(wide_single_kv)::value,
                                                      decltype(retry_tag)::value>
                    <<<kernel_grid, Waves * 64 * RowsPerCTA, shared_bytes, stream>>>(
                        q.data_ptr<at::BFloat16>(),
                        reinterpret_cast<const typename Cache::KElement *>(k_cache.data_ptr()),
                        reinterpret_cast<const typename Cache::VElement *>(v_cache.data_ptr()),
                        logical_indices.data_ptr<int32_t>(), block_table.data_ptr<int32_t>(),
                        token_to_req.data_ptr<int32_t>(), output, split_state.partial_ptr,
                        split_state.lse_ptr, q.size(0), q.size(1), k_cache.size(2), k_cache.size(0),
                        block_table.size(1), block_table.size(0), logical_indices.size(1), q.stride(0),
                        q.stride(1), cache_strides(k_cache), cache_strides(v_cache),
                        logical_indices.stride(0), block_table.stride(0), out.stride(0), out.stride(1),
                        splits, k_scale_ptr, v_scale_ptr, lookup, row_tile_counts,
                        mixed_route, ordered_indices, bf16_retry);
                  };
                  if constexpr (!Cache::fp8 && Waves == 4 && !decltype(split_tag)::value) {
                      if (independent_bf16_rows) {
                          emit_mmac(std::true_type{});
                          return;
                      }
                  }
                  emit_mmac(std::false_type{});
              };
              // Wide loads use one KV head and a 512-element token stride. Page stride stays dynamic.
              if constexpr (RowsPerCTA == 4 && decltype(routing_tag)::value == 2 && Cache::shared_offsets) {
                  if (arch936 && ordered_indices && logical_indices.size(1) <= INT_MAX - 64 &&
                      single_kv_512 &&
                      (reinterpret_cast<uintptr_t>(k_cache.data_ptr()) & 15) == 0 &&
                      (k_cache.stride(0) & 15) == 0) {
                      if (native_pages) launch(std::true_type{}, NativePageLookup{});
                      else launch(std::true_type{}, page_lookup);
                      return;
                  }
              }
              launch(std::false_type{}, page_lookup);
            };
            if constexpr (Cache::fp8 && Cache::e5 && Cache::packed_nan && Waves == 1 &&
                          !decltype(split_tag)::value && decltype(grid_tag)::value &&
                          !decltype(tile_tag)::value) {
                if (mixed_route) {
                    emit_route(std::integral_constant<int, Cache::mixed_predecoded ? 1 : 2>{});
                    return;
                }
            }
            emit_route(std::integral_constant<int, 0>{});
          };
          if constexpr ((Cache::mixed_predecoded ||
                         (Cache::fp8 && Cache::e5 && Cache::packed_nan)) && Waves == 1 &&
                        !decltype(split_tag)::value && decltype(grid_tag)::value &&
                        !decltype(tile_tag)::value) {
              if (arch936) {
                  emit(std::integral_constant<int, 4>{});
                  return;
              }
          }
          if constexpr (!Cache::fp8 && Waves == 1 && !decltype(split_tag)::value &&
                        decltype(grid_tag)::value && !decltype(tile_tag)::value) {
              if (independent_bf16_rows) {
                  emit(std::integral_constant<int, 8>{});
                  return;
              }
          }
          emit(std::integral_constant<int, 1>{});
        };
        if constexpr (Cache::packed_nan) {
            if constexpr (decltype(split_tag)::value) {
                if (row8_grid) {
                    launch_grid(std::true_type{}, std::true_type{});
                    return;
                }
            }
            if (grid3d) {
                launch_grid(std::true_type{}, std::false_type{});
                return;
            }
        }
        if constexpr (!Cache::fp8 && Waves == 1 && !decltype(split_tag)::value) {
            if (independent_bf16_rows) {
                launch_grid(std::true_type{}, std::false_type{});
                return;
            }
        }
        launch_grid(std::false_type{}, std::false_type{});
    };
    // gfx936 BF16 unsplit lookahead: 512-row grids gain, 1024-row grids lose (80 CUs).
    const hytlass::FastDivmod page_divisor(static_cast<int>(k_cache.size(1)));
    auto launch_waves = [&](auto split_tag) {
        auto launch_ahead = [&](auto wave_tag) {
            if constexpr (!Cache::fp8 && !decltype(split_tag)::value) {
                if (arch936 && programs <= 8 * int64_t(device_cus)) {
                    launch(wave_tag, split_tag, std::true_type{}, page_divisor);
                    return;
                }
            }
            launch(wave_tag, split_tag, std::false_type{}, page_divisor);
        };
        if (one_wave)
            launch_ahead(std::integral_constant<int, 1>{});
        else
            launch_ahead(std::integral_constant<int, 4>{});
    };
    if (splits > 1) {
        launch_waves(std::true_type{});
    } else {
        launch_waves(std::false_type{});
        if constexpr (!Cache::fp8) {
            if (independent_bf16_rows) {
                one_wave = false;
                launch_waves(std::false_type{});
            }
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (splits > 1) {
        if (target936 && gfx936_tiny_four_wave_grid(programs, tiles)) {
            launch_merge_tiny32(split_state.partial_ptr, split_state.lse_ptr, output,
                                q.size(0), q.size(1), out.stride(0), out.stride(1), stream);
        } else {
            launch_merge(split_state.partial_ptr, split_state.lse_ptr, output, q.size(0), q.size(1),
                         splits, out.stride(0), out.stride(1), stream);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
#endif
    return out;
}

} // namespace sparse_gqa_paged_detail
