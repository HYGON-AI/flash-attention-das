// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once
// Paged GQA family: storage policies, shared kernels and host orchestration.
// Public entries live in the two precision CUs. Shared merge definitions live in the main CU.
// Reading order: operands/storage -> per-call preparation -> attention -> host dispatch.
#include "sparse_attention.h"
#include "hytlass/fast_math.h"
#include <type_traits>

namespace sparse_gqa_paged_detail {

using sparse_attention_detail::mmac::assemble_inlane_value_operand;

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

using sparse_e5_detail::sparse_half_key;
using sparse_e5_detail::sparse_half_qk_dot;
using sparse_e5_detail::sparse_try_half_query;

// Exact E5-bytes-to-FP16 operands, shared with the contiguous-KV reader.
using sparse_e5_detail::sparse_direct_lane_v_half;
using sparse_e5_detail::sparse_probability_half_bad;
using sparse_e5_detail::sparse_probability_half_proved;

// Keep fragment indexing dependent until the half-tag branch is instantiated.
// Other storage policies (e.g. Bf16Cache::Vec8) have no operator[].
template<class Fragment>
__device__ __forceinline__ sparse_attention_detail::mmac::Vec8 paged_half_fragment(
    const Fragment &fragment, int lane) {
    return sparse_half_key(fragment[0], fragment[1], lane);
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
constexpr int kPagedRouteWaves = 4;
constexpr int kPagedSummaryWaves = 4;
constexpr int kGfx936TunedCUs = 80;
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
    __device__ static __forceinline__ VFragment load_v(const Element *p) {
        return *reinterpret_cast<const VFragment *>(p);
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
    using Element = typename SourceCache::Element; // Public alias remains K.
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
    __device__ static __forceinline__ VFragment load_v(const VElement *p) {
        return Bf16Cache::load_v(p);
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
    __device__ static __forceinline__ VFragment load_v(const VElement* p) {
        VFragment value;
        __builtin_memcpy(&value, p, sizeof(value));
        return value;
    }
    // Exact old E5->BF16 operand path, used when even one rounded P cannot
    // make a finite/exact half roundtrip. Do not change P's BF16 rounding.
    __device__ static __forceinline__ sparse_attention_detail::mmac::Half4 lane_v(const VFragment* values,
                                                                                  int d) {
        const int chunk = d / 4, component = d % 4;
        uint32_t packed;
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx936__) || defined(__gfx938__))
        // First collect two chosen bytes per pair; their unused high bytes do
        // not matter. The third perm forms [token0,token1,token2,token3].
        const uint32_t selector = uint32_t(component) | (uint32_t(component + 4) << 8);
        const uint32_t ab = __builtin_amdgcn_perm(values[4 + chunk], values[chunk], selector);
        const uint32_t cd = __builtin_amdgcn_perm(values[12 + chunk], values[8 + chunk], selector);
        packed = __builtin_amdgcn_perm(cd, ab, 0x05040100u);
#else
        const int shift = component * 8;
        packed = ((values[chunk] >> shift) & 0xffu) | (((values[4 + chunk] >> shift) & 0xffu) << 8) |
                 (((values[8 + chunk] >> shift) & 0xffu) << 16) |
                 (((values[12 + chunk] >> shift) & 0xffu) << 24);
#endif
        // Private preparation already canonicalized every NaN byte. Decode
        // exactly four selected values once, rather than four complete words.
        return SourceCache::decode4_canonical(packed);
    }
};

template <class Cache> struct PagedCompactV : std::false_type {};
template <class SourceCache> struct PagedCompactV<CompactVPagedCache<SourceCache>> : std::true_type {};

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

// ---- Private FP8 preparation: metadata and KV stay on the current stream ----
// Canonicalize once while preparing private E5 K bytes; all other encodings
// remain bit-identical. The private decoder can then omit repeated NaN tests.
__device__ __forceinline__ uint32_t paged_canonical_e5_word(uint32_t bits) {
    const uint32_t nan_high = ((bits & 0x7f7f7f7fu) + 0x03030303u) & 0x80808080u;
    const uint32_t nan_mask = (nan_high >> 7) * 0xffu;
    return (bits & ~nan_mask) | (0x7e7e7e7eu & nan_mask);
}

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
__host__ __device__ constexpr uint32_t paged_mixed_budget_pages(int64_t page_size, int64_t kv_heads) {
    return uint32_t((uint64_t(24) * 1024u * 1024u) / uint64_t(page_size) / uint64_t(kv_heads) / 256u / 2u);
}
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
            local_rows_by_wave[wave] = local_rows;
            if (wide_e5_rows) wide_stats_by_wave[wave] = wide_stats;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int total = 0;
#pragma unroll
            for (int j = 0; j < kPagedRouteWaves; ++j) total += local_rows_by_wave[j];
            int selected = !active_limits || total >= 4 ? 1 : 0;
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
          int RowsPerCTA = 1, int Routing = 0, bool FixedPagedLayout = false, bool RetryOnly = false,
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
    constexpr bool WideK = FixedPagedLayout;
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
    // number collaborating on ONE query; it stays one for this experiment.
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
    const int64_t kv_head = FixedPagedLayout ? 0 : TileRows ? blockIdx.x >> 3
                                    : (Grid3D ? blockIdx.y : (blockIdx.x / rows) % kv_heads);
    const int split = FixedPagedLayout ? 0 : Grid3D ? blockIdx.z : blockIdx.x / rows / kv_heads;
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
    using TileIndex = std::conditional_t<FixedPagedLayout, int, int64_t>;
    static_assert(!FixedPagedLayout || (RowsPerCTA == 4 && Waves == 1 && !Split));
    const int row_splits = CheckSplitDensity && !is_split ? 1 : splits;
    const int shift = FixedPagedLayout ? 0 : __ffs(row_splits * Waves) - 1;
    const TileIndex first = FixedPagedLayout ? 0
        : (((split * Waves + wave) * tiles) >> shift);
    const TileIndex last = FixedPagedLayout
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
    constexpr bool Lookahead = Tuned && (Cache::fp8 || Split || Ahead);
#else
    constexpr bool Tuned = false;
    constexpr bool Lookahead = false;
#endif
    // Every consumer reads page/offset from lanes 0..15, which already hold
    // tokens 0..15, so the per-tile broadcast is skipped.
    constexpr bool DirectMeta = Tuned;
    // Lookahead keeps index(t+2) and table(t+1) loads in flight behind tile t's K/V.
    // Lanes 0..15 form each token's 64-bit K/V element offsets once (-1 when
    // masked); consumers shuffle those instead of redoing page/offset math.
    constexpr bool BaseMeta = Tuned;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
    // The remaining four MMAC head rows never contribute to an output.
    // Wave reductions preserve r, so their local score/P values need no mask.
    constexpr bool UnmaskedHeads = Cache::packed_nan || (Group == 8 && Waves == 4);
#else
    constexpr bool UnmaskedHeads = false;
#endif
    // The validated f16 operand path, restricted to the exact direct-output
    // instantiation the 2026-11-13 gfx936 capture reaches. Every other
    // instantiation, cache policy and architecture keeps the original operands.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
    constexpr bool HalfOperands = Cache::fp8 && Cache::e5 && Cache::packed_nan &&
        !Cache::mixed_predecoded && Routing == 2 && Waves == 1 && !Split &&
        Grid3D && !TileRows && RowsPerCTA == 4 && (!WideK || FixedPagedLayout) && BaseMeta;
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
            int logical_page;
            if constexpr (FixedPagedLayout) {
                logical_page = uint32_t(token) / 3200u;
                offset = uint32_t(token) % 3200u;
            } else {
                logical_page = page_lookup.divmod(offset, token);
            }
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
        if constexpr (!DirectMeta) {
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
        if constexpr (BaseMeta) {
            int64_t k_token = -1, v_token = -1;
            if (page >= 0) {
                if constexpr (FixedPagedLayout) {
                    k_token = int64_t(page) * ks.block + int64_t(offset) * 512;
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
        if (live_mask == (DirectMeta ? uint64_t{0xffff} : ~uint64_t{0})) {
            if (load_v_first) {
                if constexpr (BaseMeta) {
                    paged_load_lane_bases<Cache, false>(v, v_lane, r, values);
                } else {
                    paged_load_lane_values<Cache, false>(v, page, offset, g, r, kv_head, vs, values);
                }
            }
            if constexpr (WideK) {
                constexpr int window_size = FixedPagedLayout ? 4 : 2;
                Words4 wide[window_size];
#pragma unroll
                for (int i = 0; i < window_size; ++i)
                    __builtin_memcpy(wide + i, k + kb + i * 64 + (lane % 4) * 16, 16);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if constexpr (FixedPagedLayout) {
                        if (i == 1) __builtin_memcpy(values, v + v_lane[0] + 16 * r, 16);
                        if (i == 2) __builtin_memcpy(values + 4, v + v_lane[1] + 16 * r, 16);
                    }
                    const Words4 natural = wide[i % window_size];
                    if (i + window_size < 4)
                        __builtin_memcpy(wide + i % window_size,
                                         k + kb + (i + window_size) * 64 + (lane % 4) * 16, 16);
                    if constexpr (FixedPagedLayout) {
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
                if constexpr (BaseMeta) {
                    if constexpr (HalfOperands && Cache::shared_offsets) {
#pragma unroll
                        for (int j = FixedPagedLayout ? 2 : 1; j < 4; ++j)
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
                if constexpr (BaseMeta) {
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
                        if constexpr (HalfOperands && FixedPagedLayout) {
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
                if constexpr (BaseMeta) {
                    paged_load_lane_bases<Cache, true>(v, v_lane, r, values);
                } else {
                    paged_load_lane_values<Cache, true>(v, page, offset, g, r, kv_head, vs, values);
                }
            }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const bool live = BaseMeta ? v_lane[e] >= 0 : __shfl(page, g + e * 4, 64) >= 0;
            scores[e] =
                (UnmaskedHeads || r < Group) && live
                    ? scores[e] * (Cache::fp8 ? (0.0625f * kLog2E) * k_scale : (0.0625f * kLog2E))
                    : -1.0e20f;
        }
        float maximum = fmaxf(fmaxf(scores[0], scores[1]), fmaxf(scores[2], scores[3]));
        maximum = fmaxf(maximum, paged_xor16<ReadProvedPrefix || FixedPagedLayout>(maximum));
        maximum = fmaxf(maximum, __shfl_xor(maximum, 32, 64));
        maximum = fmaxf(maximum, row_max);
        const float alpha = sparse_attention_detail::mmac::exp2(row_max - maximum);
        Float4 probabilities;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const bool live = BaseMeta ? v_lane[e] >= 0 : __shfl(page, g + e * 4, 64) >= 0;
            probabilities[e] = (UnmaskedHeads || r < Group) && live
                                   ? sparse_attention_detail::mmac::exp2(scores[e] - maximum)
                                   : 0.0f;
        }
        float sum = (probabilities[0] + probabilities[1]) + (probabilities[2] + probabilities[3]);
        sum += paged_xor16<ReadProvedPrefix || FixedPagedLayout>(sum);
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

// Independent G12/G8 query waves on gfx936. Bounded private caches can
// use 32-bit offsets; raw pages retain the public table and 64-bit strides.
template<class Cache, class PageLookup = hytlass::FastDivmod, bool ProvedRoute = false, int Rows = 4,
         int Group = kGroup, bool Split = false>
__global__ __launch_bounds__(Rows * 64) void sparse_gqa_paged_attention_half_qk_kernel(
    const at::BFloat16 *q, const typename Cache::KElement *k, const typename Cache::VElement *v,
    const int32_t *indices, const int32_t *table, const int32_t *requests, PagedOutput out,
    int64_t rows, int64_t pages, int64_t table_width, int64_t num_requests, int64_t topk,
    int64_t qs0, int64_t qs1, CacheStrides ks, int64_t is0, int64_t ts0,
    int64_t os0, int64_t os1, const float *k_scale_ptr, const float *v_scale_ptr,
    PageLookup page_lookup, const int32_t *row_tile_counts,
    const int32_t *mixed_route, const int32_t *ordered_indices,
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
    const int64_t row = int64_t(blockIdx.x) * Rows + threadIdx.x / 64;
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
    if (row_tile_counts) {
        int32_t row_work = row_tile_counts[row];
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
    auto half_key = [](typename Cache::KFragment bits, int lane) -> Vec8 {
        if constexpr (Cache::e5) return paged_half_fragment(bits, lane);
        else return {Cache::unpack_half(__shfl(bits[0], lane, 64)),
                     Cache::unpack_half(__shfl(bits[1], lane, 64))};
    };
    auto half_v = [](const auto *v, int d) -> Half4 {
        if constexpr (Cache::e5) return sparse_direct_lane_v_half(v, d);
        else return Cache::unpack_half(Cache::gather_v(v, d));
    };
    // Pair adjacent 8-element K fragments and permute Q identically.
    // Wide prefill, unsplit G8 and two-wave decode load contiguous 64-byte K fragments.
    constexpr bool DirectK = Raw && Cache::e5 && (Rows == 8 || (Split && Rows == 2) || (Rows == 1 && Group == 8));
    constexpr bool PairK = Raw && Cache::e5 && Rows == 1 && !DirectK;
    const int key_lane = DirectK ? lane : r * 4 + g;
    auto column = [](int i, int part) {
        if constexpr (DirectK) return part * 64 + i * 8;
        else if constexpr (PairK) return (i / 2) * 64 + part * 16 + (i % 2) * 8;
        else return i * 32 + part * 8;
    };
    Vec8 query[8];
    auto load_query = [&] {
#pragma unroll
        for (int i = 0; i < 8; ++i)
            // Padded MMAC rows never store output. Duplicating head0
            // avoids a zero-object address and preserves the any-failure gate.
            query[i] = load8(q + row * qs0 +
                (first_head + (r < Group ? r : 0)) * qs1 + column(i, g));
    };
    const int32_t* row_indices = indices + row*is0;
    if constexpr (Raw && Group == kGroup) {
        if (ordered_indices && __builtin_amdgcn_readfirstlane(ordered_indices[row*topk]) != kPagedReorderKeepOrder)
            row_indices = ordered_indices + row*topk;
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
    auto lookup_page = [&](int token, int &offset) {
        int page = -1;
        offset = 0;
        if (token >= 0) {
            const int logical_page = page_lookup.divmod(offset, token);
            if constexpr (ReadProvedPrefix) {
                // Each active logical prefix was copied to its private base.
                if (proved_prefix) return private_base + logical_page;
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
    if constexpr (BatchIndices) pending = resolve(begin);
    else {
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
        for (int64_t tile = begin; tile < tiles; ++tile) {
            int first = 0;
            uint64_t live_mask;
            if constexpr (BatchIndices) {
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
            const int64_t kb = __shfl(token_base, first + (DirectK ? r : lane / 4), 64);
            const bool valid = kb >= 0;
            int64_t v_lane[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) v_lane[j] = __shfl(token_base, first + g + 4 * j, 64);
            typename Cache::VFragment values[16];
            Float4 scores = {0, 0, 0, 0};
            // Share the QK body, but specialize masked loads at compile time.
            auto qk_tile = [&](auto mask_tag) {
                constexpr bool Masked = decltype(mask_tag)::value;
                typename Cache::KFragment window[8];
                if constexpr (DirectK) {
#pragma unroll
                    for (int i = 0; i < 8; i += 2) {
                        if (!Masked || valid)
                            __builtin_memcpy(window + i, k + kb + column(i, g), 2 * sizeof(window[0]));
                        else
                            window[i] = window[i + 1] = typename Cache::KFragment{};
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        window[i] = (!Masked || valid) ? Cache::load_k(k + kb + column(i, lane % 4))
                                                       : typename Cache::KFragment{};
                }
                if constexpr (Raw) paged_load_lane_bases<Cache, Masked>(v, v_lane, r, values);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const auto natural = window[i];
                    if constexpr (decltype(half_tag)::value) {
                        const Vec8 key = half_key(natural, key_lane);
                        sparse_half_qk_dot(query[i].x, key.x, scores);
                        sparse_half_qk_dot(query[i].y, key.y, scores);
                    } else {
                        const Vec8 key = Cache::shuffle_k(natural, key_lane);
                        dot(query[i].x, key.x, scores);
                        dot(query[i].y, key.y, scores);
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
            maximum = fmaxf(maximum, paged_xor16<ReadProvedPrefix>(maximum));
            maximum = fmaxf(maximum, __shfl_xor(maximum, 32, 64));
            maximum = fmaxf(maximum, row_max);
            const float alpha = sparse_attention_detail::mmac::exp2(row_max - maximum);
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
                    bad |= uint32_t(p < 0x3880u || p > 0x3f80u);
                    h[e] = (p - 0x3800u) << 3;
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
#pragma unroll
                    for (int d = 0; d < 16; ++d)
                        sparse_half_qk_dot(prob, half_v(values, d), pv[d]);
                } else {
                    const Half4 probability = paged_probability<true>(probabilities);
#pragma unroll
                    for (int d = 0; d < 16; ++d)
                        dot(probability, Cache::lane_v(values, d), pv[d]);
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
        row_sum += paged_xor16<ReadProvedPrefix>(row_sum);
        row_sum += __shfl_xor(row_sum, 32, 64);
#pragma unroll
        for (int d = 0; d < 16; ++d) {
#pragma unroll
            for (int e = 0; e < 4; ++e)
                pv[d][e] = row_sum > 0 ? pv[d][e] / row_sum : 0.0f;
        }
        const float v_scale = *v_scale_ptr;
        if (r < Group) {
            const int64_t part = (int64_t(blockIdx.z) * rows + row) * gridDim.y * Group + first_head + r;
            if constexpr (!Split && Group == 8 && Raw && Cache::e5) {
                // Read the gate in contiguous 16-byte pieces for the active heads.
                if (out.gate && ((reinterpret_cast<uintptr_t>(out.gate) |
                     ((out.gs0 | out.gs1) * sizeof(at::BFloat16))) & 15) == 0) {
                    const auto *gate = out.gate + row * out.gs0 + (first_head + r) * out.gs1;
                    auto *dst = out.data + row * os0 + (first_head + r) * os1;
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
                        out.store4(row, first_head + r, column, os0, os1, packed);
                    }
                }
            }
        }
    };
    if (sparse_try_half_query(query)) {
        consume_tiles(std::true_type{});
        return;
    }
    load_query();
    consume_tiles(std::false_type{});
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
               const int32_t *ordered_indices = nullptr) {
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
    constexpr int64_t token_stride = 512, page_size = 3200;
    const bool two_kv_heads = q.size(1) == 24 && k_cache.size(2) == 2 &&
        k_cache.stride(0) == 2 * page_size * token_stride &&
        k_cache.stride(2) == page_size * token_stride;
    const bool wide_e5_rows = Cache::fp8 && Cache::e5 && Cache::shared_offsets &&
        Cache::packed_nan && !Cache::mixed_predecoded && q.size(0) >= 4096 &&
        dim == 256 && k_cache.size(1) == page_size && k_cache.stride(1) == token_stride &&
        logical_indices.size(1) == 2051;
    const bool supported_tile = dim == 256 && is_pointer_aligned_8(q) &&
                is_pointer_aligned_8(k_cache) && is_pointer_aligned_8(v_cache) &&
                q.stride(0) % 8 == 0 && q.stride(1) % 8 == 0 && k_cache.stride(0) % 8 == 0 &&
                k_cache.stride(1) % 8 == 0 && k_cache.stride(2) % 8 == 0 &&
                v_cache.stride(0) % 8 == 0 && v_cache.stride(1) % 8 == 0 &&
                v_cache.stride(2) % 8 == 0;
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
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__) || defined(__gfx938__)
    if constexpr (Cache::fp8 && !Cache::mixed_predecoded) {
        // E5 long rows share the same direct reader on G8 and G12 decode.
        // Keep tiny grids on the existing cooperative schedule and preserve
        // the adaptive G12 prefill reader (including its device-side routing).
        constexpr bool CanUseHalf = !Cache::e5 || (Cache::packed_nan && Cache::shared_offsets);
        const bool use_half = CanUseHalf && supported_tile && arch936 &&
            device_cus == kGfx936TunedCUs && logical_indices.size(1) >= 2048 &&
            logical_indices.size(1) <= 2051 && programs > (Cache::e5 ? device_cus / 4 : device_cus) &&
            (group == 8 || (Cache::e5 && group == kGroup && q.size(0) <= 256)) &&
            q.size(0) <= grid_limits[0] && k_cache.size(2) <= grid_limits[1] &&
            (Cache::e5 || (k_cache.stride(0) == v_cache.stride(0) &&
                           k_cache.stride(1) == v_cache.stride(1) &&
                           k_cache.stride(2) == v_cache.stride(2)));
        if (use_half || (small_group_fp8 && (arch936 || (native_fp8_arch && !arch92a)))) {
            const auto schedule = use_half
                ? SmallGroupPagedSchedule{gfx936_long_row_splits(programs, device_cus, Cache::e5), false, false}
                : choose_small_group_paged_schedule(q.size(0), k_cache.size(2), logical_indices.size(1),
                                                    device_cus, grid_limits, arch936, one_wave, group == 8, Cache::e5);
            const int splits = schedule.splits;
            at::Tensor partial, lse;
            float *partial_ptr = nullptr, *lse_ptr = nullptr;
            if (splits > 1) {
                partial = at::empty({splits, q.size(0), q.size(1), dim}, q.options().dtype(at::kFloat));
                lse = at::empty({splits, q.size(0), q.size(1)}, q.options().dtype(at::kFloat));
                partial_ptr = partial.data_ptr<float>();
                lse_ptr = lse.data_ptr<float>();
            }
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
                    partial_ptr, lse_ptr, q.size(0), q.size(1), k_cache.size(2), k_cache.size(0),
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
                if constexpr (CanUseHalf) {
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
                        sparse_gqa_paged_attention_half_qk_kernel<
                            Reader, hytlass::FastDivmod, false, Rows, decltype(group_tag)::value, decltype(split_tag)::value>
                            <<<grid, Rows * 64, 0, stream>>>(
                                q.data_ptr<at::BFloat16>(),
                                reinterpret_cast<const typename Cache::KElement *>(k_cache.data_ptr()),
                                reinterpret_cast<const typename Cache::VElement *>(v_cache.data_ptr()),
                                logical_indices.data_ptr<int32_t>(), block_table.data_ptr<int32_t>(),
                                token_to_req.data_ptr<int32_t>(), output,
                                q.size(0), k_cache.size(0), block_table.size(1), block_table.size(0),
                                logical_indices.size(1), q.stride(0), q.stride(1), cache_strides(k_cache),
                                logical_indices.stride(0), block_table.stride(0), out.stride(0), out.stride(1),
                                k_scale_ptr, v_scale_ptr, hytlass::FastDivmod(int(k_cache.size(1))),
                                nullptr, route.defined() ? route.data_ptr<int32_t>() : nullptr,
                                nullptr, partial_ptr, lse_ptr);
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
                launch_merge_with_nan_lse(partial_ptr, lse_ptr, output,
                                          q.size(0), q.size(1), splits, out.stride(0),
                                          out.stride(1), stream, schedule.check_split_density);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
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
// ---- FP8 preparation eligibility: representation safety precedes allocation ----
    if constexpr (Cache::fp8 && Cache::e5 && Cache::packed_nan &&
                  sizeof(typename Cache::KElement) == 1 && !Cache::mixed_predecoded) {
        // Large-M/high-reuse path. Every call (including every
        // graph replay) re-decodes on the current stream; no stale cross-call
        // cache or CPU metadata copy. Graph/event timing includes both GPU
        // prepass and main attention, not CPU allocator execution; allocations
        // remain within this public call, as in the original graph protocol.
        // For routed calls, reserve at most the number of pages allowed by
        // the same Mixed policy. Unrouted readers retain the table-shaped layout.
        constexpr int64_t index_limit = std::numeric_limits<int32_t>::max();
        const int64_t max_table_entries = std::min<int64_t>(
            index_limit, grid_limits[1]);
        const bool can_summarize = logical_indices.size(1) < index_limit &&
                                   q.size(0) <= grid_limits[0];
        const bool can_route = can_summarize && k_cache.size(2) <= grid_limits[1] &&
                               grid_limits[2] >= 1;
        const int64_t budget_pages = paged_mixed_budget_pages(k_cache.size(1), k_cache.size(2));
        if (!skip_prepare && arch936 && q.size(0) >= 4096 &&
            (!can_route || budget_pages > 0) &&
            block_table.size(0) <= max_table_entries / block_table.size(1) &&
            k_cache.size(1) <= index_limit / k_cache.size(2)) {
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
            bool representable = cache_elements <= cache_element_limit;
            for (const int64_t extent : {k_cache.size(1), k_cache.size(2), dim}) {
                if (!representable || cache_elements > cache_element_limit / extent) {
                    representable = false;
                    break;
                }
                cache_elements *= extent;
            }
            // D==256 and positive dimensions follow from validation/fast.
            // page_size*Hkv and logical pages were explicitly bounded to
            // INT32 above. Unsupported metadata/grids retain the direct path.
            if (representable &&
                (k_cache.size(1) * k_cache.size(2) + 3) / 4 <= grid_limits[0]) {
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
                        if (can_route && k_cache.size(2) == 1 && k_cache.size(1) == 3200 &&
                            k_cache.stride(1) == 512)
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
                        // unsplit W1 3D grid. Unsupported dimensions retain V19.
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
        }
    }
// ---- Family performance policy: choose waves and private splits without changing the API ----
    const bool target936 = arch936 && Cache::packed_nan;
    const bool tiny_target = target936 && gfx936_tiny_four_wave_grid(programs, tiles);
    // FP8 on gfx938/gfx92a: 129-tile tiny grids
    // favor four waves and smaller external merge fan-in. Keep V8
    // scheduling when the four-wave split CTAs exceed one per CU.
    if (Cache::fp8 && native_fp8_arch && tiles == 129) {
        const int64_t target = 1 + 127 / programs;
        int four_splits = 1;
        while (four_splits < target && four_splits * 2 <= 32)
            four_splits *= 2;
        if (programs <= device_cus / four_splits)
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
        if (arch92a && one_wave && splits == 1 && q.size(0) >= 4096 &&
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
    at::Tensor partial, lse;
    float *partial_ptr = nullptr;
    float *lse_ptr = nullptr;
    if (splits > 1) {
        partial = at::empty({splits, q.size(0), q.size(1), dim}, q.options().dtype(at::kFloat));
        lse = at::empty({splits, q.size(0), q.size(1)}, q.options().dtype(at::kFloat));
        partial_ptr = partial.data_ptr<float>();
        lse_ptr = lse.data_ptr<float>();
    }
    // Preserve the flat fallback when a 3D grid dimension is too large.
    // The dense two-head cache has enough queries to keep eight independent
    // waves occupied. Single-wave query reductions avoid the inter-wave LDS merge.
    const bool eligible_bf16_rows = !Cache::fp8 && arch936 && splits == 1 &&
        q.size(0) >= 4096 && q.size(0) <= grid_limits[0] && two_kv_heads &&
        q.is_contiguous() && dim == 256 && k_cache.size(1) == page_size &&
        k_cache.stride(1) == token_stride && k_cache.strides() == v_cache.strides() &&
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
                  auto emit_half = [&](auto rows_per_cta) {
                      constexpr int Rows = decltype(rows_per_cta)::value;
                      const dim3 half_grid((q.size(0) + Rows - 1) / Rows, k_cache.size(2), 1);
                  sparse_gqa_paged_attention_half_qk_kernel<Cache, decltype(page_lookup), Cache::mixed_predecoded, Rows>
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
                      if (wide_e5_rows) emit_half(std::integral_constant<int,8>{});
                  }
                  if constexpr (Cache::mixed_predecoded) return;
                }
              }
              auto launch = [&](auto fixed_layout) {
                  auto emit_mmac = [&](auto retry_tag) {
                  sparse_gqa_paged_attention_mmac_kernel<Cache, Waves, decltype(split_tag)::value,
                                                      decltype(ahead_tag)::value,
                                                      decltype(grid_tag)::value,
                                                      decltype(tile_tag)::value, decltype(page_lookup),
                                                      RowsPerCTA, decltype(routing_tag)::value, decltype(fixed_layout)::value,
                                                      decltype(retry_tag)::value>
                    <<<kernel_grid, Waves * 64 * RowsPerCTA, shared_bytes, stream>>>(
                        q.data_ptr<at::BFloat16>(),
                        reinterpret_cast<const typename Cache::KElement *>(k_cache.data_ptr()),
                        reinterpret_cast<const typename Cache::VElement *>(v_cache.data_ptr()),
                        logical_indices.data_ptr<int32_t>(), block_table.data_ptr<int32_t>(),
                        token_to_req.data_ptr<int32_t>(), output, partial_ptr,
                        lse_ptr, q.size(0), q.size(1), k_cache.size(2), k_cache.size(0),
                        block_table.size(1), block_table.size(0), logical_indices.size(1), q.stride(0),
                        q.stride(1), cache_strides(k_cache), cache_strides(v_cache),
                        logical_indices.stride(0), block_table.stride(0), out.stride(0), out.stride(1),
                        splits, k_scale_ptr, v_scale_ptr, page_lookup, row_tile_counts,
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
              // The source page stride remains dynamic, including for interleaved K/V.
              if constexpr (RowsPerCTA == 4 && decltype(routing_tag)::value == 2 && Cache::shared_offsets) {
                  if (arch936 && ordered_indices && logical_indices.size(1) <= INT_MAX - 64 &&
                      k_cache.size(2) == 1 && k_cache.size(1) == 3200 && k_cache.stride(1) == 512 &&
                      (reinterpret_cast<uintptr_t>(k_cache.data_ptr()) & 15) == 0 &&
                      (k_cache.stride(0) & 15) == 0) {
                      launch(std::true_type{});
                      return;
                  }
              }
              launch(std::false_type{});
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
    const bool ahead = arch936 && splits == 1 && programs <= 8 * int64_t(device_cus);
    auto launch_waves = [&](auto split_tag) {
        auto launch_lookup = [&](auto wave_tag, auto ahead_tag) {
            // A page holding more than INT_MAX tokens is outside this
            // operator's contract; the host rejects it above rather than
            // compiling a second copy of every kernel for that shape.
            launch(wave_tag, split_tag, ahead_tag,
                   hytlass::FastDivmod(static_cast<int>(k_cache.size(1))));
        };
        auto launch_ahead = [&](auto wave_tag) {
            if constexpr (!Cache::fp8 && !decltype(split_tag)::value) {
                if (ahead) {
                    launch_lookup(wave_tag, std::true_type{});
                    return;
                }
            }
            launch_lookup(wave_tag, std::false_type{});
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
        if (tiny_target) {
            launch_merge_tiny32(partial_ptr, lse_ptr, output,
                                q.size(0), q.size(1), out.stride(0), out.stride(1), stream);
        } else {
            launch_merge(partial_ptr, lse_ptr, output, q.size(0), q.size(1),
                         splits, out.stride(0), out.stride(1), stream);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
#endif
    return out;
}

} // namespace sparse_gqa_paged_detail
