// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once
// Region family: shared parameters/storage, metadata, host orchestration and kernel templates.
// The main CU owns shared merge and BF16 launchers; the FP8 CU owns codecs and preparation.
// BF16 launchers are also called after FP8 predecode; this dependency is intentional.
#include "sparse_attention.h"
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace sparse_region_detail {
// Shared by prefill and decode; defined in sparse_region_attention.cu.
void merge_internal_states(const at::Tensor &workspace, const at::Tensor &workspace_lse,
    at::Tensor &out, at::Tensor &lse, int64_t state_rows, int dim, int parts, hipStream_t stream, bool vector_merge);
inline bool region_native_fp8_enabled() {
    const char *value = std::getenv("FLASH_ATTENTION_REGION_NATIVE_FP8");
    return !value || std::strcmp(value, "0") != 0;
}

// ---- Numerical units and device helpers ----
// Scores and internal LSE use log2; public LSE uses natural logarithms.
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;
constexpr int kTargetWavesPerCu = 16;

__device__ __forceinline__ float region_exp2(float value) {
    return __builtin_amdgcn_exp2f(value);
}

// Half4 carries BF16 bits; MMAC accumulates in FP32.
__device__ __forceinline__ void region_dot(sparse_attention_detail::mmac::Half4 a,
    sparse_attention_detail::mmac::Half4 b, sparse_attention_detail::mmac::Float4 &acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    using sparse_attention_detail::mmac::Bf4;
    acc = __builtin_hcu_mmac_f32_16x16x16_bf16(
        *reinterpret_cast<const Bf4*>(&a), *reinterpret_cast<const Bf4*>(&b), acc);
#endif
}

// KV storage policies are specialized in sparse_region_attention_fp8.cu for FP8.
template<bool Fp8KV>
using RegionV4 = std::conditional_t<Fp8KV, uint32_t, sparse_attention_detail::mmac::Half4>;
template<bool Fp8KV>
using RegionK8 = std::conditional_t<Fp8KV, sparse_attention_detail::mmac::Words2, sparse_attention_detail::mmac::Vec8>;

template<bool Fp8KV>
__device__ __forceinline__ RegionV4<Fp8KV> region_load_v4(const void *base, int64_t offset);
template<bool Fp8KV>
__device__ __forceinline__ RegionK8<Fp8KV> region_load_k8(const void *base, int64_t offset);
template<bool Fp8KV>
__device__ __forceinline__ sparse_attention_detail::mmac::Vec8 region_shuffle_k8(RegionK8<Fp8KV> value, int source);
template<bool Fp8KV>
__device__ __forceinline__ sparse_attention_detail::mmac::Half4 region_transpose_v4(RegionV4<Fp8KV> value, int g, int r);

// The launchers select FP8 options for each architecture and workload.
enum : int {
    kFp8Perm = 1,             // E4M3FN widened words need one v_or_b32_sdwa per pair
    kFp8CvtP = 2,             // gfx938 v_cvt_pk_bf16_f32 for P (RNE; NaN payload differs)
    kFp8NoTransposeP = 4,     // permute V token order to the C layout instead of moving P
    kFp8InLaneV = 32,         // lane loads 4 tokens x 12 dims; MMAC d column n is dim 12n+d
    kFp8PairV = 128,          // InLaneV pairs converted tokens directly; no byte perm
    kFp8PrefetchMeta = 256,   // FastRegion8 loads the next tile's region words one tile ahead
    kFp8Offset32 = 512,       // InLaneV: SGPR group base plus u24 lane offsets (launcher-checked)
    kFp8FullTileScore = 4096, // R8/G16: a full live ballot needs no score mask
    kFp8EarlyV = 8192,        // issue independent V loads before QK for long prefill
    kFp8PackedRegular = 1 << 20,
    kFp8AdaptiveDirect = 1 << 21,
    kFp8MmacWindow = 1 << 22,
    kFp8PairedPv = 1 << 23,       // Pair two packed 16-token PV tiles at unit V scale.
    kFp8UniformRegions = 32768,   // gfx938 R8/G16: a wave reads two shared region descriptors
    kFp8PermuteNativeV = 1 << 17, // transpose four raw E4M3 bytes per native PV operand
    kFp8NativeMmac = 16384,       // gfx938: one E4M3FN operand per Q/P element
};
constexpr int kFp8Opt = kFp8Perm | kFp8CvtP | kFp8NoTransposeP | kFp8InLaneV | kFp8PairV |
                        kFp8PrefetchMeta | kFp8Offset32 | kFp8FullTileScore;
// gfx936 keeps software E4M3FN widening and uses the validated V layout and
// checked lane offsets; gfx938 and gfx92a use the native conversion options.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
constexpr int kFp8ArchOpt = kFp8NoTransposeP | kFp8InLaneV | kFp8Offset32;
#elif defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx938__) && !defined(__gfx92a__)
constexpr int kFp8ArchOpt = 0;
#else
constexpr int kFp8ArchOpt = ~0;
#endif
// BF16 K/V decode options. kFp8InLaneV, kFp8NoTransposeP, kFp8CvtP,
// kFp8PrefetchMeta, kFp8Offset32 are shared with FP8 and mean the same thing;
// kBf16EarlyV is independent of the FP8 prefill policy. Validated on gfx938.
enum : int { kBf16EarlyV = 2048 };
constexpr int kBf16Opt = kFp8CvtP | kFp8NoTransposeP | kFp8InLaneV | kFp8PrefetchMeta | kFp8Offset32 | kBf16EarlyV;
// gfx936 benefits from layout/address changes, but not the extra EarlyV
// register lifetime. Other unmeasured devices retain the V6 BF16 path.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx936__)
constexpr int kBf16ArchOpt = kFp8NoTransposeP | kFp8InLaneV | kFp8PrefetchMeta | kFp8Offset32;
#elif defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx938__) && !defined(__gfx92a__)
constexpr int kBf16ArchOpt = 0;
#else
constexpr int kBf16ArchOpt = ~0;
#endif

template<int Opt>
__device__ sparse_attention_detail::mmac::Vec8 region_fp8_key(sparse_attention_detail::mmac::Words2 value, int source);
template<bool Fp8KV, int Opt>
__device__ __forceinline__ sparse_attention_detail::mmac::Vec8 region_key(RegionK8<Fp8KV> value, int source) {
    if constexpr (Fp8KV && Opt != 0) return region_fp8_key<Opt>(value, source);
    else return region_shuffle_k8<Fp8KV>(value, source);
}
template<int Opt>
__device__ __forceinline__ sparse_attention_detail::mmac::Half4 region_prob(
    sparse_attention_detail::mmac::Float4 prob, int g) {
    using namespace sparse_attention_detail::mmac;
    if constexpr (!(Opt & kFp8NoTransposeP)) prob = transpose_p(prob, g);
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx938__) || defined(__gfx92a__))
    if constexpr ((Opt & kFp8CvtP) != 0) {
        using F2 = float __attribute__((ext_vector_type(2)));
        using B2 = __bf16 __attribute__((ext_vector_type(2)));
        const B2 lo = __builtin_convertvector(F2{prob[0], prob[1]}, B2);
        const B2 hi = __builtin_convertvector(F2{prob[2], prob[3]}, B2);
        const Words2 words = {__builtin_bit_cast(uint32_t, lo), __builtin_bit_cast(uint32_t, hi)};
        Half4 result;
        __builtin_memcpy(&result, &words, sizeof(result));
        return result;
    }
#endif
    return bf16_prob(prob);
}

template<>
__device__ __forceinline__ RegionV4<false> region_load_v4<false>(const void *base, int64_t offset) {
    return *reinterpret_cast<const sparse_attention_detail::mmac::Half4*>(
        static_cast<const at::BFloat16*>(base) + offset);
}
template<>
__device__ __forceinline__ RegionK8<false> region_load_k8<false>(const void *base, int64_t offset) {
    return sparse_attention_detail::mmac::load8(static_cast<const at::BFloat16*>(base) + offset);
}
template<>
__device__ __forceinline__ sparse_attention_detail::mmac::Vec8 region_shuffle_k8<false>(RegionK8<false> value, int source) {
    return sparse_attention_detail::mmac::shuffle8(value, source);
}
template<>
__device__ __forceinline__ sparse_attention_detail::mmac::Half4 region_transpose_v4<false>(
    RegionV4<false> value, int g, int r) {
    return sparse_attention_detail::mmac::transpose_v_dpp(value, g, r);
}

// ---- Family arguments and internal cross-TU declarations ----
// Strides are in elements; metadata rows are group-major: group * rows + row.
struct RegionArgs {
    const at::BFloat16 *q;
    const void *k, *v;
    const void *packed;
    const int32_t *counts, *seqlens;
    at::BFloat16 *out;
    float *lse;
    // FP32 normalized partial output and log2 LSE; allocated only for parts > 1.
    float *workspace, *partial_lse_log2;
    int64_t rows, heads, num_kv_heads, kv_capacity_tokens, max_region_slots;
    int64_t qs0, qs1, ks0, ks1, vs0, vs1, ps0;
    int region, num_internal_splits, heads_per_group;
    float qk_scale_log2; // softmax_scale * k_scale * log2(e).
    float v_scale;
};

struct RegionWindowArgs : RegionArgs {
    const int *bounds;
    const uint8_t *packed_k, *packed_v;
    int regions;
    const int *row_offsets;
};

// Internal cross-translation-unit launchers; not Python/public APIs.
void launch_prefill_bf16(RegionArgs a, dim3 grid, hipStream_t stream, int parts, int dim);
void launch_decode_bf16(RegionArgs a, dim3 grid, hipStream_t stream, int parts, int dim);

// Prefill: int32 [valid:8 | physical:24]; decode: int64 [physical:32 | logical_start:32].
struct RegionMeta { int64_t physical; int valid; };
template<bool Decode, int StaticRegion = 0>
__device__ __forceinline__ RegionMeta load_region(RegionArgs a, int64_t row, int64_t slot, int64_t kv_len) {
    const int region = StaticRegion ? StaticRegion : a.region;
    if constexpr (Decode) {
        const uint64_t meta=static_cast<const uint64_t*>(a.packed)[row*a.ps0+slot];
        return {int64_t(meta>>32),int(min(int64_t(region),max(int64_t{0},kv_len-int64_t(meta&0xffffffffULL))))};
    } else {
        const int32_t meta=static_cast<const int32_t*>(a.packed)[row*a.ps0+slot];
        return {meta&0xffffff,meta>=0 ? meta>>24 : 0};
    }
}
// PrefetchMeta splits load_region: the raw word is loaded a tile early and
// decoded with the same layout. load_region stays whole because routing it
// through decode_region changes the codegen of every other kernel.
template<bool Decode>
using RegionWord = std::conditional_t<Decode, uint64_t, int32_t>;
template<bool Decode>
__device__ __forceinline__ RegionWord<Decode> load_region_word(const RegionArgs &a, int64_t row, int64_t slot) {
    return static_cast<const RegionWord<Decode>*>(a.packed)[row*a.ps0+slot];
}
template<bool Decode, int StaticRegion = 0>
__device__ __forceinline__ RegionMeta decode_region(const RegionArgs &a, RegionWord<Decode> meta, int64_t kv_len) {
    const int region = StaticRegion ? StaticRegion : a.region;
    if constexpr (Decode)
        return {int64_t(meta>>32),int(min(int64_t(region),max(int64_t{0},kv_len-int64_t(meta&0xffffffffULL))))};
    else
        return {meta&0xffffff,meta>=0 ? meta>>24 : 0};
}

// ---- Host split policies: shape/device metadata only ----
inline int region_default_parts(int64_t programs, int64_t slots, int64_t region,
    int device_cus) {
    int parts = 1;
    const int64_t target = int64_t(device_cus) * kTargetWavesPerCu;
    const int64_t tiles=(slots * region + 15) / 16;
    int64_t useful = std::min<int64_t>(128, std::max<int64_t>(1, tiles / 4));
    // Prefer four tiles per part. For small base grids, allow finer
    // parts until at least eight waves/CU can be exposed; this depends
    // on device resources and work size, not benchmark case IDs.
    if (useful * programs < int64_t(device_cus) * 8)
        useful=std::min<int64_t>(128,std::max<int64_t>(1,tiles/2));
    while (parts * programs < target && parts * 2 <= useful) parts *= 2;
    return parts;
}

// Decode retains the existing occupancy heuristic for private parts.
inline int region_decode_parts(int64_t programs, int64_t slots, int64_t region, int cus) {
    const int baseline = region_default_parts(programs, slots, region, cus);
    return programs >= cus ? std::min(baseline, 8) : baseline;
}

// ---- Shared host contract, workspace ownership and launch orchestration ----
template<bool Fp8KV, class Launch, class Plan>
std::vector<at::Tensor> run_region_attention(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
    const at::Tensor &packed, const at::Tensor &counts,
    const c10::optional<at::Tensor> &seqlens, int64_t groups, int64_t region,
    c10::optional<double> scale, double k_scale, double v_scale,
    Launch launch, Plan plan) {
    using namespace sparse_attention_detail;
    TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.size(1) > 0, "query must be [rows, heads, dim] on the accelerator");
    check_device(k, q, "key_cache"); check_device(v, q, "value_cache");
    TORCH_CHECK(q.scalar_type() == at::kBFloat16, "region sparse attention requires BF16 Q");
    constexpr auto cache_dtype = Fp8KV ? at::ScalarType::Float8_e4m3fn : at::kBFloat16;
    TORCH_CHECK(k.scalar_type() == cache_dtype && v.scalar_type() == cache_dtype,
                Fp8KV ? "FP8 attention requires E4M3FN K/V" : "BF16 attention requires BF16 K/V");
    TORCH_CHECK(groups > 0 && q.size(1) % groups == 0 && q.size(1) / groups <= 16,
                "heads_per_group must be in [1,16]");
    TORCH_CHECK(k.dim() == 3 && k.sizes() == v.sizes() && k.size(1) == groups && k.size(2) == q.size(2),
                "K/V must have matching [tokens, num_kv_groups, head_dim] shapes");
    TORCH_CHECK(q.size(2) == 192,
                "fa_sparse_attention_prefill/decode require head_dim == 192; got ", q.size(2));
    TORCH_CHECK(region > 0 && region <= 127, "region_size must be in [1,127]");
    check_device(packed, q, "packed_regions"); check_i32(counts, q, "region_counts");
    TORCH_CHECK(packed.scalar_type() == (seqlens.has_value() ? at::kLong : at::kInt), "wrong packed_regions dtype");
    TORCH_CHECK(packed.dim() == 2 && packed.size(0) == groups * q.size(0), "packed_regions has wrong row count");
    TORCH_CHECK(counts.dim() == 1 && counts.numel() == packed.size(0) && counts.is_contiguous(),
                "region_counts must be contiguous [groups * rows]");
    TORCH_CHECK(q.stride(2) == 1 && k.stride(2) == 1 && v.stride(2) == 1 && packed.stride(1) == 1,
                "head dimensions and packed columns must be contiguous");
    TORCH_CHECK(is_pointer_aligned_8(q) && is_pointer_aligned_8(k) && is_pointer_aligned_8(v) && q.stride(0) % 8 == 0 && q.stride(1) % 8 == 0
                && k.stride(0) % 8 == 0 && k.stride(1) % 8 == 0 && v.stride(0) % 8 == 0 && v.stride(1) % 8 == 0,
                "Q/K/V rows must be aligned for 16-byte loads");
    if (seqlens.has_value()) {
        check_i32(*seqlens, q, "kv_seqlens");
        TORCH_CHECK(seqlens->dim() == 1 && seqlens->numel() == q.size(0) && seqlens->is_contiguous(),
                    "kv_seqlens must be contiguous [rows]");
    }

    const double softmax_scale = scale.value_or(1.0 / std::sqrt(double(q.size(2))));

    TORCH_CHECK(std::isfinite(softmax_scale), "softmax_scale must be finite");
    TORCH_CHECK(std::isfinite(k_scale) && k_scale > 0 && std::isfinite(v_scale) && v_scale > 0,
                "k_scale and v_scale must be finite and positive");
    TORCH_CHECK(k.scalar_type() == at::ScalarType::Float8_e4m3fn ||
                (k_scale == 1.0 && v_scale == 1.0),
                "BF16 K/V require unit k_scale and v_scale");

    at::hip::HIPGuardMasqueradingAsCUDA guard{static_cast<char>(q.get_device())};
    auto out = at::empty({q.size(0), q.size(1), q.size(2)}, q.options());
    auto lse = at::empty({q.size(0), q.size(1)}, q.options().dtype(at::kFloat));

    if (q.size(0) > 0) {
        int parts = 1;
        const int64_t programs = q.size(0) * groups;
        const int64_t slots = packed.size(1);
        bool vector_merge = false;
        // Static shape/device properties only: no host reads of device metadata.
        if (slots * region >= 64) {
            hipDeviceProp_t properties;
            C10_HIP_CHECK(hipGetDeviceProperties(&properties, q.get_device()));
            parts = plan(programs, slots, region, properties.multiProcessorCount);
            if constexpr (Fp8KV) {
                if (seqlens.has_value() && parts >= 16 && region == 8 && q.size(1) / groups == 16 &&
                    std::strncmp(properties.gcnArchName, "gfx938", 6) == 0) {
                    vector_merge = region_native_fp8_enabled();
                }
            }
        }
        at::Tensor workspace, workspace_lse;
        if (parts > 1) {
            workspace = at::empty({parts, q.size(0), q.size(1), q.size(2)}, q.options().dtype(at::kFloat));
            workspace_lse = at::empty({parts, q.size(0), q.size(1)}, q.options().dtype(at::kFloat));
        }
        RegionArgs a{q.data_ptr<at::BFloat16>(), k.data_ptr(), v.data_ptr(),
            packed.data_ptr(), counts.data_ptr<int32_t>(), seqlens.has_value() ? seqlens->data_ptr<int32_t>() : nullptr,
            out.data_ptr<at::BFloat16>(), lse.data_ptr<float>(),
            parts > 1 ? workspace.data_ptr<float>() : nullptr,
            parts > 1 ? workspace_lse.data_ptr<float>() : nullptr,
            q.size(0), q.size(1), groups, k.size(0), packed.size(1),
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1), packed.stride(0),
            int(region), parts, int(q.size(1) / groups),
            float(softmax_scale * k_scale * kLog2E), float(v_scale)};
        const auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
        TORCH_CHECK(groups <= 65535 && parts <= 65535, "group/part grid exceeds device limits");
        const dim3 grid(checked_grid_extent(q.size(0)), static_cast<unsigned int>(groups),
                        static_cast<unsigned int>(parts));
        launch(a, grid, stream, parts, int(q.size(2)));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        if (parts > 1) {
            sparse_region_detail::merge_internal_states(
                workspace, workspace_lse, out, lse, q.size(0) * q.size(1),
                q.size(2), parts, stream, vector_merge);
        }
    }
    return {out, lse};
}

// InLaneV: words[3j+k] hold dims 12r+4k..12r+4k+3 of tile token g+4j.
template<bool Masked, class Token>
__device__ void region_fp8_load_lane_values(const RegionArgs &a, const Token (&tokens)[4],
    int64_t group, int r, uint32_t (&words)[12]);
// Operands for MMACs 4K..4K+3 (dims 12r+4K+b); element j is token g+4j.
template<int K, bool Pair>
__device__ void region_fp8_lane_values(const uint32_t (&words)[12],
    sparse_attention_detail::mmac::Half4 (&out)[4]);
// InLaneV rows at base + tokens[j] * stride + 12r with 32-bit offsets.
template<bool Masked, class Token>
__device__ void region_fp8_load_lane_values32(const uint8_t *base, const Token (&tokens)[4],
    uint32_t stride, int r, uint32_t (&words)[12]);

// BF16 InLaneV mirrors the FP8 layout: values[3j+k] holds dims
// 12r+4k..12r+4k+3 of tile token g+4j, 24 contiguous bytes per row.
template<bool Masked, class Token>
__device__ __forceinline__ void region_bf16_load_lane_values(const RegionArgs &a, const Token (&tokens)[4],
    int64_t group, int r, sparse_attention_detail::mmac::Half4 (&values)[12]) {
    using sparse_attention_detail::mmac::Half4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const bool live = !Masked || tokens[j] >= 0;
        const int64_t offset = live ? int64_t(tokens[j]) * a.vs0 + group * a.vs1 + r * 12 : 0;
        Half4 row[3] = {};
        if (live)
            __builtin_memcpy(row, __builtin_assume_aligned(static_cast<const at::BFloat16*>(a.v) + offset, 8), 24);
        values[3 * j] = row[0];
        values[3 * j + 1] = row[1];
        values[3 * j + 2] = row[2];
    }
}
// Offset32 form: u24(token, stride_bytes) + 24r bytes from the SGPR group base.
template<bool Masked, class Token>
__device__ __forceinline__ void region_bf16_load_lane_values32(const uint8_t *base, const Token (&tokens)[4],
    uint32_t stride, int r, sparse_attention_detail::mmac::Half4 (&values)[12]) {
    using sparse_attention_detail::mmac::Half4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const bool live = !Masked || tokens[j] >= 0;
        const uint32_t offset = __umul24(uint32_t(tokens[j]), stride) + uint32_t(r * 24);
        Half4 row[3] = {};
        if (live) __builtin_memcpy(row, __builtin_assume_aligned(base + uint64_t(offset), 8), 24);
        values[3 * j] = row[0];
        values[3 * j + 1] = row[1];
        values[3 * j + 2] = row[2];
    }
}
// Operands for MMACs 4K..4K+3, i.e. dims 12r+4K+b; element j is token g+4j.
// The selectors read the low/high halves of both tokens, so no conversion is
// needed: the operands are the BF16 words already in registers.
template<int K>
__device__ __forceinline__ void region_bf16_lane_values(const sparse_attention_detail::mmac::Half4 (&values)[12],
    sparse_attention_detail::mmac::Half4 (&out)[4]) {
    using sparse_attention_detail::mmac::Words2;
    Words2 w[4], packed[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) __builtin_memcpy(&w[j], &values[3 * j + K], sizeof(Words2));
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int h = b >> 1;
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx938__) || defined(__gfx936__) || defined(__gfx92a__))
        const uint32_t sel = (b & 1) ? 0x07060302u : 0x05040100u;
        packed[b] = {__builtin_amdgcn_perm(w[1][h], w[0][h], sel), __builtin_amdgcn_perm(w[3][h], w[2][h], sel)};
#else
        packed[b] = (b & 1) ? Words2{(w[0][h] >> 16) | (w[1][h] & 0xffff0000u), (w[2][h] >> 16) | (w[3][h] & 0xffff0000u)}
                            : Words2{(w[0][h] & 0xffffu) | (w[1][h] << 16), (w[2][h] & 0xffffu) | (w[3][h] << 16)};
#endif
    }
    __builtin_memcpy(out, packed, sizeof(packed));
}

// BF16 score and V loads for one tile: natural K plus shuffle, or Offset32
// byte offsets; V is always the InLaneV layout.
template<bool Masked, bool EarlyV, bool Offset32, class Token>
__device__ __forceinline__ void region_bf16_tile(const RegionArgs &a,
    const sparse_attention_detail::mmac::Vec8 (&query)[6], Token natural_token,
    const Token (&lane_tokens)[4], int64_t group, int lane, int r, int g, const void *k_base,
    const uint8_t *v_group, sparse_attention_detail::mmac::Float4 &score,
    sparse_attention_detail::mmac::Half4 (&values)[12]) {
    using namespace sparse_attention_detail::mmac;
    constexpr int D = 192;
    const bool live = !Masked || natural_token >= 0;
    const Vec8 zero = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    // Offset32: bytes from the SGPR group base; otherwise elements from a.k.
    const int64_t kb = Offset32
        ? int64_t(__umul24(uint32_t(natural_token), uint32_t(a.ks0 * 2)) + uint32_t((lane % 4) * 16))
        : live ? int64_t(natural_token) * a.ks0 + group * a.ks1 + (lane % 4) * 8 : 0;
    auto load_k = [&](int i) -> Vec8 {
        if (!live) return zero;
        if constexpr (Offset32)
            return load8(reinterpret_cast<const at::BFloat16*>(static_cast<const uint8_t*>(k_base) + (kb + i * 64)));
        else
            return load8(static_cast<const at::BFloat16*>(a.k) + (kb + i * 32));
    };
    auto load_v = [&]() {
        if constexpr (Offset32) region_bf16_load_lane_values32<Masked>(v_group, lane_tokens, uint32_t(a.vs0 * 2), r, values);
        else region_bf16_load_lane_values<Masked>(a, lane_tokens, group, r, values);
    };
    // EarlyV issues the independent V loads before the K window; the split
    // (Internal) kernels already do this through their own ordering.
    if constexpr (EarlyV) load_v();
    Vec8 window_k[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) window_k[i] = load_k(i);
#pragma unroll
    for (int i = 0; i < D / 32; ++i) {
        const Vec8 natural = window_k[i % 4];
        if (i + 4 < D / 32) window_k[i % 4] = load_k(i + 4);
        const Vec8 key = shuffle8(natural, r * 4 + g);
        region_dot(query[i].x, key.x, score);
        region_dot(query[i].y, key.y, score);
    }
    if constexpr (!EarlyV) load_v();
}

// Native FP8 fragments and conversion for gfx938 and gfx92a.
using RegionFp8Fragment = __attribute__((vector_size(8))) signed char;
using RegionBf16Bits = __attribute__((vector_size(8))) uint16_t;

__device__ __forceinline__ uint32_t region_pack_e4m3(sparse_attention_detail::mmac::Float4 x) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx938__) || defined(__gfx92a__))
    const uint32_t low = __builtin_hcu_cvt_pk_fp8_f32(x[0], x[1], 0, false);
    return __builtin_hcu_cvt_pk_fp8_f32(x[2], x[3], low, true);
#else
    return 0;
#endif
}

__device__ __forceinline__ uint32_t region_pack_query_fp8(
    sparse_attention_detail::mmac::Half4 operand, float scale) {
    using sparse_attention_detail::mmac::Float4;
    const auto bits = __builtin_bit_cast(RegionBf16Bits, operand);
    return region_pack_e4m3(Float4{
        __uint_as_float(uint32_t(bits[0]) << 16), __uint_as_float(uint32_t(bits[1]) << 16),
        __uint_as_float(uint32_t(bits[2]) << 16), __uint_as_float(uint32_t(bits[3]) << 16)} * scale);
}

__device__ __forceinline__ void region_dot_fp8(
    sparse_attention_detail::mmac::Words2 a, sparse_attention_detail::mmac::Words2 b,
    sparse_attention_detail::mmac::Float4 &acc) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx938__) || defined(__gfx92a__))
    acc = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8(
        __builtin_bit_cast(RegionFp8Fragment, a), __builtin_bit_cast(RegionFp8Fragment, b), acc);
#endif
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx938__)
// Each row holds four FP8 columns for one token. Transpose the bytes into
// four PV operands without widening them or changing the reduction order.
__device__ __forceinline__ void region_dot_native_v4(
    sparse_attention_detail::mmac::Words2 p, uint32_t row0, uint32_t row1,
    uint32_t row2, uint32_t row3, sparse_attention_detail::mmac::Float4 *pv) {
    using sparse_attention_detail::mmac::Words2;
    const uint32_t lo01 = __builtin_amdgcn_perm(row1, row0, 0x05010400u);
    const uint32_t hi01 = __builtin_amdgcn_perm(row1, row0, 0x07030602u);
    const uint32_t lo23 = __builtin_amdgcn_perm(row3, row2, 0x05010400u);
    const uint32_t hi23 = __builtin_amdgcn_perm(row3, row2, 0x07030602u);
    region_dot_fp8(p, Words2{__builtin_amdgcn_perm(lo23, lo01, 0x05040100u), 0}, pv[0]);
    region_dot_fp8(p, Words2{__builtin_amdgcn_perm(lo23, lo01, 0x07060302u), 0}, pv[1]);
    region_dot_fp8(p, Words2{__builtin_amdgcn_perm(hi23, hi01, 0x05040100u), 0}, pv[2]);
    region_dot_fp8(p, Words2{__builtin_amdgcn_perm(hi23, hi01, 0x07060302u), 0}, pv[3]);
}
#endif

template<bool Native, bool Fp8KV, int Opt>
__device__ __forceinline__ void region_accumulate_score(
    const sparse_attention_detail::mmac::Vec8 &query, RegionK8<Fp8KV> raw, int source,
    const sparse_attention_detail::mmac::Words2 &query_fp8,
    sparse_attention_detail::mmac::Float4 &score) {
    if constexpr (Native) {
        const sparse_attention_detail::mmac::Words2 key{
            __shfl(raw[0], source, 64), __shfl(raw[1], source, 64)};
        region_dot_fp8(query_fp8, key, score);
    } else {
        const auto key = region_key<Fp8KV, Opt>(raw, source);
        region_dot(query.x, key.x, score);
        region_dot(query.y, key.y, score);
    }
}

// Keep consecutive 16-token denominator updates in the original accumulation order.
__device__ __forceinline__ float region_window_denominator(sparse_attention_detail::mmac::Float4 p, float alpha,
                                                           float prior) {
#pragma clang fp reassociate(off) contract(off)
    float sum = ((p[0] + p[1]) + p[3]) + p[2];
    sum += __shfl_xor(sum, 16, 64);
    return fmaf(alpha, prior, __shfl_xor(sum, 32, 64)) + sum;
}

// Arrange four quantized probabilities in the same K-lane order as the packed V fragment.
__device__ __forceinline__ uint32_t region_window_probability(uint32_t packed, int lane_group) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx938__)
    const uint32_t peer = __shfl_xor(packed, 32, 64);
    return __builtin_amdgcn_perm(peer, packed, lane_group < 2 ? 0x05040100u : 0x03020706u);
#else
    return 0;
#endif
}

// Internal writes FP32 partials; FastRegion8 specializes R=8 and 16 heads per KV group.
template<bool Decode, bool Internal, bool FastRegion8, bool Fp8KV, int OptIn = 0, typename Args = RegionArgs>
__device__ __forceinline__ void region_attention_tile(Args a) {
    constexpr int Opt = Fp8KV ? (OptIn & kFp8ArchOpt) : (OptIn & kBf16ArchOpt);
    // The BF16 tile only exists in the InLaneV layout; NoTransposeP keeps P in
    // the C layout that this V layout requires.
    constexpr bool Bf16Tile = !Fp8KV && (Opt & kFp8InLaneV) != 0;
    constexpr bool EarlyV = Internal || (Bf16Tile && (Opt & kBf16EarlyV) != 0) ||
                           (Fp8KV && FastRegion8 && (Opt & kFp8EarlyV) != 0);
    static_assert(Fp8KV || ((Opt & kFp8InLaneV) != 0) == ((Opt & kFp8NoTransposeP) != 0),
                  "BF16 NoTransposeP and InLaneV go together");
    constexpr bool InLaneV = (Opt & kFp8InLaneV) != 0;
    static_assert(!Fp8KV || InLaneV || Opt == 0, "FP8 optimized options require in-lane V");
    constexpr bool Native = Fp8KV && (Opt & kFp8NativeMmac) != 0;
    static_assert(!Native || InLaneV, "FP8 PV requires the in-lane V layout");
    constexpr float kProbabilityScale = 256.0f;
    constexpr bool PairV = (Opt & kFp8PairV) != 0;
    constexpr bool UniformMeta = (Opt & kFp8UniformRegions) != 0;
    constexpr bool PrefetchMeta = !UniformMeta && FastRegion8 && (Opt & kFp8PrefetchMeta) != 0;
    constexpr bool Offset32 = FastRegion8 && InLaneV && (Opt & kFp8Offset32) != 0;
    constexpr int D = 192;
    using namespace sparse_attention_detail::mmac;
    const int lane = threadIdx.x, r = lane % 16, g = lane / 16;
    constexpr bool ClusterDecode = Decode && UniformMeta;
    int64_t row = ClusterDecode ? blockIdx.z : blockIdx.x;
    if constexpr ((Opt & kFp8MmacWindow) != 0) {
        constexpr unsigned rows_per_block = 1024;
        const unsigned base = blockIdx.x & ~(rows_per_block - 1);
        row = int64_t(base) + a.row_offsets[int64_t(blockIdx.y) * a.rows + blockIdx.x];
    } else if constexpr ((Opt & kFp8AdaptiveDirect) != 0) {
        constexpr unsigned stride = 4;
        if ((a.rows & (stride - 1)) == 0) {
            const unsigned bins = unsigned(a.rows) / stride;
            row = int64_t(blockIdx.x % stride) * bins + blockIdx.x / stride;
        }
    }
    const int64_t group = ClusterDecode ? blockIdx.x : blockIdx.y;
    constexpr bool AdaptiveDirect = (Opt & kFp8AdaptiveDirect) != 0;
    const int part = Internal ? int(ClusterDecode ? blockIdx.y : blockIdx.z) : 0;
    // Compile-time geometry only; query count, cache length and selected slots
    // remain dynamic. Other supported geometries retain the generic path.
    const int heads = FastRegion8 ? 16 : a.heads_per_group;
    const int region = FastRegion8 ? 8 : a.region;
    using Token = std::conditional_t<FastRegion8, int32_t, int64_t>;
    const int64_t first_head = group * heads;
    const int64_t meta_row = group * a.rows + row;
    const int64_t end = min(a.max_region_slots, max(int64_t{0}, int64_t(a.counts[meta_row])));
    const int64_t kv_len = Decode ? int64_t(a.seqlens[row]) : 0;
    const Vec8 zero = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    const RegionK8<Fp8KV> zero_key{};
    const RegionV4<Fp8KV> zero_value{};
    Vec8 query[D / 32];
    Float4 pv[D / 16];
#pragma unroll
    for (int i = 0; i < D / 32; ++i)
        query[i] = r < heads ? load8(a.q + row * a.qs0 + (first_head + r) * a.qs1 + i * 32 + g * 8) : zero;
    Words2 query_fp8[D / 32];
    float score_scale = a.qk_scale_log2;
    if constexpr (Native) {
        // Each head uses a power-of-two scale shared by its four lanes.
        uint32_t max_bits = 0;
#pragma unroll
        for (int i = 0; i < D / 32; ++i) {
            const auto x = __builtin_bit_cast(RegionBf16Bits, query[i].x);
            const auto y = __builtin_bit_cast(RegionBf16Bits, query[i].y);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                max_bits = max(max_bits, uint32_t(x[j] & 0x7fff));
                max_bits = max(max_bits, uint32_t(y[j] & 0x7fff));
            }
        }
        max_bits = max(max_bits, __shfl_xor(max_bits, 16, 64));
        max_bits = max(max_bits, __shfl_xor(max_bits, 32, 64));
        const int shift = max_bits == 0 ? 0 : min(120, max(-120, 134 - int(max_bits >> 7)));
        const float query_scale = __uint_as_float(uint32_t(127 + shift) << 23);
        score_scale *= __uint_as_float(uint32_t(127 - shift) << 23);
#pragma unroll
        for (int i = 0; i < D / 32; ++i)
            query_fp8[i] = {region_pack_query_fp8(query[i].x, query_scale),
                            region_pack_query_fp8(query[i].y, query_scale)};
    }
#pragma unroll
    for (int d = 0; d < D / 16; ++d) pv[d] = {0, 0, 0, 0};
    float maximum = -INFINITY, denominator = 0;

    const int64_t tiles = (end * region + 15) / 16;
    // Internal part counts are powers of two; preserve the exact balanced
    // partition without two variable-width integer divisions per wave.
    const int part_shift = Internal ? __ffs(a.num_internal_splits) - 1 : 0;
    const int64_t first_tile = Internal ? (part * tiles) >> part_shift : 0;
    const int64_t last_tile = Internal ? ((part + 1) * tiles) >> part_shift : tiles;
    // Offset32: byte offsets from the SGPR group bases. The launchers check
    // tokens and the byte strides < 2^24 and tokens * stride_bytes + row_bytes <= 2^32.
    const void *k_base = a.k;
    const uint8_t *v_group = nullptr;
    if constexpr (Offset32) {
        constexpr int element_bytes = Fp8KV ? 1 : 2;
        k_base = static_cast<const uint8_t*>(a.k) + group * a.ks1 * element_bytes;
        v_group = static_cast<const uint8_t*>(a.v) + group * a.vs1 * element_bytes;
    }
    constexpr bool Regular = (Opt & kFp8PackedRegular) != 0;
    const void *full_k_base = k_base;
    const uint8_t *full_v_group = v_group;
    uint32_t full_ks = uint32_t(a.ks0), full_vs = uint32_t(a.vs0);
    int full_origin = 0;
    if constexpr (Regular) {
        static_assert(UniformMeta && Native && Offset32 && !Decode && !Internal);
        const int first=a.bounds[0], last=a.bounds[1];
        if (first>=0 && first<=last && last-first<a.regions) {
            full_origin=first*8;
            full_ks=full_vs=192;
            const int64_t group_offset=group*a.regions*1536;
            full_k_base=a.packed_k+group_offset;
            full_v_group=a.packed_v+group_offset;
        }
    }
    // PrefetchMeta: lanes 0/1 hold the raw region words of the upcoming tile.
    RegionWord<Decode> next_word{};
    if constexpr (PrefetchMeta) {
        const int64_t slot = ((first_tile * 16) >> 3) + r;
        if (g == 0 && r < 2 && slot < end) next_word = load_region_word<Decode>(a, meta_row, slot);
    }
    int64_t tail_tile = first_tile;
    if constexpr (AdaptiveDirect) {
        static_assert(!Decode && !Internal && FastRegion8 && Native && Offset32 && InLaneV);
        const int first_region = a.bounds[0], last_region = a.bounds[1];
        // The ordered, bounded route consumes K and V in native MMAC fragment order.
        // The four KV groups share two equal scratch allocations. Each region stores K then V.
        const int groups_per_buffer = 2;
        const auto *window = group < groups_per_buffer ? a.packed_k : a.packed_v;
        const auto packed_group_k = window + (group % groups_per_buffer) * a.regions * 3072;
        const auto packed_group_v = packed_group_k + 1536;
        const int64_t paired_slots = end & ~int64_t{1};
        const int64_t capacity_regions = a.kv_capacity_tokens / 8;
        for (int64_t chunk_slot = 0; chunk_slot < paired_slots; chunk_slot += 64) {
            const int64_t member = chunk_slot + lane;
            int word = -1;
            if (member < paired_slots) word = load_region_word<false>(a, meta_row, member);
            // Word validity and the last physical token of an entire R8 must both be proved.
            constexpr bool use_packed = (Opt & kFp8MmacWindow) != 0;
            const unsigned id = unsigned(word) & 0x00ffffffu;
            const bool invalid =
                member < paired_slots &&
                ((word >> 24) < 8 ||
                 (use_packed ? int(id) < first_region || int(id) > last_region : id >= capacity_regions));
            const uint64_t invalid_slots = __ballot(invalid);
            const int complete_slots = invalid_slots ? __builtin_ctzll(invalid_slots)
                                                     : int(min(int64_t{64}, paired_slots - chunk_slot));
            const int tile_count = complete_slots >> 1;

            int t = 0;
            if constexpr (use_packed && (Opt & kFp8PairedPv) != 0) {
                // Pair two QK tiles and preserve the FP8 probability scale of each 16-token tile.
                for (; t + 1 < tile_count; t += 2) {
                    Float4 scores[2] = {};
                    uint32_t k_off[2], v_off[2];
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx938__)
                        const int w0 = __builtin_amdgcn_readlane(word, (t + u) * 2);
                        const int w1 = __builtin_amdgcn_readlane(word, (t + u) * 2 + 1);
#else
                        const int w0 = __shfl(word, (t + u) * 2, 64), w1 = __shfl(word, (t + u) * 2 + 1, 64);
#endif
                        const uint32_t x0 = uint32_t((w0 & 0x00ffffff) - first_region) * 3072;
                        const uint32_t x1 = uint32_t((w1 & 0x00ffffff) - first_region) * 3072;
                        k_off[u] = (r < 8 ? x0 : x1) + g * 128 + (r & 7) * 16;
                        v_off[u] = (g < 2 ? x0 : x1) + (lane & 31) * 16;
                    }
#pragma unroll
                    for (int j = 0; j < 3; ++j) {
#pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            uint32_t key[4];
                            __builtin_memcpy(
                                key, __builtin_assume_aligned(packed_group_k + k_off[u] + 512 * j, 16), 16);
                            region_dot_fp8(query_fp8[2 * j], Words2{key[0], key[1]}, scores[u]);
                            region_dot_fp8(query_fp8[2 * j + 1], Words2{key[2], key[3]}, scores[u]);
                        }
                    }
                    float running_max[2], shift[2], alpha[2];
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        scores[u] *= score_scale;
                        const auto &s = scores[u];
                        float m = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3]));
                        m = fmaxf(m, __shfl_xor(m, 16, 64));
                        m = fmaxf(m, __shfl_xor(m, 32, 64));
                        const float old = u == 0 ? maximum : running_max[0];
                        m = fmaxf(m, old);
                        running_max[u] = m;
                        shift[u] = m == -INFINITY ? 0.f : m;
                        alpha[u] = m == -INFINITY ? 1.f : region_exp2(old - shift[u]);
                    }
                    if (__ballot(!(running_max[1] < INFINITY)))
                        break;
                    // A higher second maximum requires rescaling the first 16-token PV before adding the second.
                    const bool rescale_between = __ballot(alpha[1] != 1.0f || running_max[0] != running_max[1]);
                    Words2 p32;

#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        Float4 prob;
#pragma unroll
                        for (int e = 0; e < 4; ++e)
                            prob[e] = region_exp2(scores[u][e] - shift[u]);
                        denominator = region_window_denominator(prob, alpha[u], denominator);
                        const uint32_t p = region_pack_e4m3(prob * kProbabilityScale);
                        p32[u] = region_window_probability(p, g);
                    }
                    maximum = running_max[1];
                    if (__ballot(alpha[0] != 1.0f)) {
#pragma unroll
                        for (int n = 0; n < 12; ++n)
                            pv[n] *= alpha[0];
                    }
                    // Share the final K32 instruction across both cases, four output columns at a time.
                    const Words2 final_p{rescale_between ? 0u : p32[0], p32[1]};
#pragma unroll
                    for (int j = 0; j < 3; ++j) {
                        uint32_t v0[4], v1[4];
                        __builtin_memcpy(v0, __builtin_assume_aligned(packed_group_v + v_off[0] + j * 512, 16),
                                         16);
                        __builtin_memcpy(v1, __builtin_assume_aligned(packed_group_v + v_off[1] + j * 512, 16),
                                         16);
                        if (rescale_between) {
#pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                region_dot_fp8(Words2{p32[0], 0}, Words2{v0[n], 0}, pv[4 * j + n]);
                                pv[4 * j + n] *= alpha[1];
                            }
                        }
#pragma unroll
                        for (int n = 0; n < 4; ++n)
                            region_dot_fp8(final_p, Words2{v0[n], v1[n]}, pv[4 * j + n]);
                    }
                }
            }
            for (; t < tile_count; ++t) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx938__)
                const int word0 = __builtin_amdgcn_readlane(word, t * 2);
                const int word1 = __builtin_amdgcn_readlane(word, t * 2 + 1);
#else
                const int word0 = __shfl(word, t * 2, 64);
                const int word1 = __shfl(word, t * 2 + 1, 64);
#endif
                const int first = (word0 & 0x00ffffff) << 3;
                const int second = (word1 & 0x00ffffff) << 3;
                const Token natural_token = (lane < 32 ? first : second) + ((lane >> 2) & 7);
                const Token lane_tokens[4] = {first + g, first + g + 4, second + g, second + g + 4};
                const Token token = (r < 8 ? first : second) + (r & 7);
                RegionV4<Fp8KV> values[D / 16];
                Float4 score = {0, 0, 0, 0};
                if (use_packed) {
                    const uint32_t a0 = uint32_t((first >> 3) - first_region) * 3072;
                    const uint32_t a1 = uint32_t((second >> 3) - first_region) * 3072;
                    if constexpr ((Opt & kFp8PairedPv) != 0) {
                        const uint32_t v_offset = (g < 2 ? a0 : a1) + (lane & 31) * 16;
#pragma unroll
                        for (int j = 0; j < 3; ++j) {
                            __builtin_memcpy(values + j * 4,
                                             __builtin_assume_aligned(packed_group_v + v_offset + j * 512, 16),
                                             16);
                        }
                    } else {
                        __builtin_memcpy(values + 0, __builtin_assume_aligned(packed_group_v + a0 + lane * 16, 16),
                                         16);
                        __builtin_memcpy(values + 4,
                                         __builtin_assume_aligned(packed_group_v + a0 + 1024 + lane * 8, 8), 8);
                        __builtin_memcpy(values + 6, __builtin_assume_aligned(packed_group_v + a1 + lane * 16, 16),
                                         16);
                        __builtin_memcpy(values + 10,
                                         __builtin_assume_aligned(packed_group_v + a1 + 1024 + lane * 8, 8), 8);
                    }
                    const uint32_t kb = uint32_t((token >> 3) - first_region) * 3072 + g * 128 + (r & 7) * 16;
#pragma unroll
                    for (int j = 0; j < 3; ++j) {
                        uint32_t key[4];
                        __builtin_memcpy(key, __builtin_assume_aligned(packed_group_k + kb + j * 512, 16),
                                         16);
                        region_dot_fp8(query_fp8[2 * j], Words2{key[0], key[1]}, score);
                        region_dot_fp8(query_fp8[2 * j + 1], Words2{key[2], key[3]}, score);
                    }
                } else {
                    region_fp8_load_lane_values32<false>(v_group, lane_tokens, uint32_t(a.vs0), r, values);
                    const uint32_t offset = __umul24(uint32_t(natural_token), uint32_t(a.ks0)) +
                                            uint32_t(((lane & 1) << 1) + ((lane & 3) >> 1)) * 16u;
                    uint32_t block[3][4];
#pragma unroll
                    for (int j = 0; j < 3; ++j) {
                        const uint8_t *ptr =
                            static_cast<const uint8_t *>(k_base) + uint64_t(offset + uint32_t(64 * j));
                        __builtin_memcpy(block[j], __builtin_assume_aligned(ptr, 8), 16);
                    }
#pragma unroll
                    for (int j = 0; j < 3; ++j) {
                        Words2 even{}, odd{};
#pragma unroll
                        for (int w = 0; w < 2; ++w) {
                            const uint32_t low = block[j][w], high = block[j][w + 2];
                            const uint32_t share = (lane & 1) ? low : high;
                            const uint32_t peer = __builtin_amdgcn_mov_dpp(share, 0xb1, 0xf, 0xf, false);
                            even[w] = __shfl((lane & 1) ? peer : low, r * 4 + g, 64);
                            odd[w] = __shfl((lane & 1) ? high : peer, r * 4 + g, 64);
                        }
                        region_dot_fp8(query_fp8[j * 2], even, score);
                        region_dot_fp8(query_fp8[j * 2 + 1], odd, score);
                    }
                }
                score *= score_scale;
                float m = fmaxf(fmaxf(score[0], score[1]), fmaxf(score[2], score[3]));
                m = fmaxf(m, __shfl_xor(m, 16, 64));
                m = fmaxf(m, __shfl_xor(m, 32, 64));
                m = fmaxf(m, maximum);
                const float shift = m == -INFINITY ? 0.0f : m;
                const float alpha = m == -INFINITY ? 1.0f : region_exp2(maximum - shift);
                Float4 prob;
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    prob[e] = region_exp2(score[e] - shift);
                float sum = (prob[0] + prob[1]) + (prob[2] + prob[3]);
                sum += __shfl_xor(sum, 16, 64);
                sum += __shfl_xor(sum, 32, 64);
                denominator = denominator * alpha + sum;
                maximum = m;
                // Wave-uniform shortcut; only skip an exactly identity rescale.
                if (__ballot(alpha != 1.0f) != 0) {
#pragma unroll
                    for (int d = 0; d < D / 16; ++d)
                        pv[d] *= alpha;
                }
                if constexpr (Native) {
                    // A 16-token tile uses the low four bytes of each K32 fragment.
                    // Keep the fixed P scale in the FP32 accumulator until writeback.
                    const Words2 p{region_pack_e4m3(prob * kProbabilityScale), 0};
                    if (use_packed) {
                        if constexpr ((Opt & kFp8PairedPv) != 0) {
                            const uint32_t ps = region_window_probability(p[0], g);
#pragma unroll
                            for (int n = 0; n < 12; ++n)
                                region_dot_fp8(Words2{ps, 0}, Words2{values[n], 0}, pv[n]);
                        } else {
#pragma unroll
                            for (int n = 0; n < 6; ++n) {
                                const uint32_t lo = values[n], hi = values[6 + n];
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx938__)
                                const uint32_t v0 = __builtin_amdgcn_perm(hi, lo, 0x05040100),
                                               v1 = __builtin_amdgcn_perm(hi, lo, 0x07060302);
#else
                                const uint32_t v0 = (lo & 0xffffu) | (hi << 16),
                                               v1 = (lo >> 16) | (hi & 0xffff0000u);
#endif
                                region_dot_fp8(p, Words2{v0, 0}, pv[2 * n]);
                                region_dot_fp8(p, Words2{v1, 0}, pv[2 * n + 1]);
                            }
                        }
                    } else {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx938__)
#pragma unroll
                        for (int k = 0; k < 3; ++k)
                            region_dot_native_v4(p, values[k], values[3 + k], values[6 + k], values[9 + k],
                                                 &pv[4 * k]);
#endif
                    }
                }
            }
            tail_tile = (chunk_slot >> 1) + tile_count;
            if (invalid_slots) break;
        }
    }
    for (int64_t tile = tail_tile; tile < last_tile; ++tile) {
        const int64_t base = tile * 16;
        Token token = -1;
        if constexpr (UniformMeta) {
            const int64_t slot = tile * 2;
            const auto first = load_region_word<Decode>(a, meta_row, slot);
            const auto second = slot + 1 < end ? load_region_word<Decode>(a, meta_row, slot + 1)
                                               : RegionWord<Decode>(-1);
            const auto word = r < 8 ? first : second;
            const int offset = r & 7;
            if constexpr (Decode) {
                const int64_t address = int64_t(word >> 32) * 8 + offset;
                if (int64_t(uint32_t(word)) + offset < kv_len && address < a.kv_capacity_tokens)
                    token = address;
            } else {
                const int address = ((word & 0xffffff) << 3) + offset;
                if (offset < (word >> 24) && address < a.kv_capacity_tokens) token = address;
            }
        } else if (region == 8) {
            // Two region words per tile; decode once, then broadcast to token lanes.
            RegionMeta meta{0,0};
            const int64_t slot=(base>>3)+r;
            if constexpr (PrefetchMeta) {
                const RegionWord<Decode> word = next_word;
                if (g == 0 && r < 2 && slot + 2 < end) next_word = load_region_word<Decode>(a, meta_row, slot + 2);
                if (g == 0 && r < 2 && slot < end) meta = decode_region<Decode, 8>(a, word, kv_len);
            } else if (g==0 && r<2 && slot<end) {
                meta=load_region<Decode, FastRegion8 ? 8 : 0>(a,meta_row,slot,kv_len);
            }
            const int64_t physical=FastRegion8 ? int64_t(__shfl(uint32_t(meta.physical),r>>3,64))
                                              : __shfl(meta.physical,r>>3,64);
            const int valid=__shfl(meta.valid,r>>3,64);
            const int64_t address=physical*8+(r&7);
            if ((r&7)<valid && address>=0 && address<a.kv_capacity_tokens) token=address;
        } else {
          if (g == 0) {
            const int64_t slot = (base + r) / region;
            const int offset = (base + r) % region;
            if (slot < end) {
                const RegionMeta meta=load_region<Decode>(a,meta_row,slot,kv_len);
                if (offset < meta.valid) {
                    const int64_t address = meta.physical * region + offset;
                    if (address >= 0 && address < a.kv_capacity_tokens) token = address;
                }
            }
          }
          token = __shfl(token, r, 64);
        }
        const uint64_t live_mask=__ballot(token >= 0);
        if (live_mask == 0) continue;
        const Token natural_token = __shfl(token, lane / 4, 64);
        const bool live = natural_token >= 0;
        RegionV4<Fp8KV> values[D / 16];
        Float4 score = {0, 0, 0, 0};
        // InLaneV value rows are tile tokens g+4j, which are also this lane's
        // score columns.
        Token lane_tokens[4];
        if constexpr (InLaneV) {
#pragma unroll
            for (int j = 0; j < 4; ++j) lane_tokens[j] = __shfl(token, g + 4 * j, 64);
        }
        // Offset32 folds the K column into its 32-bit lane offset.
        constexpr int k_column_scale = Offset32 ? 0 : 8;
        // Reuse the empty-tile ballot. Only a fully valid wave takes the
        // unconditional-load path; mixed/tail tiles retain the original masks.
        if constexpr (Bf16Tile) {
            if (live_mask == ~uint64_t{0})
                region_bf16_tile<false, EarlyV, Offset32>(a, query, natural_token, lane_tokens, group, lane, r, g,
                    k_base, v_group, score, values);
            else
                region_bf16_tile<true, EarlyV, Offset32>(a, query, natural_token, lane_tokens, group, lane, r, g,
                    k_base, v_group, score, values);
        } else if (live_mask == ~uint64_t{0}) {
            Token rebased_tokens[4]{};
            if constexpr (Offset32) {
#pragma unroll
                for (int j=0;j<4;++j) rebased_tokens[j]=lane_tokens[j]-full_origin;
            }
            const int64_t kb = Offset32 ? int64_t(__umul24(uint32_t(natural_token - full_origin), full_ks) + uint32_t((lane % 4) * 8))
                                        : natural_token * a.ks0 + group * a.ks1;
            const int64_t vb = natural_token * a.vs0 + group * a.vs1;
            if constexpr (EarlyV) {
                if constexpr (Offset32) {
                    region_fp8_load_lane_values32<false>(full_v_group, rebased_tokens, full_vs, r, values);
                } else if constexpr (InLaneV) {
                    region_fp8_load_lane_values<false>(a, lane_tokens, group, r, values);
                } else {
#pragma unroll
                for (int d = 0; d < D / 16; ++d)
                    values[d] = region_load_v4<Fp8KV>(a.v, vb + d * 16 + (lane % 4) * 4);
                }
            }
            if constexpr ((Opt & kFp8PermuteNativeV) != 0 && Offset32 && !Decode) {
                const uint32_t offset = __umul24(uint32_t(natural_token - full_origin), full_ks) + uint32_t(((lane & 1) << 1) + ((lane & 3) >> 1)) * 16u;
                uint32_t block[3][4];
#pragma unroll
                for (int j = 0; j < 3; ++j) {
                    const uint8_t *ptr = static_cast<const uint8_t *>(full_k_base) + uint64_t(offset + uint32_t(64 * j));
                    __builtin_memcpy(block[j], __builtin_assume_aligned(ptr, 8), 16);
                }
#pragma unroll
                for (int j = 0; j < 3; ++j) {
                    Words2 even{}, odd{};
#pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        const uint32_t low = block[j][w], high = block[j][w + 2];
                        const uint32_t share = (lane & 1) ? low : high;
                        const uint32_t peer = __builtin_amdgcn_mov_dpp(share, 0xb1, 0xf, 0xf, false);
                        even[w] = __shfl((lane & 1) ? peer : low, r * 4 + g, 64);
                        odd[w] = __shfl((lane & 1) ? high : peer, r * 4 + g, 64);
                    }
                    region_dot_fp8(query_fp8[j * 2], even, score);
                    region_dot_fp8(query_fp8[j * 2 + 1], odd, score);
                }
            } else {
            RegionK8<Fp8KV> window_k[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                // Compile-time bound, folded away for the fixed head_dim=192.
                if (i < D / 32)
                    window_k[i] = region_load_k8<Fp8KV>(k_base, kb + i * 32 + (lane % 4) * k_column_scale);
                else
                    window_k[i] = zero_key;
            }
#pragma unroll
            for (int i = 0; i < D / 32; ++i) {
                const auto natural = window_k[i % 4];
                if (i + 4 < D / 32)
                    window_k[i % 4] = region_load_k8<Fp8KV>(k_base, kb + (i + 4) * 32 + (lane % 4) * k_column_scale);
                region_accumulate_score<Native, Fp8KV, Opt>(query[i], natural, r * 4 + g, query_fp8[i], score);
            }
            }
            if constexpr (!EarlyV) {
                if constexpr (Offset32) {
                    region_fp8_load_lane_values32<false>(full_v_group, rebased_tokens, full_vs, r, values);
                } else if constexpr (InLaneV) {
                    region_fp8_load_lane_values<false>(a, lane_tokens, group, r, values);
                } else {
#pragma unroll
                for (int d = 0; d < D / 16; ++d)
                    values[d] = region_load_v4<Fp8KV>(a.v, vb + d * 16 + (lane % 4) * 4);
                }
            }
        } else {
        // Offset32 loads stay under live, so dead lanes need no zero offset.
        const int64_t kb = Offset32 ? int64_t(__umul24(uint32_t(natural_token), uint32_t(a.ks0)) + uint32_t((lane % 4) * 8))
                         : live ? natural_token * a.ks0 + group * a.ks1 : 0;
        const int64_t vb = live ? natural_token * a.vs0 + group * a.vs1 : 0;
        if constexpr (EarlyV) {
            if constexpr (Offset32) {
                region_fp8_load_lane_values32<true>(v_group, lane_tokens, uint32_t(a.vs0), r, values);
            } else if constexpr (InLaneV) {
                region_fp8_load_lane_values<true>(a, lane_tokens, group, r, values);
            } else {
#pragma unroll
        for (int d = 0; d < D / 16; ++d)
            values[d] = live ? region_load_v4<Fp8KV>(a.v, vb + d * 16 + (lane % 4) * 4) : zero_value;
            }
        }
        RegionK8<Fp8KV> window_k[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            window_k[i] = live && i < D / 32 ? region_load_k8<Fp8KV>(k_base, kb + i * 32 + (lane % 4) * k_column_scale) : zero_key;
#pragma unroll
        for (int i = 0; i < D / 32; ++i) {
            const auto natural = window_k[i % 4];
            if (i + 4 < D / 32)
                window_k[i % 4] = live ? region_load_k8<Fp8KV>(k_base, kb + (i + 4) * 32 + (lane % 4) * k_column_scale) : zero_key;
            region_accumulate_score<Native, Fp8KV, Opt>(query[i], natural, r * 4 + g, query_fp8[i], score);
        }
        // The launch policy selects early V loads only on validated paths.
        if constexpr (!EarlyV) {
            if constexpr (Offset32) {
                region_fp8_load_lane_values32<true>(v_group, lane_tokens, uint32_t(a.vs0), r, values);
            } else if constexpr (InLaneV) {
                region_fp8_load_lane_values<true>(a, lane_tokens, group, r, values);
            } else {
#pragma unroll
            for (int d = 0; d < D / 16; ++d)
                values[d] = live ? region_load_v4<Fp8KV>(a.v, vb + d * 16 + (lane % 4) * 4) : zero_value;
            }
        }
        }
        if constexpr (Fp8KV && FastRegion8 && (Opt & kFp8FullTileScore) != 0) {
            if (live_mask == ~uint64_t{0}) score *= score_scale;
            else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const Token score_token = InLaneV ? lane_tokens[e] : __shfl(token, g + e * 4, 64);
                    score[e] = score_token >= 0 ? score[e] * score_scale : -INFINITY;
                }
            }
        } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                // Masked head lanes still own token IDs and participate in shuffles.
                const Token score_token = InLaneV ? lane_tokens[e] : __shfl(token, g + e * 4, 64);
                score[e] = r < heads && score_token >= 0 ? score[e] * score_scale : -INFINITY;
            }
        }
        float m = fmaxf(fmaxf(score[0], score[1]), fmaxf(score[2], score[3]));
        m = fmaxf(m, __shfl_xor(m, 16, 64));
        m = fmaxf(m, __shfl_xor(m, 32, 64));
        m = fmaxf(m, maximum);
        const float shift = m == -INFINITY ? 0.0f : m;
        const float alpha = m == -INFINITY ? 1.0f : region_exp2(maximum - shift);
        Float4 prob;
#pragma unroll
        for (int e = 0; e < 4; ++e) prob[e] = region_exp2(score[e] - shift);
        float sum = (prob[0] + prob[1]) + (prob[2] + prob[3]);
        sum += __shfl_xor(sum, 16, 64);
        sum += __shfl_xor(sum, 32, 64);
        denominator = denominator * alpha + sum;
        maximum = m;
        // Wave-uniform shortcut; only skip an exactly identity rescale.
        if (__ballot(alpha != 1.0f) != 0) {
#pragma unroll
            for (int d = 0; d < D / 16; ++d) pv[d] *= alpha;
        }
        if constexpr (Native) {
            // A 16-token tile uses the low four bytes of each K32 fragment.
            // Keep the fixed P scale in the FP32 accumulator until writeback.
            const Words2 p{region_pack_e4m3(prob * kProbabilityScale), 0};
#pragma unroll
            for (int k = 0; k < 3; ++k) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx938__)
                if constexpr ((Opt & kFp8PermuteNativeV) != 0) {
                    region_dot_native_v4(p, values[k], values[3 + k], values[6 + k],
                                         values[9 + k], &pv[4 * k]);
                    continue;
                }
#endif
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int s = 8 * b;
                    const uint32_t word = ((values[k] >> s) & 0xffu) |
                        (((values[3 + k] >> s) & 0xffu) << 8) |
                        (((values[6 + k] >> s) & 0xffu) << 16) |
                        (((values[9 + k] >> s) & 0xffu) << 24);
                    region_dot_fp8(p, Words2{word, 0}, pv[4 * k + b]);
                }
            }
        } else if constexpr (InLaneV) {
            const Half4 p = region_prob<Opt>(prob, g);
            Half4 v[3][4];
            if constexpr (Fp8KV) {
                region_fp8_lane_values<0, PairV>(values, v[0]);
                region_fp8_lane_values<1, PairV>(values, v[1]);
                region_fp8_lane_values<2, PairV>(values, v[2]);
            } else {
                region_bf16_lane_values<0>(values, v[0]);
                region_bf16_lane_values<1>(values, v[1]);
                region_bf16_lane_values<2>(values, v[2]);
            }
#pragma unroll
            for (int k = 0; k < 3; ++k)
#pragma unroll
                for (int b = 0; b < 4; ++b) region_dot(p, v[k][b], pv[4 * k + b]);
        } else {
            const Half4 p = region_prob<Opt>(prob, g);
#pragma unroll
            for (int d = 0; d < D / 16; ++d) {
                region_dot(p, region_transpose_v4<Fp8KV>(values[d], g, r), pv[d]);
            }
        }
    }
    const int64_t output_row = row * a.heads + first_head + r;
    const int64_t state_row = (int64_t(part) * a.rows * a.heads) + output_row;
    const float inverse = denominator > 0 ? 1.0f / denominator : 0.0f;
    if constexpr (InLaneV) {
        // pv[4c+b][e] is dim 12(g+4e)+4c+b: 12 contiguous dims per e.
        const float factor = Fp8KV ? inverse * (a.v_scale / (Native ? kProbabilityScale : 1.0f)) : inverse;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const Float4 value = Float4{pv[4 * c][e], pv[4 * c + 1][e], pv[4 * c + 2][e], pv[4 * c + 3][e]} * factor;
                const int column = 12 * (g + 4 * e) + 4 * c;
                if (r < heads) {
                    if constexpr (Internal)
                        *reinterpret_cast<Float4*>(a.workspace + state_row * D + column) = value;
                    else
                        *reinterpret_cast<Half4*>(a.out + output_row * D + column) = bf16_prob(value);
                }
            }
        }
    } else {
#pragma unroll
    for (int d = 0; d < D / 16; ++d) {
        // MMAC accumulators use col=g+4e. Repack to four adjacent columns
        // per lane, then issue one vector store instead of four scatter stores.
        const Float4 value = transpose_p(pv[d], g) *
            (Fp8KV ? inverse * a.v_scale : inverse);
        if (r < heads) {
            if constexpr (Internal)
                *reinterpret_cast<Float4*>(a.workspace + state_row * D + d * 16 + g * 4) = value;
            else
                *reinterpret_cast<Half4*>(a.out + output_row * D + d * 16 + g * 4) = bf16_prob(value);
        }
    }
    }
    if (r < heads && g == 0) {
        const float log2_lse = denominator > 0 ? maximum + log2f(denominator) : -INFINITY;
        if constexpr (Internal) a.partial_lse_log2[state_row] = log2_lse;
        else a.lse[output_row] = log2_lse * kLn2;
    }
}

// ---- Internal kernel launch selection ----
template<bool Decode, bool Internal, bool FastRegion8, bool Fp8KV, int OptIn = 0, typename Args = RegionArgs>
__global__ __launch_bounds__(64) void sparse_region_attention_kernel(Args a) {
    if constexpr ((OptIn & kFp8AdaptiveDirect) != 0) {
        const int route = a.bounds[3];
        if (route == 2) {
            region_attention_tile<Decode, Internal, FastRegion8, Fp8KV, OptIn | kFp8MmacWindow>(a);
            return;
        }
        if (route == 0) {
            region_attention_tile<Decode, Internal, FastRegion8, Fp8KV,
                                  (OptIn & ~kFp8AdaptiveDirect) | kFp8PackedRegular>(a);
            return;
        }
    }
    region_attention_tile<Decode, Internal, FastRegion8, Fp8KV, OptIn>(a);
}

template<bool Decode, bool Fp8KV, int Opt = 0>
void launch_region_kernel(RegionArgs a, dim3 grid, hipStream_t stream, int parts, int dim) {
    TORCH_CHECK(dim == 192, "sparse region attention requires head_dim == 192");
    if (a.region == 8 && a.heads_per_group == 16 && a.kv_capacity_tokens <= INT32_MAX) {
        if (parts > 1) {
            sparse_region_attention_kernel<Decode, true, true, Fp8KV, Opt><<<grid, 64, 0, stream>>>(a);
        } else {
            sparse_region_attention_kernel<Decode, false, true, Fp8KV, Opt><<<grid, 64, 0, stream>>>(a);
        }
    } else {
        // Offset32 and these scheduling options apply only to R8/G16.
        constexpr int GenericOpt = Opt & ~(kFp8Offset32 | kFp8PrefetchMeta |
                                           kFp8FullTileScore | kFp8EarlyV);
        if (parts > 1) {
            sparse_region_attention_kernel<Decode, true, false, Fp8KV, GenericOpt><<<grid, 64, 0, stream>>>(a);
        } else {
            sparse_region_attention_kernel<Decode, false, false, Fp8KV, GenericOpt><<<grid, 64, 0, stream>>>(a);
        }
    }
}
} // namespace sparse_region_detail
