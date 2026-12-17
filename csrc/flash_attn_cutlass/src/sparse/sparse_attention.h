// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Shared foundation for sparse attention families and MQA score.
// Device primitives below; host tensor checks follow. No family headers here.
// Family-specific layouts, split policies and numerical contracts stay in the family.

// ---- Device primitives: vector operations and precision-preserving permutations ----

#include <hip/hip_runtime.h>
#include <cmath>

#include <c10/util/BFloat16.h>

#include <cstdint>

namespace sparse_attention_detail::mmac {

using Half4 = __attribute__((vector_size(8))) _Float16;
using Bf4 = __attribute__((vector_size(8))) short;
using Float4 = __attribute__((vector_size(16))) float;
using Words2 = __attribute__((vector_size(8))) uint32_t;

__device__ __forceinline__ Half4 assemble_inlane_value_operand(
    Half4 a, Half4 b, Half4 c, Half4 d, int component) {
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

struct Vec8 {
    Half4 x;
    Half4 y;
};

template<typename Element>
__device__ __forceinline__ Vec8 load8(const Element *p) {
    return {*reinterpret_cast<const Half4 *>(p),
            *reinterpret_cast<const Half4 *>(p + 4)};
}

__device__ __forceinline__ Vec8 shuffle8(Vec8 value, int lane) {
    Vec8 result;
    auto *dst = reinterpret_cast<uint32_t *>(&result);
    const auto *src = reinterpret_cast<const uint32_t *>(&value);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        dst[i] = __shfl(src[i], lane, 64);
    return result;
}

__device__ __forceinline__ void dot(Half4 a, Half4 b, Float4 &acc) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx938__) || defined(__gfx936__) || defined(__gfx92a__))
    acc = __builtin_hcu_mmac_f32_16x16x16_bf16(
        *reinterpret_cast<const Bf4 *>(&a), *reinterpret_cast<const Bf4 *>(&b), acc);
#endif
}

__device__ __forceinline__ Half4 transpose_v(Half4 value, int g, int r) {
    Words2 input;
    __builtin_memcpy(&input, &value, sizeof(value));
    const int source = g * 16 + (r & 3) * 4 + (r >> 2);
    uint32_t lo = __shfl(input[0], source, 64);
    uint32_t hi = __shfl(input[1], source, 64);
    const unsigned shift = ((r ^ 1) & 1) * 16;
    const uint32_t send = ((lo >> shift) & 0xffffU) | ((hi >> shift) << 16);
    const uint32_t recv = __shfl_xor(send, 1, 64);
    const uint32_t keep = ~(0xffffU << shift);
    lo = (lo & keep) | ((recv & 0xffffU) << shift);
    hi = (hi & keep) | ((recv >> 16) << shift);
    const uint32_t pair = __shfl_xor((r & 2) ? lo : hi, 2, 64);
    const Words2 result = {(r & 2) ? pair : lo, (r & 2) ? hi : pair};
    Half4 output;
    __builtin_memcpy(&output, &result, sizeof(output));
    return output;
}

__device__ __forceinline__ Float4 transpose_p(Float4 p, int g) {
    float a = (g & 1) ? p[0] : p[1];
    float b = (g & 1) ? p[2] : p[3];
    a = __shfl_xor(a, 16, 64);
    b = __shfl_xor(b, 16, 64);
    p[0] = (g & 1) ? a : p[0];
    p[1] = (g & 1) ? p[1] : a;
    p[2] = (g & 1) ? b : p[2];
    p[3] = (g & 1) ? p[3] : b;
    a = (g & 2) ? p[0] : p[2];
    b = (g & 2) ? p[1] : p[3];
    a = __shfl_xor(a, 32, 64);
    b = __shfl_xor(b, 32, 64);
    p[0] = (g & 2) ? a : p[0];
    p[1] = (g & 2) ? b : p[1];
    p[2] = (g & 2) ? p[2] : a;
    p[3] = (g & 2) ? p[3] : b;
    return p;
}

__device__ __forceinline__ Half4 bf16_prob(Float4 values) {
    Half4 result;
    auto *output = reinterpret_cast<c10::BFloat16 *>(&result);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        output[i] = c10::BFloat16(values[i]);
    return result;
}

__device__ __forceinline__ float exp2(float value) {
    return exp2f(value);
}

// The input layout determines the source lane. The in-row DPP exchanges
// and the portable shuffle fallback are common to the forward and backward.
__device__ __forceinline__ Half4 transpose_dpp_from_lane(Half4 value, int source, int r) {
    Words2 input;
    __builtin_memcpy(&input, &value, sizeof(value));
    uint32_t lo = __shfl(input[0], source, 64);
    uint32_t hi = __shfl(input[1], source, 64);
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx938__) || defined(__gfx936__) || defined(__gfx92a__))
    // V_PERM selectors 0..3 read the second operand, 4..7 the first.
    const uint32_t send = __builtin_amdgcn_perm(
        hi, lo, (r & 1) ? 0x05040100u : 0x07060302u);
    const uint32_t recv = __builtin_amdgcn_mov_dpp(send, 0xb1, 15, 15, false);
    lo = __builtin_amdgcn_perm(recv, lo, (r & 1) ? 0x03020504u : 0x05040100u);
    hi = __builtin_amdgcn_perm(recv, hi, (r & 1) ? 0x03020706u : 0x07060100u);
    const uint32_t pair = __builtin_amdgcn_mov_dpp(
        (r & 2) ? lo : hi, 0x4e, 15, 15, false);
#else
    const unsigned shift = ((r ^ 1) & 1) * 16;
    const uint32_t send = ((lo >> shift) & 0xffffU) | ((hi >> shift) << 16);
    const uint32_t recv = __shfl_xor(send, 1, 64);
    const uint32_t keep = ~(0xffffU << shift);
    lo = (lo & keep) | ((recv & 0xffffU) << shift);
    hi = (hi & keep) | ((recv >> 16) << shift);
    const uint32_t pair = __shfl_xor((r & 2) ? lo : hi, 2, 64);
#endif
    const Words2 result = {(r & 2) ? pair : lo, (r & 2) ? hi : pair};
    Half4 output;
    __builtin_memcpy(&output, &result, sizeof(output));
    return output;
}

__device__ __forceinline__ Half4 transpose_v_dpp(Half4 value, int g, int r) {
    return transpose_dpp_from_lane(value, g * 16 + (r & 3) * 4 + (r >> 2), r);
}

// Transpose packed FP8 bytes without changing their encoding.
__device__ __forceinline__ uint32_t transpose_v_fp8_from_lane(uint32_t bits, int source, int r) {
    uint32_t word = __shfl(bits, source, 64);
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx938__) || defined(__gfx936__) || defined(__gfx92a__))
    uint32_t other = __builtin_amdgcn_mov_dpp(word, 0xb1, 15, 15, false);
    word = __builtin_amdgcn_perm(other, word, (r & 1) ? 0x03070105u : 0x06020400u);
    other = __builtin_amdgcn_mov_dpp(word, 0x4e, 15, 15, false);
    return __builtin_amdgcn_perm(other, word, (r & 2) ? 0x03020706u : 0x05040100u);
#else
    uint32_t other = __shfl_xor(word, 1, 64);
    word = (r & 1) ? ((word & 0xff00ff00u) | ((other & 0xff00ff00u) >> 8))
                   : ((word & 0x00ff00ffu) | ((other & 0x00ff00ffu) << 8));
    other = __shfl_xor(word, 2, 64);
    return (r & 2) ? ((word & 0xffff0000u) | (other >> 16))
                   : ((word & 0xffffu) | (other << 16));
#endif
}

__device__ __forceinline__ uint32_t transpose_v_fp8(uint32_t bits, int g, int r) {
    return transpose_v_fp8_from_lane(bits, g * 16 + (r & 3) * 4 + (r >> 2), r);
}

}  // namespace sparse_attention_detail::mmac

// ---- Shared E5M2 QK and PV operands for contiguous and paged GQA ----

namespace sparse_e5_detail {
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

__device__ __forceinline__ sparse_attention_detail::mmac::Vec8 sparse_half_key(
    uint32_t key_lo, uint32_t key_hi, int lane) {
    const uint32_t lo = __shfl(key_lo, lane, 64);
    const uint32_t hi = __shfl(key_hi, lane, 64);
    auto half4 = [](uint32_t bits) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx936__) || defined(__gfx938__) || defined(__gfx92a__))
        const sparse_attention_detail::mmac::Words2 packed = {
            __builtin_amdgcn_perm(bits, 0u, 0x05000400u),
            __builtin_amdgcn_perm(bits, 0u, 0x07000600u)};
#else
        const sparse_attention_detail::mmac::Words2 packed = {
            ((bits & 0xffu) << 8) | ((bits & 0xff00u) << 16),
            ((bits >> 8) & 0xff00u) | (bits & 0xff000000u)};
#endif
        sparse_attention_detail::mmac::Half4 result;
        __builtin_memcpy(&result, &packed, 8);
        return result;
    };
    return {half4(lo), half4(hi)};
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

} // namespace sparse_e5_detail

// ---- Host utilities: device, metadata, alignment and launch-range checks ----

#include <torch/python.h>

#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPException.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace sparse_attention_detail {

struct CacheStrides {
    int64_t block;
    int64_t token;
    int64_t head;
    int64_t dim;
};

inline CacheStrides cache_strides(const at::Tensor &tensor) {
    TORCH_CHECK(tensor.dim() == 4, "cache must be four-dimensional");
    return {tensor.stride(0), tensor.stride(1), tensor.stride(2), tensor.stride(3)};
}

inline void check_device(const at::Tensor &tensor, const at::Tensor &reference,
                         const char *name) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be on the accelerator");
    TORCH_CHECK(tensor.get_device() == reference.get_device(), name, " must be on q's device");
}

inline void check_i32(const at::Tensor &tensor, const at::Tensor &reference,
                      const char *name) {
    check_device(tensor, reference, name);
    TORCH_CHECK(tensor.scalar_type() == at::kInt, name, " must be int32");
}

inline bool is_pointer_aligned_8(const at::Tensor &tensor) {
    return reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 8 == 0;
}

inline unsigned int checked_grid_extent(int64_t programs) {
    TORCH_CHECK(programs > 0 && programs <= std::numeric_limits<unsigned int>::max(),
                "kernel grid is out of range");
    return static_cast<unsigned int>(programs);
}

}  // namespace sparse_attention_detail
