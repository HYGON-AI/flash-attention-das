// SPDX-License-Identifier: Apache-2.0
// Adapted from the framework's QSA/DMTP HIP kernels.
#pragma once

#include "sparse_attention.h"

namespace qsa_kv {

inline bool is_e5m2(const at::Tensor& t) {
    return t.scalar_type() == at::kFloat8_e5m2 || t.scalar_type() == at::kByte;
}

// Cache views are [page, token, head, channel]. K/V may share storage
// and have different page, token and head strides.
inline void check_cache(const at::Tensor& ref, const at::Tensor& k,
                        const at::Tensor& v, bool allow_bf16 = false) {
    TORCH_CHECK(ref.is_cuda() && k.device() == ref.device() && v.device() == ref.device(),
                "Q/K/V must be on the same GPU");
    TORCH_CHECK(k.dim() == 4 && v.sizes() == k.sizes() && k.size(1) > 0 && k.size(2) > 0 &&
                k.size(3) == 256 && k.stride(3) == 1 && v.stride(3) == 1,
                "expected K/V views [pages, page_size, heads, 256] with contiguous channels");
    TORCH_CHECK(k.scalar_type() == v.scalar_type() &&
                (is_e5m2(k) || (allow_bf16 && k.scalar_type() == at::kBFloat16)),
                "unsupported KV cache dtype");
}

struct __align__(8) bf16x4 {
    uint16_t v[4];
};

__device__ __forceinline__ float bf16_bits_to_float(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t float_to_bf16_bits_rne(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

// IEEE-754 bit-exact FP32 -> FP8 E5M2 (saturating finite max=57344.0, RNE)
__device__ __forceinline__ uint8_t float_to_fp8_e5m2_rne(float f) {
    uint32_t u = __float_as_uint(f);
    uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    uint32_t abs_u = u & 0x7FFFFFFFu;
    // ULP(128.0f) = 2^-16, the E5M2 subnormal step. The low byte of
    // this rounded FP32 sum gives the subnormal code, including carry to 4.
    const uint32_t sub = __float_as_uint(128.0f + __uint_as_float(abs_u));
    const uint32_t clamped = abs_u < 0x47600000u ? abs_u : 0x47600000u;
    const uint32_t lsb = (clamped >> 21) & 1u;
    const uint32_t normal = ((clamped + 0xFFFFFu + lsb) >> 21) - (112u << 2);
    return sign | static_cast<uint8_t>(abs_u < 0x38800000u ? sub : normal);
}

// Host scalars and device tensors follow the same FP32 reciprocal convention.
__host__ __device__ __forceinline__ float inv_scale(float scale) {
    return 1.0f / scale;
}

struct PageStrides {
    int64_t page, token, head;

    __device__ __forceinline__ int64_t offset(int64_t p, int64_t t, int h) const {
        return p * page + t * token + h * head;
    }
};

inline PageStrides strides(const at::Tensor& cache) {
    return {cache.stride(0), cache.stride(1), cache.stride(2)};
}

__device__ __forceinline__ uint32_t pack_e5m2x4(bf16x4 x, float inv) {
    uint32_t packed = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto byte = float_to_fp8_e5m2_rne(bf16_bits_to_float(x.v[i]) * inv);
        packed |= uint32_t(byte) << (8 * i);
    }
    return packed;
}

}  // namespace qsa_kv
