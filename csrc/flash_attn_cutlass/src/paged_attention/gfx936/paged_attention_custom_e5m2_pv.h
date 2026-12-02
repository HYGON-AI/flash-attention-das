// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_GFX936_CUSTOM_E5M2_PV_H
#define PAGED_ATTENTION_GFX936_CUSTOM_E5M2_PV_H

#include "../paged_attention_common.h"

namespace pa_gfx936::custom
{
// Transpose one bit of a 4x4 matrix distributed over the four 16-lane groups.
// A group keeps two fragments and exchanges two with the group at distance STRIDE.
template <int STRIDE, typename Fragment>
__device__ __forceinline__ void transpose_probability_pairs(Fragment (&probs)[4], int lane)
{
    const bool high = (lane & (16 * STRIDE)) != 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        if ((i & STRIDE) == 0)
        {
            const Fragment lo = probs[i];
            const Fragment hi = probs[i + STRIDE];
            using words_t = __attribute__((__vector_size__(sizeof(Fragment)))) uint32_t;
            auto words = __builtin_bit_cast(words_t, high ? lo : hi);
#pragma unroll
            for (int w = 0; w < sizeof(Fragment) / sizeof(uint32_t); ++w)
                words[w] = __builtin_amdgcn_ds_bpermute((lane ^ (16 * STRIDE)) * sizeof(uint32_t), words[w]);
            const Fragment peer = __builtin_bit_cast(Fragment, words);
            probs[i] = high ? peer : lo;
            probs[i + STRIDE] = high ? hi : peer;
        }
    }
}

template <typename T, int Mloop, int HEAD_SIZE_V>
__device__ __forceinline__ void pv_e5m2(const uint8_t *v, float4_t scores[Mloop][4],
                                        float4_t out[Mloop][HEAD_SIZE_V / 16], int page, int length)
{
    using fragment_t = __attribute__((__vector_size__(4 * sizeof(T)))) T;
    using packed_t = __attribute__((__vector_size__(16))) uint32_t;
    constexpr bool is_half = std::is_same<T, _Float16>::value;
    const int lane = threadIdx.x % WARP_SIZE;
    const int column = lane % 16;
    const int group = lane / 16;

    // Keep independent V loads in flight while the wave consumes the oldest tile.
    constexpr int tiles = HEAD_SIZE_V / 16;
    constexpr int stages = tiles < 4 ? tiles : 4;
    packed_t staged[stages];
    auto fetch = [&](int tile, packed_t &dst) {
        const auto *addr = v + (16 * tile + column) * 64 + group * 16;
        inline_global_load_dwordx4_no_wait(dst, reinterpret_cast<const uint64_t *>(addr));
    };
#pragma unroll
    for (int t = 0; t < stages; ++t)
        fetch(t, staged[t]);

    fragment_t probs[Mloop][4];
    uint32_t valid_bytes[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        const int count = length - page * 64 - group * 16 - j * 4;
        valid_bytes[j] = count >= 4 ? ~0u : (1u << (8 * MAX_T(count, 0))) - 1u;
        for (int m = 0; m < Mloop; ++m)
        {
            for (int i = 0; i < 4; ++i)
            {
                T probability;
                from_float(probability, scores[m][i][j]);
                probs[m][j][i] = probability;
            }
        }
    }

    // Scores arrive with token index 16*j + 4*group + i. Exchange j and group
    // once per page so each lane can read 16 consecutive V tokens for every column.
    for (int m = 0; m < Mloop; ++m)
    {
        transpose_probability_pairs<1>(probs[m], lane);
        transpose_probability_pairs<2>(probs[m], lane);
    }

#pragma unroll
    for (int tile = 0; tile < HEAD_SIZE_V / 16; ++tile)
    {
        inline_wait_vmcnt(MIN_T(stages - 1, tiles - 1 - tile));
        const auto packed = staged[tile % stages];
        if (tile + stages < tiles)
            fetch(tile + stages, staged[tile % stages]);
        for (int j = 0; j < 4; ++j)
        {
            // Padding may contain NaNs. Clear it before expanding E5M2.
            const auto raw = __builtin_bit_cast(uint8x4_t, packed[j] & valid_bytes[j]);
            const auto fragment = decode_e5m2x4_b16<fragment_t, is_half>(__builtin_bit_cast(uint32_t, raw));
            for (int m = 0; m < Mloop; ++m)
                builtin_amdgcn_mmac<fragment_t, is_half>(probs[m][j], fragment, out[m][tile]);
        }
    }
}
} // namespace pa_gfx936::custom

#endif // PAGED_ATTENTION_GFX936_CUSTOM_E5M2_PV_H
