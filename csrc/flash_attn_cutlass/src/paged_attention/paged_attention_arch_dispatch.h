// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_ARCH_DISPATCH_H
#define PAGED_ATTENTION_ARCH_DISPATCH_H

// Single entry point for the per-arch native implementations.
//
// Each launch_direct decides for itself whether it can take the given
// parameters (layout, dtype, head size, rows per KV head, scaling, pointer and
// stride alignment, partition budget). When it cannot it returns false and the
// caller falls back to the generic custom path.
//
// Support code for the arch kernels lives in paged_attention_common.h. The
// device parameter ABI is Paged_attention_kernel_params in
// paged_attention_structs.h, converted from the unified entry's
// Paged_attention_params by to_arch_params().

#include "paged_attention_structs.h"
#include "paged_attention_macros.h"

#include "gfx92a/paged_attention_kernel.h"
#include "gfx936/paged_attention_bshd_b16.h"
#include "gfx936/paged_attention_bshd_e5.h"
#include "gfx936/paged_attention_kernel.h"
#include "gfx938/paged_attention_bhsd_launch.h"
#include "gfx938/paged_attention_bshd_fp8.h"

#include <type_traits>

template <typename scalar_t,
          typename query_t,
          typename cache_t,
          bool is_e4m3,
          int HEAD_SIZE,
          int HEAD_SIZE_V,
          int LAYOUT>
inline bool arch_launch_direct(Paged_attention_params &params, cudaStream_t stream)
{
    // The native paths only cover verified type combinations: BF16/FP16 output,
    // Q in the same type as the output, and KV either the same 16-bit width or
    // 8-bit FP8. The unified entry also allows Q to pass through as FP8
    // (query_t == uint8_t); no arch path implements that, so reject it here.
    constexpr bool TYPES_SUPPORTED =
        (std::is_same<scalar_t, uint16_t>::value || std::is_same<scalar_t, _Float16>::value) &&
        std::is_same<query_t, scalar_t>::value &&
        (std::is_same<cache_t, scalar_t>::value || std::is_same<cache_t, uint8_t>::value) &&
        (!is_e4m3 || std::is_same<cache_t, uint8_t>::value);

    if constexpr (!TYPES_SUPPORTED)
    {
        return false;
    }
    else
    {
        constexpr int KV_DTYPE = std::is_same<cache_t, uint8_t>::value
            ? (is_e4m3 ? PA_DTYPE_E4M3 : PA_DTYPE_E5M2)
            : (std::is_same<cache_t, uint16_t>::value ? PA_DTYPE_BF16 : PA_DTYPE_FP16);

        const Paged_attention_kernel_params p = to_arch_params(params);
        // REUSEKV_SWITCH takes a lambda, so a return inside it only leaves the
        // lambda. Carry the result out through a flag.
        bool handled = false;

        REUSEKV_SWITCH(params.reuse_kv, [&] {
            // Kernels carrying arch-specific instructions must stay invisible
            // to the device passes of other archs. The host pass needs all of
            // them visible in order to instantiate.
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx92a__)
            if (!handled && params.use_gfx92a &&
                pa_gfx92a::launch_direct<scalar_t, cache_t, HEAD_SIZE, HEAD_SIZE_V, REUSE_KV_TIMES, LAYOUT, KV_DTYPE>(
                    p, params.num_cus, stream))
            {
                handled = true;
            }
#endif
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
            // BHSD first, then the two BSHD variants; each declines the
            // combinations it does not cover.
            if (!handled && params.use_gfx936 &&
                (pa_gfx936::bhsd::launch_direct<scalar_t, cache_t, is_e4m3, HEAD_SIZE, HEAD_SIZE_V, REUSE_KV_TIMES,
                                                LAYOUT>(p, params.num_cus, stream) ||
                 pa_gfx936::bshd::b16::launch_direct<scalar_t, cache_t, HEAD_SIZE, HEAD_SIZE_V, LAYOUT>(
                     p, params.num_cus, params.workspace_partitions, stream) ||
                 pa_gfx936::bshd::e5::launch_direct<scalar_t, cache_t, is_e4m3, HEAD_SIZE, HEAD_SIZE_V, REUSE_KV_TIMES,
                                                    LAYOUT>(p, params.num_cus, params.workspace_partitions, stream)))
            {
                handled = true;
            }
#endif
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx938__)
            // Native E4M3. BHSD and BSHD have separate implementations; each
            // declines what it does not cover.
            if (!handled && params.use_gfx938 &&
                (pa_gfx938::bhsd::launch_direct<scalar_t, cache_t, is_e4m3, HEAD_SIZE, HEAD_SIZE_V, REUSE_KV_TIMES,
                                                LAYOUT>(p, params.num_cus, params.workspace_partitions, stream) ||
                 pa_gfx938::bshd::launch_direct<scalar_t, cache_t, is_e4m3, HEAD_SIZE, HEAD_SIZE_V, REUSE_KV_TIMES,
                                                LAYOUT>(p, params.num_cus, params.workspace_partitions, stream)))
            {
                handled = true;
            }
#endif
        });

        return handled;
    }
}

#endif // PAGED_ATTENTION_ARCH_DISPATCH_H
