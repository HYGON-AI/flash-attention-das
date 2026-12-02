// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include "paged_attention_macros.h"
#include "paged_attention_funcs_declare.h"

#include <cstdio>

namespace
{
template <int Layout, typename Out, typename Query, typename Cache, bool NativeFp8, bool E4M3, int HeadSizeQK>
void launch_value_dim(const Paged_attention_params &params, cudaStream_t stream)
{
    switch (params.head_dim_v)
    {
    case 64:
        paged_attention_simple_launcher<Layout, Out, Query, Cache, NativeFp8, E4M3, HeadSizeQK, 64>(params, stream);
        break;
    case 128:
        paged_attention_simple_launcher<Layout, Out, Query, Cache, NativeFp8, E4M3, HeadSizeQK, 128>(params, stream);
        break;
    case 192:
        paged_attention_simple_launcher<Layout, Out, Query, Cache, NativeFp8, E4M3, HeadSizeQK, 192>(params, stream);
        break;
    case 256:
        paged_attention_simple_launcher<Layout, Out, Query, Cache, NativeFp8, E4M3, HeadSizeQK, 256>(params, stream);
        break;
    default: TORCH_CHECK(false, "Unsupported simple PA V head dimension");
    }
}

template <int Layout, int HeadSizeQK>
void launch_simple_fp8(const Paged_attention_params &params, cudaStream_t stream)
{
    if (params.cache_dtype == at::kFloat8_e5m2)
        launch_value_dim<Layout, uint16_t, uint16_t, uint8_t, false, false, HeadSizeQK>(params, stream);
    else if (!params.native_fp8)
        launch_value_dim<Layout, uint16_t, uint16_t, uint8_t, false, true, HeadSizeQK>(params, stream);
    else if (params.query_dtype == at::kFloat8_e4m3fn)
        launch_value_dim<Layout, uint16_t, uint8_t, uint8_t, true, true, HeadSizeQK>(params, stream);
    else
        launch_value_dim<Layout, uint16_t, uint16_t, uint8_t, true, true, HeadSizeQK>(params, stream);
}

template <int Layout, int HeadSizeQK>
void launch_simple_cache(const Paged_attention_params &params, cudaStream_t stream)
{
    switch (params.cache_dtype)
    {
    case at::kHalf:
        launch_value_dim<Layout, _Float16, _Float16, _Float16, false, false, HeadSizeQK>(params, stream);
        break;
    case at::kBFloat16:
        launch_value_dim<Layout, uint16_t, uint16_t, uint16_t, false, false, HeadSizeQK>(params, stream);
        break;
    case at::kFloat8_e5m2:
    case at::kFloat8_e4m3fn:
        launch_simple_fp8<Layout, HeadSizeQK>(params, stream);
        break;
    default:
        TORCH_CHECK(false, "Unsupported simple PA KV dtype");
    }
}

template <int Layout>
void launch_simple_qk_dim(const Paged_attention_params &params, cudaStream_t stream)
{
    switch (params.head_dim_qk)
    {
    case 64: launch_simple_cache<Layout, 64>(params, stream); break;
    case 128: launch_simple_cache<Layout, 128>(params, stream); break;
    case 192: launch_simple_cache<Layout, 192>(params, stream); break;
    case 256: launch_simple_cache<Layout, 256>(params, stream); break;
    default: TORCH_CHECK(false, "Unsupported simple PA QK head dimension");
    }
}
} // namespace

void run_paged_attention_simple(const Paged_attention_params &params, cudaStream_t stream)
{
    const int reuse = params.reuse_kv;
    TORCH_CHECK(reuse == 4 || reuse == 8 || reuse == 16 || reuse == 24 ||
                    reuse == 32 || reuse == 48 || reuse == 64,
                "Invalid simple PA reuse bucket");

    if (params.print_param)
    {
        std::printf("Simple PA: out=%s, query=%s, KV=%s, QK=%d, V=%d, layout=%d, mtp=%d\n",
                    c10::toString(params.out_dtype),
                    c10::toString(params.query_dtype),
                    c10::toString(params.cache_dtype),
                    params.head_dim_qk,
                    params.head_dim_v,
                    params.layout,
                    params.mtp);
    }
    switch (params.layout)
    {
    case PA_LAYOUT_CUSTOM: launch_simple_qk_dim<PA_LAYOUT_CUSTOM>(params, stream); break;
    case PA_LAYOUT_BHSD: launch_simple_qk_dim<PA_LAYOUT_BHSD>(params, stream); break;
    case PA_LAYOUT_BSHD: launch_simple_qk_dim<PA_LAYOUT_BSHD>(params, stream); break;
    default: TORCH_CHECK(false, "Unsupported simple PA layout");
    }
}
