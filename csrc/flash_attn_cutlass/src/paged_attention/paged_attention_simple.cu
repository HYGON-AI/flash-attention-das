// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include "paged_attention_macros.h"
#include "paged_attention_funcs_declare.h"

#include <cstdio>

namespace
{
template <int Layout, int HeadSize>
void launch_simple_fp8(const Paged_attention_params &params, cudaStream_t stream)
{
    if (params.cache_dtype == at::kFloat8_e5m2)
        paged_attention_simple_launcher<Layout, uint16_t, uint16_t, uint8_t, false, false, HeadSize, HeadSize>(
            params, stream);
    else if (!params.native_fp8)
        paged_attention_simple_launcher<Layout, uint16_t, uint16_t, uint8_t, false, true, HeadSize, HeadSize>(
            params, stream);
    else if (params.query_dtype == at::kFloat8_e4m3fn)
        paged_attention_simple_launcher<Layout, uint16_t, uint8_t, uint8_t, true, true, HeadSize, HeadSize>(
            params, stream);
    else
        paged_attention_simple_launcher<Layout, uint16_t, uint16_t, uint8_t, true, true, HeadSize, HeadSize>(
            params, stream);
}

template <int Layout, int HeadSize>
void launch_simple_cache(const Paged_attention_params &params, cudaStream_t stream)
{
    switch (params.cache_dtype)
    {
    case at::kHalf:
        paged_attention_simple_launcher<Layout, _Float16, _Float16, _Float16, false, false, HeadSize, HeadSize>(
            params, stream);
        break;
    case at::kBFloat16:
        paged_attention_simple_launcher<Layout, uint16_t, uint16_t, uint16_t, false, false, HeadSize, HeadSize>(
            params, stream);
        break;
    case at::kFloat8_e5m2:
    case at::kFloat8_e4m3fn:
        launch_simple_fp8<Layout, HeadSize>(params, stream);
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
    TORCH_CHECK(params.head_dim_qk == params.head_dim_v, "Simple PA requires matching QK and V head dimensions");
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
