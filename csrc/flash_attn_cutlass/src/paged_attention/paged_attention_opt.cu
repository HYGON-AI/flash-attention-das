// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include "paged_attention.h"
#include "paged_attention_macros.h"
#include "paged_attention_structs.h"
#include "paged_attention_common.h"
#include "paged_attention_funcs_declare.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

namespace
{
template <bool E4M3, int HeadSizeQK, int HeadSizeV, int Layout>
void launch_opt_fp8(Paged_attention_params &params, cudaStream_t stream)
{
    if (params.query_dtype == params.cache_dtype)
        paged_attention_launcher<uint16_t, uint8_t, uint8_t, E4M3, HeadSizeQK, HeadSizeV, Layout>(params, stream);
    else
        paged_attention_launcher<uint16_t, uint16_t, uint8_t, E4M3, HeadSizeQK, HeadSizeV, Layout>(params, stream);
}

template <int HeadSizeQK, int HeadSizeV, int Layout>
void launch_opt_cache(Paged_attention_params &params, cudaStream_t stream)
{
    switch (params.cache_dtype)
    {
    case at::kHalf:
        TORCH_CHECK(params.out_dtype == at::kHalf, "FP16 PA KV cache requires FP16 output");
        paged_attention_launcher<_Float16, _Float16, _Float16, false, HeadSizeQK, HeadSizeV, Layout>(params, stream);
        break;
    case at::kBFloat16:
        TORCH_CHECK(params.out_dtype == at::kBFloat16, "BF16 PA KV cache requires BF16 output");
        paged_attention_launcher<uint16_t, uint16_t, uint16_t, false, HeadSizeQK, HeadSizeV, Layout>(params, stream);
        break;
    case at::kFloat8_e5m2:
        launch_opt_fp8<false, HeadSizeQK, HeadSizeV, Layout>(params, stream);
        break;
    case at::kFloat8_e4m3fn:
        launch_opt_fp8<true, HeadSizeQK, HeadSizeV, Layout>(params, stream);
        break;
    default:
        TORCH_CHECK(false, "Unsupported opt PA KV dtype");
    }
}

template <int HeadSizeQK, int Layout> void launch_opt_value_dim(Paged_attention_params &params, cudaStream_t stream)
{
    switch (params.head_dim_v)
    {
    case 128:
        launch_opt_cache<HeadSizeQK, 128, Layout>(params, stream);
        break;
    case 256:
        launch_opt_cache<HeadSizeQK, 256, Layout>(params, stream);
        break;
    default:
        TORCH_CHECK(false, "Opt PA V head dimension must be 128 or 256");
    }
}

template <int Layout> void launch_opt_qk_dim(Paged_attention_params &params, cudaStream_t stream)
{
    switch (params.head_dim_qk)
    {
    case 128:
        launch_opt_value_dim<128, Layout>(params, stream);
        break;
    case 256:
        launch_opt_value_dim<256, Layout>(params, stream);
        break;
    default:
        TORCH_CHECK(false, "Opt PA QK head dimension must be 128 or 256");
    }
}
} // namespace

void run_paged_attention(Paged_attention_params &params, cudaStream_t stream)
{
    TORCH_CHECK(params.alibi_slopes_ptr == nullptr && params.s_aux_ptr == nullptr,
                "run_paged_attention does not support ALiBi or attention sinks");
    if (params.print_param)
    {
        std::printf("Opt PA: out=%s, query=%s, KV=%s, QK=%d, V=%d, layout=%d, mtp=%d\n",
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
    case PA_LAYOUT_CUSTOM:
        launch_opt_qk_dim<PA_LAYOUT_CUSTOM>(params, stream);
        break;
    case PA_LAYOUT_BHSD:
        launch_opt_qk_dim<PA_LAYOUT_BHSD>(params, stream);
        break;
    case PA_LAYOUT_BSHD:
        launch_opt_qk_dim<PA_LAYOUT_BSHD>(params, stream);
        break;
    default:
        TORCH_CHECK(false, "Unsupported opt PA layout");
    }
}
