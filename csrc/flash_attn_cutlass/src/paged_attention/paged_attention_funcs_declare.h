// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_FUNCS_DECLARE_H
#define PAGED_ATTENTION_FUNCS_DECLARE_H

#include "paged_attention_structs.h"

void run_paged_attention(Paged_attention_params &params, cudaStream_t stream);
void run_paged_attention_simple(const Paged_attention_params &params, cudaStream_t stream);

template <typename scalar_t,
          typename query_t,
          typename cache_t,
          bool is_e4m3,
          int HEAD_SIZE,
          int HEAD_SIZE_V,
          int LAYOUT>
void paged_attention_launcher(Paged_attention_params &params, cudaStream_t stream);

template <int Layout, typename Out, typename Query, typename Cache, bool NativeFp8, bool E4M3,
          int HeadSizeQK, int HeadSizeV>
void paged_attention_simple_launcher(const Paged_attention_params &params, cudaStream_t stream);

#endif //  PAGED_ATTENTION_FUNCS_DECLARE_H