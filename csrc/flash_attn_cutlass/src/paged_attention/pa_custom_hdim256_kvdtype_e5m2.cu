// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include "paged_attention_opt_launch_template.h"

template void paged_attention_launcher<uint16_t, uint16_t, uint8_t, false, 256, 128, PA_LAYOUT_CUSTOM>(
    Paged_attention_params &, cudaStream_t);
template void paged_attention_launcher<uint16_t, uint16_t, uint8_t, false, 256, 256, PA_LAYOUT_CUSTOM>(
    Paged_attention_params &, cudaStream_t);
template void paged_attention_launcher<uint16_t, uint8_t, uint8_t, false, 256, 128, PA_LAYOUT_CUSTOM>(
    Paged_attention_params &, cudaStream_t);
template void paged_attention_launcher<uint16_t, uint8_t, uint8_t, false, 256, 256, PA_LAYOUT_CUSTOM>(
    Paged_attention_params &, cudaStream_t);
