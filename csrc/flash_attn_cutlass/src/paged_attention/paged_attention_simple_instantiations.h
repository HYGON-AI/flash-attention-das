// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "paged_attention_simple_launch_template.h"

// The including CU defines kSimpleLayout and kSimpleHeadSize.
// Only instantiate hdim_qk == hdim_v combinations selected in paged_attention_simple.cu.

// BF16.
template void paged_attention_simple_launcher<kSimpleLayout, uint16_t, uint16_t, uint16_t, false, false,
                                              kSimpleHeadSize, kSimpleHeadSize>(
    const Paged_attention_params &, cudaStream_t);

// Decoded E4M3 KV with BF16 output.
template void paged_attention_simple_launcher<kSimpleLayout, uint16_t, uint16_t, uint8_t, false, true,
                                              kSimpleHeadSize, kSimpleHeadSize>(
    const Paged_attention_params &, cudaStream_t);

// Native E4M3 KV with BF16 query.
template void paged_attention_simple_launcher<kSimpleLayout, uint16_t, uint16_t, uint8_t, true, true,
                                              kSimpleHeadSize, kSimpleHeadSize>(
    const Paged_attention_params &, cudaStream_t);

// Native E4M3 query/KV with BF16 output.
template void paged_attention_simple_launcher<kSimpleLayout, uint16_t, uint8_t, uint8_t, true, true,
                                              kSimpleHeadSize, kSimpleHeadSize>(
    const Paged_attention_params &, cudaStream_t);

// E5M2 KV with BF16 output.
template void paged_attention_simple_launcher<kSimpleLayout, uint16_t, uint16_t, uint8_t, false, false,
                                              kSimpleHeadSize, kSimpleHeadSize>(
    const Paged_attention_params &, cudaStream_t);

// FP16.
template void paged_attention_simple_launcher<kSimpleLayout, _Float16, _Float16, _Float16, false, false,
                                              kSimpleHeadSize, kSimpleHeadSize>(
    const Paged_attention_params &, cudaStream_t);
