// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "sparse_attention.h"
#include <vector>

namespace qsa_paged_detail {

// Scoring and selection use the same boundary, in compressed K columns.
constexpr int kLongPrefillColumns = 8192;

// A 16-column MMAC subtile can span at most two pages of this size.
inline bool runtime_score_page(int64_t size) {
    return size >= 16 && size <= INT32_MAX;
}

// Validate the full batch before the selector narrows tensors into row chunks.
double validate_score_inputs(
    const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& page_table,
    const at::Tensor& token_to_req, const at::Tensor& query_positions,
    const at::Tensor& sequence_lengths, int64_t compress_ratio, c10::optional<double> score_scale);

std::vector<at::Tensor> score_validated(
    const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& page_table,
    const at::Tensor& token_to_req, const at::Tensor& query_positions,
    const at::Tensor& sequence_lengths, int64_t compress_ratio, int64_t columns, double divisor, bool default_scale,
    int selector_topk = 0);

}  // namespace qsa_paged_detail
