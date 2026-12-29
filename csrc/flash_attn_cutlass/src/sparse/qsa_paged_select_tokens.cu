// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#include "qsa_paged_score_internal.h"
#include "qsa_paged_topk.h"
#include "qsa_paged_select_decode.h"

#include <algorithm>
#include <limits>
#include <string>
#include <type_traits>

namespace {

constexpr int kExpandThreads = 256;
constexpr int kExpandTile = 2304;

// Use actual address ranges: independent from_blob/DLPack storage wrappers
// can alias the same device memory. The output is contiguous and writable.
bool overlaps_output(const at::Tensor& out, const at::Tensor& input) {
    if (!out.numel() || !input.numel()) return false;
    const auto out_start = reinterpret_cast<uintptr_t>(out.data_ptr());
    const auto in_start = reinterpret_cast<uintptr_t>(input.data_ptr());
    const uintptr_t out_bytes = out.numel() * out.element_size();
    uint64_t span = 1;
    for (int d = 0; d < input.dim(); ++d) {
        span += uint64_t(input.size(d) - 1) * input.stride(d);
    }
    const uint64_t in_bytes = span * input.element_size();
    return out_start >= in_start ? out_start - in_start < in_bytes : in_start - out_start < out_bytes;
}

// Scores at nonexistent pages and scores past the visible prefix are both -inf.
// A row with too few finite keys must still choose only *visible* block IDs.
// This normalization preserves all finite MQA scores, which are nonnegative.
__global__ void protect_visible_blocks(float* logits, const int32_t* counts, int columns) {
    const int64_t row = blockIdx.x;
    const int valid = min(counts[row], columns);
    for (int64_t col = blockIdx.y * blockDim.x + threadIdx.x; col < valid;
         col += int64_t(gridDim.y) * blockDim.x) {
        float& score = logits[row * columns + col];
        if (score == -INFINITY) score = -FLT_MAX;
    }
}

template<int FixedRatio, int FixedBlockTopK, bool Deterministic>
__global__ void expand_blocks(
        const int32_t* blocks, const int32_t* requests, const int64_t* positions,
        const int32_t* lengths, int32_t* output, int num_requests,
        int runtime_ratio, int runtime_block_topk, int columns, bool reader_layout) {
    const int64_t row = blockIdx.x;
    const int ratio = FixedRatio ? FixedRatio : runtime_ratio;
    const int block_topk = FixedBlockTopK ? FixedBlockTopK : runtime_block_topk;
    const int64_t width = int64_t(block_topk) * ratio + ratio - 1;
    const int request = requests[row];
    const int64_t length = request >= 0 && request < num_requests ? max(0, lengths[request]) : 0;
    const int64_t position = positions[row];
    const int remainder = position < 0 ? 0 : int(position % ratio);
    const int64_t causal_length = qsa_paged_topk::causal_length(position, length);
    const int64_t visible = min(causal_length / ratio, int64_t(columns));
    const int64_t prefix = min(visible, int64_t(block_topk)) * ratio;
    const int tail = Deterministic ? int(causal_length % ratio)
        : position < 0 || remainder == ratio - 1 ? 0 : remainder + 1;
    const int64_t tail_start = Deterministic ? causal_length - tail : position < 0 ? 0 : position - remainder;
    const bool descending = Deterministic && !reader_layout;

    for (int64_t tile = int64_t(blockIdx.y) * kExpandTile; tile < width;
         tile += int64_t(gridDim.y) * kExpandTile) {
#pragma unroll
        for (int i = 0; i < kExpandTile; i += kExpandThreads) {
            const int64_t column = tile + i + threadIdx.x;
            if (column >= width) continue;
            int64_t token = -1;
            const int64_t group_column = descending ? column - tail : column;
            if (descending && group_column < 0) {
                token = causal_length - 1 - column;
            } else if (group_column < prefix) {
                const int rank = int(group_column / ratio);
                // Original selector emits ascending block IDs if all blocks fit.
                const int block = visible <= block_topk
                    ? (Deterministic ? int(visible) - 1 - rank : rank) : blocks[row * block_topk + rank];
                const int lane = int(group_column % ratio);
                if (block >= 0 && block < visible) {
                    token = int64_t(block) * ratio + (descending ? ratio - 1 - lane : lane);
                }
            } else if (!descending && column - prefix < tail && tail_start < length) {
                token = tail_start + column - prefix;
            }
            output[row * width + column] = token >= 0 && token < length ? int32_t(token) : -1;
        }
    }
}

}  // namespace

template<bool Deterministic>
at::Tensor select_tokens(
        const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& page_table,
        const at::Tensor& token_to_req, const at::Tensor& query_positions,
        const at::Tensor& sequence_lengths, int64_t token_topk, int64_t compress_ratio,
        c10::optional<int64_t> max_seq_len, c10::optional<at::Tensor> out,
        c10::optional<double> score_scale, int64_t workspace_mib, bool reader_layout = false) {
    using namespace sparse_attention_detail;
    constexpr int64_t kIntMax = std::numeric_limits<int32_t>::max();
    constexpr int64_t kMiB = 1024 * 1024;
    const double divisor = qsa_paged_detail::validate_score_inputs(
        q, k_cache, page_table, token_to_req, query_positions, sequence_lengths, compress_ratio, score_scale);
    TORCH_CHECK(token_topk > 0 && token_topk % compress_ratio == 0,
                "token_topk must be a positive multiple of compress_ratio");
    TORCH_CHECK(compress_ratio <= kIntMax && token_topk <= kIntMax - compress_ratio + 1,
                "selector output width exceeds int32");
    TORCH_CHECK(!max_seq_len || *max_seq_len >= 0, "max_seq_len must be nonnegative");
    TORCH_CHECK(workspace_mib > 0 && workspace_mib <= std::numeric_limits<int64_t>::max() / kMiB,
                "workspace_mib must be a positive representable MiB budget");
    const int64_t rows = q.size(0);
    const int64_t width = token_topk + compress_ratio - 1;
    const int64_t block_topk = token_topk / compress_ratio;
    const bool top512 = block_topk == qsa_paged_topk::kTop;
    const bool ratio4 = compress_ratio == qsa_paged_topk::kRatio;
    TORCH_CHECK(rows <= kIntMax && page_table.size(0) <= kIntMax, "too many rows or requests");
    // seq_lens is int32. Columns beyond this mathematical upper bound are never visible.
    const int64_t max_blocks = std::min(max_seq_len.value_or(kIntMax), kIntMax) / compress_ratio;
    const int64_t columns = k_cache.size(1) && page_table.size(1) > max_blocks / k_cache.size(1)
        ? max_blocks : page_table.size(1) * k_cache.size(1);

    if (out) {
        check_i32(*out, q, "out");
        TORCH_CHECK(out->dim() == 2 && out->size(0) == rows && out->size(1) == width &&
                    out->is_contiguous(), "out must be contiguous [rows, token_topk + compress_ratio - 1]");
        for (const auto* input : {&q, &k_cache, &page_table, &token_to_req, &query_positions, &sequence_lengths}) {
            TORCH_CHECK(!overlaps_output(*out, *input), "out must not overlap selector input storage");
        }
    }

    at::hip::HIPGuardMasqueradingAsCUDA guard{static_cast<char>(q.get_device())};
    auto result = out ? *out : at::empty({rows, width}, q.options().dtype(at::kInt));
    if (!rows) return result;

    auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
    at::Tensor blocks;
    if (columns > block_topk) {
        const int64_t budget = workspace_mib * kMiB;
        const int64_t chunk = std::max<int64_t>(1, budget / (columns * sizeof(float)));
        hipDeviceProp_t props{};
        C10_HIP_CHECK(hipGetDeviceProperties(&props, q.get_device()));
        const std::string arch(props.gcnArchName);
        const bool gfx936 = arch.compare(0, 6, "gfx936") == 0;
        const bool gfx938 = arch.compare(0, 6, "gfx938") == 0;
        const bool default_scale = !score_scale.has_value();
        const bool h4_d128 = q.size(1) == 4 && q.size(2) == 128;
        if constexpr (!Deterministic) {
            if (gfx936 && top512 && ratio4 && default_scale &&
                qsa_paged_decode::try_launch(q, k_cache, page_table, token_to_req, query_positions,
                                             sequence_lengths, result, columns, budget,
                                             float(1.0 / divisor), stream)) return result;
        }
        // Ranking operates on logits, independent of K page boundaries.
        const bool prefill = top512 && ratio4 && h4_d128 && default_scale && rows >= 64;
        const bool long_row = columns >= qsa_paged_detail::kLongPrefillColumns;
        const bool fused_prefill = prefill && (gfx936 || (gfx938 && long_row));
        const bool grouped_prefill = fused_prefill && !long_row;
        const bool short_gfx938 = gfx938 && ratio4 && h4_d128 && rows <= 64;
        const bool radix = (top512 && (gfx936 || short_gfx938)) || fused_prefill;
        const bool select_and_expand = radix && ratio4 && (rows <= 64 || fused_prefill);
        const bool long_single = select_and_expand && rows == 1 && h4_d128 && default_scale &&
            columns >= qsa_paged_topk::kLongSingleRowMinBlocks;
        // Only selectors that consume the visible prefix may skip writing masked columns.
        const bool live_only = (fused_prefill && qsa_paged_detail::runtime_score_page(k_cache.size(1))) ||
            (radix && ratio4 && rows >= 8 && rows < 128) || (gfx936 && long_single && columns >= 32767);
        if (!select_and_expand) blocks = at::empty({rows, block_topk}, result.options());
        for (int64_t start = 0; start < rows; ) {
            const int64_t count = std::min(chunk, rows - start);
            auto scores = qsa_paged_detail::score_validated(
                q.narrow(0, start, count), k_cache, page_table, token_to_req.narrow(0, start, count),
                query_positions.narrow(0, start, count), sequence_lengths, compress_ratio, columns, divisor,
                default_scale, live_only ? int(block_topk) : 0);
            auto& logits = scores[0];
            const auto& visible = scores[1];
            if (select_and_expand) {
                auto launch_expand = [&](auto single, auto batch, auto grouped) {
                    constexpr bool Single = decltype(single)::value;
                    constexpr bool Prefill = decltype(batch)::value;
                    constexpr bool GroupScan = decltype(grouped)::value;
                    qsa_paged_topk::select_expand_ratio4<Single, Prefill, Deterministic, GroupScan><<<count, qsa_paged_topk::kThreads, 0, stream>>>(
                        logits.data_ptr<float>(), int(columns),
                        token_to_req.data_ptr<int32_t>() + start, query_positions.data_ptr<int64_t>() + start,
                        sequence_lengths.data_ptr<int32_t>(), int(page_table.size(0)),
                        result.data_ptr<int32_t>() + start * width, Deterministic && reader_layout);
                };
                constexpr std::true_type yes{};
                constexpr std::false_type no{};
                if (grouped_prefill) launch_expand(no, yes, yes);
                else if (fused_prefill) launch_expand(no, yes, no);
                else if (long_single) launch_expand(yes, no, no);
                else launch_expand(no, no, no);
            } else if (radix) {
                qsa_paged_topk::select512<Deterministic><<<count, qsa_paged_topk::kThreads, 0, stream>>>(
                    logits.data_ptr<float>(), visible.data_ptr<int32_t>(),
                    blocks.data_ptr<int32_t>() + start * block_topk, int(columns));
            } else {
                const dim3 grid(count, std::min<int64_t>((columns + 255) / 256, 65535));
                protect_visible_blocks<<<grid, 256, 0, stream>>>(
                    logits.data_ptr<float>(), visible.data_ptr<int32_t>(), int(columns));
                auto block_chunk = blocks.narrow(0, start, count);
                if constexpr (Deterministic) {
                    // Stable score sort in reverse logical order supplies
                    // the same cutoff tie break for other K and architectures.
                    auto indices = std::get<1>(at::sort(logits.flip({-1}), true, -1, true));
                    auto selected = columns - 1 - indices.narrow(1, 0, block_topk);
                    block_chunk.copy_(std::get<0>(at::sort(selected, -1, true)));
                } else {
                    block_chunk.copy_(std::get<1>(at::topk(logits, block_topk, -1, true, false)));
                }
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            start += count;
        }
        if (select_and_expand) return result;
    }

    const dim3 grid(rows, std::min<int64_t>((width + kExpandTile - 1) / kExpandTile, 65535));
    const auto* selected = blocks.defined() ? blocks.data_ptr<int32_t>() : nullptr;
    auto expand = [&](auto fixed) {
        constexpr int ratio = decltype(fixed)::value ? qsa_paged_topk::kRatio : 0;
        constexpr int top = decltype(fixed)::value ? qsa_paged_topk::kTop : 0;
        expand_blocks<ratio, top, Deterministic><<<grid, kExpandThreads, 0, stream>>>(
            selected, token_to_req.data_ptr<int32_t>(), query_positions.data_ptr<int64_t>(),
            sequence_lengths.data_ptr<int32_t>(), result.data_ptr<int32_t>(), int(page_table.size(0)),
            int(compress_ratio), int(block_topk), int(columns), Deterministic && reader_layout);
    };
    if (ratio4 && top512) expand(std::true_type{});
    else expand(std::false_type{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}

at::Tensor qsa_paged_select_tokens(
        const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& page_table,
        const at::Tensor& token_to_req, const at::Tensor& query_positions,
        const at::Tensor& sequence_lengths, int64_t token_topk, int64_t compress_ratio,
        c10::optional<int64_t> max_seq_len, c10::optional<at::Tensor> out,
        c10::optional<double> score_scale, int64_t workspace_mib, bool deterministic, bool reader_layout) {
    if (deterministic) {
        return select_tokens<true>(q, k_cache, page_table, token_to_req, query_positions,
            sequence_lengths, token_topk, compress_ratio, max_seq_len, out, score_scale, workspace_mib, reader_layout);
    }
    return select_tokens<false>(q, k_cache, page_table, token_to_req, query_positions,
        sequence_lengths, token_topk, compress_ratio, max_seq_len, out, score_scale, workspace_mib);
}
