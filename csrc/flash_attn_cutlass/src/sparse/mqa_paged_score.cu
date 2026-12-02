// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

// Paged, weight-free multi-head query / single-head key scoring.
// H=4/D=128 uses MMAC. On gfx936 and gfx92a, the page16/page800/page3200
// ratio4 large-output path shares K across 16 queries for a single request, or four queries
// for multiple requests, then streams the provably invisible output tail.
// Other shapes/layouts retain the existing compatibility path.
#include "qsa_paged_score_internal.h"

#include <vector>
#include <type_traits>

namespace {

using sparse_attention_detail::CacheStrides;

constexpr int kMqaScheduleColumnGroup = 32;

// Length comes from int32 metadata. Cap the inclusive position before adding one,
// including for an int64 sentinel above the last token.
__device__ __forceinline__ int64_t visible_groups(
    int64_t position, int64_t length, int64_t ratio) {
    return (min(position, length - 1) + 1) / ratio;
}

// One row per CTA. Four waves reuse Q while covering 64 or 256 columns.
// M=1 keeps the narrower grid so a long prefix still exposes enough CTAs.
template<bool SelectOnly, bool DecodePage800 = false>
__global__ __launch_bounds__(256) void mqa_paged_score_mmac_kernel(
    const at::BFloat16 *q, const at::BFloat16 *k, const int32_t *table, const int32_t *requests,
    const int64_t *positions, const int32_t *lengths, float *logits, int32_t *visible, int64_t rows,
    int64_t columns, int64_t pages, int64_t page_size, int64_t table_width, int64_t num_requests,
    int64_t qs0, int64_t qs1, CacheStrides ks, int64_t ts0, int64_t ts1, int64_t ratio,
    float divisor, int requested_tile_columns, int selector_topk) {
    // A decode CTA processes four 16-column waves.
    const int tile_columns = DecodePage800 ? 64 : requested_tile_columns;
    using namespace sparse_attention_detail::mmac;
    const int64_t row = blockIdx.x;
    const int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    const int r = lane % 16, g = lane / 16;
    const int64_t first_tile = static_cast<int64_t>(blockIdx.y) * tile_columns;
    const int request = requests[row];
    const bool valid_request = request >= 0 && request < num_requests;
    const int64_t count = visible_groups(positions[row], valid_request ? lengths[request] : 0, ratio);
    if (blockIdx.y == 0 && threadIdx.x == 0) {
        visible[row] = SelectOnly ? int32_t(max(int64_t(0), min(count, columns))) : int32_t(count);
    }
    if constexpr (SelectOnly) {
        // The native selector emits identity for a short row and reads only
        // the visible prefix of longer rows. It never consumes the suffix.
        if (count <= selector_topk || first_tile >= min(count, columns)) return;
    } else if (!valid_request || first_tile >= count || first_tile >= columns ||
               first_tile >= table_width * page_size) {
        const int64_t column = first_tile + threadIdx.x;
        if (column < columns && column < first_tile + tile_columns)
            logits[row * columns + column] = -INFINITY;
        return;
    }
    const Vec8 zero = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    Vec8 query[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        query[i] = r < 4 ? load8(q + row * qs0 + r * qs1 + i * 32 + g * 8) : zero;
    // Bound the number of idle CTAs on a wide graph. Long rows walk
    // additional live tiles with the same Q fragment in registers.
    for (int64_t tile_start = first_tile; ; tile_start += int64_t(gridDim.y) * tile_columns) {
#pragma unroll
        for (int subtile = 0; subtile < 4; ++subtile) {
            if (subtile * 64 >= tile_columns)
                break;
            const int64_t start = tile_start + wave * 16 + subtile * 64;
            if (start >= count || start >= columns || start >= table_width * page_size) {
                if (!SelectOnly && lane < 16 && start + lane < columns)
                    logits[row * columns + start + lane] = -INFINITY;
                continue;
            }
            int page = -1;
            const int64_t column = start + r;
            if constexpr (DecodePage800) {
                // A wave owns 16 columns and 16 divides 800, including the last partial subtile.
                page = table[request * ts0 + (start / 800) * ts1];
            } else {
                if (g == 0 && column < count && column < columns && column / page_size < table_width)
                    page = table[request * ts0 + (column / page_size) * ts1];
                page = __shfl(page, r, 64);
            }
            const int natural_page = DecodePage800 ? page : __shfl(page, lane / 4, 64);
            const bool key_valid = natural_page >= 0 && natural_page < pages;
            const int64_t kb = key_valid ? static_cast<int64_t>(natural_page) * ks.block +
                                               ((start + lane / 4) % (DecodePage800 ? 800 : page_size)) * ks.token
                                         : 0;
            Float4 scores = {0, 0, 0, 0};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const Vec8 natural = key_valid ? load8(k + kb + i * 32 + (lane % 4) * 8) : zero;
                const Vec8 key = shuffle8(natural, r * 4 + g);
                dot(query[i].x, key.x, scores);
                dot(query[i].y, key.y, scores);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float sum = fmaxf(scores[e], 0.0f);
                sum += __shfl_xor(sum, 1, 64);
                sum += __shfl_xor(sum, 2, 64);
                const int64_t output_column = start + g + e * 4;
                const int output_page = DecodePage800 ? page : __shfl(page, g + e * 4, 64);
                if (r == 0 && output_column < columns && (!DecodePage800 || output_column < count))
                    logits[row * columns + output_column] =
                        output_page >= 0 && output_page < pages ? sum / divisor : -INFINITY;
            }
        }
        if constexpr (!SelectOnly || DecodePage800) break;
        if (tile_start + int64_t(gridDim.y) * tile_columns >= min(count, columns)) break;
    }
}


// Four queries of one request share K and fill all sixteen MMAC rows.
// Each four-row head group retains its own visibility and ReLU reduction.
template<int Rows, int Waves = 4, bool OptimizeStore = false, bool UniformPage = false, bool SelectOnly = false>
__device__ __forceinline__ void mqa_paged_score_mmac_rows(
    const at::BFloat16 *q, const at::BFloat16 *k, const int32_t *table, const int32_t *requests,
    const int64_t *positions, const int32_t *lengths, float *logits, int32_t *visible,
    int64_t first, int64_t tile_index, int64_t rows, int64_t columns, int64_t pages, int64_t page_size,
    int64_t table_width, int64_t num_requests, int64_t qs0, int64_t qs1, CacheStrides ks,
    int64_t ts0, int64_t ts1, int64_t ratio, float divisor) {
    using namespace sparse_attention_detail::mmac;
    const int lane = threadIdx.x % 64, wave = Waves == 1 ? 0 : threadIdx.x / 64;
    const int r = lane % 16, g = lane / 16;
    const int64_t row = first + r / 4;
    const bool active = r < Rows * 4 && row < rows;
    const int request = requests[first];
    const bool valid_request = request >= 0 && request < num_requests;
    const int64_t length = valid_request ? lengths[request] : int64_t(0);
    const int64_t signed_count = active ? visible_groups(positions[row], length, ratio) : int64_t(0);
    // Positive count is bounded by int32 sequence_lengths / positive ratio.
    // Preserve the original signed value for visible, but use zero for all
    // negative masks because output columns are nonnegative.
    using Count = std::conditional_t<OptimizeStore, int32_t, int64_t>;
    const Count count = static_cast<Count>(OptimizeStore ? max(signed_count, int64_t(0)) : signed_count);
    Count max_count = __shfl(count, 0, 64);
#pragma unroll
    for (int j = 1; j < Rows; ++j) max_count = max(max_count, __shfl(count, j * 4, 64));
    if (tile_index == 0 && wave == 0 && g == 0 && r % 4 == 0 && active)
        visible[row] = static_cast<int32_t>(signed_count);
    const int64_t tile_start = tile_index * 256;
    // The selector never inspects identity rows or the invisible suffix.
    if constexpr (SelectOnly) {
        if (max_count <= 512 || !valid_request || tile_start >= max_count) return;
    }
    if (!valid_request || tile_start >= max_count || tile_start >= table_width * page_size) {
        // All lanes write a contiguous float4; each wave owns one output row.
        const int output_row = Waves == 1 ? 0 : threadIdx.x / 64;
        const int64_t output_column = tile_start + lane * 4;
        if (output_row < Rows && first + output_row < rows && output_column < columns) {
            float *destination = logits + (first + output_row) * columns + output_column;
            if ((columns & 3) == 0 && output_column + 3 < columns) {
                *reinterpret_cast<float4 *>(destination) =
                    make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    if (output_column + i < columns) destination[i] = -INFINITY;
            }
        }
        return;
    }
    const Vec8 zero = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    Vec8 query[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        query[i] = active ? load8(q + row * qs0 + (r % 4) * qs1 + i * 32 + g * 8) : zero;
#pragma unroll
    for (int subtile = 0; subtile < 256 / (Waves * 16); ++subtile) {
        const int64_t start = tile_start + wave * 16 + subtile * (Waves * 16);
        int page = -1;
        const int64_t column = start + r;
        if constexpr (UniformPage) {
            // PageSize is a multiple of 16 and start is 16-aligned. The whole
            // MMAC subtile belongs to one page; only output visibility varies.
            if (lane == 0 && start < max_count && start < columns && start / page_size < table_width)
                page = table[request * ts0 + (start / page_size) * ts1];
            page = __shfl(page, 0, 64);
        } else {
            if (g == 0 && column < max_count && column < columns && column / page_size < table_width)
                page = table[request * ts0 + (column / page_size) * ts1];
            page = __shfl(page, r, 64);
        }
        const int natural_page = UniformPage ? page : __shfl(page, lane / 4, 64);
        const bool key_valid = natural_page >= 0 && natural_page < pages;
        const int64_t kb = key_valid ? int64_t(natural_page) * ks.block +
                                      ((start + lane / 4) % page_size) * ks.token : 0;
        Float4 scores = {0, 0, 0, 0};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const Vec8 natural = key_valid ? load8(k + kb + i * 32 + (lane % 4) * 8) : zero;
            const Vec8 key = shuffle8(natural, r * 4 + g);
            dot(query[i].x, key.x, scores);
            dot(query[i].y, key.y, scores);
        }
        if constexpr (OptimizeStore) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float sum = fmaxf(scores[e], 0.0f);
                sum += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(sum), 0x041f));
                sum += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(sum), 0x081f));
                scores[e] = sum;
            }
            // Reduction replicates each result across the four heads. Select a
            // different accumulator in each copy, then transpose (column, query,
            // accumulator) so consecutive lanes write consecutive output columns.
            const int e = r % 4;
            const int64_t selected_column = start + g + e * 4;
            const int output_page = UniformPage ? page : __shfl(page, g + e * 4, 64);
            float value = active && selected_column < count && output_page >= 0 && output_page < pages
                ? scores[e] / divisor : -INFINITY;
            const int source = 16 * (lane % 4) + 4 * (lane / 16) + (lane % 16) / 4;
            value = __shfl(value, source, 64);
            const int output_query = lane / 16;
            const int64_t output_row = first + output_query;
            const int64_t output_column = start + lane % 16;
            if (output_query < Rows && output_row < rows && output_column < columns)
                logits[output_row * columns + output_column] = value;
        } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float sum = fmaxf(scores[e], 0.0f);
                sum += __shfl_xor(sum, 1, 64);
                sum += __shfl_xor(sum, 2, 64);
                const int64_t output_column = start + g + e * 4;
                const int output_page = UniformPage ? page : __shfl(page, g + e * 4, 64);
                if (active && r % 4 == 0 && output_column < columns)
                    logits[row * columns + output_column] =
                        output_column < count && output_page >= 0 && output_page < pages
                            ? sum / divisor : -INFINITY;
            }
        }
    }
}

__global__ __launch_bounds__(256) void mqa_paged_score_mmac_rows_kernel(
    const at::BFloat16 *q, const at::BFloat16 *k, const int32_t *table, const int32_t *requests,
    const int64_t *positions, const int32_t *lengths, float *logits, int32_t *visible, int64_t rows,
    int64_t columns, int64_t pages, int64_t page_size, int64_t table_width, int64_t num_requests,
    int64_t qs0, int64_t qs1, CacheStrides ks, int64_t ts0, int64_t ts1, int64_t ratio,
    float divisor) {
    const int64_t first = int64_t(blockIdx.x) * 4;
    bool uniform = true;
#pragma unroll
    for (int j = 1; j < 4; ++j)
        if (first + j < rows && requests[first + j] != requests[first]) uniform = false;
    if (uniform) {
        mqa_paged_score_mmac_rows<4>(q,k,table,requests,positions,lengths,logits,visible,
            first,int64_t(blockIdx.y),rows,columns,pages,page_size,table_width,num_requests,qs0,qs1,ks,ts0,ts1,ratio,divisor);
    } else {
        // Different requests cannot share K. Give each wave its own query;
        // no cross-wave barrier or reduction is used in this fallback.
        const int64_t row = first + threadIdx.x / 64;
        if (row < rows)
            mqa_paged_score_mmac_rows<1,1>(q,k,table,requests,positions,lengths,logits,visible,
                row,int64_t(blockIdx.y),rows,columns,pages,page_size,table_width,num_requests,qs0,qs1,ks,ts0,ts1,ratio,divisor);
    }
}


// Several independent 16-row MMAC accumulators reuse each loaded K operand.
// Each packet contains four queries; each query still has its own four heads.
template<int Packets, bool UniformPage, bool Narrow = false, bool MultiRequest = false, bool SelectOnly = false>
__device__ __forceinline__ void mqa_paged_score_mmac_single_request_packed(
    const at::BFloat16 *q, const at::BFloat16 *k, const int32_t *table, const int32_t *requests,
    const int64_t *positions, const int32_t *lengths, float *logits, int32_t *visible,
    int64_t first, int64_t tile_index, int64_t rows, int64_t columns, int64_t pages,
    int64_t page_size, int64_t table_width, int64_t num_requests, int64_t qs0,
    int64_t qs1, CacheStrides ks, int64_t ts0, int64_t ts1, float divisor) {
    using namespace sparse_attention_detail::mmac;
    const int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    const int r = lane % 16, g = lane / 16;
    // MultiRequest is reached only after the wrapper proved a uniform packet.
    // Single-request dispatch still checks every ID, including an invalid
    // first row followed by valid rows. Preserve signed visible counts.
    const int request = MultiRequest ? __builtin_amdgcn_readfirstlane(requests[first]) : 0;
    const bool valid_request = request >= 0 && request < num_requests;
    const int64_t length = valid_request ? lengths[request] : int64_t(0);
    int32_t count[Packets];
    bool active[Packets];
    int32_t max_count = 0;
#pragma unroll
    for (int packet = 0; packet < Packets; ++packet) {
        const int64_t row = first + packet * 4 + r / 4;
        const bool exists = row < rows;
        active[packet] = exists && valid_request && (MultiRequest || requests[row] == request);
        const int64_t signed_count = exists
            ? visible_groups(positions[row], active[packet] ? length : 0, 4) : int64_t(0);
        count[packet] = static_cast<int32_t>(max(signed_count, int64_t(0)));
#pragma unroll
        for (int j = 0; j < 4; ++j)
            max_count = max(max_count, __shfl(count[packet], j * 4, 64));
        if (tile_index == 0 && wave == 0 && g == 0 && r % 4 == 0 && exists)
            visible[row] = static_cast<int32_t>(signed_count);
    }
    const int64_t tile_start = tile_index * 256;
    if constexpr (SelectOnly) {
        // Short rows emit identity IDs. The fused selector scans only visible
        // columns for long rows, so it never observes the skipped scores.
        if (max_count <= 512 || !valid_request || tile_start >= max_count) return;
    }
    if (!valid_request || tile_start >= max_count || tile_start >= table_width * page_size) {
#pragma unroll
        for (int packet = 0; packet < Packets; ++packet) {
            const int64_t output_row = first + packet * 4 + wave;
            const int64_t output_column = tile_start + lane * 4;
            if (output_row < rows && output_column < columns) {
                float *destination = logits + output_row * columns + output_column;
                if ((columns & 3) == 0 && output_column + 3 < columns) {
                    *reinterpret_cast<float4 *>(destination) =
                        make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        if (output_column + i < columns) destination[i] = -INFINITY;
                }
            }
        }
        return;
    }
    const Vec8 zero = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    Vec8 query[Packets][4];
#pragma unroll
    for (int packet = 0; packet < Packets; ++packet) {
        const int64_t row = first + packet * 4 + r / 4;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            query[packet][i] = active[packet]
                ? load8(q + row * qs0 + (r % 4) * qs1 + i * 32 + g * 8) : zero;
    }
#pragma unroll
    for (int subtile = 0; subtile < 4; ++subtile) {
        const int64_t start = tile_start + wave * 16 + subtile * 64;
        int page = -1;
        if constexpr (UniformPage) {
            if (lane == 0 && start < max_count && start < columns && start / page_size < table_width)
                page = table[request * ts0 + (start / page_size) * ts1];
            page = __shfl(page, 0, 64);
        } else {
            const int64_t column = start + r;
            if (g == 0 && column < max_count && column < columns && column / page_size < table_width)
                page = table[request * ts0 + (column / page_size) * ts1];
            page = __shfl(page, r, 64);
        }
        const int natural_page = UniformPage ? page : __shfl(page, lane / 4, 64);
        const bool key_valid = natural_page >= 0 && natural_page < pages;
        // Narrow: the host proved pages*ks.block + page_size*ks.token < 2^31, so the
        // offset is formed in uint32 and widened once. Same value, 32-bit math.
        int64_t kb;
        if constexpr (Narrow) {
            const uint32_t token_in_page =
                uint32_t(start + lane / 4) % uint32_t(page_size);
            kb = key_valid ? int64_t(uint32_t(natural_page) * uint32_t(ks.block) +
                                     token_in_page * uint32_t(ks.token)) : 0;
        } else {
            kb = key_valid ? int64_t(natural_page) * ks.block +
                             ((start + lane / 4) % page_size) * ks.token : 0;
        }
        Float4 scores[Packets];
#pragma unroll
        for (int packet = 0; packet < Packets; ++packet) scores[packet] = Float4{0, 0, 0, 0};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const Vec8 natural = key_valid ? load8(k + kb + i * 32 + (lane % 4) * 8) : zero;
            const Vec8 key = shuffle8(natural, r * 4 + g);
#pragma unroll
            for (int packet = 0; packet < Packets; ++packet) {
                dot(query[packet][i].x, key.x, scores[packet]);
                dot(query[packet][i].y, key.y, scores[packet]);
            }
        }
#pragma unroll
        for (int packet = 0; packet < Packets; ++packet) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float sum = fmaxf(scores[packet][e], 0.0f);
                sum += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(sum), 0x041f));
                sum += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(sum), 0x081f));
                scores[packet][e] = sum;
            }
            const int e = r % 4;
            const int64_t selected_column = start + g + e * 4;
            const int output_page = UniformPage ? page : __shfl(page, g + e * 4, 64);
            float value = active[packet] && selected_column < count[packet] &&
                          output_page >= 0 && output_page < pages
                ? scores[packet][e] / divisor : -INFINITY;
            const int source = 16 * (lane % 4) + 4 * (lane / 16) + (lane % 16) / 4;
            value = __shfl(value, source, 64);
            const int64_t output_row = first + packet * 4 + lane / 16;
            const int64_t output_column = start + lane % 16;
            if (output_row < rows && output_column < columns) {
                // Narrow: the host proved rows*columns < 2^31.
                if constexpr (Narrow)
                    logits[int64_t(uint32_t(output_row) * uint32_t(columns) +
                                   uint32_t(output_column))] = value;
                else
                    logits[output_row * columns + output_column] = value;
            }
        }
    }
}

template<int PageSize, int Packets, int ColumnGroupArg = kMqaScheduleColumnGroup,
         bool Narrow = false, bool MultiRequest = false, bool SelectOnly = false>
__global__ __launch_bounds__(256) void mqa_paged_score_mmac_single_scheduled_kernel(
    const at::BFloat16 *q, const at::BFloat16 *k, const int32_t *table, const int32_t *requests,
    const int64_t *positions, const int32_t *lengths, float *logits, int32_t *visible, int64_t rows,
    int64_t columns, int64_t pages, int64_t page_size, int64_t table_width, int64_t num_requests,
    int64_t qs0, int64_t qs1, CacheStrides ks, int64_t ts0, int64_t ts1, int64_t ratio,
    float divisor) {
    constexpr int TileColumns = 256;
    constexpr int ColumnGroup = ColumnGroupArg;
    // Host dispatch restricts this entry to page16/page3200 and ratio4. Constant signed
    // division preserves truncation toward zero, including negative positions.
    page_size = PageSize;
    ratio = 4;
    // Tensor shape is host metadata; sequence lengths stay on the device
    // and are read on every invocation, including Graph replays.
    if constexpr (!MultiRequest) num_requests = 1;
    // Group active column tiles to retain K reuse. For a single request,
    // its sequence length proves that a suffix cannot contain a visible key;
    // schedule that suffix row by row for contiguous output initialization.
    const uint32_t query_groups = static_cast<uint32_t>((rows + Packets * 4 - 1) / (Packets * 4));
    const uint32_t column_tiles = static_cast<uint32_t>((columns + TileColumns - 1) / TileColumns);
    const uint32_t padded_tiles = ((column_tiles + ColumnGroup - 1) / ColumnGroup) * ColumnGroup;
    uint32_t prefix_tiles = padded_tiles;
    if (num_requests == 1) {
        const int64_t length = lengths[0];
        const int64_t prefix_columns = min(min(max(length / 4, int64_t(0)), columns),
                                          table_width * PageSize);
        prefix_tiles = static_cast<uint32_t>(min(
            ((prefix_columns + int64_t(TileColumns) * ColumnGroup - 1) /
             (int64_t(TileColumns) * ColumnGroup)) * ColumnGroup,
            int64_t(padded_tiles)));
    }
    // Host checked total grid bounds; both products therefore fit uint32_t.
    const uint32_t prefix_blocks = query_groups * prefix_tiles;
    uint32_t query_group;
    int64_t tile_index;
    if (blockIdx.x < prefix_blocks) {
        const uint32_t group_linear = blockIdx.x / ColumnGroup;
        query_group = group_linear % query_groups;
        tile_index = int64_t(group_linear / query_groups) * ColumnGroup +
                     blockIdx.x % ColumnGroup;
    } else {
        // This branch is reachable only when tail_tiles is nonzero.
        const uint32_t tail_tiles = padded_tiles - prefix_tiles;
        const uint32_t tail_linear = blockIdx.x - prefix_blocks;
        query_group = tail_linear / tail_tiles;
        tile_index = prefix_tiles + tail_linear % tail_tiles;
    }
    if (tile_index >= column_tiles) return;
    const int64_t first = int64_t(query_group) * (Packets * 4);
    if (blockIdx.x >= prefix_blocks) {
        if constexpr (SelectOnly) return;
        // The length/capacity bound proves every column in this tile invisible,
        // including invalid request IDs. Avoid reloading per-query metadata
        // except for the visible-count output when the entire prefix is empty.
        const int lane = threadIdx.x % 64;
#pragma unroll
        for (int packet = 0; packet < Packets; ++packet) {
            const int64_t row = first + packet * 4 + threadIdx.x / 64;
            if (row < rows) {
                if (tile_index == 0 && lane == 0) {
                    const int request = requests[row];
                    const bool valid_request = request >= 0 && request < num_requests;
                    const int64_t length = valid_request ? lengths[request] : int64_t(0);
                    const int64_t count = visible_groups(positions[row], length, ratio);
                    visible[row] = static_cast<int32_t>(count);
                }
                const int64_t output_column = tile_index * TileColumns + lane * 4;
                if (output_column < columns) {
                    float *destination = logits + row * columns + output_column;
                    if ((columns & 3) == 0 && output_column + 3 < columns) {
                        *reinterpret_cast<float4 *>(destination) =
                            make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                    } else {
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            if (output_column + i < columns) destination[i] = -INFINITY;
                    }
                }
            }
        }
        return;
    }
    if constexpr (MultiRequest) {
        bool uniform = true;
#pragma unroll
        for (int j = 1; j < Packets * 4; ++j)
            if (first + j < rows && requests[first+j] != requests[first]) uniform = false;
        if (!uniform) return;
    }

    mqa_paged_score_mmac_single_request_packed<Packets, true, Narrow, MultiRequest, SelectOnly>(q,k,table,requests,positions,lengths,logits,visible,
        first,tile_index,rows,columns,pages,page_size,table_width,num_requests,qs0,qs1,ks,ts0,ts1,divisor);
}

// Keep the mixed-packet body out of the packed kernel to avoid inflating
// register allocation on every uniform packet. Both kernels read current
// metadata, including graph replay and arbitrary invalid request IDs.
__global__ __launch_bounds__(256) void profile_mqa_request_boundary_kernel(
    const at::BFloat16 *q, const at::BFloat16 *k, const int32_t *table, const int32_t *requests,
    const int64_t *positions, const int32_t *lengths, float *logits, int32_t *visible, int64_t rows,
    int64_t columns, int64_t pages, int64_t page_size, int64_t table_width, int64_t num_requests,
    int64_t qs0, int64_t qs1, CacheStrides ks, int64_t ts0, int64_t ts1, int64_t ratio,
    float divisor) {
    const int64_t first = int64_t(blockIdx.x) * 16;
    bool uniform = true;
#pragma unroll
    for (int j = 1; j < 16; ++j)
        if (first+j < rows && requests[first+j] != requests[first]) uniform = false;
    if (uniform) return;
#pragma unroll 1
    for (int packet = 0; packet < 4; ++packet) {
        const int64_t row = first + packet * 4 + threadIdx.x / 64;
        if (row < rows)
            mqa_paged_score_mmac_rows<1,1,true,true>(q,k,table,requests,positions,lengths,logits,visible,
                row,int64_t(blockIdx.y),rows,columns,pages,800,table_width,num_requests,qs0,qs1,ks,ts0,ts1,4,divisor);
    }
}

template<int PageSize, bool SelectOnly = false>
__global__ __launch_bounds__(256) void mqa_paged_score_mmac_four_scheduled_kernel(
    const at::BFloat16 *q, const at::BFloat16 *k, const int32_t *table, const int32_t *requests,
    const int64_t *positions, const int32_t *lengths, float *logits, int32_t *visible, int64_t rows,
    int64_t columns, int64_t pages, int64_t page_size, int64_t table_width, int64_t num_requests,
    int64_t qs0, int64_t qs1, CacheStrides ks, int64_t ts0, int64_t ts1, int64_t ratio,
    float divisor) {
    constexpr int TileColumns = 256;
    constexpr int ColumnGroup = kMqaScheduleColumnGroup;
    // Host dispatch restricts this entry to page16/page3200 and ratio4. Constant signed
    // division preserves truncation toward zero, including negative positions.
    page_size = PageSize;
    ratio = 4;
    // Group active column tiles to retain K reuse. For a single request,
    // its sequence length proves that a suffix cannot contain a visible key;
    // schedule that suffix row by row for contiguous output initialization.
    const uint32_t query_groups = static_cast<uint32_t>((rows + 3) / 4);
    const uint32_t column_tiles = static_cast<uint32_t>((columns + TileColumns - 1) / TileColumns);
    const uint32_t padded_tiles = ((column_tiles + ColumnGroup - 1) / ColumnGroup) * ColumnGroup;
    uint32_t prefix_tiles = padded_tiles;
    if (num_requests == 1) {
        const int64_t length = lengths[0];
        const int64_t prefix_columns = min(min(max(length / 4, int64_t(0)), columns),
                                          table_width * PageSize);
        prefix_tiles = static_cast<uint32_t>(min(
            ((prefix_columns + int64_t(TileColumns) * ColumnGroup - 1) /
             (int64_t(TileColumns) * ColumnGroup)) * ColumnGroup,
            int64_t(padded_tiles)));
    }
    // Host checked total grid bounds; both products therefore fit uint32_t.
    const uint32_t prefix_blocks = query_groups * prefix_tiles;
    uint32_t query_group;
    int64_t tile_index;
    if (blockIdx.x < prefix_blocks) {
        const uint32_t group_linear = blockIdx.x / ColumnGroup;
        query_group = group_linear % query_groups;
        tile_index = int64_t(group_linear / query_groups) * ColumnGroup +
                     blockIdx.x % ColumnGroup;
    } else {
        // This branch is reachable only when tail_tiles is nonzero.
        const uint32_t tail_tiles = padded_tiles - prefix_tiles;
        const uint32_t tail_linear = blockIdx.x - prefix_blocks;
        query_group = tail_linear / tail_tiles;
        tile_index = prefix_tiles + tail_linear % tail_tiles;
    }
    if (tile_index >= column_tiles) return;
    const int64_t first = int64_t(query_group) * 4;
    if (blockIdx.x >= prefix_blocks) {
        // The length/capacity bound proves every column in this tile invisible,
        // including invalid request IDs. Avoid reloading per-query metadata
        // except for the visible-count output when the entire prefix is empty.
        const int lane = threadIdx.x % 64;
        const int64_t row = first + threadIdx.x / 64;
        if (row < rows) {
            if (tile_index == 0 && lane == 0) {
                const int request = requests[row];
                const bool valid_request = request >= 0 && request < num_requests;
                const int64_t length = valid_request ? lengths[request] : int64_t(0);
                const int64_t count = visible_groups(positions[row], length, ratio);
                visible[row] = static_cast<int32_t>(count);
            }
            const int64_t output_column = tile_index * TileColumns + lane * 4;
            if (output_column < columns) {
                float *destination = logits + row * columns + output_column;
                if ((columns & 3) == 0 && output_column + 3 < columns) {
                    *reinterpret_cast<float4 *>(destination) =
                        make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        if (output_column + i < columns) destination[i] = -INFINITY;
                }
            }
        }
        return;
    }
    bool uniform = true;
#pragma unroll
    for (int j = 1; j < 4; ++j)
        if (first + j < rows && requests[first + j] != requests[first]) uniform = false;
    if (uniform) {
        mqa_paged_score_mmac_rows<4, 4, true, true, SelectOnly>(q,k,table,requests,positions,lengths,logits,visible,
            first,tile_index,rows,columns,pages,page_size,table_width,num_requests,qs0,qs1,ks,ts0,ts1,ratio,divisor);
    } else {
        // Different requests cannot share K. Give each wave its own query;
        // no cross-wave barrier or reduction is used in this fallback.
        const int64_t row = first + threadIdx.x / 64;
        if (row < rows)
            mqa_paged_score_mmac_rows<1, 1, true, true, SelectOnly>(q,k,table,requests,positions,lengths,logits,visible,
                row,tile_index,rows,columns,pages,page_size,table_width,num_requests,qs0,qs1,ks,ts0,ts1,ratio,divisor);
    }
}

__global__ void mqa_paged_score_generic_kernel(
    const at::BFloat16 *q, const at::BFloat16 *k, const int32_t *table, const int32_t *requests,
    const int64_t *positions, const int32_t *lengths, float *logits, int32_t *visible,
    int64_t columns, int64_t heads, int64_t dim, int64_t pages, int64_t page_size,
    int64_t table_width, int64_t num_requests, int64_t qs0, int64_t qs1, int64_t qs2,
    CacheStrides ks, int64_t ts0, int64_t ts1, int64_t ratio, float divisor) {
    const int64_t tiles = (columns + 63) / 64;
    const int64_t row = blockIdx.x / tiles;
    const int64_t column = (blockIdx.x % tiles) * 64 + threadIdx.x;
    const int64_t request = requests[row];
    const bool valid_request = request >= 0 && request < num_requests;
    const int64_t seq_len = valid_request ? lengths[request] : 0;
    const int64_t count = visible_groups(positions[row], seq_len, ratio);
    if (column == 0)
        visible[row] = static_cast<int32_t>(count);
    if (column >= columns)
        return;
    const int64_t logical_page = column / page_size;
    const bool valid = valid_request && column < count && logical_page < table_width;
    const int64_t page = valid ? table[request * ts0 + logical_page * ts1] : -1;
    float score = 0.0f;
    if (page >= 0 && page < pages) {
        const int64_t key_base = page * ks.block + (column % page_size) * ks.token;
        for (int64_t head = 0; head < heads; ++head) {
            float dot = 0.0f;
            for (int64_t d = 0; d < dim; ++d) {
                dot += static_cast<float>(q[row * qs0 + head * qs1 + d * qs2]) *
                       static_cast<float>(k[key_base + d * ks.dim]);
            }
            score += fmaxf(dot, 0.0f);
        }
        score /= divisor;
    } else {
        score = -INFINITY;
    }
    logits[row * columns + column] = score;
}

} // namespace

double qsa_paged_detail::validate_score_inputs(const at::Tensor &q, const at::Tensor &k_cache, const at::Tensor &page_table,
                const at::Tensor &token_to_req, const at::Tensor &query_positions,
                const at::Tensor &sequence_lengths, int64_t compress_ratio,
                c10::optional<double> score_scale) {
    using namespace sparse_attention_detail;
    TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.size(1) > 0 && q.size(2) > 0,
                "q must be [rows, heads, head_dim] on the accelerator");
    check_device(k_cache, q, "k_cache");
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && k_cache.scalar_type() == at::kBFloat16,
                "mqa_paged_score requires BF16 q and k_cache");
    TORCH_CHECK(k_cache.dim() == 4 && k_cache.size(2) == 1 && k_cache.size(3) == q.size(2),
                "k_cache must be [pages, page_size, 1, head_dim]");
    check_i32(page_table, q, "page_table");
    check_i32(token_to_req, q, "token_to_req");
    check_i32(sequence_lengths, q, "sequence_lengths");
    check_device(query_positions, q, "query_positions");
    TORCH_CHECK(query_positions.scalar_type() == at::kLong, "query_positions must be int64");
    TORCH_CHECK(page_table.dim() == 2, "page_table must be two-dimensional");
    TORCH_CHECK(token_to_req.dim() == 1 && token_to_req.numel() == q.size(0) &&
                    token_to_req.is_contiguous(),
                "token_to_req must be contiguous [rows]");
    TORCH_CHECK(query_positions.dim() == 1 && query_positions.numel() == q.size(0) &&
                    query_positions.is_contiguous(),
                "query_positions must be contiguous [rows]");
    TORCH_CHECK(sequence_lengths.dim() == 1 && sequence_lengths.numel() == page_table.size(0) &&
                    sequence_lengths.is_contiguous(),
                "sequence_lengths must be contiguous [requests]");
    TORCH_CHECK(compress_ratio > 0, "compress_ratio must be positive");
    const double divisor = score_scale.value_or(std::sqrt(static_cast<double>(q.size(2))));
    TORCH_CHECK(std::isfinite(divisor) && divisor > 0, "score_scale must be finite and positive");
    TORCH_CHECK(q.size(0) == 0 || (k_cache.size(0) > 0 && k_cache.size(1) > 0 &&
                                   page_table.size(0) > 0 && page_table.size(1) > 0),
                "nonempty queries require nonempty cache and page table");
    return divisor;
}

std::vector<at::Tensor>
qsa_paged_detail::score_validated(const at::Tensor &q, const at::Tensor &k_cache, const at::Tensor &page_table,
                const at::Tensor &token_to_req, const at::Tensor &query_positions,
                const at::Tensor &sequence_lengths, int64_t compress_ratio,
                int64_t columns, double divisor, bool default_scale, int selector_topk) {
    using namespace sparse_attention_detail;
    at::hip::HIPGuardMasqueradingAsCUDA guard{static_cast<char>(q.get_device())};
    auto logits = at::empty({q.size(0), columns}, q.options().dtype(at::kFloat));
    auto visible = at::empty({q.size(0)}, q.options().dtype(at::kInt));
    if (q.size(0) == 0)
        return {logits, visible};
    if (columns == 0) {
        // The source leaves this output uninitialized; make that corner safe.
        visible.zero_();
        return {logits, visible};
    }
    const auto stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
    if (q.size(1) == 4 && q.size(2) == 128 && q.stride(2) == 1 && k_cache.stride(3) == 1 &&
        q.stride(0) % 8 == 0 && q.stride(1) % 8 == 0 && k_cache.stride(0) % 8 == 0 &&
        k_cache.stride(1) % 8 == 0 && is_pointer_aligned_8(q) && is_pointer_aligned_8(k_cache)) {
        // A medium single-request selector can reuse 16 queries per K load
        // when the paged score matrix is wide enough to occupy the device.
        const bool medium_single_select = selector_topk == 512 && q.size(0) >= 64 &&
            page_table.size(0) == 1 && k_cache.size(1) == 800 && compress_ratio == 4 &&
            default_scale && columns >= 32768;
        if (q.size(0) >= 128 || medium_single_select) {
          hipDeviceProp_t props{};
          C10_HIP_CHECK(hipGetDeviceProperties(&props, q.get_device()));
          const std::string arch(props.gcnArchName);
          // gfx938 uses this schedule only for the native page-800 long selector.
          const bool gfx938_select = arch.compare(0, 6, "gfx938") == 0 && selector_topk == 512 &&
              default_scale && compress_ratio == 4 && k_cache.size(1) == 800 && columns >= 8192;
          if (arch.compare(0, 6, "gfx936") == 0 || arch.compare(0, 6, "gfx92a") == 0 || gfx938_select) {
            // Uniform 16-query packets share K across a request. A separate
            // boundary launch handles mixed packets in the multi-request case.
            // A small multi-request chunk can interleave requests on every row.
            // Use the four-row schedule below, which gives each wave its own K
            // for mixed requests and still reuses K for four uniform rows.
            const bool select_prefill = selector_topk == 512;
            const bool multi_request = page_table.size(0) > 1;
            if ((arch.compare(0, 6, "gfx936") == 0 || gfx938_select) && default_scale &&
                k_cache.size(1) == 800 && compress_ratio == 4 && columns >= 8192 &&
                ((select_prefill && !multi_request) || (multi_request && q.size(0) >= 512))) {
                const auto strides = cache_strides(k_cache);
                const bool narrow = strides.block > 0 &&
                    k_cache.size(0) <= (int64_t(2147483647) - 800 * strides.token) / strides.block &&
                    q.size(0) <= int64_t(2147483647) / columns;
                const int64_t groups = (q.size(0) + 15) / 16;
                const int64_t tiles = (((columns + 255) / 256 + 3) / 4) * 4;
                if ((narrow || (select_prefill && !multi_request)) && groups <= int64_t(props.maxGridSize[0]) / tiles) {
                    auto launch = [&](auto multi, auto short_index, auto select_only) {
                        mqa_paged_score_mmac_single_scheduled_kernel<800, 4, 4, decltype(short_index)::value, decltype(multi)::value, decltype(select_only)::value>
                          <<<dim3(checked_grid_extent(groups * tiles)),256,0,stream>>>(
                            q.data_ptr<at::BFloat16>(), k_cache.data_ptr<at::BFloat16>(),
                            page_table.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(),
                            query_positions.data_ptr<int64_t>(), sequence_lengths.data_ptr<int32_t>(),
                            logits.data_ptr<float>(), visible.data_ptr<int32_t>(), q.size(0), columns,
                            k_cache.size(0), k_cache.size(1), page_table.size(1), page_table.size(0),
                            q.stride(0), q.stride(1), strides, page_table.stride(0), page_table.stride(1),
                            compress_ratio, static_cast<float>(divisor));
                    };
                    if (!select_prefill) {
                        launch(std::true_type{}, std::true_type{}, std::false_type{});
                    } else if (multi_request) {
                        launch(std::true_type{}, std::true_type{}, std::true_type{});
                    } else if (narrow) {
                        launch(std::false_type{}, std::true_type{}, std::true_type{});
                    } else {
                        launch(std::false_type{}, std::false_type{}, std::true_type{});
                    }
                    if (multi_request) {
                        profile_mqa_request_boundary_kernel
                          <<<dim3(checked_grid_extent(groups),checked_grid_extent((columns+255)/256)),256,0,stream>>>(
                            q.data_ptr<at::BFloat16>(), k_cache.data_ptr<at::BFloat16>(),
                            page_table.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(),
                            query_positions.data_ptr<int64_t>(), sequence_lengths.data_ptr<int32_t>(),
                            logits.data_ptr<float>(), visible.data_ptr<int32_t>(), q.size(0), columns,
                            k_cache.size(0), k_cache.size(1), page_table.size(1), page_table.size(0),
                            q.stride(0), q.stride(1), strides, page_table.stride(0), page_table.stride(1),
                            compress_ratio, static_cast<float>(divisor));
                    }
                    C10_CUDA_KERNEL_LAUNCH_CHECK();
                    return {logits, visible};
                }
            }
            if ((k_cache.size(1) == 16 || k_cache.size(1) == 800 || k_cache.size(1) == 3200) && compress_ratio == 4 && columns >= 8192) {
              // One request shares each K load across 16 queries; multiple
              // requests keep the four-query kernel and its mixed fallback.
              const bool use_packed = page_table.size(0) == 1;
              const int64_t query_groups = use_packed
                  ? (q.size(0) + 15) / 16 : (q.size(0) + 3) / 4;
              const int64_t column_groups = (((columns + 255) / 256) + kMqaScheduleColumnGroup - 1) / kMqaScheduleColumnGroup;
              // Check before multiplying, and retain the original 2D path
              // whenever this padded 1D launch would exceed the device limit.
              if (column_groups > 0 && query_groups <= int64_t(props.maxGridSize[0]) / kMqaScheduleColumnGroup / column_groups) {
                const dim3 grid(checked_grid_extent(query_groups * column_groups * kMqaScheduleColumnGroup));
                if (k_cache.size(1) == 16) {
                    if (use_packed) {
                        mqa_paged_score_mmac_single_scheduled_kernel<16, 4><<<grid, 256, 0, stream>>>(
                            q.data_ptr<at::BFloat16>(), k_cache.data_ptr<at::BFloat16>(),
                            page_table.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(),
                            query_positions.data_ptr<int64_t>(), sequence_lengths.data_ptr<int32_t>(),
                            logits.data_ptr<float>(), visible.data_ptr<int32_t>(), q.size(0), columns,
                            k_cache.size(0), k_cache.size(1), page_table.size(1), page_table.size(0),
                            q.stride(0), q.stride(1), cache_strides(k_cache), page_table.stride(0), page_table.stride(1),
                            compress_ratio, static_cast<float>(divisor));
                    } else {
                        mqa_paged_score_mmac_four_scheduled_kernel<16><<<grid, 256, 0, stream>>>(
                            q.data_ptr<at::BFloat16>(), k_cache.data_ptr<at::BFloat16>(),
                            page_table.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(),
                            query_positions.data_ptr<int64_t>(), sequence_lengths.data_ptr<int32_t>(),
                            logits.data_ptr<float>(), visible.data_ptr<int32_t>(), q.size(0), columns,
                            k_cache.size(0), k_cache.size(1), page_table.size(1), page_table.size(0),
                            q.stride(0), q.stride(1), cache_strides(k_cache), page_table.stride(0), page_table.stride(1),
                            compress_ratio, static_cast<float>(divisor));
                    }
                } else if (k_cache.size(1) == 800) {
                    // Real-model compressed-K page size. PageSize is a multiple of 16,
                    // so the existing UniformPage subtile assumption is unchanged; the
                    // constant lets the compiler strength-reduce page_size div/mod.
                    if (use_packed) {
                        // ceil(tiles/G)*G <= ceil(tiles/32)*32 for G<=32, so this launch
                        // is bounded by the grid the enclosing condition already checked.
                        constexpr int kPage800ColumnGroup = 4;
                        const int64_t p800_groups =
                            (((columns + 255) / 256) + kPage800ColumnGroup - 1) / kPage800ColumnGroup;
                        const dim3 p800_grid(checked_grid_extent(
                            query_groups * p800_groups * kPage800ColumnGroup));
                        // Both element offsets the kernel forms must fit in uint32.
                        const auto p800_ks = cache_strides(k_cache);
                        const bool p800_narrow =
                            k_cache.size(0) <= (int64_t(2147483647) - 800 * p800_ks.token) / p800_ks.block &&
                            q.size(0) <= int64_t(2147483647) / columns;
                        if (p800_narrow) {
                            mqa_paged_score_mmac_single_scheduled_kernel<800, 4, kPage800ColumnGroup, true><<<p800_grid, 256, 0, stream>>>(
                                q.data_ptr<at::BFloat16>(), k_cache.data_ptr<at::BFloat16>(),
                                page_table.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(),
                                query_positions.data_ptr<int64_t>(), sequence_lengths.data_ptr<int32_t>(),
                                logits.data_ptr<float>(), visible.data_ptr<int32_t>(), q.size(0), columns,
                                k_cache.size(0), k_cache.size(1), page_table.size(1), page_table.size(0),
                                q.stride(0), q.stride(1), cache_strides(k_cache), page_table.stride(0), page_table.stride(1),
                                compress_ratio, static_cast<float>(divisor));
                            C10_CUDA_KERNEL_LAUNCH_CHECK();
                            return {logits, visible};
                        }
                        mqa_paged_score_mmac_single_scheduled_kernel<800, 4, kPage800ColumnGroup><<<p800_grid, 256, 0, stream>>>(
                            q.data_ptr<at::BFloat16>(), k_cache.data_ptr<at::BFloat16>(),
                            page_table.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(),
                            query_positions.data_ptr<int64_t>(), sequence_lengths.data_ptr<int32_t>(),
                            logits.data_ptr<float>(), visible.data_ptr<int32_t>(), q.size(0), columns,
                            k_cache.size(0), k_cache.size(1), page_table.size(1), page_table.size(0),
                            q.stride(0), q.stride(1), cache_strides(k_cache), page_table.stride(0), page_table.stride(1),
                            compress_ratio, static_cast<float>(divisor));
                    } else {
                        auto launch_four = [&](auto select_only) {
                            mqa_paged_score_mmac_four_scheduled_kernel<800, decltype(select_only)::value><<<grid, 256, 0, stream>>>(
                                q.data_ptr<at::BFloat16>(), k_cache.data_ptr<at::BFloat16>(),
                                page_table.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(),
                                query_positions.data_ptr<int64_t>(), sequence_lengths.data_ptr<int32_t>(),
                                logits.data_ptr<float>(), visible.data_ptr<int32_t>(), q.size(0), columns,
                                k_cache.size(0), k_cache.size(1), page_table.size(1), page_table.size(0),
                                q.stride(0), q.stride(1), cache_strides(k_cache), page_table.stride(0), page_table.stride(1),
                                compress_ratio, static_cast<float>(divisor));
                        };
                        if (select_prefill) launch_four(std::true_type{});
                        else launch_four(std::false_type{});
                    }
                } else {
                    if (use_packed) {
                        mqa_paged_score_mmac_single_scheduled_kernel<3200, 4><<<grid, 256, 0, stream>>>(
                            q.data_ptr<at::BFloat16>(), k_cache.data_ptr<at::BFloat16>(),
                            page_table.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(),
                            query_positions.data_ptr<int64_t>(), sequence_lengths.data_ptr<int32_t>(),
                            logits.data_ptr<float>(), visible.data_ptr<int32_t>(), q.size(0), columns,
                            k_cache.size(0), k_cache.size(1), page_table.size(1), page_table.size(0),
                            q.stride(0), q.stride(1), cache_strides(k_cache), page_table.stride(0), page_table.stride(1),
                            compress_ratio, static_cast<float>(divisor));
                    } else {
                        mqa_paged_score_mmac_four_scheduled_kernel<3200><<<grid, 256, 0, stream>>>(
                            q.data_ptr<at::BFloat16>(), k_cache.data_ptr<at::BFloat16>(),
                            page_table.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(),
                            query_positions.data_ptr<int64_t>(), sequence_lengths.data_ptr<int32_t>(),
                            logits.data_ptr<float>(), visible.data_ptr<int32_t>(), q.size(0), columns,
                            k_cache.size(0), k_cache.size(1), page_table.size(1), page_table.size(0),
                            q.stride(0), q.stride(1), cache_strides(k_cache), page_table.stride(0), page_table.stride(1),
                            compress_ratio, static_cast<float>(divisor));
                    }
                }
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                return {logits, visible};
              }
            }
            const dim3 grid(checked_grid_extent((q.size(0) + 3) / 4), checked_grid_extent((columns + 255) / 256));
            mqa_paged_score_mmac_rows_kernel<<<grid, 256, 0, stream>>>(
                q.data_ptr<at::BFloat16>(), k_cache.data_ptr<at::BFloat16>(),
                page_table.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(),
                query_positions.data_ptr<int64_t>(), sequence_lengths.data_ptr<int32_t>(),
                logits.data_ptr<float>(), visible.data_ptr<int32_t>(), q.size(0), columns,
                k_cache.size(0), k_cache.size(1), page_table.size(1), page_table.size(0),
                q.stride(0), q.stride(1), cache_strides(k_cache), page_table.stride(0), page_table.stride(1),
                compress_ratio, static_cast<float>(divisor));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return {logits, visible};
          }
        }
        const int tile_columns = q.size(0) == 1 ? 64 : 256;
        const int64_t tiles = (columns + tile_columns - 1) / tile_columns;
        auto launch = [&](auto selector_mode, auto page800_mode) {
            constexpr bool live = decltype(selector_mode)::value;
            constexpr bool page800 = decltype(page800_mode)::value;
            // Keep enough CTAs for a long replay even when M is small.
            const int64_t grid_y = live && !page800 ? std::min(tiles, (2048 + q.size(0) - 1) / q.size(0)) : tiles;
            const dim3 grid(checked_grid_extent(q.size(0)), checked_grid_extent(grid_y));
            mqa_paged_score_mmac_kernel<live, page800><<<grid, 256, 0, stream>>>(
                q.data_ptr<at::BFloat16>(), k_cache.data_ptr<at::BFloat16>(),
                page_table.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(),
                query_positions.data_ptr<int64_t>(), sequence_lengths.data_ptr<int32_t>(),
                logits.data_ptr<float>(), visible.data_ptr<int32_t>(), q.size(0), columns,
                k_cache.size(0), k_cache.size(1), page_table.size(1), page_table.size(0), q.stride(0),
                q.stride(1), cache_strides(k_cache), page_table.stride(0), page_table.stride(1),
                compress_ratio, static_cast<float>(divisor), tile_columns, selector_topk);
        };
        if (selector_topk && q.size(0) == 1 && k_cache.size(1) == 800 && columns >= 32767)
            launch(std::true_type{}, std::true_type{});
        else if (selector_topk) launch(std::true_type{}, std::false_type{});
        else launch(std::false_type{}, std::false_type{});
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {logits, visible};
    }
    mqa_paged_score_generic_kernel<<<checked_grid_extent(q.size(0) * ((columns + 63) / 64)), 64, 0, stream>>>(
        q.data_ptr<at::BFloat16>(), k_cache.data_ptr<at::BFloat16>(),
        page_table.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(),
        query_positions.data_ptr<int64_t>(), sequence_lengths.data_ptr<int32_t>(),
        logits.data_ptr<float>(), visible.data_ptr<int32_t>(), columns, q.size(1), q.size(2),
        k_cache.size(0), k_cache.size(1), page_table.size(1), page_table.size(0), q.stride(0),
        q.stride(1), q.stride(2), cache_strides(k_cache), page_table.stride(0),
        page_table.stride(1), compress_ratio, static_cast<float>(divisor));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {logits, visible};
}

std::vector<at::Tensor>
mqa_paged_score(const at::Tensor &q, const at::Tensor &k_cache, const at::Tensor &page_table,
                const at::Tensor &token_to_req, const at::Tensor &query_positions,
                const at::Tensor &sequence_lengths, int64_t compress_ratio,
                c10::optional<int64_t> num_columns, c10::optional<double> score_scale) {
    const double divisor = qsa_paged_detail::validate_score_inputs(
        q, k_cache, page_table, token_to_req, query_positions, sequence_lengths, compress_ratio, score_scale);
    int64_t columns;
    if (num_columns) {
        TORCH_CHECK(*num_columns >= 0, "num_columns must be non-negative");
        columns = *num_columns;
    } else {
        TORCH_CHECK(!k_cache.size(1) ||
                    page_table.size(1) <= std::numeric_limits<int64_t>::max() / k_cache.size(1),
                    "num_columns exceeds int64");
        columns = page_table.size(1) * k_cache.size(1);
    }
    return qsa_paged_detail::score_validated(
        q, k_cache, page_table, token_to_req, query_positions, sequence_lengths, compress_ratio, columns, divisor, !score_scale.has_value());
}
