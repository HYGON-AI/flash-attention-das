// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

// Paged, weight-free multi-head query / single-head key scoring.
// H4/D128 uses MMAC. Long prefills share K across 16 rows in registers
// or 64 rows via LDS. Short request groups use four rows per block.
#include "qsa_paged_score_internal.h"

#include <vector>
#include <type_traits>

namespace {

using sparse_attention_detail::CacheStrides;

constexpr int kMqaScheduleColumnGroup = 4;
constexpr int kOneTileColumnGroup = 32;
// Narrow matrices on a one-tile page need more query blocks for occupancy.
constexpr int kOneTileMaxRegisterTiles = 48;

// Length comes from int32 metadata. Cap the inclusive position before adding one,
// including for an int64 sentinel above the last token.
__device__ __forceinline__ int64_t visible_groups(
    int64_t position, int64_t length, int64_t ratio) {
    return (min(position, length - 1) + 1) / ratio;
}

// One row per CTA. Four waves reuse Q while covering 64 or 256 columns.
// M=1 keeps the narrower grid so a long prefix still exposes enough CTAs.
template<bool SelectOnly>
__global__ __launch_bounds__(256) void mqa_paged_score_mmac_kernel(
    const at::BFloat16 *q, const at::BFloat16 *k, const int32_t *table, const int32_t *requests,
    const int64_t *positions, const int32_t *lengths, float *logits, int32_t *visible, int64_t rows,
    int64_t columns, int64_t pages, int64_t page_size, int64_t table_width, int64_t num_requests,
    int64_t qs0, int64_t qs1, CacheStrides ks, int64_t ts0, int64_t ts1, int64_t ratio,
    float divisor, int tile_columns, int selector_topk) {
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
            if (g == 0 && column < count && column < columns && column / page_size < table_width)
                page = table[request * ts0 + (column / page_size) * ts1];
            page = __shfl(page, r, 64);
            const int natural_page = __shfl(page, lane / 4, 64);
            const bool key_valid = natural_page >= 0 && natural_page < pages;
            const int64_t kb = key_valid ? static_cast<int64_t>(natural_page) * ks.block +
                                               ((start + lane / 4) % page_size) * ks.token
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
                const int output_page = __shfl(page, g + e * 4, 64);
                if (r == 0 && output_column < columns)
                    logits[row * columns + output_column] =
                        output_page >= 0 && output_page < pages ? sum / divisor : -INFINITY;
            }
        }
        if constexpr (!SelectOnly) break;
        if (tile_start + int64_t(gridDim.y) * tile_columns >= min(count, columns)) break;
    }
}

// A 16-column MMAC subtile can cross one page boundary. Keep both
// physical IDs because the input load and output store have different
// lane permutations and either page may be missing.
struct MqaPageSpan {
    int first, second;
    uint32_t offset, left;

    __device__ __forceinline__ int page(uint32_t col) const {
        return col < left ? first : second;
    }
    __device__ __forceinline__ uint32_t token(uint32_t col) const {
        return col < left ? offset + col : col - left;
    }
};

__device__ __forceinline__ MqaPageSpan mqa_page_span(
    const int32_t* table, int request, int64_t ts0, int64_t ts1, int64_t table_width,
    int64_t start, int64_t limit, uint32_t page_size) {
    const int lane = threadIdx.x % 64;
    const uint32_t logical = uint32_t(start) / page_size;
    const uint32_t offset = uint32_t(start) - logical * page_size;
    const uint32_t left = page_size - offset;
    int page = -1;
    if (lane == 0 && start < limit && logical < table_width)
        page = table[request * ts0 + int64_t(logical) * ts1];
    if (lane == 1 && left < 16 && start + left < limit && logical + 1 < table_width)
        page = table[request * ts0 + int64_t(logical + 1) * ts1];
    const int page0 = __shfl(page, 0, 64);
    const int page1 = __shfl(page, 1, 64);
    return {page0, page1, offset, left};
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
        MqaPageSpan span;
        int page = -1;
        if constexpr (OptimizeStore && !UniformPage) {
            span = mqa_page_span(table, request, ts0, ts1, table_width,
                                 start, min(int64_t(max_count), columns), page_size);
        } else if constexpr (UniformPage) {
            const uint32_t logical = uint32_t(start) / uint32_t(page_size);
            if (start < max_count && start < columns && logical < table_width)
                page = table[request * ts0 + int64_t(logical) * ts1];
        } else {
            const int64_t column = start + r;
            if (g == 0 && column < max_count && column < columns && column / page_size < table_width)
                page = table[request * ts0 + (column / page_size) * ts1];
            page = __shfl(page, r, 64);
        }
        const int natural_page = UniformPage ? page :
            (OptimizeStore ? span.page(lane / 4) : __shfl(page, lane / 4, 64));
        int64_t token;
        if constexpr (UniformPage) token = uint32_t(start) % uint32_t(page_size) + lane / 4;
        else if constexpr (OptimizeStore) token = span.token(lane / 4);
        else token = (start + lane / 4) % page_size;
        const bool key_valid = natural_page >= 0 && natural_page < pages;
        const int64_t kb = key_valid ? int64_t(natural_page) * ks.block + token * ks.token : 0;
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
            const int output_page = UniformPage ? page : span.page(g + e * 4);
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

// All waves inspect the same immutable request IDs. A wave vote avoids
// a shared flag and keeps the result uniform across the block's barriers.
template<int Rows>
__device__ __forceinline__ bool same_request(const int32_t* requests, int64_t first, int64_t rows) {
    static_assert(Rows <= 64);
    const int lane = threadIdx.x % 64;
    const int64_t row = first + lane;
    return !__any(lane < Rows && row < rows && requests[row] != requests[first]);
}

// GroupRows == 0 covers the original four-query grid. When a scheduled
// group contains different requests, only its four-row subgroups reach
// the MMAC body here. This avoids serial work on interleaved requests.
template<int GroupRows = 0, bool SelectOnly = false, bool Aligned = false, int ColumnGroup = 1>
__global__ __launch_bounds__(256) void mqa_paged_score_mmac_rows_kernel(
    const at::BFloat16 *q, const at::BFloat16 *k, const int32_t *table, const int32_t *requests,
    const int64_t *positions, const int32_t *lengths, float *logits, int32_t *visible, int64_t rows,
    int64_t columns, int64_t pages, int64_t page_size, int64_t table_width, int64_t num_requests,
    int64_t qs0, int64_t qs1, CacheStrides ks, int64_t ts0, int64_t ts1, int64_t ratio,
    float divisor) {
    constexpr bool scheduled = GroupRows != 0;
    constexpr bool boundary = GroupRows > 4;
    constexpr bool OneTile = ColumnGroup == kOneTileColumnGroup;
    static_assert(ColumnGroup == 1 || GroupRows == 4);
    uint32_t group = blockIdx.x / ColumnGroup;
    if constexpr (GroupRows == 4 && !OneTile) {
        // Visit four query stripes together. Interleaved requests can reuse
        // the same K tile before eviction. This is a bijection, independent
        // of the request IDs (including padding and graph replay).
        // Swap bits [1:0] and [6:5], placing groups 0, 32, 64, 96
        // next to each other. Swapping twice is identity, so an incomplete
        // stripe can leave out-of-range pairs untouched without padding.
        constexpr uint32_t mask = 3u, shift = 5;
        const uint32_t bits = (group ^ (group >> shift)) & mask;
        const uint32_t peer = group ^ bits ^ (bits << shift);
        if (peer < gridDim.x / ColumnGroup) group = peer;
    }
    const int64_t first = int64_t(group) * 4;
    const int64_t start = int64_t(blockIdx.y) * ColumnGroup + blockIdx.x % ColumnGroup;
    if constexpr (OneTile) {
        static_assert(GroupRows == 4 && Aligned);
        page_size = 16;
    }
    if constexpr (GroupRows == 4) {
        if (start * 256 >= columns) return;
    }
    if constexpr (boundary) {
        if (same_request<GroupRows>(requests, first / GroupRows * GroupRows, rows)) return;
    }
    bool uniform = true;
#pragma unroll
    for (int j = 1; j < 4; ++j)
        if (first + j < rows && requests[first + j] != requests[first]) uniform = false;
    // Most scheduled groups need no repair. Amortize their request check
    // across four column tiles while leaving the regular four-row grid intact.
    const int64_t end = boundary ? (columns + 255) / 256 : start + 1;
    for (int64_t tile = start; tile < end; tile += gridDim.y) {
        if (uniform) {
            mqa_paged_score_mmac_rows<4, 4, scheduled, Aligned, SelectOnly>(q,k,table,requests,positions,lengths,logits,visible,
                first,tile,rows,columns,pages,page_size,table_width,num_requests,qs0,qs1,ks,ts0,ts1,ratio,divisor);
        } else {
            // Different requests cannot share K. Give each wave its own query;
            // no cross-wave barrier or reduction is used in this fallback.
            const int64_t row = first + threadIdx.x / 64;
            if (row < rows)
                mqa_paged_score_mmac_rows<1, 1, scheduled, Aligned, SelectOnly>(q,k,table,requests,positions,lengths,logits,visible,
                    row,tile,rows,columns,pages,page_size,table_width,num_requests,qs0,qs1,ks,ts0,ts1,ratio,divisor);
        }
        if constexpr (!boundary) break;
    }
}

// Several independent 16-row MMAC accumulators reuse each loaded K operand.
// Each packet contains four queries; each query still has its own four heads.
template<int Packets, bool MultiRequest = false, bool SelectOnly = false>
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
        const auto span = mqa_page_span(table, request, ts0, ts1, table_width,
                                        start, min(int64_t(max_count), columns), page_size);
        const int natural_page = span.page(lane / 4);
        const bool key_valid = natural_page >= 0 && natural_page < pages;
        const int64_t kb = key_valid ? int64_t(natural_page) * ks.block +
                                       int64_t(span.token(lane / 4)) * ks.token : 0;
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
            const int output_page = span.page(g + e * 4);
            float value = active[packet] && selected_column < count[packet] &&
                          output_page >= 0 && output_page < pages
                ? scores[packet][e] / divisor : -INFINITY;
            const int source = 16 * (lane % 4) + 4 * (lane / 16) + (lane % 16) / 4;
            value = __shfl(value, source, 64);
            const int64_t output_row = first + packet * 4 + lane / 16;
            const int64_t output_column = start + lane % 16;
            if (output_row < rows && output_column < columns) {
                logits[output_row * columns + output_column] = value;
            }
        }
    }
}

// Four waves each own 16 queries. Stage 64 x 128 BF16 keys in LDS once
// per step. The request is uniform within this block, including tail rows.
template<bool MultiRequest, bool SelectOnly>
__device__ __forceinline__ void mqa_paged_score_lds64(
    const at::BFloat16 *q, const at::BFloat16 *k, const int32_t *table, const int32_t *requests,
    const int64_t *positions, const int32_t *lengths, float *logits, int32_t *visible,
    int64_t first_cta, int64_t tile_index, int64_t rows, int64_t columns, int64_t pages,
    uint32_t page_size, int64_t table_width, int64_t num_requests, int64_t qs0,
    int64_t qs1, CacheStrides ks, int64_t ts0, int64_t ts1, float divisor) {
    using namespace sparse_attention_detail::mmac;
    const int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    const int r = lane % 16, g = lane / 16;
    __shared__ Vec8 lds_k[4][64][4];
    __shared__ uint8_t lds_k_valid[64];
    __shared__ int32_t smem_wave_max[4];
    const int request = MultiRequest ? __builtin_amdgcn_readfirstlane(requests[first_cta]) : 0;
    const bool valid_request = request >= 0 && request < num_requests;
    const int64_t length = valid_request ? lengths[request] : int64_t(0);
    const int64_t wave_first = first_cta + wave * 16;

    int32_t count[4];
    bool active[4];
    int32_t wave_max_count = 0;
#pragma unroll
    for (int packet = 0; packet < 4; ++packet) {
        const int64_t row = wave_first + packet * 4 + r / 4;
        const bool exists = row < rows;
        active[packet] = exists && valid_request && (MultiRequest || requests[row] == request);
        const int64_t signed_count = exists
            ? visible_groups(positions[row], active[packet] ? length : 0, 4) : int64_t(0);
        count[packet] = static_cast<int32_t>(max(signed_count, int64_t(0)));
#pragma unroll
        for (int j = 0; j < 4; ++j)
            wave_max_count = max(wave_max_count, __shfl(count[packet], j * 4, 64));
        if (tile_index == 0 && g == 0 && r % 4 == 0 && exists)
            visible[row] = static_cast<int32_t>(signed_count);
    }

    if (lane == 0) smem_wave_max[wave] = wave_max_count;
    __syncthreads();
    const int32_t cta_max_count = max(
        max(smem_wave_max[0], smem_wave_max[1]),
        max(smem_wave_max[2], smem_wave_max[3]));

    const int64_t tile_start = tile_index * 256;
    if constexpr (SelectOnly) {
        if (cta_max_count <= 512 || tile_start >= cta_max_count) return;
    }
    const Vec8 zero = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    Vec8 query[4][4];
#pragma unroll
    for (int packet = 0; packet < 4; ++packet) {
        const int64_t row = wave_first + packet * 4 + r / 4;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            query[packet][i] = active[packet]
                ? load8(q + row * qs0 + (r % 4) * qs1 + i * 32 + g * 8) : zero;
    }

    const int nat_col = lane / 4;
    const int nat_seg = lane % 4;
    const int k_col = wave * 16 + nat_col;
    const int k_lds_slot = nat_seg ^ (k_col & 3);
    const int e_sel = r % 4;
    const int out_sub_col = g + e_sel * 4;
    const int transpose_src = 16 * (lane % 4) + 4 * (lane / 16) + (lane % 16) / 4;
    const int out_lane_row = lane / 16;
    const int out_lane_col = lane % 16;

    for (int subtile = 0; subtile < 4; ++subtile) {
        const int64_t sub_start = tile_start + subtile * 64;
        if (sub_start >= cta_max_count || sub_start >= columns || sub_start >= table_width * page_size) {
            if constexpr (SelectOnly) break;
            if (sub_start < columns) {
#pragma unroll
                for (int s = 0; s < 16; ++s) {
                    const int64_t output_row = first_cta + s * 4 + wave;
                    const int64_t output_column = sub_start + lane;
                    if (output_row < rows && output_column < columns)
                        logits[output_row * columns + output_column] = -INFINITY;
                }
            }
            continue;
        }

        // Stage 64 columns of K into LDS: each wave loads 16 contiguous columns.
        const int64_t w_start = sub_start + wave * 16;
        const auto span = mqa_page_span(table, request, ts0, ts1, table_width,
                                        w_start, min(int64_t(cta_max_count), columns), page_size);
        if (lane < 16) {
            const int p = span.page(lane);
            lds_k_valid[wave * 16 + lane] = p >= 0 && p < pages;
        }
        const int physical = span.page(nat_col);
        const uint32_t token = span.token(nat_col);
        const bool key_valid = physical >= 0 && physical < pages;
        const int64_t kb = key_valid ? int64_t(physical) * ks.block + int64_t(token) * ks.token : 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            lds_k[i][k_col][k_lds_slot] = key_valid
                ? load8(k + kb + i * 32 + nat_seg * 8) : zero;
        }
        __syncthreads();

        // Each wave computes its own 16 query rows against the shared 64 K columns.
        if (!SelectOnly || wave_max_count > 512) {
            const int read_slot = g ^ (r & 3);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int64_t col_base = sub_start + c * 16;
                if constexpr (SelectOnly) {
                    if (col_base >= wave_max_count) break;
                }
                Float4 scores[4];
#pragma unroll
                for (int packet = 0; packet < 4; ++packet) scores[packet] = Float4{0, 0, 0, 0};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const Vec8 key = lds_k[i][c * 16 + r][read_slot];
#pragma unroll
                    for (int packet = 0; packet < 4; ++packet) {
                        dot(query[packet][i].x, key.x, scores[packet]);
                        dot(query[packet][i].y, key.y, scores[packet]);
                    }
                }
                const int col_in_sub = c * 16 + out_sub_col;
                const int64_t selected_column = sub_start + col_in_sub;
                const bool col_valid = lds_k_valid[col_in_sub] != 0;
                const int64_t output_column = col_base + out_lane_col;
#pragma unroll
                for (int packet = 0; packet < 4; ++packet) {
#pragma unroll
                    for (int ee = 0; ee < 4; ++ee) {
                        float sum = fmaxf(scores[packet][ee], 0.0f);
                        sum += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(sum), 0x041f));
                        sum += __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(sum), 0x081f));
                        scores[packet][ee] = sum;
                    }
                    float value = active[packet] && col_valid && selected_column < count[packet]
                        ? scores[packet][e_sel] / divisor : -INFINITY;
                    value = __shfl(value, transpose_src, 64);
                    const int64_t output_row = wave_first + packet * 4 + out_lane_row;
                    if (output_row < rows && output_column < columns)
                        logits[output_row * columns + output_column] = value;
                }
            }
        }
        __syncthreads();
    }
}

template<int Packets, bool MultiRequest, bool SelectOnly, bool OneTile>
__global__ __launch_bounds__(256) void mqa_paged_score_mmac_single_scheduled_kernel(
    const at::BFloat16 *q, const at::BFloat16 *k, const int32_t *table, const int32_t *requests,
    const int64_t *positions, const int32_t *lengths, float *logits, int32_t *visible, int64_t rows,
    int64_t columns, int64_t pages, int64_t page_size, int64_t table_width, int64_t num_requests,
    int64_t qs0, int64_t qs1, CacheStrides ks, int64_t ts0, int64_t ts1, int64_t ratio,
    float divisor) {
    constexpr int TileColumns = 256;
    constexpr int ColumnGroup = OneTile ? kOneTileColumnGroup : kMqaScheduleColumnGroup;
    if constexpr (OneTile) page_size = 16;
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
                                          table_width * page_size);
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
        if (!same_request<Packets * 4>(requests, first, rows)) return;
    }

    if constexpr (Packets == 16) {
        mqa_paged_score_lds64<MultiRequest, SelectOnly>(
            q, k, table, requests, positions, lengths, logits, visible, first, tile_index,
            rows, columns, pages, page_size, table_width, num_requests, qs0, qs1, ks, ts0, ts1, divisor);
    } else {
        mqa_paged_score_mmac_single_request_packed<Packets, MultiRequest, SelectOnly>(
            q, k, table, requests, positions, lengths, logits, visible, first, tile_index,
            rows, columns, pages, page_size, table_width, num_requests, qs0, qs1, ks, ts0, ts1, divisor);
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
        const int64_t rows = q.size(0), requests = page_table.size(0), page = k_cache.size(1);
        const bool schedulable = compress_ratio == 4 && columns <= INT32_MAX &&
                                 qsa_paged_detail::runtime_score_page(page);
        const bool long_prefill = schedulable && columns >= kLongPrefillColumns;
        // On small, heavily interleaved decode batches the one-row grid
        // keeps more useful work in flight than the scheduled four-row grid.
        const bool can_pack = rows >= 64 && requests <= rows / 16;
        if (rows >= 128 || (long_prefill && can_pack)) {
            hipDeviceProp_t props{};
            C10_HIP_CHECK(hipGetDeviceProperties(&props, q.get_device()));
            const std::string arch(props.gcnArchName);
            const bool gfx92a = arch.compare(0, 6, "gfx92a") == 0;
            const bool gfx938_select = arch.compare(0, 6, "gfx938") == 0 &&
                selector_topk == 512 && default_scale && long_prefill;
            const bool gfx936 = arch.compare(0, 6, "gfx936") == 0;
            if (gfx936 || (gfx92a && rows >= 128) || gfx938_select) {
                // A large row batch amortizes the scheduled kernel on shorter prefixes.
                const bool prefill = long_prefill || (gfx936 && schedulable && rows >= 512 && columns >= 4096);
                const int64_t tiles = (columns + 255) / 256;
                const int64_t groups4 = (rows + 3) / 4;
                auto launch = [&](auto kernel, int64_t x, int64_t y = 1) {
                    const dim3 grid(checked_grid_extent(x), checked_grid_extent(y));
                    kernel<<<grid, 256, 0, stream>>>(
                        q.data_ptr<at::BFloat16>(), k_cache.data_ptr<at::BFloat16>(),
                        page_table.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(),
                        query_positions.data_ptr<int64_t>(), sequence_lengths.data_ptr<int32_t>(),
                        logits.data_ptr<float>(), visible.data_ptr<int32_t>(), rows, columns,
                        k_cache.size(0), page, page_table.size(1), requests, q.stride(0), q.stride(1),
                        cache_strides(k_cache), page_table.stride(0), page_table.stride(1),
                        compress_ratio, static_cast<float>(divisor));
                    C10_CUDA_KERNEL_LAUNCH_CHECK();
                };
                // Choose per workspace chunk. A one-tile page needs no intra-page
                // division. Keep the wider column grouping for these short rows
                // and for mixed requests, where a repair launch costs more.
                const bool direct = page == 16;
                const bool multi = requests > 1;
                const bool four = multi && (direct || gfx92a || !can_pack);
                // With at most three 64-row blocks and a narrow matrix,
                // register reuse exposes more independent work than LDS.
                const bool narrow = !multi && page % 16 == 0 && tiles <= 40 && rows <= 192;
                const bool lds = !narrow && !four && !gfx92a && rows >= 128 && requests <= rows / 64 &&
                                 (!direct || tiles > kOneTileMaxRegisterTiles);
                const int64_t width = direct && !lds ? kOneTileColumnGroup : kMqaScheduleColumnGroup;
                const int64_t padded = ((tiles + width - 1) / width) * width;
                const int64_t groups = lds ? (rows + 63) / 64 : (rows + 15) / 16;
                const bool fits = (four || groups <= props.maxGridSize[0] / padded) &&
                    (!multi || (groups4 <= props.maxGridSize[0] / (four ? width : 1) &&
                                tiles <= props.maxGridSize[1]));
                if (!prefill || !fits) {
                    launch(mqa_paged_score_mmac_rows_kernel<>, groups4, tiles);
                    return {logits, visible};
                }
                auto schedule = [&](auto select_only) {
                    constexpr bool Live = decltype(select_only)::value;
                    auto packed = [&](auto group) {
                        constexpr int Rows = decltype(group)::value;
                        if constexpr (Rows > 4) {
                            if (!multi) {
                                launch(mqa_paged_score_mmac_single_scheduled_kernel<Rows / 4, false, Live, false>,
                                       groups * padded);
                                return;
                            }
                            launch(mqa_paged_score_mmac_single_scheduled_kernel<Rows / 4, true, Live, false>,
                                   groups * padded);
                        }
                        // Groups of four run directly or repair mixed 16/64-row packets.
                        // When each four-row block typically serves a separate
                        // request, group aligned columns to reuse page metadata.
                        if (Rows == 4 && page % 16 == 0 && requests >= groups4) {
                            launch(mqa_paged_score_mmac_rows_kernel<4, Live, true, kMqaScheduleColumnGroup>,
                                   groups4 * kMqaScheduleColumnGroup, padded / kMqaScheduleColumnGroup);
                            return;
                        }
                        const int64_t y = Rows == 4 ? tiles : padded / kMqaScheduleColumnGroup;
                        if (page % 16 == 0)
                            launch(mqa_paged_score_mmac_rows_kernel<Rows, Live, true>, groups4, y);
                        else
                            launch(mqa_paged_score_mmac_rows_kernel<Rows, Live, false>, groups4, y);
                    };
                    if (lds) packed(std::integral_constant<int, 64>{});
                    else if (direct && multi)
                        launch(mqa_paged_score_mmac_rows_kernel<4, Live, true, kOneTileColumnGroup>, groups4 * width, padded / width);
                    else if (direct)
                        launch(mqa_paged_score_mmac_single_scheduled_kernel<4, false, Live, true>, groups * padded);
                    else if (four) packed(std::integral_constant<int, 4>{});
                    else packed(std::integral_constant<int, 16>{});
                };
                if (selector_topk == 512) schedule(std::true_type{});
                else schedule(std::false_type{});
                return {logits, visible};
            }
        }
        const int tile_columns = q.size(0) == 1 ? 64 : 256;
        const int64_t tiles = (columns + tile_columns - 1) / tile_columns;
        auto launch = [&](auto selector_mode) {
            constexpr bool live = decltype(selector_mode)::value;
            // Keep enough CTAs for a long replay even when M is small.
            const int64_t grid_y = live ? std::min(tiles, (2048 + q.size(0) - 1) / q.size(0)) : tiles;
            const dim3 grid(checked_grid_extent(q.size(0)), checked_grid_extent(grid_y));
            mqa_paged_score_mmac_kernel<live><<<grid, 256, 0, stream>>>(
                q.data_ptr<at::BFloat16>(), k_cache.data_ptr<at::BFloat16>(),
                page_table.data_ptr<int32_t>(), token_to_req.data_ptr<int32_t>(),
                query_positions.data_ptr<int64_t>(), sequence_lengths.data_ptr<int32_t>(),
                logits.data_ptr<float>(), visible.data_ptr<int32_t>(), q.size(0), columns,
                k_cache.size(0), k_cache.size(1), page_table.size(1), page_table.size(0), q.stride(0),
                q.stride(1), cache_strides(k_cache), page_table.stride(0), page_table.stride(1),
                compress_ratio, static_cast<float>(divisor), tile_columns, selector_topk);
        };
        if (selector_topk) launch(std::true_type{});
        else launch(std::false_type{});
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
