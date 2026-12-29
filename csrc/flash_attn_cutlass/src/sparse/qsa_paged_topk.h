// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project.
// Modified for FA: contiguous paged-score rows, one CTA per row, fixed Top-512.
// Derived from vLLM's ROCm sampler topKPerRowJob / topKPerRowDecode.
// The default path may break threshold ties in any order.
#pragma once

#include <hipcub/hipcub.hpp>
#include <cfloat>
#include <cstdint>
#include <type_traits>

namespace qsa_paged_topk {

constexpr int kThreads = 512;
constexpr int kTop = 512;
constexpr int kRatio = 4;
constexpr int kWidth = kTop * kRatio + kRatio - 1;
constexpr int kLongSingleRowMinBlocks = 24576;
constexpr int kBins = 2048;
constexpr int kFinal = 2048;
constexpr int kItems = kFinal / kThreads;

// Clamp before adding one so INT64_MAX and negative padding positions are safe.
// All callers pass a nonnegative sequence length.
__device__ __forceinline__ int64_t causal_length(int64_t position, int64_t length) {
    return position < 0 ? 0 : min(position, length - 1) + 1;
}

using Scan = hipcub::BlockScan<int, kThreads>;
using Sort = hipcub::BlockRadixSort<float, kThreads, kItems, int>;

using ScoreAndIdSort = hipcub::BlockRadixSort<uint64_t, kThreads, kItems>;
using GroupSort = hipcub::BlockRadixSort<int, kThreads, 1>;

template<bool Deterministic>
union Scratch {
    struct {
        Scan::TempStorage scan;
        int bins[kBins];
    } histogram;
    struct {
        int ids[kFinal];
        float scores[kFinal];
    } candidates;
    typename std::conditional_t<Deterministic, ScoreAndIdSort, Sort>::TempStorage sort;
    typename std::conditional_t<Deterministic, GroupSort, Sort>::TempStorage group_sort;
};

__device__ __forceinline__ uint32_t descending_bits(float value) {
    const uint32_t bits = __float_as_uint(value);
    return bits & 0x80000000u ? bits : ~bits & 0x7fffffffu;
}

template<int Step, bool Fine = false>
__device__ __forceinline__ uint32_t bin_index(float value) {
    if constexpr (Step == 0 && Fine) {
        // Spend more histogram bins on the nonnegative, normalized MQA scores.
        // Values outside the window share edge bins; the FP32 refinement and
        // exact final ranking preserve the ordering even for infinities.
        const uint32_t bits = __float_as_uint(value);
        if (bits & 0x80000000u) return kBins - 1;
        // Preserve eight significant mantissa bits across exponents -4..3.
        constexpr int kMantissaBits = 8;
        constexpr int kFirst = (127 - 4) << kMantissaBits;
        const int key = int(bits >> (23 - kMantissaBits));
        const int bucket = max(0, min(kBins - 1, key - kFirst));
        return uint32_t(kBins - 1 - bucket);
    } else if constexpr (Step == 0) {
        uint16_t bits = __half_as_ushort(__float2half(value));
        bits = bits & 0x8000 ? bits : ~bits & 0x7fff;
        return bits >> 5;
    } else if constexpr (Step == 1) {
        return descending_bits(value) >> 21;
    } else if constexpr (Step == 2) {
        return (descending_bits(value) >> 10) & 0x7ff;
    } else {
        return descending_bits(value) & 0x3ff;
    }
}

template<class Fn>
__device__ __forceinline__ void visit(const float* row, int count, Fn fn) {
    const int head = min(count, int((16 - (reinterpret_cast<uintptr_t>(row) & 15)) & 15) / 4);
    const int vectors = (count - head) / 4;
    const auto* aligned = reinterpret_cast<const float4*>(row + head);
    for (int i = threadIdx.x; i < vectors; i += kThreads) {
        const float4 v = aligned[i];
        const int col = head + i * 4;
        fn(v.x, col);
        fn(v.y, col + 1);
        fn(v.z, col + 2);
        fn(v.w, col + 3);
    }
    if (int(threadIdx.x) < head) fn(row[threadIdx.x], threadIdx.x);
    const int tail = head + 4 * vectors;
    if (int(threadIdx.x) < count - tail) fn(row[tail + threadIdx.x], tail + threadIdx.x);
}

struct Threshold {
    int bin;
    int size;
    int num_final;
    int num_selected;
};

template<int Step, bool Fine = false, bool Deterministic = false, bool GroupScan = false>
__device__ __forceinline__ bool refine(const float* row, int count, Scratch<Deterministic>& scratch,
                                      Threshold& state, uint32_t& pattern, int* selected) {
    constexpr int shift = Step == 2 ? 21 : Step == 3 ? 10 : 0;
    if constexpr (Step == 2) pattern = uint32_t(state.bin) << 21;
    if constexpr (Step == 3) pattern |= uint32_t(state.bin) << 10;

    auto matches = [&](float value) {
        if constexpr (shift != 0) return ((descending_bits(value) ^ pattern) >> shift) == 0;
        return true;
    };

    for (int b = threadIdx.x; b < kBins; b += kThreads) scratch.histogram.bins[b] = 0;
    __syncthreads();
    visit(row, count, [&](float value, int) {
        if (matches(value)) atomicAdd(&scratch.histogram.bins[bin_index<Step, Fine>(value)], 1);
    });
    __syncthreads();

    if constexpr (GroupScan) {
        static_assert(Step == 0 && Fine, "group scan requires first-pass fine bins");
        // The first pass only needs the cutoff. Combine four adjacent
        // bins per lane, then scan the 512 subtotals once. Unlike Step 3,
        // Step 0 never consumes the prefixes for individual bins.
        constexpr int width = kBins / kThreads;
        static_assert(kBins == width * kThreads);
        const int b = int(threadIdx.x) * width;
        int bins[width], sum = 0;
#pragma unroll
        for (int i = 0; i < width; ++i) {
            bins[i] = scratch.histogram.bins[b + i];
            sum += bins[i];
        }
        int prefix;
        Scan(scratch.histogram.scan).ExclusiveSum(sum, prefix);
        int left = kTop - prefix;
#pragma unroll
        for (int i = 0; i < width; ++i) {
            if (left > 0 && left <= bins[i]) {
                state.bin = b + i;
                state.size = bins[i];
            }
            left -= bins[i];
        }
        __syncthreads();
    } else {
        int base = state.num_selected;
        for (int start = 0; start < kBins; start += kThreads) {
            const int b = start + threadIdx.x;
            const int items = scratch.histogram.bins[b];
            int prefix, total;
            Scan(scratch.histogram.scan).ExclusiveSum(items, prefix, total);
            prefix += base;
            scratch.histogram.bins[b] = prefix;
            const bool cutoff = prefix < kTop && int64_t(prefix) + items >= kTop;
            if (cutoff) {
                state.bin = b;
                state.size = items;
            }
            if (__syncthreads_or(cutoff)) break;
            base += total;
        }
    }
    const int cutoff = state.bin;
    const bool fits = state.size <= kFinal;
    visit(row, count, [&](float value, int col) {
        if (!matches(value)) return;
        const int bin = bin_index<Step, Fine>(value);
        // A large coarse FP16 bin causes a fresh scan of the FP32 keys at step 1.
        if (bin < cutoff && (Step != 0 || fits)) {
            selected[atomicAdd(&state.num_selected, 1)] = col;
        } else if (bin == cutoff) {
            if constexpr (Step == 3) {
                if constexpr (!Deterministic) {
                    const int rank = atomicAdd(&scratch.histogram.bins[bin], 1);
                    if (rank < kTop) selected[rank] = col;
                }
            } else if (fits) {
                const int dest = atomicAdd(&state.num_final, 1);
                scratch.candidates.ids[dest] = col;
                scratch.candidates.scores[dest] = value;
            }
        }
    });
    __syncthreads();

    if constexpr (Step == 3 && Deterministic) {
        // The last bucket has a single exact FP32 key. Visit it in reverse
        // logical order so reaching K does not depend on wave scheduling.
        const uint32_t cutoff_key = pattern | uint32_t(cutoff);
        int begin = state.num_selected;
        for (int end = count; end > 0 && begin < kTop; end -= kThreads) {
            const int col = end - 1 - int(threadIdx.x);
            const int tied = col >= 0 && descending_bits(row[col]) == cutoff_key;
            int prefix, total;
            Scan(scratch.histogram.scan).ExclusiveSum(tied, prefix, total);
            if (tied && begin + prefix < kTop) selected[begin + prefix] = col;
            __syncthreads();
            begin += total;
        }
    }
    return !fits;
}

// For small batches the cutoff bin often contains just a few candidates.
// vLLM's sampler uses pairwise ranking here. Fall back to the block radix
// sort for a crowded bin, including ties in nearly constant score rows.
template<bool Deterministic>
__device__ __forceinline__ void rank_small_bin(Scratch<Deterministic>& scratch, const Threshold& state,
                                               int* selected) {
    const int i = threadIdx.x;
    if (i >= state.num_final) return;
    const float score = scratch.candidates.scores[i];
    int rank = state.num_selected;
    for (int j = 0; j < state.num_final; ++j) {
        const float other = scratch.candidates.scores[j];
        const bool wins_tie = Deterministic
            ? scratch.candidates.ids[j] > scratch.candidates.ids[i] : j < i;
        rank += (other > score) || (other == score && wins_tie);
    }
    if (rank < kTop) selected[rank] = scratch.candidates.ids[i];
}

// Put the logical group ID below the unrounded FP32 key. A zero key
// sorts after every real candidate, including scores from missing pages.
__device__ __forceinline__ uint64_t score_and_group(float score, int group) {
    return (uint64_t(~descending_bits(score)) << 32) | uint32_t(group + 1);
}

template<bool Deterministic>
__device__ __forceinline__ void rank_final_bin(Scratch<Deterministic>& scratch,
                                               const Threshold& state, int* selected) {
    if constexpr (Deterministic) {
        uint64_t keys[kItems];
#pragma unroll
        for (int i = 0; i < kItems; ++i) {
            const int idx = i * kThreads + threadIdx.x;
            keys[i] = idx < state.num_final
                ? score_and_group(scratch.candidates.scores[idx], scratch.candidates.ids[idx]) : 0;
        }
        __syncthreads();
        ScoreAndIdSort(scratch.sort).SortDescendingBlockedToStriped(keys);
#pragma unroll
        for (int i = 0; i < kItems; ++i) {
            const int rank = state.num_selected + i * kThreads + threadIdx.x;
            if (rank < kTop) selected[rank] = int(uint32_t(keys[i])) - 1;
        }
    } else {
        float values[kItems];
        int ids[kItems];
#pragma unroll
        for (int i = 0; i < kItems; ++i) {
            const int idx = i * kThreads + threadIdx.x;
            if (idx < state.num_final) {
                values[i] = scratch.candidates.scores[idx];
                // Keep visible -inf scores ahead of sort padding.
                if (values[i] == -INFINITY) values[i] = -FLT_MAX;
                ids[i] = scratch.candidates.ids[idx];
            } else {
                values[i] = -INFINITY;
                ids[i] = -1;
            }
        }
        __syncthreads();
        Sort(scratch.sort).SortDescendingBlockedToStriped(values, ids);
#pragma unroll
        for (int i = 0; i < kItems; ++i) {
            const int rank = state.num_selected + i * kThreads + threadIdx.x;
            if (rank < kTop) selected[rank] = ids[i];
        }
    }
    __syncthreads();
}

template<bool SmallBatch, bool MayRefine = false, bool Prefill = false, bool Deterministic = false, bool GroupScan = false>
__device__ __forceinline__ int select_block(const float* scores, int count) {
    if (count <= kTop) {
        return int(threadIdx.x) < count ? (Deterministic ? count - 1 - int(threadIdx.x) : int(threadIdx.x)) : -1;
    }
    __shared__ Scratch<Deterministic> scratch;
    __shared__ Threshold state;
    __shared__ int selected[kTop];
    if (threadIdx.x == 0) {
        state.num_final = 0;
        state.num_selected = 0;
    }
    __syncthreads();
    uint32_t pattern = 0;
    const bool use_fine_bins = (MayRefine && count >= kLongSingleRowMinBlocks) ||
                               (Prefill && count >= 1024);
    const bool refine_again = use_fine_bins
        ? refine<0, true, Deterministic, GroupScan>(scores, count, scratch, state, pattern, selected)
        : refine<0>(scores, count, scratch, state, pattern, selected);
    if (refine_again &&
        refine<1>(scores, count, scratch, state, pattern, selected) &&
        refine<2>(scores, count, scratch, state, pattern, selected)) {
        refine<3>(scores, count, scratch, state, pattern, selected);
    } else if (SmallBatch && state.num_final <= 96) {
        rank_small_bin(scratch, state, selected);
        __syncthreads();
    } else {
        rank_final_bin(scratch, state, selected);
    }
    int group = selected[threadIdx.x];
    if constexpr (Deterministic) {
        int item[1] = {group};
        // Sort just the K group IDs. The consumer determines the lane order.
        GroupSort(scratch.group_sort).SortDescending(item);
        group = item[0];
    }
    return group;
}

template<bool Deterministic>
static __global__ __launch_bounds__(kThreads) void select512(
        const float* logits, const int32_t* visible, int32_t* blocks, int columns) {
    const int row = blockIdx.x;
    const int count = min(columns, max(0, visible[row]));
    blocks[int64_t(row) * kTop + threadIdx.x] =
        select_block<false, false, false, Deterministic>(logits + int64_t(row) * columns, count);
}

// Each thread owns one four-token group, so no intermediate [M,512]
// buffer or separate expansion launch is needed. All bounds use live
// device metadata, including during decode graph replay.
template<bool MayRefine = false, bool Prefill = false, bool Deterministic = false, bool GroupScan = false>
static __global__ __launch_bounds__(kThreads) void select_expand_ratio4(
        const float* logits, int columns, const int32_t* requests, const int64_t* positions,
        const int32_t* lengths, int num_requests, int32_t* output, bool reader_layout) {
    const int row = blockIdx.x;
    const int req = requests[row];
    const int length = req >= 0 && req < num_requests ? max(0, lengths[req]) : 0;
    const int64_t pos = positions[row];
    // Clamp before narrowing: a large negative padding position can wrap
    // to a positive int32 in the internal scorer's visible-count output.
    const int64_t causal = causal_length(pos, length);
    const int count = int(min(causal / kRatio, int64_t(columns)));
    const int group = select_block<true, MayRefine, Prefill, Deterministic, GroupScan>(
        logits + int64_t(row) * columns, count);
    int32_t* tokens = output + int64_t(row) * kWidth;
    // The public deterministic selector is descending, including its tail.
    // A private reader buffer can keep the same selected groups and tie break
    // while placing aligned, ascending quads before the partial group.
    if (Deterministic && !reader_layout) {
        const int tail_count = int(causal % kRatio);
        const int lane = threadIdx.x;
#pragma unroll
        for (int i = 0; i < kRatio; ++i) {
            tokens[tail_count + lane * kRatio + i] = group < 0 ? -1 : group * kRatio + kRatio - 1 - i;
        }
        if (lane < kRatio - 1) {
            if (lane < tail_count) tokens[lane] = int(causal - 1 - lane);
            else tokens[kTop * kRatio + lane] = -1;
        }
        return;
    }
    const int remainder = pos < 0 ? 0 : int(pos % kRatio);
    const int tail = Deterministic ? int(causal % kRatio)
        : pos < 0 || remainder == kRatio - 1 ? 0 : remainder + 1;
    const int64_t tail_start = Deterministic ? causal - tail : pos < 0 ? 0 : pos - remainder;
    const int prefix = min(count, kTop) * kRatio;

    // The tail follows the last selected group, including short graph rows.
    auto tail_token = [&](int column) {
        const int offset = column - prefix;
        if (offset >= 0 && offset < tail && offset < int64_t(length) - tail_start) return int(tail_start + offset);
        return -1;
    };
#pragma unroll
    for (int i = 0; i < kRatio; ++i) {
        const int column = threadIdx.x * kRatio + i;
        tokens[column] = column < prefix ? group * kRatio + i : tail_token(column);
    }
    if (threadIdx.x < kRatio - 1) {
        const int column = kTop * kRatio + threadIdx.x;
        tokens[column] = tail_token(column);
    }
}

}  // namespace qsa_paged_topk
