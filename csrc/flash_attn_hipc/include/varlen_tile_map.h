// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <hip/hip_runtime.h>

namespace flash {
struct VarlenTile {
    int batch;
    int block;
};

struct FwdTile {
    int batch;
    int head;
    int block;
};

// P(b) = floor(cu[b] / TileRows) + b is strictly increasing, including
// empty sequences. P(b+1)-P(b) covers ceil(length[b]/TileRows), with at
// most one extra tile. Existing per-sequence bounds checks reject that tile.
template<int TileRows>
__host__ __device__ __forceinline__ int compact_varlen_tile_count(int total, int batches) {
    static_assert(TileRows > 0);
    return total / TileRows + batches;
}

template<int TileRows>
__host__ __device__ __forceinline__ VarlenTile compact_varlen_tile(
        const int* cu, int batches, int tile) {
    int lo = 0, hi = batches;
    while (lo + 1 < hi) {
        const int mid = lo + (hi - lo) / 2;
        const int first = cu[mid] / TileRows + mid;
        if (first <= tile) lo = mid;
        else hi = mid;
    }
    return {lo, tile - (cu[lo] / TileRows + lo)};
}

// Both grids use the same logical coordinates. Causal pairing is handled by
// the caller only for the rectangular grid.
template<int TileRows, bool CompactVarlen, bool Lpt, typename Params>
__device__ __forceinline__ FwdTile fwd_tile(const Params& p) {
    if constexpr (CompactVarlen) {
        const auto tile = compact_varlen_tile<TileRows>(p.cu_seqlens_q, p.b, blockIdx.x);
        return {tile.batch, int(blockIdx.y), tile.block};
    } else {
        return {int(Lpt ? blockIdx.y : blockIdx.z),
                int(Lpt ? blockIdx.x : blockIdx.y),
                int(Lpt ? gridDim.z - 1 - blockIdx.z : blockIdx.x)};
    }
}

// Scheduling depends on Q lengths and the selected tile, not head dimension,
// head count, dtype or attention features handled by the normal compute path.
template<int TileRows, typename Params>
inline bool use_compact_varlen_fwd_grid(const Params& p) {
    if (p.b <= 0 || p.total_q <= 0 || p.cu_seqlens_q == nullptr ||
        p.cu_seqlens_k == nullptr || !p.is_seqlens_k_cumulative ||
        p.attn_mask != nullptr || p.padding_mask != nullptr ||
        p.seqused_q != nullptr || p.seqused_k != nullptr ||
        p.leftpad_k != nullptr || p.block_table != nullptr) return false;
    const long long compact_q = compact_varlen_tile_count<TileRows>(p.total_q, p.b);
    return (long long)p.b * ((p.seqlen_q + TileRows - 1) / TileRows) >= 2 * compact_q;
}

// Backward keeps its measured BF16 D32 MHA policy. Forward scheduling uses
// use_compact_varlen_fwd_grid above and is independent of these restrictions.
template<typename Params>
inline bool use_d32_compact_varlen_grid(const Params& p) {
    if (p.d != 32 || p.d_value != 32 || p.layout != 1 ||
        p.b <= 0 || p.total_q <= 0 || p.total_k <= 0 ||
        p.cu_seqlens_q == nullptr || p.cu_seqlens_k == nullptr ||
        !p.is_seqlens_k_cumulative || p.is_causal || p.p_dropout != 1.f ||
        p.window_size_left >= 0 || p.window_size_right >= 0 || p.softcap != 0.f ||
        p.alibi_slopes_ptr != nullptr || p.attn_mask != nullptr ||
        p.padding_mask != nullptr || p.seqused_q != nullptr || p.seqused_k != nullptr ||
        p.leftpad_k != nullptr || p.block_table != nullptr) return false;
    const long long compact_q = compact_varlen_tile_count<128>(p.total_q, p.b);
    const long long compact_k = compact_varlen_tile_count<128>(p.total_k, p.b);
    return (long long)p.b * ((p.seqlen_q + 127) / 128) >= 2 * compact_q &&
           (long long)p.b * ((p.seqlen_k + 127) / 128) >= 2 * compact_k;
}
} // namespace flash
