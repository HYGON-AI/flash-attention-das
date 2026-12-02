// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_GFX936_POLICY_H
#define PAGED_ATTENTION_GFX936_POLICY_H

#include "../paged_attention_common.h"
#include "../paged_attention_macros.h"
#include "../paged_attention_structs.h"

// Scheduling for the gfx936 BHSD path: the device's SIMD count, the Q reuse
// bucket, and the direct FP8 page configuration (ring depth, CTAs per CU).
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
namespace pa_gfx936 {

// Configuration shared by BHSD and BSHD on the FP8 KV direct-load path; ENABLED is
// supplied per layout with the head sizes that layout covers.
//  K: in QK's B operand a lane (n = lane & 15, g = lane >> 4) needs the contiguous
//     channels of token 4n+i, so every lane loads the g-th 16 bytes of that token
//     within each 64-channel group directly, with no ds_permute. One such group
//     (4 tokens x 16 bytes) is called a K chunk.
//  V: lane n holds CH = HEAD_SIZE_V / 16 contiguous channels and, inside every
//     16-token tile, four consecutive tokens - exactly the token order of PV's B
//     operand, so no LDS transpose is needed. Column n of acc_o's q-th tile maps to
//     channel CH * n + q, and the epilogue restores the channel order when writing
//     to LDS.
//  E5M2 is a truncated FP16, so putting the byte into FP16's high 8 bits is already
//  exact; PV therefore uses FP16 mmac (with deferred rescaling P stays within 256).
//  K chunks and V tiles use K_AHEAD / V_AHEAD register slots as a prefetch ring:
//  the next data is issued as soon as a slot is consumed, and past the end of the
//  current page it prefetches the same warp's next page, hiding the inter-page
//  memory latency.
// ---------------------------------------------------------------------------
template <int HEAD_SIZE, int HEAD_SIZE_V, int Mloop, bool ENABLED>
struct DirectFp8ConfigBase {
    static constexpr bool enabled = ENABLED;
    static constexpr int K_CHUNKS = HEAD_SIZE / 64;
    static constexpr int V_CH = HEAD_SIZE_V / 16;
    static constexpr int V_NW = V_CH / 4;
    // Register budget: acc_o takes Mloop * HEAD_SIZE_V / 4 VGPRs, so the larger
    // the size the fewer prefetch slots are left.
    static constexpr int ACC_VGPRS = Mloop * HEAD_SIZE_V / 4;
    // With HEAD_SIZE == 192 (3 chunks) the slot count must divide 3, so a medium
    // size uses 3.
    static constexpr int K_AHEAD = ACC_VGPRS >= 128 ? 1 : (ACC_VGPRS >= 64 ? (K_CHUNKS < 2 ? K_CHUNKS : (K_CHUNKS % 2 == 0 ? 2 : K_CHUNKS)) : K_CHUNKS);
    static constexpr int V_AHEAD = ACC_VGPRS >= 128 ? 1 : (ACC_VGPRS >= 64 ? 2 : 4);
    static_assert(!enabled || (K_CHUNKS % K_AHEAD == 0 && 4 % V_AHEAD == 0), "ring slots must repeat per page");
    // Blocks per CU: when the MMA work per page (Mloop * HEAD_SIZE) is large, two
    // blocks are co-resident so that MMA overlaps the other block's memory access
    // and decoding.
    static constexpr int CTAS_PER_CU = (Mloop * HEAD_SIZE / 128) < 1 ? 1 : ((Mloop * HEAD_SIZE / 128) > 2 ? 2 : (Mloop * HEAD_SIZE / 128));
};

// Work decomposition of the direct-load path, shared by the main and the combine
// kernel and depending only on the page count and the partition cap:
//  when there are too few pages for every warp to own one (pages < 4 * P), row-split
//  mode is used: the block's four warps share a single page, every block gets at
//  least one page, and the number of parallel blocks reaches up to four times that
//  of regular mode.
//  Otherwise every warp takes its own page: the pages per warp are settled first and
//  only the partitions needed to reach that count are kept, which cuts blocks,
//  partial output and combine cost while leaving the critical path unchanged.
//  Because balanced_seq_len_tile = CTAS_PER_CU * CU count / (batch * kv_heads *
//  q_tiles), taking slice_cap = balanced_seq_len_tile / CTAS_PER_CU partitions keeps
//  the block count within the CU count.
//  Row-split applies only while the block count stays within the CU count and a
//  block holds at most two pages; beyond that the per-warp page pipeline of regular
//  mode is more efficient.

namespace bhsd {

static inline int get_reusekv(int qhead, int kv_head)
{
    if (qhead > kv_head * 48) return 64;
    if (qhead > kv_head * 32) return 48;
    if (qhead > kv_head * 24) return 32;
    if (qhead > kv_head * 16) return 24;
    if (qhead > kv_head * 8) return 16;
    if (qhead > kv_head * 4) return 8;
    return 4;
}

// This layout supports 64/128/256, but not 192.
template <int HEAD_SIZE, int HEAD_SIZE_V, int Mloop>
struct DirectFp8Config
    : DirectFp8ConfigBase<HEAD_SIZE, HEAD_SIZE_V, Mloop,
                          (HEAD_SIZE == 64 || HEAD_SIZE == 128 || HEAD_SIZE == 256) &&
                          (HEAD_SIZE_V == 64 || HEAD_SIZE_V == 128 || HEAD_SIZE_V == 256)> {};

} // namespace bhsd

// The imported path scales QK by a fixed 1/sqrt(D) and ignores device Q/K/V
// scale tensors, so a caller that supplies either stays on the generic kernel.
template <int D>
struct DefaultScale
{
    static_assert(D == 64 || D == 128 || D == 192 || D == 256,
                  "gfx936 BHSD supports head sizes 64, 128, 192 and 256");
    static constexpr float value = D == 64 ? 0.125f
        : (D == 128 ? 0.0883883476f : (D == 192 ? 0.0721687836f : 0.0625f));
    __host__ __device__ __forceinline__ static bool matches(const Paged_attention_kernel_params &p)
    {
        return p.scale == value && p.q_scale == nullptr &&
            p.k_scale == nullptr && p.v_scale == nullptr;
    }
};

// 16-byte buffer loads: the K/V base addresses and per-page strides must be 16-byte
// aligned, and Q/O are read and written in 16 bytes as well.
__host__ __forceinline__ inline bool direct_operands_aligned(
    const Paged_attention_kernel_params &p, int kv_element_bytes, int out_element_bytes)
{
    auto aligned = [](const void *q) { return (reinterpret_cast<uintptr_t>(q) & 15u) == 0; };
    return aligned(p.out) && aligned(p.out_tmp) && aligned(p.q) &&
        aligned(p.k_cache) && aligned(p.v_cache) &&
        (static_cast<int64_t>(p.k_block_stride) * kv_element_bytes) % 16 == 0 &&
        (static_cast<int64_t>(p.v_block_stride) * kv_element_bytes) % 16 == 0 &&
        (static_cast<int64_t>(p.q_stride) * out_element_bytes) % 16 == 0;
}
} // namespace pa_gfx936
#endif

#endif // PAGED_ATTENTION_GFX936_POLICY_H
