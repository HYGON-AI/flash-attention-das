// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_GFX938_BHSD_LAUNCH_H
#define PAGED_ATTENTION_GFX938_BHSD_LAUNCH_H

#include "paged_attention_bhsd_dynamic.h"

// Host-side dispatch for the gfx938 BHSD native E4M3 path.
//
// Tier conditions and launch parameters are kept one for one. The original
// implementation used four nested switches (HEADSIZE_SWITCH,
// Output_Type_SWITCH, Input_Type_SWITCH, BOOL_SWITCH) to turn D, dtype, wide
// and fuse into compile-time values. Here they are template parameters
// already (query rows per KV head == REUSE_KV_TIMES), so all four layers are
// gone, and the compact / structural / dynamic_whole choice likewise moves
// from run time to compile time.
namespace pa_gfx938
{
namespace bhsd
{

template <typename scalar_t,
          typename cache_t,
          bool is_e4m3,
          int HEAD_SIZE,
          int HEAD_SIZE_V,
          int REUSE_KV_TIMES,
          int LAYOUT>
inline bool launch_direct(Paged_attention_kernel_params p,
                          int num_cus,
                          int workspace_partitions,
                          cudaStream_t stream)
{
    // Covers BHSD, native E4M3 KV, BF16/FP16 output (Q in the same type as the
    // output), D == D_v in {64, 128, 192, 256}, at most 64 rows per KV head.
    constexpr bool SUPPORTED = is_e4m3 &&
        std::is_same<cache_t, uint8_t>::value &&
        sizeof(scalar_t) == 2 &&
        LAYOUT == PA_LAYOUT_BHSD &&
        HEAD_SIZE == HEAD_SIZE_V &&
        (HEAD_SIZE == 64 || HEAD_SIZE == 128 || HEAD_SIZE == 192 || HEAD_SIZE == 256) &&
        REUSE_KV_TIMES <= 64;
    if constexpr (!SUPPORTED)
    {
        return false;
    }
    else
    {
        if (!DefaultScale<HEAD_SIZE>::matches(p)) return false;
        // The native path supports neither alibi nor attention sinks.
        if (p.alibi_slopes != nullptr || p.s_aux_ptr != nullptr) return false;
        if (p.out_tmp == nullptr) return false;
        if (!direct_operands_aligned(p, sizeof(cache_t), sizeof(scalar_t))) return false;

        constexpr int S = 4;          // waves per CTA
        constexpr int STAGE = 2;      // V tiles staged in LDS per round
        constexpr int D = HEAD_SIZE;
        // Rows sharing one KV head (query head x MTP token). Groups wider than
        // 16 rows use two 16-row MMAC tiles per CTA; wider ones are split
        // across CTAs.
        constexpr int GROUP_ROWS = REUSE_KV_TIMES;
        constexpr bool WIDE = GROUP_ROWS > 16;
        constexpr int MW = WIDE ? 2 : 1;
        constexpr int ROW_GROUPS = DIVIDE_ROUND_UP(GROUP_ROWS, WIDE ? 32 : 16);
        constexpr bool IS_BF16 = std::is_same<scalar_t, uint16_t>::value;
        // Small groups are combined directly by the last CTA. Large ones keep a
        // separate parallel combine so a single CTA does not become the
        // bottleneck.
        constexpr bool FUSE_WANTED = GROUP_ROWS <= 4;
        // The smaller D is, the more the combine weighs: give each partition more
        // chunks to cut partial output and combine traffic.
        constexpr int MIN_CHUNKS = FUSE_WANTED ? (D == 128 ? 8 : 4) : 2;

        const int batch = p.batch;
        const int num_heads = p.num_heads;              // mtp included
        const int num_kv_heads = p.num_kv_heads;
        const int num_q_heads = num_heads / p.mtp;      // kernel wants this without mtp
        const int base_ctas = batch * num_kv_heads * ROW_GROUPS;
        const int budget_ctas = pa_budget_batch(batch) * num_kv_heads * ROW_GROUPS;
        // One wave of CTAs gives enough parallelism; more only adds partial
        // output and combine traffic.
        const int one_wave_parts = MAX_T(1, num_cus / budget_ctas);

        auto *out_ptr = static_cast<scalar_t *>(p.out);
        auto *out_tmp = static_cast<scalar_t *>(p.out_tmp);
        const auto *q_ptr = static_cast<const scalar_t *>(p.q);
        const auto *k_ptr = static_cast<const uint8_t *>(p.k_cache);
        const auto *v_ptr = static_cast<const uint8_t *>(p.v_cache);
        const dim3 combine_grid(num_heads, batch);

        // ---- D = 128, 48 rows per group, BF16/E4M3: dynamic whole-page path -
        constexpr bool DYN_WHOLE = D == 128 && GROUP_ROWS == 48 && IS_BF16 && is_e4m3;
        if constexpr (DYN_WHOLE)
        {
            constexpr int DMW = 3;
            constexpr int smem = lds_bytes(S, STAGE, DMW, 128);
            const int temp_parts = 2 * one_wave_parts;
            if (temp_parts > workspace_partitions) return false;
            const dim3 grid(num_kv_heads * ROW_GROUPS, one_wave_parts, batch);
            if (p.print_param)
            {
                printf("PA_BHSD_FP8_938 dynamic_whole [1], MW [%d], grid [%d] [%d] [%d], "
                       "temp_parts [%d], one_wave_parts [%d], smem [%d]\n",
                       DMW, grid.x, grid.y, grid.z, temp_parts, one_wave_parts, smem);
            }
            pa_bhsd_fp8_dynamic_whole<DMW><<<grid, dim3(256), smem, stream>>>(
                out_ptr, out_tmp, q_ptr, k_ptr, v_ptr,
                p.block_tables, p.seq_lens, num_q_heads, num_kv_heads, p.mtp, ROW_GROUPS,
                p.max_num_blocks_per_seq, p.q_stride, p.k_block_stride, p.v_block_stride,
                temp_parts, one_wave_parts, MIN_CHUNKS, nullptr);
            if (temp_parts <= 64)
            {
                pa_bhsd_fp8_combine_column_waves<scalar_t, 128, true>
                    <<<combine_grid, dim3(256), 0, stream>>>(
                        out_ptr, out_tmp, p.seq_lens, temp_parts, one_wave_parts,
                        num_heads, MIN_CHUNKS);
            }
            else
            {
                pa_bhsd_fp8_dynamic_combine<scalar_t, 128>
                    <<<combine_grid, dim3(256), 0, stream>>>(
                        out_ptr, out_tmp, p.seq_lens, temp_parts, one_wave_parts,
                        num_heads, MIN_CHUNKS);
            }
            return true;
        }
        else
        {
            // ---- Main path: one of compact / bf16red / plain ----------------
            // Only the measured BF16/E4M3 wide-row-group instances have a
            // compact entry.
            constexpr bool CAN_COMPACT = MW == 2 && !FUSE_WANTED &&
                (D == 128 || D == 256) && is_e4m3 && IS_BF16;
            constexpr bool COMPACT = CAN_COMPACT && D == 256 && GROUP_ROWS == 48;
            constexpr bool STRUCTURAL_TYPE = !FUSE_WANTED &&
                (D == 128 || D == 256) && is_e4m3 && IS_BF16;
            constexpr bool STRUCTURAL = STRUCTURAL_TYPE && GROUP_ROWS != 48;

            const int parts = one_wave_parts * ((COMPACT || (STRUCTURAL && MW == 2)) ? 2 : 1);
            if (parts > workspace_partitions) return false;

            constexpr int HIER_MAIN = S * STAGE * 2048 +
                (D * MW > 256 ? 16 * MW * (D + 16) : 0);
            constexpr int HIER_EPILOGUE = 2 * S * 16 * MW * 4 + 64 +
                S * 16 * (128 + 4) * sizeof(scalar_t);
            constexpr int HIER_SMEM = HIER_MAIN > HIER_EPILOGUE ? HIER_MAIN : HIER_EPILOGUE;
            constexpr int SELECTED_SMEM = STRUCTURAL ? HIER_SMEM
                : (COMPACT ? lds_bytes(S, STAGE, MW, D, true) : lds_bytes(S, STAGE, MW, D));

            // The fused combine needs a block of ticket counters. The pool is
            // cached per (device, stream) and returns nullptr during graph
            // capture, where only the separate combine is possible. So even
            // though FUSE is a compile-time tier, the false instance is still
            // required.
            int *counters = nullptr;
            bool fuse = false;
            // In paged_attention_common.h the counter pool is visible only to
            // the host compilation and to the gfx936 device pass, so acquire it
            // on the host pass only: the device pass merely instantiates both
            // FUSE variants and never runs the host logic.
#if !defined(__HIP_DEVICE_COMPILE__)
            if constexpr (FUSE_WANTED)
            {
                if (base_ctas <= DIRECT_COMBINE_MAX_GROUPS)
                {
                    int device = 0;
                    if (cudaGetDevice(&device) != cudaSuccess) return false;
                    counters = reinterpret_cast<int *>(direct_combine_counters(device, stream));
                }
                fuse = counters != nullptr;
            }
#endif

            auto launch_main = [&]<bool FUSE>() {
                const int smem = FUSE
                    ? MAX_T(SELECTED_SMEM, (16 + 16 * MW * parts) * 4) : SELECTED_SMEM;
                const dim3 grid(num_kv_heads * ROW_GROUPS, parts, batch);
                if (p.print_param)
                {
                    printf("PA_BHSD_FP8_938 D [%d], group_rows [%d], MW [%d], row_groups [%d], "
                           "batch [%d], mtp [%d], num_kv_heads [%d], parts [%d], "
                           "grid [%d] [%d] [%d], one_wave_parts [%d], min_chunks [%d], "
                           "fuse [%d], compact [%d], structural [%d], smem [%d]\n",
                           D, GROUP_ROWS, MW, ROW_GROUPS, batch, p.mtp, num_kv_heads, parts,
                           grid.x, grid.y, grid.z, one_wave_parts, MIN_CHUNKS,
                           static_cast<int>(FUSE), static_cast<int>(COMPACT),
                           static_cast<int>(STRUCTURAL), smem);
                }
                if constexpr (COMPACT)
                {
                    pa_bhsd_fp8_compact<scalar_t, scalar_t, is_e4m3, D, MW, S, STAGE, FUSE>
                        <<<grid, dim3(S * WARP_SIZE), smem, stream>>>(
                            out_ptr, out_tmp, q_ptr, k_ptr, v_ptr,
                            p.block_tables, p.seq_lens, num_q_heads, num_kv_heads, p.mtp,
                            ROW_GROUPS, p.max_num_blocks_per_seq, p.q_stride,
                            p.k_block_stride, p.v_block_stride, parts, one_wave_parts,
                            MIN_CHUNKS, counters);
                }
                else if constexpr (STRUCTURAL)
                {
                    pa_bhsd_fp8_bf16red<scalar_t, scalar_t, is_e4m3, D, MW, S, STAGE, FUSE>
                        <<<grid, dim3(S * WARP_SIZE), smem, stream>>>(
                            out_ptr, out_tmp, q_ptr, k_ptr, v_ptr,
                            p.block_tables, p.seq_lens, num_q_heads, num_kv_heads, p.mtp,
                            ROW_GROUPS, p.max_num_blocks_per_seq, p.q_stride,
                            p.k_block_stride, p.v_block_stride, parts, one_wave_parts,
                            MIN_CHUNKS, counters);
                }
                else
                {
                    pa_bhsd_fp8<scalar_t, scalar_t, is_e4m3, D, MW, S, STAGE, FUSE>
                        <<<grid, dim3(S * WARP_SIZE), smem, stream>>>(
                            out_ptr, out_tmp, q_ptr, k_ptr, v_ptr,
                            p.block_tables, p.seq_lens, num_q_heads, num_kv_heads, p.mtp,
                            ROW_GROUPS, p.max_num_blocks_per_seq, p.q_stride,
                            p.k_block_stride, p.v_block_stride, parts, one_wave_parts,
                            MIN_CHUNKS, counters);
                }
            };

            if (fuse) launch_main.template operator()<true>();
            else launch_main.template operator()<false>();

            // With MW > 1 a separate combine is still needed even when fused.
            if ((!fuse || MW > 1) && parts > 1)
            {
                if constexpr ((D == 128 || D == 256) && is_e4m3 && IS_BF16)
                {
                    if (parts <= 64)
                    {
                        pa_bhsd_fp8_combine_column_waves<scalar_t, D>
                            <<<combine_grid, dim3(256), 0, stream>>>(
                                out_ptr, out_tmp, p.seq_lens, parts, one_wave_parts,
                                num_heads, MIN_CHUNKS);
                        return true;
                    }
                    if (parts <= 128)
                    {
                        pa_bhsd_fp8_combine_column_waves128<scalar_t, D>
                            <<<combine_grid, dim3(256), 0, stream>>>(
                                out_ptr, out_tmp, p.seq_lens, parts, one_wave_parts,
                                num_heads, MIN_CHUNKS);
                        return true;
                    }
                }
                pa_bhsd_fp8_combine<scalar_t, D><<<combine_grid, dim3(256), 0, stream>>>(
                    out_ptr, out_tmp, p.seq_lens, parts, one_wave_parts,
                    num_heads, MIN_CHUNKS);
            }
            return true;
        }
    }
}

} // namespace bhsd
} // namespace pa_gfx938

#endif // PAGED_ATTENTION_GFX938_BHSD_LAUNCH_H
