// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_PV_GEMM_CUSTOM_H
#define PAGED_ATTENTION_PV_GEMM_CUSTOM_H

#include "paged_attention.h"

#if defined(__gfx936__)
#include "gfx936/paged_attention_custom_e5m2_pv.h"
#endif

template <typename query_t,
          typename cache_t,
          int Mloop,
          int HEAD_SIZE_V,
          int BLOCK_SIZE,
          int NUM_KV_TOKENS_PER_LOAD,
          bool is_query_fp16,
          int STAGES,
          bool is_kv_fp8 = false,
          bool is_e4m3 = false>
__device__ __forceinline__ void pv_gemm_custom_prefetch_v_mmac_b16(const cache_t *v_ptr,
                                                                   float4_t s_reg[Mloop][BLOCK_SIZE / 16],
                                                                   float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                                   int block_idx,
                                                                   int valid_seqlen_kv)
{
    using queryx4_t = __attribute__((__vector_size__(4 * sizeof(query_t)))) query_t;

    queryx4_t p_reg[Mloop][BLOCK_SIZE / 16];
    // fp32 -> fp16
    for (int m = 0; m < Mloop; m++)
    {
        for (int i = 0; i < (BLOCK_SIZE / 16); i++)
        {
            query_t tmp_vale;
            from_float(tmp_vale, (s_reg[m][i])[0]);
            (p_reg[m][i])[0] = tmp_vale;
            from_float(tmp_vale, (s_reg[m][i])[1]);
            (p_reg[m][i])[1] = tmp_vale;
            from_float(tmp_vale, (s_reg[m][i])[2]);
            (p_reg[m][i])[2] = tmp_vale;
            from_float(tmp_vale, (s_reg[m][i])[3]);
            (p_reg[m][i])[3] = tmp_vale;
        }
    }
    // 每个 warp 处理一个 block_page
    // v_cache 每个 warp 一次加载 64x32
    // p 矩阵每个线程持有 4 个连续的元素, 对应的 v 每个线程 持有同一列的4个连续数据
    int stage_id = 0;
    // 假设 NUM_KV_TOKENS_PER_LOAD = 64, 则[4][2], [4] 代表加载 64 行, [2] 代表加载 32 列
    using v_stage_t = std::conditional_t<is_kv_fp8, uint8x4_t, queryx4_t>;
    v_stage_t v_reg[NUM_KV_TOKENS_PER_LOAD / 16][STAGES * 2];
    // 此处假设 STAGES = 2
    // v global -> lds 预取
    int v_tile = 0;
    int lane_id = threadIdx.x % WARP_SIZE;
    // 0-3, 4-7 线程连续 global->register, 下方通过bpermute 转成 mmac 需要的布局
    int v_g2r_row = lane_id & 3;  // 0, 1, 2, 3
    int v_g2r_col = lane_id >> 2; // 0-15
    {
        const cache_t *v_tile_ptr = v_ptr + v_tile * 32 * BLOCK_SIZE;
        for (int i = 0; i < NUM_KV_TOKENS_PER_LOAD / 16; i++)
        {
            for (int j = 0; j < 2; j++)
            {
                const cache_t *cur_v_ptr = v_tile_ptr + i * 16 + v_g2r_row * 4 + (j * 16 + v_g2r_col) * BLOCK_SIZE;
                if constexpr (is_kv_fp8)
                {
                    v_reg[i][stage_id * 2 + j] = *reinterpret_cast<const uint8x4_t *>(cur_v_ptr);
                }
                else
                {
                    v_reg[i][stage_id * 2 + j] = *reinterpret_cast<const queryx4_t *>(cur_v_ptr);
                }
            }
        }
    }

    // 切换到第二个buffer
    stage_id ^= 1;

// Keep accumulator and ping-pong buffer indices constant after inlining.
#pragma unroll
    for (v_tile = 1; v_tile < (HEAD_SIZE_V / 32); v_tile++)
    {
        const cache_t *v_tile_ptr = v_ptr + v_tile * 32 * BLOCK_SIZE;
        // 取下一份数据
        for (int i = 0; i < NUM_KV_TOKENS_PER_LOAD / 16; i++)
        {
            for (int j = 0; j < 2; j++)
            {
                const cache_t *cur_v_ptr = v_tile_ptr + i * 16 + v_g2r_row * 4 + (j * 16 + v_g2r_col) * BLOCK_SIZE;
                if constexpr (is_kv_fp8)
                {
                    v_reg[i][stage_id * 2 + j] = *reinterpret_cast<const uint8x4_t *>(cur_v_ptr);
                }
                else
                {
                    v_reg[i][stage_id * 2 + j] = *reinterpret_cast<const queryx4_t *>(cur_v_ptr);
                }
            }
        }
        // 此时有 2 * (NUM_KV_TOKENS_PER_LOAD / 16) * 2 buffer_loadx2 指令 on air
        // 等待 前 (NUM_KV_TOKENS_PER_LOAD / 16) * 2 个指令完成, 并进行 mmac

        // TODO 屏蔽后 sgpr溢出 待分析
        inline_wait_vmcnt((NUM_KV_TOKENS_PER_LOAD / 16) * 2);

        // 切换到 计算索引
        stage_id ^= 1;

        // 假设 NUM_KV_TOKENS_PER_LOAD = 64, 此时加载了 global v 的 64 行
        // 对应到 P 矩阵的 64 列, 当前 仅考虑 BLOCK_SIZE = 64 的场景
        // 若 BLOCK_SIZE = 128, 则 需要写另外的逻辑 加载 global v 的后64 行, 并与 P 的后 64 列对应进行mmac
        // Decode and permute each V fragment once, then reuse it across query tiles.
        for (int j = 0; j < (NUM_KV_TOKENS_PER_LOAD / 16); j++)
        {
            queryx4_t v_fragment0;
            queryx4_t v_fragment1;
            if constexpr (is_kv_fp8)
            {
                v_fragment0 = decode_fp8x4_to_b16x4<queryx4_t, query_t, is_e4m3>(v_reg[j][stage_id * 2 + 0]);
                v_fragment1 = decode_fp8x4_to_b16x4<queryx4_t, query_t, is_e4m3>(v_reg[j][stage_id * 2 + 1]);
            }
            else
            {
                v_fragment0 = v_reg[j][stage_id * 2 + 0];
                v_fragment1 = v_reg[j][stage_id * 2 + 1];
            }

            // v 边界处理
            int token_idx = block_idx * BLOCK_SIZE + j * 16 + v_g2r_row * 4;
            for (int i = 0; i < 4; i++)
            {
                if ((token_idx + i) >= valid_seqlen_kv)
                {
                    v_fragment0[i] = 0;
                    v_fragment1[i] = 0;
                }
            }

            {
                // permute
                int *temp_ptr0 = reinterpret_cast<int *>(&(v_fragment0));
                int *temp_ptr1 = reinterpret_cast<int *>(&(v_fragment1));
                for (int j = 0; j < 2; j++)
                {
                    int index = (((lane_id & 3) << 4) + (lane_id >> 2)) << 2;
                    int res0 = __builtin_amdgcn_ds_permute(index, temp_ptr0[j]);
                    int res1 = __builtin_amdgcn_ds_permute(index, temp_ptr1[j]);
                    temp_ptr0[j] = res0;
                    temp_ptr1[j] = res1;
                }
            }

#pragma unroll
            for (int m = 0; m < Mloop; m++)
            {
                // p 在需要的时候再构造, 减少 temp_p_reg 的生存时间
                queryx4_t temp_p_reg = {(p_reg[m][0])[j], (p_reg[m][1])[j], (p_reg[m][2])[j], (p_reg[m][3])[j]};
                builtin_amdgcn_mmac<queryx4_t, is_query_fp16>(temp_p_reg, v_fragment0, acc_o[m][(v_tile - 1) * 2 + 0]);
                builtin_amdgcn_mmac<queryx4_t, is_query_fp16>(temp_p_reg, v_fragment1, acc_o[m][(v_tile - 1) * 2 + 1]);
            }
        }
    }
    // 最后待计算的 buffer id
    int last_stage_id = stage_id ^ 1;

    // TODO 屏蔽后 sgpr溢出 待分析
    inline_wait_vmcnt(0);

    // The final prefetched tile uses the same V-fragment reuse.
    for (int j = 0; j < (NUM_KV_TOKENS_PER_LOAD / 16); j++)
    {
        queryx4_t v_fragment0;
        queryx4_t v_fragment1;
        if constexpr (is_kv_fp8)
        {
            v_fragment0 = decode_fp8x4_to_b16x4<queryx4_t, query_t, is_e4m3>(v_reg[j][last_stage_id * 2 + 0]);
            v_fragment1 = decode_fp8x4_to_b16x4<queryx4_t, query_t, is_e4m3>(v_reg[j][last_stage_id * 2 + 1]);
        }
        else
        {
            v_fragment0 = v_reg[j][last_stage_id * 2 + 0];
            v_fragment1 = v_reg[j][last_stage_id * 2 + 1];
        }

        // v 边界处理
        int token_idx = block_idx * BLOCK_SIZE + j * 16 + v_g2r_row * 4;
        for (int i = 0; i < 4; i++)
        {
            if ((token_idx + i) >= valid_seqlen_kv)
            {
                v_fragment0[i] = 0;
                v_fragment1[i] = 0;
            }
        }

        {
            // permute
            int *temp_ptr0 = reinterpret_cast<int *>(&(v_fragment0));
            int *temp_ptr1 = reinterpret_cast<int *>(&(v_fragment1));
            for (int j = 0; j < 2; j++)
            {
                int index = (((lane_id & 3) << 4) + (lane_id >> 2)) << 2;
                int res0 = __builtin_amdgcn_ds_permute(index, temp_ptr0[j]);
                int res1 = __builtin_amdgcn_ds_permute(index, temp_ptr1[j]);
                temp_ptr0[j] = res0;
                temp_ptr1[j] = res1;
            }
        }

#pragma unroll
        for (int m = 0; m < Mloop; m++)
        {
            queryx4_t temp_p_reg = {(p_reg[m][0])[j], (p_reg[m][1])[j], (p_reg[m][2])[j], (p_reg[m][3])[j]};
            builtin_amdgcn_mmac<queryx4_t, is_query_fp16>(
                temp_p_reg, v_fragment0, acc_o[m][((HEAD_SIZE_V / 32) - 1) * 2 + 0]);
            builtin_amdgcn_mmac<queryx4_t, is_query_fp16>(
                temp_p_reg, v_fragment1, acc_o[m][((HEAD_SIZE_V / 32) - 1) * 2 + 1]);
        }
    }

    // TODO BLOCK_SIZE = 128 支持
    // half4_t temp_p_reg = {(p_reg[m][4])[j], (p_reg[m][5])[j], (p_reg[m][6])[j], (p_reg[m][7])[j]};
    return;
}

template <int Mloop, int HEAD_SIZE_V, int BLOCK_SIZE, int NUM_KV_TOKENS_PER_LOAD, int STAGES, bool is_e4m3 = false>
__device__ __forceinline__ void pv_gemm_custom_prefetch_v_mmac_b8(const uint8_t *v_ptr,
                                                                  float4_t s_reg[Mloop][BLOCK_SIZE / 16],
                                                                  float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                                  int block_idx,
                                                                  int valid_seqlen_kv)
{
    intx2 p_reg[Mloop][BLOCK_SIZE / 32];
    // fp32 -> fp8
    // 和 fp32 -> b16 不同, 此处直接构造 fp8_mmac 布局数据
    for (int m = 0; m < Mloop; m++)
    {
        for (int i = 0; i < (BLOCK_SIZE / 32); i++)
        {
            (p_reg[m][i])[0] = to_f8_from_f32<is_e4m3>(
                (s_reg[m][0])[i * 2 + 0], (s_reg[m][1])[i * 2 + 0], (s_reg[m][2])[i * 2 + 0], (s_reg[m][3])[i * 2 + 0]);
            (p_reg[m][i])[1] = to_f8_from_f32<is_e4m3>(
                (s_reg[m][0])[i * 2 + 1], (s_reg[m][1])[i * 2 + 1], (s_reg[m][2])[i * 2 + 1], (s_reg[m][3])[i * 2 + 1]);
        }
    }
    // 每个 warp 处理一个 block_page
    // v_cache 每个 warp 一次加载 64x32
    // p 矩阵每个线程持有 4 个连续的元素, 对应的 v 每个线程 持有同一列的4个连续数据
    int stage_id = 0;
    // 假设 NUM_KV_TOKENS_PER_LOAD = 64, 则[4][2], [4] 代表加载 64 行, [2] 代表加载 32 列
    uint8x4_t v_reg[NUM_KV_TOKENS_PER_LOAD / 16][STAGES * 2];
    // 此处假设 STAGES = 2
    // v global -> lds 预取
    int v_tile = 0;
    int lane_id = threadIdx.x % WARP_SIZE;
    // 0-3, 4-7 线程连续 global->register, 下方通过bpermute 转成 mmac 需要的布局
    int v_g2r_row = lane_id & 3;  // 0, 1, 2, 3
    int v_g2r_col = lane_id >> 2; // 0-15
    {
        const uint8_t *v_tile_ptr = v_ptr + v_tile * 32 * BLOCK_SIZE;
        for (int i = 0; i < NUM_KV_TOKENS_PER_LOAD / 16; i++)
        {
            for (int j = 0; j < 2; j++)
            {
                const uint8_t *cur_v_ptr = v_tile_ptr + i * 16 + v_g2r_row * 4 + (j * 16 + v_g2r_col) * BLOCK_SIZE;
                v_reg[i][stage_id * 2 + j] = *reinterpret_cast<const uint8x4_t *>(cur_v_ptr);
            }
        }
    }

    // 切换到第二个buffer
    stage_id ^= 1;

// Keep accumulator and ping-pong buffer indices constant after inlining.
#pragma unroll
    for (v_tile = 1; v_tile < (HEAD_SIZE_V / 32); v_tile++)
    {
        const uint8_t *v_tile_ptr = v_ptr + v_tile * 32 * BLOCK_SIZE;
        // 取下一份数据
        for (int i = 0; i < NUM_KV_TOKENS_PER_LOAD / 16; i++)
        {
            for (int j = 0; j < 2; j++)
            {
                const uint8_t *cur_v_ptr = v_tile_ptr + i * 16 + v_g2r_row * 4 + (j * 16 + v_g2r_col) * BLOCK_SIZE;
                v_reg[i][stage_id * 2 + j] = *reinterpret_cast<const uint8x4_t *>(cur_v_ptr);
            }
        }
        // 此时有 2 * (NUM_KV_TOKENS_PER_LOAD / 16) * 2 buffer_loadx2 指令 on air
        // 等待 前 (NUM_KV_TOKENS_PER_LOAD / 16) * 2 个指令完成, 并进行 mmac

        // TODO 屏蔽后 sgpr溢出 待分析
        inline_wait_vmcnt((NUM_KV_TOKENS_PER_LOAD / 16) * 2);

        // 切换到 计算索引
        stage_id ^= 1;

        // 假设 NUM_KV_TOKENS_PER_LOAD = 64, 此时加载了 global v 的 64 行
        // 对应到 P 矩阵的 64 列, 当前 仅考虑 BLOCK_SIZE = 64 的场景
        // 若 BLOCK_SIZE = 128, 则 需要写另外的逻辑 加载 global v 的后64 行, 并与 P 的后 64 列对应进行mmac
        // Decode and permute each V fragment once, then reuse it across query tiles.
        for (int j = 0; j < (NUM_KV_TOKENS_PER_LOAD / 32); j++)
        {
            uint8x8_t v_fragment0;
            uint8x8_t v_fragment1;
            // uint8x4_t v_reg[NUM_KV_TOKENS_PER_LOAD / 16][STAGES * 2];
            int *tmp_v0_ptr = reinterpret_cast<int *>(&(v_fragment0));
            int *tmp_v1_ptr = reinterpret_cast<int *>(&(v_fragment1));

            tmp_v0_ptr[0] = __builtin_bit_cast(int, v_reg[2 * j + 0][stage_id * 2 + 0]);
            tmp_v0_ptr[1] = __builtin_bit_cast(int, v_reg[2 * j + 1][stage_id * 2 + 0]);
            tmp_v1_ptr[0] = __builtin_bit_cast(int, v_reg[2 * j + 0][stage_id * 2 + 1]);
            tmp_v1_ptr[1] = __builtin_bit_cast(int, v_reg[2 * j + 1][stage_id * 2 + 1]);

            // v 边界处理
            if ((block_idx + 1) * BLOCK_SIZE > valid_seqlen_kv)
            {
                int token_idx = block_idx * BLOCK_SIZE + j * 32 + v_g2r_row * 4;
                for (int i = 0; i < 4; i++)
                {
                    if ((token_idx + i) >= valid_seqlen_kv)
                    {
                        v_fragment0[0 + i] = 0;
                        v_fragment1[0 + i] = 0;
                    }
                }
                token_idx += 16;
                for (int i = 0; i < 4; i++)
                {
                    if ((token_idx + i) >= valid_seqlen_kv)
                    {
                        v_fragment0[4 + i] = 0;
                        v_fragment1[4 + i] = 0;
                    }
                }
            }

            {
                // permute
                int *temp_ptr0 = reinterpret_cast<int *>(&(v_fragment0));
                int *temp_ptr1 = reinterpret_cast<int *>(&(v_fragment1));
                for (int j = 0; j < 2; j++)
                {
                    int index = (((lane_id & 3) << 4) + (lane_id >> 2)) << 2;
                    int res0 = __builtin_amdgcn_ds_permute(index, temp_ptr0[j]);
                    int res1 = __builtin_amdgcn_ds_permute(index, temp_ptr1[j]);
                    temp_ptr0[j] = res0;
                    temp_ptr1[j] = res1;
                }
            }

#pragma unroll
            for (int m = 0; m < Mloop; m++)
            {
                // p 已经按照 mmac 布局构造
                builtin_amdgcn_mmac_fp8<is_e4m3>(
                    p_reg[m][j], __builtin_bit_cast(intx2, v_fragment0), acc_o[m][(v_tile - 1) * 2 + 0]);
                builtin_amdgcn_mmac_fp8<is_e4m3>(
                    p_reg[m][j], __builtin_bit_cast(intx2, v_fragment1), acc_o[m][(v_tile - 1) * 2 + 1]);
            }
        }
    }
    // 最后待计算的 buffer id
    int last_stage_id = stage_id ^ 1;

    // TODO 屏蔽后 sgpr溢出 待分析
    inline_wait_vmcnt(0);

    // The final prefetched tile uses the same V-fragment reuse.
    for (int j = 0; j < (NUM_KV_TOKENS_PER_LOAD / 32); j++)
    {
        uint8x8_t v_fragment0;
        uint8x8_t v_fragment1;
        // uint8x4_t v_reg[NUM_KV_TOKENS_PER_LOAD / 16][STAGES * 2];
        int *tmp_v0_ptr = reinterpret_cast<int *>(&(v_fragment0));
        int *tmp_v1_ptr = reinterpret_cast<int *>(&(v_fragment1));

        tmp_v0_ptr[0] = __builtin_bit_cast(int, v_reg[2 * j + 0][last_stage_id * 2 + 0]);
        tmp_v0_ptr[1] = __builtin_bit_cast(int, v_reg[2 * j + 1][last_stage_id * 2 + 0]);
        tmp_v1_ptr[0] = __builtin_bit_cast(int, v_reg[2 * j + 0][last_stage_id * 2 + 1]);
        tmp_v1_ptr[1] = __builtin_bit_cast(int, v_reg[2 * j + 1][last_stage_id * 2 + 1]);

        // v 边界处理
        if ((block_idx + 1) * BLOCK_SIZE > valid_seqlen_kv)
        {
            int token_idx = block_idx * BLOCK_SIZE + j * 32 + v_g2r_row * 4;
            for (int i = 0; i < 4; i++)
            {
                if ((token_idx + i) >= valid_seqlen_kv)
                {
                    v_fragment0[0 + i] = 0;
                    v_fragment1[0 + i] = 0;
                }
            }
            token_idx += 16;
            for (int i = 0; i < 4; i++)
            {
                if ((token_idx + i) >= valid_seqlen_kv)
                {
                    v_fragment0[4 + i] = 0;
                    v_fragment1[4 + i] = 0;
                }
            }
        }

        {
            // permute
            int *temp_ptr0 = reinterpret_cast<int *>(&(v_fragment0));
            int *temp_ptr1 = reinterpret_cast<int *>(&(v_fragment1));
            for (int j = 0; j < 2; j++)
            {
                int index = (((lane_id & 3) << 4) + (lane_id >> 2)) << 2;
                int res0 = __builtin_amdgcn_ds_permute(index, temp_ptr0[j]);
                int res1 = __builtin_amdgcn_ds_permute(index, temp_ptr1[j]);
                temp_ptr0[j] = res0;
                temp_ptr1[j] = res1;
            }
        }

#pragma unroll
        for (int m = 0; m < Mloop; m++)
        {
            // p 已经按照 mmac 布局构造
            builtin_amdgcn_mmac_fp8<is_e4m3>(
                p_reg[m][j], __builtin_bit_cast(intx2, v_fragment0), acc_o[m][((HEAD_SIZE_V / 32) - 1) * 2 + 0]);
            builtin_amdgcn_mmac_fp8<is_e4m3>(
                p_reg[m][j], __builtin_bit_cast(intx2, v_fragment1), acc_o[m][((HEAD_SIZE_V / 32) - 1) * 2 + 1]);
        }
    }

    // TODO BLOCK_SIZE = 128 支持
    // half4_t temp_p_reg = {(p_reg[m][4])[j], (p_reg[m][5])[j], (p_reg[m][6])[j], (p_reg[m][7])[j]};
    return;
}

template <typename query_t,
          typename cache_t,
          bool is_query_fp16,
          bool is_kv_fp8,
          bool is_e4m3,
          int LAYOUT,
          int Mloop,
          int HEAD_SIZE_V,
          int BLOCK_SIZE>
__forceinline__ __device__ void pv_gemm_custom(const cache_t *v_ptr,
                                               float4_t s_reg[Mloop][BLOCK_SIZE / 16],
                                               float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                               int block_idx,
                                               int valid_seqlen_kv)
{
#if defined(__gfx936__)
    // Use wide V loads for multi-tile BF16 queries. Fixed-page verification
    // keeps its original reduction order.
    if constexpr (is_kv_fp8 && !is_e4m3 && BLOCK_SIZE == 64 && Mloop > 1 &&
                  std::is_same<query_t, uint16_t>::value && PA_USE_FIXED_PAGE_PARTITIONS == 0)
    {
        pa_gfx936::custom::pv_e5m2<query_t, Mloop, HEAD_SIZE_V>(v_ptr, s_reg, acc_o, block_idx, valid_seqlen_kv);
        return;
    }
#endif
    if constexpr (!is_e4m3)
    {
        constexpr int NUM_KV_TOKENS_PER_LOAD = 64;
        constexpr int STAGES = 2;
        // mmac b16
        pv_gemm_custom_prefetch_v_mmac_b16<query_t,
                                           cache_t,
                                           Mloop,
                                           HEAD_SIZE_V,
                                           BLOCK_SIZE,
                                           NUM_KV_TOKENS_PER_LOAD,
                                           is_query_fp16,
                                           STAGES,
                                           is_kv_fp8,
                                           is_e4m3>(v_ptr, s_reg, acc_o, block_idx, valid_seqlen_kv);
    }
    else
    {
#if (defined(__gfx938__) || defined(__gfx92a__))
        constexpr int NUM_KV_TOKENS_PER_LOAD = 64;
        constexpr int STAGES = 2;
        // mmac b8
        pv_gemm_custom_prefetch_v_mmac_b8<Mloop, HEAD_SIZE_V, BLOCK_SIZE, NUM_KV_TOKENS_PER_LOAD, STAGES, is_e4m3>(
            v_ptr, s_reg, acc_o, block_idx, valid_seqlen_kv);
#endif
    }
}

#endif //  PAGED_ATTENTION_PV_GEMM_CUSTOM_H
