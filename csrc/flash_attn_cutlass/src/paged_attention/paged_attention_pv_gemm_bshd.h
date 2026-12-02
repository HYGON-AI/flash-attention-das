// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_PV_GEMM_BSHD_H
#define PAGED_ATTENTION_PV_GEMM_BSHD_H

#include "paged_attention.h"

#if defined(__gfx92a__)
#include "gfx92a/paged_attention_pv_gemm.h"
#endif

template <typename query_t,
          typename cache_t,
          int Mloop,
          int HEAD_SIZE_V,
          int BLOCK_SIZE,
          int NUM_KV_TOKENS_PER_LOAD,
          bool is_query_fp16,
          int STAGES,
          bool is_kv_fp8,
          bool is_e4m3,
          int NUM_Q_TILES>
__device__ __forceinline__ void pv_gemm_bshd_single_buffer_mmac_b16(const cache_t *v_ptr,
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
    // 假设 NUM_KV_TOKENS_PER_LOAD = 64, 则[4][2], [4] 代表加载 64 行, [2] 代表加载 32 列
    using v_stage_t = std::conditional_t<is_kv_fp8, uint8x4_t, queryx4_t>;
    v_stage_t v_reg[NUM_KV_TOKENS_PER_LOAD / 16][2];
    // 此处假设 STAGES = 2
    // v global -> lds 预取
    int v_tile = 0;
    int lane_id = threadIdx.x % WARP_SIZE;
    // 0-3, 4-7 线程连续 global->register, 下方通过bpermute 转成 mmac 需要的布局
    int v_g2r_row = lane_id & 3;  // 0, 1, 2, 3
    int v_g2r_col = lane_id >> 2; // 0-15

// v_cache [num_blocks, block_size, num_kv_heads, head_dim_v]

// Keep accumulator and ping-pong buffer indices constant after inlining.
#pragma unroll
    for (v_tile = 0; v_tile < (HEAD_SIZE_V / 32); v_tile++)
    {
        const cache_t *v_tile_ptr = v_ptr + v_tile * 32;
        // 取下一份数据
        for (int i = 0; i < NUM_KV_TOKENS_PER_LOAD / 16; i++)
        {
            for (int j = 0; j < 2; j++)
            {
                const cache_t *cur_v_ptr = v_tile_ptr + i * 16 * HEAD_SIZE_V * (gridDim.x / NUM_Q_TILES) +
                                           v_g2r_row * (gridDim.x / NUM_Q_TILES) * 4 * HEAD_SIZE_V +
                                           (j * 16 + v_g2r_col);
                if constexpr (is_kv_fp8)
                {
                    // inline_global_load_dword_no_wait(v_reg[i][stage_id * 2 + j], (const uint64_t *)cur_v_ptr);
                    (v_reg[i][j])[0] = *reinterpret_cast<const uint8_t *>(cur_v_ptr + 0);
                    (v_reg[i][j])[1] =
                        *reinterpret_cast<const uint8_t *>(cur_v_ptr + 1 * (gridDim.x / NUM_Q_TILES) * HEAD_SIZE_V);
                    (v_reg[i][j])[2] =
                        *reinterpret_cast<const uint8_t *>(cur_v_ptr + 2 * (gridDim.x / NUM_Q_TILES) * HEAD_SIZE_V);
                    (v_reg[i][j])[3] =
                        *reinterpret_cast<const uint8_t *>(cur_v_ptr + 3 * (gridDim.x / NUM_Q_TILES) * HEAD_SIZE_V);
                }
                else
                {
                    // inline_global_load_dwordx2_no_wait(v_reg[i][stage_id * 2 + j], (const uint64_t *)cur_v_ptr);
                    (v_reg[i][j])[0] = *reinterpret_cast<const query_t *>(cur_v_ptr + 0);
                    (v_reg[i][j])[1] =
                        *reinterpret_cast<const query_t *>(cur_v_ptr + 1 * (gridDim.x / NUM_Q_TILES) * HEAD_SIZE_V);
                    (v_reg[i][j])[2] =
                        *reinterpret_cast<const query_t *>(cur_v_ptr + 2 * (gridDim.x / NUM_Q_TILES) * HEAD_SIZE_V);
                    (v_reg[i][j])[3] =
                        *reinterpret_cast<const query_t *>(cur_v_ptr + 3 * (gridDim.x / NUM_Q_TILES) * HEAD_SIZE_V);
                }
            }
        }

        // TODO 屏蔽后 sgpr溢出 待分析
        inline_wait_vmcnt(0);

        // 切换到 计算索引
        // stage_id ^= 1;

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
                v_fragment0 = decode_fp8x4_to_b16x4<queryx4_t, query_t, is_e4m3>(v_reg[j][0]);
                v_fragment1 = decode_fp8x4_to_b16x4<queryx4_t, query_t, is_e4m3>(v_reg[j][1]);
            }
            else
            {
                v_fragment0 = v_reg[j][0];
                v_fragment1 = v_reg[j][1];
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
                builtin_amdgcn_mmac<queryx4_t, is_query_fp16>(temp_p_reg, v_fragment0, acc_o[m][(v_tile) * 2 + 0]);
                builtin_amdgcn_mmac<queryx4_t, is_query_fp16>(temp_p_reg, v_fragment1, acc_o[m][(v_tile) * 2 + 1]);
            }
        }
    }

    // TODO BLOCK_SIZE = 128 支持
    // half4_t temp_p_reg = {(p_reg[m][4])[j], (p_reg[m][5])[j], (p_reg[m][6])[j], (p_reg[m][7])[j]};
    return;
}

template <typename query_t,
          typename cache_t,
          int Mloop,
          int HEAD_SIZE_V,
          int BLOCK_SIZE,
          int NUM_KV_TOKENS_PER_LOAD,
          bool is_query_fp16,
          int STAGES,
          bool is_kv_fp8,
          bool is_e4m3,
          int NUM_Q_TILES>
__device__ __forceinline__ void pv_gemm_bshd_single_buffer_mmac_b16_mls(cache_t *smem_v,
                                                                        const cache_t *v_ptr,
                                                                        float4_t s_reg[Mloop][BLOCK_SIZE / 16],
                                                                        float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                                        int block_idx,
                                                                        int valid_seqlen_kv,
                                                                        int num_kv_heads)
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
// v_cache 每个 warp 一次加载 16x128 (对应两次 matrix_load_b8 指令, 每个 matrix_load_b8 加载8x128行主序的数据)
// p 矩阵每个线程持有 4 个连续的元素, 对应的 v 每个线程 持有同一列的4个连续数据

// v_cache [num_blocks, block_size, num_kv_heads, head_dim_v]
#pragma unroll
    for (int v_col_tile = 0; v_col_tile < (HEAD_SIZE_V / 128); v_col_tile++)
    {
        for (int v_row_tile = 0; v_row_tile < (BLOCK_SIZE / 16); v_row_tile++)
        {
            const cache_t *v_tile_ptr0 =
                v_ptr + v_col_tile * 128 + v_row_tile * 16 * (gridDim.x / NUM_Q_TILES) * HEAD_SIZE_V;
            const cache_t *v_tile_ptr1 = v_tile_ptr0 + 8 * (gridDim.x / NUM_Q_TILES) * HEAD_SIZE_V;

            uintx4 vdata; // 指令格式要求, 无实际作用
            uint64_t global_addr0 = reinterpret_cast<uint64_t>(v_tile_ptr0);
            uint64_t global_addr1 = reinterpret_cast<uint64_t>(v_tile_ptr1);
            uint32_t global_stride = num_kv_heads * HEAD_SIZE_V;
            const int lds_base0 = reinterpret_cast<size_t>(smem_v);
            const int lds_base1 = reinterpret_cast<size_t>(smem_v) + 1024;

            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_mov_b32 m0, %3\n\t"
                         "s_nop 0\n\t"
                         "matrix_load_b8 %0, %1, %2 t lds\n\t"
                         : "=v"(vdata)
                         : "s"(global_addr0), "s"(global_stride), "s"(lds_base0)
                         : "memory");
            asm volatile("s_mov_b32 m0, %3\n\t"
                         "s_nop 0\n\t"
                         "matrix_load_b8 %0, %1, %2 t lds\n\t"
                         : "=v"(vdata)
                         : "s"(global_addr1), "s"(global_stride), "s"(lds_base1)
                         : "memory");

            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);

            // [1][8], [1] 代表加载 16 行, [8] 代表加载 128 列
            uint8x4_t v_reg[1][8];
            int lane_id = threadIdx.x % WARP_SIZE;
            // s2r 线程排布
            //  0   1   2...
            //  16  17  18...
            //  32  33  34...
            //  48  49  50...
            int v_s2r_row = lane_id >> 4; // 0, 1, 2, 3
            int v_s2r_col = lane_id & 15; // 0-15

#pragma unroll
            for (int i = 0; i < 8; i++)
            {
                const int row = v_s2r_row * 4;
                const int col = i * 16 + v_s2r_col;
                (v_reg[0][i])[0] = *(smem_v + (row + 0) * 128 + col);
                (v_reg[0][i])[1] = *(smem_v + (row + 1) * 128 + col);
                (v_reg[0][i])[2] = *(smem_v + (row + 2) * 128 + col);
                (v_reg[0][i])[3] = *(smem_v + (row + 3) * 128 + col);
            }

            // v 边界处理
            if ((block_idx + 1) * BLOCK_SIZE > valid_seqlen_kv)
            {
                int token_idx = block_idx * BLOCK_SIZE + v_row_tile * 16 + v_s2r_row * 4;
                for (int i = 0; i < 4; i++)
                {
                    if ((token_idx + i) >= valid_seqlen_kv)
                    {
                        (v_reg[0][0])[i] = 0;
                        (v_reg[0][1])[i] = 0;
                        (v_reg[0][2])[i] = 0;
                        (v_reg[0][3])[i] = 0;
                        (v_reg[0][4])[i] = 0;
                        (v_reg[0][5])[i] = 0;
                        (v_reg[0][6])[i] = 0;
                        (v_reg[0][7])[i] = 0;
                    }
                }
            }

#pragma unroll
            for (int i = 0; i < 8; i++)
            {
                queryx4_t v_fragment;
                v_fragment = decode_fp8x4_to_b16x4<queryx4_t, query_t, is_e4m3>(v_reg[0][i]);
                for (int m = 0; m < Mloop; m++)
                {
                    queryx4_t temp_p_reg = {(p_reg[m][0])[v_row_tile],
                                            (p_reg[m][1])[v_row_tile],
                                            (p_reg[m][2])[v_row_tile],
                                            (p_reg[m][3])[v_row_tile]};
                    builtin_amdgcn_mmac<queryx4_t, is_query_fp16>(temp_p_reg, v_fragment, acc_o[m][v_col_tile * 8 + i]);
                }
            }
        }
    }
    // TODO BLOCK_SIZE = 128 支持
    // half4_t temp_p_reg = {(p_reg[m][4])[j], (p_reg[m][5])[j], (p_reg[m][6])[j], (p_reg[m][7])[j]};
    return;
}

template <int Mloop,
          int HEAD_SIZE_V,
          int BLOCK_SIZE,
          int NUM_KV_TOKENS_PER_LOAD,
          int STAGES,
          bool is_e4m3,
          int NUM_Q_TILES>
__device__ __forceinline__ void pv_gemm_bshd_single_buffer_mmac_b8_mls(uint8_t *smem_v,
                                                                       const uint8_t *v_ptr,
                                                                       float4_t s_reg[Mloop][BLOCK_SIZE / 16],
                                                                       float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                                       int block_idx,
                                                                       int valid_seqlen_kv,
                                                                       int num_kv_heads)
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
#if defined(__gfx92a__)
    pa_gfx92a::pv_gemm_native_fp8<Mloop, HEAD_SIZE_V, BLOCK_SIZE, is_e4m3>(
        v_ptr, p_reg, acc_o, block_idx, valid_seqlen_kv,
        static_cast<int64_t>(num_kv_heads) * HEAD_SIZE_V, reinterpret_cast<char *>(smem_v));
#else
// 每个 warp 处理一个 block_page
// v_cache 每个 warp 一次加载 32x64, 使用 matrix_load_64x32_b8 指令
// p 矩阵每个线程持有 4 个连续的元素, 对应的 v 每个线程 持有同一列的4个连续数据
// [2] 代表加载 32 行, [4] 代表加载 64 列
// v_cache [num_blocks, block_size, num_kv_heads, head_size]
#pragma unroll
    for (int v_col_tile = 0; v_col_tile < (HEAD_SIZE_V / 64); v_col_tile++)
    {
        for (int v_row_tile = 0; v_row_tile < (NUM_KV_TOKENS_PER_LOAD / 32); v_row_tile++)
        {
            const uint8_t *v_tile_ptr =
                v_ptr + v_col_tile * 64 + v_row_tile * 32 * (gridDim.x / NUM_Q_TILES) * HEAD_SIZE_V;

            uintx4 srsrc;
            *(uint64_t *)&srsrc = reinterpret_cast<uint64_t>(v_tile_ptr) & 0x0000ffffffffffffULL;
            srsrc[2] = num_kv_heads * HEAD_SIZE_V;
            srsrc[3] = 0;

            const int lds_base = reinterpret_cast<size_t>(smem_v);
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_nop 4\n\t"
                         "matrix_load_64x32_b8 %0, %1, moffset:0 t lds\n" ::"s"(srsrc),
                         "s"(lds_base));

            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);

            uint8x8_t v_reg[4];
            int lane_id = threadIdx.x % WARP_SIZE;
            // 线程排布
            //      0   1   2...
            //      16  17  18...
            //      32...
            //      48...
            int v_s2r_row = lane_id >> 4; // 0, 1, 2, 3
            int v_s2r_col = lane_id & 15; // 0-15

// matrix_load_64x32_b8 写入 LDS 后并非完整行主序
// row % 4 为 2、3 的行会交换两个 32 字节半区
// lds_col0 和 lds_col1 为转换为正确的col
#pragma unroll
            for (int i = 0; i < 4; i++)
            {
                const int column = i * 16 + v_s2r_col;
#pragma unroll
                for (int j = 0; j < 4; j++)
                {
                    const int row0 = v_s2r_row * 4 + j;
                    const int row1 = 16 + v_s2r_row * 4 + j;
                    const int lds_col0 = column ^ ((row0 & 2) << 4);
                    const int lds_col1 = column ^ ((row1 & 2) << 4);

                    v_reg[i][j] = *(smem_v + row0 * 64 + lds_col0);
                    v_reg[i][j + 4] = *(smem_v + row1 * 64 + lds_col1);
                }
            }

            // v 边界处理
            if ((block_idx + 1) * BLOCK_SIZE > valid_seqlen_kv)
            {
                int token_idx = block_idx * BLOCK_SIZE + v_row_tile * 32 + v_s2r_row * 4;
                for (int i = 0; i < 4; i++)
                {
                    if ((token_idx + i) >= valid_seqlen_kv)
                    {
                        (v_reg[0])[0 + i] = 0;
                        (v_reg[1])[0 + i] = 0;
                        (v_reg[2])[0 + i] = 0;
                        (v_reg[3])[0 + i] = 0;
                    }
                }
                token_idx += 16;
                for (int i = 0; i < 4; i++)
                {
                    if ((token_idx + i) >= valid_seqlen_kv)
                    {
                        (v_reg[0])[4 + i] = 0;
                        (v_reg[1])[4 + i] = 0;
                        (v_reg[2])[4 + i] = 0;
                        (v_reg[3])[4 + i] = 0;
                    }
                }
            }

#pragma unroll
            for (int m = 0; m < Mloop; m++)
            {
                // p 已经按照 mmac 布局构造
                builtin_amdgcn_mmac_fp8<is_e4m3>(
                    p_reg[m][v_row_tile], __builtin_bit_cast(intx2, v_reg[0]), acc_o[m][v_col_tile * 4 + 0]);
                builtin_amdgcn_mmac_fp8<is_e4m3>(
                    p_reg[m][v_row_tile], __builtin_bit_cast(intx2, v_reg[1]), acc_o[m][v_col_tile * 4 + 1]);
                builtin_amdgcn_mmac_fp8<is_e4m3>(
                    p_reg[m][v_row_tile], __builtin_bit_cast(intx2, v_reg[2]), acc_o[m][v_col_tile * 4 + 2]);
                builtin_amdgcn_mmac_fp8<is_e4m3>(
                    p_reg[m][v_row_tile], __builtin_bit_cast(intx2, v_reg[3]), acc_o[m][v_col_tile * 4 + 3]);
            }
        }
    }

    // TODO BLOCK_SIZE = 128 支持
    // half4_t temp_p_reg = {(p_reg[m][4])[j], (p_reg[m][5])[j], (p_reg[m][6])[j], (p_reg[m][7])[j]};
    return;
#endif
}

template <typename query_t,
          typename cache_t,
          bool is_query_fp16,
          bool is_kv_fp8,
          bool is_e4m3,
          int LAYOUT,
          int Mloop,
          int HEAD_SIZE_V,
          int BLOCK_SIZE,
          int NUM_Q_TILES>
__forceinline__ __device__ void pv_gemm_bshd(cache_t *smem_v,
                                             const cache_t *v_ptr,
                                             float4_t s_reg[Mloop][BLOCK_SIZE / 16],
                                             float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                             int block_idx,
                                             int valid_seqlen_kv,
                                             int num_kv_heads)
{
    if constexpr (!is_e4m3)
    {
        constexpr int NUM_KV_TOKENS_PER_LOAD = 64;
        constexpr int STAGES = 2;
// mmac b16
#if (defined(__gfx936__) || defined(__gfx938__))
        if constexpr (is_kv_fp8 && HEAD_SIZE_V % 128 == 0)
        {
            pv_gemm_bshd_single_buffer_mmac_b16_mls<query_t,
                                                    cache_t,
                                                    Mloop,
                                                    HEAD_SIZE_V,
                                                    BLOCK_SIZE,
                                                    NUM_KV_TOKENS_PER_LOAD,
                                                    is_query_fp16,
                                                    STAGES,
                                                    is_kv_fp8,
                                                    is_e4m3,
                                                    NUM_Q_TILES>(
                smem_v, v_ptr, s_reg, acc_o, block_idx, valid_seqlen_kv, num_kv_heads);
        }
        else
        {
            pv_gemm_bshd_single_buffer_mmac_b16<query_t,
                                                cache_t,
                                                Mloop,
                                                HEAD_SIZE_V,
                                                BLOCK_SIZE,
                                                NUM_KV_TOKENS_PER_LOAD,
                                                is_query_fp16,
                                                STAGES,
                                                is_kv_fp8,
                                                is_e4m3,
                                                NUM_Q_TILES>(v_ptr, s_reg, acc_o, block_idx, valid_seqlen_kv);
        }
#else
        pv_gemm_bshd_single_buffer_mmac_b16<query_t,
                                            cache_t,
                                            Mloop,
                                            HEAD_SIZE_V,
                                            BLOCK_SIZE,
                                            NUM_KV_TOKENS_PER_LOAD,
                                            is_query_fp16,
                                            STAGES,
                                            is_kv_fp8,
                                            is_e4m3,
                                            NUM_Q_TILES>(v_ptr, s_reg, acc_o, block_idx, valid_seqlen_kv);
#endif
    }
    else
    {
#if (defined(__gfx938__) || defined(__gfx92a__))
        constexpr int NUM_KV_TOKENS_PER_LOAD = 64;
        constexpr int STAGES = 2;
        // mmac b8
        pv_gemm_bshd_single_buffer_mmac_b8_mls<Mloop,
                                               HEAD_SIZE_V,
                                               BLOCK_SIZE,
                                               NUM_KV_TOKENS_PER_LOAD,
                                               STAGES,
                                               is_e4m3,
                                               NUM_Q_TILES>(reinterpret_cast<uint8_t *>(smem_v),
                                                            reinterpret_cast<const uint8_t *>(v_ptr),
                                                            s_reg,
                                                            acc_o,
                                                            block_idx,
                                                            valid_seqlen_kv,
                                                            num_kv_heads);
#endif
    }
}

#endif //  PAGED_ATTENTION_PV_GEMM_BSHD_H