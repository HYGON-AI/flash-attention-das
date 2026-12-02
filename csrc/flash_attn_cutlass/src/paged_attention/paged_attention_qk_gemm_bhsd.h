// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_QK_GEMM_BHSD_H
#define PAGED_ATTENTION_QK_GEMM_BHSD_H

#include "paged_attention.h"
#include "paged_attention_common.h"
#include "paged_attention_macros.h"

template <typename query_t,
          typename cache_t,
          int Mloop,
          int HEAD_SIZE,
          int BLOCK_SIZE,
          int NUM_KV_TOKENS_PER_LOAD,
          bool is_query_fp16,
          int STAGES,
          bool is_kv_fp8,
          bool is_e4m3,
          int Q_LDS_PAD>
__forceinline__ __device__ void qk_gemm_bhsd_prefetch_k_mmac_b16(const cache_t *k_ptr,
                                                                 const query_t *smem_q,
                                                                 int seqlen_q_per_kv_head,
                                                                 float4_t s_reg[Mloop][BLOCK_SIZE / 16],
                                                                 int block_idx,
                                                                 int valid_seqlen_kv)
{
    using queryx8_t = __attribute__((__vector_size__(8 * sizeof(query_t)))) query_t;
    using queryx4_t = __attribute__((__vector_size__(4 * sizeof(query_t)))) query_t;
    // 当 NUM_KV_TOKENS_PER_LOAD = 64, 则 s_reg 每个线程持有 一行 连续 的 4 个元素, 与 BLOCK_SIZE 无关
    //  例如: BLOCK_SIZE = 64, 则 (s_reg[0][0])[0]、(s_reg[0][1])[0]、(s_reg[0][2])[0]、(s_reg[0][3])[0] 为一行4个连续元素
    //       BLOCK_SIZE = 128, 则 (s_reg[0][0])[0]、(s_reg[0][1])[0]、(s_reg[0][2])[0]、(s_reg[0][3])[0] 为一行4个连续元素
    //                              (s_reg[0][4])[0]、(s_reg[0][5])[0]、(s_reg[0][6])[0]、(s_reg[0][7])[0] 为同一行另4个连续元素, 与上方元素的偏移是 64

    // 当前仅 实现了 BLOCK_SIZE = 64

    // 每个 warp 处理一个block_page
    // k_cache 每个 warp 一次加载 32x64
    // STAGES = 1, 不做流水
    // STAGES = 2, 双buffer, 做 k global->register 与 mmac 的流水
    // 假设 NUM_KV_TOKENS_PER_LOAD = 64, NUM_KV_TOKENS_PER_LOAD / 16 = 4
    //  加载 k global->register 的线程布局是:
    //  t0 t0 t0 t0 t1 t1 t1 t1....
    //  ...
    using k_stage_t = std::conditional_t<is_kv_fp8, uint8x8_t, queryx8_t>;
    k_stage_t k_reg[(NUM_KV_TOKENS_PER_LOAD / 16)];
    int lane_id = threadIdx.x % WARP_SIZE;
    // 0-3, 4-7 线程连续 global->register, 下方通过 permute 转成 mmac 需要的布局
    int k_g2r_row = lane_id & 3;  // 0, 1, 2, 3
    int k_g2r_col = lane_id >> 2; // 0-15
    int q_s2r_row = lane_id & 15;
    int q_s2r_col = lane_id >> 4;

#pragma unroll
    for (int k_tile = 0; k_tile < (HEAD_SIZE / 32); k_tile++)
    {
        const cache_t *k_tile_ptr = k_ptr + k_tile * 32;
        // 取下一份数据
        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            const cache_t *src =
                k_tile_ptr + k_g2r_row * 8 + (k_g2r_col * (NUM_KV_TOKENS_PER_LOAD / 16) + i) * HEAD_SIZE;
            if constexpr (is_kv_fp8)
            {
                // TODO 流水分析
                k_reg[i] = *((uint8x8_t *)(src));
            }
            else
            {
                k_reg[i] = *((queryx8_t *)(src));
            }
        }
        queryx8_t q_fragment[Mloop];
        for (int m = 0; m < Mloop; m++)
        {
            int q_row = m * 16 + q_s2r_row;
            if (q_row < seqlen_q_per_kv_head)
            {
                q_fragment[m] = *reinterpret_cast<const queryx8_t *>(smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) +
                                                                     (k_tile) * 32 + q_s2r_col * 8);
            }
            else
            {
                q_fragment[m] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
        inline_wait_vmcnt(0);

        // k E5M2->b16
        queryx8_t k_fragment[NUM_KV_TOKENS_PER_LOAD / 16];
        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            if constexpr (is_kv_fp8)
            {
                k_fragment[i] = decode_fp8x8_to_b16x8<queryx8_t, query_t, is_e4m3>(k_reg[i]);
            }
            else
            {
                k_fragment[i] = k_reg[i];
            }
        }

        {
            // permute
            for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
            {
                int *temp_ptr = reinterpret_cast<int *>(&(k_fragment[i]));
                for (int j = 0; j < 4; j++)
                {
                    int index = (((lane_id & 3) << 4) + (lane_id >> 2)) << 2;
                    int res = __builtin_amdgcn_ds_permute(index, temp_ptr[j]);
                    temp_ptr[j] = res;
                }
            }
        }

        for (int m = 0; m < Mloop; m++)
        {
            for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
            {
                const queryx4_t *q_v4 = reinterpret_cast<const queryx4_t *>(&(q_fragment[m]));
                const queryx4_t *k_v4 = reinterpret_cast<const queryx4_t *>(&(k_fragment[i]));
                builtin_amdgcn_mmac<queryx4_t, is_query_fp16>(q_v4[0], k_v4[0], s_reg[m][i]);
                builtin_amdgcn_mmac<queryx4_t, is_query_fp16>(q_v4[1], k_v4[1], s_reg[m][i]);
            }
        }
    }

    if ((block_idx + 1) * BLOCK_SIZE > valid_seqlen_kv)
    {
        for (int m = 0; m < Mloop; ++m)
        {
            for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); ++i)
            {
                const int token_idx = block_idx * BLOCK_SIZE + i + q_s2r_col * 4;
                for (int j = 0; j < 4; ++j)
                {
                    if ((token_idx + j * 16) >= valid_seqlen_kv)
                    {
                        (s_reg[m][i])[j] = -INFINITY;
                    }
                }
            }
        }
    }
    // TODO BLOCK_SIZE = 128 支持
    //  s_reg[m][NUM_KV_TOKENS_PER_LOAD / 16 + i]

    return;
}

template <int Mloop, int HEAD_SIZE, int BLOCK_SIZE, int NUM_KV_TOKENS_PER_LOAD, bool is_e4m3, int Q_LDS_PAD>
__forceinline__ __device__ void qk_gemm_bhsd_single_buffer_mmac_b8(const uint8_t *k_ptr,
                                                                   const uint8_t *smem_q,
                                                                   int seqlen_q_per_kv_head,
                                                                   float4_t s_reg[Mloop][BLOCK_SIZE / 16],
                                                                   int block_idx,
                                                                   int valid_seqlen_kv)
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int k_g2r_row = lane_id & 3;
    const int k_g2r_col = lane_id >> 2;
    const int q_s2r_row = lane_id & 15;
    const int q_s2r_col = lane_id >> 4;

#pragma unroll
    for (int k_tile = 0; k_tile < (HEAD_SIZE / 64); ++k_tile)
    {
        uint8x16_t k_fragment[NUM_KV_TOKENS_PER_LOAD / 16];
        const uint8_t *k_tile_ptr = k_ptr + k_tile * 64;
        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); ++i)
        {
            const uint8_t *src =
                k_tile_ptr + k_g2r_row * 16 + (k_g2r_col * (NUM_KV_TOKENS_PER_LOAD / 16) + i) * HEAD_SIZE;
            k_fragment[i] = *reinterpret_cast<const uint8x16_t *>(src);
        }

        uint8x16_t q_fragment[Mloop];
        for (int m = 0; m < Mloop; ++m)
        {
            const int q_row = m * 16 + q_s2r_row;
            if (q_row < seqlen_q_per_kv_head)
            {
                q_fragment[m] = *reinterpret_cast<const uint8x16_t *>(smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) +
                                                                      k_tile * 64 + q_s2r_col * 16);
            }
            else
            {
                q_fragment[m] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            }
        }

        inline_wait_vmcnt(0);
        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); ++i)
        {
            int *temp_ptr = reinterpret_cast<int *>(&(k_fragment[i]));
            for (int j = 0; j < 4; ++j)
            {
                const int index = (((lane_id & 3) << 4) + (lane_id >> 2)) << 2;
                temp_ptr[j] = __builtin_amdgcn_ds_permute(index, temp_ptr[j]);
            }
        }

        for (int m = 0; m < Mloop; ++m)
        {
            const intx2 *q_vec = reinterpret_cast<const intx2 *>(&(q_fragment[m]));
            for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); ++i)
            {
                const intx2 *k_vec = reinterpret_cast<const intx2 *>(&(k_fragment[i]));
                builtin_amdgcn_mmac_fp8<is_e4m3>(q_vec[0], k_vec[0], s_reg[m][i]);
                builtin_amdgcn_mmac_fp8<is_e4m3>(q_vec[1], k_vec[1], s_reg[m][i]);
            }
        }
    }

    if ((block_idx + 1) * BLOCK_SIZE > valid_seqlen_kv)
    {
        for (int m = 0; m < Mloop; ++m)
        {
            for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); ++i)
            {
                const int token_idx = block_idx * BLOCK_SIZE + i + q_s2r_col * 4;
                for (int j = 0; j < 4; ++j)
                {
                    if ((token_idx + j * 16) >= valid_seqlen_kv)
                    {
                        (s_reg[m][i])[j] = -INFINITY;
                    }
                }
            }
        }
    }
}

template <int Mloop, int HEAD_SIZE, int BLOCK_SIZE, int NUM_KV_TOKENS_PER_LOAD, int STAGES, bool is_e4m3, int Q_LDS_PAD>
__forceinline__ __device__ void qk_gemm_bhsd_prefetch_k_mmac_b8(const uint8_t *k_ptr,
                                                                const uint8_t *smem_q,
                                                                int seqlen_q_per_kv_head,
                                                                float4_t s_reg[Mloop][BLOCK_SIZE / 16],
                                                                int block_idx,
                                                                int valid_seqlen_kv)
{
    // 当 NUM_KV_TOKENS_PER_LOAD = 64, 则 s_reg 每个线程持有 一行 连续 的 4 个元素, 与 BLOCK_SIZE 无关
    //  例如: BLOCK_SIZE = 64, 则 (s_reg[0][0])[0]、(s_reg[0][1])[0]、(s_reg[0][2])[0]、(s_reg[0][3])[0] 为一行4个连续元素
    //       BLOCK_SIZE = 128, 则 (s_reg[0][0])[0]、(s_reg[0][1])[0]、(s_reg[0][2])[0]、(s_reg[0][3])[0] 为一行4个连续元素
    //                              (s_reg[0][4])[0]、(s_reg[0][5])[0]、(s_reg[0][6])[0]、(s_reg[0][7])[0] 为同一行另4个连续元素, 与上方元素的偏移是 64

    // 当前仅 实现了 BLOCK_SIZE = 64

    // 每个 warp 处理一个block_page
    // k_cache 每个 warp 一次加载 32x64
    // STAGES = 1, 不做流水
    // STAGES = 2, 双buffer, 做 k global->register 与 mmac 的流水
    // 假设 NUM_KV_TOKENS_PER_LOAD = 64, NUM_KV_TOKENS_PER_LOAD / 16 = 4
    //  加载 k global->register 的线程布局是:
    //  t0 t0 t0 t0 t1 t1 t1 t1....
    //  ...
    int stage_id = 0;
    uint8x16_t k_reg[STAGES * (NUM_KV_TOKENS_PER_LOAD / 16)];
    // 此处假设 STAGES = 2
    // k global -> reigster 预取
    int k_tile = 0;
    int lane_id = threadIdx.x % WARP_SIZE;
    // 0-3, 4-7 线程连续 global->register, 下方通过 permute 转成 mmac 需要的布局
    int k_g2r_row = lane_id & 3;  // 0, 1, 2, 3
    int k_g2r_col = lane_id >> 2; // 0-15
    int q_s2r_row = lane_id & 15;
    int q_s2r_col = lane_id >> 4;
    {
        const uint8_t *k_tile_ptr = k_ptr + k_tile * 64;
        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            const uint8_t *src =
                k_tile_ptr + k_g2r_row * 16 + (k_g2r_col * (NUM_KV_TOKENS_PER_LOAD / 16) + i) * HEAD_SIZE;
            k_reg[stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i] = *((uint8x16_t *)(src));
        }
    }

    // 切换到第二个buffer
    stage_id ^= 1;

#pragma unroll
    for (k_tile = 1; k_tile < (HEAD_SIZE / 64); k_tile++)
    {
        const uint8_t *k_tile_ptr = k_ptr + k_tile * 64;
        // 取下一份数据
        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            const uint8_t *src =
                k_tile_ptr + k_g2r_row * 16 + (k_g2r_col * (NUM_KV_TOKENS_PER_LOAD / 16) + i) * HEAD_SIZE;
            k_reg[stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i] = *((uint8x16_t *)(src));
        }
        uint8x16_t q_fragment[Mloop];
        for (int m = 0; m < Mloop; m++)
        {
            int q_row = m * 16 + q_s2r_row;
            if (q_row < seqlen_q_per_kv_head)
            {
                q_fragment[m] = *reinterpret_cast<const uint8x16_t *>(smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) +
                                                                      (k_tile - 1) * 64 + q_s2r_col * 16);
            }
            else
            {
                q_fragment[m] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
        // 此时有 2 * (NUM_KV_TOKENS_PER_LOAD / 16) buffer_load 指令 on air
        // 等待 前 (NUM_KV_TOKENS_PER_LOAD / 16) 个指令完成, 并进行 mmac
        inline_wait_vmcnt(NUM_KV_TOKENS_PER_LOAD / 16);

        // 切换到 计算索引
        stage_id ^= 1;
        uint8x16_t k_fragment[NUM_KV_TOKENS_PER_LOAD / 16];
        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            k_fragment[i] = k_reg[stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i];
        }

        {
            // permute
            for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
            {
                int *temp_ptr = reinterpret_cast<int *>(&(k_fragment[i]));
                for (int j = 0; j < 4; j++)
                {
                    int index = (((lane_id & 3) << 4) + (lane_id >> 2)) << 2;
                    int res = __builtin_amdgcn_ds_permute(index, temp_ptr[j]);
                    temp_ptr[j] = res;
                }
            }
        }

        for (int m = 0; m < Mloop; m++)
        {
            for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
            {
                const intx2 *q_vec = reinterpret_cast<const intx2 *>(&(q_fragment[m]));
                const intx2 *k_vec = reinterpret_cast<const intx2 *>(&(k_fragment[i]));
                builtin_amdgcn_mmac_fp8<is_e4m3>(q_vec[0], k_vec[0], s_reg[m][i]);
                builtin_amdgcn_mmac_fp8<is_e4m3>(q_vec[1], k_vec[1], s_reg[m][i]);
            }
        }
    }
    // 最后待计算的 buffer id
    int last_stage_id = stage_id ^ 1;

    uint8x16_t q_fragment[Mloop];
    for (int m = 0; m < Mloop; m++)
    {
        int q_row = m * 16 + q_s2r_row;
        if (q_row < seqlen_q_per_kv_head)
        {
            q_fragment[m] = *reinterpret_cast<const uint8x16_t *>(smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) +
                                                                  (k_tile - 1) * 64 + q_s2r_col * 16);
        }
        else
        {
            q_fragment[m] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        }
    }
    inline_wait_vmcnt(0);

    uint8x16_t k_fragment[NUM_KV_TOKENS_PER_LOAD / 16];
    for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
    {
        k_fragment[i] = k_reg[last_stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i];
    }

    {
        // permute
        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            int *temp_ptr = reinterpret_cast<int *>(&(k_fragment[i]));
            for (int j = 0; j < 4; j++)
            {
                int index = (((lane_id & 3) << 4) + (lane_id >> 2)) << 2;
                int res = __builtin_amdgcn_ds_permute(index, temp_ptr[j]);
                temp_ptr[j] = res;
            }
        }
    }

    for (int m = 0; m < Mloop; m++)
    {
        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            const intx2 *q_vec = reinterpret_cast<const intx2 *>(&(q_fragment[m]));
            const intx2 *k_vec = reinterpret_cast<const intx2 *>(&(k_fragment[i]));
            builtin_amdgcn_mmac_fp8<is_e4m3>(q_vec[0], k_vec[0], s_reg[m][i]);
            builtin_amdgcn_mmac_fp8<is_e4m3>(q_vec[1], k_vec[1], s_reg[m][i]);

            // 边界处理
            int token_idx = block_idx * BLOCK_SIZE + i + q_s2r_col * 4;
            for (int j = 0; j < 4; j++)
            {
                if ((token_idx + j * 16) >= valid_seqlen_kv)
                {
                    (s_reg[m][i])[j] = -INFINITY;
                }
            }
        }
    }
    // TODO BLOCK_SIZE = 128 支持
    //  s_reg[m][NUM_KV_TOKENS_PER_LOAD / 16 + i]

    return;
}

template <typename query_t,
          typename cache_t,
          bool is_query_fp16,
          bool is_kv_fp8,
          bool is_e4m3,
          int Mloop,
          int HEAD_SIZE,
          int BLOCK_SIZE,
          int Q_LDS_PAD>
__forceinline__ __device__ void qk_gemm_bhsd(const cache_t *k_ptr,
                                             const char *smem_q,
                                             int seqlen_q_per_kv_head,
                                             float4_t s_reg[Mloop][BLOCK_SIZE / 16],
                                             int block_idx,
                                             int valid_seqlen_kv)
{
    if constexpr (!is_e4m3)
    {
        // smem_q b16, b16 mmac
        constexpr int STAGES = 2;
        constexpr int NUM_KV_TOKENS_PER_LOAD = 64;
        qk_gemm_bhsd_prefetch_k_mmac_b16<query_t,
                                         cache_t,
                                         Mloop,
                                         HEAD_SIZE,
                                         BLOCK_SIZE,
                                         NUM_KV_TOKENS_PER_LOAD,
                                         is_query_fp16,
                                         STAGES,
                                         is_kv_fp8,
                                         is_e4m3,
                                         Q_LDS_PAD>(
            k_ptr, reinterpret_cast<const query_t *>(smem_q), seqlen_q_per_kv_head, s_reg, block_idx, valid_seqlen_kv);
    }
    else
    {
#if (defined(__gfx938__) || defined(__gfx92a__))
        // smem_q b8, fp8 mmac
        constexpr int NUM_KV_TOKENS_PER_LOAD = 64;
        if constexpr (HEAD_SIZE == 256)
        {
            qk_gemm_bhsd_single_buffer_mmac_b8<Mloop,
                                               HEAD_SIZE,
                                               BLOCK_SIZE,
                                               NUM_KV_TOKENS_PER_LOAD,
                                               is_e4m3,
                                               Q_LDS_PAD>(reinterpret_cast<const uint8_t *>(k_ptr),
                                                          reinterpret_cast<const uint8_t *>(smem_q),
                                                          seqlen_q_per_kv_head,
                                                          s_reg,
                                                          block_idx,
                                                          valid_seqlen_kv);
        }
        else
        {
            constexpr int STAGES = 2;
            qk_gemm_bhsd_prefetch_k_mmac_b8<Mloop,
                                            HEAD_SIZE,
                                            BLOCK_SIZE,
                                            NUM_KV_TOKENS_PER_LOAD,
                                            STAGES,
                                            is_e4m3,
                                            Q_LDS_PAD>(reinterpret_cast<const uint8_t *>(k_ptr),
                                                       reinterpret_cast<const uint8_t *>(smem_q),
                                                       seqlen_q_per_kv_head,
                                                       s_reg,
                                                       block_idx,
                                                       valid_seqlen_kv);
        }
#endif
    }
}

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
// ---------------------------------------------------------------------------
// gfx936 direct page path: helpers that do not depend on the KV layout.
// Addressing of V, the PV tile and the epilogue stay in the layout headers.
// ---------------------------------------------------------------------------

template <int HEAD_SIZE, int Mloop = 1>
struct KSlotMap {
    static constexpr bool PAIRED = HEAD_SIZE == 128
        ;
    static constexpr __device__ __forceinline__ int token(int slot, int j) { return PAIRED ? 2 * (slot & 1) + (j >> 1) : j; }
    static constexpr __device__ __forceinline__ int chunk(int slot, int j) { return PAIRED ? 2 * (slot >> 1) + (j & 1) : slot; }
};

template <int HEAD_SIZE, int Mloop>
__device__ __forceinline__ void load_k_fp8_chunk(buffer_rsrc_t k_page, int lane_offset, int token_stride, int slot,
                                                 uint32_t raw[4][4])
{
    using Map = KSlotMap<HEAD_SIZE, Mloop>;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const typename dword_vec<4>::type value =
            raw_buffer_load_b128(k_page, lane_offset + Map::chunk(slot, j) * 64, Map::token(slot, j) * token_stride, 0);
        #pragma unroll
        for (int w = 0; w < 4; ++w) raw[j][w] = value[w];
    }
}

template <typename scalarx8_t, typename scalarx4_t, typename scalar_t, int Mloop, int HEAD_SIZE, int Q_LDS_PAD, bool is_query_fp16>
__device__ __forceinline__ void qk_fp8_chunk(const uint32_t raw[4][4], const scalar_t *smem_q, int slot,
                                             int seqlen_q_per_kv_head, float4_t s_reg[Mloop][4],
                                             const scalarx8_t (*q_pair)[Mloop][2] = nullptr)
{
    using Map = KSlotMap<HEAD_SIZE, Mloop>;
    constexpr int GROUPS = Map::PAIRED ? 2 : 1;      // chunks per slot
    constexpr int PER_GROUP = 4 / GROUPS;            // token groups per chunk
    #pragma unroll
    for (int g = 0; g < GROUPS; ++g) {
        scalarx8_t q_fragment[Mloop][2];
        if constexpr (Map::PAIRED) {
            #pragma unroll
            for (int m = 0; m < Mloop; ++m) {
                q_fragment[m][0] = q_pair[g][m][0];
                q_fragment[m][1] = q_pair[g][m][1];
            }
        } else {
            load_q_fp8_chunk<scalarx8_t, scalar_t, Mloop, HEAD_SIZE, Q_LDS_PAD>(smem_q, Map::chunk(slot, g), seqlen_q_per_kv_head, q_fragment);
        }
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            #pragma unroll
            for (int t = 0; t < PER_GROUP; ++t) {
                const int j = Map::PAIRED ? 2 * t + g : t;
                const scalarx4_t k_fragment = decode_e5m2x4_b16<scalarx4_t, is_query_fp16>(raw[j][sub]);
                #pragma unroll
                for (int m = 0; m < Mloop; ++m) {
                    const scalarx8_t q8 = q_fragment[m][sub / 2];
                    const scalarx4_t q_v4 = (sub % 2 == 0) ? __builtin_shufflevector(q8, q8, 0, 1, 2, 3)
                                                           : __builtin_shufflevector(q8, q8, 4, 5, 6, 7);
                    builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4, k_fragment, s_reg[m][Map::token(slot, j)]);
                }
            }
        }
    }
}

template <int HEAD_SIZE>
__device__ __forceinline__ void load_k_fp8_slice(buffer_rsrc_t k_page, int lane_offset, uint32_t raw[HEAD_SIZE / 64][4])
{
    #pragma unroll
    for (int h = 0; h < HEAD_SIZE / 64; ++h) {
        const typename dword_vec<4>::type value = raw_buffer_load_b128(k_page, lane_offset + h * 64, 0, 0);
        #pragma unroll
        for (int w = 0; w < 4; ++w) raw[h][w] = value[w];
    }
}

template <typename scalarx8_t, typename scalarx4_t, typename scalar_t, int Mloop, int HEAD_SIZE, int Q_LDS_PAD, bool is_query_fp16>
__device__ __forceinline__ void qk_fp8_slice(const uint32_t raw[HEAD_SIZE / 64][4], const scalar_t *smem_q,
                                             int seqlen_q_per_kv_head, float4_t s_reg[Mloop][1])
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int q_s2r_row = lane_id & 15;
    const int q_s2r_col = lane_id >> 4;
    // With Mloop == 1 the mmacs of one tile alternate between two accumulators to
    // shorten the dependency chain; with Mloop >= 2 each m is already its own chain.
    constexpr int NACC = Mloop == 1 ? 2 : 1;
    float4_t partial[Mloop][2];
    #pragma unroll
    for (int m = 0; m < Mloop; ++m) {
        partial[m][0] = {0.0f, 0.0f, 0.0f, 0.0f};
        partial[m][1] = {0.0f, 0.0f, 0.0f, 0.0f};
    }
    #pragma unroll
    for (int h = 0; h < HEAD_SIZE / 64; ++h) {
        scalarx8_t q_fragment[Mloop][2];
        #pragma unroll
        for (int m = 0; m < Mloop; ++m) {
            const int q_row = m * 16 + q_s2r_row;
            const scalar_t *q_src = smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) + h * 64 + q_s2r_col * 16;
            if (q_row < seqlen_q_per_kv_head) {
                q_fragment[m][0] = *reinterpret_cast<const scalarx8_t *>(q_src);
                q_fragment[m][1] = *reinterpret_cast<const scalarx8_t *>(q_src + 8);
            } else {
                q_fragment[m][0] = scalarx8_t{0, 0, 0, 0, 0, 0, 0, 0};
                q_fragment[m][1] = scalarx8_t{0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const scalarx4_t k_fragment = decode_e5m2x4_b16<scalarx4_t, is_query_fp16>(raw[h][sub]);
            #pragma unroll
            for (int m = 0; m < Mloop; ++m) {
                const scalarx8_t q8 = q_fragment[m][sub / 2];
                const scalarx4_t q_v4 = (sub % 2 == 0) ? __builtin_shufflevector(q8, q8, 0, 1, 2, 3)
                                                       : __builtin_shufflevector(q8, q8, 4, 5, 6, 7);
                builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4, k_fragment, partial[m][sub % NACC]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < Mloop; ++m) s_reg[m][0] = NACC == 2 ? partial[m][0] + partial[m][1] : partial[m][0];
}
#endif // !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)

#endif //  PAGED_ATTENTION_QK_GEMM_BHSD_H