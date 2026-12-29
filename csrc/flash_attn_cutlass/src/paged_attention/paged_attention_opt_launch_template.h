// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_LAUNCH_TEMPLATE_H
#define PAGED_ATTENTION_LAUNCH_TEMPLATE_H

#include "paged_attention.h"
#include "paged_attention_macros.h"
#include "paged_attention_structs.h"
#include "paged_attention_kernel.h"
#include "paged_attention_features.h"
#include "paged_attention_arch_dispatch.h"
#include "paged_attention_funcs_declare.h"
#include "paged_attention_common.h"

template <typename scalar_t,
          typename query_t,
          typename cache_t,
          bool is_e4m3,
          int HEAD_SIZE,
          int HEAD_SIZE_V,
          int BLOCK_SIZE,
          int NUM_THREADS,
          int REUSE_KV_TIMES,
          int Q_LDS_PAD,
          int REDUCE_LDS_PAD,
          bool SINK_ENABLE,
          bool ALIBI_ENABLE,
          int NUM_Q_TILES,
          int LAYOUT,
          int SMEM_SIZE_Q_BYTE,
          int SMEM_SIZE_V_BYTE,
          int SMEM_SIZE_REDUCE_BYTE>
__launch_bounds__(NUM_THREADS) __global__ void paged_attention_opt_kernel(scalar_t *__restrict__ out,
                                                                          scalar_t *__restrict__ out_tmp,
                                                                          const query_t *__restrict__ q,
                                                                          const cache_t *__restrict__ k_cache,
                                                                          const cache_t *__restrict__ v_cache,
                                                                          const int num_heads,
                                                                          const int num_kv_heads,
                                                                          const int *__restrict__ block_tables,
                                                                          const int *__restrict__ seq_lens,
                                                                          const int max_num_blocks_per_seq,
                                                                          const float *__restrict__ alibi_slopes,
                                                                          const int q_stride,
                                                                          const int k_block_stride,
                                                                          const int v_block_stride,
                                                                          int balanced_seq_len_tile,
                                                                          const scalar_t *__restrict__ s_aux_ptr,
                                                                          int mtp,
                                                                          bool fixed_page_partitions)
{
    extern __shared__ char shared_mem[];
    char *smem_q = shared_mem;
    float *smem_max = (float *)shared_mem;
    float *smem_sum = (float *)shared_mem + REUSE_KV_TIMES * (NUM_THREADS / WARP_SIZE);
    cache_t *smem_v = (cache_t *)(shared_mem + SMEM_SIZE_Q_BYTE);

    // 当前线程块对应的 Q 方向的线程块索引
    // blockIdx.x   q_tile_idx      kv_head_idx
    //      0           0           0           对应 q_token = 0, Q head[0, 31], K head 0
    //      1           1           0           对应 q_token = 1, Q head[0, 31], K head 0
    //      2           0           1           对应 q_token = 0, Q head[32, 63], K head 1
    //      3           1           1           对应 q_token = 1, Q head[32, 63], K head 1
    const int q_tile_idx = blockIdx.x % NUM_Q_TILES;
    // 当前线程块处理的 kv_head 的索引
    const int kv_head_idx = blockIdx.x / NUM_Q_TILES;
    // 将 num_heads 均分, 每个 Q 方向的线程块处理 相同数量的数据
    const int local_num_heads = num_heads / NUM_Q_TILES;

    const int partition_idx = blockIdx.y;
    const int batch_idx = blockIdx.z;

    // 一个 warp 一次加载的 kv_token 的数量 TODO
    constexpr int NUM_KV_TOKENS_PER_LOAD = 64;

    // 根据当前batch有效的 seqlen_kv, partition 方向多余的线程块提前退出
    int valid_seqlen_kv = __builtin_amdgcn_readfirstlane(seq_lens[batch_idx]);
    int valid_num_block_pages = DIVIDE_ROUND_UP(valid_seqlen_kv, BLOCK_SIZE);
    const int partition_pages = fixed_page_partitions ? kFixedPartitionPages : kMinPartitionPages;
    const int valid_num_partition = get_valid_num_partitions(valid_num_block_pages, balanced_seq_len_tile, partition_pages);

    if (partition_idx >= valid_num_partition)
    {
        return;
    }

    using q_compute_t = PA_query_compute_t<scalar_t, query_t, is_e4m3>;
    constexpr bool is_query_fp16 = std::is_same<q_compute_t, _Float16>::value;
    constexpr bool is_kv_fp8 = std::is_same<cache_t, uint8_t>::value;

    // qk_gemm 结果的scale
    constexpr float scale_softmax =
        (HEAD_SIZE == 64 ? 0.125f : (HEAD_SIZE == 128 ? 0.0883883476f : (HEAD_SIZE == 192 ? 0.0721687836f : 0.0625f)));
    constexpr float scale_softmax_log2 = scale_softmax * M_LOG2E;
    constexpr int NUM_WARPS = NUM_THREADS / WARP_SIZE;
    int tid = threadIdx.x;
    int warp_id = __builtin_amdgcn_readfirstlane(tid / WARP_SIZE);
    int lane_id = threadIdx.x % WARP_SIZE;

    smem_v += warp_id * (SMEM_SIZE_V_BYTE / NUM_WARPS);

    constexpr int Mloop = DIVIDE_ROUND_UP(REUSE_KV_TIMES, 16);

    float alibi_slope[Mloop];
    // alibi slope
    if constexpr (ALIBI_ENABLE)
    {
        set_alibi_slope(
            alibi_slope, alibi_slopes, num_heads, num_kv_heads, mtp, kv_head_idx, q_tile_idx, lane_id, scale_softmax);
    }

    // Q [num_seqs, seqlen_q, num_q_heads, head_size]
    prefetch_q_to_lds<query_t, q_compute_t, is_e4m3, HEAD_SIZE, NUM_THREADS, Q_LDS_PAD, NUM_Q_TILES>(
        q, smem_q, num_heads, num_kv_heads, mtp, kv_head_idx, batch_idx, q_stride, q_tile_idx);

    float scores_max[Mloop];
    float scores_sum[Mloop];
    float4_t acc_o[Mloop][HEAD_SIZE_V / 16];
    attention_initialize<Mloop, HEAD_SIZE_V>(scores_max, scores_sum, acc_o);

    // Fix the page-to-warp mapping for causal verification. Wrap whole groups
    // of pages over the reserved CTAs when the context needs more partitions.
    const int start_block_idx = fixed_page_partitions
        ? partition_idx * kFixedPartitionPages
        : static_cast<int>(static_cast<int64_t>(partition_idx) * valid_num_block_pages / valid_num_partition);
    const int end_block_idx = fixed_page_partitions
        ? valid_num_block_pages
        : static_cast<int>(static_cast<int64_t>(partition_idx + 1) * valid_num_block_pages / valid_num_partition);
    const int next_group_step = (balanced_seq_len_tile - 1) * kFixedPartitionPages + NUM_WARPS;

    constexpr int k_head_stride = (PA_LAYOUT_BSHD == LAYOUT) ? HEAD_SIZE : BLOCK_SIZE * HEAD_SIZE;
    constexpr int v_head_stride = (PA_LAYOUT_BSHD == LAYOUT) ? HEAD_SIZE_V : BLOCK_SIZE * HEAD_SIZE_V;
    const cache_t *k_ptr_base = k_cache + kv_head_idx * k_head_stride;
    const cache_t *v_ptr_base = v_cache + kv_head_idx * v_head_stride;

    const int *block_table = block_tables + batch_idx * max_num_blocks_per_seq;

    for (int block_idx = start_block_idx + warp_id; block_idx < end_block_idx;
         block_idx += fixed_page_partitions && block_idx % kFixedPartitionPages >= NUM_WARPS
             ? next_group_step
             : NUM_WARPS)
    {
        // 1个warp处理一个block_page
        const int64_t physical_block_number = static_cast<int64_t>(block_table[block_idx]);
        // 加上 num_blocks 维度的偏移
        const cache_t *k_ptr = k_ptr_base + physical_block_number * k_block_stride;

        // v_cache 形状为 [num_blocks, num_heads, head_size, block_size]
        // v_cache 在 block_size 维度连续, pv gemm时, v 为列主序
        // 加上 num_blocks 维度的偏移
        const cache_t *v_ptr = v_ptr_base + physical_block_number * v_block_stride;

        float4_t s_reg[Mloop][BLOCK_SIZE / 16];
        for (int m = 0; m < Mloop; m++)
        {
            for (int i = 0; i < (BLOCK_SIZE / 16); i++)
            {
                s_reg[m][i] = {0.0f, 0.0f, 0.0f, 0.0f};
            }
        }

        qk_gemm<q_compute_t,
                cache_t,
                is_query_fp16,
                is_kv_fp8,
                is_e4m3,
                LAYOUT,
                Mloop,
                HEAD_SIZE,
                BLOCK_SIZE,
                Q_LDS_PAD,
                NUM_Q_TILES>(k_ptr, smem_q, local_num_heads / num_kv_heads, s_reg, block_idx, valid_seqlen_kv);

        // alibi
        if constexpr (ALIBI_ENABLE)
        {
            alibi_apply<Mloop, BLOCK_SIZE, NUM_Q_TILES>(s_reg,
                                                        alibi_slope,
                                                        num_heads,
                                                        num_kv_heads,
                                                        mtp,
                                                        kv_head_idx,
                                                        q_tile_idx,
                                                        lane_id,
                                                        valid_seqlen_kv,
                                                        block_idx);
        }

        // mtp
        apply_mtp<Mloop, BLOCK_SIZE, NUM_Q_TILES>(
            s_reg, num_heads, num_kv_heads, mtp, kv_head_idx, q_tile_idx, lane_id, valid_seqlen_kv, block_idx);

        // s_reg: S = 2^(S * softmax_scale_log2 - max_current * softmax_scale_log2) = e^(S * softmax_scale - max_current * softmax_scale)
        // scores_max = new_max, raw max, 没有 乘  scale_softmax_log2
        // scores_sum: 对应公式 d(i) = d(i-1) * e^((m(i-1) - m(i)) * softmax_scale) +  row_sum(e^((S - max_current) * softmax_scale))
        // acc_o: O(i-1) = O(i-1) * e^((m(i-1) - m(i)) * softmax_scale)
        softmax_rescale_o<Mloop, HEAD_SIZE_V, BLOCK_SIZE>(s_reg, scores_max, scores_sum, acc_o, scale_softmax_log2);

        pv_gemm<q_compute_t,
                cache_t,
                is_query_fp16,
                is_kv_fp8,
                is_e4m3,
                LAYOUT,
                Mloop,
                HEAD_SIZE_V,
                BLOCK_SIZE,
                NUM_Q_TILES>(smem_v, v_ptr, s_reg, acc_o, block_idx, valid_seqlen_kv, num_kv_heads);
    }

    // Q remains live in LDS throughout the page loop. Prevent an early warp
    // from reusing the same LDS storage for max/sum while another warp reads Q.
    __syncthreads();

    // sink
    if constexpr (SINK_ENABLE)
    {
        // 对 apply_attention_sink 的理解:
        //      sink 为 人为 在 S 矩阵的每一行增加一个元素, 假设为 sink_value
        //      则 new_max = MAX_T(sink_value, old_max), 根据new_max 更新 scores_max, scores_sum, acc_o
        //      包含一下公式:
        //              max = new_max
        //              d(i) = d(i-1) * e^(m(i - 1) - m(i)) + row_sum(e^(xi(j) - mi))
        //              o(i - 1) = o(i - 1) * e^(m(i - 1) - m(i)), sink 对应的 v 为0, 不考虑 pv 项
        if (0 == partition_idx && 0 == warp_id)
        {
            apply_attention_sink<scalar_t, Mloop, HEAD_SIZE_V, NUM_Q_TILES>(scores_max,
                                                                            scores_sum,
                                                                            acc_o,
                                                                            s_aux_ptr,
                                                                            scale_softmax,
                                                                            scale_softmax_log2,
                                                                            warp_id,
                                                                            partition_idx,
                                                                            mtp,
                                                                            num_heads,
                                                                            num_kv_heads,
                                                                            kv_head_idx,
                                                                            q_tile_idx);
        }
    }

    float scores_max_new[Mloop];
    float scores_sum_new[Mloop];

    epilogue_rescale_acco<Mloop, HEAD_SIZE_V, NUM_WARPS>(scores_max,
                                                         scores_sum,
                                                         acc_o,
                                                         scores_max_new,
                                                         scores_sum_new,
                                                         smem_max,
                                                         smem_sum,
                                                         scale_softmax_log2,
                                                         warp_id,
                                                         local_num_heads,
                                                         num_kv_heads);

    // 当前 acc_o 为经过缩放结果, 需要将4个warp的 acc_o 加起来得到 PARTION_SIZE 的输出
    //  通过lds reduce实现
    {
        const int acc_row = lane_id & 15;
        const int acc_col = lane_id >> 4;
        // 每个kv head处理的token q数量
        const int seqlen_q_per_kv_head = num_heads / num_kv_heads;
        // 每个kv head对应的q head数量
        int q_heads_per_kv_head = seqlen_q_per_kv_head / mtp;
        // 当前block处理的q head起始索引, 即当前kv_head_id对应的q_head_id_start
        int head_q_index = q_heads_per_kv_head * kv_head_idx;

        int rows_per_qtile = DIVIDE_ROUND_UP(seqlen_q_per_kv_head, NUM_Q_TILES);
        int tile_start = q_tile_idx * rows_per_qtile;
        int tile_rows = MIN_T(rows_per_qtile, seqlen_q_per_kv_head - tile_start);

        // 若 1 == valid_num_partition, 对应的 out 的形状是 (batch, seqlen_q * num_q_heads, head_dim_v), scalar_t
        // 若 valid_num_partition > 1, 对应的 out_buffer 的形状是(batch, seqlen_q * num_q_heads, max_num_partitions, head_dim_v) scalar_t
        scalar_t *out_ptr_base = nullptr;
        int out_head_stride = 0;
        // num_heads = seqlen_q * num_q_heads
        // out_ptr_base 考虑了 batch 维度, head 维度起始head索引的偏移, 没有考虑 seqlen 维度的偏移
        if (1 == valid_num_partition)
        {
            out_head_stride = HEAD_SIZE_V;
            out_ptr_base = out + batch_idx * num_heads * HEAD_SIZE_V + head_q_index * HEAD_SIZE_V;
        }
        else
        {
            out_head_stride = balanced_seq_len_tile * HEAD_SIZE_V;
            // out_tmp_offset 元素, 为预留的 max sum buffer
            out_ptr_base = out_tmp + out_tmp_offset + batch_idx * num_heads * out_head_stride +
                           head_q_index * out_head_stride + partition_idx * HEAD_SIZE_V;
        }

        // In multi-query attention every flattened query row is already in output order.
        auto output_row = [&](int row) {
#if defined(__gfx936__)
            if constexpr (LAYOUT == PA_LAYOUT_CUSTOM && is_kv_fp8 && !is_e4m3 && std::is_same<scalar_t, uint16_t>::value && PA_USE_FIXED_PAGE_PARTITIONS == 0)
            {
                if (num_kv_heads == 1)
                    return row;
            }
#endif
            return (row / q_heads_per_kv_head) * (num_kv_heads * q_heads_per_kv_head) + row % q_heads_per_kv_head;
        };
        // lds reduce 每个迭代处理 NUM_WARPS * 16x16 *4 的数据, 保证每个线程 b128 的写出, 且每个warp需要写
        constexpr int num_16x64_tiles = Mloop * (HEAD_SIZE_V / 64);
        // lds 形状为(NUM_WARPS, WARP_SIZE * 4)
        float *smem_reduce = (float *)shared_mem;
        // The four waves exchange partials through LDS. Global output stores can
        // drain independently while the next tile occupies the same LDS addresses.
        auto sync_reduction_tile = [](bool reuse_lds) {
#if defined(__gfx936__)
            if constexpr (LAYOUT == PA_LAYOUT_CUSTOM && is_kv_fp8 && !is_e4m3 && std::is_same<scalar_t, uint16_t>::value && PA_USE_FIXED_PAGE_PARTITIONS == 0)
            {
                if (reuse_lds)
                    lds_barrier();
                return;
            }
#endif
            __syncthreads();
        };
        for (int tile_idx = 0; tile_idx < num_16x64_tiles; tile_idx++)
        {
            const int tile_idx_row = tile_idx / (HEAD_SIZE_V / 64);
            const int tile_idx_col = tile_idx % (HEAD_SIZE_V / 64);
            for (int j = 0; j < 4; j++)
            {
                *(smem_reduce + warp_id * 16 * (64 + REDUCE_LDS_PAD) + acc_row * (64 + REDUCE_LDS_PAD) + acc_col +
                  4 * j + 16 * 0) = (acc_o[tile_idx_row][tile_idx_col * 4 + 0])[j];
                *(smem_reduce + warp_id * 16 * (64 + REDUCE_LDS_PAD) + acc_row * (64 + REDUCE_LDS_PAD) + acc_col +
                  4 * j + 16 * 1) = (acc_o[tile_idx_row][tile_idx_col * 4 + 1])[j];
                *(smem_reduce + warp_id * 16 * (64 + REDUCE_LDS_PAD) + acc_row * (64 + REDUCE_LDS_PAD) + acc_col +
                  4 * j + 16 * 2) = (acc_o[tile_idx_row][tile_idx_col * 4 + 2])[j];
                *(smem_reduce + warp_id * 16 * (64 + REDUCE_LDS_PAD) + acc_row * (64 + REDUCE_LDS_PAD) + acc_col +
                  4 * j + 16 * 3) = (acc_o[tile_idx_row][tile_idx_col * 4 + 3])[j];
            }
            sync_reduction_tile(true);

            int out_r2g_row = threadIdx.x >> 4;
            int out_r2g_col = threadIdx.x & 15;
            int local_row = tile_idx_row * 16 + out_r2g_row;

            // 边界限制
            if (local_row < tile_rows)
            {
                // row / q_heads_per_kv_head 表示当前行对应 out 的 token id
                //   例如: num_q_heads = 16, seqlen_q = 2, num_kv_heads = 2
                //         则 q_heads_per_kv_head = num_q_heads / num_kv_heads = 8
                //            seqlen_q_per_kv_head = num_q_heads * seqlen_q / num_kv_heads = 16
                //            kv_head_idx = 0时, seqlen_q_per_kv_head 的 0-7 对应 out token0 的 head0-7, 8-15 对应 token1 的 head0-7
                //            kv_head_idx = 1时, seqlen_q_per_kv_head 的 0-7 对应 out token0 的 head8-16, 8-15 对应 token1 的 head8-15

                //      num_kv_heads * q_heads_per_kv_head 为 num_q_heads
                //      (row / q_heads_per_kv_head) * (num_kv_heads * q_heads_per_kv_head) 含义是 当前 row 对应的 q_token_id 的 q_head 偏移
                //      row % q_heads_per_kv_head + head_q_index, 对应当前行的实际的 q_head 的索引
                int global_row = tile_start + local_row;

                const int out_row = output_row(global_row);
                const int our_col = tile_idx_col * 64 + out_r2g_col * 4;
                float4_t sums = {
                    0.0f,
                    0.0f,
                    0.0f,
                    0.0f,
                };
                for (int i = 0; i < NUM_WARPS; i++)
                {
                    float4_t temp_value = *((float4_t *)(smem_reduce + i * 16 * (64 + REDUCE_LDS_PAD) +
                                                         out_r2g_row * (64 + REDUCE_LDS_PAD) + out_r2g_col * 4));
                    sums[0] += temp_value[0];
                    sums[1] += temp_value[1];
                    sums[2] += temp_value[2];
                    sums[3] += temp_value[3];
                }

                using scalarx4_t = __attribute__((__vector_size__(4 * sizeof(scalar_t)))) scalar_t;
                scalarx4_t out_sums = {from_float<scalar_t>(sums[0]),
                                       from_float<scalar_t>(sums[1]),
                                       from_float<scalar_t>(sums[2]),
                                       from_float<scalar_t>(sums[3])};
                *((scalarx4_t *)(out_ptr_base + out_row * out_head_stride + our_col)) = out_sums;
            }
            sync_reduction_tile(tile_idx + 1 < num_16x64_tiles);
        }

        // 保存 max sum
        if (valid_num_partition > 1)
        {
            // max, sum 形状为 (batch, seqlen_q, num_q_heads, max_num_partitions)
            if (warp_id == 0 && acc_col == 0)
            {
                for (int m = 0; m < Mloop; m++)
                {
                    int local_row = m * 16 + acc_row;
                    if (local_row < tile_rows)
                    {
                        int global_row = tile_start + local_row;
                        int out_row = output_row(global_row);
                        int offset = batch_idx * num_heads * balanced_seq_len_tile +
                                     (head_q_index + out_row) * balanced_seq_len_tile + partition_idx;
                        float *exp_sums = reinterpret_cast<float *>(out_tmp);
                        // max_tmp_offset 元素单位
                        float *max = reinterpret_cast<float *>(out_tmp + max_tmp_offset);

                        exp_sums[offset] = scores_sum_new[m];
                        // 此处存到 global 的 max 经过 scale_softmax_log2
                        max[offset] = scores_max_new[m] * scale_softmax_log2;
                    }
                }
            }
        }
    }
    return;
}

template <typename scalar_t,
          typename query_t,
          typename cache_t,
          bool is_e4m3,
          int HEAD_SIZE,
          int HEAD_SIZE_V,
          int LAYOUT>
void paged_attention_launcher_generic(Paged_attention_params &params, cudaStream_t stream);

template <typename scalar_t,
          typename query_t,
          typename cache_t,
          bool is_e4m3,
          int HEAD_SIZE,
          int HEAD_SIZE_V,
          int LAYOUT>
void paged_attention_launcher(Paged_attention_params &params, cudaStream_t stream)
{
    // --- The arch native implementations come first -------------------------
    // Every launch_direct decides for itself whether it can take this set of
    // arguments (layout, dtype, head size, rows per KV head, scaling, alignment,
    // partition budget). Returning false declines and falls back to the generic
    // custom path below. The arch side uses the older device parameter ABI, which
    // to_arch_params adapts to.
    //
    // What the #if is for: an arch kernel carries instructions specific to that
    // arch, which the device compilation pass of another arch must not see, while
    // the host pass needs to see all of them in order to instantiate.
    if (!arch_launch_direct<scalar_t, query_t, cache_t, is_e4m3, HEAD_SIZE, HEAD_SIZE_V, LAYOUT>(params, stream))
    {
        paged_attention_launcher_generic<scalar_t, query_t, cache_t, is_e4m3, HEAD_SIZE, HEAD_SIZE_V, LAYOUT>(params,
                                                                                                              stream);
    }
}

template <typename scalar_t,
          typename query_t,
          typename cache_t,
          bool is_e4m3,
          int HEAD_SIZE,
          int HEAD_SIZE_V,
          int LAYOUT>
void paged_attention_launcher_generic(Paged_attention_params &params, cudaStream_t stream)
{
    constexpr int BLOCK_SIZE = 64;
    constexpr int NUM_THREADS = 256;
    constexpr int NUM_WARPS = NUM_THREADS / WARP_SIZE;

    // Padding 缓解 bc, 单位字节
    constexpr int Q_LDS_PAD = is_e4m3 ? 16 : 8;
    constexpr int REDUCE_LDS_PAD = 4;

    constexpr bool SINK_ENABLE = false;
    constexpr bool ALIBI_ENABLE = false;

    constexpr bool fixed_page_partitions = PA_USE_FIXED_PAGE_PARTITIONS != 0;

    REUSEKV_SWITCH(params.reuse_kv, [&] {
        // Q 维度的线程块数
        constexpr int NUM_Q_TILES = DIVIDE_ROUND_UP(REUSE_KV_TIMES, 32);
        // 每个Q维度的线程块处理的 REUSE_KV_TIMES
        constexpr int Q_TILE = DIVIDE_ROUND_UP(REUSE_KV_TIMES, NUM_Q_TILES);

        using Kernel_traits = PA_kernel_traits<HEAD_SIZE,
                                               HEAD_SIZE_V,
                                               scalar_t,
                                               query_t,
                                               cache_t,
                                               REUSE_KV_TIMES,
                                               LAYOUT,
                                               SINK_ENABLE,
                                               ALIBI_ENABLE,
                                               NUM_THREADS,
                                               NUM_WARPS,
                                               BLOCK_SIZE,
                                               is_e4m3,
                                               Q_LDS_PAD,
                                               REDUCE_LDS_PAD,
                                               NUM_Q_TILES,
                                               Q_TILE>;

        using Config = PA_kernel_config<Kernel_traits>;
        Config kernel_config(params.num_kv_heads, params.balanced_seq_len_tile, params.batch);

        paged_attention_opt_kernel<scalar_t,
                                   query_t,
                                   cache_t,
                                   is_e4m3,
                                   HEAD_SIZE,
                                   HEAD_SIZE_V,
                                   BLOCK_SIZE,
                                   NUM_THREADS,
                                   Q_TILE,
                                   Q_LDS_PAD,
                                   REDUCE_LDS_PAD,
                                   SINK_ENABLE,
                                   ALIBI_ENABLE,
                                   NUM_Q_TILES,
                                   LAYOUT,
                                   Config::SMEM_SIZE_Q_BYTE,
                                   Config::SMEM_SIZE_V_BYTE,
                                   Config::SMEM_SIZE_REDUCE_BYTE>
            <<<kernel_config.grid_size, kernel_config.block_size, Config::SMEM_SIZE_TOTAL_BYTE, stream>>>(
                reinterpret_cast<scalar_t *>(params.out_ptr),
                reinterpret_cast<scalar_t *>(params.out_tmp),
                reinterpret_cast<query_t *>(params.query_ptr),
                reinterpret_cast<cache_t *>(params.key_cache_ptr),
                reinterpret_cast<cache_t *>(params.value_cache_ptr),
                params.num_heads,
                params.num_kv_heads,
                params.block_tables_ptr,
                params.seq_lens_ptr,
                params.max_num_blocks_per_seq,
                reinterpret_cast<const float *>(params.alibi_slopes_ptr),
                params.q_stride,
                params.k_block_stride,
                params.v_block_stride,
                params.balanced_seq_len_tile,
                reinterpret_cast<const scalar_t *>(params.s_aux_ptr),
                params.mtp,
                fixed_page_partitions);

        if (params.balanced_seq_len_tile > 1)
        {
            dim3 reduce_grid_size(params.num_heads, params.batch);
            if constexpr (LAYOUT == PA_LAYOUT_CUSTOM && !is_e4m3 && std::is_same<cache_t, uint8_t>::value &&
                          !fixed_page_partitions)
            {
                if (params.use_gfx936 && params.balanced_seq_len_tile <= 512)
                {
                    const int smem = (2 * params.balanced_seq_len_tile + 4 * HEAD_SIZE_V + 4) * sizeof(float);
                    paged_attention_combine_parallel<scalar_t, HEAD_SIZE_V, BLOCK_SIZE>
                        <<<reduce_grid_size, 256, smem, stream>>>(reinterpret_cast<scalar_t *>(params.out_ptr),
                            reinterpret_cast<const scalar_t *>(params.out_tmp), params.seq_lens_ptr,
                            params.balanced_seq_len_tile, params.num_heads);
                    return;
                }
            }
            dim3 reduce_block_size(64);
            int reduce_smem_size = params.balanced_seq_len_tile * 2 * sizeof(float);
            paged_attention_combine_opt<scalar_t, HEAD_SIZE_V, 64, BLOCK_SIZE>
                <<<reduce_grid_size, reduce_block_size, reduce_smem_size, stream>>>(
                    reinterpret_cast<scalar_t *>(params.out_ptr),
                    reinterpret_cast<scalar_t *>(params.out_tmp),
                    params.seq_lens_ptr,
                    params.balanced_seq_len_tile,
                    params.num_heads,
                    fixed_page_partitions ? params.mtp : 0);
        }
    });
}

#endif //  PAGED_ATTENTION_LAUNCH_TEMPLATE_H