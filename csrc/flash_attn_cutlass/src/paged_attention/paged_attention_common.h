// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_COMMON_H
#define PAGED_ATTENTION_COMMON_H

#include "hip/hip_runtime.h"
#include "paged_attention.h"
#include <map>
#include <mutex>
#include <utility>
#include <string.h>

__forceinline__ int get_num_cus()
{
    int device = 0;
    TORCH_CHECK(0 == hipGetDevice(&device), "hipGetDevice fail!");
    hipDeviceProp_t prop;
    TORCH_CHECK(0 == hipGetDeviceProperties(&prop, device), "hipGetDeviceProperties fail!");
    return prop.multiProcessorCount;
}

__forceinline__ int get_num_simds()
{
    int device = 0;
    TORCH_CHECK(0 == hipGetDevice(&device), "hipGetDevice fail!");
    hipDeviceProp_t prop;
    TORCH_CHECK(0 == hipGetDeviceProperties(&prop, device), "hipGetDeviceProperties fail!");
    return 4 * prop.multiProcessorCount;
}

inline int pa_budget_batch(int batch)
{
    return PA_PARTITION_SIZE_FIXED == 1 ? 1 : batch;
}

inline int64_t pa_temp_out_bytes()
{
    return PA_PARTITION_SIZE_FIXED == 1 ? 500LL * 1024 * 1024 : 200000000LL;
}

__forceinline__ std::string get_arch_name()
{
    int device = 0;
    TORCH_CHECK(0 == hipGetDevice(&device), "hipGetDevice fail!");
    hipDeviceProp_t prop;
    TORCH_CHECK(0 == hipGetDeviceProperties(&prop, device), "hipGetDeviceProperties fail!");
    std::string arch_name(prop.gcnArchName);
    arch_name = arch_name.substr(0, arch_name.find(':'));
    return arch_name;
}

constexpr int kMinPartitionPages = 4;
constexpr int kFixedPartitionPages = 8;

__host__ __device__ __forceinline__ int get_valid_num_partitions(int valid_num_block_pages,
                                                               int balanced_seq_len_tile,
                                                               int partition_pages = kMinPartitionPages)
{
    const int needed_partitions = DIVIDE_ROUND_UP(valid_num_block_pages, partition_pages);
    return MAX_T(1, MIN_T(balanced_seq_len_tile, needed_partitions));
}

template <typename scalarx8_t>
static __device__ __forceinline__ void inline_global_load_dwordx4_no_wait(scalarx8_t &data, const uint64_t *addr)
{
    __builtin_amdgcn_sched_barrier(0);
    // 不使用 glc slc
    asm volatile("global_load_dwordx4 %0 %1 off\n" : "=v"(data) : "v"(addr));
    __builtin_amdgcn_sched_barrier(0);
    return;
}

template <typename scalarx4_t>
static __device__ __forceinline__ void inline_global_load_dwordx2_no_wait(scalarx4_t &data, const uint64_t *addr)
{
    __builtin_amdgcn_sched_barrier(0);
    // 不使用 glc slc
    asm volatile("global_load_dwordx2 %0 %1 off\n" : "=v"(data) : "v"(addr));
    __builtin_amdgcn_sched_barrier(0);
    return;
}

template <typename scalarx2_t>
static __device__ __forceinline__ void inline_global_load_dword_no_wait(scalarx2_t &data, const uint64_t *addr)
{
    __builtin_amdgcn_sched_barrier(0);
    // 不使用 glc slc
    asm volatile("global_load_dword %0 %1 off\n" : "=v"(data) : "v"(addr));
    __builtin_amdgcn_sched_barrier(0);
    return;
}

static __device__ __forceinline__ void inline_wait_vmcnt(const int wait_count = 0)
{
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(%0)\n" ::"n"(wait_count));
    __builtin_amdgcn_sched_barrier(0);
    return;
}

template <typename T> static __forceinline__ __device__ T __shfl_xor_tmp(T x, const int lane_mask)
{
    int lane_id = threadIdx.x & 63;
    // 当lane_mask = 32, lane_id ^ lane_mask的作用是 lane 0~31  → lane 32~63, lane 32~63 → lane 0~31
    // << 2 的目的是 __builtin_amdgcn_ds_bpermute 的第一个参数是 字节偏移, sizeof(float) = 4
    // 此函数的功能是交换t0 t32, t1 t33...线程数据
    int index = (lane_id ^ lane_mask) << 2;
    int res = __builtin_amdgcn_ds_bpermute(index, *(int *)&x); // attention, __builtin only support int
    return *(T *)&res;
}

template <typename T> static __forceinline__ __device__ T __shfl_swap16(T x)
{
    // 含义为 result[lane_id] = x[lane_id ^ 16];
    // 作用是交换laneid 0-15/16-31的数据  并交换32-47/48-63的数据
    int result = __builtin_amdgcn_ds_swizzle(*(int *)&x, 0x401F);
    return *(T *)&result;
}

template <typename scalarx4_t, bool is_half>
static __forceinline__ __device__ void
builtin_amdgcn_mmac(const scalarx4_t &reg_a, const scalarx4_t &reg_b, float4_t &reg_c)
{
    if constexpr (is_half)
    {
        reg_c = __builtin_hcu_mmac_f32_16x16x16_f16(reg_a, reg_b, reg_c);
    }
    else
    {
        reg_c = __builtin_hcu_mmac_f32_16x16x16_bf16(*(v4bh *)&reg_a, *(v4bh *)&reg_b, reg_c);
    }
}

template <typename scalar_t> static __device__ __forceinline__ scalar_t from_float(float f)
{
    scalar_t out;
    if constexpr (std::is_same<scalar_t, _Float16>::value || std::is_same<scalar_t, float>::value)
    {
        out = f;
    }
    else
    {
        uint32_t u = *(uint32_t *)(&f);
        // u += 0x7fff + ((u >> 16) & 1);
        u += 0x8000;
        out = u >> 16;
    }
    return out;
}

template <typename scalarx8_t, typename scalar_t, bool is_e4m3>
static __forceinline__ __device__ scalarx8_t decode_fp8x8_to_b16x8(const uint8x8_t &raw)
{
    scalarx8_t out;
    for (int i = 0; i < 8; i++)
    {
        out[i] = uint82half<scalar_t, is_e4m3>(raw[i]);
    }
    return out;
}

template <typename scalarx4_t, typename scalar_t, bool is_e4m3>
static __forceinline__ __device__ scalarx4_t decode_fp8x4_to_b16x4(const uint8x4_t &raw)
{
    scalarx4_t out;
    for (int i = 0; i < 4; i++)
    {
        out[i] = uint82half<scalar_t, is_e4m3>(raw[i]);
    }
    return out;
}

template <int Mloop, int HEAD_SIZE_V>
__forceinline__ __device__ void
attention_initialize(float scores_max[Mloop], float scores_sum[Mloop], float4_t acc_o[Mloop][HEAD_SIZE_V / 16])
{
    for (int m = 0; m < Mloop; m++)
    {
        scores_max[m] = -FLT_MAX;
        scores_sum[m] = 0.0f;
    }
    for (int m = 0; m < Mloop; m++)
    {
        for (int i = 0; i < (HEAD_SIZE_V / 16); i++)
        {
            (acc_o[m][i])[0] = 0.0f;
            (acc_o[m][i])[1] = 0.0f;
            (acc_o[m][i])[2] = 0.0f;
            (acc_o[m][i])[3] = 0.0f;
        }
    }
    return;
}

template <int Mloop, int BLOCK_SIZE>
__forceinline__ __device__ void
reduce_max(float4_t scores[Mloop][BLOCK_SIZE / 16], float scores_max[Mloop], float scores_max_cur[Mloop])
{
    for (int m = 0; m < Mloop; m++)
    {
        float max = -INFINITY;
        // 线程内 max
        for (int i = 0; i < (BLOCK_SIZE / 16); i++)
        {
            for (int j = 0; j < 4; j++)
            {
                max = MAX_T(max, (scores[m][i])[j]);
            }
        }

        // 线程间 max, 如 0 16 32 48为一组
        // 假设t0 t16 t32 t48中的值分别为0 1 2 3
        // __shfl_xor_tmp(max, 32) 之后, 结果为2 3 2 3
        // __shfl_swap16(max) 之后, 结果为3 3 3 3
        max = MAX_T(max, __shfl_xor_tmp(max, 32));
        max = MAX_T(max, __shfl_swap16(max));

        scores_max_cur[m] = MAX_T(max, scores_max[m]);
    }

    return;
}

template <int Mloop, int BLOCK_SIZE>
__forceinline__ __device__ void
scale_apply_exp2(float4_t scores[Mloop][BLOCK_SIZE / 16], float scores_max_cur[Mloop], float softmax_scale_log2)
{
    for (int m = 0; m < Mloop; m++)
    {
        const float max_scaled = scores_max_cur[m] == -INFINITY ? 0.0f : scores_max_cur[m] * softmax_scale_log2;
        for (int i = 0; i < (BLOCK_SIZE / 16); i++)
        {
            (scores[m][i])[0] = __builtin_amdgcn_exp2f(((scores[m][i])[0] * softmax_scale_log2) - max_scaled);
            (scores[m][i])[1] = __builtin_amdgcn_exp2f(((scores[m][i])[1] * softmax_scale_log2) - max_scaled);
            (scores[m][i])[2] = __builtin_amdgcn_exp2f(((scores[m][i])[2] * softmax_scale_log2) - max_scaled);
            (scores[m][i])[3] = __builtin_amdgcn_exp2f(((scores[m][i])[3] * softmax_scale_log2) - max_scaled);
        }
    }
    return;
}

template <int Mloop, int BLOCK_SIZE>
__forceinline__ __device__ void reduce_sum(float4_t scores[Mloop][BLOCK_SIZE / 16], float scores_sum_cur[Mloop])
{
    for (int m = 0; m < Mloop; m++)
    {
        for (int i = 0; i < (BLOCK_SIZE / 16); i++)
        {
            for (int j = 0; j < 4; j++)
            {
                scores_sum_cur[m] += (scores[m][i])[j];
            }
        }

        scores_sum_cur[m] += __shfl_xor_tmp(scores_sum_cur[m], 32);
        scores_sum_cur[m] += __shfl_xor_tmp(scores_sum_cur[m], 16);
    }
    return;
}

template <int Mloop, int HEAD_SIZE_V, int BLOCK_SIZE>
__forceinline__ __device__ void softmax_rescale_o(float4_t scores[Mloop][BLOCK_SIZE / 16],
                                                  float scores_max[Mloop],
                                                  float scores_sum[Mloop],
                                                  float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                  float softmax_scale_log2)
{
    float scores_max_cur[Mloop];

    // scores_max: old_max, scores_max_cur: new_max
    reduce_max<Mloop, BLOCK_SIZE>(scores, scores_max, scores_max_cur);

    for (int m = 0; m < Mloop; m++)
    {
        float scores_max_cur_reg = (scores_max_cur[m] == -INFINITY) ? 0.0f : scores_max_cur[m];
        // scores_scale = 2^((max_old - max_new) * softmax_scale_log2) = e^((max_old - max_new) * softmax_scale)
        float scores_scale = __builtin_amdgcn_exp2f((scores_max[m] - scores_max_cur_reg) * softmax_scale_log2);
        // scores_sum = scores_sum * scores_scale, 对应公式d(i-1) = d(i-1) * e^((m(i-1) - m(i)) * softmax_scale)
        scores_sum[m] *= scores_scale;

        // 对应 公式 O(i-1) = O(i-1) * e^((m(i-1) - m(i)) * softmax_scale)
        for (int i = 0; i < (HEAD_SIZE_V / 16); i++)
        {
            (acc_o[m][i])[0] *= scores_scale;
            (acc_o[m][i])[1] *= scores_scale;
            (acc_o[m][i])[2] *= scores_scale;
            (acc_o[m][i])[3] *= scores_scale;
        }
    }
    // 对 scores 计算 指数, 对应公式 e^(xi[j] - m(i))
    // S = 2^(S * softmax_scale_log2 - max_current * softmax_scale_log2) = e^(S * softmax_scale - max_current * softmax_scale)
    scale_apply_exp2<Mloop, BLOCK_SIZE>(scores, scores_max_cur, softmax_scale_log2);

    float scores_sum_cur[Mloop];
    for (int m = 0; m < Mloop; m++)
    {
        scores_sum_cur[m] = 0.0f;
    }

    // scores_sum: old_sum, scores_sum_cur: new_sum
    // 每个线程的 scores_sum_cur 结果为当前行的和
    reduce_sum<Mloop, BLOCK_SIZE>(scores, scores_sum_cur);

    // 更新 sum max
    for (int m = 0; m < Mloop; m++)
    {
        // 对应公式 d(i) = d(i-1) * e^((m(i-1) - m(i)) * softmax_scale) +  row_sum(e^((S - max_current) * softmax_scale))
        scores_sum[m] += scores_sum_cur[m];

        scores_max[m] = scores_max_cur[m];
    }

    return;
}

template <int Mloop, int HEAD_SIZE_V, int NUM_WARPS>
__device__ __forceinline__ void epilogue_rescale_acco(float scores_max[Mloop],
                                                      float scores_sum[Mloop],
                                                      float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                      float scores_max_new[Mloop],
                                                      float scores_sum_new[Mloop],
                                                      float *smem_max,
                                                      float *smem_sum,
                                                      float scale_softmax_log2,
                                                      int warp_id,
                                                      int num_heads,
                                                      int num_kv_heads)
{
    int lane_id = threadIdx.x % WARP_SIZE;
    // warp 间 online
    // max/sum register -> lds
    int scale_row = lane_id & 15;
    int scale_col = lane_id >> 4;
    int seqlen_q_per_kv_head = num_heads / num_kv_heads;
    for (int m = 0; m < Mloop; m++)
    {
        int row = m * 16 + scale_row;
        if (row < seqlen_q_per_kv_head)
        {
            // row 在有效范围内时
            // smem_max 形状为(REUSE_KV_TIMES, NUM_WARPS), 行主序
            // smem_sum 形状为(REUSE_KV_TIMES, NUM_WARPS), 行主序
            if (0 == scale_col)
            {
                smem_max[row * NUM_WARPS + warp_id] = scores_max[m];
                smem_sum[row * NUM_WARPS + warp_id] = scores_sum[m];
            }
        }
    }
    __syncthreads();

    for (int m = 0; m < Mloop; m++)
    {
        scores_max_new[m] = -INFINITY;
    }
    for (int m = 0; m < Mloop; m++)
    {
        int row = m * 16 + scale_row;
        if (row < seqlen_q_per_kv_head)
        {
            for (int i = 0; i < NUM_WARPS; i++)
            {
                scores_max_new[m] = MAX_T(scores_max_new[m], smem_max[row * NUM_WARPS + i]);
            }
        }
    }
    __syncthreads();
    // 当前 scores_max_new 为 PARTION_SIZE 行的最大值

    for (int m = 0; m < Mloop; m++)
    {
        scores_sum_new[m] = 0.0f;
    }
    for (int m = 0; m < Mloop; m++)
    {
        int row = m * 16 + scale_row;
        if (row < seqlen_q_per_kv_head)
        {
            for (int i = 0; i < NUM_WARPS; i++)
            {
                // smem_sum 和 smem_max 对应
                // 因为 smem_max 和 scores_max_new 为 raw max, 所以此处 __builtin_amdgcn_exp2f 需要乘 scale_softmax_log2
                scores_sum_new[m] +=
                    smem_sum[row * NUM_WARPS + i] *
                    __builtin_amdgcn_exp2f((smem_max[row * NUM_WARPS + i] - scores_max_new[m]) * scale_softmax_log2);
            }
        }
    }
    __syncthreads();
    // 当前 scores_sum_new 为 PARTION_SIZE 行的 expsum

    // rescale acc_o
    for (int m = 0; m < Mloop; m++)
    {
        int row = m * 16 + scale_row;
        float acc_rescale = 1.0f / (scores_sum_new[m] + 1e-6f);
        if (row < seqlen_q_per_kv_head)
        {
            for (int i = 0; i < HEAD_SIZE_V / 16; i++)
            {
                // 因为 smem_max 和 scores_max_new 为 raw max, 所以此处 __builtin_amdgcn_exp2f 需要乘 scale_softmax_log2
                acc_o[m][i] *=
                    __builtin_amdgcn_exp2f((scores_max[m] - scores_max_new[m]) * scale_softmax_log2) * acc_rescale;
            }
        }
    }
    return;
}

template <typename scalarx8_t, typename scalar_t, int HEAD_SIZE, int NUM_THREADS, int Q_LDS_PAD = 0>
__forceinline__ __device__ void prefetch_q_to_lds(const scalar_t *q,
                                                  scalar_t *smem_q,
                                                  int num_heads,
                                                  int num_kv_heads,
                                                  int mtp,
                                                  int kv_head_idx,
                                                  int batch_idx,
                                                  int q_stride)
{
    int tid = threadIdx.x;
    int num_q_heads = num_heads / mtp;
    int num_q_heads_per_kv_head = num_q_heads / num_kv_heads;
    int q_head_idx = num_q_heads_per_kv_head * kv_head_idx;
    const scalar_t *q_ptr = q + batch_idx * q_stride + q_head_idx * HEAD_SIZE;
    int seqlen_q_per_kv_head = num_heads / num_kv_heads;
    int q_seqlen_stride = num_q_heads * HEAD_SIZE;
    int q_seqlen_data_num = num_q_heads_per_kv_head * HEAD_SIZE;

    for (int i = tid * 8; i < seqlen_q_per_kv_head * HEAD_SIZE; i += NUM_THREADS * 8)
    {
        int q_seqlen_idx = i / q_seqlen_data_num;
        int q_offset = q_seqlen_idx * q_seqlen_stride + i % q_seqlen_data_num;
        const int q_row = i / HEAD_SIZE;
        const int q_col = i % HEAD_SIZE;
        *reinterpret_cast<scalarx8_t *>(smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) + q_col) =
            *reinterpret_cast<const scalarx8_t *>(q_ptr + q_offset);
    }
    __syncthreads();
}

template <typename scalarx8_t, typename scalar_t, int HEAD_SIZE, int NUM_THREADS, int Q_LDS_PAD = 0, int NUM_Q_TILES>
__forceinline__ __device__ void prefetch_q_to_lds_qtile(const scalar_t *q,
                                                        scalar_t *smem_q,
                                                        int num_heads,
                                                        int num_kv_heads,
                                                        int mtp,
                                                        int kv_head_idx,
                                                        int batch_idx,
                                                        int q_stride,
                                                        int q_tile_idx)
{
    // Q [num_seqs, seqlen_q, num_q_heads, head_size]
    int tid = threadIdx.x;
    int num_q_heads = num_heads / mtp;
    int num_q_heads_per_kv_head = num_q_heads / num_kv_heads;
    int q_head_idx = num_q_heads_per_kv_head * kv_head_idx;
    const scalar_t *q_ptr = q + batch_idx * q_stride + q_head_idx * HEAD_SIZE;
    int seqlen_q_per_kv_head = num_heads / num_kv_heads;
    int q_seqlen_stride = num_q_heads * HEAD_SIZE;
    int q_seqlen_data_num = num_q_heads_per_kv_head * HEAD_SIZE;

    int rows_per_tile = DIVIDE_ROUND_UP(seqlen_q_per_kv_head, NUM_Q_TILES);
    int start_row = q_tile_idx * rows_per_tile;
    int tile_rows = MIN_T(rows_per_tile, seqlen_q_per_kv_head - start_row);

    int num_q_start = start_row * HEAD_SIZE;
    int num_q_end = num_q_start + tile_rows * HEAD_SIZE;

    for (int i = (tid * 8 + num_q_start); i < num_q_end; i += NUM_THREADS * 8)
    {
        int q_seqlen_idx = i / q_seqlen_data_num;
        int q_offset = q_seqlen_idx * q_seqlen_stride + i % q_seqlen_data_num;
        const int local_i = i - num_q_start;
        const int q_row = local_i / HEAD_SIZE;
        const int q_col = local_i % HEAD_SIZE;
        *reinterpret_cast<scalarx8_t *>(smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) + q_col) =
            *reinterpret_cast<const scalarx8_t *>(q_ptr + q_offset);
    }
    __syncthreads();
}

template <typename scalar_t, int HEAD_SIZE, int NUM_THREADS, int BLOCK_SIZE>
__global__ __launch_bounds__(NUM_THREADS, 1) void paged_attention_combine_opt(
    scalar_t *__restrict__ out,       // [num_seqs, num_heads, head_size]
    scalar_t *out_tmp,                // [num_seqs, seqlen_q * num_q_heads, max_num_partitions,head_size]
    const int *__restrict__ seq_lens, // [num_seqs]
    const int balanced_seq_len_tile,
    int num_heads,
    int fixed_partition_mtp = 0)
{
    // grid_size (num_heads_q * seqlen_q, batch)
    extern __shared__ char shared_mem[];
    int head_idx = blockIdx.x;
    int batch_idx = blockIdx.y;

    // 根据当前batch有效的 seqlen_kv, partition 方向多余的线程块提前退出
    int valid_seqlen_kv = __builtin_amdgcn_readfirstlane(seq_lens[batch_idx]);
    int valid_num_block_pages = DIVIDE_ROUND_UP(valid_seqlen_kv, BLOCK_SIZE);
    const int partition_pages = fixed_partition_mtp > 0 ? kFixedPartitionPages : kMinPartitionPages;
    const int group_partitions = get_valid_num_partitions(valid_num_block_pages, balanced_seq_len_tile, partition_pages);

    if (group_partitions == 1)
    {
        return;
    }

    int valid_num_partition = group_partitions;
    if (fixed_partition_mtp > 0)
    {
        // A causal query must merge only partitions touched by its own prefix.
        const int query_token = head_idx / (num_heads / fixed_partition_mtp);
        const int visible_tokens = valid_seqlen_kv - fixed_partition_mtp + query_token + 1;
        const int visible_pages = DIVIDE_ROUND_UP(visible_tokens, BLOCK_SIZE);
        valid_num_partition = get_valid_num_partitions(visible_pages, balanced_seq_len_tile, partition_pages);
    }

    // block_size = 64
    const int tid = threadIdx.x;
    float *smem_exp_sum = (float *)shared_mem;
    float *smem_max = smem_exp_sum + valid_num_partition;
    float global_exp_sum = 0.0f;
    float max_logit = -INFINITY;
    // max, sum 形状为 (batch, seqlen_q, num_q_heads, max_num_partitions)
    // num_heads = seqlen_q * num_q_heads;
    int offset = batch_idx * num_heads * balanced_seq_len_tile + head_idx * balanced_seq_len_tile;
    const float *exp_sum = (float *)out_tmp;
    const float *max = (float *)(out_tmp + max_tmp_offset);
    const float *max_logits_ptr = max + offset;
    const float *exp_sums_ptr = exp_sum + offset;

    // out 形状为(batch, seqlen_q, num_q_heads, head_dim), scalar_t
    scalar_t *out_ptr = out + batch_idx * num_heads * HEAD_SIZE + head_idx * HEAD_SIZE;
    // temp out 形状为(batch, seqlen_q, num_q_heads, max_num_partitions, head_dim), fp32
    const scalar_t *tmp_out_ptr = out_tmp + out_tmp_offset + offset * HEAD_SIZE;

    if (valid_num_partition == 1)
    {
        // The main kernel used scratch because a later query crosses a partition.
        for (int i = tid; i < HEAD_SIZE; i += NUM_THREADS)
        {
            out_ptr[i] = tmp_out_ptr[i];
        }
        return;
    }

    // max
    // 线程内 加载数据 的最大值
    for (int i = tid; i < valid_num_partition; i += WARP_SIZE)
    {
        const float l = max_logits_ptr[i];
        smem_max[i] = l;
        // 同一循环中将 exp_sum 保存到 lds
        smem_exp_sum[i] = exp_sums_ptr[i];
        max_logit = MAX_T(max_logit, l);
    }
    // warp内, 即线程块内 最大值, 即 valid_num_partition 范围的最大值
    for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
    {
        max_logit = MAX_T(max_logit, __shfl_xor(max_logit, mask));
    }

    __syncthreads();

    // sum
    for (int i = tid; i < valid_num_partition; i += WARP_SIZE)
    {
        // smem_exp_sum[i] 的目的是 减少 global 访存
        const float partition_exp_sum = smem_exp_sum[i];
        if (partition_exp_sum > 0.0f)
        {
            float rescaled_exp_sum = partition_exp_sum * __builtin_amdgcn_exp2f(smem_max[i] - max_logit);
            global_exp_sum += rescaled_exp_sum;
            smem_exp_sum[i] = rescaled_exp_sum;
        }
        else
        {
            smem_exp_sum[i] = 0.0f;
        }
    }
    __syncthreads();
    for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
    {
        global_exp_sum += __shfl_xor(global_exp_sum, mask);
    }
    // 1 / di
    const float inv_global_exp_sum = __fdividef(1.0f, global_exp_sum + 1e-6f);

    constexpr int vec_size_o = HEAD_SIZE / 64;
    constexpr int vec_size = (vec_size_o == 3) ? 4 : vec_size_o;
    using half_vec = __attribute__((__vector_size__(vec_size * sizeof(scalar_t)))) scalar_t;
    using float_vec = __attribute__((__vector_size__(vec_size * sizeof(float)))) float;
    float_vec acc = {0.0f};
    half_vec acc_half;
    if (tid < (HEAD_SIZE / vec_size))
    {
        for (int j = 0; j < valid_num_partition; j++)
        {
            half_vec temp_acc = *((half_vec *)(tmp_out_ptr + j * HEAD_SIZE + tid * vec_size));
            float temp_sum = smem_exp_sum[j] * inv_global_exp_sum;
            for (int i = 0; i < vec_size; i++)
            {
                acc[i] += to_float(temp_acc[i]) * temp_sum;
            }
        }
        for (int i = 0; i < vec_size; i++)
        {
            scalar_t temp;
            from_float(temp, acc[i]);
            acc_half[i] = temp;
        }
        *((half_vec *)(out_ptr + tid * vec_size)) = acc_half;
    }
}

// gfx938: combine 中 FP16 -> FP32 用单独的 v_cvt_f32_f16。否则编译器把 "取打包 FP16 的高半字并转换" 与乘加合并成
// 带 op_sel 的 v_fma_mix_f32; 用 --save-temps 编译时 (先输出 .s 再汇编) 这条指令的 op_sel 会丢失, 高半字被当作低半字读取,
// FP16 输出的奇数列等于前一个偶数列。其他架构与 BF16 仍用 to_float。
template <typename T> __device__ __forceinline__ float combine_parallel_to_float(T x)
{
#if defined(__gfx938__)
    if constexpr (std::is_same<T, _Float16>::value)
    {
        float f;
        asm("v_cvt_f32_f16 %0, %1" : "=v"(f) : "v"(x));
        return f;
    }
#endif
    return to_float(x);
}

template <typename scalar_t, int HEAD_SIZE, int BLOCK_SIZE>
__global__ __launch_bounds__(256, 1) void paged_attention_combine_parallel(scalar_t *__restrict__ out,
                                                                           const scalar_t *__restrict__ out_tmp,
                                                                           const int *__restrict__ seq_lens,
                                                                           int balanced_seq_len_tile,
                                                                           int num_heads)
{
    extern __shared__ char shared_mem[];
    const int tid = threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int warp = tid / WARP_SIZE;
    const int batch_idx = blockIdx.y;
    const int head_idx = blockIdx.x;

    const int valid_seqlen_kv = __builtin_amdgcn_readfirstlane(seq_lens[batch_idx]);
    const int valid_num_block_pages = DIVIDE_ROUND_UP(valid_seqlen_kv, BLOCK_SIZE);
    const int valid_num_partition = get_valid_num_partitions(valid_num_block_pages, balanced_seq_len_tile);
    if (valid_num_partition == 1)
    {
        return;
    }

    float *smem_weight = reinterpret_cast<float *>(shared_mem);
    float *smem_max = smem_weight + balanced_seq_len_tile;
    float *smem_partial = smem_max + balanced_seq_len_tile;
    float *smem_scalar = smem_partial + 4 * HEAD_SIZE;
    const int offset = (batch_idx * num_heads + head_idx) * balanced_seq_len_tile;
    const float *exp_sums = reinterpret_cast<const float *>(out_tmp) + offset;
    const float *max_logits = reinterpret_cast<const float *>(out_tmp + max_tmp_offset) + offset;
    const scalar_t *tmp_out = out_tmp + out_tmp_offset + offset * HEAD_SIZE;

    if (HEAD_SIZE != 128 || valid_num_partition < 256)
    {
        // One warp prepares the same normalized partition weights as the original
        // combine kernel. The remaining warps join for the output reduction.
        if (warp == 0)
        {
            float local_max = -INFINITY;
            for (int i = lane; i < valid_num_partition; i += WARP_SIZE)
            {
                const float value = max_logits[i];
                smem_max[i] = value;
                smem_weight[i] = exp_sums[i];
                local_max = MAX_T(local_max, value);
            }
            for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
            {
                local_max = MAX_T(local_max, __shfl_xor(local_max, mask));
            }
            if (lane == 0)
            {
                smem_scalar[0] = local_max;
            }
        }
        __syncthreads();

        if (warp == 0)
        {
            const float global_max = smem_scalar[0];
            float local_sum = 0.0f;
            for (int i = lane; i < valid_num_partition; i += WARP_SIZE)
            {
                const float exp_sum = smem_weight[i];
                const float weight = exp_sum > 0.0f ? exp_sum * __builtin_amdgcn_exp2f(smem_max[i] - global_max) : 0.0f;
                smem_weight[i] = weight;
                local_sum += weight;
            }
            for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
            {
                local_sum += __shfl_xor(local_sum, mask);
            }
            if (lane == 0)
            {
                smem_scalar[0] = __fdividef(1.0f, local_sum + 1e-6f);
            }
        }
        __syncthreads();
    }
    else
    {
        // Large partitions: spread the max and weight reductions over all four warps.
        constexpr int NUM_WARPS = 256 / WARP_SIZE;
        float local_max = -INFINITY;
        for (int i = tid; i < valid_num_partition; i += 256)
        {
            const float value = max_logits[i];
            smem_max[i] = value;
            smem_weight[i] = exp_sums[i];
            local_max = MAX_T(local_max, value);
        }
        for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
        {
            local_max = MAX_T(local_max, __shfl_xor(local_max, mask));
        }
        if (lane == 0)
            smem_scalar[warp] = local_max;
        __syncthreads();

        if (warp == 0)
        {
            float value = lane < NUM_WARPS ? smem_scalar[lane] : -INFINITY;
            for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
            {
                value = MAX_T(value, __shfl_xor(value, mask));
            }
            if (lane == 0)
                smem_scalar[0] = value;
        }
        __syncthreads();

        const float global_max = smem_scalar[0];
        float local_sum = 0.0f;
        for (int i = tid; i < valid_num_partition; i += 256)
        {
            const float exp_sum = smem_weight[i];
            const float weight = exp_sum > 0.0f ? exp_sum * __builtin_amdgcn_exp2f(smem_max[i] - global_max) : 0.0f;
            smem_weight[i] = weight;
            local_sum += weight;
        }
        for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
        {
            local_sum += __shfl_xor(local_sum, mask);
        }
        if (lane == 0)
            smem_scalar[warp] = local_sum;
        __syncthreads();

        if (warp == 0)
        {
            float value = lane < NUM_WARPS ? smem_scalar[lane] : 0.0f;
            for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
            {
                value += __shfl_xor(value, mask);
            }
            if (lane == 0)
                smem_scalar[0] = __fdividef(1.0f, value + 1e-6f);
        }
        __syncthreads();
    }

    constexpr int vec_size_o = HEAD_SIZE / 64;
    constexpr int vec_size = (vec_size_o == 3) ? 4 : vec_size_o;
    using scalar_vec = __attribute__((__vector_size__(vec_size * sizeof(scalar_t)))) scalar_t;
    using float_vec = __attribute__((__vector_size__(vec_size * sizeof(float)))) float;
    const float inv_sum = smem_scalar[0];
    float_vec acc0 = {0.0f};
    float_vec acc1 = {0.0f};
    float_vec acc2 = {0.0f};
    float_vec acc3 = {0.0f};
    if (lane < HEAD_SIZE / vec_size)
    {
        int j = warp;
        for (; j + 12 < valid_num_partition; j += 16)
        {
            const scalar_vec value0 = *reinterpret_cast<const scalar_vec *>(tmp_out + j * HEAD_SIZE + lane * vec_size);
            const scalar_vec value1 =
                *reinterpret_cast<const scalar_vec *>(tmp_out + (j + 4) * HEAD_SIZE + lane * vec_size);
            const scalar_vec value2 =
                *reinterpret_cast<const scalar_vec *>(tmp_out + (j + 8) * HEAD_SIZE + lane * vec_size);
            const scalar_vec value3 =
                *reinterpret_cast<const scalar_vec *>(tmp_out + (j + 12) * HEAD_SIZE + lane * vec_size);
            const float weight0 = smem_weight[j] * inv_sum;
            const float weight1 = smem_weight[j + 4] * inv_sum;
            const float weight2 = smem_weight[j + 8] * inv_sum;
            const float weight3 = smem_weight[j + 12] * inv_sum;
            for (int i = 0; i < vec_size; ++i)
            {
                acc0[i] += combine_parallel_to_float(value0[i]) * weight0;
                acc1[i] += combine_parallel_to_float(value1[i]) * weight1;
                acc2[i] += combine_parallel_to_float(value2[i]) * weight2;
                acc3[i] += combine_parallel_to_float(value3[i]) * weight3;
            }
        }
        for (; j < valid_num_partition; j += 4)
        {
            const scalar_vec value = *reinterpret_cast<const scalar_vec *>(tmp_out + j * HEAD_SIZE + lane * vec_size);
            const float weight = smem_weight[j] * inv_sum;
            for (int i = 0; i < vec_size; ++i)
            {
                acc0[i] += combine_parallel_to_float(value[i]) * weight;
            }
        }
        for (int i = 0; i < vec_size; ++i)
        {
            smem_partial[warp * HEAD_SIZE + lane * vec_size + i] = (acc0[i] + acc1[i]) + (acc2[i] + acc3[i]);
        }
    }
    __syncthreads();

    if (warp == 0 && lane < HEAD_SIZE / vec_size)
    {
        scalar_vec result;
        for (int i = 0; i < vec_size; ++i)
        {
            const int col = lane * vec_size + i;
            const float sum = smem_partial[col] + smem_partial[HEAD_SIZE + col] + smem_partial[2 * HEAD_SIZE + col] +
                              smem_partial[3 * HEAD_SIZE + col];
            scalar_t converted;
            from_float(converted, sum);
            result[i] = converted;
        }
        scalar_t *out_head = out + (batch_idx * num_heads + head_idx) * HEAD_SIZE;
        *reinterpret_cast<scalar_vec *>(out_head + lane * vec_size) = result;
    }
}

// -------------------------------------------------------------------------
// Support code for the arch native paths (gfx92a / gfx936 / gfx938)
// -------------------------------------------------------------------------

// What the arch native paths (gfx92a / gfx936 / gfx938) depend on: page resource
// descriptors and raw buffer loads, the direct softmax/combine with its ticket
// counters, FP8 hardware decoding, and PagedAttentionOptPolicy. The generic
// custom path uses none of it.
//
// Instruction sequences are kept verbatim: the arch kernels' performance depends
// on these specific instructions.

struct PagedAttentionOptPolicy
{
    static constexpr int stages = 2;
    static constexpr int block_size = 64;
    static constexpr int num_threads = 256;
    static constexpr int q_lds_pad = 8;
    static constexpr int reduce_lds_pad = 4;
    static constexpr int max_q_rows_per_tile = 32;
};

// E4M3FN has signed zero, subnormals and a NaN at magnitude 0x7f.
// The legacy software conversion does not cover these values on gfx936.
template <typename scalar_t, bool is_e4m3> static __forceinline__ __device__ scalar_t pa_decode_fp8_to_b16(uint8_t raw)
{
    if constexpr (is_e4m3)
    {
#if defined(__gfx92a__) || defined(__gfx938__)
        const float value = __builtin_hcu_cvt_f32_fp8(raw, false, 0, 0);
#else
        const int exponent = (raw >> 3) & 15;
        const int mantissa = raw & 7;
        float value;
        if ((raw & 0x7f) == 0x7f)
        {
            value = __builtin_bit_cast(float, uint32_t(0x7fc00000));
        }
        else if (exponent == 0)
        {
            value = float(mantissa) * (1.0f / 512.0f);
        }
        else
        {
            value = __builtin_bit_cast(float, uint32_t(exponent + 120) << 23) * (1.0f + float(mantissa) * 0.125f);
        }
        if (raw & 0x80)
            value = -value;
#endif
        return from_float<scalar_t>(value);
    }
    else
    {
        return uint82half<scalar_t, false>(raw);
    }
}

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
// ---------------------------------------------------------------------------
// gfx936 direct page path: helpers that do not depend on the KV layout.
// Addressing of V, the PV tile and the epilogue stay in the layout headers.
// ---------------------------------------------------------------------------

template <int NW> struct dword_vec;
template <> struct dword_vec<1>
{
    using type = uint32_t;
};
template <> struct dword_vec<2>
{
    using type = uint32_t __attribute__((ext_vector_type(2)));
};
template <> struct dword_vec<3>
{
    using type = uint32_t __attribute__((ext_vector_type(3)));
};
template <> struct dword_vec<4>
{
    using type = uint32_t __attribute__((ext_vector_type(4)));
};

using half4_v = __attribute__((__vector_size__(4 * sizeof(_Float16)))) _Float16;

// K/V use buffer loads: the page base address sits in an SGPR resource
// descriptor, and each lane keeps only one page-independent 32-bit offset.
using buffer_rsrc_t = int __attribute__((ext_vector_type(4)));
__device__ typename dword_vec<4>::type
raw_buffer_load_b128(buffer_rsrc_t rsrc, int voffset, int soffset, int aux) __asm("llvm.amdgcn.raw.buffer.load.v4i32");
__device__ typename dword_vec<2>::type
raw_buffer_load_b64(buffer_rsrc_t rsrc, int voffset, int soffset, int aux) __asm("llvm.amdgcn.raw.buffer.load.v2i32");
__device__ uint32_t raw_buffer_load_b32(buffer_rsrc_t rsrc,
                                        int voffset,
                                        int soffset,
                                        int aux) __asm("llvm.amdgcn.raw.buffer.load.i32");
// HEAD_SIZE_V == 192: 12 channels per lane
__device__ typename dword_vec<3>::type
raw_buffer_load_b96(buffer_rsrc_t rsrc, int voffset, int soffset, int aux) __asm("llvm.amdgcn.raw.buffer.load.v3i32");

template <int NW>
__device__ __forceinline__ typename dword_vec<NW>::type
raw_buffer_load_dwords(buffer_rsrc_t rsrc, int voffset, int soffset)
{
    if constexpr (NW == 4)
        return raw_buffer_load_b128(rsrc, voffset, soffset, 0);
    else if constexpr (NW == 3)
        return raw_buffer_load_b96(rsrc, voffset, soffset, 0);
    else if constexpr (NW == 2)
        return raw_buffer_load_b64(rsrc, voffset, soffset, 0);
    else
        return raw_buffer_load_b32(rsrc, voffset, soffset, 0);
}

__device__ __forceinline__ buffer_rsrc_t make_page_rsrc(const uint8_t *page)
{
    const uint64_t addr = reinterpret_cast<uint64_t>(page);
    buffer_rsrc_t rsrc;
    rsrc[0] = static_cast<int>(addr & 0xffffffffu);
    rsrc[1] = static_cast<int>(addr >> 32);  // stride = 0
    rsrc[2] = static_cast<int>(0x80000000u); // num_records
    rsrc[3] = 0x00020000;                    // 32-bit data format
    return rsrc;
}

template <typename scalarx4_t, bool is_query_fp16> __device__ __forceinline__ scalarx4_t decode_e5m2x4_b16(uint32_t raw)
{
    using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
    using half2_v = _Float16 __attribute__((ext_vector_type(2)));
    const uint32_t h01 = __builtin_amdgcn_perm(raw, raw, 0x010C000Cu);
    const uint32_t h23 = __builtin_amdgcn_perm(raw, raw, 0x030C020Cu);
    if constexpr (is_query_fp16)
    {
        return __builtin_bit_cast(scalarx4_t, (u32x2){h01, h23});
    }
    else
    {
        const half2_v a = __builtin_bit_cast(half2_v, h01);
        const half2_v b = __builtin_bit_cast(half2_v, h23);
        const uint32_t p01 = __builtin_amdgcn_perm(
            __builtin_bit_cast(uint32_t, (float)a[1]), __builtin_bit_cast(uint32_t, (float)a[0]), 0x07060302u);
        const uint32_t p23 = __builtin_amdgcn_perm(
            __builtin_bit_cast(uint32_t, (float)b[1]), __builtin_bit_cast(uint32_t, (float)b[0]), 0x07060302u);
        return __builtin_bit_cast(scalarx4_t, (u32x2){p01, p23});
    }
}

constexpr float DIRECT_SOFTMAX_RESCALE_LOG2 = 8.0f;

// Preserve the subtraction before multiplication. Under fast-math the compiler
// may turn (a-b)*scale into a fused multiply-add; equal -FLT_MAX sentinels
// then leave a large rounding residual and exp2 can overflow.
__device__ __forceinline__ float direct_exp_difference(float a, float b, float scale)
{
    float difference;
    asm("v_sub_f32 %0, %1, %2" : "=v"(difference) : "v"(a), "v"(b));
    return __builtin_amdgcn_exp2f(difference * scale);
}

// FAST (row-split main loop): row maximum via v_max_f32, exp2 argument via fma
template <int Mloop, int HEAD_SIZE_V, int NT, bool FAST = false>
__device__ __forceinline__ void direct_softmax(float4_t s_reg[Mloop][NT],
                                               float scores_max[Mloop],
                                               float scores_sum[Mloop],
                                               float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                               float scale_log2,
                                               bool first_page)
{
    auto vmax = [](float a, float b) {
        if constexpr (FAST)
            return __builtin_fmaxf(a, b);
        else
            return MAX_T(a, b);
    };
    float row_max[Mloop];
    bool rescale = false;
#pragma unroll
    for (int m = 0; m < Mloop; ++m)
    {
        float4_t partial = s_reg[m][0];
#pragma unroll
        for (int i = 1; i < NT; ++i)
        {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                partial[j] = vmax(partial[j], (s_reg[m][i])[j]);
        }
        float value = vmax(vmax(partial[0], partial[1]), vmax(partial[2], partial[3]));
        value = vmax(value, __shfl_xor_tmp(value, 32));
        value = vmax(value, __shfl_swap16(value));
        row_max[m] = vmax(value, scores_max[m]);
        rescale |= (row_max[m] - scores_max[m]) * scale_log2 > DIRECT_SOFTMAX_RESCALE_LOG2;
    }
    if (__any(rescale))
    {
#pragma unroll
        for (int m = 0; m < Mloop; ++m)
        {
            const float factor = direct_exp_difference(scores_max[m], row_max[m], scale_log2);
            scores_sum[m] *= factor;
            if (!first_page)
            {
#pragma unroll
                for (int i = 0; i < HEAD_SIZE_V / 16; ++i)
                    acc_o[m][i] *= factor;
            }
            scores_max[m] = row_max[m];
        }
    }
#pragma unroll
    for (int m = 0; m < Mloop; ++m)
    {
        const float max_scaled = scores_max[m] * scale_log2;
        float4_t sum = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < NT; ++i)
        {
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                if constexpr (FAST)
                    (s_reg[m][i])[j] =
                        __builtin_amdgcn_exp2f(__builtin_fmaf((s_reg[m][i])[j], scale_log2, -max_scaled));
                else
                    (s_reg[m][i])[j] = __builtin_amdgcn_exp2f((s_reg[m][i])[j] * scale_log2 - max_scaled);
            }
            sum += s_reg[m][i];
        }
        scores_sum[m] += (sum[0] + sum[1]) + (sum[2] + sum[3]);
    }
}

// Reduce the row sums after the page loop; one row is held by lanes n, n + 16,
// n + 32 and n + 48.
template <int Mloop> __device__ __forceinline__ void direct_softmax_finish(float scores_sum[Mloop])
{
#pragma unroll
    for (int m = 0; m < Mloop; ++m)
    {
        scores_sum[m] += __shfl_xor_tmp(scores_sum[m], 32);
        scores_sum[m] += __shfl_swap16(scores_sum[m]);
    }
}

// For blocks that exchange data through LDS only: the workgroup release of
// __syncthreads() waits on every vector memory access, including K/V still being
// prefetched and global stores already issued, whereas here only this wave's LDS
// operations have to complete.
__device__ __forceinline__ void lds_barrier() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }

template <int CTAS_PER_CU, bool ONE_PAGE_SLICE = false>
__device__ __forceinline__ bool use_direct_slice_mode(int valid_num_block_pages, int balanced_seq_len_tile)
{
    const int slice_cap = MAX_T(1, balanced_seq_len_tile / CTAS_PER_CU);
    return valid_num_block_pages <= 2 * slice_cap;
}

//  LONG_SINGLE_STREAM: with two KV read streams per CU and little work per page,
//  if halving the partition count (one stream per CU) still leaves every warp
//  more than 4 pages, use only half of the partitions. Inter-page prefetch
//  already hides the memory latency, so the second stream only adds concurrent
//  streams on DRAM. The main kernel and the combine kernel take the same template
//  parameters and therefore derive the same partition count.
template <int CTAS_PER_CU, bool LONG_SINGLE_STREAM = false, bool RESIDENT_CAP = false, bool ONE_PAGE_SLICE = false>
__device__ __forceinline__ int get_direct_num_partitions(int valid_num_block_pages, int balanced_seq_len_tile)
{
    constexpr int MAIN_KERNEL_NUM_WARPS = 4;
    if (use_direct_slice_mode<CTAS_PER_CU, ONE_PAGE_SLICE>(valid_num_block_pages, balanced_seq_len_tile))
    {
        return MAX_T(1, MIN_T(MAX_T(1, balanced_seq_len_tile / CTAS_PER_CU), valid_num_block_pages));
    }
    // Derive the resident limit from the ORIGINAL budget, before LONG_SINGLE_STREAM.
    const int resident_seq_len_tile = MAX_T(1, balanced_seq_len_tile / CTAS_PER_CU);
    if constexpr (LONG_SINGLE_STREAM)
    {
        const int single_stream_tile = MAX_T(1, balanced_seq_len_tile / 2);
        if (DIVIDE_ROUND_UP(valid_num_block_pages, MAIN_KERNEL_NUM_WARPS * single_stream_tile) > 4)
        {
            balanced_seq_len_tile = single_stream_tile;
        }
    }
    const int max_seq_len_tile = MAX_T(1, DIVIDE_ROUND_UP(valid_num_block_pages, MAIN_KERNEL_NUM_WARPS));
    if (max_seq_len_tile <= balanced_seq_len_tile)
    {
        return max_seq_len_tile;
    }
    const int pages_per_warp = DIVIDE_ROUND_UP(valid_num_block_pages, MAIN_KERNEL_NUM_WARPS * balanced_seq_len_tile);
    return DIVIDE_ROUND_UP(valid_num_block_pages, MAIN_KERNEL_NUM_WARPS * pages_per_warp);
}

constexpr int DIRECT_COMBINE_MAX_GROUPS = 4096;
constexpr int DIRECT_COMBINE_COUNTER_STRIDE = 16; // each counter group owns 64 bytes
__device__ __forceinline__ void direct_combine_arrive(unsigned int *counter);
template <typename scalar_t, int HEAD_SIZE_V, bool REPLICATE_META = false>
__device__ __forceinline__ void direct_combine_head_in_kernel(unsigned int *counter,
                                                              int num_partitions,
                                                              int num_combiners,
                                                              scalar_t *out,
                                                              scalar_t *out_tmp,
                                                              int head,
                                                              int alloc_partitions,
                                                              char *shared_mem);

template <int Mloop, int HEAD_SIZE_V, int NUM_WARPS> struct DirectEpilogueShape
{
    static constexpr int TILE_FLOATS = 16 * (64 + 4); // 16x64 tile per warp, rows padded by 4
    static constexpr int RED_BYTES = NUM_WARPS * TILE_FLOATS * static_cast<int>(sizeof(float));
    static constexpr int meta_offset(int q_bytes)
    {
        return (((q_bytes > RED_BYTES ? q_bytes : RED_BYTES) + 15) / 16) * 16;
    }
    static constexpr int smem_bytes(int q_bytes, int max_rows)
    {
        return meta_offset(q_bytes) + max_rows * NUM_WARPS * 2 * static_cast<int>(sizeof(float));
    }
};

template <typename scalar_t, int HEAD_SIZE> struct CombineDirectShape
{
    static constexpr int VEC = 8;               // 8 b16 values per load
    static constexpr int TPR = HEAD_SIZE / VEC; // threads per partition row
    static constexpr int ROWS = 256 / TPR;      // partitions covered per round
    static constexpr int MAX_LOADS = HEAD_SIZE > 128 ? 32 : 16;
    static constexpr int META_SLOTS = 2; // max/sum entries straight-lined per thread
    static constexpr int RED_FLOATS = ROWS * HEAD_SIZE;
};

template <typename scalar_t, int HEAD_SIZE, int NL, bool GROUPED = false>
__device__ __forceinline__ void combine_direct_body(scalar_t *__restrict__ out_head,
                                                    const scalar_t *__restrict__ tmp_out,
                                                    const float *__restrict__ exp_sums,
                                                    const float *__restrict__ max_logits,
                                                    int num_partitions,
                                                    float *smem,
                                                    bool write_out = true)
{
    using Shape = CombineDirectShape<scalar_t, HEAD_SIZE>;
    using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
    constexpr int ROWS = Shape::ROWS;
    constexpr int TPR = Shape::TPR;
    constexpr int VEC = Shape::VEC;
    const int tid = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const bool active = tid < ROWS * TPR;
    const int row = active ? tid / TPR : 0;
    const int col = active ? (tid % TPR) * VEC : 0;
    float *smem_red = smem;
    float *smem_scalar = smem_red + Shape::RED_FLOATS;
    float *smem_weight = smem_scalar + 8;

    // max/sum are issued together with the partial O; out-of-range entries read
    // the last valid partition and are then masked out with weight 0.
    float part_max[Shape::META_SLOTS];
    float part_sum[Shape::META_SLOTS];
#pragma unroll
    for (int j = 0; j < Shape::META_SLOTS; ++j)
    {
        const int i = MIN_T(tid + j * 256, num_partitions - 1);
        part_max[j] = max_logits[i];
        part_sum[j] = exp_sums[i];
    }
    u32x4 values[NL];
    if constexpr (!GROUPED)
    {
#pragma unroll
        for (int k = 0; k < NL; ++k)
        {
            const int p = MIN_T(row + k * ROWS, num_partitions - 1);
            values[k] = *reinterpret_cast<const u32x4 *>(tmp_out + p * HEAD_SIZE + col);
        }
    }

    float local_max = -INFINITY;
#pragma unroll
    for (int j = 0; j < Shape::META_SLOTS; ++j)
    {
        if (tid + j * 256 < num_partitions)
            local_max = MAX_T(local_max, part_max[j]);
    }
    for (int i = tid + Shape::META_SLOTS * 256; i < num_partitions; i += 256)
        local_max = MAX_T(local_max, max_logits[i]);
    for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
        local_max = MAX_T(local_max, __shfl_xor(local_max, mask));
    if (lane == 0)
        smem_scalar[warp] = local_max;
    lds_barrier();
    const float global_max = MAX_T(MAX_T(smem_scalar[0], smem_scalar[1]), MAX_T(smem_scalar[2], smem_scalar[3]));

    float local_sum = 0.0f;
#pragma unroll
    for (int j = 0; j < Shape::META_SLOTS; ++j)
    {
        const int i = tid + j * 256;
        if (i < num_partitions)
        {
            const float weight =
                part_sum[j] > 0.0f ? part_sum[j] * __builtin_amdgcn_exp2f(part_max[j] - global_max) : 0.0f;
            smem_weight[i] = weight;
            local_sum += weight;
        }
    }
    for (int i = tid + Shape::META_SLOTS * 256; i < num_partitions; i += 256)
    {
        const float s = exp_sums[i];
        const float weight = s > 0.0f ? s * __builtin_amdgcn_exp2f(max_logits[i] - global_max) : 0.0f;
        smem_weight[i] = weight;
        local_sum += weight;
    }
    for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
        local_sum += __shfl_xor(local_sum, mask);
    if (lane == 0)
        smem_scalar[4 + warp] = local_sum;
    lds_barrier();
    const float inv_sum =
        __fdividef(1.0f, (smem_scalar[4] + smem_scalar[6]) + (smem_scalar[5] + smem_scalar[7]) + 1e-6f);

    float acc[VEC];
#pragma unroll
    for (int e = 0; e < VEC; ++e)
        acc[e] = 0.0f;
    // GROUPED: when the partition count exceeds what the straight-lined instances
    // cover, loop over groups of NL loads.
    const int groups = GROUPED ? DIVIDE_ROUND_UP(num_partitions, NL * ROWS) : 1;
    for (int group = 0; group < groups; ++group)
    {
        if constexpr (GROUPED)
        {
#pragma unroll
            for (int k = 0; k < NL; ++k)
            {
                const int p = MIN_T(row + (group * NL + k) * ROWS, num_partitions - 1);
                values[k] = *reinterpret_cast<const u32x4 *>(tmp_out + p * HEAD_SIZE + col);
            }
        }
#pragma unroll
        for (int k = 0; k < NL; ++k)
        {
            const int p = row + (group * NL + k) * ROWS;
            const float weight = (active && p < num_partitions) ? smem_weight[p] : 0.0f;
            const scalar_t *v = reinterpret_cast<const scalar_t *>(&values[k]);
#pragma unroll
            for (int e = 0; e < VEC; ++e)
                acc[e] += to_float(v[e]) * weight;
        }
    }
    if (active)
    {
#pragma unroll
        for (int e = 0; e < VEC; e += 4)
        {
            *reinterpret_cast<float4_t *>(smem_red + row * HEAD_SIZE + col +
                                          e) = {acc[e], acc[e + 1], acc[e + 2], acc[e + 3]};
        }
    }
    lds_barrier();
    for (int c = tid; write_out && c < HEAD_SIZE; c += 256)
    {
        float sum = 0.0f;
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
            sum += smem_red[r * HEAD_SIZE + c];
        scalar_t converted;
        from_float(converted, sum * inv_sum);
        out_head[c] = converted;
    }
}

// Pick a straight-lined instance by partition count to combine one head's
// partials. With write_out false it runs without storing, which warms the
// instruction cache.
template <typename scalar_t, int HEAD_SIZE>
__device__ __forceinline__ void combine_direct_head(scalar_t *__restrict__ out_head,
                                                    const scalar_t *__restrict__ tmp_out,
                                                    const float *__restrict__ exp_sums,
                                                    const float *__restrict__ max_logits,
                                                    int num_partitions,
                                                    float *smem,
                                                    bool write_out = true)
{
    using Shape = CombineDirectShape<scalar_t, HEAD_SIZE>;
    const int loads = DIVIDE_ROUND_UP(num_partitions, Shape::ROWS);
    if (loads <= 1)
    {
        combine_direct_body<scalar_t, HEAD_SIZE, 1>(
            out_head, tmp_out, exp_sums, max_logits, num_partitions, smem, write_out);
    }
    else if (loads <= 2)
    {
        combine_direct_body<scalar_t, HEAD_SIZE, 2>(
            out_head, tmp_out, exp_sums, max_logits, num_partitions, smem, write_out);
    }
    else if (loads <= 4)
    {
        combine_direct_body<scalar_t, HEAD_SIZE, 4>(
            out_head, tmp_out, exp_sums, max_logits, num_partitions, smem, write_out);
    }
    else if (loads <= 8)
    {
        combine_direct_body<scalar_t, HEAD_SIZE, 8>(
            out_head, tmp_out, exp_sums, max_logits, num_partitions, smem, write_out);
    }
    else if (loads <= 16)
    {
        combine_direct_body<scalar_t, HEAD_SIZE, 16>(
            out_head, tmp_out, exp_sums, max_logits, num_partitions, smem, write_out);
    }
    else if (Shape::MAX_LOADS == 32 && loads <= 32)
    {
        combine_direct_body<scalar_t, HEAD_SIZE, Shape::MAX_LOADS>(
            out_head, tmp_out, exp_sums, max_logits, num_partitions, smem, write_out);
    }
    else
    {
        combine_direct_body<scalar_t, HEAD_SIZE, Shape::MAX_LOADS, true>(
            out_head, tmp_out, exp_sums, max_logits, num_partitions, smem, write_out);
    }
}

// One head of the combine kernel (blockIdx = (head, batch)): partial output and
// max/sum are stored per (batch, head), stride partitions apart. The combine
// kernels of the different layouts differ only in how num_partitions is derived;
// this addressing is the same for all of them.
template <typename scalar_t, int HEAD_SIZE>
__device__ __forceinline__ void combine_direct_partials(scalar_t *__restrict__ out,
                                                        const scalar_t *__restrict__ out_tmp,
                                                        int batch_idx,
                                                        int head_idx,
                                                        int num_heads,
                                                        int stride,
                                                        int num_partitions,
                                                        char *shared_mem)
{
    const int offset = (batch_idx * num_heads + head_idx) * stride;
    const float *exp_sums = reinterpret_cast<const float *>(out_tmp) + offset;
    const float *max_logits = reinterpret_cast<const float *>(out_tmp + max_tmp_offset) + offset;
    const scalar_t *tmp_out = out_tmp + out_tmp_offset + offset * HEAD_SIZE;
    scalar_t *out_head = out + (batch_idx * num_heads + head_idx) * HEAD_SIZE;
    combine_direct_head<scalar_t, HEAD_SIZE>(
        out_head, tmp_out, exp_sums, max_logits, num_partitions, reinterpret_cast<float *>(shared_mem));
}

// Each wave independently prepares the same <=64 partition weights. The
// original eight-row partial-output mapping and final LDS reduction stay intact.
template <typename scalar_t, int HEAD_SIZE, int NL>
__device__ __forceinline__ void combine_direct_replicated_body(scalar_t *__restrict__ out_head,
                                                               const scalar_t *__restrict__ tmp_out,
                                                               const float *__restrict__ exp_sums,
                                                               const float *__restrict__ max_logits,
                                                               int num_partitions,
                                                               float *smem)
{
    using Shape = CombineDirectShape<scalar_t, HEAD_SIZE>;
    using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
    constexpr int ROWS = Shape::ROWS, TPR = Shape::TPR, VEC = Shape::VEC;
    static_assert(HEAD_SIZE == 256 && NL * ROWS <= WARP_SIZE, "replicated metadata geometry");
    const int tid = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int row = tid / TPR;
    const int col = (tid % TPR) * VEC;

    const int i = MIN_T(lane, num_partitions - 1);
    const float part_max = max_logits[i];
    const float part_sum = exp_sums[i];
    u32x4 values[NL];
#pragma unroll
    for (int k = 0; k < NL; ++k)
    {
        const int p = MIN_T(row + k * ROWS, num_partitions - 1);
        values[k] = *reinterpret_cast<const u32x4 *>(tmp_out + p * HEAD_SIZE + col);
    }

    float local_max = lane < num_partitions ? MAX_T(-INFINITY, part_max) : -INFINITY;
    for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
        local_max = MAX_T(local_max, __shfl_xor(local_max, mask));
    // Match the old metadata publication by lane 0, including the empty waves.
    const float wave_max =
        __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(uint32_t, local_max)));
    const float global_max = MAX_T(MAX_T(wave_max, -INFINITY), MAX_T(-INFINITY, -INFINITY));
    float weight_lane = 0.0f;
    if (lane < num_partitions)
        weight_lane = part_sum > 0.0f ? part_sum * __builtin_amdgcn_exp2f(part_max - global_max) : 0.0f;
    float local_sum = weight_lane;
    for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
        local_sum += __shfl_xor(local_sum, mask);
    float ordered_sum =
        __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(uint32_t, local_sum)));
    // Preserve the original reduction/epsilon boundary under fast math.
    asm volatile("" : "+v"(ordered_sum));
    const float inv_sum = __fdividef(1.0f, (ordered_sum + 0.0f) + (0.0f + 0.0f) + 1e-6f);

    float acc[VEC];
#pragma unroll
    for (int e = 0; e < VEC; ++e)
        acc[e] = 0.0f;
#pragma unroll
    for (int k = 0; k < NL; ++k)
    {
        const int p = row + k * ROWS;
        const float weight = __shfl(weight_lane, p);
        const scalar_t *v = reinterpret_cast<const scalar_t *>(&values[k]);
#pragma unroll
        for (int e = 0; e < VEC; ++e)
            acc[e] += to_float(v[e]) * weight;
    }
#pragma unroll
    for (int e = 0; e < VEC; e += 4)
        *reinterpret_cast<float4_t *>(smem + row * HEAD_SIZE + col + e) = {acc[e], acc[e + 1], acc[e + 2], acc[e + 3]};
    lds_barrier();
    for (int c = tid; c < HEAD_SIZE; c += 256)
    {
        float sum = 0.0f;
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
            sum += smem[r * HEAD_SIZE + c];
        scalar_t converted;
        from_float(converted, sum * inv_sum);
        out_head[c] = converted;
    }
}

template <typename scalar_t, int HEAD_SIZE>
__device__ __forceinline__ void combine_direct_replicated_head(scalar_t *__restrict__ out_head,
                                                               const scalar_t *__restrict__ tmp_out,
                                                               const float *__restrict__ exp_sums,
                                                               const float *__restrict__ max_logits,
                                                               int num_partitions,
                                                               float *smem)
{
    using Shape = CombineDirectShape<scalar_t, HEAD_SIZE>;
    const int loads = DIVIDE_ROUND_UP(num_partitions, Shape::ROWS);
    if (loads <= 1)
        combine_direct_replicated_body<scalar_t, HEAD_SIZE, 1>(
            out_head, tmp_out, exp_sums, max_logits, num_partitions, smem);
    else if (loads <= 2)
        combine_direct_replicated_body<scalar_t, HEAD_SIZE, 2>(
            out_head, tmp_out, exp_sums, max_logits, num_partitions, smem);
    else if (loads <= 4)
        combine_direct_replicated_body<scalar_t, HEAD_SIZE, 4>(
            out_head, tmp_out, exp_sums, max_logits, num_partitions, smem);
    else
        combine_direct_replicated_body<scalar_t, HEAD_SIZE, 8>(
            out_head, tmp_out, exp_sums, max_logits, num_partitions, smem);
}

inline unsigned int *direct_combine_counters(int device, cudaStream_t stream)
{
    using Key = std::pair<int, uintptr_t>;
    static std::mutex lock;
    static std::map<Key, unsigned int *> counters;
    struct LastCounter
    {
        int device;
        uintptr_t stream;
        unsigned int *ptr;
    };
    static thread_local LastCounter last = {-1, 0, nullptr};
    const Key key(device, reinterpret_cast<uintptr_t>(stream));
    // Always check capture before the cache: graphs use the stateless optimized
    // merge even after a normal invocation on the same stream.
    hipStreamCaptureStatus capture_status;
    if (hipStreamIsCapturing(stream, &capture_status) != hipSuccess || capture_status != hipStreamCaptureStatusNone)
        return nullptr;
    // Repeated calls on one thread/stream need no global lock or map lookup.
    // The map owns the allocation for the process lifetime; stream changes
    // still go through the synchronized lookup below.
    if (last.ptr != nullptr && last.device == device && last.stream == key.second)
        return last.ptr;
    std::lock_guard<std::mutex> guard(lock);
    const auto found = counters.find(key);
    if (found != counters.end())
    {
        last = {device, key.second, found->second};
        return found->second;
    }
    constexpr size_t bytes = sizeof(unsigned int) * DIRECT_COMBINE_MAX_GROUPS * DIRECT_COMBINE_COUNTER_STRIDE;
    unsigned int *ptr = nullptr;
    if (hipMalloc(&ptr, bytes) != hipSuccess)
        return nullptr;
    if (hipMemsetAsync(ptr, 0, bytes, stream) != hipSuccess)
    {
        (void)hipFree(ptr);
        return nullptr;
    }
    counters.emplace(key, ptr);
    last = {device, key.second, ptr};
    return ptr;
}

// Partition blocks arrive at the group counter once their partial output and
// max/sum have been written out.
__device__ __forceinline__ void direct_combine_arrive(unsigned int *counter)
{
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
        __hip_atomic_fetch_add(counter, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

// A combine block waits for the group's num_partitions partition blocks and then
// combines one head. Once all num_combiners combine blocks have counted, the last
// one resets the counter.
template <typename scalar_t, int HEAD_SIZE_V, bool REPLICATE_META>
__device__ __forceinline__ void direct_combine_head_in_kernel(unsigned int *counter,
                                                              int num_partitions,
                                                              int num_combiners,
                                                              scalar_t *out,
                                                              scalar_t *out_tmp,
                                                              int head,
                                                              int alloc_partitions,
                                                              char *shared_mem)
{
    float *smem = reinterpret_cast<float *>(shared_mem);
    int *flag =
        reinterpret_cast<int *>(smem + CombineDirectShape<scalar_t, HEAD_SIZE_V>::RED_FLOATS + 8 + alloc_partitions);
    const int offset = head * alloc_partitions;
    const float *exp_sums = reinterpret_cast<const float *>(out_tmp) + offset;
    const float *max_logits = reinterpret_cast<const float *>(out_tmp + max_tmp_offset) + offset;
    const scalar_t *tmp_out = out_tmp + out_tmp_offset + static_cast<int64_t>(offset) * HEAD_SIZE_V;
    scalar_t *out_head = out + static_cast<int64_t>(head) * HEAD_SIZE_V;
    const unsigned int expected = static_cast<unsigned int>(num_partitions);
    if (threadIdx.x == 0)
        *flag = __hip_atomic_load(counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) >= expected;
    __syncthreads();
    if (*flag == 0)
    {
        if (threadIdx.x == 0)
        {
            while (__hip_atomic_load(counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < expected)
                __builtin_amdgcn_s_sleep(4);
        }
        __syncthreads();
    }
    __threadfence();
    if constexpr (REPLICATE_META)
    {
        if (num_partitions <= WARP_SIZE)
            combine_direct_replicated_head<scalar_t, HEAD_SIZE_V>(
                out_head, tmp_out, exp_sums, max_logits, num_partitions, smem);
        else
            combine_direct_head<scalar_t, HEAD_SIZE_V>(
                out_head, tmp_out, exp_sums, max_logits, num_partitions, smem, true);
    }
    else
    {
        combine_direct_head<scalar_t, HEAD_SIZE_V>(out_head, tmp_out, exp_sums, max_logits, num_partitions, smem, true);
    }
    if (threadIdx.x == 0)
    {
        if (atomicAdd(counter, 1u) == expected + static_cast<unsigned int>(num_combiners) - 1)
            atomicExch(counter, 0u);
    }
}
#endif // !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)

#endif // PAGED_ATTENTION_COMMON_H