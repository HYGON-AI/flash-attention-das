// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <c10/cuda/CUDAException.h>
#include <c10/util/Float8_e4m3fn.h>

#include <cfloat>
#include <cmath>
#include <type_traits>

#include "paged_attention.h"
#include "paged_attention_common.h"
#include "paged_attention_features.h"
#include "paged_attention_funcs_declare.h"

namespace
{
using pa_simple::ceil_div;
using pa_simple::kPageSize;
using pa_simple::Window;

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / WARP_SIZE;
constexpr int kStages = 2;
constexpr int kQueryPad = 16;
constexpr int kReducePad = 4;

// The first two regions contain float stats, while the last contains 16-bit
// partial outputs. Offsets below are in units of the 16-bit output type.
struct ScratchOffsets
{
    int64_t slots;
    __device__ int64_t maxima() const { return 2 * slots; }
    __device__ int64_t partials() const { return 4 * slots; }
};

template <int Layout, int QueryTiles> __device__ __forceinline__ int token_stride_multiplier()
{
    // Only BSHD interleaves the KV heads between adjacent tokens.
    if constexpr (Layout == 2)
        return gridDim.x / QueryTiles;
    return 1;
}

using uint8x4_t = __attribute__((__vector_size__(4 * sizeof(uint8_t)))) uint8_t;
using uint8x8_t = __attribute__((__vector_size__(8 * sizeof(uint8_t)))) uint8_t;
using uint8x16_t = __attribute__((__vector_size__(16 * sizeof(uint8_t)))) uint8_t;
using half4_t = __attribute__((__vector_size__(4 * sizeof(_Float16)))) _Float16;
using half8_t = __attribute__((__vector_size__(8 * sizeof(_Float16)))) _Float16;
using v4bh = __attribute__((__vector_size__(4 * sizeof(short)))) short;
using float4_t = __attribute__((__vector_size__(4 * sizeof(float)))) float;
using intx2 = __attribute__((__vector_size__(2 * sizeof(int)))) int;
using uintx4 = __attribute__((__vector_size__(4 * sizeof(uint32_t)))) uint32_t;

template <typename T> __device__ __host__ __forceinline__ T MAX_T(const T &a, const T &b) { return a > b ? a : b; }

template <typename T> __device__ __host__ __forceinline__ T MIN_T(const T &a, const T &b) { return a < b ? a : b; }

template <typename scalar_t> static __device__ inline float to_float(scalar_t in)
{
    if constexpr (std::is_same<scalar_t, _Float16>::value || std::is_same<scalar_t, float>::value)
    {
        return in;
    }
    else
    {
        union
        {
            uint32_t int32;
            float fp32;
        } u = {uint32_t(in) << 16};
        return u.fp32;
    }
}

__device__ inline float uint82float(uint8_t input)
{
    return float(c10::Float8_e4m3fn(input, c10::Float8_e4m3fn::from_bits()));
}
template <typename scalar_t, bool is_e4m3> __forceinline__ __device__ scalar_t uint82half(const uint8_t &input)
{
    union uf16
    {
        uint16_t as_bits;
        _Float16 as_value;
    };
    union uf32
    {
        uint32_t as_bits;
        float as_value;
    };
    if constexpr (!is_e4m3)
    {
        uf16 u16;
        u16.as_bits = (uint16_t)input << 8;
        if constexpr (std::is_same<scalar_t, _Float16>::value)
        {
            return u16.as_value;
        }
        else
        {
            uf32 u32;
            u32.as_value = (float)u16.as_value;
            return u32.as_bits >> 16;
        }
    }
    else
    {
        uf32 u32;
        u32.as_value = uint82float(input);
        if constexpr (std::is_same<scalar_t, _Float16>::value)
        {
            return (_Float16)(u32.as_value);
        }
        else
        {
            return (uint16_t)(u32.as_bits >> 16);
        }
    }
}

template <bool is_e4m3> static __device__ int to_f8_from_f32(float v1, float v2, float v3, float v4)
{
    int val = 0;
#if (defined(__gfx938__) || defined(__gfx92a__))
    if constexpr (is_e4m3)
    {
        val = __builtin_hcu_cvt_pk_fp8_f32(v1, v2, val, false);
        val = __builtin_hcu_cvt_pk_fp8_f32(v3, v4, val, true);
    }
    else
    {
        val = __builtin_hcu_cvt_pk_bf8_f32(v1, v2, val, false);
        val = __builtin_hcu_cvt_pk_bf8_f32(v3, v4, val, true);
    }
#endif
    return val;
}

template <bool is_e4m3>
inline __device__ void builtin_amdgcn_mmac_fp8(const intx2 &reg_a, const intx2 &reg_b, float4_t &reg_c)
{
    if constexpr (is_e4m3)
    {
        reg_c = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8(reg_a, reg_b, reg_c);
    }
    else
    {
        reg_c = __builtin_hcu_mmac_f32_16x16x32_bf8_bf8(reg_a, reg_b, reg_c);
    }
}

// Shared softmax, LDS packing and partition reduction.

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

    int index = (lane_id ^ lane_mask) << 2;
    int res = __builtin_amdgcn_ds_bpermute(index, *(int *)&x);
    return *(T *)&res;
}

template <typename T> static __forceinline__ __device__ T __shfl_swap16(T x)
{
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

        for (int i = 0; i < (BLOCK_SIZE / 16); i++)
        {
            for (int j = 0; j < 4; j++)
            {
                max = MAX_T(max, (scores[m][i])[j]);
            }
        }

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

    reduce_max<Mloop, BLOCK_SIZE>(scores, scores_max, scores_max_cur);

    for (int m = 0; m < Mloop; m++)
    {
        float scores_max_cur_reg = (scores_max_cur[m] == -INFINITY) ? 0.0f : scores_max_cur[m];

        float scores_scale = __builtin_amdgcn_exp2f((scores_max[m] - scores_max_cur_reg) * softmax_scale_log2);

        scores_sum[m] *= scores_scale;

        for (int i = 0; i < (HEAD_SIZE_V / 16); i++)
        {
            (acc_o[m][i])[0] *= scores_scale;
            (acc_o[m][i])[1] *= scores_scale;
            (acc_o[m][i])[2] *= scores_scale;
            (acc_o[m][i])[3] *= scores_scale;
        }
    }

    scale_apply_exp2<Mloop, BLOCK_SIZE>(scores, scores_max_cur, softmax_scale_log2);

    float scores_sum_cur[Mloop];
    for (int m = 0; m < Mloop; m++)
    {
        scores_sum_cur[m] = 0.0f;
    }

    reduce_sum<Mloop, BLOCK_SIZE>(scores, scores_sum_cur);

    for (int m = 0; m < Mloop; m++)
    {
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
                                                      int tile_rows)
{
    int lane_id = threadIdx.x % WARP_SIZE;

    int scale_row = lane_id & 15;
    int scale_col = lane_id >> 4;
    for (int m = 0; m < Mloop; m++)
    {
        int row = m * 16 + scale_row;
        if (row < tile_rows)
        {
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
        if (row < tile_rows)
        {
            for (int i = 0; i < NUM_WARPS; i++)
            {
                scores_max_new[m] = MAX_T(scores_max_new[m], smem_max[row * NUM_WARPS + i]);
            }
        }
    }
    __syncthreads();

    for (int m = 0; m < Mloop; m++)
    {
        scores_sum_new[m] = 0.0f;
    }
    for (int m = 0; m < Mloop; m++)
    {
        int row = m * 16 + scale_row;
        if (row < tile_rows)
        {
            for (int i = 0; i < NUM_WARPS; i++)
            {
                scores_sum_new[m] +=
                    smem_sum[row * NUM_WARPS + i] *
                    __builtin_amdgcn_exp2f((smem_max[row * NUM_WARPS + i] - scores_max_new[m]) * scale_softmax_log2);
            }
        }
    }
    __syncthreads();

    for (int m = 0; m < Mloop; m++)
    {
        int row = m * 16 + scale_row;
        float acc_rescale = 1.0f / (scores_sum_new[m] + 1e-6f);
        if (row < tile_rows)
        {
            for (int i = 0; i < HEAD_SIZE_V / 16; i++)
            {
                acc_o[m][i] *=
                    __builtin_amdgcn_exp2f((scores_max[m] - scores_max_new[m]) * scale_softmax_log2) * acc_rescale;
            }
        }
    }
    return;
}

template <typename scalar_t, int HEAD_SIZE, int NUM_THREADS, int BLOCK_SIZE>
__global__ __launch_bounds__(NUM_THREADS, 1) void paged_attention_combine_opt(scalar_t *__restrict__ out,
                                                                              scalar_t *out_tmp,
                                                                              const int *__restrict__ seq_lens,
                                                                              const int balanced_seq_len_tile,
                                                                              int num_heads,
                                                                              int mtp,
                                                                              Window window)
{
    extern __shared__ char shared_mem[];
    int head_idx = blockIdx.x;
    int batch_idx = blockIdx.y;

    int valid_seqlen_kv = __builtin_amdgcn_readfirstlane(seq_lens[batch_idx]);
    int valid_num_block_pages = ceil_div(valid_seqlen_kv, BLOCK_SIZE) - window.first_page(valid_seqlen_kv, mtp);
    int valid_num_partition = get_valid_num_partitions(valid_num_block_pages, balanced_seq_len_tile);

    if (1 == valid_num_partition)
    {
        return;
    }

    const int tid = threadIdx.x;
    float *smem_exp_sum = (float *)shared_mem;
    float *smem_max = smem_exp_sum + valid_num_partition;
    float global_exp_sum = 0.0f;
    float max_logit = -INFINITY;

    int offset = batch_idx * num_heads * balanced_seq_len_tile + head_idx * balanced_seq_len_tile;
    const float *exp_sum = (float *)out_tmp;
    const float *max =
        (float *)(out_tmp + ScratchOffsets{int64_t(gridDim.y) * num_heads * balanced_seq_len_tile}.maxima());
    const float *max_logits_ptr = max + offset;
    const float *exp_sums_ptr = exp_sum + offset;

    const scalar_t *out_ptr = out + batch_idx * num_heads * HEAD_SIZE + head_idx * HEAD_SIZE;

    const scalar_t *tmp_out_ptr = out_tmp +
                                  ScratchOffsets{int64_t(gridDim.y) * num_heads * balanced_seq_len_tile}.partials() +
                                  offset * HEAD_SIZE;

    for (int i = tid; i < valid_num_partition; i += WARP_SIZE)
    {
        const float l = max_logits_ptr[i];
        smem_max[i] = l;

        smem_exp_sum[i] = exp_sums_ptr[i];
        max_logit = MAX_T(max_logit, l);
    }

    for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2)
    {
        max_logit = MAX_T(max_logit, __shfl_xor(max_logit, mask));
    }

    __syncthreads();

    for (int i = tid; i < valid_num_partition; i += WARP_SIZE)
    {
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
            acc_half[i] = from_float<scalar_t>(acc[i]);
        }
        *((half_vec *)(out_ptr + tid * vec_size)) = acc_half;
    }
}

// Layout 0, 16-bit MMAC

template <typename scalarx8_t,
          typename scalarx4_t,
          typename scalar_t,
          typename cache_t,
          int Mloop,
          int HEAD_SIZE,
          int BLOCK_SIZE,
          int NUM_KV_TOKENS_PER_LOAD,
          bool is_query_fp16,
          int STAGES,
          bool is_kv_fp8,
          bool is_e4m3,
          int Q_LDS_PAD = 0>
__forceinline__ __device__ void qk_gemm_func_with_prefetch_k(const cache_t *k_ptr,
                                                             const scalar_t *smem_q,
                                                             int seqlen_q_per_kv_head,
                                                             float4_t s_reg[Mloop][BLOCK_SIZE / 16],
                                                             int block_idx,
                                                             int valid_seqlen_kv)
{
    int stage_id = 0;
    using k_stage_t = std::conditional_t<is_kv_fp8, uint8x8_t, scalarx8_t>;
    k_stage_t k_reg[STAGES * (NUM_KV_TOKENS_PER_LOAD / 16)];

    int k_tile = 0;
    int lane_id = threadIdx.x % WARP_SIZE;

    int k_g2r_row = lane_id & 3;
    int k_g2r_col = lane_id >> 2;
    int q_s2r_row = lane_id & 15;
    int q_s2r_col = lane_id >> 4;
    {
        const cache_t *k_tile_ptr = k_ptr + k_tile * 32;
        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            const cache_t *src =
                k_tile_ptr + k_g2r_row * 8 + (k_g2r_col * (NUM_KV_TOKENS_PER_LOAD / 16) + i) * HEAD_SIZE;
            if constexpr (is_kv_fp8)
            {
                k_reg[stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i] = *((uint8x8_t *)(src));
            }
            else
            {
                k_reg[stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i] = *((scalarx8_t *)(src));
            }
        }
    }

    stage_id ^= 1;

#pragma unroll
    for (k_tile = 1; k_tile < (HEAD_SIZE / 32); k_tile++)
    {
        const cache_t *k_tile_ptr = k_ptr + k_tile * 32;

        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            const cache_t *src =
                k_tile_ptr + k_g2r_row * 8 + (k_g2r_col * (NUM_KV_TOKENS_PER_LOAD / 16) + i) * HEAD_SIZE;
            if constexpr (is_kv_fp8)
            {
                k_reg[stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i] = *((uint8x8_t *)(src));
            }
            else
            {
                k_reg[stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i] = *((scalarx8_t *)(src));
            }
        }
        scalarx8_t q_fragment[Mloop];
        for (int m = 0; m < Mloop; m++)
        {
            int q_row = m * 16 + q_s2r_row;
            if (q_row < seqlen_q_per_kv_head)
            {
                q_fragment[m] = *reinterpret_cast<const scalarx8_t *>(smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) +
                                                                      (k_tile - 1) * 32 + q_s2r_col * 8);
            }
            else
            {
                q_fragment[m] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
        }

        inline_wait_vmcnt(NUM_KV_TOKENS_PER_LOAD / 16);

        stage_id ^= 1;

        scalarx8_t k_fragment[NUM_KV_TOKENS_PER_LOAD / 16];
        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            if constexpr (is_kv_fp8)
            {
                k_fragment[i] = decode_fp8x8_to_b16x8<scalarx8_t, scalar_t, is_e4m3>(
                    k_reg[stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i]);
            }
            else
            {
                k_fragment[i] = k_reg[stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i];
            }
        }

        {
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
                const scalarx4_t *q_v4 = reinterpret_cast<const scalarx4_t *>(&(q_fragment[m]));
                const scalarx4_t *k_v4 = reinterpret_cast<const scalarx4_t *>(&(k_fragment[i]));
                builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4[0], k_v4[0], s_reg[m][i]);
                builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4[1], k_v4[1], s_reg[m][i]);
            }
        }
    }

    int last_stage_id = stage_id ^ 1;

    scalarx8_t q_fragment[Mloop];
    for (int m = 0; m < Mloop; m++)
    {
        int q_row = m * 16 + q_s2r_row;
        if (q_row < seqlen_q_per_kv_head)
        {
            q_fragment[m] = *reinterpret_cast<const scalarx8_t *>(smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) +
                                                                  ((HEAD_SIZE / 32) - 1) * 32 + q_s2r_col * 8);
        }
        else
        {
            q_fragment[m] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }
    inline_wait_vmcnt(0);

    scalarx8_t k_fragment[NUM_KV_TOKENS_PER_LOAD / 16];
    for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
    {
        if constexpr (is_kv_fp8)
        {
            k_fragment[i] = decode_fp8x8_to_b16x8<scalarx8_t, scalar_t, is_e4m3>(
                k_reg[last_stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i]);
        }
        else
        {
            k_fragment[i] = k_reg[last_stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i];
        }
    }

    {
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
            const scalarx4_t *q_v4 = reinterpret_cast<const scalarx4_t *>(&(q_fragment[m]));
            const scalarx4_t *k_v4 = reinterpret_cast<const scalarx4_t *>(&(k_fragment[i]));
            builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4[0], k_v4[0], s_reg[m][i]);
            builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4[1], k_v4[1], s_reg[m][i]);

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

    return;
}

template <typename scalarx4_t,
          typename scalar_t,
          typename cache_t,
          int Mloop,
          int HEAD_SIZE_V,
          int BLOCK_SIZE,
          int NUM_KV_TOKENS_PER_LOAD,
          bool is_query_fp16,
          int STAGES,
          bool is_kv_fp8 = false,
          bool is_e4m3 = false>
__device__ __forceinline__ void pv_gemm_func_with_prefetch_v(const cache_t *v_ptr,
                                                             scalarx4_t p_reg[Mloop][BLOCK_SIZE / 16],
                                                             float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                             int block_idx,
                                                             int valid_seqlen_kv,
                                                             int value_dim_stride)
{
    int stage_id = 0;

    using v_stage_t = std::conditional_t<is_kv_fp8, uint8x4_t, scalarx4_t>;
    v_stage_t v_reg[NUM_KV_TOKENS_PER_LOAD / 16][STAGES * 2];

    int v_tile = 0;
    int lane_id = threadIdx.x % WARP_SIZE;

    int v_g2r_row = lane_id & 3;
    int v_g2r_col = lane_id >> 2;
    {
        const cache_t *v_tile_ptr = v_ptr + v_tile * 32 * value_dim_stride;
        for (int i = 0; i < NUM_KV_TOKENS_PER_LOAD / 16; i++)
        {
            for (int j = 0; j < 2; j++)
            {
                const cache_t *cur_v_ptr =
                    v_tile_ptr + i * 16 + v_g2r_row * 4 + (j * 16 + v_g2r_col) * value_dim_stride;
                if constexpr (is_kv_fp8)
                {
                    v_reg[i][stage_id * 2 + j] = *reinterpret_cast<const uint8x4_t *>(cur_v_ptr);
                }
                else
                {
                    v_reg[i][stage_id * 2 + j] = *reinterpret_cast<const scalarx4_t *>(cur_v_ptr);
                }
            }
        }
    }

    stage_id ^= 1;

#pragma unroll
    for (v_tile = 1; v_tile < (HEAD_SIZE_V / 32); v_tile++)
    {
        const cache_t *v_tile_ptr = v_ptr + v_tile * 32 * value_dim_stride;

        for (int i = 0; i < NUM_KV_TOKENS_PER_LOAD / 16; i++)
        {
            for (int j = 0; j < 2; j++)
            {
                const cache_t *cur_v_ptr =
                    v_tile_ptr + i * 16 + v_g2r_row * 4 + (j * 16 + v_g2r_col) * value_dim_stride;
                if constexpr (is_kv_fp8)
                {
                    v_reg[i][stage_id * 2 + j] = *reinterpret_cast<const uint8x4_t *>(cur_v_ptr);
                }
                else
                {
                    v_reg[i][stage_id * 2 + j] = *reinterpret_cast<const scalarx4_t *>(cur_v_ptr);
                }
            }
        }

        inline_wait_vmcnt((NUM_KV_TOKENS_PER_LOAD / 16) * 2);

        stage_id ^= 1;

        for (int j = 0; j < (NUM_KV_TOKENS_PER_LOAD / 16); j++)
        {
            scalarx4_t v_fragment0;
            scalarx4_t v_fragment1;
            if constexpr (is_kv_fp8)
            {
                v_fragment0 = decode_fp8x4_to_b16x4<scalarx4_t, scalar_t, is_e4m3>(v_reg[j][stage_id * 2 + 0]);
                v_fragment1 = decode_fp8x4_to_b16x4<scalarx4_t, scalar_t, is_e4m3>(v_reg[j][stage_id * 2 + 1]);
            }
            else
            {
                v_fragment0 = v_reg[j][stage_id * 2 + 0];
                v_fragment1 = v_reg[j][stage_id * 2 + 1];
            }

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
                scalarx4_t temp_p_reg = {(p_reg[m][0])[j], (p_reg[m][1])[j], (p_reg[m][2])[j], (p_reg[m][3])[j]};
                builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(temp_p_reg, v_fragment0, acc_o[m][(v_tile - 1) * 2 + 0]);
                builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(temp_p_reg, v_fragment1, acc_o[m][(v_tile - 1) * 2 + 1]);
            }
        }
    }

    int last_stage_id = stage_id ^ 1;

    inline_wait_vmcnt(0);

    for (int j = 0; j < (NUM_KV_TOKENS_PER_LOAD / 16); j++)
    {
        scalarx4_t v_fragment0;
        scalarx4_t v_fragment1;
        if constexpr (is_kv_fp8)
        {
            v_fragment0 = decode_fp8x4_to_b16x4<scalarx4_t, scalar_t, is_e4m3>(v_reg[j][last_stage_id * 2 + 0]);
            v_fragment1 = decode_fp8x4_to_b16x4<scalarx4_t, scalar_t, is_e4m3>(v_reg[j][last_stage_id * 2 + 1]);
        }
        else
        {
            v_fragment0 = v_reg[j][last_stage_id * 2 + 0];
            v_fragment1 = v_reg[j][last_stage_id * 2 + 1];
        }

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
            scalarx4_t temp_p_reg = {(p_reg[m][0])[j], (p_reg[m][1])[j], (p_reg[m][2])[j], (p_reg[m][3])[j]};
            builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(
                temp_p_reg, v_fragment0, acc_o[m][((HEAD_SIZE_V / 32) - 1) * 2 + 0]);
            builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(
                temp_p_reg, v_fragment1, acc_o[m][((HEAD_SIZE_V / 32) - 1) * 2 + 1]);
        }
    }

    return;
}

// Layouts 1 and 2, 16-bit MMAC. Retain the reference LDS load for wide FP8 V.

template <int Layout,
          typename scalarx8_t,
          typename scalarx4_t,
          typename scalar_t,
          typename cache_t,
          int Mloop,
          int HEAD_SIZE,
          int BLOCK_SIZE,
          int NUM_KV_TOKENS_PER_LOAD,
          bool is_query_fp16,
          int STAGES,
          bool is_kv_fp8,
          bool is_e4m3,
          int Q_LDS_PAD = 0,
          int NUM_Q_TILES = 1>
__forceinline__ __device__ void qk_gemm_func_single_buffer_token_major(const cache_t *k_ptr,
                                                                       const scalar_t *smem_q,
                                                                       int seqlen_q_per_kv_head,
                                                                       float4_t s_reg[Mloop][BLOCK_SIZE / 16],
                                                                       int block_idx,
                                                                       int valid_seqlen_kv)
{
    using k_stage_t = std::conditional_t<is_kv_fp8, uint8x8_t, scalarx8_t>;
    k_stage_t k_reg[(NUM_KV_TOKENS_PER_LOAD / 16)];
    int lane_id = threadIdx.x % WARP_SIZE;

    int k_g2r_row = lane_id & 3;
    int k_g2r_col = lane_id >> 2;
    int q_s2r_row = lane_id & 15;
    int q_s2r_col = lane_id >> 4;

#pragma unroll
    for (int k_tile = 0; k_tile < (HEAD_SIZE / 32); k_tile++)
    {
        const cache_t *k_tile_ptr = k_ptr + k_tile * 32;

        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            const cache_t *src = k_tile_ptr + k_g2r_row * 8 +
                                 (k_g2r_col * (NUM_KV_TOKENS_PER_LOAD / 16) + i) * HEAD_SIZE *
                                     token_stride_multiplier<Layout, NUM_Q_TILES>();
            if constexpr (is_kv_fp8)
            {
                k_reg[i] = *((uint8x8_t *)(src));
            }
            else
            {
                k_reg[i] = *((scalarx8_t *)(src));
            }
        }
        scalarx8_t q_fragment[Mloop];
        for (int m = 0; m < Mloop; m++)
        {
            int q_row = m * 16 + q_s2r_row;
            if (q_row < seqlen_q_per_kv_head)
            {
                q_fragment[m] = *reinterpret_cast<const scalarx8_t *>(smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) +
                                                                      (k_tile) * 32 + q_s2r_col * 8);
            }
            else
            {
                q_fragment[m] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
        inline_wait_vmcnt(0);

        scalarx8_t k_fragment[NUM_KV_TOKENS_PER_LOAD / 16];
        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            if constexpr (is_kv_fp8)
            {
                k_fragment[i] = decode_fp8x8_to_b16x8<scalarx8_t, scalar_t, is_e4m3>(k_reg[i]);
            }
            else
            {
                k_fragment[i] = k_reg[i];
            }
        }

        {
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
                const scalarx4_t *q_v4 = reinterpret_cast<const scalarx4_t *>(&(q_fragment[m]));
                const scalarx4_t *k_v4 = reinterpret_cast<const scalarx4_t *>(&(k_fragment[i]));
                builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4[0], k_v4[0], s_reg[m][i]);
                builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4[1], k_v4[1], s_reg[m][i]);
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

    return;
}

template <int Layout,
          typename scalarx4_t,
          typename scalar_t,
          typename cache_t,
          int Mloop,
          int HEAD_SIZE_V,
          int BLOCK_SIZE,
          int NUM_KV_TOKENS_PER_LOAD,
          bool is_query_fp16,
          int STAGES,
          bool is_kv_fp8 = false,
          bool is_e4m3 = false,
          int NUM_Q_TILES = 1>
__device__ __forceinline__ void pv_gemm_func_single_buffer_token_major(const cache_t *v_ptr,
                                                                       scalarx4_t p_reg[Mloop][BLOCK_SIZE / 16],
                                                                       float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                                       int block_idx,
                                                                       int valid_seqlen_kv)
{
    using v_stage_t = std::conditional_t<is_kv_fp8, uint8x4_t, scalarx4_t>;
    v_stage_t v_reg[NUM_KV_TOKENS_PER_LOAD / 16][2];

    int v_tile = 0;
    int lane_id = threadIdx.x % WARP_SIZE;

    int v_g2r_row = lane_id & 3;
    int v_g2r_col = lane_id >> 2;

#pragma unroll
    for (v_tile = 0; v_tile < (HEAD_SIZE_V / 32); v_tile++)
    {
        const cache_t *v_tile_ptr = v_ptr + v_tile * 32;

        for (int i = 0; i < NUM_KV_TOKENS_PER_LOAD / 16; i++)
        {
            for (int j = 0; j < 2; j++)
            {
                const cache_t *cur_v_ptr =
                    v_tile_ptr + i * 16 * HEAD_SIZE_V * token_stride_multiplier<Layout, NUM_Q_TILES>() +
                    v_g2r_row * token_stride_multiplier<Layout, NUM_Q_TILES>() * 4 * HEAD_SIZE_V + (j * 16 + v_g2r_col);
                if constexpr (is_kv_fp8)
                {
                    (v_reg[i][j])[0] = *reinterpret_cast<const uint8_t *>(cur_v_ptr + 0);
                    (v_reg[i][j])[1] = *reinterpret_cast<const uint8_t *>(
                        cur_v_ptr + 1 * token_stride_multiplier<Layout, NUM_Q_TILES>() * HEAD_SIZE_V);
                    (v_reg[i][j])[2] = *reinterpret_cast<const uint8_t *>(
                        cur_v_ptr + 2 * token_stride_multiplier<Layout, NUM_Q_TILES>() * HEAD_SIZE_V);
                    (v_reg[i][j])[3] = *reinterpret_cast<const uint8_t *>(
                        cur_v_ptr + 3 * token_stride_multiplier<Layout, NUM_Q_TILES>() * HEAD_SIZE_V);
                }
                else
                {
                    (v_reg[i][j])[0] = *reinterpret_cast<const scalar_t *>(cur_v_ptr + 0);
                    (v_reg[i][j])[1] = *reinterpret_cast<const scalar_t *>(
                        cur_v_ptr + 1 * token_stride_multiplier<Layout, NUM_Q_TILES>() * HEAD_SIZE_V);
                    (v_reg[i][j])[2] = *reinterpret_cast<const scalar_t *>(
                        cur_v_ptr + 2 * token_stride_multiplier<Layout, NUM_Q_TILES>() * HEAD_SIZE_V);
                    (v_reg[i][j])[3] = *reinterpret_cast<const scalar_t *>(
                        cur_v_ptr + 3 * token_stride_multiplier<Layout, NUM_Q_TILES>() * HEAD_SIZE_V);
                }
            }
        }

        inline_wait_vmcnt(0);

        for (int j = 0; j < (NUM_KV_TOKENS_PER_LOAD / 16); j++)
        {
            scalarx4_t v_fragment0;
            scalarx4_t v_fragment1;
            if constexpr (is_kv_fp8)
            {
                v_fragment0 = decode_fp8x4_to_b16x4<scalarx4_t, scalar_t, is_e4m3>(v_reg[j][0]);
                v_fragment1 = decode_fp8x4_to_b16x4<scalarx4_t, scalar_t, is_e4m3>(v_reg[j][1]);
            }
            else
            {
                v_fragment0 = v_reg[j][0];
                v_fragment1 = v_reg[j][1];
            }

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
                scalarx4_t temp_p_reg = {(p_reg[m][0])[j], (p_reg[m][1])[j], (p_reg[m][2])[j], (p_reg[m][3])[j]};
                builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(temp_p_reg, v_fragment0, acc_o[m][(v_tile) * 2 + 0]);
                builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(temp_p_reg, v_fragment1, acc_o[m][(v_tile) * 2 + 1]);
            }
        }
    }

    return;
}

template <int Layout,
          typename scalarx4_t,
          typename scalar_t,
          typename cache_t,
          int Mloop,
          int HEAD_SIZE_V,
          int BLOCK_SIZE,
          int NUM_KV_TOKENS_PER_LOAD,
          bool is_query_fp16,
          int STAGES,
          bool is_kv_fp8 = false,
          bool is_e4m3 = false,
          int NUM_Q_TILES = 1>
__device__ __forceinline__ void pv_gemm_func_single_buffer_fp8_token_major(cache_t *smem_v,
                                                                           const cache_t *v_ptr,
                                                                           scalarx4_t p_reg[Mloop][BLOCK_SIZE / 16],
                                                                           float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                                           int block_idx,
                                                                           int valid_seqlen_kv,
                                                                           int num_kv_heads)
{
#pragma unroll
    for (int v_col_tile = 0; v_col_tile < (HEAD_SIZE_V / 128); v_col_tile++)
    {
        for (int v_row_tile = 0; v_row_tile < (BLOCK_SIZE / 16); v_row_tile++)
        {
            const cache_t *v_tile_ptr0 = v_ptr + v_col_tile * 128 +
                                         v_row_tile * 16 * token_stride_multiplier<Layout, NUM_Q_TILES>() * HEAD_SIZE_V;
            const cache_t *v_tile_ptr1 = v_tile_ptr0 + 8 * token_stride_multiplier<Layout, NUM_Q_TILES>() * HEAD_SIZE_V;

            uintx4 vdata;
            uint64_t global_addr0 = reinterpret_cast<uint64_t>(v_tile_ptr0);
            uint64_t global_addr1 = reinterpret_cast<uint64_t>(v_tile_ptr1);
            uint32_t global_stride = (Layout == 2 ? num_kv_heads : 1) * HEAD_SIZE_V;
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

            uint8x4_t v_reg[1][8];
            int lane_id = threadIdx.x % WARP_SIZE;

            int v_s2r_row = lane_id >> 4;
            int v_s2r_col = lane_id & 15;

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
                scalarx4_t v_fragment;
                v_fragment = decode_fp8x4_to_b16x4<scalarx4_t, scalar_t, is_e4m3>(v_reg[0][i]);
                for (int m = 0; m < Mloop; m++)
                {
                    scalarx4_t temp_p_reg = {(p_reg[m][0])[v_row_tile],
                                             (p_reg[m][1])[v_row_tile],
                                             (p_reg[m][2])[v_row_tile],
                                             (p_reg[m][3])[v_row_tile]};
                    builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(
                        temp_p_reg, v_fragment, acc_o[m][v_col_tile * 8 + i]);
                }
            }
        }
    }

    return;
}

// Layout 0, native FP8 MMAC

template <int Mloop, int HEAD_SIZE_V, int BLOCK_SIZE, int NUM_KV_TOKENS_PER_LOAD, int STAGES, bool is_e4m3 = false>
__device__ __forceinline__ void pv_gemm_func_with_prefetch_v_fp8(const uint8_t *v_ptr,
                                                                 intx2 p_reg[Mloop][BLOCK_SIZE / 32],
                                                                 float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                                 int block_idx,
                                                                 int valid_seqlen_kv,
                                                                 int value_dim_stride)
{
    int stage_id = 0;

    uint8x4_t v_reg[NUM_KV_TOKENS_PER_LOAD / 16][STAGES * 2];

    int v_tile = 0;
    int lane_id = threadIdx.x % WARP_SIZE;

    int v_g2r_row = lane_id & 3;
    int v_g2r_col = lane_id >> 2;
    {
        const uint8_t *v_tile_ptr = v_ptr + v_tile * 32 * value_dim_stride;
        for (int i = 0; i < NUM_KV_TOKENS_PER_LOAD / 16; i++)
        {
            for (int j = 0; j < 2; j++)
            {
                const uint8_t *cur_v_ptr =
                    v_tile_ptr + i * 16 + v_g2r_row * 4 + (j * 16 + v_g2r_col) * value_dim_stride;
                v_reg[i][stage_id * 2 + j] = *reinterpret_cast<const uint8x4_t *>(cur_v_ptr);
            }
        }
    }

    stage_id ^= 1;

#pragma unroll
    for (v_tile = 1; v_tile < (HEAD_SIZE_V / 32); v_tile++)
    {
        const uint8_t *v_tile_ptr = v_ptr + v_tile * 32 * value_dim_stride;

        for (int i = 0; i < NUM_KV_TOKENS_PER_LOAD / 16; i++)
        {
            for (int j = 0; j < 2; j++)
            {
                const uint8_t *cur_v_ptr =
                    v_tile_ptr + i * 16 + v_g2r_row * 4 + (j * 16 + v_g2r_col) * value_dim_stride;
                v_reg[i][stage_id * 2 + j] = *reinterpret_cast<const uint8x4_t *>(cur_v_ptr);
            }
        }

        inline_wait_vmcnt((NUM_KV_TOKENS_PER_LOAD / 16) * 2);

        stage_id ^= 1;

        for (int j = 0; j < (NUM_KV_TOKENS_PER_LOAD / 32); j++)
        {
            uint8x8_t v_fragment0;
            uint8x8_t v_fragment1;

            int *tmp_v0_ptr = reinterpret_cast<int *>(&(v_fragment0));
            int *tmp_v1_ptr = reinterpret_cast<int *>(&(v_fragment1));

            tmp_v0_ptr[0] = __builtin_bit_cast(int, v_reg[2 * j + 0][stage_id * 2 + 0]);
            tmp_v0_ptr[1] = __builtin_bit_cast(int, v_reg[2 * j + 1][stage_id * 2 + 0]);
            tmp_v1_ptr[0] = __builtin_bit_cast(int, v_reg[2 * j + 0][stage_id * 2 + 1]);
            tmp_v1_ptr[1] = __builtin_bit_cast(int, v_reg[2 * j + 1][stage_id * 2 + 1]);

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
                builtin_amdgcn_mmac_fp8<is_e4m3>(
                    p_reg[m][j], __builtin_bit_cast(intx2, v_fragment0), acc_o[m][(v_tile - 1) * 2 + 0]);
                builtin_amdgcn_mmac_fp8<is_e4m3>(
                    p_reg[m][j], __builtin_bit_cast(intx2, v_fragment1), acc_o[m][(v_tile - 1) * 2 + 1]);
            }
        }
    }

    int last_stage_id = stage_id ^ 1;

    inline_wait_vmcnt(0);

    for (int j = 0; j < (NUM_KV_TOKENS_PER_LOAD / 32); j++)
    {
        uint8x8_t v_fragment0;
        uint8x8_t v_fragment1;

        int *tmp_v0_ptr = reinterpret_cast<int *>(&(v_fragment0));
        int *tmp_v1_ptr = reinterpret_cast<int *>(&(v_fragment1));

        tmp_v0_ptr[0] = __builtin_bit_cast(int, v_reg[2 * j + 0][last_stage_id * 2 + 0]);
        tmp_v0_ptr[1] = __builtin_bit_cast(int, v_reg[2 * j + 1][last_stage_id * 2 + 0]);
        tmp_v1_ptr[0] = __builtin_bit_cast(int, v_reg[2 * j + 0][last_stage_id * 2 + 1]);
        tmp_v1_ptr[1] = __builtin_bit_cast(int, v_reg[2 * j + 1][last_stage_id * 2 + 1]);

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
            builtin_amdgcn_mmac_fp8<is_e4m3>(
                p_reg[m][j], __builtin_bit_cast(intx2, v_fragment0), acc_o[m][((HEAD_SIZE_V / 32) - 1) * 2 + 0]);
            builtin_amdgcn_mmac_fp8<is_e4m3>(
                p_reg[m][j], __builtin_bit_cast(intx2, v_fragment1), acc_o[m][((HEAD_SIZE_V / 32) - 1) * 2 + 1]);
        }
    }

    return;
}

// Native FP8 QK shares one implementation across the three layouts.

template <int Layout,
          int Mloop,
          int HEAD_SIZE,
          int BLOCK_SIZE,
          int NUM_KV_TOKENS_PER_LOAD,
          int STAGES,
          bool is_e4m3,
          int Q_LDS_PAD = 0,
          int NUM_Q_TILES = 1>
__forceinline__ __device__ void qk_gemm_func_with_prefetch_k_fp8(const uint8_t *k_ptr,
                                                                 const uint8_t *smem_q,
                                                                 int seqlen_q_per_kv_head,
                                                                 float4_t s_reg[Mloop][BLOCK_SIZE / 16],
                                                                 int block_idx,
                                                                 int valid_seqlen_kv)
{
    int stage_id = 0;
    uint8x16_t k_reg[STAGES * (NUM_KV_TOKENS_PER_LOAD / 16)];

    int k_tile = 0;
    int lane_id = threadIdx.x % WARP_SIZE;

    int k_g2r_row = lane_id & 3;
    int k_g2r_col = lane_id >> 2;
    int q_s2r_row = lane_id & 15;
    int q_s2r_col = lane_id >> 4;
    {
        const uint8_t *k_tile_ptr = k_ptr + k_tile * 64;
        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            const uint8_t *src = k_tile_ptr + k_g2r_row * 16 +
                                 (k_g2r_col * (NUM_KV_TOKENS_PER_LOAD / 16) + i) * HEAD_SIZE *
                                     token_stride_multiplier<Layout, NUM_Q_TILES>();
            k_reg[stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i] = *((uint8x16_t *)(src));
        }
    }

    stage_id ^= 1;

#pragma unroll
    for (k_tile = 1; k_tile < (HEAD_SIZE / 64); k_tile++)
    {
        const uint8_t *k_tile_ptr = k_ptr + k_tile * 64;

        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            const uint8_t *src = k_tile_ptr + k_g2r_row * 16 +
                                 (k_g2r_col * (NUM_KV_TOKENS_PER_LOAD / 16) + i) * HEAD_SIZE *
                                     token_stride_multiplier<Layout, NUM_Q_TILES>();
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

        inline_wait_vmcnt(NUM_KV_TOKENS_PER_LOAD / 16);

        stage_id ^= 1;
        uint8x16_t k_fragment[NUM_KV_TOKENS_PER_LOAD / 16];
        for (int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); i++)
        {
            k_fragment[i] = k_reg[stage_id * (NUM_KV_TOKENS_PER_LOAD / 16) + i];
        }

        {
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

    return;
}

template <int Layout,
          int Mloop,
          int HEAD_SIZE,
          int BLOCK_SIZE,
          int NUM_KV_TOKENS_PER_LOAD,
          bool is_e4m3,
          int Q_LDS_PAD = 0,
          int NUM_Q_TILES = 1>
__forceinline__ __device__ void qk_gemm_func_single_buffer_k_fp8(const uint8_t *k_ptr,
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
            const uint8_t *src = k_tile_ptr + k_g2r_row * 16 +
                                 (k_g2r_col * (NUM_KV_TOKENS_PER_LOAD / 16) + i) * HEAD_SIZE *
                                     token_stride_multiplier<Layout, NUM_Q_TILES>();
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

template <int Layout,
          int Mloop,
          int HEAD_SIZE_V,
          int BLOCK_SIZE,
          int NUM_KV_TOKENS_PER_LOAD,
          int STAGES,
          bool is_e4m3 = false,
          int NUM_Q_TILES = 1>
__device__ __forceinline__ void pv_gemm_func_single_buffer_token_major_fp8(uint8_t *smem_v,
                                                                           const uint8_t *v_ptr,
                                                                           intx2 p_reg[Mloop][BLOCK_SIZE / 32],
                                                                           float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                                           int block_idx,
                                                                           int valid_seqlen_kv,
                                                                           int num_kv_heads)
{
#pragma unroll
    for (int v_col_tile = 0; v_col_tile < (HEAD_SIZE_V / 64); v_col_tile++)
    {
        for (int v_row_tile = 0; v_row_tile < (NUM_KV_TOKENS_PER_LOAD / 32); v_row_tile++)
        {
            const uint8_t *v_tile_ptr = v_ptr + v_col_tile * 64 +
                                        v_row_tile * 32 * token_stride_multiplier<Layout, NUM_Q_TILES>() * HEAD_SIZE_V;

            uintx4 srsrc;
            *(uint64_t *)&srsrc = reinterpret_cast<uint64_t>(v_tile_ptr) & 0x0000ffffffffffffULL;
            srsrc[2] = (Layout == 2 ? num_kv_heads : 1) * HEAD_SIZE_V;
            srsrc[3] = 0;

            const int lds_base = reinterpret_cast<size_t>(smem_v);
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_nop 4\n\t"
                         "matrix_load_64x32_b8 %0, %1, moffset:0 t lds\n"
                         :: "s"(srsrc), "s"(lds_base) : "memory");

            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);

            uint8x8_t v_reg[4];
            int lane_id = threadIdx.x % WARP_SIZE;

            int v_s2r_row = lane_id >> 4;
            int v_s2r_col = lane_id & 15;

#pragma unroll
            for (int i = 0; i < 4; i++)
            {
                const int column = i * 16 + v_s2r_col;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                {
                    const int row = v_s2r_row * 4 + (j & 3) + (j >> 2) * 16;
#if defined(__gfx92a__)
                    // A 2 KB matrix load permutes both the row and the 16-byte column group.
                    const int lds_row = row ^ ((row >> 3) & 1);
                    const int lds_col = column ^ (((row >> 1) & 3) << 4);
#else
                    const int lds_row = row;
                    const int lds_col = column ^ ((row & 2) << 4);
#endif
                    v_reg[i][j] = smem_v[lds_row * 64 + lds_col];
                }
            }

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

    return;
}

// Main and combine partition 64-token tiles, independently of physical page size.
// One CTA handles one Q tile and one KV tile partition.
template <int Layout,
          typename Out,
          typename Query,
          typename Cache,
          bool NativeFp8,
          bool E4M3,
          int Dim,
          int ValueDim,
          int QueryRows,
          int QueryTiles,
          int SmemQBytes,
          int SmemVBytes>
__global__ __launch_bounds__(kThreads) void paged_attention_simple_kernel(Out *out,
                                                                          Out *out_tmp,
                                                                          const Query *q,
                                                                          const Cache *k_cache,
                                                                          const Cache *v_cache,
                                                                          int num_heads,
                                                                          int num_kv_heads,
                                                                          const int *block_tables,
                                                                          const int *seq_lens,
                                                                          int max_num_blocks_per_seq,
                                                                          int q_stride,
                                                                          int k_block_stride,
                                                                          int v_block_stride,
                                                                          int balanced_seq_len_tile,
                                                                          int mtp,
                                                                          int page_size,
                                                                          Window window,
                                                                          const float *alibi_slopes,
                                                                          const Out *sinks,
                                                                          bool sink_per_head)
{
    extern __shared__ char shared_mem[];
#if !defined(__gfx938__) && !defined(__gfx92a__)
    if constexpr (NativeFp8)
        return;
    else
#endif
    {
        using scalar_t = Out;
        using cache_t = Cache;
        using scalarx4_t = __attribute__((vector_size(4 * sizeof(Out)))) Out;
        using scalarx8_t = __attribute__((vector_size(8 * sizeof(Out)))) Out;
        using query_vec = __attribute__((vector_size(8 * sizeof(Query)))) Query;
        using query_lds_t = std::conditional_t<NativeFp8, uint8_t, Out>;

        auto *smem_q = reinterpret_cast<query_lds_t *>(shared_mem);
        auto *smem_v = reinterpret_cast<Cache *>(smem_q + SmemQBytes / sizeof(query_lds_t));
        auto *smem_max = reinterpret_cast<float *>(shared_mem);
        auto *smem_sum = smem_max + QueryRows * kWarps;
        const int q_tile_idx = blockIdx.x % QueryTiles;

        const int kv_head_idx = blockIdx.x / QueryTiles;

        const int rows_per_kv = num_heads / num_kv_heads;
        const int q_heads_per_kv = rows_per_kv / mtp;
        const int tile_rows = rows_per_kv / QueryTiles;
        const int tile_start = q_tile_idx * tile_rows;

        const int partition_idx = blockIdx.y;
        const int batch_idx = blockIdx.z;

        int valid_seqlen_kv = __builtin_amdgcn_readfirstlane(seq_lens[batch_idx]);
        if (valid_seqlen_kv <= 0)
        {
            if (blockIdx.x == 0 && blockIdx.y == 0)
            {
                auto *dst = out + int64_t(batch_idx) * num_heads * ValueDim;
                for (int i = threadIdx.x; i < num_heads * ValueDim; i += kThreads)
                {
                    dst[i] = 0;
                }
            }
            return;
        }
        const int first_page = window.first_page(valid_seqlen_kv, mtp);
        const int valid_num_block_pages = ceil_div(valid_seqlen_kv, kPageSize) - first_page;
        int valid_num_partition = get_valid_num_partitions(valid_num_block_pages, balanced_seq_len_tile);

        if (partition_idx >= valid_num_partition)
        {
            return;
        }

        constexpr bool is_query_fp16 = std::is_same<scalar_t, _Float16>::value;

        constexpr bool is_kv_fp8 = std::is_same<cache_t, uint8_t>::value;

        constexpr float scale_softmax =
            (Dim == 64 ? 0.125f : (Dim == 128 ? 0.0883883476f : (Dim == 192 ? 0.0721687836f : 0.0625f)));
        constexpr float scale_softmax_log2 = scale_softmax * M_LOG2E;
        int tid = threadIdx.x;
        int warp_id = __builtin_amdgcn_readfirstlane(tid / WARP_SIZE);
        int lane_id = threadIdx.x % WARP_SIZE;

        smem_v += warp_id * (SmemVBytes / sizeof(Cache) / kWarps);

        constexpr int Mloop = ceil_div(QueryRows, 16);

        // Flatten query tokens and heads that share a KV head into one LDS tile.
        for (int i = tid * 8; i < tile_rows * Dim; i += kThreads * 8)
        {
            const int row = tile_start + i / Dim;
            const int col = i % Dim;
            const int head =
                row / q_heads_per_kv * (num_heads / mtp) + kv_head_idx * q_heads_per_kv + row % q_heads_per_kv;
            const auto *src = q + batch_idx * q_stride + head * Dim + col;
            auto *dst = smem_q + (i / Dim) * (Dim + kQueryPad) + col;
            if constexpr (NativeFp8)
            {
                intx2 packed;
                if constexpr (std::is_same<Query, uint8_t>::value)
                {
                    packed = *reinterpret_cast<const intx2 *>(src);
                }
                else
                {
                    const auto values = *reinterpret_cast<const query_vec *>(src);
                    packed[0] = to_f8_from_f32<E4M3>(
                        to_float(values[0]), to_float(values[1]), to_float(values[2]), to_float(values[3]));
                    packed[1] = to_f8_from_f32<E4M3>(
                        to_float(values[4]), to_float(values[5]), to_float(values[6]), to_float(values[7]));
                }
                *reinterpret_cast<intx2 *>(dst) = packed;
            }
            else
            {
                *reinterpret_cast<scalarx8_t *>(dst) = *reinterpret_cast<const scalarx8_t *>(src);
            }
        }
        __syncthreads();

        float scores_max[Mloop];
        float scores_sum[Mloop];
        float4_t acc_o[Mloop][ValueDim / 16];
        attention_initialize<Mloop, ValueDim>(scores_max, scores_sum, acc_o);

        float alibi_slope[Mloop];
        if (alibi_slopes != nullptr)
        {
            set_alibi_slope<Mloop, QueryTiles>(
                alibi_slope, alibi_slopes, num_heads, num_kv_heads, mtp, kv_head_idx, q_tile_idx, lane_id,
                scale_softmax);
        }

        const int start_block_idx =
            first_page + int(int64_t(partition_idx) * valid_num_block_pages / valid_num_partition);
        const int end_block_idx =
            first_page + int(int64_t(partition_idx + 1) * valid_num_block_pages / valid_num_partition);
        const int first_query_pos = valid_seqlen_kv - mtp + tile_start / q_heads_per_kv;
        const int last_query_pos = valid_seqlen_kv - mtp + (tile_start + tile_rows - 1) / q_heads_per_kv;

        const int k_head_stride = (Layout == 2 ? 1 : page_size) * Dim;
        const int v_head_stride = (Layout == 2 ? 1 : page_size) * ValueDim;
        const int page_shift = page_size == 2 * kPageSize ? 1 : 0;
        const int k_token_stride = (Layout == 2 ? num_kv_heads : 1) * Dim;
        const int v_token_stride = Layout == 0 ? 1 : (Layout == 2 ? num_kv_heads : 1) * ValueDim;
        const cache_t *k_ptr_base = k_cache + kv_head_idx * k_head_stride;
        const cache_t *v_ptr_base = v_cache + kv_head_idx * v_head_stride;

        const int *block_table = block_tables + batch_idx * max_num_blocks_per_seq;

        for (int block_idx = (start_block_idx + warp_id); block_idx < end_block_idx; block_idx += kWarps)
        {
            // block_idx counts 64-token tiles. Two tiles share one 128-token page.
            const int table_idx = block_idx >> page_shift;
            const int token_offset = (block_idx & page_shift) * kPageSize;
            const int64_t physical_block_number = block_table[table_idx];
            const cache_t *k_ptr =
                k_ptr_base + physical_block_number * k_block_stride + int64_t(token_offset) * k_token_stride;
            const cache_t *v_ptr =
                v_ptr_base + physical_block_number * v_block_stride + int64_t(token_offset) * v_token_stride;

            float4_t s_reg[Mloop][kPageSize / 16];
            for (int m = 0; m < Mloop; m++)
            {
                for (int i = 0; i < (kPageSize / 16); i++)
                {
                    s_reg[m][i] = {0.0f, 0.0f, 0.0f, 0.0f};
                }
            }

            if constexpr (NativeFp8)
            {
                if constexpr (Dim == 256)
                {
                    qk_gemm_func_single_buffer_k_fp8<Layout,
                                                     Mloop,
                                                     Dim,
                                                     kPageSize,
                                                     kPageSize,
                                                     E4M3,
                                                     kQueryPad,
                                                     QueryTiles>(
                        k_ptr, smem_q, tile_rows, s_reg, block_idx, valid_seqlen_kv);
                }
                else
                {
                    qk_gemm_func_with_prefetch_k_fp8<Layout,
                                                     Mloop,
                                                     Dim,
                                                     kPageSize,
                                                     kPageSize,
                                                     kStages,
                                                     E4M3,
                                                     kQueryPad,
                                                     QueryTiles>(
                        k_ptr, smem_q, tile_rows, s_reg, block_idx, valid_seqlen_kv);
                }
            }
            else if constexpr (Layout == 0)
            {
                qk_gemm_func_with_prefetch_k<scalarx8_t,
                                             scalarx4_t,
                                             Out,
                                             Cache,
                                             Mloop,
                                             Dim,
                                             kPageSize,
                                             kPageSize,
                                             is_query_fp16,
                                             kStages,
                                             is_kv_fp8,
                                             E4M3,
                                             kQueryPad>(k_ptr, smem_q, tile_rows, s_reg, block_idx, valid_seqlen_kv);
            }
            else
            {
                qk_gemm_func_single_buffer_token_major<Layout,
                                                       scalarx8_t,
                                                       scalarx4_t,
                                                       Out,
                                                       Cache,
                                                       Mloop,
                                                       Dim,
                                                       kPageSize,
                                                       kPageSize,
                                                       is_query_fp16,
                                                       kStages,
                                                       is_kv_fp8,
                                                       E4M3,
                                                       kQueryPad,
                                                       QueryTiles>(
                    k_ptr, smem_q, tile_rows, s_reg, block_idx, valid_seqlen_kv);
            }

            // ALiBi applies to every visible key; without it only boundary pages need this loop.
            const int page_start = block_idx * kPageSize;
            const int64_t page_end = int64_t(page_start) + kPageSize - 1;
            if (alibi_slopes != nullptr || page_end >= valid_seqlen_kv ||
                (window.left >= 0 && page_start < int64_t(last_query_pos) - window.left) ||
                (window.right >= 0 && page_end > int64_t(first_query_pos) + window.right))
            {
                for (int m = 0; m < Mloop; ++m)
                {
                    const int row = m * 16 + (lane_id & 15);
                    if (row >= tile_rows)
                        continue;
                    const int64_t query_pos = valid_seqlen_kv - mtp + (tile_start + row) / q_heads_per_kv;
                    const int64_t left = window.left >= 0 ? MAX_T<int64_t>(0, query_pos - window.left) : 0;
                    const int64_t right = window.right >= 0
                                              ? MIN_T<int64_t>(valid_seqlen_kv - 1, query_pos + window.right)
                                              : valid_seqlen_kv - 1;
                    for (int i = 0; i < kPageSize / 16; ++i)
                    {
                        for (int j = 0; j < 4; ++j)
                        {
                            const int64_t token = int64_t(page_start) + j * 16 + (lane_id >> 4) * 4 + i;
                            if (token < left || token > right)
                                s_reg[m][i][j] = -INFINITY;
                            else if (alibi_slopes != nullptr)
                            {
                                const auto distance = token >= query_pos ? token - query_pos : query_pos - token;
                                s_reg[m][i][j] -= alibi_slope[m] * static_cast<float>(distance);
                            }
                        }
                    }
                }
            }
            softmax_rescale_o<Mloop, ValueDim, kPageSize>(s_reg, scores_max, scores_sum, acc_o, scale_softmax_log2);

            if constexpr (NativeFp8)
            {
                intx2 p_reg[Mloop][kPageSize / 32];
                for (int m = 0; m < Mloop; ++m)
                {
                    for (int i = 0; i < kPageSize / 32; ++i)
                    {
                        for (int j = 0; j < 2; ++j)
                        {
                            const int e = 2 * i + j;
                            p_reg[m][i][j] =
                                to_f8_from_f32<E4M3>(s_reg[m][0][e], s_reg[m][1][e], s_reg[m][2][e], s_reg[m][3][e]);
                        }
                    }
                }
                if constexpr (Layout == 0)
                {
                    pv_gemm_func_with_prefetch_v_fp8<Mloop, ValueDim, kPageSize, kPageSize, kStages, E4M3>(
                        v_ptr, p_reg, acc_o, block_idx, valid_seqlen_kv, page_size);
                }
                else
                {
                    pv_gemm_func_single_buffer_token_major_fp8<Layout,
                                                               Mloop,
                                                               ValueDim,
                                                               kPageSize,
                                                               kPageSize,
                                                               kStages,
                                                               E4M3,
                                                               QueryTiles>(
                        smem_v, v_ptr, p_reg, acc_o, block_idx, valid_seqlen_kv, num_kv_heads);
                }
            }
            else
            {
                scalarx4_t p_reg[Mloop][kPageSize / 16];
                for (int m = 0; m < Mloop; ++m)
                {
                    for (int i = 0; i < kPageSize / 16; ++i)
                    {
                        for (int j = 0; j < 4; ++j)
                        {
                            p_reg[m][i][j] = from_float<Out>(s_reg[m][i][j]);
                        }
                    }
                }
                if constexpr (Layout == 0)
                {
                    pv_gemm_func_with_prefetch_v<scalarx4_t,
                                                 Out,
                                                 Cache,
                                                 Mloop,
                                                 ValueDim,
                                                 kPageSize,
                                                 kPageSize,
                                                 is_query_fp16,
                                                 kStages,
                                                 is_kv_fp8,
                                                 E4M3>(v_ptr, p_reg, acc_o, block_idx, valid_seqlen_kv, page_size);
                }
                else
                {
#if defined(__gfx936__) || defined(__gfx938__)
                    if constexpr (is_kv_fp8 && ValueDim % 128 == 0)
                    {
                        pv_gemm_func_single_buffer_fp8_token_major<Layout,
                                                                   scalarx4_t,
                                                                   Out,
                                                                   Cache,
                                                                   Mloop,
                                                                   ValueDim,
                                                                   kPageSize,
                                                                   kPageSize,
                                                                   is_query_fp16,
                                                                   kStages,
                                                                   is_kv_fp8,
                                                                   E4M3,
                                                                   QueryTiles>(
                            smem_v, v_ptr, p_reg, acc_o, block_idx, valid_seqlen_kv, num_kv_heads);
                    }
                    else
#endif
                    {
                        pv_gemm_func_single_buffer_token_major<Layout,
                                                               scalarx4_t,
                                                               Out,
                                                               Cache,
                                                               Mloop,
                                                               ValueDim,
                                                               kPageSize,
                                                               kPageSize,
                                                               is_query_fp16,
                                                               kStages,
                                                               is_kv_fp8,
                                                               E4M3,
                                                               QueryTiles>(
                            v_ptr, p_reg, acc_o, block_idx, valid_seqlen_kv);
                    }
                }
            }
        }

        // Only the first warp of partition zero adds the sink, even with a sliding window.
        apply_attention_sink<Out, Mloop, ValueDim, QueryTiles>(
            scores_max, scores_sum, acc_o, sinks, scale_softmax, scale_softmax_log2,
            warp_id, partition_idx, mtp, num_heads, num_kv_heads, kv_head_idx, q_tile_idx, sink_per_head);

        // Reuse the LDS tile to merge the four waves and transpose vector stores.
        __syncthreads();
        float partition_max[Mloop], partition_sum[Mloop];
        epilogue_rescale_acco<Mloop, ValueDim, kWarps>(scores_max,
                                                       scores_sum,
                                                       acc_o,
                                                       partition_max,
                                                       partition_sum,
                                                       smem_max,
                                                       smem_sum,
                                                       scale_softmax_log2,
                                                       warp_id,
                                                       tile_rows);

        const bool split = valid_num_partition > 1;
        const ScratchOffsets offsets{int64_t(gridDim.z) * num_heads * balanced_seq_len_tile};
        const int output_stride = split ? balanced_seq_len_tile * ValueDim : ValueDim;
        auto *output = split ? out_tmp + offsets.partials() + partition_idx * ValueDim : out;
        const auto output_row = [&](int local_row) {
            const int row = tile_start + local_row;
            return batch_idx * num_heads + row / q_heads_per_kv * (num_heads / mtp) + kv_head_idx * q_heads_per_kv +
                   row % q_heads_per_kv;
        };

        constexpr int lds_stride = 64 + kReducePad;
        constexpr int wave_stride = 16 * lds_stride;
        const int acc_row = lane_id & 15;
        const int acc_col = lane_id >> 4;
        auto *reduce_lds = reinterpret_cast<float *>(shared_mem);
        auto *lane_lds = reduce_lds + warp_id * wave_stride + acc_row * lds_stride + acc_col;
        for (int m = 0; m < Mloop; ++m)
        {
            for (int col = 0; col < ValueDim; col += 64)
            {
                for (int group = 0; group < 4; ++group)
                {
                    for (int i = 0; i < 4; ++i)
                    {
                        lane_lds[group * 16 + 4 * i] = acc_o[m][col / 16 + group][i];
                    }
                }
                __syncthreads();
                const int store_row = m * 16 + tid / 16;
                const int store_col = (tid % 16) * 4;
                if (store_row < tile_rows)
                {
                    float4_t result{};
                    const auto *src = reduce_lds + (tid / 16) * lds_stride + store_col;
                    for (int wave = 0; wave < kWarps; ++wave)
                    {
                        result += *reinterpret_cast<const float4_t *>(src + wave * wave_stride);
                    }
                    const scalarx4_t packed{from_float<Out>(result[0]),
                                            from_float<Out>(result[1]),
                                            from_float<Out>(result[2]),
                                            from_float<Out>(result[3])};
                    auto *dst = output + output_row(store_row) * output_stride + col + store_col;
                    *reinterpret_cast<scalarx4_t *>(dst) = packed;
                }
                __syncthreads();
            }
        }

        if (split && warp_id == 0 && acc_col == 0)
        {
            auto *sums = reinterpret_cast<float *>(out_tmp);
            auto *maxima = reinterpret_cast<float *>(out_tmp + offsets.maxima());
            for (int m = 0; m < Mloop; ++m)
            {
                const int row = m * 16 + acc_row;
                if (row < tile_rows)
                {
                    const int i = output_row(row) * balanced_seq_len_tile + partition_idx;
                    sums[i] = partition_sum[m];
                    maxima[i] = partition_max[m] * scale_softmax_log2;
                }
            }
        }
    }
}

} // namespace

template <int Layout,
          typename Out,
          typename Query,
          typename Cache,
          bool NativeFp8,
          bool E4M3,
          int Dim,
          int ValueDim>
void paged_attention_simple_launcher(const Paged_attention_params &a, cudaStream_t stream)
{
    const Window window{a.window_size_left, a.window_size_right};
    auto *out = static_cast<Out *>(a.out_ptr);
    auto *scratch = static_cast<Out *>(a.out_tmp);
    const auto *q = static_cast<const Query *>(a.query_ptr);
    const auto *k = static_cast<const Cache *>(a.key_cache_ptr);
    const auto *v = static_cast<const Cache *>(a.value_cache_ptr);
    const auto *alibi_slopes = static_cast<const float *>(a.alibi_slopes_ptr);
    const auto *sinks = static_cast<const Out *>(a.s_aux_ptr);

    REUSEKV_SWITCH(a.reuse_kv, [&] {
        constexpr int q_tiles = REUSE_KV_TIMES <= 32 ? 1 : 2;
        constexpr int q_rows = REUSE_KV_TIMES / q_tiles;
        constexpr int q_element_bytes = NativeFp8 ? 1 : sizeof(Out);
        constexpr int v_tile_bytes = 32 * 64;
        // Native token-major PV uses matrix loads into a 2 KB-aligned LDS tile on gfx92a.
        constexpr int v_lds_alignment = NativeFp8 && Layout != 0 ? v_tile_bytes : 128;
        constexpr int q_lds = ceil_div(q_rows * (Dim + kQueryPad) * q_element_bytes, v_lds_alignment) *
                              v_lds_alignment;
        constexpr int v_lds = Layout == 0 ? 0 : kWarps * v_tile_bytes;
        constexpr int reduce_lds = kWarps * 16 * (64 + kReducePad) * sizeof(float);
        constexpr int shared_bytes = q_lds + v_lds > reduce_lds ? q_lds + v_lds : reduce_lds;

        const dim3 grid(a.num_kv_heads * q_tiles, a.balanced_seq_len_tile, a.batch);
        paged_attention_simple_kernel<Layout, Out, Query, Cache, NativeFp8, E4M3, Dim, ValueDim,
                                      q_rows, q_tiles, q_lds, v_lds>
            <<<grid, kThreads, shared_bytes, stream>>>(out,
                                                      scratch,
                                                      q,
                                                      k,
                                                      v,
                                                      a.num_heads,
                                                      a.num_kv_heads,
                                                      a.block_tables_ptr,
                                                      a.seq_lens_ptr,
                                                      a.max_num_blocks_per_seq,
                                                      a.q_stride,
                                                      a.k_block_stride,
                                                      a.v_block_stride,
                                                      a.balanced_seq_len_tile,
                                                      a.mtp,
                                                      a.page_size,
                                                      window,
                                                      alibi_slopes,
                                                      sinks,
                                                      a.sink_per_head);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (a.balanced_seq_len_tile > 1)
    {
        const dim3 combine_grid(a.num_heads, a.batch);
        const int stats_bytes = 2 * a.balanced_seq_len_tile * sizeof(float);
        paged_attention_combine_opt<Out, ValueDim, WARP_SIZE, kPageSize>
            <<<combine_grid, WARP_SIZE, stats_bytes, stream>>>(
                out, scratch, a.seq_lens_ptr, a.balanced_seq_len_tile, a.num_heads, a.mtp, window);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}
