// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_KERNEL_H
#define PAGED_ATTENTION_KERNEL_H

#include "paged_attention_common.h"
#include "paged_attention_query_deal.h"
#include "paged_attention_qk_gemm_custom.h"
#include "paged_attention_qk_gemm_bhsd.h"
#include "paged_attention_qk_gemm_bshd.h"
#include "paged_attention_pv_gemm_custom.h"
#include "paged_attention_pv_gemm_bhsd.h"
#include "paged_attention_pv_gemm_bshd.h"

template <typename query_t, typename q_compute_t, bool is_e4m3, int HEAD_SIZE, int NUM_THREADS, int Q_LDS_PAD,
          int NUM_Q_TILES>
__forceinline__ __device__ void prefetch_q_to_lds(const query_t *q,
                                                  char *smem_q,
                                                  int num_heads,
                                                  int num_kv_heads,
                                                  int mtp,
                                                  int kv_head_idx,
                                                  int batch_idx,
                                                  int q_stride,
                                                  int q_tile_idx)
{
    if constexpr (2 == sizeof(query_t))
    {
        if constexpr (!is_e4m3)
        {
            // b16_to_b16
            prefetch_q_to_lds_b16_to_b16<query_t, is_e4m3, HEAD_SIZE, NUM_THREADS, Q_LDS_PAD, NUM_Q_TILES>(
                q,
                reinterpret_cast<query_t *>(smem_q),
                num_heads,
                num_kv_heads,
                mtp,
                kv_head_idx,
                batch_idx,
                q_stride,
                q_tile_idx);
        }
        else
        {
            // b16_to_b8
            prefetch_q_to_lds_b16_to_b8<query_t, is_e4m3, HEAD_SIZE, NUM_THREADS, Q_LDS_PAD, NUM_Q_TILES>(
                q,
                reinterpret_cast<uint8_t *>(smem_q),
                num_heads,
                num_kv_heads,
                mtp,
                kv_head_idx,
                batch_idx,
                q_stride,
                q_tile_idx);
        }
    }
    else if constexpr (1 == sizeof(query_t))
    {
        if constexpr (!is_e4m3)
        {
            prefetch_q_to_lds_b8_to_b16<query_t, q_compute_t, HEAD_SIZE, NUM_THREADS, Q_LDS_PAD, NUM_Q_TILES>(
                q,
                reinterpret_cast<q_compute_t *>(smem_q),
                num_heads,
                num_kv_heads,
                mtp,
                kv_head_idx,
                batch_idx,
                q_stride,
                q_tile_idx);
        }
        else
        {
            // b8_to_b8
            prefetch_q_to_lds_b8_to_b8<query_t, is_e4m3, HEAD_SIZE, NUM_THREADS, Q_LDS_PAD, NUM_Q_TILES>(
                q,
                reinterpret_cast<uint8_t *>(smem_q),
                num_heads,
                num_kv_heads,
                mtp,
                kv_head_idx,
                batch_idx,
                q_stride,
                q_tile_idx);
        }
    }
    else
    {
        static_assert(sizeof(query_t) == 1 || sizeof(query_t) == 2, "prefetch_q_to_lds: unsupported query_t!");
    }
    return;
}

template <typename query_t,
          typename cache_t,
          bool is_query_fp16,
          bool is_kv_fp8,
          bool is_e4m3,
          int LAYOUT,
          int Mloop,
          int HEAD_SIZE,
          int BLOCK_SIZE,
          int Q_LDS_PAD,
          int NUM_Q_TILES>
__forceinline__ __device__ void qk_gemm(const cache_t *k_ptr,
                                        const char *smem_q,
                                        int seqlen_q_per_kv_head,
                                        float4_t s_reg[Mloop][BLOCK_SIZE / 16],
                                        int block_idx,
                                        int valid_seqlen_kv)
{
    if constexpr (PA_LAYOUT_CUSTOM == LAYOUT)
    {
        qk_gemm_custom<query_t, cache_t, is_query_fp16, is_kv_fp8, is_e4m3, Mloop, HEAD_SIZE, BLOCK_SIZE, Q_LDS_PAD>(
            k_ptr, smem_q, seqlen_q_per_kv_head, s_reg, block_idx, valid_seqlen_kv);
    }
    else if constexpr (PA_LAYOUT_BHSD == LAYOUT)
    {
        qk_gemm_bhsd<query_t, cache_t, is_query_fp16, is_kv_fp8, is_e4m3, Mloop, HEAD_SIZE, BLOCK_SIZE, Q_LDS_PAD>(
            k_ptr, smem_q, seqlen_q_per_kv_head, s_reg, block_idx, valid_seqlen_kv);
    }
    else if constexpr (PA_LAYOUT_BSHD == LAYOUT)
    {
        qk_gemm_bshd<query_t,
                     cache_t,
                     is_query_fp16,
                     is_kv_fp8,
                     is_e4m3,
                     Mloop,
                     HEAD_SIZE,
                     BLOCK_SIZE,
                     Q_LDS_PAD,
                     NUM_Q_TILES>(k_ptr, smem_q, seqlen_q_per_kv_head, s_reg, block_idx, valid_seqlen_kv);
    }
    else
    {
        static_assert(PA_LAYOUT_CUSTOM == LAYOUT || PA_LAYOUT_BHSD == LAYOUT || PA_LAYOUT_BSHD == LAYOUT,
                      "qk_gemm: invalid LAYOUT!");
    }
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
__forceinline__ __device__ void pv_gemm(cache_t *smem_v,
                                        const cache_t *v_ptr,
                                        float4_t s_reg[Mloop][BLOCK_SIZE / 16],
                                        float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                        int block_idx,
                                        int valid_seqlen_kv,
                                        int num_kv_heads)
{
    if constexpr (PA_LAYOUT_CUSTOM == LAYOUT)
    {
        pv_gemm_custom<query_t, cache_t, is_query_fp16, is_kv_fp8, is_e4m3, LAYOUT, Mloop, HEAD_SIZE_V, BLOCK_SIZE>(
            v_ptr, s_reg, acc_o, block_idx, valid_seqlen_kv);
    }
    else if constexpr (PA_LAYOUT_BHSD == LAYOUT)
    {
        pv_gemm_bhsd<query_t, cache_t, is_query_fp16, is_kv_fp8, is_e4m3, LAYOUT, Mloop, HEAD_SIZE_V, BLOCK_SIZE>(
            smem_v, v_ptr, s_reg, acc_o, block_idx, valid_seqlen_kv, num_kv_heads);
    }
    else if constexpr (PA_LAYOUT_BSHD == LAYOUT)
    {
        pv_gemm_bshd<query_t,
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
    else
    {
        static_assert(PA_LAYOUT_CUSTOM == LAYOUT || PA_LAYOUT_BHSD == LAYOUT || PA_LAYOUT_BSHD == LAYOUT,
                      "pv_gemm: invalid LAYOUT!");
    }
}

#endif //  PAGED_ATTENTION_KERNEL_H
