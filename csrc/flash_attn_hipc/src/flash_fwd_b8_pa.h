// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once
#include "flash_fwd_b16_pa.h"

namespace flash {

////////////////////////////////////////////////////////////////////////////////////////////////////
// MLS-based FP8 Paged Attention, >= gfx938
////////////////////////////////////////////////////////////////////////////////////////////////////

template<int REUSE_KV_TIMES, int K_LOOP_COUNT, int K_WARP_COUNT, int M_WARP_COUNT, int M_MMAC_COUNT, int WARP_NUM, typename ElementAccum>
__forceinline__ __device__ void fp8_kvcache_acco_reduce_compact_gfx938(
        vec4_Accum<ElementAccum> acc_o[K_LOOP_COUNT * M_WARP_COUNT * K_WARP_COUNT][4],
        ElementAccum* acc_o_lds,
        int seqlen_q,
        int warp_id,
        int lane_id) {
    constexpr int kReduceBlockK = 32;
    constexpr int kReduceRows = M_WARP_COUNT * M_MMAC_COUNT * 16;
    const int q_seq_idx = lane_id & 15;
    const int lane_dim_offset = (lane_id >> 4) * 4;
    const int even_reuse_kv_times = (REUSE_KV_TIMES > 0) ? ((REUSE_KV_TIMES + 1) / 2) * 2 : ((seqlen_q + 1) / 2) * 2;
    const bool is_valid_q_lane = q_seq_idx < even_reuse_kv_times;

    #pragma unroll
    for (int h_idx = 0; h_idx < K_LOOP_COUNT; ++h_idx) {
        #pragma unroll
        for (int k_idx = 0; k_idx < K_WARP_COUNT; ++k_idx) {
            if (is_valid_q_lane) {
                #pragma unroll
                for (int warp_m_idx = 0; warp_m_idx < M_WARP_COUNT; ++warp_m_idx) {
                    #pragma unroll
                    for (int min_tile_m = 0; min_tile_m < M_MMAC_COUNT; ++min_tile_m) {
                        #pragma unroll
                        for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                            const int row_idx = warp_m_idx * M_MMAC_COUNT * 16 + min_tile_m * 16 + q_seq_idx;
                            const int lds_offset = (warp_id * kReduceRows + row_idx) * kReduceBlockK
                                                 + min_tile_n * 16 + lane_dim_offset;
                            const int tile_32x32_id = h_idx * M_WARP_COUNT * K_WARP_COUNT
                                                     + k_idx * M_WARP_COUNT + warp_m_idx;
                            *(vec4_fp32*)(acc_o_lds + lds_offset) = acc_o[tile_32x32_id][min_tile_n * 2 + min_tile_m].f32;
                        }
                    }
                }
            }
            __syncthreads();

            if constexpr (WARP_NUM > 1) {
                if (warp_id == 0) {
                    if (is_valid_q_lane) {
                        #pragma unroll
                        for (int warp_m_idx = 0; warp_m_idx < M_WARP_COUNT; ++warp_m_idx) {
                            #pragma unroll
                            for (int min_tile_m = 0; min_tile_m < M_MMAC_COUNT; ++min_tile_m) {
                                #pragma unroll
                                for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                                    #pragma unroll
                                    for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                                        const int row_idx = warp_m_idx * M_MMAC_COUNT * 16 + min_tile_m * 16 + q_seq_idx;
                                        const int lds_offset = row_idx * kReduceBlockK
                                                             + min_tile_n * 16 + lane_dim_offset + vec_idx;
                                        ElementAccum acc_tmp = acc_o_lds[lds_offset];
                                        #pragma unroll
                                        for (int loop = 1; loop < WARP_NUM; ++loop) {
                                            acc_tmp += acc_o_lds[lds_offset + loop * kReduceRows * kReduceBlockK];
                                        }
                                        acc_o_lds[lds_offset] = acc_tmp;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();

            if (is_valid_q_lane) {
                #pragma unroll
                for (int warp_m_idx = 0; warp_m_idx < M_WARP_COUNT; ++warp_m_idx) {
                    #pragma unroll
                    for (int min_tile_m = 0; min_tile_m < M_MMAC_COUNT; ++min_tile_m) {
                        #pragma unroll
                        for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                            const int row_idx = warp_m_idx * M_MMAC_COUNT * 16 + min_tile_m * 16 + q_seq_idx;
                            const int lds_offset = row_idx * kReduceBlockK
                                                 + min_tile_n * 16 + lane_dim_offset;
                            const int tile_32x32_id = h_idx * M_WARP_COUNT * K_WARP_COUNT
                                                     + k_idx * M_WARP_COUNT + warp_m_idx;
                            acc_o[tile_32x32_id][min_tile_n * 2 + min_tile_m].f32 = *(vec4_fp32*)(acc_o_lds + lds_offset);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

template <typename DataType, int M_WARP_COUNT, int N_WARP_COUNT, int M_MMAC_COUNT>
inline __device__ void fp8_kvcache_apply_mask_local_causal_gfx938(
        DataType tensor[M_WARP_COUNT * N_WARP_COUNT][4], const int col_idx_offset_,
        const int max_seqlen_k, const int row_idx_offset_, const int max_seqlen_q,
        const int ngroups, const int window_size_left, const int window_size_right) {
    const int lane_id = threadIdx.x & 63;
    const int row_idx_offset = row_idx_offset_ + (lane_id & 15);
    const int col_idx_offset = col_idx_offset_ + (lane_id >> 4) * 8;
    #pragma unroll
    for (int mi = 0; mi < M_WARP_COUNT; ++mi) {
        const int row_idx_base = row_idx_offset + mi * 32;
        #pragma unroll
        for (int min_tile_m = 0; min_tile_m < M_MMAC_COUNT; ++min_tile_m) {
            const int row_idx = row_idx_base + min_tile_m * 16;
            const int logical_row = row_idx / ngroups;
            const int logical_q = max_seqlen_q / ngroups;
            const int col_idx_limit_left = max(0, logical_row + max_seqlen_k - logical_q - window_size_left);
            const int col_idx_limit_right = min(max_seqlen_k, logical_row + max_seqlen_k - logical_q + window_size_right);
            #pragma unroll
            for (int ni = 0; ni < N_WARP_COUNT; ++ni)  {
                #pragma unroll
                for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    const int col_idx_base = col_idx_offset + ni * 32 + min_tile_n * 4;
                    #pragma unroll
                    for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                        const int col_idx = col_idx_base + vec_idx;
                        tensor[mi + ni * M_WARP_COUNT][min_tile_n * 2 + min_tile_m].f32[vec_idx] =
                            (col_idx < col_idx_limit_left || col_idx > col_idx_limit_right)
                                ? -INFINITY
                                : tensor[mi + ni * M_WARP_COUNT][min_tile_n * 2 + min_tile_m].f32[vec_idx];
                    }
                }
            }
        }
    }
}

template<int kHeadDim, int kBlockM, int WARP_M, int M_MMAC_COUNT, typename Element>
__forceinline__ __device__ void fp8_mha_prefetch_q_to_vgpr_gfx938(
        vec4_uint q_addr,
        Element* q_lds,
        union_vec16_fp8 q_reg[M_MMAC_COUNT][kHeadDim / 64],
        int warp_id,
        int query_seqlen_stride,
        int max_seq_q_offset) {
    static_assert(kHeadDim == 128 || kHeadDim == 256);
    static_assert(WARP_M == 32);

    vec4_uint q_srsrc;
    q_srsrc[1] = q_addr[1];
    q_srsrc[2] = query_seqlen_stride;

    #pragma unroll
    for (int min_tile_m = 0; min_tile_m < M_MMAC_COUNT; ++min_tile_m) {
        #pragma unroll
        for (int k_loop = 0; k_loop < kHeadDim / 128; ++k_loop) {
            if (warp_id == min_tile_m) {
                const int q_row_base = min_tile_m * 16;
                const int valid_rows = max_seq_q_offset - q_row_base;
                const int safe_q_row_base = valid_rows <= 0 ? 0 : q_row_base;
                const int nm_filter = inline_min_max<0, 16>(16 - valid_rows);
                q_srsrc[3] = valid_rows >= 16 ? 0 : (nm_filter << 8);

                const int64_t row_offset_bytes = int64_t(safe_q_row_base) * int64_t(query_seqlen_stride) * sizeof(Element);
                const int64_t dim_offset_bytes = int64_t(k_loop) * 128 * sizeof(Element);
                *(uint64_t*)&q_srsrc = VA_LIMIT_BITS(*(uint64_t*)&q_addr + row_offset_bytes + dim_offset_bytes);

                const int lds_offset_bytes = (min_tile_m * (kHeadDim / 128) + k_loop) * 16 * 128 * sizeof(Element);
                inline_matrix_load_128x16_b8_lds_trans<0, 1>(q_lds, q_srsrc, lds_offset_bytes, 0);
            }
        }
    }
    flash::wait_buffer_data_arrived<true/*sync*/>(0);

    #pragma unroll
    for (int min_tile_m = 0; min_tile_m < M_MMAC_COUNT; ++min_tile_m) {
        #pragma unroll
        for (int k_loop = 0; k_loop < kHeadDim / 128; ++k_loop) {
            const int lds_offset_bytes = (min_tile_m * (kHeadDim / 128) + k_loop) * 16 * 128 * sizeof(Element);
            const int q_lds_load_offset = reinterpret_cast<size_t>(q_lds) + lds_offset_bytes;
            DS_READ_MATRIX_64x16_B8(q_lds_load_offset,        q_reg[min_tile_m][k_loop * 2 + 0].i32x4, true/*transpose*/)
            DS_READ_MATRIX_64x16_B8(q_lds_load_offset + 1024, q_reg[min_tile_m][k_loop * 2 + 1].i32x4, true/*transpose*/)
            flash::wait_lds_data_arrived<true/*sync*/>(0);
        }
    }
    __builtin_amdgcn_sched_barrier(0);
}

template<int kBlockM, int WARP_M, int M_MMAC_COUNT, typename Element>
__forceinline__ __device__ void fp8_mha_prefetch_q_to_vgpr_hdim192_gfx938(
        vec4_uint q_addr,
        Element* q_lds,
        union_vec16_fp8 q_reg[M_MMAC_COUNT][3],
        int warp_id,
        int query_seqlen_stride,
        int max_seq_q_offset) {
    static_assert(WARP_M == 32);
    constexpr int kLoadBytes = 16 * 128 * sizeof(Element);

    vec4_uint q_srsrc;
    q_srsrc[1] = q_addr[1];
    q_srsrc[2] = query_seqlen_stride;

    #pragma unroll
    for (int min_tile_m = 0; min_tile_m < M_MMAC_COUNT; ++min_tile_m) {
        if (warp_id == min_tile_m) {
            const int q_row_base = min_tile_m * 16;
            const int valid_rows = max_seq_q_offset - q_row_base;
            const int safe_q_row_base = valid_rows <= 0 ? 0 : q_row_base;
            const int nm_filter = inline_min_max<0, 16>(16 - valid_rows);
            q_srsrc[3] = valid_rows >= 16 ? 0 : (nm_filter << 8);

            const int64_t row_offset_bytes = int64_t(safe_q_row_base) * int64_t(query_seqlen_stride) * sizeof(Element);

            *(uint64_t*)&q_srsrc = VA_LIMIT_BITS(*(uint64_t*)&q_addr + row_offset_bytes);
            const int q_lds_first_offset = (min_tile_m * 2 + 0) * kLoadBytes;
            inline_matrix_load_128x16_b8_lds_trans<0, 1>(q_lds, q_srsrc, q_lds_first_offset, 0);

            *(uint64_t*)&q_srsrc = VA_LIMIT_BITS(*(uint64_t*)&q_addr + row_offset_bytes + 64 * sizeof(Element));
            const int q_lds_tail_offset = (min_tile_m * 2 + 1) * kLoadBytes;
            inline_matrix_load_128x16_b8_lds_trans<0, 1>(q_lds, q_srsrc, q_lds_tail_offset, 0);
        }
    }
    flash::wait_buffer_data_arrived<true/*sync*/>(0);

    #pragma unroll
    for (int min_tile_m = 0; min_tile_m < M_MMAC_COUNT; ++min_tile_m) {
        const int q_lds_first_load = reinterpret_cast<size_t>(q_lds) + (min_tile_m * 2 + 0) * kLoadBytes;
        DS_READ_MATRIX_64x16_B8(q_lds_first_load,        q_reg[min_tile_m][0].i32x4, true/*transpose*/)
        DS_READ_MATRIX_64x16_B8(q_lds_first_load + 1024, q_reg[min_tile_m][1].i32x4, true/*transpose*/)
        flash::wait_lds_data_arrived<true/*sync*/>(0);

        const int q_lds_tail_load = reinterpret_cast<size_t>(q_lds) + (min_tile_m * 2 + 1) * kLoadBytes;
        DS_READ_MATRIX_64x16_B8(q_lds_tail_load + 1024, q_reg[min_tile_m][2].i32x4, true/*transpose*/)
        flash::wait_lds_data_arrived<true/*sync*/>(0);
    }
    __builtin_amdgcn_sched_barrier(0);
}


template<typename Kernel_traits, bool Is_causal, bool Is_Varlen, bool Split, bool Is_local, int M_MMAC_COUNT, int REUSE_KV_TIMES, int HEADDIM_V_SPLIT, int Partition_Size, typename Params>
inline __device__ void compute_attn_1rowblock_splitkv_fp8_gfx938(const Params &params, const int bidb, const int bidh, const int warp_id) {
    using Element          = fp8_e4m3;
    using ElementAccum     = typename Kernel_traits::ElementAccum;
    using SplitkvAccumType = typename Kernel_traits::SplitkvAccumType;
    constexpr int kBlockM  = Kernel_traits::kBlockM;
    constexpr int kBlockN  = Kernel_traits::kBlockN;
    constexpr int kBlockK  = Kernel_traits::kBlockK;
    constexpr int kHeadDim = Kernel_traits::kHeadDim;
    constexpr int kHeadDimV = Kernel_traits::kHeadDimV;
    constexpr int WARP_M   = Kernel_traits::kWaveM;
    constexpr int WARP_N   = Kernel_traits::kWaveN;
    constexpr int STAGES   = Kernel_traits::STAGES;
    constexpr int WARP_NUM = kBlockN / WARP_N;
    constexpr int kHeadDimVSplit = kHeadDimV / HEADDIM_V_SPLIT;

    static_assert(kBlockK == 64);
    static_assert(kHeadDim == 128 || kHeadDim == 256 || (kHeadDim == 192 && kHeadDimV == 128));
    static_assert(kHeadDimVSplit == 128);

    flash::SafeDecodeBlockInfo binfo;
    binfo.set_params<Params, /*Is_Q_varlen=*/Is_Varlen, /*Is_K_Cumulative=*/false>(params, bidb);

    int split_id = 0;
    int original_actual_seqlen_k = binfo.actual_seqlen_k;
    int partition_size = 0;
    if constexpr (Split) {
        split_id = blockIdx.y;
        if constexpr (Is_Varlen) {
            partition_size = splitkv_get_partitionsize_of_fix_numsplits(binfo.actual_seqlen_k, params.num_splits);
            binfo.actual_seqlen_k = min(binfo.actual_seqlen_k - split_id * partition_size, partition_size);
        } else {
            partition_size = params.partition_size;
            int num_splits = max(1, floor_div(binfo.actual_seqlen_k, partition_size));
            binfo.actual_seqlen_k = (split_id == num_splits - 1)
                ? binfo.actual_seqlen_k - split_id * partition_size : partition_size;
            binfo.actual_seqlen_k = (split_id >= num_splits) ? 0 : binfo.actual_seqlen_k;
            if (split_id >= num_splits) return;
        }
    }

    int block_x = blockIdx.x;
    const int m_block = block_x / HEADDIM_V_SPLIT;
    const int headdim_split_id = block_x & (HEADDIM_V_SPLIT - 1);

    int ngroups = 1;
    int actual_seqlen_q = binfo.actual_seqlen_q;
    if constexpr (Is_Varlen) {
        ngroups = params.ngroups;
        actual_seqlen_q = binfo.actual_seqlen_q * ngroups;
    }
    if (m_block * kBlockM >= actual_seqlen_q || binfo.actual_seqlen_k <= 0) return;

    extern __shared__ Element fp8_smem[];
    constexpr int q_smem_bytes = STAGES * kBlockM * kBlockK * sizeof(Element);
    constexpr int kv_smem_bytes = STAGES * kBlockK * WARP_N * sizeof(Element) * WARP_NUM;
    constexpr int gemm_smem_bytes = q_smem_bytes > kv_smem_bytes ? q_smem_bytes : kv_smem_bytes;
    Element* q_lds = reinterpret_cast<Element*>(fp8_smem);
    Element* k_lds = reinterpret_cast<Element*>(fp8_smem);
    Element* v_lds = k_lds;
    ElementAccum* acc_o_lds = reinterpret_cast<ElementAccum*>(fp8_smem);
    ElementAccum* max_lds = reinterpret_cast<ElementAccum*>(
        reinterpret_cast<char*>(fp8_smem) + gemm_smem_bytes);

    const int query_seqlen_stride = params.q_row_stride;
    const int kcache_seqlen_stride = params.k_row_stride;
    const int vcache_seqlen_stride = params.v_row_stride;

    int n_block_min = 0;
    int n_block_max = ceil_div(binfo.actual_seqlen_k, kBlockN);
    if constexpr (Is_local) {
        const int q_row_start = m_block * kBlockM;
        const int q_row_end = min(actual_seqlen_q, (m_block + 1) * kBlockM) - 1;
        const int logical_q = Is_Varlen ? actual_seqlen_q / ngroups : actual_seqlen_q;
        const int logical_row_start = Is_Varlen ? q_row_start / ngroups : q_row_start;
        const int logical_row_end = Is_Varlen ? q_row_end / ngroups : q_row_end;
        const int split_seqlen_start = Split ? split_id * partition_size : 0;
        const int local_left = max(0, logical_row_start + original_actual_seqlen_k - logical_q - params.window_size_left);
        const int local_right = min(original_actual_seqlen_k, logical_row_end + original_actual_seqlen_k - logical_q + params.window_size_right + 1);
        const int split_local_left = local_left - split_seqlen_start;
        const int split_local_right = local_right - split_seqlen_start;
        const int n_block_count = n_block_max;
        const int raw_n_block_min = max(0, split_local_left / kBlockN);
        const int raw_n_block_max = ceil_div(max(0, split_local_right), kBlockN);
        n_block_min = min(max(raw_n_block_min, 0), max(0, n_block_count - 1));
        n_block_max = min(max(raw_n_block_max, n_block_min + 1), n_block_count);
    }

    const int page_block_size = params.page_block_size;
    int *block_table = params.block_table + bidb * params.block_table_batch_stride;
    const int this_split_seqlen_start = Split ? split_id * partition_size : 0;
    block_table = block_table + (Split ? ceil_div(this_split_seqlen_start, page_block_size) : 0);
    const int block_table_idx = n_block_min * kBlockN / page_block_size;
    const int block_table_offset = n_block_min * kBlockN - block_table_idx * page_block_size;
    const int64_t row_offset_k = int64_t(block_table[block_table_idx]) * int64_t(params.k_batch_stride)
        + block_table_offset * params.k_row_stride + (bidh / params.h_h_k_ratio) * params.k_head_stride;
    const int64_t row_offset_v = int64_t(block_table[block_table_idx]) * int64_t(params.v_batch_stride)
        + block_table_offset * params.v_row_stride + (bidh / params.h_h_k_ratio) * params.v_head_stride;
    const int64_t row_offset_q = Is_Varlen
        ? binfo.sum_s_q * ngroups * int64_t(query_seqlen_stride) + bidh * params.q_head_stride + m_block * kBlockM * int64_t(query_seqlen_stride)
        : bidb * int64_t(params.q_batch_stride) + bidh * params.q_head_stride + m_block * kBlockM * int64_t(query_seqlen_stride);

    auto q_addr = prepare_for_buffer_load<kHeadDim, Element, false>(reinterpret_cast<Element*>(params.q_ptr) + row_offset_q);
    auto k_addr = prepare_for_buffer_load<kHeadDim, Element, false>(reinterpret_cast<Element*>(params.k_ptr) + row_offset_k);
    auto v_addr = prepare_for_buffer_load<kHeadDimV, Element, false>(reinterpret_cast<Element*>(params.v_ptr) + row_offset_v + headdim_split_id * kHeadDimVSplit);

#if defined(FP8_NO_SCALES)
    constexpr ElementAccum v_descale = ElementAccum(1.0f);
#else
    const ElementAccum q_descale = params.q_descale_ptr[0];
    const ElementAccum k_descale = params.k_descale_ptr[0];
    const ElementAccum v_descale = params.v_descale_ptr[0];
    const __float2 qk_descale = {q_descale * k_descale, q_descale * k_descale};
#endif

    int row_offset_lse;
    ElementAccum *scores_sum_ptr = nullptr;
    ElementAccum *scores_max_ptr = nullptr;
    ElementAccum *softmax_lse_ptr = nullptr;
    if constexpr (Split) {
        int row_offset_scores_split;
        if constexpr (Is_Varlen) {
            row_offset_lse = bidh * ngroups * params.total_q + binfo.sum_s_q + m_block * kBlockM;
            row_offset_scores_split = split_id * (params.h * ngroups * params.total_q);
            softmax_lse_ptr = reinterpret_cast<ElementAccum*>(params.softmax_lseaccum_ptr) + row_offset_lse + row_offset_scores_split;
        } else {
            row_offset_lse = (bidb * params.h + bidh) * params.seqlen_q + m_block * kBlockM;
            row_offset_scores_split = split_id * (params.b * params.h * params.seqlen_q);
            scores_sum_ptr = reinterpret_cast<ElementAccum*>(params.scores_sum_ptr) + row_offset_lse + row_offset_scores_split;
            scores_max_ptr = reinterpret_cast<ElementAccum*>(params.scores_max_ptr) + row_offset_lse + row_offset_scores_split;
        }
    } else {
        if constexpr (Is_Varlen) {
            row_offset_lse = bidh * ngroups * params.total_q + binfo.sum_s_q + m_block * kBlockM;
            softmax_lse_ptr = reinterpret_cast<ElementAccum*>(params.softmax_lse_ptr) + row_offset_lse;
        } else {
            row_offset_lse = (bidb * params.h + bidh) * params.seqlen_q + m_block * kBlockM;
            softmax_lse_ptr = reinterpret_cast<ElementAccum*>(params.softmax_lse_ptr) + row_offset_lse;
        }
    }

    constexpr int M_WARP_COUNT = WARP_M / 32;
    constexpr int K_WARP_COUNT = kBlockK / 32;
    constexpr int N_WARP_COUNT = WARP_N / 32;
    constexpr int K_LOOP_COUNT = kHeadDimVSplit / kBlockK;

    vec2_Accum<ElementAccum> scores_max[M_WARP_COUNT];
    vec2_Accum<ElementAccum> scores_sum[M_WARP_COUNT];
    vec4_Accum<ElementAccum> acc_o[K_LOOP_COUNT * M_WARP_COUNT * K_WARP_COUNT][4];

    union_vec16_fp8 q_reg[M_MMAC_COUNT][kHeadDim / 64];
    attention_initialize<K_LOOP_COUNT, M_WARP_COUNT, K_WARP_COUNT, M_MMAC_COUNT, ElementAccum>(scores_max, scores_sum, acc_o);
    if constexpr (kHeadDim == 192 && kHeadDimV == 128) {
        fp8_mha_prefetch_q_to_vgpr_hdim192_gfx938<kBlockM, WARP_M, M_MMAC_COUNT, Element>(
            q_addr, q_lds, q_reg, warp_id, query_seqlen_stride, actual_seqlen_q - m_block * kBlockM);
    } else {
        fp8_mha_prefetch_q_to_vgpr_gfx938<kHeadDim, kBlockM, WARP_M, M_MMAC_COUNT, Element>(
            q_addr, q_lds, q_reg, warp_id, query_seqlen_stride, actual_seqlen_q - m_block * kBlockM);
    }

    int n_block_loop = n_block_min;
    constexpr bool PrefetchK = true;
    if constexpr (PrefetchK) {
        int warp_seqkv_limit = binfo.actual_seqlen_k - n_block_min * kBlockN;
        fp8_kvcache_prefetch_k_gfx938<WARP_NUM, Element>(k_addr, k_lds, warp_id, kcache_seqlen_stride, warp_seqkv_limit);
    }
    for (; n_block_loop < n_block_max; ++n_block_loop) {
        const int warp_offset_in_seqkv = n_block_loop * kBlockN + warp_id * WARP_N;
        const int warp_seqkv_limit = binfo.actual_seqlen_k - n_block_loop * kBlockN;
        constexpr bool PrefetchVInQK = (kHeadDim == 128 && K_LOOP_COUNT == 2);

        if constexpr (!PrefetchK) {
            fp8_kvcache_prefetch_k_gfx938<WARP_NUM, Element>(k_addr, k_lds, warp_id, kcache_seqlen_stride, warp_seqkv_limit);
        }

        vec4_Accum<ElementAccum> s_reg[M_WARP_COUNT * N_WARP_COUNT][4];
        fp8_kvcache_qk_gemm_gfx938<PrefetchVInQK, K_LOOP_COUNT, kHeadDim, kBlockK, WARP_M, WARP_N, WARP_NUM, M_MMAC_COUNT, Element, ElementAccum>(
            k_addr, v_addr, k_lds, v_lds, q_reg, s_reg, warp_id, kcache_seqlen_stride, vcache_seqlen_stride, warp_seqkv_limit);
        if constexpr (!PrefetchVInQK) {
            fp8_kvcache_prefetch_v_gfx938<K_LOOP_COUNT, kBlockK, WARP_NUM, Element>(
                v_addr, v_lds, warp_id, vcache_seqlen_stride, warp_seqkv_limit);
        }

#if !defined(FP8_NO_SCALES)
        fp8_kvcache_apply_descale_gfx938<
            vec4_Accum<ElementAccum>, M_WARP_COUNT, N_WARP_COUNT,
            M_MMAC_COUNT>(s_reg, qk_descale);
#endif

        if constexpr (Is_causal) {
            if constexpr (Is_Varlen) {
                if constexpr (Is_local) {
                    fp8_kvcache_apply_mask_local_causal_gfx938<vec4_Accum<ElementAccum>, M_WARP_COUNT, N_WARP_COUNT, M_MMAC_COUNT>(
                        s_reg, warp_offset_in_seqkv + this_split_seqlen_start, original_actual_seqlen_k, m_block * kBlockM, actual_seqlen_q, ngroups, params.window_size_left, params.window_size_right);
                } else {
                    kvcache_apply_mask_causal_gfx938<vec4_Accum<ElementAccum>, M_WARP_COUNT, N_WARP_COUNT, M_MMAC_COUNT>(
                        s_reg, warp_offset_in_seqkv + this_split_seqlen_start, original_actual_seqlen_k, m_block * kBlockM, actual_seqlen_q, ngroups);
                }
            } else {
                kvcache_apply_mask_causal_gfx938_mtp<vec4_Accum<ElementAccum>, M_WARP_COUNT, N_WARP_COUNT, M_MMAC_COUNT>(
                    s_reg, warp_offset_in_seqkv + this_split_seqlen_start, original_actual_seqlen_k, m_block * kBlockM, actual_seqlen_q, params.mtp, params.layout);
            }
        } else {
            kvcache_apply_mask_gfx938<vec4_Accum<ElementAccum>, M_WARP_COUNT, N_WARP_COUNT, M_MMAC_COUNT>(s_reg, warp_seqkv_limit, warp_id * WARP_N);
        }

        mla_softmax_rescale_o<Is_causal || Is_local, ElementAccum, K_LOOP_COUNT, K_WARP_COUNT, M_WARP_COUNT, N_WARP_COUNT, WARP_NUM, M_MMAC_COUNT>(
            s_reg, scores_max, scores_sum, acc_o, max_lds, warp_id, params.scale_softmax_log2);

        union_vec32_fp8 p_reg[M_MMAC_COUNT];
        fp8_kvcache_cvt_f32_to_fp8_gfx938<M_MMAC_COUNT, Element, ElementAccum>(p_reg, s_reg);

        const int block_table_idx_cur = n_block_loop * kBlockN / params.page_block_size;
        const int block_table_offset_cur = n_block_loop * kBlockN - block_table_idx_cur * params.page_block_size;
        const int block_table_idx_next = min(n_block_max - 1, n_block_loop + 1) * kBlockN / params.page_block_size;
        const int block_table_offset_next = min(n_block_max - 1, n_block_loop + 1) * kBlockN - block_table_idx_next * params.page_block_size;
        const int table_diff = block_table[block_table_idx_next] - block_table[block_table_idx_cur];
        const int offset_diff = block_table_offset_next - block_table_offset_cur;
        const int64_t k_addr_offset = (int64_t(table_diff) * int64_t(params.k_batch_stride) + offset_diff * int64_t(params.k_row_stride)) * sizeof(Element);

        fp8_kvcache_pv_gemm_fp8_prefetch_k_gfx938<PrefetchK, K_LOOP_COUNT, kBlockK, kBlockN, M_WARP_COUNT, K_WARP_COUNT, WARP_NUM, M_MMAC_COUNT, Element, ElementAccum>(
            v_addr, k_addr, v_lds, k_lds, p_reg, acc_o, warp_id, kcache_seqlen_stride, vcache_seqlen_stride, warp_seqkv_limit, k_addr_offset);

        *(int64_t*)&v_addr += (int64_t(table_diff) * int64_t(params.v_batch_stride) + offset_diff * int64_t(params.v_row_stride)) * sizeof(Element);
    }
    if constexpr (PrefetchK) {
        flash::wait_buffer_data_arrived<false/*sync*/>(0);
    }
    flash::wait_lds_data_arrived<true/*sync*/>(0);

    const int thread_id = threadIdx.x;
    const int lane_id = thread_id & 63;
    if constexpr (WARP_NUM > 1) {
        fp8_kvcache_acco_reduce_compact_gfx938<REUSE_KV_TIMES, K_LOOP_COUNT, K_WARP_COUNT, M_WARP_COUNT, M_MMAC_COUNT, WARP_NUM, ElementAccum>(
            acc_o, acc_o_lds, params.seqlen_q, warp_id, lane_id);
    }

    if (params.s_aux_ptr != nullptr && split_id == 0) {
        kvcache_apply_attention_sink<K_LOOP_COUNT, M_WARP_COUNT, K_WARP_COUNT, M_MMAC_COUNT, ElementAccum>(
            acc_o, scores_max, scores_sum, params.s_aux_ptr, params.s_aux_type,
            bidh, ngroups, m_block, kBlockM, lane_id, params.scale_softmax);
    }
    fp8_kvcache_epilogue_rescale_acco_gfx938<K_LOOP_COUNT, M_WARP_COUNT, K_WARP_COUNT, M_MMAC_COUNT, ElementAccum>(acc_o, scores_sum, v_descale);

    if constexpr (Is_Varlen) {
        kvcache_epilogue_store_softmax_lse<Is_Varlen, true, M_WARP_COUNT, M_MMAC_COUNT, ElementAccum>(
            scores_max, scores_sum, softmax_lse_ptr, params.scale_softmax, warp_id, thread_id, lane_id, headdim_split_id, actual_seqlen_q - m_block * kBlockM, params.total_q, params.ngroups);
        const int64_t row_offset_o = binfo.sum_s_q * ngroups * int64_t(params.o_row_stride) + bidh * ngroups * params.o_head_stride + headdim_split_id * kHeadDimVSplit + m_block * kBlockM * int64_t(params.o_row_stride);
        kvcache_varlen_epilogue_store_output_gfx938<Params, kHeadDimV, kHeadDimVSplit, Split, SplitkvAccumType, ElementAccum, kBlockM, kBlockK, WARP_NUM, K_LOOP_COUNT, M_WARP_COUNT, K_WARP_COUNT, M_MMAC_COUNT>(
            acc_o, params, row_offset_o, actual_seqlen_q - m_block * kBlockM, bidb, bidh, m_block, split_id, headdim_split_id, warp_id, lane_id);
    } else {
        kvcache_epilogue_store_max_sum<Split, true/*Is_16x32*/, M_WARP_COUNT, M_MMAC_COUNT, ElementAccum>(
            scores_max, scores_sum, scores_max_ptr, scores_sum_ptr, params.scale_softmax, warp_id, thread_id, lane_id, headdim_split_id, actual_seqlen_q - m_block * kBlockM);
        kvcache_epilogue_store_output_gfx938<Params, kHeadDimV, kHeadDimVSplit, true/*alt*/, Split, SplitkvAccumType, ElementAccum, kBlockM, kBlockK, WARP_NUM, K_LOOP_COUNT, M_WARP_COUNT, K_WARP_COUNT, M_MMAC_COUNT>(
            acc_o, params, bidb, bidh, m_block, split_id, headdim_split_id, warp_id, lane_id);
    }
}


template<typename Kernel_traits, bool Is_causal, bool Is_Varlen, bool Split, bool Is_local, int M_MMAC_COUNT, int REUSE_KV_TIMES, int HEADDIM_V_SPLIT, int Partition_Size, typename Params>
inline __device__ void compute_attn_splitkv_fp8_gfx938(const Params &params) {

#if defined(__gfx938__)
    // The block index for the head.
    const int bidh = Split ? blockIdx.z % params.h : blockIdx.y; // batch x num_head, num_head first

    // The block index for the batch.
    const int bidb = Split ? blockIdx.z / params.h : blockIdx.z;

    int warp_id_vec = threadIdx.x / 64; // warp id in a block
    int warp_id     = __builtin_amdgcn_readfirstlane(warp_id_vec);

    flash::compute_attn_1rowblock_splitkv_fp8_gfx938<Kernel_traits, Is_causal, Is_Varlen, Split, Is_local, M_MMAC_COUNT, REUSE_KV_TIMES, HEADDIM_V_SPLIT, Partition_Size * 128, Params>(params, bidb, bidh, warp_id);
#endif
}

#include "kvcache/gfx92a/fp8_kvcache_gfx92a.h"

template<typename Kernel_traits, bool Is_causal, bool Is_Varlen, bool Split, int M_MMAC_COUNT, int REUSE_KV_TIMES, int HEADDIM_V_SPLIT, int Partition_Size, typename Params>
inline __device__ void compute_attn_splitkv_fp8_gfx92a(const Params &params) {

#if defined(__gfx92a__)
    static_assert(Kernel_traits::kHeadDim == 128 && Kernel_traits::kHeadDimV == 128,
                  "gfx92a FP8 paged attention currently supports head_dim=128 only");
    static_assert((Kernel_traits::kBlockM == 32 ||
                   Kernel_traits::kBlockM == 64 ||
                   Kernel_traits::kBlockM == 128)
                  && Kernel_traits::kBlockN == 128);
    static_assert(HEADDIM_V_SPLIT == 1);
    static_assert(Is_Varlen, "gfx92a FP8 paged attention currently uses the varlen interface");
    const int m_block = blockIdx.x;
    const int bidh = Split ? blockIdx.z % params.h : blockIdx.y;
    const int bidb = Split ? blockIdx.z / params.h : blockIdx.z;
    const int warp_id = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);

    if (params.layout == 1) {
        gfx92a_fp8_pa::compute_fp8_attn_prefix_prefill_1rowblock_gfx92a<
            Kernel_traits, false, false, Is_causal, Split, false, true, true, false, 1, Params>(
                params, bidb, bidh, m_block, warp_id);
    } else {
        gfx92a_fp8_pa::compute_fp8_attn_prefix_prefill_1rowblock_gfx92a<
            Kernel_traits, false, false, Is_causal, Split, false, true, true, false, 0, Params>(
                params, bidb, bidh, m_block, warp_id);
    }
#endif
}

template<typename Kernel_traits, bool Is_causal, bool Is_Varlen, bool Split, bool Is_local, int M_MMAC_COUNT, int REUSE_KV_TIMES, int HEADDIM_V_SPLIT, int Partition_Size, typename Params>
inline __device__ void compute_attn_splitkv_fp8_gfx938_hdim192_v128(const Params &params) {

#if defined(__gfx938__)
    static_assert(Kernel_traits::kHeadDim == 192 && Kernel_traits::kHeadDimV == 128);
    static_assert(HEADDIM_V_SPLIT == 1);

    const int bidh = Split ? blockIdx.z % params.h : blockIdx.y;
    const int bidb = Split ? blockIdx.z / params.h : blockIdx.z;

    int warp_id_vec = threadIdx.x / 64;
    int warp_id     = __builtin_amdgcn_readfirstlane(warp_id_vec);

    flash::compute_attn_1rowblock_splitkv_fp8_gfx938<Kernel_traits, Is_causal, Is_Varlen, Split, Is_local, M_MMAC_COUNT, REUSE_KV_TIMES, HEADDIM_V_SPLIT, Partition_Size * 128, Params>(params, bidb, bidh, warp_id);
#endif
}
} // namespace flash
