// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include "numeric_types.h"
#include "intrinsic.h"

__forceinline__ __device__ float fwd_attention_sink_load(
    const void *s_aux_ptr,
    int s_aux_type,
    int head_idx) {
    if (s_aux_type == 1) {
        return reinterpret_cast<const float *>(s_aux_ptr)[head_idx];
    } else if (s_aux_type == 2) {
        return UpCast<half_t, float>(
            reinterpret_cast<const half_t *>(s_aux_ptr)[head_idx]);
    } else {
        return UpCast<BFloat16, float>(
            reinterpret_cast<const BFloat16 *>(s_aux_ptr)[head_idx]);
    }
}

template<int WARP_M, int kBlockK, int kHeadDimV, typename ElementAccum,
         int Mtile = (WARP_M / 32 > 0) ? (WARP_M / 32) : 1>
__forceinline__ __device__ void fwd_apply_attention_sink(
    vec4_Accum<ElementAccum> acc_o[(kHeadDimV / kBlockK) * Mtile * (kBlockK / 32)][4],
    vec2_Accum<ElementAccum> scores_max[Mtile],
    vec2_Accum<ElementAccum> scores_sum[Mtile],
    const ElementAccum scale_softmax,
    const float sink_value) {
    #pragma unroll
    for (int mi = 0; mi < Mtile; ++mi) {
        #pragma unroll
        for (int min_tile_m = 0; min_tile_m < WARP_M / 16; ++min_tile_m) {
            const ElementAccum old_scaled_max = scores_max[mi].f32[min_tile_m] * scale_softmax;
            const ElementAccum new_scaled_max = max(old_scaled_max, ElementAccum(sink_value));
            const ElementAccum old_rescale = __expf(old_scaled_max - new_scaled_max);
            scores_sum[mi].f32[min_tile_m] = scores_sum[mi].f32[min_tile_m] * old_rescale + __expf(ElementAccum(sink_value) - new_scaled_max);
            scores_max[mi].f32[min_tile_m] = new_scaled_max / scale_softmax;

            __float2 old_rescale_pair = {old_rescale, old_rescale};
            #pragma unroll
            for (int ni = 0; ni < (kBlockK / 32); ++ni) {
                #pragma unroll
                for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    const int mmac_id = min_tile_n * 2 + min_tile_m;
                    #pragma unroll
                    for (int pv_n_loop = 0; pv_n_loop < (kHeadDimV / kBlockK); ++pv_n_loop) {
                        const int pv_tile_id = pv_n_loop * Mtile * (kBlockK / 32) + ni * Mtile + mi;
                        #if defined(__gfx936__) || defined(__gfx938__)
                            #pragma unroll
                            for (int vec_id = 0; vec_id < 2; ++vec_id) {
                                acc_o[pv_tile_id][mmac_id].u64[vec_id] =
                                    __builtin_hcu_pk_mul_f32(acc_o[pv_tile_id][mmac_id].u64[vec_id], old_rescale_pair);
                            }
                        #else
                            #pragma unroll
                            for (int vec_id = 0; vec_id < 4; ++vec_id) {
                                acc_o[pv_tile_id][mmac_id].f32[vec_id] *= old_rescale;
                            }
                        #endif
                    }
                }
            }
        }
    }
}

template<int WARP_M, int kBlockK, int kHeadDimV, bool Is_dropout, typename ElementAccum,
         int Mtile = (WARP_M / 32 > 0) ? (WARP_M / 32) : 1>
__forceinline__ __device__ void fwd_epilugue_rescale_acco(
    vec4_Accum<ElementAccum> acc_o[(kHeadDimV / kBlockK) * Mtile * (kBlockK / 32)][4],
    vec2_Accum<ElementAccum> lse[Mtile],
    vec2_Accum<ElementAccum> scores_max[Mtile],
    vec2_Accum<ElementAccum> scores_sum[Mtile],
    const ElementAccum scale_softmax,
    const ElementAccum rp_dropout) {
    // Epilogue
    #pragma unroll
    for (int mi = 0; mi < Mtile; ++mi) {
        #pragma unroll
        for(int min_tile_m = 0; min_tile_m < WARP_M / 16; ++min_tile_m) {
            ElementAccum sum = scores_sum[mi].f32[min_tile_m];
            ElementAccum inv_sum = (sum == 0.f || sum != sum) ? 1.f : 1.f / sum;
            lse[mi].f32[min_tile_m] = (sum == 0.f || sum != sum) ? INFINITY : scores_max[mi].f32[min_tile_m] * scale_softmax + __logf(sum);
            ElementAccum scale = Is_dropout ? inv_sum * rp_dropout: inv_sum;
            __float2 scale_pair = {scale, scale};
            #pragma unroll
            for (int ni = 0; ni < (kBlockK / 32); ++ni) {
                #pragma unroll
                for(int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                    const int mmac_id = min_tile_n * 2 + min_tile_m;
                    #pragma unroll
                    for(int pv_n_loop = 0; pv_n_loop < (kHeadDimV / kBlockK); ++pv_n_loop) {
                        const int pv_tile_id = pv_n_loop * Mtile * (kBlockK / 32) + ni * Mtile + mi;
                        #if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx946__) || defined(__gfx92a__)
                            for(int vec_id = 0; vec_id < 2; ++vec_id) {
                                acc_o[pv_tile_id][mmac_id].u64[vec_id] = __builtin_hcu_pk_mul_f32(
                                    acc_o[pv_tile_id][mmac_id].u64[vec_id],
                                    scale_pair
                                );
                            }
                        #else
                            for(int vec_id = 0; vec_id < 4; ++vec_id) {
                                acc_o[pv_tile_id][mmac_id].f32[vec_id] *= scale;
                            }
                        #endif
                    }
                }
            }
        }
    }
}

template<int WARP_M, int kHeadDimV, typename ElementAccum>
__forceinline__ __device__ void fwd_apply_attention_sink_hdim16(
    vec4_Accum<ElementAccum> acc_o[(kHeadDimV / 16) * (WARP_M / 32)][2],
    vec2_Accum<ElementAccum> scores_max[WARP_M / 32],
    vec2_Accum<ElementAccum> scores_sum[WARP_M / 32],
    const ElementAccum scale_softmax,
    const float sink_value) {
    #pragma unroll
    for (int mi = 0; mi < (WARP_M / 32); ++mi) {
        #pragma unroll
        for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
            const ElementAccum old_scaled_max = scores_max[mi].f32[min_tile_m] * scale_softmax;
            const ElementAccum new_scaled_max = max(old_scaled_max, ElementAccum(sink_value));
            const ElementAccum old_rescale = __expf(old_scaled_max - new_scaled_max);
            scores_sum[mi].f32[min_tile_m] = scores_sum[mi].f32[min_tile_m] * old_rescale + __expf(ElementAccum(sink_value) - new_scaled_max);
            scores_max[mi].f32[min_tile_m] = new_scaled_max / scale_softmax;

            const __float2 old_rescale_pair = {old_rescale, old_rescale};
            #pragma unroll
            for (int pv_n_loop = 0; pv_n_loop < (kHeadDimV / 16); ++pv_n_loop) {
                const int pv_tile_id = pv_n_loop * (WARP_M / 32) + mi;
                #if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx946__) || defined(__gfx92a__)
                acc_o[pv_tile_id][min_tile_m].u64[0] = __builtin_hcu_pk_mul_f32(acc_o[pv_tile_id][min_tile_m].u64[0], old_rescale_pair);
                acc_o[pv_tile_id][min_tile_m].u64[1] = __builtin_hcu_pk_mul_f32(acc_o[pv_tile_id][min_tile_m].u64[1], old_rescale_pair);
                #else
                #pragma unroll
                for (int vec_id = 0; vec_id < 4; ++vec_id) {
                    acc_o[pv_tile_id][min_tile_m].f32[vec_id] *= old_rescale;
                }
                #endif
            }
        }
    }
}

template<int WARP_M, int kHeadDimV, bool Is_dropout, typename ElementAccum>
__forceinline__ __device__ void fwd_epilugue_rescale_acco_hdim16(
    vec4_Accum<ElementAccum> acc_o[(kHeadDimV / 16) * (WARP_M / 32)][2],
    vec2_Accum<ElementAccum> lse[WARP_M / 32],
    vec2_Accum<ElementAccum> scores_max[WARP_M / 32],
    vec2_Accum<ElementAccum> scores_sum[WARP_M / 32],
    const ElementAccum scale_softmax,
    const ElementAccum rp_dropout) {
    #pragma unroll
    for (int mi = 0; mi < (WARP_M / 32); ++mi) {
        #pragma unroll
        for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
            const ElementAccum sum = scores_sum[mi].f32[min_tile_m];
            const ElementAccum inv_sum = (sum == 0.f || sum != sum) ? 1.f : 1.f / sum;
            lse[mi].f32[min_tile_m] = (sum == 0.f || sum != sum) ? INFINITY : scores_max[mi].f32[min_tile_m] * scale_softmax + __logf(sum);
            const ElementAccum scale = Is_dropout ? inv_sum * rp_dropout : inv_sum;
            const __float2 scale_pair = {scale, scale};

            #pragma unroll
            for (int pv_n_loop = 0; pv_n_loop < (kHeadDimV / 16); ++pv_n_loop) {
                const int pv_tile_id = pv_n_loop * (WARP_M / 32) + mi;
                #if defined(__gfx936__) || defined(__gfx938__) || defined(__gfx946__) || defined(__gfx92a__)
                acc_o[pv_tile_id][min_tile_m].u64[0] = __builtin_hcu_pk_mul_f32(acc_o[pv_tile_id][min_tile_m].u64[0], scale_pair);
                acc_o[pv_tile_id][min_tile_m].u64[1] = __builtin_hcu_pk_mul_f32(acc_o[pv_tile_id][min_tile_m].u64[1], scale_pair);
                #else
                #pragma unroll
                for (int vec_id = 0; vec_id < 4; ++vec_id) {
                    acc_o[pv_tile_id][min_tile_m].f32[vec_id] *= scale;
                }
                #endif
            }
        }
    }
}



// Empty K has no matrix tiles to consume, but still owns valid O/LSE rows.
// The caller supplies the normal output offsets, including any split-D slice.
template<int kBlockM, int kHeadDimV, typename Element, typename ElementAccum>
__forceinline__ __device__ void fwd_epilogue_store_empty_k(
        Element *o_ptr, ElementAccum *lse_ptr, int row_stride,
        int seqlen_q_limit, int head_dim_limit, ElementAccum empty_lse) {
    const int row_count = seqlen_q_limit < kBlockM ? seqlen_q_limit : kBlockM;
    for (int idx = threadIdx.x; idx < row_count * kHeadDimV; idx += blockDim.x) {
        const int row = idx / kHeadDimV;
        const int col = idx % kHeadDimV;
        if (col < head_dim_limit) {
            o_ptr[int64_t(row) * row_stride + col] = DownCast<float, Element, true>(0.0f);
        }
    }
    if (lse_ptr != nullptr) {
        for (int row = threadIdx.x; row < row_count; row += blockDim.x) {
            lse_ptr[row] = empty_lse;
        }
    }
}

template<int WARP_M, bool Is_even_MN, bool SplitD, bool Is_Interleaved, typename ElementAccum,
         int Mtile = (WARP_M / 32 > 0) ? (WARP_M / 32) : 1>
__forceinline__ __device__ void fwd_epilogue_store_lse(
    vec2_Accum<ElementAccum> lse[Mtile],
    void *softmax_lse_ptr,
    int row_offset_lse,
    int warp_id,
    int lane_id,
    int headdim_split_id,
    int seqlen_q_limit) {

    ElementAccum * gLSE = reinterpret_cast<ElementAccum*>(softmax_lse_ptr) + row_offset_lse;
    #if (DEBUG_LEVEL >= 1)
        ElementAccum * scores_sum_ptr = reinterpret_cast<ElementAccum*>(scores_sum_ptr) + row_offset_lse;
        ElementAccum * scores_max_ptr = reinterpret_cast<ElementAccum*>(scores_max_ptr) + row_offset_lse;
    #endif
    const bool write_lse = SplitD > 1 ? (lane_id >> 4) == 0 and headdim_split_id == 0: (lane_id >> 4) == 0;
    if (write_lse) {
        #pragma unroll
        for (int mi = 0; mi < Mtile; ++mi) {
            #pragma unroll
            for(int min_tile_m = 0; min_tile_m < WARP_M / 16; ++min_tile_m) {
                const int row = Is_Interleaved
                    ? warp_id * WARP_M + mi * 32 + (lane_id & 15) + min_tile_m * 16
                    : warp_id * WARP_M + mi * 32 + (lane_id & 15) * 2 + min_tile_m;
                if constexpr (Is_even_MN) {
                    gLSE[row] = lse[mi].f32[min_tile_m];
                    #if (DEBUG_LEVEL >= 1)
                        scores_sum_ptr[row] = scores_sum[mi].f32[min_tile_m];
                        scores_max_ptr[row] = scores_max[mi].f32[min_tile_m];
                    #endif
                } else {
                    if (row < seqlen_q_limit) {
                        gLSE[row] = lse[mi].f32[min_tile_m];
                        #if (DEBUG_LEVEL >= 1)
                            scores_sum_ptr[row] = scores_sum[mi].f32[min_tile_m];
                            scores_max_ptr[row] = scores_max[mi].f32[min_tile_m];
                        #endif
                    }
                }
            }
        }
    }
}



template<int kHeadDimV, int kBlockM, int kBlockK, int WARP_M, bool Is_even_MN, bool Is_Interleaved, bool TcpSwizzle, typename Element, typename ElementAccum>
__forceinline__ __device__ void fwd_epilogue_store_output(
        Element *o_ptr,
        vec4_Accum<ElementAccum> acc_o[(kHeadDimV / kBlockK) * (WARP_M / 32) * (kBlockK / 32)][4],
        int m_block,
        int warp_id,
        int lane_id,
        int seqlen_o_stride,
        int seqlen_q_limit) {

    int pv_lane_seq_idx      = lane_id & 15;
    int pv_lane_head_dim_idx = lane_id >> 4;

    #if defined(__gfx938__) || defined(__gfx946__)
        constexpr bool Is_Interleaved_ = Is_Interleaved and kHeadDimV == 128;
    #else
        constexpr bool Is_Interleaved_ = Is_Interleaved;
    #endif

    // gfx938/946: hdim>=128 generic epilogue and non-even hdim<128 direct stores
    // have an incorrect lane-to-output mapping. Fall back to LDS interleave store.
    if constexpr (kHeadDimV >= 128 || (not Is_even_MN && kHeadDimV < 128)) {
    #if defined(__gfx938__) || defined(__gfx946__)
        #pragma unroll
        for(int k_loop = 0; k_loop < (kHeadDimV / kBlockK); ++k_loop) {
            #pragma unroll
            for(int warp_m_idx = 0; warp_m_idx < (WARP_M / 32); ++warp_m_idx) {
                #pragma unroll
                for(int k_tile_idx = 0; k_tile_idx < (kBlockK / 32); ++k_tile_idx) {
                    #pragma unroll 2
                    for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                        int tile32x32_id = k_loop * (WARP_M / 32) * (kBlockK / 32) + warp_m_idx * (kBlockK / 32) + k_tile_idx;
                        int s_offset = k_loop * kBlockK;
                        int seqlen_q_offset = (warp_id * WARP_M + warp_m_idx * 32 + pv_lane_seq_idx * 2 + min_tile_m);
                        int v_offset = seqlen_q_offset * seqlen_o_stride + pv_lane_head_dim_idx * 8;
                        union_vec4_f16x2<Element> v_data;
                        #pragma unroll
                        for(int vec_index = 0; vec_index < 4; ++vec_index) {
                            constexpr bool is_bf16 = std::is_same<Element, bhalf_t>::value;
                            v_data.f16x2[vec_index][0] = DownCast<ElementAccum, Element, is_bf16>(acc_o[tile32x32_id][min_tile_m + 0 * 2].f32[vec_index]);
                            v_data.f16x2[vec_index][1] = DownCast<ElementAccum, Element, is_bf16>(acc_o[tile32x32_id][min_tile_m + 1 * 2].f32[vec_index]);
                        }
                        auto lds = (__attribute__((address_space(3))) float*)(0);
                        int lds_write_offset = (warp_id * 512 + pv_lane_seq_idx * 16 + pv_lane_head_dim_idx * 4 + pv_lane_seq_idx * 4) * 4;
                        __builtin_amdgcn_sched_barrier(0);
                        inlineasm_ds_write_b128(lds_write_offset, v_data.f32);
                        flash::wait_lds_data_arrived<false>(0);
                        #pragma unroll
                        for(int vec_index = 0; vec_index < 2; ++vec_index) {
                            int lds_load_offset = (warp_id * 512 + pv_lane_seq_idx * 16 + vec_index * 8 + pv_lane_head_dim_idx + pv_lane_seq_idx * 4) * 4;
                            asm volatile("ds_read2_b32 %0, %1 offset0:0 offset1:%2\n":: "v"(v_data.data[vec_index]), "v"(lds_load_offset), "B"(4));
                        }
                        flash::wait_lds_data_arrived<false>(0);
                        if(m_block * kBlockM + seqlen_q_offset < seqlen_q_limit) {
                            *(vec4_fp32*)(o_ptr + v_offset + s_offset + k_tile_idx * 32) = v_data.f32;
                        }
                    }
                }
            }
        }
        return;
    #endif
    }

    if constexpr (Is_Interleaved_) {
    #if defined(__gfx938__) || defined(__gfx946__)
        #pragma unroll
        for (int k_loop = 0; k_loop < (kHeadDimV / kBlockK); ++k_loop) {
            #pragma unroll
            for (int warp_m_idx = 0; warp_m_idx < (WARP_M / 32); ++warp_m_idx) {
                #pragma unroll
                for (int k_tile_idx = 0; k_tile_idx < (kBlockK / 32); ++k_tile_idx) {
                    #pragma unroll 2
                    for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                        #pragma unroll 2
                        for (int min_tile_n = 0; min_tile_n < 2; ++min_tile_n) {
                            const int pv_tile_id = k_loop * (WARP_M / 32) * (kBlockK / 32) + warp_m_idx * (kBlockK / 32) + k_tile_idx;
                            const int mmac_id    = min_tile_m + min_tile_n * 2;
                            int seqlen_q_offset  = warp_id * WARP_M + warp_m_idx * 32 + min_tile_m * 16 + pv_lane_seq_idx;
                            // prepare for store
                            int s_offset = k_tile_idx * 32 + min_tile_n * 16;
                            int v_offset = seqlen_q_offset * seqlen_o_stride + k_loop * kBlockK + pv_lane_head_dim_idx * 4;
                            union_vec2_f16x2<Element> v_data;
                            #pragma unroll
                            for (int vec_index = 0; vec_index < 2; ++vec_index) {
                                // convert float -> bf16/fp16
                                v_data.f16x2[vec_index] = DownCastPair<ElementAccum, Element>(acc_o[pv_tile_id][mmac_id].f32x2[vec_index]);
                            }
                            if constexpr (not Is_even_MN) {
                                if (m_block * kBlockM + seqlen_q_offset < seqlen_q_limit) {
                                    *(union_vec2_f16x2<Element>*)(o_ptr + v_offset + s_offset) = v_data;
                                }
                            } else {
                                *(union_vec2_f16x2<Element>*)(o_ptr + v_offset + s_offset) = v_data;
                            }
                        }
                    }
                }
            }
        } // brace, to control vgpr usage
    #else
        // simulate mmac-4interleave via lds
        // todo: lds bank conflicts, vgpr spills
        #pragma unroll
        for(int k_loop = 0; k_loop < (kHeadDimV / kBlockK); ++k_loop) {
            #pragma unroll
            for(int warp_m_idx = 0; warp_m_idx < (WARP_M / 32); ++warp_m_idx) {
                #pragma unroll
                for(int k_tile_idx = 0; k_tile_idx < (kBlockK / 32); ++k_tile_idx) {
                    #pragma unroll 2
                    for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                        int tile32x32_id = k_loop * (WARP_M / 32) * (kBlockK / 32) + warp_m_idx * (kBlockK / 32) + k_tile_idx;
                        int s_offset = k_loop * kBlockK;
                        int seqlen_q_offset = (warp_id * WARP_M + warp_m_idx * 32 + pv_lane_seq_idx * 2 + min_tile_m);
                        int v_offset = seqlen_q_offset * seqlen_o_stride + pv_lane_head_dim_idx * 8;
                        // prepare vgprs
                        union_vec4_f16x2<Element> v_data;
                        #pragma unroll
                        for(int vec_index = 0; vec_index < 4; ++vec_index) {
                            // convert float -> bf16/fp16
                            constexpr bool is_bf16 = std::is_same<Element, bhalf_t>::value;
                            v_data.f16x2[vec_index][0] = DownCast<ElementAccum, Element, is_bf16>(acc_o[tile32x32_id][min_tile_m + 0 * 2].f32[vec_index]);
                            v_data.f16x2[vec_index][1] = DownCast<ElementAccum, Element, is_bf16>(acc_o[tile32x32_id][min_tile_m + 1 * 2].f32[vec_index]);
                        }

                        // try interleave
                        auto lds = (__attribute__((address_space(3))) float*)(0);
                        int lds_write_offset = (warp_id * 512 + pv_lane_seq_idx * 16 + pv_lane_head_dim_idx * 4 + pv_lane_seq_idx * 4) * 4;
                        __builtin_amdgcn_sched_barrier(0);
                        inlineasm_ds_write_b128(lds_write_offset, v_data.f32);
                        flash::wait_lds_data_arrived<false>(0);
                        #pragma unroll
                        for(int vec_index = 0; vec_index < 2; ++vec_index) {
                            int lds_load_offset = (warp_id * 512 + pv_lane_seq_idx * 16 + vec_index * 8 + pv_lane_head_dim_idx + pv_lane_seq_idx * 4) * 4;
                            asm volatile("ds_read2_b32 %0, %1 offset0:0 offset1:%2\n":: "v"(v_data.data[vec_index]), "v"(lds_load_offset), "B"(4));
                        }
                        flash::wait_lds_data_arrived<false>(0);

                        // write to global memory
                        if constexpr (Is_even_MN) {
                            *(vec4_fp32*)(o_ptr + v_offset + s_offset + k_tile_idx * 32) = v_data.f32;
                        } else {
                            if(m_block * kBlockM + seqlen_q_offset < seqlen_q_limit) {
                                *(vec4_fp32*)(o_ptr + v_offset + s_offset + k_tile_idx * 32) = v_data.f32;
                            }
                        }
                    }
                }
            }
        }
    #endif
    } else {
        auto o_resource = prepare_for_buffer_load<kHeadDimV, Element, TcpSwizzle>(o_ptr);
        #pragma unroll
        for(int k_loop = 0; k_loop < (kHeadDimV / kBlockK); ++k_loop) {
            #pragma unroll
            for(int warp_m_idx = 0; warp_m_idx < (WARP_M / 32); ++warp_m_idx) {
                #pragma unroll
                for(int k_tile_idx = 0; k_tile_idx < (kBlockK / 32); ++k_tile_idx) {
                    #pragma unroll 2
                    for(int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                        #pragma unroll
                        for(int vec_index = 0; vec_index < 4; ++vec_index) {
                            int tile32x32_id = k_loop * (WARP_M / 32) * (kBlockK / 32) + warp_m_idx * (kBlockK / 32) + k_tile_idx;
                            int s_offset = k_loop * kBlockK;
                            int s_offset_constexpr = k_tile_idx * 32 + vec_index * 8; /*overflow for s_offset_constexpr*/
                            int seqlen_q_offset = (warp_id * WARP_M + warp_m_idx * 32 + pv_lane_seq_idx * 2 + min_tile_m);
                            int v_offset = seqlen_q_offset * seqlen_o_stride + pv_lane_head_dim_idx * 2;
                            vec2_Element<Element> v_data;
                            // convert float -> bf16/fp16
                            if constexpr (std::is_same<Element, bhalf_t>::value) {
                            #if 1
                                v_data[0] = DownCast<ElementAccum, Element, true>(acc_o[tile32x32_id][min_tile_m + 0 * 2].f32[vec_index]);
                                v_data[1] = DownCast<ElementAccum, Element, true>(acc_o[tile32x32_id][min_tile_m + 1 * 2].f32[vec_index]);
                            #else
                                v_data[0] = inlineasm_float2bfloat16_ushort_nonan(acc_o[tile32x32_id][min_tile_m + 0 * 2].f32[vec_index]);
                                v_data[1] = inlineasm_float2bfloat16_ushort_nonan(acc_o[tile32x32_id][min_tile_m + 1 * 2].f32[vec_index]);
                            #endif
                            }
                            else if constexpr (std::is_same<Element, half_t>::value) {
                            #ifdef USE_CVT_PKRTZ_FP16_FP32
                                    *(vec2_Element<Element>*)&v_data = DownCastPair<ElementAccum, Element>(
                                    acc_o[tile32x32_id][min_tile_m + 0 * 2].f32[vec_index],
                                    acc_o[tile32x32_id][min_tile_m + 1 * 2].f32[vec_index]
                                );
                            #else
                                v_data[0] = DownCast<ElementAccum, Element>(acc_o[tile32x32_id][min_tile_m + 0 * 2].f32[vec_index]);
                                v_data[1] = DownCast<ElementAccum, Element>(acc_o[tile32x32_id][min_tile_m + 1 * 2].f32[vec_index]);
                            #endif
                            }
                            // write to global memory
                            if constexpr (Is_even_MN) {
                                inline_buffer_store_dword<vec2_Element<Element>, 1>(v_data, v_offset, o_resource, s_offset, /* immediate integer */s_offset_constexpr);
                            } else {
                                if(m_block * kBlockM + seqlen_q_offset < seqlen_q_limit) {
                                    *(vec2_Element<Element>*)(o_ptr + v_offset + s_offset + s_offset_constexpr) = v_data;
                                }
                            }
                        }
                    }
                }
            }
        } // brace, to control vgpr usage
        if constexpr (Is_even_MN) {
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0)");
            __builtin_amdgcn_sched_barrier(0);
        }
    }

}

// gfx936 matrix-load V path with an LDS epilogue repack.
template<int kHeadDimV, int kBlockM, int kBlockK, int WARP_M, bool Is_even_MN, bool Is_Interleaved, bool TcpSwizzle, typename Element, typename ElementAccum,
         int Mtile = (WARP_M / 32 > 0) ? (WARP_M / 32) : 1,
         int PhysicalHeadDimV=kHeadDimV>
__forceinline__ __device__ void fwd_epilogue_store_output_gfx936_mshape_lds(
        Element *o_ptr,
        vec4_Accum<ElementAccum> acc_o[(kHeadDimV / kBlockK) * Mtile * (kBlockK / 32)][4],
        int m_block,
        int warp_id,
        int lane_id,
        int seqlen_o_stride,
        int seqlen_q_limit,
        Element *scratch_lds) {

    static_assert(Is_Interleaved, "gfx936 fast output store requires interleaved MMAC");
    static_assert(PhysicalHeadDimV <= kHeadDimV && PhysicalHeadDimV % 8 == 0);

    const int pv_lane_seq_idx      = lane_id & 15;
    const int pv_lane_head_pair    = lane_id >> 4;
    const auto o_resource = prepare_for_buffer_load<kHeadDimV, Element, TcpSwizzle>(o_ptr);

    // Each wave owns two 16x32 half tiles (1KB each) for double buffering.
    constexpr int kTileElements = 16 * 32;
    Element* wave_scratch = scratch_lds + warp_id * (2 * kTileElements);

    #pragma unroll
    for (int k_loop = 0; k_loop < (kHeadDimV / kBlockK); ++k_loop) {
        #pragma unroll
        for (int warp_m_idx = 0; warp_m_idx < Mtile; ++warp_m_idx) {
            #pragma unroll
            for (int min_tile_m = 0; min_tile_m < WARP_M / 16; ++min_tile_m) {
                const int tile_id = k_loop * (WARP_M / 16) + min_tile_m;
                const int buf = tile_id & 1;
                Element* tile_lds = wave_scratch + buf * kTileElements;
                const int row_in_half = pv_lane_seq_idx;
                const int pv_tile_id = k_loop * Mtile * (kBlockK / 32) + warp_m_idx * (kBlockK / 32);

                // LDS dword = row * 16 + hp * 4 + ei; each lane writes four contiguous dwords.
                union_vec4_f16x2<Element> v_data;
                #pragma unroll
                for (int ei = 0; ei < 4; ++ei) {
                    v_data.f16x2[ei] = DownCastPairNoPack<ElementAccum, Element>(
                        acc_o[pv_tile_id][min_tile_m + 0 * 2].f32[ei],
                        acc_o[pv_tile_id][min_tile_m + 1 * 2].f32[ei]);
                }
                const int write_dword = row_in_half * 16 + pv_lane_head_pair * 4;
                {
                    vec4_uint vbits = *reinterpret_cast<vec4_uint*>(&v_data);
                    inlineasm_ds_write_b128(
                        (int)(reinterpret_cast<size_t>(tile_lds + write_dword * 2)), vbits);
                }

                flash::wait_lds_data_arrived<false>(0);

                // Two ds_read2_b32 (offset1=4 dwords) return hp0..hp3 in head order.
                const int read_row = lane_id >> 2;
                const int read_head = (lane_id & 3) * 8;
                const int read_dword = read_row * 16 + (lane_id & 3);
                vec2_uint lo_reg, hi_reg;
                inline_ds_read2_b32_no_wait_bytes(
                    (int)(reinterpret_cast<size_t>(tile_lds + read_dword * 2)), lo_reg, 4);
                inline_ds_read2_b32_no_wait_bytes(
                    (int)(reinterpret_cast<size_t>(tile_lds + (read_dword + 8) * 2)), hi_reg, 4);
                vec4_uint out_reg;
                out_reg[0] = lo_reg[0]; out_reg[1] = lo_reg[1];
                out_reg[2] = hi_reg[0]; out_reg[3] = hi_reg[1];

                flash::wait_lds_data_arrived<false>(0);

                const int global_row = warp_id * WARP_M + warp_m_idx * 32 + min_tile_m * 16 + read_row;
                const int global_col = k_loop * 32 + read_head;
                if constexpr (PhysicalHeadDimV < kHeadDimV) {
                    if (global_col >= PhysicalHeadDimV) continue;
                }
                if constexpr (not Is_even_MN) {
                    if (m_block * kBlockM + global_row >= seqlen_q_limit) {
                        continue;
                    }
                }
                const int v_offset = global_row * seqlen_o_stride + global_col;
                inline_buffer_store_dwordx4<vec4_uint, 1>(out_reg, v_offset, o_resource, 0, 0);
            }
        }
    }

    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)" : : : "memory");
    __builtin_amdgcn_sched_barrier(0);
}

// gfx936 matrix-load V path: lane owns 2 adjacent head dims per pair.
template<int kHeadDimV, int kBlockM, int kBlockK, int WARP_M, bool Is_even_MN, bool Is_Interleaved, bool TcpSwizzle, typename Element, typename ElementAccum>
__forceinline__ __device__ void fwd_epilogue_store_output_gfx936_mshape(
        Element *o_ptr,
        vec4_Accum<ElementAccum> acc_o[(kHeadDimV / kBlockK) * (WARP_M / 32) * (kBlockK / 32)][4],
        int m_block,
        int warp_id,
        int lane_id,
        int seqlen_o_stride,
        int seqlen_q_limit) {

    static_assert(Is_Interleaved, "gfx936 fast output store requires interleaved MMAC");

    const int pv_lane_seq_idx      = lane_id & 15;
    const int pv_lane_head_pair    = lane_id >> 4;
    const auto o_resource = prepare_for_buffer_load<kHeadDimV, Element, TcpSwizzle>(o_ptr);

    #pragma unroll
    for (int k_loop = 0; k_loop < (kHeadDimV / kBlockK); ++k_loop) {
        #pragma unroll
        for (int warp_m_idx = 0; warp_m_idx < (WARP_M / 32); ++warp_m_idx) {
            #pragma unroll
            for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                const int seqlen_q_offset = warp_id * WARP_M + warp_m_idx * 32 + min_tile_m * 16 + pv_lane_seq_idx;
                const int pv_tile_id = k_loop * (WARP_M / 32) * (kBlockK / 32) + warp_m_idx * (kBlockK / 32);

                if constexpr (not Is_even_MN) {
                    if (m_block * kBlockM + seqlen_q_offset >= seqlen_q_limit) {
                        continue;
                    }
                }

                #pragma unroll
                for (int ei = 0; ei < 4; ++ei) {
                    union_vec2_f16x2<Element> v_data;
                    v_data.f16x2[0] = DownCastPairNoPack<ElementAccum, Element>(
                        acc_o[pv_tile_id][min_tile_m + 0 * 2].f32[ei],
                        acc_o[pv_tile_id][min_tile_m + 1 * 2].f32[ei]);
                    const int v_offset =
                        seqlen_q_offset * seqlen_o_stride +
                        k_loop * 32 + pv_lane_head_pair * 2 + ei * 8;
                    inline_buffer_store_dword<uint32_t, 1>(
                        *reinterpret_cast<uint32_t*>(&v_data.f16x2[0]), v_offset, o_resource, 0, 0);
                }
            }
        }
    }
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)" : : : "memory");
    __builtin_amdgcn_sched_barrier(0);
}

// Direct store for the gfx936 literal fragment layout (TailTile16=2).
template<int kHeadDimV, int kBlockM, int kBlockK, int WARP_M, bool Is_even_MN, bool Is_Interleaved, bool TcpSwizzle, typename Element, typename ElementAccum>
__forceinline__ __device__ void fwd_epilogue_store_output_gfx936(
        Element *o_ptr,
        vec4_Accum<ElementAccum> acc_o[(kHeadDimV / kBlockK) * (WARP_M / 32) * (kBlockK / 32)][4],
        int m_block,
        int warp_id,
        int lane_id,
        int seqlen_o_stride,
        int seqlen_q_limit) {

    static_assert(Is_Interleaved, "gfx936 fast output store requires interleaved MMAC");

    const int pv_lane_seq_idx      = lane_id & 15;
    const int pv_lane_head_dim_idx = lane_id >> 4;

    #pragma unroll
    for (int k_loop = 0; k_loop < (kHeadDimV / kBlockK); ++k_loop) {
        #pragma unroll
        for (int warp_m_idx = 0; warp_m_idx < (WARP_M / 32); ++warp_m_idx) {
            #pragma unroll
            for (int k_tile_idx = 0; k_tile_idx < (kBlockK / 32); ++k_tile_idx) {
                #pragma unroll 2
                for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                    const int seqlen_q_offset = warp_id * WARP_M + warp_m_idx * 32 + min_tile_m * 16 + pv_lane_seq_idx;
                    const int pv_tile_id = k_loop * (WARP_M / 32) * (kBlockK / 32) + warp_m_idx * (kBlockK / 32) + k_tile_idx;

                    union_vec4_f16x2<Element> v_data;
                    v_data.f16x2[0] = DownCastPairNoPack<ElementAccum, Element>(
                        acc_o[pv_tile_id][min_tile_m + 0 * 2].f32[0],
                        acc_o[pv_tile_id][min_tile_m + 1 * 2].f32[0]);
                    v_data.f16x2[1] = DownCastPairNoPack<ElementAccum, Element>(
                        acc_o[pv_tile_id][min_tile_m + 0 * 2].f32[1],
                        acc_o[pv_tile_id][min_tile_m + 1 * 2].f32[1]);
                    v_data.f16x2[2] = DownCastPairNoPack<ElementAccum, Element>(
                        acc_o[pv_tile_id][min_tile_m + 0 * 2].f32[2],
                        acc_o[pv_tile_id][min_tile_m + 1 * 2].f32[2]);
                    v_data.f16x2[3] = DownCastPairNoPack<ElementAccum, Element>(
                        acc_o[pv_tile_id][min_tile_m + 0 * 2].f32[3],
                        acc_o[pv_tile_id][min_tile_m + 1 * 2].f32[3]);

                    const int s_offset = k_tile_idx * 32;
                    const int v_offset = seqlen_q_offset * seqlen_o_stride + k_loop * kBlockK + pv_lane_head_dim_idx * 8;

                    if constexpr (not Is_even_MN) {
                        if (m_block * kBlockM + seqlen_q_offset < seqlen_q_limit) {
                            *(vec4_fp32*)(o_ptr + v_offset + s_offset) = v_data.f32;
                        }
                    } else {
                        *(vec4_fp32*)(o_ptr + v_offset + s_offset) = v_data.f32;
                    }
                }
            }
        }
    }
    __builtin_amdgcn_sched_barrier(0);
}

namespace flash {
template<int kHeadDimV, typename ElementAccum>
__forceinline__ __device__ void prefix_prefill_hdim512_16x64_apply_attention_sink(
        vec4_Accum<ElementAccum> acc_o[kHeadDimV / 16],
        ElementAccum &scores_max,
        ElementAccum &scores_sum,
        const ElementAccum scale_softmax,
        const float sink_value) {
    const ElementAccum old_scaled_max = scores_max * scale_softmax;
    const ElementAccum new_scaled_max = max(old_scaled_max, ElementAccum(sink_value));
    const ElementAccum old_rescale = __expf(old_scaled_max - new_scaled_max);
    scores_sum = scores_sum * old_rescale + __expf(ElementAccum(sink_value) - new_scaled_max);
    scores_max = new_scaled_max / scale_softmax;

    __float2 old_rescale_pair = {old_rescale, old_rescale};
    #pragma unroll
    for (int i = 0; i < kHeadDimV / 16; ++i) {
        acc_o[i].u64[0] = __builtin_hcu_pk_mul_f32(acc_o[i].u64[0], old_rescale_pair);
        acc_o[i].u64[1] = __builtin_hcu_pk_mul_f32(acc_o[i].u64[1], old_rescale_pair);
    }
}

template<int kHeadDimV, typename ElementAccum>
__forceinline__ __device__ ElementAccum prefix_prefill_hdim512_16x64_rescale_acc_o(
        vec4_Accum<ElementAccum> acc_o[kHeadDimV / 16],
        const ElementAccum scores_max,
        const ElementAccum scores_sum,
        const ElementAccum scale_softmax) {
    const ElementAccum inv_sum = (scores_sum == 0.f || scores_sum != scores_sum) ? 1.f : 1.f / scores_sum;
    __float2 inv_sum_pair = {inv_sum, inv_sum};
    #pragma unroll
    for (int i = 0; i < kHeadDimV / 16; ++i) {
        acc_o[i].u64[0] = __builtin_hcu_pk_mul_f32(acc_o[i].u64[0], inv_sum_pair);
        acc_o[i].u64[1] = __builtin_hcu_pk_mul_f32(acc_o[i].u64[1], inv_sum_pair);
    }
    return (scores_sum == 0.f || scores_sum != scores_sum) ? INFINITY : scores_max * scale_softmax + __logf(scores_sum);
}

template<int WARP_M, typename ElementAccum>
__forceinline__ __device__ void prefix_prefill_hdim512_16x64_store_lse(
        ElementAccum lse,
        void* softmax_lse_ptr,
        const int64_t row_offset_lse,
        const int warp_id,
        const int lane_id,
        const int seqlen_q_limit) {
    static_assert(WARP_M == 16);
    if (softmax_lse_ptr != nullptr && (lane_id >> 4) == 0) {
        const int row = warp_id * WARP_M + (lane_id & 15);
        if (row < seqlen_q_limit) {
            reinterpret_cast<ElementAccum*>(softmax_lse_ptr)[row_offset_lse + row] = lse;
        }
    }
}

template<int kHeadDimV, int WARP_M, typename Element, typename ElementAccum>
__forceinline__ __device__ void prefix_prefill_hdim512_16x64_store_output(
        vec4_Accum<ElementAccum> acc_o[kHeadDimV / 16],
        Element* o_ptr,
        const int warp_id,
        const int lane_id,
        const int o_row_stride,
        const int seqlen_q_limit) {
    static_assert(kHeadDimV == 512);
    static_assert(WARP_M == 16);
    const int row = warp_id * WARP_M + (lane_id & 15);
    if (row < seqlen_q_limit) {
        #pragma unroll
        for (int d_loop = 0; d_loop < kHeadDimV / 32; ++d_loop) {
            #pragma unroll
            for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                vec2_Element<Element> data = DownCastPairNoPack<ElementAccum, Element>(
                    acc_o[d_loop * 2 + 0].f32[vec_idx],
                    acc_o[d_loop * 2 + 1].f32[vec_idx]);
                const int col = d_loop * 32 + vec_idx * 8 + (lane_id >> 4) * 2;
                *reinterpret_cast<vec2_Element<Element>*>(o_ptr + row * int64_t(o_row_stride) + col) = data;
            }
        }
    }
}

} // namespace flash
template<int WARP_M, bool Is_even_MN, bool SplitD, bool Is_Interleaved, typename ElementAccum>
__forceinline__ __device__ void fwd_epilogue_store_lse_hdim16(
        vec2_Accum<ElementAccum> lse[WARP_M / 32],
        void *softmax_lse_ptr,
        int row_offset_lse,
        int warp_id,
        int lane_id,
        int headdim_split_id,
        int seqlen_q_limit) {
    ElementAccum *gLSE = reinterpret_cast<ElementAccum *>(softmax_lse_ptr) + row_offset_lse;
    const bool write_lse = SplitD > 1
        ? (lane_id >> 4) == 0 and headdim_split_id == 0
        : (lane_id >> 4) == 0;
    if (!write_lse) {
        return;
    }

    #pragma unroll
    for (int mi = 0; mi < (WARP_M / 32); ++mi) {
        #pragma unroll
        for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
            const int row = Is_Interleaved ? warp_id * WARP_M + mi * 32 + (lane_id & 15) + min_tile_m * 16 : warp_id * WARP_M + mi * 32 + (lane_id & 15) * 2 + min_tile_m;
            if constexpr (Is_even_MN) {
                gLSE[row] = lse[mi].f32[min_tile_m];
            } else if (row < seqlen_q_limit) {
                gLSE[row] = lse[mi].f32[min_tile_m];
            }
        }
    }
}

// PV applies the V head-dimension shuffle, so each lane owns four contiguous
// output dimensions and can issue one contiguous 64-bit store per row.
template<int kHeadDimV, int kBlockM, int kBlockK, int WARP_M,
         bool Is_even_MN, bool Is_Interleaved, bool TcpSwizzle,
         typename Element, typename ElementAccum>
__forceinline__ __device__ void fwd_epilogue_store_output_hdim16(
        Element *o_ptr,
        vec4_Accum<ElementAccum> acc_o[(kHeadDimV / 16) * (WARP_M / 32)][2],
        int m_block,
        int warp_id,
        int lane_id,
        int seqlen_o_stride,
        int seqlen_q_limit) {
    static_assert(kHeadDimV == 16);
    static_assert(kBlockK == 16);
    static_assert(Is_Interleaved);

    const int lane_row = lane_id & 15;
    const int lane_head_dim = (lane_id >> 4) * 4;
    const auto o_resource = prepare_for_buffer_load<kHeadDimV, Element, TcpSwizzle>(o_ptr);
    #pragma unroll
    for (int pv_n_loop = 0; pv_n_loop < (kHeadDimV / 16); ++pv_n_loop) {
        #pragma unroll
        for (int warp_m_idx = 0; warp_m_idx < (WARP_M / 32); ++warp_m_idx) {
            #pragma unroll
            for (int min_tile_m = 0; min_tile_m < 2; ++min_tile_m) {
                const int row_in_block = warp_id * WARP_M + warp_m_idx * 32 + lane_row + min_tile_m * 16;
                const bool row_valid =
                    Is_even_MN
                    || (m_block * kBlockM + row_in_block < seqlen_q_limit);
                if (row_valid) {
                    const int pv_tile_id = pv_n_loop * (WARP_M / 32) + warp_m_idx;
                    union_vec2_f16x2<Element> v_data;
                    v_data.f16x2[0] = DownCastPair<ElementAccum, Element>(acc_o[pv_tile_id][min_tile_m].f32x2[0]);
                    v_data.f16x2[1] = DownCastPair<ElementAccum, Element>(acc_o[pv_tile_id][min_tile_m].f32x2[1]);

                    const int v_offset = row_in_block * seqlen_o_stride + pv_n_loop * 16 + lane_head_dim;
                    inline_buffer_store_dwordx2<vec4_Element<Element>, 1>(v_data.f16x4, v_offset, o_resource, 0, 0);
                }
            }
        }
    }
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)" : : : "memory");
    __builtin_amdgcn_sched_barrier(0);
}
