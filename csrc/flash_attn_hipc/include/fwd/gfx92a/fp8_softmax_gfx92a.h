// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "philox.cuh"
#include "../utils.h"

using namespace flash;

template<int kBlockN, int WARP_M, int WARP_N, typename ElementAccum>
__forceinline__ __device__ void fp8_apply_mask(
    vec4_Accum<ElementAccum> s_reg[kBlockN / WARP_N][WARP_M / 16][WARP_N / 16],
    int max_seq_kv_offset,
    int wave_col_offset,
    int lane_id
) {
    __builtin_amdgcn_sched_barrier(0);
#if defined(__gfx92a__)
    const int col_id = lane_id >> 4;
    #pragma unroll
    for (int k_loop = 0; k_loop < kBlockN / WARP_N; ++k_loop) {
        #pragma unroll
        for (int n_idx = 0; n_idx < WARP_N / 16; ++n_idx) {
            const int k_offset = (k_loop * (WARP_N / 16) + n_idx) * 16;
            #pragma unroll
            for (int m_idx = 0; m_idx < WARP_M / 16; ++m_idx) {
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                    const int col_idx = wave_col_offset + k_offset + col_id + vec_idx * 4;
                    s_reg[k_loop][m_idx][n_idx].f32[vec_idx] =
                        (col_idx >= max_seq_kv_offset) ? -INFINITY : s_reg[k_loop][m_idx][n_idx].f32[vec_idx];
                }
            }
        }
    }
#else
    const int col_base = wave_col_offset + (lane_id >> 4) * 8;
    #pragma unroll
    for (int k_loop = 0; k_loop < kBlockN / WARP_N; ++k_loop) {
        const int k_offset = k_loop * WARP_N;
        #pragma unroll
        for (int n_idx = 0; n_idx < WARP_N / 16; ++n_idx) {
            const int n_base = col_base + n_idx * 4;
            #pragma unroll
            for (int m_idx = 0; m_idx < WARP_M / 16; ++m_idx) {
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                    s_reg[k_loop][m_idx][n_idx].f32[vec_idx] =
                        (n_base + k_offset + vec_idx >= max_seq_kv_offset)
                            ? -INFINITY
                            : s_reg[k_loop][m_idx][n_idx].f32[vec_idx];
                }
            }
        }
    }
#endif
    __builtin_amdgcn_sched_barrier(0);
}

template<int kBlockN, int WARP_M, int WARP_N, typename ElementAccum>
__forceinline__ __device__ void fp8_apply_causal_mask(
    vec4_Accum<ElementAccum> s_reg[kBlockN / WARP_N][WARP_M / 16][WARP_N / 16],
    int actual_seqlen_q,
    int actual_seqlen_k,
    int wave_row_offset,
    int wave_col_offset,
    int lane_id
) {
    __builtin_amdgcn_sched_barrier(0);
#if defined(__gfx92a__)
    const int row_id = lane_id & 15;
    const int col_id = lane_id >> 4;
    #pragma unroll
    for (int m_idx = 0; m_idx < WARP_M / 16; ++m_idx) {
        const int row_idx = wave_row_offset + m_idx * 16 + row_id;
        const int col_limit = min(actual_seqlen_k, row_idx + actual_seqlen_k - actual_seqlen_q);
        #pragma unroll
        for (int k_loop = 0; k_loop < kBlockN / WARP_N; ++k_loop) {
            #pragma unroll
            for (int n_idx = 0; n_idx < WARP_N / 16; ++n_idx) {
                const int k_offset = (k_loop * (WARP_N / 16) + n_idx) * 16;
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                    const int col_idx = wave_col_offset + k_offset + col_id + vec_idx * 4;
                    s_reg[k_loop][m_idx][n_idx].f32[vec_idx] = (col_idx > col_limit) ? -INFINITY : s_reg[k_loop][m_idx][n_idx].f32[vec_idx];
                }
            }
        }
    }
#else
    const int row_base = wave_row_offset + ((lane_id & 15) >> 2) * 8 + (lane_id & 3);
    const int col_base = wave_col_offset + (lane_id >> 4) * 8;
    const int causal_limit = actual_seqlen_k - actual_seqlen_q;
    #pragma unroll
    for (int m_idx = 0; m_idx < WARP_M / 16; ++m_idx) {
        const int row_idx = row_base + m_idx * 4;
        const int col_limit = min(actual_seqlen_k, row_idx + causal_limit);
        #pragma unroll
        for (int k_loop = 0; k_loop < kBlockN / WARP_N; ++k_loop) {
            const int k_offset = k_loop * WARP_N;
            #pragma unroll
            for (int n_idx = 0; n_idx < WARP_N / 16; ++n_idx) {
                const int n_base = col_base + n_idx * 4;
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                    s_reg[k_loop][m_idx][n_idx].f32[vec_idx] = (n_base + k_offset + vec_idx > col_limit) ? -INFINITY: s_reg[k_loop][m_idx][n_idx].f32[vec_idx];
                }
            }
        }
    }
#endif
    __builtin_amdgcn_sched_barrier(0);
}

template<int kBlockN, int WARP_M, int WARP_N, typename ElementAccum>
__forceinline__ __device__ void fp8_qk_descale(
    vec4_Accum<ElementAccum> s_reg[kBlockN / WARP_N][WARP_M / 16][WARP_N / 16],
    __float2 qk_descale
) {
    __builtin_amdgcn_sched_barrier(0);
    #pragma unroll
    for (int m_idx = 0; m_idx < WARP_M / 16; ++m_idx) {
        #pragma unroll
        for (int k_loop = 0; k_loop < kBlockN / WARP_N; ++k_loop) {
            #pragma unroll
            for (int n_idx = 0; n_idx < WARP_N / 16; ++n_idx) {
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 2; ++vec_idx) {
                    s_reg[k_loop][m_idx][n_idx].u64[vec_idx] = __builtin_hcu_pk_mul_f32(s_reg[k_loop][m_idx][n_idx].u64[vec_idx], qk_descale);
                    // s_reg[k_loop][m_idx][n_idx].u64[vec_idx] = s_reg[k_loop][m_idx][n_idx].u64[vec_idx] * qk_descale;
                }
            }
        }
    }
    __builtin_amdgcn_sched_barrier(0);
}

template<int kBlockN, int WARP_M, int WARP_N, typename Element, typename ElementAccum>
__forceinline__ __device__ void fp8_cvt_f32_to_fp8(
    vec4_Accum<ElementAccum> s_reg[kBlockN / WARP_N][WARP_M / 16][WARP_N / 16],
    union_vec32_fp8 p_reg[WARP_M / 16]
);

template<bool AssumeValidRows, int kHeadDim, int kBlockN, int WARP_M, int WARP_N, int WARP_K, typename Element, typename ElementAccum>
__forceinline__ __device__ void fp8_softmax_and_schedule_v(
    /*softmax module related args*/
    vec4_Accum<ElementAccum> s_reg[kBlockN / WARP_N][WARP_M / 16][WARP_N / 16],
    union_vec32_fp8 p_reg[WARP_M / 16],
    ElementAccum scores_max[WARP_M / 16],
    ElementAccum scores_sum[WARP_M / 16],
    vec4_Accum<ElementAccum> acc_o[kHeadDim / 32][WARP_M / 16][WARP_N / 16],
    ElementAccum softmax_scale_log2,
    /*scheduled modules related args*/
    union_vec16_fp8 v_regs[kBlockN / WARP_N][kHeadDim / 32],
    int8_t* v_lds
) {
    // ======================================================== Max ======================================================================
    ElementAccum scores_max_cur[WARP_M / 16];
    #pragma unroll
    for (int m_idx = 0; m_idx < WARP_M / 16; ++m_idx) {
        ElementAccum max_value = scores_max[m_idx];
        // 当前线程遍历 4 个 32x32x32 mmac 输出的 f32x4
        #pragma unroll
        for (int k_loop = 0; k_loop < kBlockN / WARP_N; ++k_loop) {
            #pragma unroll
            for (int n_idx = 0; n_idx < WARP_N / 16; ++n_idx) {
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                    max_value = max(max_value, s_reg[k_loop][m_idx][n_idx].f32[vec_idx]);
                }
            }
        }
        // 这一行比较 0, 16, 32, 48 号线程的数据
        max_value = max(max_value, __shfl_xor_tmp(max_value, 32));
#if defined(__gfx92a__)
        max_value = max(max_value, __shfl_swap16(max_value));
#else
        max_value = max(max_value, __shfl_xor_tmp(max_value, 16));
#endif
        // 赋值给最终的最大值
        scores_max_cur[m_idx] = max_value;
    }

    // ========================================== softmax ===============================================
    #pragma unroll
    for (int m_idx = 0; m_idx < WARP_M / 16; ++m_idx) {
        __float2 max_scaled_pair;
        if constexpr (AssumeValidRows) {
            max_scaled_pair[0] = -scores_max_cur[m_idx] * softmax_scale_log2;
        } else {
            max_scaled_pair[0] = scores_max_cur[m_idx] == -INFINITY ? 0.f: -scores_max_cur[m_idx] * softmax_scale_log2;
        }
        max_scaled_pair[1] = max_scaled_pair[0];
        __float2 softmax_scale_log2_pair = {softmax_scale_log2, softmax_scale_log2};
        #pragma unroll
        for (int k_loop = 0; k_loop < kBlockN / WARP_N; ++k_loop) {
            #pragma unroll
            for (int n_idx = 0; n_idx < WARP_N / 16; ++n_idx) {
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 2; ++vec_idx) {
                    s_reg[k_loop][m_idx][n_idx].u64[vec_idx] = __builtin_hcu_pk_fma_f32(s_reg[k_loop][m_idx][n_idx].u64[vec_idx], softmax_scale_log2_pair, max_scaled_pair);
                }
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                    s_reg[k_loop][m_idx][n_idx].f32[vec_idx] = __llvm_exp2_f32(s_reg[k_loop][m_idx][n_idx].f32[vec_idx]);
                }
            }
        }
    }

    // ========================================== Sum ===============================================
    ElementAccum scores_sum_cur[WARP_M / 16];
    #pragma unroll
    for (int m_idx = 0; m_idx < WARP_M / 16; ++m_idx) {
        vec2_Accum<ElementAccum> sum_pair;
        sum_pair.data = 0.0;
        #pragma unroll
        for (int k_loop = 0; k_loop < kBlockN / WARP_N; ++k_loop) {
            #pragma unroll
            for (int n_idx = 0; n_idx < WARP_N / 16; ++n_idx) {
                sum_pair.u64 = __builtin_hcu_pk_add_f32(sum_pair.u64, s_reg[k_loop][m_idx][n_idx].u64[0]);
                sum_pair.u64 = __builtin_hcu_pk_add_f32(sum_pair.u64, s_reg[k_loop][m_idx][n_idx].u64[1]);
            }
        }
        scores_sum_cur[m_idx] = sum_pair.f32[0] + sum_pair.f32[1];
        scores_sum_cur[m_idx] = scores_sum_cur[m_idx] + __shfl_xor_tmp(scores_sum_cur[m_idx], 32);
#if defined(__gfx92a__)
        scores_sum_cur[m_idx] = scores_sum_cur[m_idx] + __shfl_swap16(scores_sum_cur[m_idx]);
#else
        scores_sum_cur[m_idx] = scores_sum_cur[m_idx] + __shfl_xor_tmp(scores_sum_cur[m_idx], 16);
#endif
    }

    // 更新 scores_sum, scores_max
    // 这段代码放在这是因为即将下发的大量 ds 指令, 会跟 __shfl_xor 抢带宽, 导致时延太高
    // ElementAccum exp_rescale[WARP_M / 16];
    // #pragma unroll
    // for (int m_idx = 0; m_idx < WARP_M / 16; ++m_idx) {
    //     exp_rescale[m_idx] = __llvm_exp2_f32((scores_max[m_idx] - scores_max_cur[m_idx]) * softmax_scale_log2);
    //     scores_max[m_idx]  = scores_max_cur[m_idx];
    //     scores_sum[m_idx]  = __llvm_fma_f32(scores_sum[m_idx], exp_rescale[m_idx], scores_sum_cur[m_idx]);
    // }

    // ========================================== schedule V ===============================================
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier\n");
    __builtin_amdgcn_sched_barrier(0);

    #pragma unroll
    for (int k_loop = 0; k_loop < kBlockN / WARP_N; k_loop += 1) {
        // 用 ds_read_matrix 从 lds 读取数据到寄存器
#if defined(__gfx92a__)
        int8_t* lds_load_ptr = v_lds + (k_loop >> 1) * 8192 + (k_loop & 1) * 2048;
        v_regs[k_loop][0].i32x4 = __builtin_hcu_ds_read_matrix_format_u8(lds_load_ptr, 0, 2, 2, 0);
        v_regs[k_loop][1].i32x4 = __builtin_hcu_ds_read_matrix_format_u8(lds_load_ptr + 32, 0, 2, 2, 0);
        v_regs[k_loop][2].i32x4 = __builtin_hcu_ds_read_matrix_format_u8(lds_load_ptr + 4096, 0, 2, 2, 0);
        v_regs[k_loop][3].i32x4 = __builtin_hcu_ds_read_matrix_format_u8(lds_load_ptr + 4128, 0, 2, 2, 0);
#else
        int8_t* lds_load_ptr = v_lds + k_loop * WARP_M * kHeadDim * sizeof(Element);
        v_regs[k_loop][0].i32x4 = __builtin_hcu_ds_read_matrix_format_u8(lds_load_ptr, 0, 2, 2, 0);
        v_regs[k_loop][1].i32x4 = __builtin_hcu_ds_read_matrix_format_u8(lds_load_ptr + 32, 0, 2, 2, 0);
        v_regs[k_loop][2].i32x4 = __builtin_hcu_ds_read_matrix_format_u8(lds_load_ptr + 128 * 16, 0, 2, 2, 0);
        v_regs[k_loop][3].i32x4 = __builtin_hcu_ds_read_matrix_format_u8(lds_load_ptr + 128 * 16 + 32, 0, 2, 2, 0);
#endif
    }
    __builtin_amdgcn_sched_barrier(0);
    raise_priority();
    fp8_cvt_f32_to_fp8<kBlockN, WARP_M, WARP_N, Element, ElementAccum>(s_reg, p_reg);

    // ========================================== rescale ===============================================
    #pragma unroll
    for (int m_idx = 0; m_idx < WARP_M / 16; m_idx += 1) {
        if (scores_sum[m_idx] != 0.f && scores_max[m_idx] < scores_max_cur[m_idx]) {
            __float2 scores_scale_pair;
            float max_diff;
            if constexpr (AssumeValidRows) {
                max_diff = scores_max[m_idx] - scores_max_cur[m_idx];
            } else {
                max_diff = (scores_max[m_idx] == -INFINITY || scores_max_cur[m_idx] == -INFINITY)
                             ? 0.f : (scores_max[m_idx] - scores_max_cur[m_idx]);
            }
            scores_scale_pair[0] = __llvm_exp2_f32(max_diff * softmax_scale_log2);
            scores_scale_pair[1] = scores_scale_pair[0];
            scores_sum[m_idx] *= scores_scale_pair[0];
            #pragma unroll
            for (int pv_loop = 0; pv_loop < kHeadDim / WARP_N; ++pv_loop) {
                #pragma unroll
                for (int mmac_id = 0; mmac_id < WARP_K / 16; ++mmac_id) {
                    acc_o[pv_loop][m_idx][mmac_id].u64[0] = __builtin_hcu_pk_mul_f32(acc_o[pv_loop][m_idx][mmac_id].u64[0], scores_scale_pair);
                    acc_o[pv_loop][m_idx][mmac_id].u64[1] = __builtin_hcu_pk_mul_f32(acc_o[pv_loop][m_idx][mmac_id].u64[1], scores_scale_pair);
                }
            }
        }
    }

    #pragma unroll
    for (int m_idx = 0; m_idx < WARP_M / 16; ++m_idx) {
        scores_max[m_idx] = scores_max_cur[m_idx];
        scores_sum[m_idx] += scores_sum_cur[m_idx];
    }
}




template<int kBlockN, int WARP_M, int WARP_N, typename Element, typename ElementAccum>
__forceinline__ __device__ void fp8_cvt_f32_to_fp8(
    vec4_Accum<ElementAccum> s_reg[kBlockN / WARP_N][WARP_M / 16][WARP_N / 16],
    union_vec32_fp8 p_reg[WARP_M / 16]
) {
    #pragma unroll
    for (int m_idx = 0; m_idx < WARP_M / 16; ++m_idx) {
        #pragma unroll
        for (int k_loop = 0; k_loop < kBlockN / WARP_N; ++k_loop) {
            #pragma unroll
            for (int n_idx = 0; n_idx < WARP_N / 16; ++n_idx) {
                __builtin_hcu_cvt_pk4_fp8_f32<Element>(s_reg[k_loop][m_idx][n_idx].f32, p_reg[m_idx].i32[k_loop * 2 + n_idx]);
            }
        }
    }
#if defined(__gfx92a__)
    __builtin_amdgcn_sched_barrier(0);
    #pragma unroll
    for (int m_idx = 0; m_idx < WARP_M / 16; ++m_idx) {
        #pragma unroll
        for (int k_loop = 0; k_loop < kBlockN / WARP_N; ++k_loop) {
            asm volatile("ds_mpermute_dwordx2 %0, %0 offset:3\n" : "+v"(p_reg[m_idx].i8x8[k_loop]));
        }
    }
    __builtin_amdgcn_sched_barrier(0);
#endif
}

// D256 softmax: 计算 max/exp/row-sum 并 rescale 全部 8 组 acc_o, 不碰 V.
// 之后 V 的低/高 128 列从完整 256 列 V tile 读取, 复用同一个 p_reg 做 PV.
template<bool AssumeValidRows, int kHeadDimV, int kBlockN, int WARP_M, int WARP_N, typename ElementAccum>
__forceinline__ __device__ void fp8_softmax_update_d256(
    vec4_Accum<ElementAccum> s_reg[kBlockN / WARP_N][WARP_M / 16][WARP_N / 16],
    ElementAccum scores_max[WARP_M / 16],
    ElementAccum scores_sum[WARP_M / 16],
    vec4_Accum<ElementAccum> acc_o[kHeadDimV / 32][WARP_M / 16][WARP_N / 16],
    ElementAccum softmax_scale_log2
) {
    ElementAccum scores_max_cur[WARP_M / 16];
    #pragma unroll
    for (int m_idx = 0; m_idx < WARP_M / 16; ++m_idx) {
        ElementAccum max_value = scores_max[m_idx];
        #pragma unroll
        for (int k_loop = 0; k_loop < kBlockN / WARP_N; ++k_loop) {
            #pragma unroll
            for (int n_idx = 0; n_idx < WARP_N / 16; ++n_idx) {
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                    max_value = max(max_value, s_reg[k_loop][m_idx][n_idx].f32[vec_idx]);
                }
            }
        }
        max_value = max(max_value, __shfl_xor_tmp(max_value, 32));
#if defined(__gfx92a__)
        max_value = max(max_value, __shfl_swap16(max_value));
#else
        max_value = max(max_value, __shfl_xor_tmp(max_value, 16));
#endif
        scores_max_cur[m_idx] = max_value;
    }

    #pragma unroll
    for (int m_idx = 0; m_idx < WARP_M / 16; ++m_idx) {
        __float2 max_scaled_pair;
        if constexpr (AssumeValidRows) {
            max_scaled_pair[0] = -scores_max_cur[m_idx] * softmax_scale_log2;
        } else {
            max_scaled_pair[0] = scores_max_cur[m_idx] == -INFINITY
                ? 0.f : -scores_max_cur[m_idx] * softmax_scale_log2;
        }
        max_scaled_pair[1] = max_scaled_pair[0];
        __float2 softmax_scale_log2_pair = {softmax_scale_log2, softmax_scale_log2};
        #pragma unroll
        for (int k_loop = 0; k_loop < kBlockN / WARP_N; ++k_loop) {
            #pragma unroll
            for (int n_idx = 0; n_idx < WARP_N / 16; ++n_idx) {
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 2; ++vec_idx) {
                    s_reg[k_loop][m_idx][n_idx].u64[vec_idx] = __builtin_hcu_pk_fma_f32(s_reg[k_loop][m_idx][n_idx].u64[vec_idx], softmax_scale_log2_pair, max_scaled_pair);
                }
                #pragma unroll
                for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
                    s_reg[k_loop][m_idx][n_idx].f32[vec_idx] = __llvm_exp2_f32(s_reg[k_loop][m_idx][n_idx].f32[vec_idx]);
                }
            }
        }
    }

    ElementAccum scores_sum_cur[WARP_M / 16];
    #pragma unroll
    for (int m_idx = 0; m_idx < WARP_M / 16; ++m_idx) {
        vec2_Accum<ElementAccum> sum_pair;
        sum_pair.data = 0.0;
        #pragma unroll
        for (int k_loop = 0; k_loop < kBlockN / WARP_N; ++k_loop) {
            #pragma unroll
            for (int n_idx = 0; n_idx < WARP_N / 16; ++n_idx) {
                sum_pair.u64 = __builtin_hcu_pk_add_f32(sum_pair.u64, s_reg[k_loop][m_idx][n_idx].u64[0]);
                sum_pair.u64 = __builtin_hcu_pk_add_f32(sum_pair.u64, s_reg[k_loop][m_idx][n_idx].u64[1]);
            }
        }
        scores_sum_cur[m_idx] = sum_pair.f32[0] + sum_pair.f32[1];
        scores_sum_cur[m_idx] = scores_sum_cur[m_idx] + __shfl_xor_tmp(scores_sum_cur[m_idx], 32);
#if defined(__gfx92a__)
        scores_sum_cur[m_idx] = scores_sum_cur[m_idx] + __shfl_swap16(scores_sum_cur[m_idx]);
#else
        scores_sum_cur[m_idx] = scores_sum_cur[m_idx] + __shfl_xor_tmp(scores_sum_cur[m_idx], 16);
#endif
    }

    constexpr int WARP_K = 32;
    #pragma unroll
    for (int m_idx = 0; m_idx < WARP_M / 16; ++m_idx) {
        if (scores_sum[m_idx] != 0.f && scores_max[m_idx] < scores_max_cur[m_idx]) {
            __float2 scores_scale_pair;
            float max_diff;
            if constexpr (AssumeValidRows) {
                max_diff = scores_max[m_idx] - scores_max_cur[m_idx];
            } else {
                max_diff = (scores_max[m_idx] == -INFINITY || scores_max_cur[m_idx] == -INFINITY)
                    ? 0.f : (scores_max[m_idx] - scores_max_cur[m_idx]);
            }
            scores_scale_pair[0] = __llvm_exp2_f32(max_diff * softmax_scale_log2);
            scores_scale_pair[1] = scores_scale_pair[0];
            scores_sum[m_idx] *= scores_scale_pair[0];
            #pragma unroll
            for (int pv_loop = 0; pv_loop < kHeadDimV / WARP_N; ++pv_loop) {
                #pragma unroll
                for (int mmac_id = 0; mmac_id < WARP_K / 16; ++mmac_id) {
                    acc_o[pv_loop][m_idx][mmac_id].u64[0] = __builtin_hcu_pk_mul_f32(acc_o[pv_loop][m_idx][mmac_id].u64[0], scores_scale_pair);
                    acc_o[pv_loop][m_idx][mmac_id].u64[1] = __builtin_hcu_pk_mul_f32(acc_o[pv_loop][m_idx][mmac_id].u64[1], scores_scale_pair);
                }
            }
        }
    }

    #pragma unroll
    for (int m_idx = 0; m_idx < WARP_M / 16; ++m_idx) {
        scores_max[m_idx] = scores_max_cur[m_idx];
        scores_sum[m_idx] += scores_sum_cur[m_idx];
    }
}

// 从已验证的 D128/B64 stage 读取一个 128 列 V half 的 4 个 64 列 chunk.
// 调用前需要已经发过 MLS prefetch.
template<int kBlockN, int WARP_N, typename Element>
__forceinline__ __device__ void fp8_load_v_4chunks(
    union_vec16_fp8 v_regs[kBlockN / WARP_N][4],
    int8_t* v_lds
) {
    static_assert(kBlockN == 64 && WARP_N == 32);
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier\n");
    __builtin_amdgcn_sched_barrier(0);
    #pragma unroll
    for (int k_loop = 0; k_loop < kBlockN / WARP_N; ++k_loop) {
        int8_t* lds_load_ptr = v_lds + (k_loop >> 1) * 8192 + (k_loop & 1) * 2048;
        v_regs[k_loop][0].i32x4 = __builtin_hcu_ds_read_matrix_format_u8(lds_load_ptr, 0, 2, 2, 0);
        v_regs[k_loop][1].i32x4 = __builtin_hcu_ds_read_matrix_format_u8(lds_load_ptr + 32, 0, 2, 2, 0);
        v_regs[k_loop][2].i32x4 = __builtin_hcu_ds_read_matrix_format_u8(lds_load_ptr + 4096, 0, 2, 2, 0);
        v_regs[k_loop][3].i32x4 = __builtin_hcu_ds_read_matrix_format_u8(lds_load_ptr + 4128, 0, 2, 2, 0);
    }
    __builtin_amdgcn_sched_barrier(0);
}

// 从完整 256 列 V tile 读取一个 32 行 kloop 的 8 个 chunk:
// 低 128 列在 v_lds + 0, 高 128 列在 v_lds + 8192.
// v_regs[0..3] 对应 pv_loop 0..3 (输出列 0..127), v_regs[4..7] 对应 pv_loop 4..7.
template<int kBlockN, int WARP_N, typename Element>
__forceinline__ __device__ void fp8_load_v_8chunks_kloop(
    union_vec16_fp8 v_regs[8],
    int8_t* v_lds,
    int k_loop
) {
    static_assert(kBlockN == 64 && WARP_N == 32,
                  "D256 V tile expects B64/WARP_N32");
    int8_t* lds_load_ptr = v_lds + (k_loop & 1) * 2048;
    v_regs[0].i32x4 = __builtin_hcu_ds_read_matrix_format_u8(lds_load_ptr + 0, 0, 2, 2, 0);
    v_regs[1].i32x4 = __builtin_hcu_ds_read_matrix_format_u8(lds_load_ptr + 32, 0, 2, 2, 0);
    v_regs[2].i32x4 = __builtin_hcu_ds_read_matrix_format_u8(lds_load_ptr + 4096, 0, 2, 2, 0);
    v_regs[3].i32x4 = __builtin_hcu_ds_read_matrix_format_u8(lds_load_ptr + 4128, 0, 2, 2, 0);
    v_regs[4].i32x4 = __builtin_hcu_ds_read_matrix_format_u8(lds_load_ptr + 8192 + 0, 0, 2, 2, 0);
    v_regs[5].i32x4 = __builtin_hcu_ds_read_matrix_format_u8(lds_load_ptr + 8192 + 32, 0, 2, 2, 0);
    v_regs[6].i32x4 = __builtin_hcu_ds_read_matrix_format_u8(lds_load_ptr + 8192 + 4096, 0, 2, 2, 0);
    v_regs[7].i32x4 = __builtin_hcu_ds_read_matrix_format_u8(lds_load_ptr + 8192 + 4128, 0, 2, 2, 0);
    __builtin_amdgcn_sched_barrier(0);
}

// 完整 256 列 PV 的单个 32 行 kloop. 前 4 条 LDS read 喂 pv_loop 0..3,
// 后 4 条喂 pv_loop 4..7; 先用 lgkmcnt(4), 再用 lgkmcnt(0).
template<int kBlockN, int WARP_M, int WARP_N, typename Element, typename ElementAccum>
__forceinline__ __device__ void fp8_pv_gemm_d256_kloop(
    vec4_Accum<ElementAccum> acc_o[8][WARP_M / 16][WARP_N / 16],
    union_vec32_fp8 p_reg[WARP_M / 16],
    union_vec16_fp8 v_regs[8],
    int k_loop
) {
    static_assert(kBlockN == 64 && WARP_N == 32,
                  "D256 PV expects B64/WARP_N32");
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(4)\n");
    __builtin_amdgcn_sched_barrier(0);
    #pragma unroll
    for (int pv_loop = 0; pv_loop < 4; ++pv_loop) {
        #pragma unroll
        for (int m_idx = 0; m_idx < WARP_M / 16; ++m_idx) {
            #pragma unroll
            for (int mmac_id = 0; mmac_id < WARP_N / 16; ++mmac_id) {
                acc_o[pv_loop][m_idx][mmac_id].f32 = mmac_4interleave_fp8_gfx92a<int8_t, ElementAccum>(p_reg[m_idx].i8x8[k_loop], v_regs[pv_loop].i8x8[mmac_id], acc_o[pv_loop][m_idx][mmac_id].f32);
            }
        }
    }
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)\n");
    __builtin_amdgcn_sched_barrier(0);
    #pragma unroll
    for (int pv_loop = 4; pv_loop < 8; ++pv_loop) {
        #pragma unroll
        for (int m_idx = 0; m_idx < WARP_M / 16; ++m_idx) {
            #pragma unroll
            for (int mmac_id = 0; mmac_id < WARP_N / 16; ++mmac_id) {
                acc_o[pv_loop][m_idx][mmac_id].f32 = mmac_4interleave_fp8_gfx92a<int8_t, ElementAccum>(p_reg[m_idx].i8x8[k_loop], v_regs[pv_loop].i8x8[mmac_id], acc_o[pv_loop][m_idx][mmac_id].f32);
            }
        }
    }
    __builtin_amdgcn_sched_barrier(0);
}
