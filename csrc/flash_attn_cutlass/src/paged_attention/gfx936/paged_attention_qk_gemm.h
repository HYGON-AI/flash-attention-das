// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_GFX936_QK_GEMM_H
#define PAGED_ATTENTION_GFX936_QK_GEMM_H

#include "../paged_attention_common.h"
#include "../paged_attention_qk_gemm_bhsd.h"

// gfx936 QK: the staged single-buffer loader for 16-bit KV, and this
// layout's K addressing for the direct FP8 page and page-slice modes.
// Layout independent K chunk loads come from the shared QK header.
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
namespace pa_gfx936 {
namespace bhsd {

// Shared QK/PV staged loaders, used by all architectures.
template <typename scalarx8_t, typename scalarx4_t, typename scalar_t, typename cache_t, int Mloop, int HEAD_SIZE, int BLOCK_SIZE, int NUM_KV_TOKENS_PER_LOAD, bool is_query_fp16, int STAGES, bool is_kv_fp8, bool is_e4m3, int Q_LDS_PAD = 0, int NUM_Q_TILES = 1>
__forceinline__ __device__ void qk_gemm_func_single_buffer_bhsd(const cache_t *k_ptr,
                                                  const scalar_t *smem_q,
                                                  int seqlen_q_per_kv_head,
                                                  float4_t s_reg[Mloop][BLOCK_SIZE / 16],
                                                  int block_idx,
                                                  int valid_seqlen_kv
                                                )
{
    // One page per warp, which requires BLOCK_SIZE = 64: in s_reg each thread holds
    // four consecutive elements of one row, (s_reg[m][0..3])[j]. A warp loads 32
    // channels x 64 tokens of k_cache at a time, lanes 0-3 reading 32 consecutive
    // bytes of the same token, which a permute then turns into the mmac layout.
    using k_stage_t = std::conditional_t<is_kv_fp8, uint8x8_t, scalarx8_t>;
    k_stage_t k_reg[(NUM_KV_TOKENS_PER_LOAD / 16)];
    int lane_id = threadIdx.x % WARP_SIZE;
    // Threads 0-3 and 4-7 go global->register contiguously; the permute below turns
    // that into the layout mmac needs.
    int k_g2r_row = lane_id & 3;        // 0, 1, 2, 3
    int k_g2r_col = lane_id >> 2;       // 0-15
    int q_s2r_row = lane_id & 15;
    int q_s2r_col = lane_id >> 4;

    #pragma unroll
    for(int k_tile = 0;k_tile < (HEAD_SIZE / 32);k_tile++){

        const cache_t *k_tile_ptr = k_ptr + k_tile * 32;
        for(int i = 0;i < (NUM_KV_TOKENS_PER_LOAD / 16);i++){
            const cache_t *src = k_tile_ptr + k_g2r_row * 8 + (k_g2r_col * (NUM_KV_TOKENS_PER_LOAD / 16) + i) * HEAD_SIZE;
            if constexpr (is_kv_fp8){
                k_reg[i] = *((uint8x8_t *)(src));
            }else{
                k_reg[i] = *((scalarx8_t *)(src));
            }
        }
        scalarx8_t q_fragment[Mloop];
        for(int m = 0;m < Mloop;m++){
            int q_row = m * 16 + q_s2r_row;
            if(q_row < seqlen_q_per_kv_head){
                q_fragment[m] = *reinterpret_cast<const scalarx8_t *>(
                    smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) + (k_tile) * 32 + q_s2r_col * 8);
            }else{
                q_fragment[m] = {0, 0, 0, 0, 0, 0, 0, 0};
            }
        }
        inline_wait_vmcnt(0);

        // k E5M2->b16
        scalarx8_t k_fragment[NUM_KV_TOKENS_PER_LOAD / 16];
        for(int i = 0;i < (NUM_KV_TOKENS_PER_LOAD / 16);i++){
            if constexpr(is_kv_fp8){
                k_fragment[i] = decode_fp8x8_to_b16x8<scalarx8_t, scalar_t, is_e4m3>(
                    k_reg[i]);
            } else {
                k_fragment[i] = k_reg[i];
            }
        }

        {
            // permute
            for(int i = 0;i < (NUM_KV_TOKENS_PER_LOAD / 16);i++){
                int *temp_ptr = reinterpret_cast<int *>(&(k_fragment[i]));
                for(int j = 0;j < 4;j++){
                    int index = (((lane_id & 3) << 4) + (lane_id >> 2)) << 2;
                    int res = __builtin_amdgcn_ds_permute(index, temp_ptr[j]);
                    temp_ptr[j] = res;
                }
            }
        }

        for(int m = 0;m < Mloop;m++){
            for(int i = 0;i < (NUM_KV_TOKENS_PER_LOAD / 16);i++){
                const scalarx4_t *q_v4 = reinterpret_cast<const scalarx4_t *>(&(q_fragment[m]));
                const scalarx4_t *k_v4 = reinterpret_cast<const scalarx4_t *>(&(k_fragment[i]));
                builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4[0], k_v4[0], s_reg[m][i]);
                builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(q_v4[1], k_v4[1], s_reg[m][i]);
            }
        }
    }

    if ((block_idx + 1) * BLOCK_SIZE > valid_seqlen_kv) {
        for(int m = 0; m < Mloop; ++m){
            for(int i = 0; i < (NUM_KV_TOKENS_PER_LOAD / 16); ++i){
                const int token_idx = block_idx * BLOCK_SIZE + i + q_s2r_col * 4;
                for(int j = 0; j < 4; ++j){
                    if((token_idx + j * 16) >= valid_seqlen_kv){
                        (s_reg[m][i])[j] = -INFINITY;
                    }
                }
            }
        }
    }
}

// Lane offset: the (lane >> 4)-th 16 bytes of token 4 * (lane & 15).
__device__ __forceinline__ int k_fp8_lane_offset(int token_stride)
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    return (lane_id & 15) * 4 * token_stride + (lane_id >> 4) * 16;
}

// The token group i (token 4 * (lane & 15) + i) and 64-byte chunk that load j of K
// slot slot maps to:
//  a paired slot covers two token groups x two adjacent chunks, so the two halves of
//  one 128-byte cache line are read by adjacent instructions - reading them several
//  instructions apart lowers DRAM efficiency. HEAD_SIZE == 128 is always paired;
//  HEAD_SIZE == 256 pairs when Mloop == 1, which leaves the mmac order of each S
//  accumulator unchanged, while Mloop >= 2 keeps the unpaired Q half-fragment path to
//  bound register use. Otherwise a slot is one chunk x four token groups. Either way
//  a page holds K_CHUNKS slots.
// Lane offset: starting at channel CH * (lane & 15) of token 4 * (lane >> 4).

// used by the row-split kernel, which keeps LDS compact).
// ---- Row-split mode: warp w owns tokens [16w, 16w + 16) of the page ----
//  Column n of QK's B operand maps to token 16w + n, so element j of S maps to token
//  16w + g + 4j with g = lane >> 4. In PV the four K elements of lane group g are
//  exactly those four tokens, and V loaded in the same order still uses the same
//  transpose.
__device__ __forceinline__ int k_fp8_slice_lane_offset(int token_stride, int warp_id)
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    return (16 * warp_id + (lane_id & 15)) * token_stride + (lane_id >> 4) * 16;
}

} // namespace bhsd
} // namespace pa_gfx936
#endif

#endif // PAGED_ATTENTION_GFX936_QK_GEMM_H
