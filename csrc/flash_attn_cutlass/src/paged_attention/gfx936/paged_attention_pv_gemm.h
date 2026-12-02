// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_GFX936_PV_GEMM_H
#define PAGED_ATTENTION_GFX936_PV_GEMM_H

#include "../paged_attention_common.h"

#if defined(__gfx936__)
namespace pa_gfx936
{

// Native 16-bit V uses the same raw-byte matrix load as the FP8-cache path.
// A 16-token x 64-channel tile is exactly 2048 bytes, owned by this warp.
// matrix_load_b8 moves bytes without conversion; read each adjacent byte pair
// back as query_t, preserving both BF16 and FP16 bit representations.
template <typename query_t,
          typename queryx4_t,
          int Mloop,
          int HEAD_SIZE_V,
          int BLOCK_SIZE,
          bool is_query_fp16>
__device__ __forceinline__ void pv_gemm_b16_matrix(
    const query_t *v_ptr,
    const queryx4_t p_reg[Mloop][BLOCK_SIZE / 16],
    float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
    int block_idx,
    int valid_seqlen_kv,
    int64_t token_stride,
    char *smem_v)
{
    static_assert(sizeof(query_t) == 2, "gfx936 native PV requires 16-bit V");
    static_assert(BLOCK_SIZE == 64, "gfx936 PV requires 64-token pages");
    static_assert(HEAD_SIZE_V % 64 == 0, "gfx936 native PV requires 64-channel tiles");

    const int lane = threadIdx.x % WARP_SIZE;
    const int row_group = lane >> 4;
    const int lane_column = lane & 15;
    auto *lds_bytes = reinterpret_cast<uint8_t *>(smem_v);
    const auto *lds = reinterpret_cast<const query_t *>(smem_v);
    const uint32_t stride_bytes = static_cast<uint32_t>(token_stride * sizeof(query_t));

#pragma unroll
    for (int col_tile = 0; col_tile < HEAD_SIZE_V / 64; ++col_tile)
    {
#pragma unroll
        for (int row_tile = 0; row_tile < BLOCK_SIZE / 16; ++row_tile)
        {
            const query_t *tile = v_ptr + col_tile * 64 + row_tile * 16 * token_stride;
            const uint64_t address0 = reinterpret_cast<uint64_t>(tile);
            const uint64_t address1 = reinterpret_cast<uint64_t>(tile + 8 * token_stride);
            const int lds_base0 = static_cast<int>(reinterpret_cast<size_t>(lds_bytes));
            const int lds_base1 = lds_base0 + 1024;
            uintx4 unused;
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_mov_b32 m0, %3\n\t"
                         "s_nop 0\n\t"
                         "matrix_load_b8 %0, %1, %2 t lds\n\t"
                         : "=v"(unused)
                         : "s"(address0), "s"(stride_bytes), "s"(lds_base0) : "memory");
            asm volatile("s_mov_b32 m0, %3\n\t"
                         "s_nop 0\n\t"
                         "matrix_load_b8 %0, %1, %2 t lds\n\t"
                         : "=v"(unused)
                         : "s"(address1), "s"(stride_bytes), "s"(lds_base1) : "memory");
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);

#pragma unroll
            for (int c = 0; c < 4; ++c)
            {
                queryx4_t v_fragment;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const int row = row_group * 4 + j;
                    const int token = block_idx * BLOCK_SIZE + row_tile * 16 + row;
                    // Do not let arbitrary/NaN bytes in a tail row reach MMAC.
                    v_fragment[j] = token < valid_seqlen_kv
                        ? lds[row * 64 + c * 16 + lane_column] : 0;
                }
#pragma unroll
                for (int m = 0; m < Mloop; ++m)
                {
                    builtin_amdgcn_mmac<queryx4_t, is_query_fp16>(
                        p_reg[m][row_tile], v_fragment, acc_o[m][col_tile * 4 + c]);
                }
            }
        }
    }
}

// Adapted from the old BHSD/BSHD single-buffer FP8-cache PV. gfx936 loads
// FP8 V with matrix_load_b8 and decodes it to the query's 16-bit format.
// Each warp owns 2048 LDS bytes; no prefetch from the enclosing kernel is needed.
// P is converted and arranged into 16-token MMAC fragments by the layout header.
template <typename query_t,
          typename queryx4_t,
          int Mloop,
          int HEAD_SIZE_V,
          int BLOCK_SIZE,
          bool is_query_fp16,
          bool is_e4m3>
__device__ __forceinline__ void pv_gemm_decode_fp8(
    const uint8_t *v_ptr,
    const queryx4_t p_reg[Mloop][BLOCK_SIZE / 16],
    float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
    int block_idx,
    int valid_seqlen_kv,
    int64_t token_stride,
    char *smem_v)
{
    static_assert(BLOCK_SIZE == 64, "gfx936 PV requires 64-token pages");
    static_assert(HEAD_SIZE_V % 128 == 0, "gfx936 PV requires 128-channel tiles");

    const int lane = threadIdx.x % WARP_SIZE;
    const int row_group = lane >> 4;
    const int lane_column = lane & 15;
    auto *lds = reinterpret_cast<uint8_t *>(smem_v);

#pragma unroll
    for (int col_tile = 0; col_tile < HEAD_SIZE_V / 128; ++col_tile)
    {
#pragma unroll
        for (int row_tile = 0; row_tile < BLOCK_SIZE / 16; ++row_tile)
        {
            const uint8_t *tile = v_ptr + col_tile * 128 + row_tile * 16 * token_stride;
            const uint64_t address0 = reinterpret_cast<uint64_t>(tile);
            const uint64_t address1 = reinterpret_cast<uint64_t>(tile + 8 * token_stride);
            const uint32_t stride = static_cast<uint32_t>(token_stride);
            const int lds_base0 = static_cast<int>(reinterpret_cast<size_t>(lds));
            const int lds_base1 = lds_base0 + 1024;
            uintx4 unused;
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_mov_b32 m0, %3\n\t"
                         "s_nop 0\n\t"
                         "matrix_load_b8 %0, %1, %2 t lds\n\t"
                         : "=v"(unused)
                         : "s"(address0), "s"(stride), "s"(lds_base0) : "memory");
            asm volatile("s_mov_b32 m0, %3\n\t"
                         "s_nop 0\n\t"
                         "matrix_load_b8 %0, %1, %2 t lds\n\t"
                         : "=v"(unused)
                         : "s"(address1), "s"(stride), "s"(lds_base1) : "memory");
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);

#pragma unroll
            for (int c = 0; c < 8; ++c)
            {
                uint8x4_t packed_v;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    const int row = row_group * 4 + j;
                    const int token = block_idx * BLOCK_SIZE + row_tile * 16 + row;
                    packed_v[j] = token < valid_seqlen_kv
                        ? lds[row * 128 + c * 16 + lane_column] : 0;
                }
                const queryx4_t v_fragment =
                    decode_fp8x4_to_b16x4<queryx4_t, query_t, is_e4m3>(packed_v);
#pragma unroll
                for (int m = 0; m < Mloop; ++m)
                {
                    builtin_amdgcn_mmac<queryx4_t, is_query_fp16>(
                        p_reg[m][row_tile], v_fragment, acc_o[m][col_tile * 8 + c]);
                }
            }
        }
    }
}

} // namespace pa_gfx936
#endif

// gfx936 BHSD PV: the staged single-buffer loaders for 16-bit and FP8 KV,
// this layout's V addressing, the FP16 PV tile and the accumulator store.
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
namespace pa_gfx936 {
namespace bhsd {

template <typename scalarx4_t, typename scalar_t, typename cache_t, int Mloop, int HEAD_SIZE_V, int BLOCK_SIZE, int NUM_KV_TOKENS_PER_LOAD, bool is_query_fp16, int STAGES,
          bool is_kv_fp8=false, bool is_e4m3=false, int NUM_Q_TILES = 1>
__device__ __forceinline__  void pv_gemm_func_single_buffer_bhsd(const cache_t *v_ptr,
                                                    scalarx4_t p_reg[Mloop][BLOCK_SIZE / 16],
                                                    float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                    int block_idx,
                                                    int valid_seqlen_kv
                                                  )
{
    // One page per warp; v_cache is loaded 64 tokens x 32 channels at a time
    // (v_reg[4][2]). In p each thread holds four consecutive elements, matching four
    // values from the same column of v.
    using v_stage_t = std::conditional_t<is_kv_fp8, uint8x4_t, scalarx4_t>;
    v_stage_t v_reg[NUM_KV_TOKENS_PER_LOAD / 16][2];
    int v_tile = 0;
    int lane_id = threadIdx.x % WARP_SIZE;
    // Threads 0-3 and 4-7 go global->register contiguously; the bpermute below turns
    // that into the layout mmac needs.
    int v_g2r_row = lane_id & 3;       // 0, 1, 2, 3
    int v_g2r_col = lane_id >> 2;       // 0-15

    // v_cache [num_blocks, block_size, num_kv_heads, head_dim_v]

    // Keep accumulator and ping-pong buffer indices constant after inlining.
    #pragma unroll
    for(v_tile = 0; v_tile < (HEAD_SIZE_V / 32);v_tile++){
        const cache_t *v_tile_ptr = v_ptr + v_tile * 32;
        // fetch the next batch
        for(int i = 0;i < NUM_KV_TOKENS_PER_LOAD / 16;i++){
            for(int j = 0;j < 2;j++){
                const cache_t *cur_v_ptr =v_tile_ptr + i * 16 * HEAD_SIZE_V + v_g2r_row * 4 * HEAD_SIZE_V + (j * 16 + v_g2r_col);
                if constexpr(is_kv_fp8){
                    (v_reg[i][j])[0] = *reinterpret_cast<const uint8_t *>(cur_v_ptr + 0);
                    (v_reg[i][j])[1] = *reinterpret_cast<const uint8_t *>(cur_v_ptr + 1 * HEAD_SIZE_V);
                    (v_reg[i][j])[2] = *reinterpret_cast<const uint8_t *>(cur_v_ptr + 2 * HEAD_SIZE_V);
                    (v_reg[i][j])[3] = *reinterpret_cast<const uint8_t *>(cur_v_ptr + 3 * HEAD_SIZE_V);
                } else {
                    (v_reg[i][j])[0] = *reinterpret_cast<const scalar_t *>(cur_v_ptr + 0);
                    (v_reg[i][j])[1] = *reinterpret_cast<const scalar_t *>(cur_v_ptr + 1 * HEAD_SIZE_V);
                    (v_reg[i][j])[2] = *reinterpret_cast<const scalar_t *>(cur_v_ptr + 2 * HEAD_SIZE_V);
                    (v_reg[i][j])[3] = *reinterpret_cast<const scalar_t *>(cur_v_ptr + 3 * HEAD_SIZE_V);
                }
            }
        }

        inline_wait_vmcnt(0);
        // The 64 loaded rows of v match P's 64 columns (BLOCK_SIZE = 64); each V
        // fragment is decoded and permuted once, then reused by every Q row block.
        for(int j = 0;j < (NUM_KV_TOKENS_PER_LOAD / 16);j++){
            scalarx4_t v_fragment0;
            scalarx4_t v_fragment1;
            if constexpr(is_kv_fp8){
                v_fragment0 = decode_fp8x4_to_b16x4<scalarx4_t, scalar_t, is_e4m3>(v_reg[j][0]);
                v_fragment1 = decode_fp8x4_to_b16x4<scalarx4_t, scalar_t, is_e4m3>(v_reg[j][1]);
            } else {
                v_fragment0 = v_reg[j][0];
                v_fragment1 = v_reg[j][1];
            }

            // v boundary handling
            int token_idx = block_idx * BLOCK_SIZE + j * 16 + v_g2r_row * 4;
            for(int i = 0;i < 4;i++){
                if((token_idx + i) >= valid_seqlen_kv){
                    v_fragment0[i] = 0;
                    v_fragment1[i] = 0;
                }
            }

            {
                // permute
                int *temp_ptr0 = reinterpret_cast<int *>(&(v_fragment0));
                int *temp_ptr1 = reinterpret_cast<int *>(&(v_fragment1));
                for(int j = 0;j < 2;j++){
                    int index = (((lane_id & 3) << 4) + (lane_id >> 2)) << 2;
                    int res0 = __builtin_amdgcn_ds_permute(index, temp_ptr0[j]);
                    int res1 = __builtin_amdgcn_ds_permute(index, temp_ptr1[j]);
                    temp_ptr0[j] = res0;
                    temp_ptr1[j] = res1;
                }
            }

            #pragma unroll
            for(int m = 0;m < Mloop;m++){
                // p is built only where needed, which shortens temp_p_reg's live
                // range.
                scalarx4_t temp_p_reg = {(p_reg[m][0])[j], (p_reg[m][1])[j], (p_reg[m][2])[j], (p_reg[m][3])[j]};
                builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(temp_p_reg, v_fragment0, acc_o[m][(v_tile) * 2 + 0]);
                builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(temp_p_reg, v_fragment1, acc_o[m][(v_tile) * 2 + 1]);
            }
        }
    }

}


template <typename scalarx4_t, typename scalar_t, typename cache_t, int Mloop, int HEAD_SIZE_V, int BLOCK_SIZE, int NUM_KV_TOKENS_PER_LOAD, bool is_query_fp16, int STAGES,
          bool is_kv_fp8=false, bool is_e4m3=false, int NUM_Q_TILES = 1>
__device__ __forceinline__  void pv_gemm_func_single_buffer_fp8_bhsd(
                                                    cache_t *smem_v,
                                                    const cache_t *v_ptr,
                                                    scalarx4_t p_reg[Mloop][BLOCK_SIZE / 16],
                                                    float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                    int block_idx,
                                                    int valid_seqlen_kv,
                                                    int num_kv_heads
                                                  )
{
    // one block_page per warp
    // Each warp loads 16x128 of v_cache at a time, which is two matrix_load_b8
    // instructions, each fetching 8x128 in row-major order.
    // In the p matrix each thread holds four consecutive elements, and for v each
    // thread holds four consecutive values of the same column.

    // v_cache [num_blocks, num_kv_heads, block_size, head_dim_v]
    #pragma unroll
    for(int v_col_tile = 0;v_col_tile < (HEAD_SIZE_V / 128);v_col_tile++){
        for(int v_row_tile = 0;v_row_tile < (BLOCK_SIZE / 16);v_row_tile++){
            const cache_t *v_tile_ptr0 = v_ptr + v_col_tile * 128 + v_row_tile * 16 * HEAD_SIZE_V;
            const cache_t *v_tile_ptr1 = v_tile_ptr0 + 8 * HEAD_SIZE_V;

            uintx4 vdata; // required by the instruction format, otherwise unused
            uint64_t global_addr0 = reinterpret_cast<uint64_t>(v_tile_ptr0);
            uint64_t global_addr1 = reinterpret_cast<uint64_t>(v_tile_ptr1);
            uint32_t global_stride = HEAD_SIZE_V;
            const int lds_base0 = reinterpret_cast<size_t>(smem_v);
            const int lds_base1 = reinterpret_cast<size_t>(smem_v) + 1024;

            __builtin_amdgcn_sched_barrier(0);
            asm volatile(
                "s_mov_b32 m0, %3\n\t"
                "s_nop 0\n\t"
                "matrix_load_b8 %0, %1, %2 t lds\n\t"
                : "=v"(vdata)
                : "s"(global_addr0),
                "s"(global_stride),
                "s"(lds_base0)
                : "memory");
            asm volatile(
                "s_mov_b32 m0, %3\n\t"
                "s_nop 0\n\t"
                "matrix_load_b8 %0, %1, %2 t lds\n\t"
                : "=v"(vdata)
                : "s"(global_addr1),
                "s"(global_stride),
                "s"(lds_base1)
                : "memory");

            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);

            // [1][8]: [1] loads 16 rows, [8] loads 128 columns
            uint8x4_t v_reg[1][8];
            int lane_id = threadIdx.x % WARP_SIZE;
            // s2r thread arrangement
            //  0   1   2...
            //  16  17  18...
            //  32  33  34...
            //  48  49  50...
            int v_s2r_row = lane_id >> 4;       // 0, 1, 2, 3
            int v_s2r_col = lane_id & 15;       // 0-15

            #pragma unroll
            for(int i = 0;i < 8;i++){
                const int row = v_s2r_row * 4;
                const int col = i * 16 + v_s2r_col;
                (v_reg[0][i])[0] = *(smem_v + (row + 0) * 128 + col);
                (v_reg[0][i])[1] = *(smem_v + (row + 1) * 128 + col);
                (v_reg[0][i])[2] = *(smem_v + (row + 2) * 128 + col);
                (v_reg[0][i])[3] = *(smem_v + (row + 3) * 128 + col);
            }

            // v boundary handling
            if((block_idx + 1) * BLOCK_SIZE > valid_seqlen_kv){
                int token_idx = block_idx * BLOCK_SIZE + v_row_tile * 16 + v_s2r_row * 4;
                for(int i = 0;i < 4;i++){
                    if((token_idx + i) >= valid_seqlen_kv){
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
            for(int i = 0;i < 8;i++){
                scalarx4_t v_fragment;
                v_fragment = decode_fp8x4_to_b16x4<scalarx4_t, scalar_t, is_e4m3>(v_reg[0][i]);
                for(int m = 0;m < Mloop;m++){
                    scalarx4_t temp_p_reg = {(p_reg[m][0])[v_row_tile], (p_reg[m][1])[v_row_tile], (p_reg[m][2])[v_row_tile], (p_reg[m][3])[v_row_tile]};
                    builtin_amdgcn_mmac<scalarx4_t, is_query_fp16>(temp_p_reg, v_fragment, acc_o[m][v_col_tile * 8 + i]);
                }
            }
        }
    }
}

template <int HEAD_SIZE_V>
__device__ __forceinline__ int v_fp8_lane_offset(int token_stride)
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    return (lane_id >> 4) * 4 * token_stride + (lane_id & 15) * (HEAD_SIZE_V / 16);
}

template <int HEAD_SIZE_V>
__device__ __forceinline__ void load_v_fp8_tile(buffer_rsrc_t v_page, int lane_offset, int token_stride, int tile,
                                                uint32_t raw[4][HEAD_SIZE_V / 64])
{
    constexpr int NW = HEAD_SIZE_V / 64;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const typename dword_vec<NW>::type value = raw_buffer_load_dwords<NW>(v_page, lane_offset, (tile * 16 + k) * token_stride);
        if constexpr (NW == 1) {
            raw[k][0] = value;
        } else {
            #pragma unroll
            for (int w = 0; w < NW; ++w) raw[k][w] = value[w];
        }
    }
}

// Decode four E5M2 values into four b16: FP16 needs only a byte shift, while BF16
// is taken from the exact FP16 through FP32 by keeping the high 16 bits, which is
// exact as well.
// Online softmax of the direct-load path:
//  each lane accumulates the row sum only over the S elements it holds; the partial
//  sums of the row's four lane groups are reduced after the page loop.
//  As long as the row max grows by no more than 2^8 in the log2 domain, the old
//  reference max is kept and neither acc_o nor the row sum is rescaled: P <= 2^8
//  still fits in FP16,

//  and the accumulation is FP32, which over the reals is equivalent to scaling per
//  page although the floating-point rounding may differ. The reference max only ever
//  grows; a fully masked row keeps -FLT_MAX and its P is 0.
// QK of slot slot: grouped by chunk, and inside a group the mmacs of the different
// token groups write to different accumulators.
// For a paired slot the caller reads the Q fragment per chunk pair, shared by the
// two adjacent slots, so the LDS read volume for Q per page matches the unpaired
// case.
template <int Mloop, int HEAD_SIZE_V>
__device__ __forceinline__ void pv_fp8_tile_f16(const uint32_t raw[4][HEAD_SIZE_V / 64],
                                                const half4_v p[Mloop],
                                                float4_t acc_o[Mloop][HEAD_SIZE_V / 16])
{
    using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
    constexpr int CH = HEAD_SIZE_V / 16;
    #pragma unroll
    for (int q = 0; q < CH; ++q) {
        const int w = q / 4;
        constexpr uint32_t zero = 0x0C;
        const uint32_t b = q % 4;
        // The result bytes are {0, token0, 0, token1}, i.e. two FP16 values.
        const uint32_t sel = zero | (b << 8) | (zero << 16) | ((4 + b) << 24);
        const u32x2 packed = {__builtin_amdgcn_perm(raw[1][w], raw[0][w], sel),
                              __builtin_amdgcn_perm(raw[3][w], raw[2][w], sel)};
        const half4_v v_fragment = __builtin_bit_cast(half4_v, packed);
        #pragma unroll
        for (int m = 0; m < Mloop; ++m) {
            builtin_amdgcn_mmac<half4_v, true>(p[m], v_fragment, acc_o[m][q]);
        }
    }
}

// Each lane writes 16 floats, mapping acc_o's interleaved channels back onto the
// 64-column groups of smem_reduce.
template <int Mloop, int HEAD_SIZE_V>
__device__ __forceinline__ void store_direct_v_acc_group(float *row_ptr, const float4_t acc_o[Mloop][HEAD_SIZE_V / 16],
                                                         int tile_row, int tile_col, int acc_col)
{
    constexpr int CH = HEAD_SIZE_V / 16;
    constexpr int NJ = 16 / CH;
    #pragma unroll
    for (int jj = 0; jj < NJ; ++jj) {
        const int j = tile_col * NJ + jj;
        #pragma unroll
        for (int q4 = 0; q4 < CH / 4; ++q4) {
            const float4_t value = {(acc_o[tile_row][q4 * 4 + 0])[j], (acc_o[tile_row][q4 * 4 + 1])[j],
                                    (acc_o[tile_row][q4 * 4 + 2])[j], (acc_o[tile_row][q4 * 4 + 3])[j]};
            *reinterpret_cast<float4_t *>(row_ptr + CH * acc_col + 4 * CH * jj + 4 * q4) = value;
        }
    }
}

// BF16 Q is written to LDS as FP16 and QK uses FP16 mmac, so decoding K's E5M2 only
// takes a byte shift (BF16 would go through FP32, roughly 1.5 extra VALU per
// element). A power-of-two scale 2^-s is chosen from the block-wide max|Q| so the
// maximum lands in [2^14, 2^15): BF16's 8 significant bits fit inside FP16's 11, and
// the exponent span is checked before converting - too wide a dynamic range keeps
// BF16 QK so the small components do not underflow. Returns 2^s, from which the
// caller restores the softmax scale.
// reduce is LDS outside the Q area, one int per warp; with OVERLAP it may overlap
// the Q area, which costs one extra barrier after the reduction result is read,

template <int HEAD_SIZE_V>
__device__ __forceinline__ int v_fp8_slice_lane_offset(int token_stride, int warp_id)
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    return (16 * warp_id + (lane_id >> 4)) * token_stride + (lane_id & 15) * (HEAD_SIZE_V / 16);
}

template <int HEAD_SIZE_V>
__device__ __forceinline__ void load_v_fp8_slice(buffer_rsrc_t v_page, int lane_offset, int token_stride,
                                                 uint32_t raw[4][HEAD_SIZE_V / 64])
{
    constexpr int NW = HEAD_SIZE_V / 64;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const typename dword_vec<NW>::type value = raw_buffer_load_dwords<NW>(v_page, lane_offset, 4 * j * token_stride);
        if constexpr (NW == 1) {
            raw[j][0] = value;
        } else {
            #pragma unroll
            for (int w = 0; w < NW; ++w) raw[j][w] = value[w];
        }
    }
}

} // namespace bhsd
} // namespace pa_gfx936
#endif

#endif // PAGED_ATTENTION_GFX936_PV_GEMM_H
