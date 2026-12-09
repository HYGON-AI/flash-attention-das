// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once // prepare for prefetch V in qk gemm
#include "intrinsic.h"
#include "utils.h"

template <typename InputElement, typename ComputeElement>
struct FwdInputPipeline {
    static constexpr bool kUseCompactLds = false;
};

template <>
struct FwdInputPipeline<fp8_e5m2, BFloat16> {
    static constexpr bool kUseCompactLds = true;
};

// E5M2 and FP16 share sign/exponent/mantissa positions. Expand two bytes into FP16 words, convert to FP32, and retain
// the high BF16 words. Finite E5M2 values are exact in BF16; FP16 NaNs remain BF16 NaNs without payload canonicalizing.
__forceinline__ __device__ uint32_t e5m2x2_to_bf16x2(uint16_t input) {
    const uint32_t half2_bits =
        (static_cast<uint32_t>(input & 0x00ffu) << 8) | (static_cast<uint32_t>(input & 0xff00u) << 16);
    float value0;
    float value1;
    asm volatile("v_cvt_f32_f16_e32 %0 %2\n"
                 "v_cvt_f32_f16_sdwa %1 %2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1\n"
                 : "=&v"(value0), "=&v"(value1)
                 : "v"(half2_bits));
    return (__builtin_bit_cast(uint32_t, value0) >> 16) | (__builtin_bit_cast(uint32_t, value1) & 0xffff0000u);
}

template <typename ComputeElement>
__forceinline__ __device__ void fp8_buffer_load_16_raw_lds(ComputeElement *const shared_addr,
                                                           const vec4_uint global_addr, const int lds_tile_offset,
                                                           const int gv_offset_s, const int gv_offset_v) {
    static_assert(std::is_same_v<ComputeElement, BFloat16>);
    const int lds_addr = reinterpret_cast<size_t>(shared_addr + lds_tile_offset);
    asm volatile("s_mov_b32 m0, %1\n\t"
                 "buffer_load_dwordx4 %0, %2, %3, offen offset:0, lds\n"
                 :
                 : "v"(gv_offset_v), "s"(lds_addr), "s"(global_addr), "s"(gv_offset_s)
                 : "memory");
}

template <int WarpCount, bool Padded, typename ComputeElement>
__forceinline__ __device__ void
mixed_prefill_buffer_load_32x32_raw_lds(ComputeElement *const shared_addr, const vec4_uint global_addr,
                                        const int lds_tile_offset, const int gv_offset_s, const int sequence_base,
                                        const int sequence_stride, const int max_sequence_offset, const int warp_id) {
    static_assert(std::is_same_v<ComputeElement, BFloat16>);
    static_assert(WarpCount == 1 || WarpCount == 2 || WarpCount == 4);
    constexpr int kWaveSize = 64;
    const int lane_id = threadIdx.x & (kWaveSize - 1);

    // One full wave owns the complete 32x32 tile: 64 lanes each transfer 16 FP8 values (128 bits).
    if (warp_id == 0) {
        const int sequence = min(sequence_base + (lane_id >> 1), max_sequence_offset - 1);
        const int head_dim = (lane_id & 1) * 16;
        auto *const raw_tile =
            reinterpret_cast<ComputeElement *>(reinterpret_cast<uint8_t *>(shared_addr) + lds_tile_offset);
        fp8_buffer_load_16_raw_lds(raw_tile, global_addr, 0, gv_offset_s, sequence * sequence_stride + head_dim);
    }
}

template <bool CrossWave, typename ComputeElement>
__forceinline__ __device__ void mixed_prefill_raw_lds_v_to_bf16_regs(ComputeElement *const shared_addr,
                                                                     const int lds_tile_offset,
                                                                     union_vec2_f16x2<ComputeElement> output[4]) {
    static_assert(std::is_same_v<ComputeElement, BFloat16>);
    if constexpr (CrossWave) {
        __syncthreads();
    }

    constexpr int kRawRowBytes = 32;
    const int lane_id = threadIdx.x & 63;
    const int row_base = (lane_id >> 5) * 4 + ((lane_id >> 4) & 1) * 2;
    const int col_byte = (lane_id & 15) * 2;
    const int tile_addr = reinterpret_cast<size_t>(shared_addr) + lds_tile_offset;
    uint32_t raw[4][2];

#pragma unroll
    for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
        const int row = row_base + vec_idx * 8;
        inline_ds_read_b16_no_wait_bytes(tile_addr + row * kRawRowBytes + col_byte, raw[vec_idx][0]);
        inline_ds_read_b16_no_wait_bytes(tile_addr + (row + 1) * kRawRowBytes + col_byte, raw[vec_idx][1]);
    }
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)\n" : : : "memory");
    __builtin_amdgcn_sched_barrier(0);

#pragma unroll
    for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
        output[vec_idx].i32[0] = e5m2x2_to_bf16x2(static_cast<uint16_t>(raw[vec_idx][0]));
        output[vec_idx].i32[1] = e5m2x2_to_bf16x2(static_cast<uint16_t>(raw[vec_idx][1]));
    }
}

template <bool CrossWave, typename ComputeElement>
__forceinline__ __device__ void mixed_prefill_raw_lds_v_issue(ComputeElement *const shared_addr,
                                                              const int lds_tile_offset,
                                                              union_vec2_f16x2<ComputeElement> output[4]) {
    static_assert(std::is_same_v<ComputeElement, BFloat16>);
    if constexpr (CrossWave) {
        __syncthreads();
    }

    constexpr int kRawRowBytes = 32;
    const int lane_id = threadIdx.x & 63;
    const int row_base = (lane_id >> 5) * 4 + ((lane_id >> 4) & 1) * 2;
    const int col_byte = (lane_id & 15) * 2;
    const int tile_addr = reinterpret_cast<size_t>(shared_addr) + lds_tile_offset;

#pragma unroll
    for (int vec_idx = 0; vec_idx < 4; ++vec_idx) {
        const int row = row_base + vec_idx * 8;
        inline_ds_read_b16_no_wait_bytes(tile_addr + row * kRawRowBytes + col_byte, output[vec_idx].i32[0]);
        inline_ds_read_b16_no_wait_bytes(tile_addr + (row + 1) * kRawRowBytes + col_byte, output[vec_idx].i32[1]);
    }
}

template <int Half, typename ComputeElement>
__forceinline__ __device__ void mixed_prefill_raw_v_cast_half(union_vec2_f16x2<ComputeElement> output[4]) {
    static_assert(std::is_same_v<ComputeElement, BFloat16>);
    static_assert(Half == 0 || Half == 1);
    constexpr int kVecBegin = Half * 2;
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int vec_idx = kVecBegin; vec_idx < kVecBegin + 2; ++vec_idx) {
        output[vec_idx].i32[0] = e5m2x2_to_bf16x2(static_cast<uint16_t>(output[vec_idx].i32[0]));
        output[vec_idx].i32[1] = e5m2x2_to_bf16x2(static_cast<uint16_t>(output[vec_idx].i32[1]));
    }
    __builtin_amdgcn_sched_barrier(0);
}


template<int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N, int stage_id,
         typename Element, bool Is_even_MN, int STAGES=2, typename InputElement=Element>
__forceinline__ __device__ void  prefetch_v_to_lds(
        vec4_uint gV,
        Element* v_lds,
        int WARP_ID,
        int seqlen_v_stride,
        int max_seq_kv_offset=-1) {
    constexpr int  WARP_NUM       = kBlockM * kBlockN / (WARP_M * WARP_N);
    constexpr bool IS_HEADDIM_128 = (kHeadDim == 128 and kHeadDimV == 128) or (kHeadDim == 64 and kHeadDimV == 64);

    if constexpr (FwdInputPipeline<InputElement, Element>::kUseCompactLds) {
        static_assert(std::is_same_v<Element, BFloat16>);
        static_assert(kBlockN == 32 && WARP_N == 32);
        constexpr int kTileElements = 32 * 32;
        const int stage_base = stage_id * STAGES;
        mixed_prefill_buffer_load_32x32_raw_lds<WARP_NUM, false>(v_lds, gV, stage_base * kTileElements, 0, 0,
                                                                seqlen_v_stride, max_seq_kv_offset, WARP_ID);
        if constexpr (IS_HEADDIM_128) {
            mixed_prefill_buffer_load_32x32_raw_lds<WARP_NUM, false>(v_lds, gV, (stage_base + 1) * kTileElements, 0, 32,
                                                                    seqlen_v_stride, max_seq_kv_offset, WARP_ID);
        }
        __builtin_amdgcn_sched_barrier(0);
        return;
    }

    // 预先计算一些公共表达式
    int lane_id       = threadIdx.x & 63;
    int laneid_shfl_2 = lane_id >> 2; // 0 ~ 15, 4 个线程读取一行
    int laneid_shfl_3 = lane_id >> 3; // 0 ~ 7,  8 个线程读取一行
    int laneid_shfl_4 = lane_id >> 4; // 0 ~ 3,  16 个线程读取一行
    int laneid_shfl_5 = lane_id >> 5; // 0 ~ 1,  lds 读取时, 8x32的数据按照线程 [0, 16, 0, 16, 32, 48, 32, 48] 来读取, 每 32 个线程读取一个 4x32

#if defined(USE_BUFFER_LOAD_DWORDX4)
    // 对于 headdim 128 而言, 2 组 32x32 可以写成 4 个 warp 分别读取 8 个 half, 即 4x64x8, 可以使用 buffer_load_dwordx4
    // 对于其他 headdim 而言, 暂不做那么激进的优化, 只有 1 组 32x32, 最多用 buffer_load_dwordx2
    constexpr int WARP_K             = 32;
    constexpr int READ_ONCE_LINES    = IS_HEADDIM_128 ? 16: 8;                    // 一个 warp 一次读几行数据, loadx2, 每行 32 个元素需要 32 / (4) = 8 个线程
    constexpr int READ_ONCE_COUNT    = READ_ONCE_LINES * 32;                      // 一个 warp 一次 load 多少数据
    constexpr int V_LDS_LOAD_NUM     = IS_HEADDIM_128 ? (2 * kBlockN * WARP_K/*对于非 headdim128 结尾的选项这里需要填 1, 一次只取 1 个 32x32 块*/) / READ_ONCE_COUNT: (kBlockN * WARP_K) / READ_ONCE_COUNT; // 整个 workgroup 要发多少 load 指令
    constexpr int V_LOAD_REQUESTS    = V_LDS_LOAD_NUM / WARP_NUM;                 // 每个 warp 要发多少 load 指令
    constexpr int READ_ELEMENT_COUNT = IS_HEADDIM_128 ? 8: 4;                     // 每个线程一次读取几个 half
    int v_lane_headdim_n_idx         = IS_HEADDIM_128 ? lane_id & 3: lane_id & 7; // 当前 lane 负责这个 warp 的第几个 dwordx4 或者 dwordx2
    // 为了解决 ds_read2_b32 的 bank 冲突, 需要交换 0-15 线程的一些读取地址, 4 个线程为一组 (0, 1, 2, 3 ---> 0, 2, 1, 3 的写入位置, 从而满足 ds_read2_b32 offset32 的要求)
    // 非 headdim 的话, 则交换 0-7 线程的一些读取地址, 4 个线程为一组
    int base                         = IS_HEADDIM_128 ? (laneid_shfl_2 & 0xc): (laneid_shfl_3 & 0x4); // 第几个4线程组的最小id
    int tail                         = IS_HEADDIM_128 ? (laneid_shfl_2 & 0x3): (laneid_shfl_3 & 0x3); // 线程组中的第几个线程
    int v_lane_seq_k_idx             = base + (tail & 1) * 2 + (tail >> 1);
    int v_ds_read_offset             = (laneid_shfl_5 * 4 + (laneid_shfl_4 & 1)) * 32 + (lane_id & 15) * 2; // 一次读写 8x32, 0-31 线程读取前面 4x32, 32-63 读取后面 4x32, 4x32按照线程 [0, 16, 0, 16] 这种方式来读取
    auto BUFFER_LOAD_FUNC            = IS_HEADDIM_128 ? &inline_buffer_load_dwordx4_lds<Element, 2>: &inline_buffer_load_dwordx2_lds<Element, 2>;
#else
    constexpr int WARP_K             = 32;
    constexpr int READ_ONCE_LINES    = 4;
    constexpr int READ_ONCE_COUNT    = READ_ONCE_LINES * 32;
    constexpr int V_LDS_LOAD_NUM     = (kBlockN * WARP_K) / READ_ONCE_COUNT;
    constexpr int V_LOAD_REQUESTS    = V_LDS_LOAD_NUM / WARP_NUM;
    constexpr int READ_ELEMENT_COUNT = 2;
    int v_lane_headdim_n_idx         = lane_id & 15;
    int v_lane_seq_k_idx             = (laneid_shfl_4 & 1) * 2 + laneid_shfl_5; // 0, 1, 2, 3 ---> 0, 2, 1, 3
    int v_ds_read_offset             = (laneid_shfl_5 * 4 + (laneid_shfl_4 & 1)) * 32 + v_lane_headdim_n_idx * 2; // 一次读写 8x32, 0-31 线程读取前面 4x32, 32-63 读取后面 4x32, 4x32按照线程 [0, 16, 0, 16] 这种方式来读取
    auto BUFFER_LOAD_FUNC            = &inline_buffer_load_dword_lds<Element, 2>;
#endif

    int n_loop = 0;
    int v_block_buffer_load_global_offset = n_loop * kBlockN;
    for(int load = 0, warp_loop = WARP_ID; load < V_LOAD_REQUESTS; warp_loop += WARP_NUM, ++load) {
        int v_warp_buffer_load_k_id = warp_loop / (kBlockN / 32);
        int s_offset = v_block_buffer_load_global_offset / 2;
        int seqlen_pos = v_lane_seq_k_idx + v_warp_buffer_load_k_id * READ_ONCE_LINES;
        if constexpr (not Is_even_MN) {
            seqlen_pos = min(seqlen_pos, max_seq_kv_offset - 1);
        }
        int v_offset = (v_lane_headdim_n_idx * READ_ELEMENT_COUNT + seqlen_pos * seqlen_v_stride) / 2;
        int v_lds_offset = v_warp_buffer_load_k_id * READ_ONCE_COUNT / 2;
        BUFFER_LOAD_FUNC(v_lds + (stage_id * STAGES) * WARP_K * kBlockN, gV, v_lds_offset, s_offset, v_offset);
    }
    __builtin_amdgcn_sched_barrier(0);
    if (IS_HEADDIM_128) {
    #if !defined(USE_BUFFER_LOAD_DWORDX4)
    // for ZD, double prefetch bring degradation; for BMZ, may bring improvement
        int n_loop = 0;
        for(int load = 0, warp_loop = WARP_ID; load < V_LOAD_REQUESTS; warp_loop += WARP_NUM, ++load) {
            int v_warp_buffer_load_k_id = warp_loop / (kBlockN / 32);
            int s_offset = v_block_buffer_load_global_offset / 2;
            int seqlen_pos = v_lane_seq_k_idx + v_warp_buffer_load_k_id * READ_ONCE_LINES + WARP_K;
            if constexpr (not Is_even_MN) {
                seqlen_pos = min(seqlen_pos, max_seq_kv_offset - 1);
            }
            int v_offset = (v_lane_headdim_n_idx * READ_ELEMENT_COUNT + seqlen_pos * seqlen_v_stride) / 2;
            int v_lds_offset = v_warp_buffer_load_k_id * READ_ONCE_COUNT / 2;
            BUFFER_LOAD_FUNC(v_lds + (stage_id * STAGES + 1) * WARP_K * kBlockN, gV, v_lds_offset, s_offset, v_offset);
        }
        __builtin_amdgcn_sched_barrier(0);
    #endif
    }
}

// Stage one 32-key V slice; each 32x32 tile uses two dwordx4 requests.
// PlainKeyOrder=true: [key16][head32] for matrix loads.
// PlainKeyOrder=false: rotated four-key groups for ds_read2 + v_perm.
template<int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N, int stage_id,
         typename Element, bool Is_even_MN, int STAGES=2, typename InputElement=Element,
         bool PlainKeyOrder=false, int PhysicalHeadDimV=kHeadDimV>
__forceinline__ __device__ void prefetch_v_to_lds_gfx936(
        vec4_uint gV,
        Element* v_lds,
        int WARP_ID,
        int seqlen_v_stride,
        int max_seq_kv_offset=-1) {
    
    static_assert(WARP_N == 32, "gfx936 V prefetch expects a 32-key warp tile");
    static_assert(kBlockM % WARP_M == 0);
    static_assert(kBlockN >= 32 && kBlockN % 32 == 0);
    static_assert(kHeadDimV >= 32 && kHeadDimV % 32 == 0);
    static_assert(sizeof(Element) == 2);
    static_assert(!FwdInputPipeline<InputElement, Element>::kUseCompactLds);

    static_assert(PhysicalHeadDimV >= 32 && PhysicalHeadDimV <= kHeadDimV);
    static_assert(PhysicalHeadDimV % 8 == 0);
    constexpr int WARP_NUM = kBlockM / WARP_M;
    constexpr int kVSliceKeys = 32;
    constexpr int kVTileElements = kVSliceKeys * 32;
    constexpr int kVTiles = kHeadDimV / 32;
    constexpr int kLoadsPerVTile = 2;
    constexpr int kTotalLoads = kVTiles * kLoadsPerVTile;
    constexpr bool kEvenWaveLoads = (kTotalLoads % WARP_NUM == 0);
    constexpr int kLoadsPerWave = (kTotalLoads + WARP_NUM - 1) / WARP_NUM;
    // One stage holds kVTiles * kVTileElements = 32 * kHeadDimV halves.
    static_assert(kVTileElements == kVSliceKeys * 32);

    const int lane_id = threadIdx.x & 63;
    const int lane_token_plain = (lane_id >> 2);
    // const int lane_token = (lane_token_shuffle & 3) + (lane_token_shuffle >> 2) * 8;
    int lane_token;
    // Each dwordx4 request covers 16 keys x 32 head dims.
    #pragma unroll
    for (int load_i = 0; load_i < kLoadsPerWave; ++load_i) {
        const int load_idx = WARP_ID + load_i * WARP_NUM;
        if constexpr (!kEvenWaveLoads) {
            if (load_idx >= kTotalLoads) {
                continue;
            }
        }
        const int head_tile = (load_idx >> 1);
        const int row_half = (load_idx & 1);
        // const int row_slot = lane_id >> 2;


        int seqlen_pos;
        if constexpr (PlainKeyOrder) {
            // Matrix loads require unrotated [key16][head32] order.
            lane_token = (lane_token_plain & 3) + (lane_token_plain >> 2) * 8;
        } else {
            // 4-key group rotation that keeps ds_read2_b32 conflict free.
            const int lane_token_shuffle = (lane_token_plain >> 2) + ((lane_token_plain & 3) << 2);
            lane_token = (lane_token_shuffle & 3) + (lane_token_shuffle >> 2) * 8;
        }
        seqlen_pos = row_half * 4 + lane_token;
        int head_offset = head_tile * 32 + (lane_id & 3) * 8;
        // Invalid output columns are discarded; in-head placeholders need no V zeroing.
        if constexpr (PhysicalHeadDimV < kHeadDimV) head_offset = min(head_offset, PhysicalHeadDimV - 8);
        int lds_offset = head_tile * kVTileElements + row_half * (32 * 16);

        if constexpr (not Is_even_MN) {
            seqlen_pos = min(seqlen_pos, max_seq_kv_offset - 1);
        }

        const int offset_v = seqlen_pos * seqlen_v_stride + head_offset;
        inline_buffer_load_dwordx4_lds<Element, 1>(v_lds, gV, lds_offset, 0, offset_v);
    }
    __builtin_amdgcn_sched_barrier(0);
}

template<int kHeadDim, int kHeadDimV, int kBlockM, int kBlockN, int kBlockK, int WARP_M, int WARP_N,
         int STAGES, int STEP, typename Element, bool Is_even_MN, typename InputElement=Element,
         bool PlainKeyOrder=false, int PhysicalHeadDimV=kHeadDimV>
__forceinline__ __device__ void issue_v_slice_gfx936(
        vec4_uint& gV,
        Element* v_lds_stage,
        int WARP_ID,
        int seqlen_v_stride,
        int max_seq_kv_offset=-1) {
    static_assert(STEP >= 0);
    constexpr int kVSliceKeys = 32;

    // max_seq_kv_offset is the remaining key count at the destination slice.
    if constexpr (!Is_even_MN) {
        if (max_seq_kv_offset <= 0) {
            return;
        }
    }
    if constexpr (STEP > 0) {
        *(uint64_t*)&gV += STEP * kVSliceKeys * seqlen_v_stride * sizeof(Element);
    }

    if constexpr (Is_even_MN) {
        prefetch_v_to_lds_gfx936<kHeadDim, kHeadDimV, kBlockM, kBlockN, kBlockK, WARP_M, WARP_N, 0, Element, Is_even_MN, STAGES, InputElement, PlainKeyOrder, PhysicalHeadDimV>(
            gV, v_lds_stage, WARP_ID, seqlen_v_stride);
    } else {
        const int limit = max_seq_kv_offset < kVSliceKeys ? max_seq_kv_offset : kVSliceKeys;
        prefetch_v_to_lds_gfx936<kHeadDim, kHeadDimV, kBlockM, kBlockN, kBlockK, WARP_M, WARP_N, 0, Element, Is_even_MN, STAGES, InputElement, PlainKeyOrder, PhysicalHeadDimV>(
            gV, v_lds_stage, WARP_ID, seqlen_v_stride, limit);
    }
}

template<int kHeadDimV, int kBlockN, int WARP_NUM, int WARP_N, typename Element, bool Is_even_MN>
__forceinline__ __device__ void prefetch_v_to_lds_hdim16(
        vec4_uint gV,
        Element* v_lds,
        int WARP_ID,
        int seqlen_v_stride,
        int max_seq_kv_offset=-1) {
    static_assert(WARP_N == 32, "hdim16 V prefetch expects a 32-key warp tile");
    static_assert(kBlockN % WARP_N == 0, "kBlockN must be divisible by WARP_N");

    if constexpr (kHeadDimV == 16) {
        // buffer_load_lds writes one contiguous 4-half chunk per lane.
        // Rotate the key by its 4-dim group so PV can use four conflict-free
        // ds_read_u16 instructions instead of cross-lane permutations.
        constexpr int kVLdsRowStride = kHeadDimV;
        constexpr int kNTiles = kBlockN / WARP_N;
        constexpr int kRowsPerLoad = 16;
        constexpr int kLoadsPerNTile = WARP_N * kHeadDimV / (64 * 4); // 2
        static_assert(WARP_N * kHeadDimV % (64 * 4) == 0);
        static_assert(kLoadsPerNTile * kRowsPerLoad == WARP_N);
        constexpr int kTotalLoads = kNTiles * kLoadsPerNTile;

        const int lane_id = threadIdx.x & 63;
        const int lane_id_shfr_2 = (lane_id >> 2);
        const int lane_seq_offset = ((lane_id_shfr_2 >> 2) + (lane_id_shfr_2 & 3) * 4);
        const int lane_head_offset = (lane_id & 3) * 4;

        // Distribute individual load requests across warps. When WARP_NUM
        // exceeds kTotalLoads, the remaining warps intentionally issue no loads.
        for (int load_idx = WARP_ID; load_idx < kTotalLoads; load_idx += WARP_NUM) {
            const int n_tile = load_idx / kLoadsPerNTile;
            const int load_id = load_idx - n_tile * kLoadsPerNTile;
            const int row_offset = load_id * kRowsPerLoad;
            int seqlen_pos = n_tile * WARP_N + row_offset + lane_seq_offset;
            if constexpr (not Is_even_MN) {
                seqlen_pos = min(seqlen_pos, max_seq_kv_offset - 1);
            }
            const int offset_v = seqlen_pos * seqlen_v_stride + lane_head_offset;
            const int lds_offset = n_tile * WARP_N * kVLdsRowStride + row_offset * kVLdsRowStride;
            inline_buffer_load_dwordx2_lds<Element, 1>(v_lds, gV, lds_offset, 0, offset_v);
        }
        __builtin_amdgcn_sched_barrier(0);
    } else {
        // TODO(large-head-dim): keep the warp's N tile fixed and extend the
        // load requests along the head-dimension direction instead.
        static_assert(kHeadDimV == 16, "large-head-dim V prefetch is not implemented");
    }
}
