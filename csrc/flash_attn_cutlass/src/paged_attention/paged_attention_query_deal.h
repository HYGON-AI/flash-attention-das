// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_QUERY_DEAL_H
#define PAGED_ATTENTION_QUERY_DEAL_H

#include "paged_attention.h"
#include "paged_attention_common.h"

template <typename query_t, bool is_e4m3, int HEAD_SIZE, int NUM_THREADS, int Q_LDS_PAD, int NUM_Q_TILES>
__forceinline__ __device__ void prefetch_q_to_lds_b16_to_b16(const query_t *q,
                                                             query_t *smem_q,
                                                             int num_heads,
                                                             int num_kv_heads,
                                                             int mtp,
                                                             int kv_head_idx,
                                                             int batch_idx,
                                                             int q_stride,
                                                             int q_tile_idx)
{
    using queryx8_t = __attribute__((__vector_size__(8 * sizeof(query_t)))) query_t;

    // Q [num_seqs, seqlen_q, num_q_heads, head_size]
    int tid = threadIdx.x;
    int num_q_heads = num_heads / mtp;
    int num_q_heads_per_kv_head = num_q_heads / num_kv_heads;
    int q_head_idx = num_q_heads_per_kv_head * kv_head_idx;
    const query_t *q_ptr = q + batch_idx * q_stride + q_head_idx * HEAD_SIZE;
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
        *reinterpret_cast<queryx8_t *>(smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) + q_col) =
            *reinterpret_cast<const queryx8_t *>(q_ptr + q_offset);
    }
    __syncthreads();
}

template <typename query_t, bool is_e4m3, int HEAD_SIZE, int NUM_THREADS, int Q_LDS_PAD, int NUM_Q_TILES>
__forceinline__ __device__ void prefetch_q_to_lds_b16_to_b8(const query_t *q,
                                                            uint8_t *smem_q,
                                                            int num_heads,
                                                            int num_kv_heads,
                                                            int mtp,
                                                            int kv_head_idx,
                                                            int batch_idx,
                                                            int q_stride,
                                                            int q_tile_idx)
{
    using queryx8_t = __attribute__((__vector_size__(8 * sizeof(query_t)))) query_t;

    int tid = threadIdx.x;
    int num_q_heads = num_heads / mtp;
    int num_q_heads_per_kv_head = num_q_heads / num_kv_heads;
    int q_head_idx = num_q_heads_per_kv_head * kv_head_idx;
    const query_t *q_ptr = q + batch_idx * q_stride + q_head_idx * HEAD_SIZE;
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

        intx2 packed;
        // qtype = b16
        const queryx8_t v = *reinterpret_cast<const queryx8_t *>(q_ptr + q_offset);
        packed[0] = to_f8_from_f32<is_e4m3>(to_float(v[0]), to_float(v[1]), to_float(v[2]), to_float(v[3]));
        packed[1] = to_f8_from_f32<is_e4m3>(to_float(v[4]), to_float(v[5]), to_float(v[6]), to_float(v[7]));

        *reinterpret_cast<intx2 *>(smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) + q_col) = packed;
    }
    __syncthreads();
    return;
}

template <typename query_t, typename q_lds_t, int HEAD_SIZE, int NUM_THREADS, int Q_LDS_PAD, int NUM_Q_TILES>
__forceinline__ __device__ void prefetch_q_to_lds_b8_to_b16(const query_t *q,
                                                            q_lds_t *smem_q,
                                                            int num_heads,
                                                            int num_kv_heads,
                                                            int mtp,
                                                            int kv_head_idx,
                                                            int batch_idx,
                                                            int q_stride,
                                                            int q_tile_idx)
{
    static_assert(sizeof(query_t) == sizeof(uint8_t) && sizeof(q_lds_t) == sizeof(uint16_t));
    using q_ldsx8_t = __attribute__((__vector_size__(8 * sizeof(q_lds_t)))) q_lds_t;

    // Q [num_seqs, seqlen_q, num_q_heads, head_size]
    int tid = threadIdx.x;
    int num_q_heads = num_heads / mtp;
    int num_q_heads_per_kv_head = num_q_heads / num_kv_heads;
    int q_head_idx = num_q_heads_per_kv_head * kv_head_idx;
    const query_t *q_ptr = q + batch_idx * q_stride + q_head_idx * HEAD_SIZE;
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

        const auto raw = *reinterpret_cast<const uint8x8_t *>(q_ptr + q_offset);
        *reinterpret_cast<q_ldsx8_t *>(smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) + q_col) =
            decode_fp8x8_to_b16x8<q_ldsx8_t, q_lds_t, false>(raw);
    }
    __syncthreads();
}

template <typename query_t, bool is_e4m3, int HEAD_SIZE, int NUM_THREADS, int Q_LDS_PAD, int NUM_Q_TILES>
__forceinline__ __device__ void prefetch_q_to_lds_b8_to_b8(const query_t *q,
                                                           uint8_t *smem_q,
                                                           int num_heads,
                                                           int num_kv_heads,
                                                           int mtp,
                                                           int kv_head_idx,
                                                           int batch_idx,
                                                           int q_stride,
                                                           int q_tile_idx)
{
    int tid = threadIdx.x;
    int num_q_heads = num_heads / mtp;
    int num_q_heads_per_kv_head = num_q_heads / num_kv_heads;
    int q_head_idx = num_q_heads_per_kv_head * kv_head_idx;
    const query_t *q_ptr = q + batch_idx * q_stride + q_head_idx * HEAD_SIZE;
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

        intx2 packed;
        packed = *reinterpret_cast<const intx2 *>(q_ptr + q_offset);

        *reinterpret_cast<intx2 *>(smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) + q_col) = packed;
    }
    __syncthreads();
    return;
}


// -------------------------------------------------------------------------
// arch native path: the QStage pipeline and load_q_fp8_chunk
// -------------------------------------------------------------------------

// What the arch native implementations need but the generic part above does not
// provide: QStage with its issue/commit pipeline, and load_q_fp8_chunk. The arch
// code never touches the prefetch_q_to_lds_* family.



#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
// ---------------------------------------------------------------------------
// gfx936 direct page path: helpers that do not depend on the KV layout.
// Addressing of V, the PV tile and the epilogue stay in the layout headers.
// ---------------------------------------------------------------------------

// Q prefetch is split into issue and LDS-write, with the first page's K/V load
// issued in between.
template <typename scalarx8_t, int HEAD_SIZE, int NUM_THREADS, int MAX_ROWS>
struct QStage {
    static constexpr int ITERS = DIVIDE_ROUND_UP(MAX_ROWS * HEAD_SIZE, NUM_THREADS * 8);
    scalarx8_t data[ITERS];
};

// rows_begin/rows_count are the Q rows this block handles; the row index spans
// both the seqlen_q and the q-head dimension.
template <typename scalarx8_t, typename scalar_t, int HEAD_SIZE, int NUM_THREADS, int MAX_ROWS>
__device__ __forceinline__ void issue_q_stage(QStage<scalarx8_t, HEAD_SIZE, NUM_THREADS, MAX_ROWS> &stage,
                                              const scalar_t *q, int num_heads, int num_kv_heads, int mtp,
                                              int kv_head_idx, int batch_idx, int q_stride,
                                              int rows_begin, int rows_count)
{
    const int num_q_heads = num_heads / mtp;
    const int num_q_heads_per_kv_head = num_q_heads / num_kv_heads;
    const scalar_t *q_ptr = q + batch_idx * q_stride + num_q_heads_per_kv_head * kv_head_idx * HEAD_SIZE;
    const int q_seqlen_stride = num_q_heads * HEAD_SIZE;
    const int q_seqlen_data_num = num_q_heads_per_kv_head * HEAD_SIZE;
    // The load stays outside the branch so the compiler can wait on Q alone and
    // not on the K/V issued afterwards; surplus lanes re-read the last 8 elements.
    const int q_elems = rows_count * HEAD_SIZE;
    #pragma unroll
    for (int it = 0; it < stage.ITERS; ++it) {
        const int local_i = MIN_T((it * NUM_THREADS + static_cast<int>(threadIdx.x)) * 8, q_elems - 8);
        const int i = rows_begin * HEAD_SIZE + local_i;
        const int q_offset = (i / q_seqlen_data_num) * q_seqlen_stride + i % q_seqlen_data_num;
        stage.data[it] = *reinterpret_cast<const scalarx8_t *>(q_ptr + q_offset);
    }
}

template <typename scalarx8_t, typename scalar_t, int HEAD_SIZE, int NUM_THREADS, int MAX_ROWS, int Q_LDS_PAD>
__device__ __forceinline__ void commit_q_stage(const QStage<scalarx8_t, HEAD_SIZE, NUM_THREADS, MAX_ROWS> &stage,
                                               scalar_t *smem_q, int rows_count)
{
    #pragma unroll
    for (int it = 0; it < stage.ITERS; ++it) {
        const int local_i = (it * NUM_THREADS + threadIdx.x) * 8;
        if (local_i < rows_count * HEAD_SIZE) {
            *reinterpret_cast<scalarx8_t *>(smem_q + (local_i / HEAD_SIZE) * (HEAD_SIZE + Q_LDS_PAD) + local_i % HEAD_SIZE) =
                stage.data[it];
        }
    }
    lds_barrier();
}

template <typename scalarx8_t, typename scalar_t, int HEAD_SIZE, int NUM_THREADS, int MAX_ROWS, int Q_LDS_PAD, bool OVERLAP = false>
__device__ __forceinline__ float commit_q_stage_fp16(const QStage<scalarx8_t, HEAD_SIZE, NUM_THREADS, MAX_ROWS> &stage,
                                                     _Float16 *smem_q, int rows_count, uint32_t *reduce)
{
    // BF16 values are stored as uint16_t here. A scalar bit_cast of a vector
    // element is redundant and miscompiled by this DTK Clang frontend.
    static_assert(std::is_same<scalar_t, uint16_t>::value,
                  "BF16 Q range analysis requires uint16_t storage");
    using half8_v = __attribute__((__vector_size__(8 * sizeof(_Float16)))) _Float16;
    constexpr int NUM_WARPS = NUM_THREADS / WARP_SIZE;
    uint32_t max_bits = 0, min_bits = 0x7fffu;
    #pragma unroll
    for (int it = 0; it < stage.ITERS; ++it) {
        const int local_i = (it * NUM_THREADS + threadIdx.x) * 8;
        if (local_i < rows_count * HEAD_SIZE) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t bits = static_cast<uint32_t>(stage.data[it][e]) & 0x7fffu;
                max_bits = MAX_T(max_bits, bits);
                if (bits != 0) min_bits = MIN_T(min_bits, bits);
            }
        }
    }
    #pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask /= 2) {
        max_bits = MAX_T(max_bits, static_cast<uint32_t>(__shfl_xor(static_cast<int>(max_bits), mask)));
        min_bits = MIN_T(min_bits, static_cast<uint32_t>(__shfl_xor(static_cast<int>(min_bits), mask)));
    }
    if (threadIdx.x % WARP_SIZE == 0) {
        reduce[threadIdx.x / WARP_SIZE] = max_bits;
        reduce[NUM_WARPS + threadIdx.x / WARP_SIZE] = min_bits;
    }
    lds_barrier();
    #pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) {
        max_bits = MAX_T(max_bits, reduce[w]);
        min_bits = MIN_T(min_bits, reduce[NUM_WARPS + w]);
    }
    // When the reduction area overlaps the Q area, Q is written only after every
    // warp has read the reduction result.
    if constexpr (OVERLAP) lds_barrier();
    if (max_bits != 0 && ((max_bits >> 7) == 255 || (max_bits >> 7) - (min_bits >> 7) > 31)) {
        #pragma unroll
        for (int it = 0; it < stage.ITERS; ++it) {
            const int local_i = (it * NUM_THREADS + threadIdx.x) * 8;
            if (local_i < rows_count * HEAD_SIZE) {
                *reinterpret_cast<scalarx8_t *>(smem_q + (local_i / HEAD_SIZE) * (HEAD_SIZE + Q_LDS_PAD) + local_i % HEAD_SIZE) = stage.data[it];
            }
        }
        lds_barrier();
        return -1.0f; // BF16 QK inside the same direct optimized kernel.
    }
    // BF16 exponent including the bias of 127; an all-zero Q is left unscaled.
    const int exponent = static_cast<int>(max_bits >> 7);
    const int shift = max_bits == 0 ? 0 : MIN_T(MAX_T(exponent - 127 - 14, -126), 113);
    const float q_mul = __builtin_bit_cast(float, static_cast<uint32_t>(127 - shift) << 23);
    #pragma unroll
    for (int it = 0; it < stage.ITERS; ++it) {
        const int local_i = (it * NUM_THREADS + threadIdx.x) * 8;
        if (local_i < rows_count * HEAD_SIZE) {
            half8_v h;
            #pragma unroll
            for (int e = 0; e < 8; ++e) h[e] = static_cast<_Float16>(to_float(stage.data[it][e]) * q_mul);
            *reinterpret_cast<half8_v *>(smem_q + (local_i / HEAD_SIZE) * (HEAD_SIZE + Q_LDS_PAD) + local_i % HEAD_SIZE) = h;
        }
    }
    lds_barrier();
    return __builtin_bit_cast(float, static_cast<uint32_t>(127 + shift) << 23);
}

// Read one 64-channel chunk of the Q slice.
template <typename scalarx8_t, typename scalar_t, int Mloop, int HEAD_SIZE, int Q_LDS_PAD>
__device__ __forceinline__ void load_q_fp8_chunk(const scalar_t *smem_q, int chunk, int seqlen_q_per_kv_head,
                                                 scalarx8_t q_fragment[Mloop][2])
{
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int q_s2r_row = lane_id & 15;
    const int q_s2r_col = lane_id >> 4;
    #pragma unroll
    for (int m = 0; m < Mloop; ++m) {
        const int q_row = m * 16 + q_s2r_row;
        const scalar_t *q_src = smem_q + q_row * (HEAD_SIZE + Q_LDS_PAD) + chunk * 64 + q_s2r_col * 16;
        if (q_row < seqlen_q_per_kv_head) {
            q_fragment[m][0] = *reinterpret_cast<const scalarx8_t *>(q_src);
            q_fragment[m][1] = *reinterpret_cast<const scalarx8_t *>(q_src + 8);
        } else {
            q_fragment[m][0] = scalarx8_t{0, 0, 0, 0, 0, 0, 0, 0};
            q_fragment[m][1] = scalarx8_t{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }
}
#endif // !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)

#endif // PAGED_ATTENTION_QUERY_DEAL_H