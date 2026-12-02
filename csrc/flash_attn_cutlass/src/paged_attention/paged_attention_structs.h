// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_STRUCTS_H
#define PAGED_ATTENTION_STRUCTS_H

#include <type_traits>

#include "paged_attention.h"
#include "paged_attention_macros.h"

namespace pa_simple
{
// Computation tiles stay at 64 tokens for both supported physical page sizes.
constexpr int kPageSize = 64;

template <typename T, typename U> __host__ __device__ constexpr auto ceil_div(T n, U divisor)
{
    return n / divisor + (n % divisor != 0);
}
struct Window
{
    int left, right;

    // The earliest query determines the first page that any query can see.
    __device__ int first_page(int seq_len, int mtp) const
    {
        if (left < 0)
            return 0;
        const int64_t first_token = int64_t(seq_len) - mtp - left;
        return first_token > 0 ? int(first_token / kPageSize) : 0;
    }
};
} // namespace pa_simple

struct Paged_attention_params
{
    void *__restrict__ out_ptr;
    void *__restrict__ out_tmp;
    void *__restrict__ query_ptr;
    void *__restrict__ key_cache_ptr;
    void *__restrict__ value_cache_ptr;
    int num_heads;
    int num_kv_heads;
    int *__restrict__ block_tables_ptr;
    int *__restrict__ seq_lens_ptr;
    int max_num_blocks_per_seq;
    void *__restrict__ alibi_slopes_ptr;
    int q_stride;
    int k_block_stride;
    int v_block_stride;
    int balanced_seq_len_tile;
    void *__restrict__ s_aux_ptr;
    int mtp;

    int batch;
    int reuse_kv;
    bool print_param;
    bool sink_per_head;

    // --- Required by the dispatch of the arch native paths (92a / 936 / 938) ---
    // The generic custom path always scales by 1/sqrt(d) and never reads the
    // scale tensors, which is why these values were not carried here before. The
    // arch native paths need them to decide whether they can take a call (see
    // DefaultScale::matches of each arch).
    float scale;
    const float *q_scale;
    const float *k_scale;
    const float *v_scale;
    // Physical CU count. The arch side derives the partition count of one CTA
    // wave from it; same source as get_nums_simd().
    int num_cus;
    // Partition slots reserved in out_tmp for partial output; the arch side
    // declines when it would need more.
    int workspace_partitions;
    bool use_gfx92a;
    bool use_gfx936;
    bool use_gfx938;

    // Host dispatch metadata. num_heads includes MTP; strides count elements.
    int layout;
    int head_dim_qk;
    int head_dim_v;
    int page_size;
    at::ScalarType out_dtype;
    at::ScalarType query_dtype;
    at::ScalarType cache_dtype;
    int window_size_left;
    int window_size_right; // Effective right boundary: zero for causal calls.
    bool use_simple;
    bool native_fp8;
    int64_t workspace_bytes;
};

template <int HEAD_SIZE_,
          int HEAD_SIZE_V_,
          typename scalar_t_, // out dtype
          typename query_t_,  // query dtype
          typename cache_t_,  // kv dtype
          int REUSE_KV_TIMES_,
          int LAYOUT_,
          bool SINK_ENABLE_,
          bool ALIBI_ENABLE_,
          int NUM_THREADS_,
          int NUM_WARPS_,
          int BLOCK_SIZE_,
          bool is_e4m3_,
          int Q_LDS_PAD_,
          int REDUCE_LDS_PAD_,
          int NUM_Q_TILES_,
          int Q_TILE_>
struct PA_kernel_traits
{
    static constexpr int HEAD_SIZE = HEAD_SIZE_;
    static constexpr int HEAD_SIZE_V = HEAD_SIZE_V_;
    static constexpr int REUSE_KV_TIMES = REUSE_KV_TIMES_;

    static constexpr int LAYOUT = LAYOUT_;
    static constexpr bool SINK_ENABLE = SINK_ENABLE_;
    static constexpr bool ALIBI_ENABLE = ALIBI_ENABLE_;
    static constexpr int NUM_THREADS = NUM_THREADS_;
    static constexpr int NUM_WARPS = NUM_WARPS_;
    static constexpr int BLOCK_SIZE = BLOCK_SIZE_;

    static constexpr bool is_e4m3 = is_e4m3_;
    static constexpr int Q_LDS_PAD = Q_LDS_PAD_;
    static constexpr int REDUCE_LDS_PAD = REDUCE_LDS_PAD_;
    static constexpr int NUM_Q_TILES = NUM_Q_TILES_;
    static constexpr int Q_TILE = Q_TILE_;

    using scalar_t = scalar_t_;
    using query_t = query_t_;
    using cache_t = cache_t_;
};

// E5M2 queries are expanded to the output's 16-bit type for LDS and MMAC.
template <typename Out, typename Query, bool IsE4M3>
using PA_query_compute_t = std::conditional_t<!IsE4M3 && sizeof(Query) == sizeof(uint8_t), Out, Query>;

template <typename Kernel_traits> struct PA_kernel_config
{
    using Traits = Kernel_traits;
    static constexpr bool IS_CUSTOM = Traits::LAYOUT == PA_LAYOUT_CUSTOM;
    static constexpr bool IS_BHSD = Traits::LAYOUT == PA_LAYOUT_BHSD;
    static constexpr bool IS_BSHD = Traits::LAYOUT == PA_LAYOUT_BSHD;
    static constexpr bool IS_E4M3 = Traits::is_e4m3;

    static constexpr int SMEM_SIZE_Q_BYTE = []() constexpr {
        using q_compute_t = PA_query_compute_t<typename Traits::scalar_t, typename Traits::query_t, IS_E4M3>;
        constexpr int element_bytes = IS_E4M3 ? sizeof(uint8_t) : sizeof(q_compute_t);

        constexpr int raw_bytes = Traits::Q_TILE * (Traits::HEAD_SIZE + Traits::Q_LDS_PAD) * element_bytes;

        // The token-major E4M3 PV matrix load on gfx92a needs a 2 KB-aligned LDS destination.
        constexpr int alignment = IS_E4M3 && !IS_CUSTOM ? 32 * 64 : 128;
        return (raw_bytes + alignment - 1) / alignment * alignment;
    }();

    static constexpr int SMEM_SIZE_V_BYTE = []() constexpr {
        if constexpr (IS_CUSTOM)
        {
            return 0;
        }
        else if constexpr (IS_E4M3)
        {
            // gfx938 / gfx92a: matrix_load_64x32_b8
            return Traits::NUM_WARPS * 32 * 64 * sizeof(uint8_t);
        }
        else
        {
            // gfx936: two matrix_load_b8 instructions
            return Traits::NUM_WARPS * 2 * 8 * 128 * sizeof(uint8_t);
        }
    }();

    static constexpr int SMEM_SIZE_REDUCE_BYTE =
        Traits::NUM_WARPS * 16 * (16 * 4 + Traits::REDUCE_LDS_PAD) * sizeof(float);

    static constexpr int SMEM_SIZE_TOTAL_BYTE = []() constexpr {
        if constexpr (IS_CUSTOM)
        {
            return SMEM_SIZE_Q_BYTE > SMEM_SIZE_REDUCE_BYTE ? SMEM_SIZE_Q_BYTE : SMEM_SIZE_REDUCE_BYTE;
        }
        else
        {
            constexpr int QV_SIZE = SMEM_SIZE_Q_BYTE + SMEM_SIZE_V_BYTE;

            return QV_SIZE > SMEM_SIZE_REDUCE_BYTE ? QV_SIZE : SMEM_SIZE_REDUCE_BYTE;
        }
    }();

    PA_kernel_config(int num_kv_heads, int balanced_seq_len_tile, int batch)
    : grid_size(num_kv_heads * Traits::NUM_Q_TILES, balanced_seq_len_tile, batch)
    , block_size(Traits::NUM_THREADS)
    {
        static_assert(IS_CUSTOM || IS_BHSD || IS_BSHD, "PA_kernel_config: invalid LAYOUT");
    }

    dim3 grid_size;
    dim3 block_size;
};

// -------------------------------------------------------------------------
// Device parameter ABI for the per-arch native kernels
// -------------------------------------------------------------------------

// Device parameter ABI shared by the per-arch native kernels, together with the
// adapter that converts the unified entry's Paged_attention_params into it.
//
// The arch kernels hard-code their parameter lists against this struct, so it is
// kept verbatim: their instruction sequences are measured and verified, and
// renaming a field would mean verifying all of that again.

struct Paged_attention_kernel_params
{
    void *__restrict__ out;
    void *__restrict__ out_tmp;
    const void *__restrict__ q;
    const void *__restrict__ k_cache;
    const void *__restrict__ v_cache;
    const int num_heads;
    const int num_kv_heads;
    const int *__restrict__ block_tables;
    const int *__restrict__ seq_lens;
    const int max_num_blocks_per_seq;
    const float *__restrict__ alibi_slopes;
    const int q_stride;
    const int k_block_stride;
    const int v_block_stride;
    int balanced_seq_len_tile;
    const void *__restrict__ s_aux_ptr;
    int mtp;

    int batch;
    bool print_param;

    float scale;
    const float *q_scale;
    const float *k_scale;
    const float *v_scale;
};

// Flat Paged_attention_params from the unified entry -> the arch device ABI.
//
// scale and q/k/v_scale must be forwarded faithfully: DefaultScale::matches() on
// the arch side identifies the "default scaling" tier from p.scale == 1/sqrt(d)
// plus all three scale tensors being null. Passing 0 would make every arch path
// decline, which defeats the purpose.
__host__ inline Paged_attention_kernel_params to_arch_params(const Paged_attention_params &p)
{
    return Paged_attention_kernel_params{p.out_ptr,
                                         p.out_tmp,
                                         p.query_ptr,
                                         p.key_cache_ptr,
                                         p.value_cache_ptr,
                                         p.num_heads,
                                         p.num_kv_heads,
                                         p.block_tables_ptr,
                                         p.seq_lens_ptr,
                                         p.max_num_blocks_per_seq,
                                         static_cast<const float *>(p.alibi_slopes_ptr),
                                         p.q_stride,
                                         p.k_block_stride,
                                         p.v_block_stride,
                                         p.balanced_seq_len_tile,
                                         p.s_aux_ptr,
                                         p.mtp,
                                         p.batch,
                                         p.print_param,
                                         p.scale,
                                         p.q_scale,
                                         p.k_scale,
                                         p.v_scale};
}

#endif // PAGED_ATTENTION_STRUCTS_H