// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef PAGED_ATTENTION_GFX92A_POLICY_H
#define PAGED_ATTENTION_GFX92A_POLICY_H

#include "../paged_attention_macros.h"
#include "../paged_attention_structs.h"

namespace pa_gfx92a
{

// Match the actual float passed to the kernel. Device scale tensors always
// retain the general path, including tensors currently containing one.
template <int D>
struct DefaultScale
{
    static_assert(D == 128 || D == 256, "direct default scale supports D128/D256");
    static constexpr float value = D == 128 ? 0.0883883476f : 0.0625f;
    __host__ static bool matches(const Paged_attention_kernel_params &p)
    {
        return p.scale == value && p.q_scale == nullptr &&
            p.k_scale == nullptr && p.v_scale == nullptr;
    }
    __device__ __forceinline__ static void apply(Paged_attention_kernel_params &p)
    {
        p.scale = value;
        p.q_scale = p.k_scale = p.v_scale = nullptr;
    }
};

// The main kernel and its combine kernel must use the same specialization.
// These are the direct B16/E5M2/E4M3 rules from the former gfx92a BHSD/BSHD
// implementations. A partition budget is an allocation stride; it is not
// necessarily the number of partitions that write partial outputs.
template <int CTAS_PER_CU,
          bool ONE_PAGE_SLICE = false>
__host__ __device__ __forceinline__ bool use_direct_slice_mode(int pages, int budget)
{
    static_assert(CTAS_PER_CU > 0, "CTA count must be positive");
    const int slice_cap = MAX_T(1, budget / CTAS_PER_CU);
    return pages <= (ONE_PAGE_SLICE ? slice_cap : 2 * slice_cap);
}

template <int CTAS_PER_CU,
          bool LONG_SINGLE_STREAM = false,
          bool RESIDENT_CAP = false,
          bool ONE_PAGE_SLICE = false>
__host__ __device__ __forceinline__ int get_direct_num_partitions(int pages, int budget)
{
    constexpr int NUM_WARPS = 4;
    budget = MAX_T(1, budget);
    if (use_direct_slice_mode<CTAS_PER_CU, ONE_PAGE_SLICE>(pages, budget))
        return MAX_T(1, MIN_T(MAX_T(1, budget / CTAS_PER_CU), pages));

    // Derive this limit before the long-stream adjustment, exactly as in the
    // original main/combine pair. Otherwise the cap would be applied twice.
    const int resident_budget = MAX_T(1, budget / CTAS_PER_CU);
    if constexpr (LONG_SINGLE_STREAM)
    {
        const int single_stream_budget = MAX_T(1, budget / 2);
        if (DIVIDE_ROUND_UP(pages, NUM_WARPS * single_stream_budget) > 4)
            budget = single_stream_budget;
    }
    if constexpr (RESIDENT_CAP)
        budget = MIN_T(budget, resident_budget);

    const int page_budget = MAX_T(1, DIVIDE_ROUND_UP(pages, NUM_WARPS));
    if (page_budget <= budget)
        return page_budget;

    const int pages_per_warp = DIVIDE_ROUND_UP(pages, NUM_WARPS * budget);
    return DIVIDE_ROUND_UP(pages, NUM_WARPS * pages_per_warp);
}

// REUSE_KV_TIMES is the padded bucket returned by get_reusekv, not the actual
// number of rows. Keep the choice static, and fall back as a whole when the
// actual rows cannot be divided into equal tiles (including odd-row cases).
template <int HEAD_SIZE,
          int HEAD_SIZE_V,
          int REUSE_KV_TIMES,
          int KV_DTYPE>
struct DirectQTilePolicy
{
    static constexpr bool b16 = KV_DTYPE == PA_DTYPE_BF16 || KV_DTYPE == PA_DTYPE_FP16;
    static constexpr bool supported_dtype = b16 || KV_DTYPE == PA_DTYPE_E5M2 || KV_DTYPE == PA_DTYPE_E4M3;
    static constexpr bool supported_reuse = REUSE_KV_TIMES == 4 || REUSE_KV_TIMES == 8 ||
        REUSE_KV_TIMES == 16 || REUSE_KV_TIMES == 24 || REUSE_KV_TIMES == 32 ||
        REUSE_KV_TIMES == 48 || REUSE_KV_TIMES == 64;
    static constexpr bool enabled = supported_dtype && supported_reuse &&
        HEAD_SIZE == HEAD_SIZE_V && (HEAD_SIZE == 128 || HEAD_SIZE == 256);
    static constexpr int preferred_q_tiles = b16 && HEAD_SIZE == 256 && REUSE_KV_TIMES == 48
        ? 3 : ((REUSE_KV_TIMES > 32 || (HEAD_SIZE == 256 && REUSE_KV_TIMES > 16)) ? 2 : 1);

    __host__ __device__ static constexpr int padded_reuse(int rows)
    {
        return rows > 48 ? 64 : rows > 32 ? 48 : rows > 24 ? 32 :
            rows > 16 ? 24 : rows > 8 ? 16 : rows > 4 ? 8 : 4;
    }
};

template <int HEAD_SIZE,
          int HEAD_SIZE_V,
          int REUSE_KV_TIMES,
          int KV_DTYPE,
          int NUM_Q_TILES = DirectQTilePolicy<HEAD_SIZE, HEAD_SIZE_V, REUSE_KV_TIMES, KV_DTYPE>::preferred_q_tiles>
struct DirectPolicy : DirectQTilePolicy<HEAD_SIZE, HEAD_SIZE_V, REUSE_KV_TIMES, KV_DTYPE>
{
    using QPolicy = DirectQTilePolicy<HEAD_SIZE, HEAD_SIZE_V, REUSE_KV_TIMES, KV_DTYPE>;
    static_assert(NUM_Q_TILES > 0, "Q tile count must be positive");
    static constexpr int num_q_tiles = NUM_Q_TILES;
    static constexpr int q_tile = DIVIDE_ROUND_UP(REUSE_KV_TIMES, NUM_Q_TILES);
    static constexpr int mloop = DIVIDE_ROUND_UP(q_tile, 16);
    static constexpr int ctas_per_cu = mloop * HEAD_SIZE >= 256 ? 2 : 1;
    static constexpr bool long_single_stream = NUM_Q_TILES == 1 && ctas_per_cu == 2 &&
        mloop * HEAD_SIZE <= 256;
    static constexpr bool resident_cap = NUM_Q_TILES == 1 ? long_single_stream :
        HEAD_SIZE == 256 && ctas_per_cu == 2;
    static constexpr bool one_page_slice = resident_cap && NUM_Q_TILES == 2 && q_tile >= 24;
    static constexpr bool enabled = QPolicy::enabled && NUM_Q_TILES == QPolicy::preferred_q_tiles;

    // Call only after checking BHSD/BSHD, contiguous KV, page size 64, and a
    // B16 query/output pair. For B16 KV its dtype must equal the output dtype.
    // Unequal Dq/Dv retain the generic path. All enabled dtypes provide both
    // a complete-page and a 16-token slice implementation.
    __host__ __device__ static constexpr bool can_use(int actual_rows)
    {
        return enabled && actual_rows > 0 && actual_rows <= 64 && actual_rows % 2 == 0 &&
            QPolicy::padded_reuse(actual_rows) == REUSE_KV_TIMES && actual_rows % NUM_Q_TILES == 0;
    }

    __host__ __device__ __forceinline__ static int partition_budget(int num_cus, int batch, int num_kv_heads)
    {
        const int base = MAX_T(1, batch * num_kv_heads);
        num_cus = MAX_T(1, num_cus);
        if constexpr (HEAD_SIZE == 256 && NUM_Q_TILES == 1 && mloop == 1)
            return MAX_T(1, 3 * num_cus / (2 * base));
        return MAX_T(1, ctas_per_cu * num_cus / (base * NUM_Q_TILES));
    }

    __host__ __device__ __forceinline__ static bool use_slice(int pages, int budget)
    {
        return use_direct_slice_mode<ctas_per_cu, one_page_slice>(pages, budget);
    }

    __host__ __device__ __forceinline__ static int num_partitions(int pages, int budget)
    {
        return get_direct_num_partitions<ctas_per_cu, long_single_stream, resident_cap, one_page_slice>(pages, budget);
    }

    // A length-aware adapter lets the combine kernel share a policy with
    // device-side direct/rowsplit dispatch. Ordinary direct launches have no
    // second budget; their physical stride is also their scheduling budget.
    __host__ __device__ __forceinline__ static int num_partitions_length(
        int length, int physical_budget, int rowsplit_budget = 0)
    {
        (void)rowsplit_budget;
        return num_partitions(DIVIDE_ROUND_UP(length, 64), physical_budget);
    }
};

} // namespace pa_gfx92a

#endif // PAGED_ATTENTION_GFX92A_POLICY_H
