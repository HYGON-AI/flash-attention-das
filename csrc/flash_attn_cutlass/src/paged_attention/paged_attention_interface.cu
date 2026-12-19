// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include "paged_attention.h"
#include "paged_attention_macros.h"
#include "paged_attention_structs.h"
#include "paged_attention_common.h"
#include "paged_attention_funcs_declare.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

// 不同layout的数据布局：
//      自定义:
//            torch::Tensor& out,                                 // [num_seqs, seqlen_q, num_q_heads, head_dim_v]
//            torch::Tensor& query,                               // [num_seqs, seqlen_q, num_q_heads, head_dim_qk]
//            torch::Tensor& key_cache,                           // [num_blocks, num_kv_heads, block_size, head_dim_qk]
//            torch::Tensor& value_cache,                         // [num_blocks, num_kv_heads, head_dim_v, block_size]
//            double scale,
//            torch::Tensor& block_tables,                        // [num_seqs, max_num_blocks_per_seq]
//            torch::Tensor& seq_lens,                            // [num_seqs]
//            const c10::optional<torch::Tensor>& alibi_slopes,   // [num_q_heads]
//            const std::string& kv_cache_dtype,
//            const c10::optional<torch::Tensor>& q_scale,
//            const c10::optional<torch::Tensor>& k_scale,
//            const c10::optional<torch::Tensor>& v_scale,
//            int max_seq_len,
//            const c10::optional<at::Tensor> &s_aux,             // [seqlen_q * num_q_heads]
//            float *out_tmp,
//            bool print_param
//      bhsd:
//            torch::Tensor& out,                                 // [num_seqs, seqlen_q, num_q_heads, head_dim_v]
//            torch::Tensor& query,                               // [num_seqs, seqlen_q, num_q_heads, head_dim_qk]
//            torch::Tensor& key_cache,                           // [num_blocks, num_kv_heads, block_size, head_dim_qk]
//            torch::Tensor& value_cache,                         // [num_blocks, num_kv_heads, block_size, head_dim_v]
//            double scale,
//            torch::Tensor& block_tables,                        // [num_seqs, max_num_blocks_per_seq]
//            torch::Tensor& seq_lens,                            // [num_seqs]
//            const c10::optional<torch::Tensor>& alibi_slopes,   // [num_q_heads]
//            const std::string& kv_cache_dtype,
//            const c10::optional<torch::Tensor>& q_scale,
//            const c10::optional<torch::Tensor>& k_scale,
//            const c10::optional<torch::Tensor>& v_scale,
//            int max_seq_len,
//            const c10::optional<at::Tensor> &s_aux,             // [seqlen_q * num_q_heads]
//            float *out_tmp,
//            bool print_param
//      bshd:
//            torch::Tensor& out,                                 // [num_seqs, seqlen_q, num_q_heads, head_dim_v]
//            torch::Tensor& query,                               // [num_seqs, seqlen_q, num_q_heads, head_dim_qk]
//            torch::Tensor& key_cache,                           // [num_blocks, block_size, num_kv_heads, head_dim_qk]
//            torch::Tensor& value_cache,                         // [num_blocks, block_size, num_kv_heads, head_dim_v]
//            double scale,
//            torch::Tensor& block_tables,                        // [num_seqs, max_num_blocks_per_seq]
//            torch::Tensor& seq_lens,                            // [num_seqs]
//            const c10::optional<torch::Tensor>& alibi_slopes,   // [num_q_heads]
//            const std::string& kv_cache_dtype,
//            const c10::optional<torch::Tensor>& q_scale,
//            const c10::optional<torch::Tensor>& k_scale,
//            const c10::optional<torch::Tensor>& v_scale,
//            int max_seq_len,
//            const c10::optional<at::Tensor> &s_aux,             // [seqlen_q * num_q_heads]
//            float *out_tmp,
//            bool print_param

namespace
{
bool valid_head_dim(int64_t dim) { return dim == 64 || dim == 128 || dim == 192 || dim == 256; }

// Keep one routing policy for preprocessing and actual kernel dispatch.
bool use_simple_pa(int64_t dim, int value_dim, int64_t page_size, int left, int right, void *alibi, void *sink)
{
    return dim == 64 || dim == 192 || (dim == 128 && value_dim != 128 && value_dim != 256) ||
           (dim == 256 && value_dim != 128 && value_dim != 256) || page_size == 128 || left >= 0 || right >= 0 ||
           alibi != nullptr || sink != nullptr;
}
} // namespace

void paged_attention_impl(torch::Tensor &out,
                          torch::Tensor &query,
                          torch::Tensor &key_cache,
                          torch::Tensor &value_cache,
                          double scale,
                          torch::Tensor &block_tables,
                          torch::Tensor &seq_lens,
                          const c10::optional<torch::Tensor> &alibi_slopes,
                          const std::string &kv_cache_dtype,
                          const c10::optional<torch::Tensor> &q_scale,
                          const c10::optional<torch::Tensor> &k_scale,
                          const c10::optional<torch::Tensor> &v_scale,
                          int max_seq_len,
                          const c10::optional<at::Tensor> &s_aux_,
                          int layout,
                          int window_size_left,
                          int window_size_right,
                          bool is_causal,
                          bool print_param)
{
    TORCH_CHECK(layout >= PA_LAYOUT_CUSTOM && layout <= PA_LAYOUT_BSHD, "PA layout must be 0, 1 or 2");
    TORCH_CHECK(query.is_cuda(), "PA query must be a GPU tensor");
    const at::Tensor *tensors[] = {&out, &query, &key_cache, &value_cache, &block_tables, &seq_lens};
    for (const auto *tensor : tensors)
    {
        TORCH_CHECK(tensor->device() == query.device(), "PA tensors must share a GPU");
    }
    TORCH_CHECK(query.dim() == 4 && out.dim() == 4 && key_cache.dim() == 4 && value_cache.dim() == 4,
                "PA query, output, K and V must be rank 4");

    // Validate in int64 before narrowing to the kernels' int indices.
    const int64_t batch = query.size(0), mtp = query.size(1), q_heads = query.size(2);
    const int64_t dim = query.size(3);
    const int head_axis = layout == PA_LAYOUT_BSHD ? 2 : 1;
    const int token_axis = layout == PA_LAYOUT_BSHD ? 1 : 2;
    const int64_t kv_heads = key_cache.size(head_axis);
    const int64_t page_size = key_cache.size(token_axis);
    const int64_t value_dim = value_cache.size(layout == PA_LAYOUT_CUSTOM ? 2 : 3);
    TORCH_CHECK(q_heads > 0 && kv_heads > 0 && q_heads % kv_heads == 0,
                "PA query heads must be a positive multiple of KV heads");
    TORCH_CHECK(valid_head_dim(dim) && valid_head_dim(value_dim),
                "PA QK and V dimensions must each be 64, 128, 192 or 256");
    TORCH_CHECK(key_cache.size(3) == dim && (page_size == 64 || page_size == 128),
                "PA K must match the Q dimension and use 64-token or 128-token pages");
    TORCH_CHECK(value_cache.size(0) == key_cache.size(0) && value_cache.size(head_axis) == kv_heads &&
                    value_cache.size(layout == PA_LAYOUT_CUSTOM ? 3 : token_axis) == page_size,
                "PA K and V must have matching page counts, KV heads and page sizes");
    TORCH_CHECK(out.size(0) == batch && out.size(1) == mtp && out.size(2) == q_heads && out.size(3) == value_dim,
                "PA output must match Q batch/MTP/heads and V head dimension");
    TORCH_CHECK(block_tables.dim() == 2 && block_tables.size(0) == batch && seq_lens.dim() == 1 &&
                    seq_lens.size(0) == batch && block_tables.scalar_type() == at::kInt &&
                    seq_lens.scalar_type() == at::kInt,
                "PA expects int32 block_tables [batch, pages] and seq_lens [batch]");

    const auto out_dtype = out.scalar_type(), query_dtype = query.scalar_type(), cache_dtype = key_cache.scalar_type();
    const bool fp8 = cache_dtype == at::kFloat8_e5m2 || cache_dtype == at::kFloat8_e4m3fn;
    TORCH_CHECK(!fp8 || out_dtype == at::kBFloat16, "PA FP8 KV cache requires BF16 output");
    TORCH_CHECK(mtp <= 64 && q_heads / kv_heads <= 64 && mtp * (q_heads / kv_heads) <= 64,
                "PA supports at most 64 query rows per KV head");

    TORCH_CHECK((out_dtype == at::kHalf || out_dtype == at::kBFloat16) && value_cache.scalar_type() == cache_dtype &&
                    (fp8 || cache_dtype == out_dtype) &&
                    (query_dtype == out_dtype || (fp8 && query_dtype == cache_dtype)),
                "Unsupported PA output, query and KV dtype combination");
#if 0
    constexpr int64_t int_max = std::numeric_limits<int>::max();
    TORCH_CHECK(batch <= 65535 && kv_heads <= int_max / 64 && q_heads <= int_max / 64,
                "PA batch or head count exceeds kernel indexing limits");
    TORCH_CHECK(query.numel() <= int_max && out.numel() <= int_max && block_tables.numel() <= int_max &&
                    block_tables.size(1) <= int_max / page_size,
                "PA Q, output or page table exceeds kernel indexing limits");
    TORCH_CHECK(key_cache.stride(0) <= int_max && value_cache.stride(0) <= int_max,
                "PA K/V cache block stride exceeds int32 indexing limits");
    // Physical page IDs are zero-based int32 entries in block_tables.
    TORCH_CHECK(key_cache.size(0) <= int_max + 1, "PA K/V cache page count exceeds int32 page ID range");
#endif

    const c10::cuda::CUDAGuard guard(query.device());
    const auto *props = at::cuda::getCurrentDeviceProperties();
    const std::string arch_name(props->gcnArchName);
    const auto arch = arch_name.substr(0, arch_name.find(':'));
    const bool use_gfx92a = arch == "gfx92a";
    const bool use_gfx936 = arch == "gfx936";
    const bool use_gfx938 = arch == "gfx938";
    const bool supports_e4m3 = use_gfx92a || use_gfx938;
    const bool supports_e5m2 = arch == "gfx928" || use_gfx936;
    const auto uses_fp8_format = [&](at::ScalarType dtype) {
        return query_dtype == dtype || cache_dtype == dtype || value_cache.scalar_type() == dtype;
    };
    TORCH_CHECK(!uses_fp8_format(at::kFloat8_e4m3fn) || supports_e4m3, "PA E4M3 requires gfx92a or gfx938, got ", arch);
    TORCH_CHECK(!uses_fp8_format(at::kFloat8_e5m2) || supports_e5m2, "PA E5M2 requires gfx928 or gfx936, got ", arch);

    Paged_attention_params params{};
    params.layout = layout;
    params.head_dim_qk = int(dim);
    params.head_dim_v = int(value_dim);
    params.page_size = int(page_size);
    params.out_dtype = out_dtype;
    params.query_dtype = query_dtype;
    params.cache_dtype = cache_dtype;
    params.batch = int(batch);
    params.mtp = int(mtp);
    params.num_heads = int(mtp * q_heads);
    params.num_kv_heads = int(kv_heads);
    params.max_num_blocks_per_seq = int(block_tables.size(1));
    params.window_size_left = window_size_left;
    params.window_size_right = is_causal ? 0 : window_size_right;
    params.print_param = print_param;
    params.scale = static_cast<float>(scale);
    params.num_cus = props->multiProcessorCount;
    params.use_gfx92a = use_gfx92a;
    params.use_gfx936 = use_gfx936;
    params.use_gfx938 = use_gfx938;
    params.native_fp8 = cache_dtype == at::kFloat8_e4m3fn && supports_e4m3;
    // 暂不考虑外部scale
    params.q_scale = nullptr;
    params.k_scale = nullptr;
    params.v_scale = nullptr;
    if (alibi_slopes.has_value())
    {
        const auto &slopes = *alibi_slopes;
#if 0
        TORCH_CHECK(slopes.device() == query.device() && slopes.scalar_type() == at::kFloat && slopes.dim() == 1 &&
                        slopes.size(0) == q_heads && slopes.is_contiguous(),
                    "PA alibi_slopes must be contiguous float32 [query heads] on the query device");
#endif
        params.alibi_slopes_ptr = slopes.data_ptr();
    }
    if (s_aux_.has_value())
    {
        const auto &sinks = *s_aux_;
#if 0
        TORCH_CHECK(sinks.device() == query.device() && sinks.scalar_type() == out_dtype && sinks.is_contiguous() &&
                        sinks.dim() == 1 && (sinks.size(0) == q_heads || sinks.size(0) == params.num_heads),
                    "PA sinks must be contiguous in the output dtype on the query device, "
                    "with shape [query heads] or [MTP * query heads]");
#endif
        params.s_aux_ptr = sinks.data_ptr();
        params.sink_per_head = sinks.size(0) == q_heads;
    }
    params.use_simple = use_simple_pa(
        dim, value_dim, page_size, window_size_left, window_size_right, params.alibi_slopes_ptr, params.s_aux_ptr);
    // The generic layout 0 opt kernel widens the page ID before multiplying by the block stride.
    const bool allow_large_kv_cache = layout == PA_LAYOUT_CUSTOM && !params.use_simple;
#if 0
    TORCH_CHECK(allow_large_kv_cache || (key_cache.numel() <= int_max && value_cache.numel() <= int_max),
                "PA K/V cache exceeds kernel indexing limits for this kernel path");
#endif
    const int64_t rows = mtp * q_heads / kv_heads;
    TORCH_CHECK(rows <= 32 || rows % 2 == 0, "PA with two Q tiles requires an even number of query rows");
    if (batch == 0 || mtp == 0)
        return;

    params.reuse_kv = get_reusekv(params.num_heads, params.num_kv_heads);
    const int64_t target_blocks = 4LL * params.num_cus;
    const int64_t budget_batch = pa_budget_batch(int(batch));
    int partitions = int(std::max<int64_t>(1, pa_simple::ceil_div(target_blocks, budget_batch * kv_heads)));
    if (params.use_simple && window_size_left >= 0)
    {
        const int64_t window_pages = pa_simple::ceil_div(int64_t(window_size_left) + mtp + 63, 64);
        const int64_t table_tiles = block_tables.size(1) * (page_size / 64);
        partitions = get_valid_num_partitions(int(std::min(window_pages, table_tiles)), partitions);
    }
    params.balanced_seq_len_tile = partitions;
    params.workspace_partitions = partitions;
    const int64_t slots = batch * params.num_heads * partitions;
#if 0
    TORCH_CHECK(slots <= int_max / value_dim, "PA partition output exceeds kernel indexing limits");
#endif

    const int64_t temp_out_size = pa_temp_out_bytes();
    if (PA_PARTITION_SIZE_FIXED == 1 && partitions > 1)
    {
        if (params.use_simple)
        {
            const int64_t required_bytes = slots * (8LL + value_dim * 2LL);
            TORCH_CHECK(required_bytes <= temp_out_size,
                        "PA_PARTITION_SIZE_FIXED=1 simple workspace overflow: required ", required_bytes,
                        " bytes, allocated ", temp_out_size, " bytes");
        }
        else
        {
            const int64_t required_bytes = static_cast<int64_t>(out_tmp_offset) * 2LL + slots * value_dim * 2LL;
            TORCH_CHECK(slots <= max_tmp_offset / 2 && required_bytes <= temp_out_size,
                        "PA_PARTITION_SIZE_FIXED=1 workspace overflow: slots=", slots,
                        " (max ", max_tmp_offset / 2, "), required ", required_bytes,
                        " bytes (max ", temp_out_size, ")");
        }
    }
    static float *tmp_out_ptr = nullptr;
    if (tmp_out_ptr == nullptr)
    {
        TORCH_CHECK(hipMalloc(&tmp_out_ptr, static_cast<size_t>(temp_out_size)) == hipSuccess,
                    "PA failed to allocate workspace of ", temp_out_size, " bytes");
    }

    // Own normalized inputs, output and scratch until all launches are enqueued
    // on this device's current stream. The caching allocator orders their reuse.
    const auto q = (params.use_simple && query_dtype != out_dtype && !params.native_fp8 ? query.to(out_dtype) : query)
                       .contiguous();
    const auto k = key_cache.contiguous();
    const auto v = value_cache.contiguous();
    const auto tables = block_tables.contiguous();
    const auto lengths = seq_lens.contiguous();
    params.out_ptr = out.data_ptr();
    params.out_tmp = tmp_out_ptr;
    params.query_ptr = q.data_ptr();
    params.key_cache_ptr = k.data_ptr();
    params.value_cache_ptr = v.data_ptr();
    params.block_tables_ptr = tables.data_ptr<int>();
    params.seq_lens_ptr = lengths.data_ptr<int>();
    params.q_stride = int(q.stride(0));
    params.k_block_stride = int(k.stride(0));
    params.v_block_stride = int(v.stride(0));
    params.query_dtype = q.scalar_type();

    if (params.use_simple)
    {
        run_paged_attention_simple(params, at::cuda::getCurrentCUDAStream());
    }
    else
    {
        run_paged_attention(params, at::cuda::getCurrentCUDAStream());
    }
}
