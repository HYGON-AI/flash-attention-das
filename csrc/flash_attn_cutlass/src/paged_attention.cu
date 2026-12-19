// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: BSD-3-Clause

#include "paged_attention.h"
#include "paged_attention_legacy.h"
#include <cmath>
#include <map>
#include <mutex>
#include <utility>
#include <type_traits>

static std::string get_device_name()
{
  hipDeviceProp_t props{};
  int device;
  auto status = hipGetDevice(&device);
  if (status != hipSuccess)
  {
    return std::string();
  }

  status = hipGetDeviceProperties(&props, device);
  if (status != hipSuccess)
  {
    return std::string();
  }
  const std::string raw_name(props.gcnArchName);
  return raw_name.substr(0, raw_name.find(':')); // str.substr(0, npos) returns str.
}

const std::string device_name = get_device_name();

static inline int get_env_(const char *env_var)
{
  if (char *value = std::getenv(env_var))
  {
    return atoi(value);
  }
  return 0;
}

const int PA_PRINT_PARAM = get_env_("PA_PRINT_PARAM");
const int PA_PARTITION_SIZE = get_env_("PA_PARTITION_SIZE");
const int PA_REFACTORING_DISABLE = get_env_("PA_REFACTORING_DISABLE");
const int PA_PARTITION_SIZE_FIXED =  get_env_("PA_PARTITION_SIZE_FIXED");

int get_reusekv(int qhead, int kv_head)
{
  if (qhead > kv_head * 48)
    return 64;
  if (qhead > kv_head * 32)
    return 48;
  if (qhead > kv_head * 24)
    return 32;
  if (qhead > kv_head * 16)
    return 24;
  if (qhead > kv_head * 8)
    return 16;
  if (qhead > kv_head * 4)
    return 8;
  return 4;
}

extern "C" void paged_attention(
    torch::Tensor &out,         // [num_seqs,seqlen, num_heads, head_size]
    torch::Tensor &query,       // [num_seqs, num_heads, head_size]
    torch::Tensor &key_cache,   // [num_blocks, num_heads, block_size, head_size]
    torch::Tensor &value_cache, // [num_blocks, num_heads, head_size, block_size]
    double scale,
    torch::Tensor &block_tables, // [num_seqs, max_num_blocks_per_seq]
    torch::Tensor &seq_lens,     // [num_seqs]
    const c10::optional<torch::Tensor> &alibi_slopes,
    const std::string &kv_cache_dtype, // auto,int8,fp8/fp8_e4m3
    const c10::optional<torch::Tensor> &q_scale,
    const c10::optional<torch::Tensor> &k_scale,
    const c10::optional<torch::Tensor> &v_scale,
    int max_seq_len,
    const c10::optional<at::Tensor> &s_aux_,
    int layout,
    int window_size_left,
    int window_size_right,
    bool is_causal)
{
  paged_attention_impl(out,
                       query,
                       key_cache,
                       value_cache,
                       scale,
                       block_tables,
                       seq_lens,
                       alibi_slopes,
                       kv_cache_dtype,
                       q_scale,
                       k_scale,
                       v_scale,
                       max_seq_len,
                       s_aux_,
                       layout,
                       window_size_left,
                       window_size_right,
                       is_causal,
                       PA_PRINT_PARAM);
}

/*
 * Partial-output paged attention (bf16/fp16 KV, legacy layout 0, block 64).
 *
 * Every (sequence, kv head, partition) block writes its normalized partial
 * output plus (max, exp_sum) in log2 units into the caller-owned out_tmp
 * (same layout as the internal tmp buffer: exp_sums at 0, max_logits at
 * max_tmp_offset, outputs at out_tmp_offset, all indexed by
 * [seq, head, partition]); the final output is never written and no combine
 * runs. The caller merges partials across partitions / sequences (e.g. for
 * prefix-shared decode, where several requests' queries share one KV chunk)
 * and applies sinks itself.
 *
 * query: [num_seqs, mtp, num_heads, head_size], or with q_rows
 *        [rows, num_heads, head_size] gathered per slot by
 *        q_rows [num_seqs, mtp] int32 (-1 = padding).
 * seq_lens [num_seqs] (<= block_tables.size(1) * 64).
 * Uses the default softmax scale 1/sqrt(head_size); fold other scales into q.
 */
extern "C" void paged_attention_partial(
    torch::Tensor &out_tmp,
    torch::Tensor &query,
    torch::Tensor &key_cache,
    torch::Tensor &value_cache,
    torch::Tensor &block_tables,
    torch::Tensor &seq_lens,
    int mtp,
    int partition_size,
    int max_num_partitions,
    const c10::optional<torch::Tensor> &q_rows_)
{
  CHECK_DEVICE(out_tmp);
  CHECK_DEVICE(query);
  CHECK_DEVICE(key_cache);
  CHECK_DEVICE(value_cache);
  CHECK_CONTIGUOUS(out_tmp);
  CHECK_CONTIGUOUS(block_tables);
  CHECK_CONTIGUOUS(seq_lens);
  TORCH_CHECK(query.dtype() == torch::kBFloat16 || query.dtype() == torch::kFloat16, "query must be fp16/bf16");
  TORCH_CHECK(key_cache.dtype() == query.dtype() && value_cache.dtype() == query.dtype(),
              "paged_attention_partial: KV cache must have the query dtype");
  TORCH_CHECK(out_tmp.dtype() == query.dtype(), "out_tmp must have the query dtype");
  TORCH_CHECK(block_tables.dtype() == torch::kInt && seq_lens.dtype() == torch::kInt);
  TORCH_CHECK(key_cache.dim() == 4 && key_cache.size(2) == 64, "layout 0 with block size 64 only");
  TORCH_CHECK(partition_size == 256 || partition_size == 512, "partition_size must be 256 or 512");
  TORCH_CHECK(mtp >= 1 && max_num_partitions >= 1);
  const int *q_rows = nullptr;
  if (q_rows_.has_value())
  {
    const auto &qr = q_rows_.value();
    CHECK_DEVICE(qr);
    CHECK_CONTIGUOUS(qr);
    TORCH_CHECK(qr.dtype() == torch::kInt && qr.numel() == block_tables.size(0) * mtp, "q_rows must be int32 [num_seqs, mtp]");
    TORCH_CHECK(query.dim() == 3, "with q_rows, query is [rows, num_heads, head_size]");
    q_rows = qr.data_ptr<int>();
  }
  else
  {
    TORCH_CHECK(query.dim() == 4 && query.size(1) == mtp, "query must be [num_seqs, mtp, num_heads, head_size]");
    TORCH_CHECK(query.size(0) == block_tables.size(0));
  }
  const int num_seqs = block_tables.size(0);
  const int headsize = query.size(-1);
  const int num_heads = query.size(-2) * mtp;
  const int num_kv_heads = key_cache.size(1);
  TORCH_CHECK(value_cache.size(-2) == headsize && value_cache.size(-1) == 64, "value_cache must be [blocks, kv_heads, head_size, 64]");
  TORCH_CHECK(num_heads % num_kv_heads == 0 && num_heads <= num_kv_heads * 64, "qheads*mtp/kvheads must be <= 64");
  AT_ASSERTM(headsize % 64 == 0 && headsize <= 256, "head size must be 64, 128, 192 or 256");
  const int real_reuse_times = num_heads / num_kv_heads;
  TORCH_CHECK(partition_size == 256 || real_reuse_times <= 15, "partition_size 512 needs qheads*mtp/kvheads <= 15");
  TORCH_CHECK((int64_t)num_seqs * num_heads * max_num_partitions <= max_tmp_offset / 2, "too many partials for the stats area");
  TORCH_CHECK(out_tmp.numel() >= (int64_t)out_tmp_offset + (int64_t)num_seqs * num_heads * max_num_partitions * headsize,
              "out_tmp too small");
  const int reusekv = get_reusekv(num_heads, num_kv_heads);
  const int q_stride = query.stride(0);
  const int kv_block_stride = key_cache.stride(0);
  const at::cuda::OptionalCUDAGuard device_guard(device_of(query));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(num_kv_heads, num_seqs, max_num_partitions);
  HEADSIZE_SWITCH(headsize,[&]{
    Output_Type_SWITCH(query.dtype(),[&]{
      REUSEKV_SWITCH(reusekv,[&] {
        using cache_t = scalar_t;
        constexpr int BLOCK_SIZE = 64;
        constexpr static int NUM_THREADS = 256;
        constexpr static int NUM_WARPS = NUM_THREADS / WARP_SIZE;
        int other_use = (real_reuse_times*NUM_WARPS+NUM_WARPS+ real_reuse_times*2)*sizeof(float);
        int shared_mem_size = partition_size*sizeof(scalar_t)*real_reuse_times+other_use;
        pa936_dense_layout0<scalar_t,cache_t,false,HEAD_SIZE,BLOCK_SIZE,NUM_THREADS,REUSE_KV_TIMES><<<grid,NUM_THREADS,shared_mem_size,stream>>>(
          (scalar_t*)out_tmp.data_ptr(),(scalar_t*)out_tmp.data_ptr(),(const scalar_t*)query.data_ptr(),
          (const cache_t*)key_cache.data_ptr(),(const cache_t*)value_cache.data_ptr(),
          num_heads, num_kv_heads, block_tables.data_ptr<int>(), seq_lens.data_ptr<int>(), (int)block_tables.size(1),
          nullptr, q_stride, kv_block_stride, max_num_partitions, partition_size, nullptr, mtp, false,
          -1, -1, -1, /*force_partial=*/true, q_rows);
      });
    });
  });
}
