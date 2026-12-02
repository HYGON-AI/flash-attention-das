import random
import time

import pytest
import torch
from einops import rearrange, repeat
from flash_attn import vllm_flash_attn_with_kvcache as flash_attn_with_kvcache


def _get_gfx_arch():
    """Return the current ROCm architecture name, for example ``gfx942``."""
    if not torch.cuda.is_available() or torch.version.hip is None:
        return None

    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    arch = getattr(properties, "gcnArchName", "")
    return arch.split(":", 1)[0].lower() or None


def _uses_e5m2_kv(arch):
    """Select E5M2 KV for the gfx928 and gfx936 test targets."""
    return arch in ("gfx928", "gfx936")


def scaled_dot_product_attention(query, key, value, h_q, h_kv, is_causal=False):
    query = query.float()
    key = key.float()
    value = value.float()
    key = key.repeat_interleave(h_q // h_kv, dim=0)
    value = value.repeat_interleave(h_q // h_kv, dim=0)
    attn_weight = query @ key.transpose(-2, -1) / (query.size(-1) ** 0.5)
    if is_causal:
        s_q = query.shape[-2]
        s_k = key.shape[-2]
        attn_bias = torch.zeros(s_q, s_k, dtype=query.dtype, device=query.device)
        temp_mask = torch.ones(s_q, s_k, dtype=torch.bool, device=query.device).tril(diagonal=s_k - s_q)
        attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
        attn_weight += attn_bias
    attn_weight = torch.softmax(attn_weight, dim=-1, dtype=torch.float32)
    return attn_weight @ value

def calc_memory_traffic(q, key_cache, value_cache, out, cache_seqlens, num_cus):
    """Model layout 0 Q/K/V/output traffic for full-context PA with balanced splits."""
    batch, mtp, q_heads, _ = q.shape
    _, kv_heads, page_size, k_dim = key_cache.shape
    v_dim = value_cache.shape[2]
    kv_bytes_per_token = kv_heads * (
        k_dim * key_cache.element_size() + v_dim * value_cache.element_size()
    )
    lengths = cache_seqlens.tolist()
    pages = [(length + page_size - 1) // page_size for length in lengths]
    q_bytes = q.numel() * q.element_size()
    out_bytes = out.numel() * out.element_size()
    effective_bytes = q_bytes + sum(lengths) * kv_bytes_per_token + out_bytes

    # Both layout 0 kernels use two Q tiles above 32 rows per KV head.
    q_tiles = 2 if mtp * q_heads > 32 * kv_heads else 1
    kv_read_bytes = sum(pages) * page_size * kv_bytes_per_token * q_tiles

    # PA reserves enough CTAs for four waves of CUs and uses at most one
    # partition per four pages (PA_USE_FIXED_PAGE_PARTITIONS=0).
    groups = batch * kv_heads
    partition_budget = max(1, (4 * num_cus + groups - 1) // groups)
    partitions = [max(1, min(partition_budget, (count + 3) // 4)) for count in pages]
    q_read_bytes = (q_bytes // batch) * sum(partitions)

    # Split sequences write/read one partial output plus FP32 max and sum.
    split_partitions = sum(count for count in partitions if count > 1)
    scratch_bytes = split_partitions * (out_bytes // batch + mtp * q_heads * 8)
    request_bytes = q_read_bytes + kv_read_bytes + 2 * scratch_bytes + out_bytes
    return effective_bytes, request_bytes, kv_read_bytes, scratch_bytes


def run_single_test(b, s_q, mean_sk, h_q, h_kv, d, causal, is_fp8, torch_dtype):
    device = torch.device("cuda:0")
    torch.manual_seed(0)
    random.seed(0)

    max_seqlen = 256 * 1024
    # max_seqlen = mean_sk

    block_size = 64
    max_seqlen_pad = (max_seqlen//block_size+1)*block_size
    cache_seqlens = torch.full((b,), mean_sk, dtype=torch.int32, device=device)
    block_table = torch.arange(b * max_seqlen_pad // block_size, dtype=torch.int32, device=device).view(
        b, max_seqlen_pad // block_size
    )
    k_scale = v_scale = None
    q = torch.randn(b, s_q, h_q, d, device=device, dtype=torch_dtype)
    blocked_k = torch.randn(block_table.numel(), block_size, h_kv, d, device=device, dtype=torch_dtype)
    blocked_v = torch.randn(block_table.numel(), block_size, h_kv, d, device=device, dtype=torch_dtype)
    if is_fp8:
        fp8type = torch.float8_e5m2 if _uses_e5m2_kv(_get_gfx_arch()) else torch.float8_e4m3fn
        q = q.to(fp8type).to(torch_dtype)
        blocked_k = blocked_k.to(fp8type)
        blocked_v = blocked_v.to(fp8type)

    blocked_k_ref = blocked_k.to(torch_dtype)
    blocked_v_ref = blocked_v.to(torch_dtype)

    blocked_k_ = blocked_k.permute(0, 2, 1, 3).contiguous()
    blocked_v_ = blocked_v.permute(0, 2, 3, 1).contiguous()

    def flash_kvcache():
        return flash_attn_with_kvcache(
            q,
            blocked_k_,
            blocked_v_,
            k_scale=k_scale,
            v_scale=v_scale,
            block_table=block_table,
            cache_seqlens=cache_seqlens,
            causal=causal,
            num_splits=0,
            max_seqlen_k=max_seqlen,
            return_softmax_lse=False,
            layout = 0,
        )

    def ref_kvcache():
        out = torch.empty(b, s_q, h_q, d, dtype=torch.float32, device=device)
        for i in range(b):
            begin = i * max_seqlen_pad
            end = begin + cache_seqlens[i]
            output = scaled_dot_product_attention(
                q[i].transpose(0, 1),
                blocked_k_ref.view(-1, h_kv, d)[begin:end].transpose(0, 1),
                blocked_v_ref.view(-1, h_kv, d)[begin:end].transpose(0, 1),
                h_q=h_q,
                h_kv=h_kv,
                is_causal=causal,
            )
            out[i] = output.transpose(0, 1)
        return out.to(q.dtype)

    print("q dtype:", q.dtype, "k dtype:", blocked_k_.dtype, "v dtype:", blocked_v_.dtype)
    out_flash = flash_kvcache()
    torch.cuda.synchronize()

    repeat_time = 100

    torch.cuda.synchronize()
    start_time = time.time()

    for i in range(repeat_time):
        out_flash = flash_kvcache()

    torch.cuda.synchronize()
    end_time = time.time()

    cost_time_ms = (
        (end_time - start_time) * 1000.0 / repeat_time
    )
    num_cus = torch.cuda.get_device_properties(device).multi_processor_count
    effective_bytes, request_bytes, kv_read_bytes, scratch_bytes = calc_memory_traffic(
        q, blocked_k_, blocked_v_, out_flash, cache_seqlens, num_cus
    )
    effective_gbps = effective_bytes / (cost_time_ms * 1e6)
    request_gbps = request_bytes / (cost_time_ms * 1e6)
    print(
        f"flash_kvcache time = {cost_time_ms:.4f} ms, "
        # f"effective bandwidth = {effective_gbps:.2f} GB/s ({effective_bytes:,} bytes/call)"
    )
    print(
        f"estimated request bandwidth = {request_gbps:.2f} GB/s ({request_bytes:,} bytes/call), "
        f"KV read = {kv_read_bytes:,} B, out_tmp write/read = {scratch_bytes:,} B each"
    )

    # print("out_flash:", out_flash)
    out_torch = ref_kvcache()

    # print("out_torch:", out_torch)
    if is_fp8:
        atol=2e-2
    else :
        atol=1e-2
    assert torch.allclose(out_flash, out_torch, atol=atol, rtol=1e-2), (
        f"b={b}, s_q={s_q}, sk={mean_sk}, h_q={h_q}, h_kv={h_kv}, d={d}, "
        f"causal={causal}, fp8={is_fp8}, dtype={torch_dtype}"
    )


test_configs = [
    # mtp = 1
    (1, 1,  1 * 1024,       4,      1,      64,    True),
    (1, 1,  2 * 1024,       4,      1,      64,    True),
    (1, 1,  4 * 1024,       4,      1,      64,    True),
    (1, 1,  8 * 1024,       4,      1,      64,    True),
    (1, 1,  16 * 1024,      4,      1,      64,    True),
    (1, 1,  32 * 1024,      4,      1,      64,    True),
    (1, 1,  64 * 1024,      4,      1,      64,    True),
    (1, 1,  128 * 1024,     4,      1,      64,    True),

    (1, 1,  1 * 1024,       8,      1,      64,    True),
    (1, 1,  2 * 1024,       8,      1,      64,    True),
    (1, 1,  4 * 1024,       8,      1,      64,    True),
    (1, 1,  8 * 1024,       8,      1,      64,    True),
    (1, 1,  16 * 1024,      8,      1,      64,    True),
    (1, 1,  32 * 1024,      8,      1,      64,    True),
    (1, 1,  64 * 1024,      8,      1,      64,    True),
    (1, 1,  128 * 1024,     8,      1,      64,    True),

    (1, 1,  1 * 1024,       16,     1,      64,    True),
    (1, 1,  2 * 1024,       16,     1,      64,    True),
    (1, 1,  4 * 1024,       16,     1,      64,    True),
    (1, 1,  8 * 1024,       16,     1,      64,    True),
    (1, 1,  16 * 1024,      16,     1,      64,    True),
    (1, 1,  32 * 1024,      16,     1,      64,    True),
    (1, 1,  64 * 1024,      16,     1,      64,    True),
    (1, 1,  128 * 1024,     16,     1,      64,    True),

    (1, 1,  1 * 1024,       24,     1,      64,    True),
    (1, 1,  2 * 1024,       24,     1,      64,    True),
    (1, 1,  4 * 1024,       24,     1,      64,    True),
    (1, 1,  8 * 1024,       24,     1,      64,    True),
    (1, 1,  16 * 1024,      24,     1,      64,    True),
    (1, 1,  32 * 1024,      24,     1,      64,    True),
    (1, 1,  64 * 1024,      24,     1,      64,    True),
    (1, 1,  128 * 1024,     24,     1,      64,    True),

    (1, 1,  1 * 1024,       32,     1,      64,    True),
    (1, 1,  2 * 1024,       32,     1,      64,    True),
    (1, 1,  4 * 1024,       32,     1,      64,    True),
    (1, 1,  8 * 1024,       32,     1,      64,    True),
    (1, 1,  16 * 1024,      32,     1,      64,    True),
    (1, 1,  32 * 1024,      32,     1,      64,    True),
    (1, 1,  64 * 1024,      32,     1,      64,    True),
    (1, 1,  128 * 1024,     32,     1,      64,    True),

    (1, 1,  1 * 1024,       48,     1,      64,    True),
    (1, 1,  2 * 1024,       48,     1,      64,    True),
    (1, 1,  4 * 1024,       48,     1,      64,    True),
    (1, 1,  8 * 1024,       48,     1,      64,    True),
    (1, 1,  16 * 1024,      48,     1,      64,    True),
    (1, 1,  32 * 1024,      48,     1,      64,    True),
    (1, 1,  64 * 1024,      48,     1,      64,    True),
    (1, 1,  128 * 1024,     48,     1,      64,    True),

    (1, 1,  1 * 1024,       64,     1,      64,    True),
    (1, 1,  2 * 1024,       64,     1,      64,    True),
    (1, 1,  4 * 1024,       64,     1,      64,    True),
    (1, 1,  8 * 1024,       64,     1,      64,    True),
    (1, 1,  16 * 1024,      64,     1,      64,    True),
    (1, 1,  32 * 1024,      64,     1,      64,    True),
    (1, 1,  64 * 1024,      64,     1,      64,    True),
    (1, 1,  128 * 1024,     64,     1,      64,    True),

    (1, 1,  1 * 1024,       4,      1,      192,    True),
    (1, 1,  2 * 1024,       4,      1,      192,    True),
    (1, 1,  4 * 1024,       4,      1,      192,    True),
    (1, 1,  8 * 1024,       4,      1,      192,    True),
    (1, 1,  16 * 1024,      4,      1,      192,    True),
    (1, 1,  32 * 1024,      4,      1,      192,    True),
    (1, 1,  64 * 1024,      4,      1,      192,    True),
    (1, 1,  128 * 1024,     4,      1,      192,    True),

    (1, 1,  1 * 1024,       8,      1,      192,    True),
    (1, 1,  2 * 1024,       8,      1,      192,    True),
    (1, 1,  4 * 1024,       8,      1,      192,    True),
    (1, 1,  8 * 1024,       8,      1,      192,    True),
    (1, 1,  16 * 1024,      8,      1,      192,    True),
    (1, 1,  32 * 1024,      8,      1,      192,    True),
    (1, 1,  64 * 1024,      8,      1,      192,    True),
    (1, 1,  128 * 1024,     8,      1,      192,    True),

    (1, 1,  1 * 1024,       16,     1,      192,    True),
    (1, 1,  2 * 1024,       16,     1,      192,    True),
    (1, 1,  4 * 1024,       16,     1,      192,    True),
    (1, 1,  8 * 1024,       16,     1,      192,    True),
    (1, 1,  16 * 1024,      16,     1,      192,    True),
    (1, 1,  32 * 1024,      16,     1,      192,    True),
    (1, 1,  64 * 1024,      16,     1,      192,    True),
    (1, 1,  128 * 1024,     16,     1,      192,    True),

    (1, 1,  1 * 1024,       24,     1,      192,    True),
    (1, 1,  2 * 1024,       24,     1,      192,    True),
    (1, 1,  4 * 1024,       24,     1,      192,    True),
    (1, 1,  8 * 1024,       24,     1,      192,    True),
    (1, 1,  16 * 1024,      24,     1,      192,    True),
    (1, 1,  32 * 1024,      24,     1,      192,    True),
    (1, 1,  64 * 1024,      24,     1,      192,    True),
    (1, 1,  128 * 1024,     24,     1,      192,    True),

    (1, 1,  1 * 1024,       32,     1,      192,    True),
    (1, 1,  2 * 1024,       32,     1,      192,    True),
    (1, 1,  4 * 1024,       32,     1,      192,    True),
    (1, 1,  8 * 1024,       32,     1,      192,    True),
    (1, 1,  16 * 1024,      32,     1,      192,    True),
    (1, 1,  32 * 1024,      32,     1,      192,    True),
    (1, 1,  64 * 1024,      32,     1,      192,    True),
    (1, 1,  128 * 1024,     32,     1,      192,    True),

    (1, 1,  1 * 1024,       48,     1,      192,    True),
    (1, 1,  2 * 1024,       48,     1,      192,    True),
    (1, 1,  4 * 1024,       48,     1,      192,    True),
    (1, 1,  8 * 1024,       48,     1,      192,    True),
    (1, 1,  16 * 1024,      48,     1,      192,    True),
    (1, 1,  32 * 1024,      48,     1,      192,    True),
    (1, 1,  64 * 1024,      48,     1,      192,    True),
    (1, 1,  128 * 1024,     48,     1,      192,    True),

    (1, 1,  1 * 1024,       64,     1,      192,    True),
    (1, 1,  2 * 1024,       64,     1,      192,    True),
    (1, 1,  4 * 1024,       64,     1,      192,    True),
    (1, 1,  8 * 1024,       64,     1,      192,    True),
    (1, 1,  16 * 1024,      64,     1,      192,    True),
    (1, 1,  32 * 1024,      64,     1,      192,    True),
    (1, 1,  64 * 1024,      64,     1,      192,    True),
    (1, 1,  128 * 1024,     64,     1,      192,    True),

    (1, 1,  1 * 1024,       4,      1,      128,    True),
    (1, 1,  2 * 1024,       4,      1,      128,    True),
    (1, 1,  4 * 1024,       4,      1,      128,    True),
    (1, 1,  8 * 1024,       4,      1,      128,    True),
    (1, 1,  16 * 1024,      4,      1,      128,    True),
    (1, 1,  32 * 1024,      4,      1,      128,    True),
    (1, 1,  64 * 1024,      4,      1,      128,    True),
    (1, 1,  128 * 1024,     4,      1,      128,    True),

    (1, 1,  1 * 1024,       8,      1,      128,    True),
    (1, 1,  2 * 1024,       8,      1,      128,    True),
    (1, 1,  4 * 1024,       8,      1,      128,    True),
    (1, 1,  8 * 1024,       8,      1,      128,    True),
    (1, 1,  16 * 1024,      8,      1,      128,    True),
    (1, 1,  32 * 1024,      8,      1,      128,    True),
    (1, 1,  64 * 1024,      8,      1,      128,    True),
    (1, 1,  128 * 1024,     8,      1,      128,    True),

    (1, 1,  1 * 1024,       16,     1,      128,    True),
    (1, 1,  2 * 1024,       16,     1,      128,    True),
    (1, 1,  4 * 1024,       16,     1,      128,    True),
    (1, 1,  8 * 1024,       16,     1,      128,    True),
    (1, 1,  16 * 1024,      16,     1,      128,    True),
    (1, 1,  32 * 1024,      16,     1,      128,    True),
    (1, 1,  64 * 1024,      16,     1,      128,    True),
    (1, 1,  128 * 1024,     16,     1,      128,    True),

    (1, 1,  1 * 1024,       24,     1,      128,    True),
    (1, 1,  2 * 1024,       24,     1,      128,    True),
    (1, 1,  4 * 1024,       24,     1,      128,    True),
    (1, 1,  8 * 1024,       24,     1,      128,    True),
    (1, 1,  16 * 1024,      24,     1,      128,    True),
    (1, 1,  32 * 1024,      24,     1,      128,    True),
    (1, 1,  64 * 1024,      24,     1,      128,    True),
    (1, 1,  128 * 1024,     24,     1,      128,    True),

    (1, 1,  1 * 1024,       32,     1,      128,    True),
    (1, 1,  2 * 1024,       32,     1,      128,    True),
    (1, 1,  4 * 1024,       32,     1,      128,    True),
    (1, 1,  8 * 1024,       32,     1,      128,    True),
    (1, 1,  16 * 1024,      32,     1,      128,    True),
    (1, 1,  32 * 1024,      32,     1,      128,    True),
    (1, 1,  64 * 1024,      32,     1,      128,    True),
    (1, 1,  128 * 1024,     32,     1,      128,    True),

    (1, 1,  1 * 1024,       48,     1,      128,    True),
    (1, 1,  2 * 1024,       48,     1,      128,    True),
    (1, 1,  4 * 1024,       48,     1,      128,    True),
    (1, 1,  8 * 1024,       48,     1,      128,    True),
    (1, 1,  16 * 1024,      48,     1,      128,    True),
    (1, 1,  32 * 1024,      48,     1,      128,    True),
    (1, 1,  64 * 1024,      48,     1,      128,    True),
    (1, 1,  128 * 1024,     48,     1,      128,    True),

    (1, 1,  1 * 1024,       64,     1,      128,    True),
    (1, 1,  2 * 1024,       64,     1,      128,    True),
    (1, 1,  4 * 1024,       64,     1,      128,    True),
    (1, 1,  8 * 1024,       64,     1,      128,    True),
    (1, 1,  16 * 1024,      64,     1,      128,    True),
    (1, 1,  32 * 1024,      64,     1,      128,    True),
    (1, 1,  64 * 1024,      64,     1,      128,    True),
    (1, 1,  128 * 1024,     64,     1,      128,    True),

    (1, 1,  1 * 1024,       4,      1,      256,    True),
    (1, 1,  2 * 1024,       4,      1,      256,    True),
    (1, 1,  4 * 1024,       4,      1,      256,    True),
    (1, 1,  8 * 1024,       4,      1,      256,    True),
    (1, 1,  16 * 1024,      4,      1,      256,    True),
    (1, 1,  32 * 1024,      4,      1,      256,    True),
    (1, 1,  64 * 1024,      4,      1,      256,    True),
    (1, 1,  128 * 1024,     4,      1,      256,    True),

    (1, 1,  1 * 1024,       8,      1,      256,    True),
    (1, 1,  2 * 1024,       8,      1,      256,    True),
    (1, 1,  4 * 1024,       8,      1,      256,    True),
    (1, 1,  8 * 1024,       8,      1,      256,    True),
    (1, 1,  16 * 1024,      8,      1,      256,    True),
    (1, 1,  32 * 1024,      8,      1,      256,    True),
    (1, 1,  64 * 1024,      8,      1,      256,    True),
    (1, 1,  128 * 1024,     8,      1,      256,    True),

    (1, 1,  1 * 1024,       16,     1,      256,    True),
    (1, 1,  2 * 1024,       16,     1,      256,    True),
    (1, 1,  4 * 1024,       16,     1,      256,    True),
    (1, 1,  8 * 1024,       16,     1,      256,    True),
    (1, 1,  16 * 1024,      16,     1,      256,    True),
    (1, 1,  32 * 1024,      16,     1,      256,    True),
    (1, 1,  64 * 1024,      16,     1,      256,    True),
    (1, 1,  128 * 1024,     16,     1,      256,    True),
    
    (1, 1,  1 * 1024,       24,     1,      256,    True),
    (1, 1,  2 * 1024,       24,     1,      256,    True),
    (1, 1,  4 * 1024,       24,     1,      256,    True),
    (1, 1,  8 * 1024,       24,     1,      256,    True),
    (1, 1,  16 * 1024,      24,     1,      256,    True),
    (1, 1,  32 * 1024,      24,     1,      256,    True),
    (1, 1,  64 * 1024,      24,     1,      256,    True),
    (1, 1,  128 * 1024,     24,     1,      256,    True),
    
    (1, 1,  1 * 1024,       32,     1,      256,    True),
    (1, 1,  2 * 1024,       32,     1,      256,    True),
    (1, 1,  4 * 1024,       32,     1,      256,    True),
    (1, 1,  8 * 1024,       32,     1,      256,    True),
    (1, 1,  16 * 1024,      32,     1,      256,    True),
    (1, 1,  32 * 1024,      32,     1,      256,    True),
    (1, 1,  64 * 1024,      32,     1,      256,    True),
    (1, 1,  128 * 1024,     32,     1,      256,    True),
    
    (1, 1,  1 * 1024,       48,     1,      256,    True),
    (1, 1,  2 * 1024,       48,     1,      256,    True),
    (1, 1,  4 * 1024,       48,     1,      256,    True),
    (1, 1,  8 * 1024,       48,     1,      256,    True),
    (1, 1,  16 * 1024,      48,     1,      256,    True),
    (1, 1,  32 * 1024,      48,     1,      256,    True),
    (1, 1,  64 * 1024,      48,     1,      256,    True),
    (1, 1,  128 * 1024,     48,     1,      256,    True),
    
    (1, 1,  1 * 1024,       64,     1,      256,    True),
    (1, 1,  2 * 1024,       64,     1,      256,    True),
    (1, 1,  4 * 1024,       64,     1,      256,    True),
    (1, 1,  8 * 1024,       64,     1,      256,    True),
    (1, 1,  16 * 1024,      64,     1,      256,    True),
    (1, 1,  32 * 1024,      64,     1,      256,    True),
    (1, 1,  64 * 1024,      64,     1,      256,    True),
    (1, 1,  128 * 1024,     64,     1,      256,    True),

    # mtp = 2
    (1, 2,  1 * 1024,       4,      2,      64,    True),
    (1, 2,  2 * 1024,       4,      2,      64,    True),
    (1, 2,  4 * 1024,       4,      2,      64,    True),
    (1, 2,  8 * 1024,       4,      2,      64,    True),
    (1, 2,  16 * 1024,      4,      2,      64,    True),
    (1, 2,  32 * 1024,      4,      2,      64,    True),
    (1, 2,  64 * 1024,      4,      2,      64,    True),
    (1, 2,  128 * 1024,     4,      2,      64,    True),

    (1, 2,  1 * 1024,       8,      2,      64,    True),
    (1, 2,  2 * 1024,       8,      2,      64,    True),
    (1, 2,  4 * 1024,       8,      2,      64,    True),
    (1, 2,  8 * 1024,       8,      2,      64,    True),
    (1, 2,  16 * 1024,      8,      2,      64,    True),
    (1, 2,  32 * 1024,      8,      2,      64,    True),
    (1, 2,  64 * 1024,      8,      2,      64,    True),
    (1, 2,  128 * 1024,     8,      2,      64,    True),

    (1, 2,  1 * 1024,       16,     2,      64,    True),
    (1, 2,  2 * 1024,       16,     2,      64,    True),
    (1, 2,  4 * 1024,       16,     2,      64,    True),
    (1, 2,  8 * 1024,       16,     2,      64,    True),
    (1, 2,  16 * 1024,      16,     2,      64,    True),
    (1, 2,  32 * 1024,      16,     2,      64,    True),
    (1, 2,  64 * 1024,      16,     2,      64,    True),
    (1, 2,  128 * 1024,     16,     2,      64,    True),

    (1, 2,  1 * 1024,       24,     2,      64,    True),
    (1, 2,  2 * 1024,       24,     2,      64,    True),
    (1, 2,  4 * 1024,       24,     2,      64,    True),
    (1, 2,  8 * 1024,       24,     2,      64,    True),
    (1, 2,  16 * 1024,      24,     2,      64,    True),
    (1, 2,  32 * 1024,      24,     2,      64,    True),
    (1, 2,  64 * 1024,      24,     2,      64,    True),
    (1, 2,  128 * 1024,     24,     2,      64,    True),

    (1, 2,  1 * 1024,       32,     2,      64,    True),
    (1, 2,  2 * 1024,       32,     2,      64,    True),
    (1, 2,  4 * 1024,       32,     2,      64,    True),
    (1, 2,  8 * 1024,       32,     2,      64,    True),
    (1, 2,  16 * 1024,      32,     2,      64,    True),
    (1, 2,  32 * 1024,      32,     2,      64,    True),
    (1, 2,  64 * 1024,      32,     2,      64,    True),
    (1, 2,  128 * 1024,     32,     2,      64,    True),

    (1, 2,  1 * 1024,       48,     2,      64,    True),
    (1, 2,  2 * 1024,       48,     2,      64,    True),
    (1, 2,  4 * 1024,       48,     2,      64,    True),
    (1, 2,  8 * 1024,       48,     2,      64,    True),
    (1, 2,  16 * 1024,      48,     2,      64,    True),
    (1, 2,  32 * 1024,      48,     2,      64,    True),
    (1, 2,  64 * 1024,      48,     2,      64,    True),
    (1, 2,  128 * 1024,     48,     2,      64,    True),

    (1, 2,  1 * 1024,       64,     2,      64,    True),
    (1, 2,  2 * 1024,       64,     2,      64,    True),
    (1, 2,  4 * 1024,       64,     2,      64,    True),
    (1, 2,  8 * 1024,       64,     2,      64,    True),
    (1, 2,  16 * 1024,      64,     2,      64,    True),
    (1, 2,  32 * 1024,      64,     2,      64,    True),
    (1, 2,  64 * 1024,      64,     2,      64,    True),
    (1, 2,  128 * 1024,     64,     2,      64,    True),

    (1, 2,  1 * 1024,       4,      2,      192,    True),
    (1, 2,  2 * 1024,       4,      2,      192,    True),
    (1, 2,  4 * 1024,       4,      2,      192,    True),
    (1, 2,  8 * 1024,       4,      2,      192,    True),
    (1, 2,  16 * 1024,      4,      2,      192,    True),
    (1, 2,  32 * 1024,      4,      2,      192,    True),
    (1, 2,  64 * 1024,      4,      2,      192,    True),
    (1, 2,  128 * 1024,     4,      2,      192,    True),

    (1, 2,  1 * 1024,       8,      2,      192,    True),
    (1, 2,  2 * 1024,       8,      2,      192,    True),
    (1, 2,  4 * 1024,       8,      2,      192,    True),
    (1, 2,  8 * 1024,       8,      2,      192,    True),
    (1, 2,  16 * 1024,      8,      2,      192,    True),
    (1, 2,  32 * 1024,      8,      2,      192,    True),
    (1, 2,  64 * 1024,      8,      2,      192,    True),
    (1, 2,  128 * 1024,     8,      2,      192,    True),

    (1, 2,  1 * 1024,       16,     2,      192,    True),
    (1, 2,  2 * 1024,       16,     2,      192,    True),
    (1, 2,  4 * 1024,       16,     2,      192,    True),
    (1, 2,  8 * 1024,       16,     2,      192,    True),
    (1, 2,  16 * 1024,      16,     2,      192,    True),
    (1, 2,  32 * 1024,      16,     2,      192,    True),
    (1, 2,  64 * 1024,      16,     2,      192,    True),
    (1, 2,  128 * 1024,     16,     2,      192,    True),

    (1, 2,  1 * 1024,       24,     2,      192,    True),
    (1, 2,  2 * 1024,       24,     2,      192,    True),
    (1, 2,  4 * 1024,       24,     2,      192,    True),
    (1, 2,  8 * 1024,       24,     2,      192,    True),
    (1, 2,  16 * 1024,      24,     2,      192,    True),
    (1, 2,  32 * 1024,      24,     2,      192,    True),
    (1, 2,  64 * 1024,      24,     2,      192,    True),
    (1, 2,  128 * 1024,     24,     2,      192,    True),

    (1, 2,  1 * 1024,       32,     2,      192,    True),
    (1, 2,  2 * 1024,       32,     2,      192,    True),
    (1, 2,  4 * 1024,       32,     2,      192,    True),
    (1, 2,  8 * 1024,       32,     2,      192,    True),
    (1, 2,  16 * 1024,      32,     2,      192,    True),
    (1, 2,  32 * 1024,      32,     2,      192,    True),
    (1, 2,  64 * 1024,      32,     2,      192,    True),
    (1, 2,  128 * 1024,     32,     2,      192,    True),

    (1, 2,  1 * 1024,       48,     2,      192,    True),
    (1, 2,  2 * 1024,       48,     2,      192,    True),
    (1, 2,  4 * 1024,       48,     2,      192,    True),
    (1, 2,  8 * 1024,       48,     2,      192,    True),
    (1, 2,  16 * 1024,      48,     2,      192,    True),
    (1, 2,  32 * 1024,      48,     2,      192,    True),
    (1, 2,  64 * 1024,      48,     2,      192,    True),
    (1, 2,  128 * 1024,     48,     2,      192,    True),

    (1, 2,  1 * 1024,       64,     2,      192,    True),
    (1, 2,  2 * 1024,       64,     2,      192,    True),
    (1, 2,  4 * 1024,       64,     2,      192,    True),
    (1, 2,  8 * 1024,       64,     2,      192,    True),
    (1, 2,  16 * 1024,      64,     2,      192,    True),
    (1, 2,  32 * 1024,      64,     2,      192,    True),
    (1, 2,  64 * 1024,      64,     2,      192,    True),
    (1, 2,  128 * 1024,     64,     2,      192,    True),

    (1, 2,  1 * 1024,       4,      2,      128,    True),
    (1, 2,  2 * 1024,       4,      2,      128,    True),
    (1, 2,  4 * 1024,       4,      2,      128,    True),
    (1, 2,  8 * 1024,       4,      2,      128,    True),
    (1, 2,  16 * 1024,      4,      2,      128,    True),
    (1, 2,  32 * 1024,      4,      2,      128,    True),
    (1, 2,  64 * 1024,      4,      2,      128,    True),
    (1, 2,  128 * 1024,     4,      2,      128,    True),

    (1, 2,  1 * 1024,       8,      2,      128,    True),
    (1, 2,  2 * 1024,       8,      2,      128,    True),
    (1, 2,  4 * 1024,       8,      2,      128,    True),
    (1, 2,  8 * 1024,       8,      2,      128,    True),
    (1, 2,  16 * 1024,      8,      2,      128,    True),
    (1, 2,  32 * 1024,      8,      2,      128,    True),
    (1, 2,  64 * 1024,      8,      2,      128,    True),
    (1, 2,  128 * 1024,     8,      2,      128,    True),

    (1, 2,  1 * 1024,       16,     2,      128,    True),
    (1, 2,  2 * 1024,       16,     2,      128,    True),
    (1, 2,  4 * 1024,       16,     2,      128,    True),
    (1, 2,  8 * 1024,       16,     2,      128,    True),
    (1, 2,  16 * 1024,      16,     2,      128,    True),
    (1, 2,  32 * 1024,      16,     2,      128,    True),
    (1, 2,  64 * 1024,      16,     2,      128,    True),
    (1, 2,  128 * 1024,     16,     2,      128,    True),

    (1, 2,  1 * 1024,       24,     2,      128,    True),
    (1, 2,  2 * 1024,       24,     2,      128,    True),
    (1, 2,  4 * 1024,       24,     2,      128,    True),
    (1, 2,  8 * 1024,       24,     2,      128,    True),
    (1, 2,  16 * 1024,      24,     2,      128,    True),
    (1, 2,  32 * 1024,      24,     2,      128,    True),
    (1, 2,  64 * 1024,      24,     2,      128,    True),
    (1, 2,  128 * 1024,     24,     2,      128,    True),

    (1, 2,  1 * 1024,       32,     2,      128,    True),
    (1, 2,  2 * 1024,       32,     2,      128,    True),
    (1, 2,  4 * 1024,       32,     2,      128,    True),
    (1, 2,  8 * 1024,       32,     2,      128,    True),
    (1, 2,  16 * 1024,      32,     2,      128,    True),
    (1, 2,  32 * 1024,      32,     2,      128,    True),
    (1, 2,  64 * 1024,      32,     2,      128,    True),
    (1, 2,  128 * 1024,     32,     2,      128,    True),

    (1, 2,  1 * 1024,       48,     2,      128,    True),
    (1, 2,  2 * 1024,       48,     2,      128,    True),
    (1, 2,  4 * 1024,       48,     2,      128,    True),
    (1, 2,  8 * 1024,       48,     2,      128,    True),
    (1, 2,  16 * 1024,      48,     2,      128,    True),
    (1, 2,  32 * 1024,      48,     2,      128,    True),
    (1, 2,  64 * 1024,      48,     2,      128,    True),
    (1, 2,  128 * 1024,     48,     2,      128,    True),

    (1, 2,  1 * 1024,       64,     2,      128,    True),
    (1, 2,  2 * 1024,       64,     2,      128,    True),
    (1, 2,  4 * 1024,       64,     2,      128,    True),
    (1, 2,  8 * 1024,       64,     2,      128,    True),
    (1, 2,  16 * 1024,      64,     2,      128,    True),
    (1, 2,  32 * 1024,      64,     2,      128,    True),
    (1, 2,  64 * 1024,      64,     2,      128,    True),
    (1, 2,  128 * 1024,     64,     2,      128,    True),

    (1, 2,  1 * 1024,       4,      2,      256,    True),
    (1, 2,  2 * 1024,       4,      2,      256,    True),
    (1, 2,  4 * 1024,       4,      2,      256,    True),
    (1, 2,  8 * 1024,       4,      2,      256,    True),
    (1, 2,  16 * 1024,      4,      2,      256,    True),
    (1, 2,  32 * 1024,      4,      2,      256,    True),
    (1, 2,  64 * 1024,      4,      2,      256,    True),
    (1, 2,  128 * 1024,     4,      2,      256,    True),

    (1, 2,  1 * 1024,       8,      2,      256,    True),
    (1, 2,  2 * 1024,       8,      2,      256,    True),
    (1, 2,  4 * 1024,       8,      2,      256,    True),
    (1, 2,  8 * 1024,       8,      2,      256,    True),
    (1, 2,  16 * 1024,      8,      2,      256,    True),
    (1, 2,  32 * 1024,      8,      2,      256,    True),
    (1, 2,  64 * 1024,      8,      2,      256,    True),
    (1, 2,  128 * 1024,     8,      2,      256,    True),

    (1, 2,  1 * 1024,       16,     2,      256,    True),
    (1, 2,  2 * 1024,       16,     2,      256,    True),
    (1, 2,  4 * 1024,       16,     2,      256,    True),
    (1, 2,  8 * 1024,       16,     2,      256,    True),
    (1, 2,  16 * 1024,      16,     2,      256,    True),
    (1, 2,  32 * 1024,      16,     2,      256,    True),
    (1, 2,  64 * 1024,      16,     2,      256,    True),
    (1, 2,  128 * 1024,     16,     2,      256,    True),
    
    (1, 2,  1 * 1024,       24,     2,      256,    True),
    (1, 2,  2 * 1024,       24,     2,      256,    True),
    (1, 2,  4 * 1024,       24,     2,      256,    True),
    (1, 2,  8 * 1024,       24,     2,      256,    True),
    (1, 2,  16 * 1024,      24,     2,      256,    True),
    (1, 2,  32 * 1024,      24,     2,      256,    True),
    (1, 2,  64 * 1024,      24,     2,      256,    True),
    (1, 2,  128 * 1024,     24,     2,      256,    True),
    
    (1, 2,  1 * 1024,       32,     2,      256,    True),
    (1, 2,  2 * 1024,       32,     2,      256,    True),
    (1, 2,  4 * 1024,       32,     2,      256,    True),
    (1, 2,  8 * 1024,       32,     2,      256,    True),
    (1, 2,  16 * 1024,      32,     2,      256,    True),
    (1, 2,  32 * 1024,      32,     2,      256,    True),
    (1, 2,  64 * 1024,      32,     2,      256,    True),
    (1, 2,  128 * 1024,     32,     2,      256,    True),
    
    (1, 2,  1 * 1024,       48,     2,      256,    True),
    (1, 2,  2 * 1024,       48,     2,      256,    True),
    (1, 2,  4 * 1024,       48,     2,      256,    True),
    (1, 2,  8 * 1024,       48,     2,      256,    True),
    (1, 2,  16 * 1024,      48,     2,      256,    True),
    (1, 2,  32 * 1024,      48,     2,      256,    True),
    (1, 2,  64 * 1024,      48,     2,      256,    True),
    (1, 2,  128 * 1024,     48,     2,      256,    True),
    
    (1, 2,  1 * 1024,       64,     2,      256,    True),
    (1, 2,  2 * 1024,       64,     2,      256,    True),
    (1, 2,  4 * 1024,       64,     2,      256,    True),
    (1, 2,  8 * 1024,       64,     2,      256,    True),
    (1, 2,  16 * 1024,      64,     2,      256,    True),
    (1, 2,  32 * 1024,      64,     2,      256,    True),
    (1, 2,  64 * 1024,      64,     2,      256,    True),
    (1, 2,  128 * 1024,     64,     2,      256,    True),

    
]


# @pytest.mark.parametrize("b,s_q,mean_sk,h_q,h_kv,d,causal", test_configs)
# @pytest.mark.parametrize("torch_dtype,is_fp8",[
#         (torch.bfloat16, False),
#         (torch.float16, False),
#         (torch.bfloat16, True),
#         (torch.float16, True),
#     ])
def test_flash_kvcache(b, s_q, mean_sk, h_q, h_kv, d, causal, torch_dtype, is_fp8):

    run_single_test(b, s_q, mean_sk, h_q, h_kv, d, causal, is_fp8, torch_dtype)


if __name__ == "__main__":
    torch_dtype = torch.bfloat16
    is_fp8 = True

    for idx, config in enumerate(test_configs):
        b, s_q, mean_sk, h_q, h_kv, d, causal = config

        print("\n" + "=" * 80)
        print(
            f"Test {idx + 1}/{len(test_configs)}: "
            f"b={b}, s_q={s_q}, mean_sk={mean_sk}, "
            f"h_q={h_q}, h_kv={h_kv}, d={d}, "
            f"causal={causal}, dtype={torch_dtype}, fp8={is_fp8}"
        )
        print("=" * 80)

        test_flash_kvcache(
            b,
            s_q,
            mean_sk,
            h_q,
            h_kv,
            d,
            causal,
            torch_dtype,
            is_fp8,
        )
