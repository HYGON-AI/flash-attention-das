# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

import random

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


def _format_kv_cache(key, value, layout):
    # Input caches use [pages, tokens, KV heads, head dim].
    if layout == 2:
        return key.contiguous(), value.contiguous()
    if layout not in (0, 1):
        raise ValueError(f"Unsupported PA layout: {layout}")

    key = key.transpose(1, 2)
    value = value.transpose(1, 2)
    if layout == 0:
        value = value.transpose(2, 3)
    return key.contiguous(), value.contiguous()


def run_single_test(b, s_q, mean_sk, h_q, h_kv, d, causal, is_fp8, torch_dtype, layout):
    device = torch.device("cuda:0")
    torch.manual_seed(0)
    random.seed(0)

    block_size = 64
    max_seqlen_pad = (mean_sk//block_size+1)*block_size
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

    blocked_k_, blocked_v_ = _format_kv_cache(blocked_k, blocked_v, layout)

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
            max_seqlen_k=mean_sk,
            return_softmax_lse=False,
            layout=layout,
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

    out_flash = flash_kvcache()
    out_torch = ref_kvcache()
    if is_fp8:
        atol=7e-2
    else :
        atol=1e-2
    assert torch.allclose(out_flash, out_torch, atol=atol, rtol=1e-2), (
        f"b={b}, s_q={s_q}, sk={mean_sk}, h_q={h_q}, h_kv={h_kv}, d={d}, "
        f"causal={causal}, fp8={is_fp8}, dtype={torch_dtype}, layout={layout}"
    )


test_configs = [
    (1, 1, 1025, 16, 16, 128, True),
    (20, 1, 16384, 28, 4, 128, True),
    (8, 1, 17408, 16, 2, 128, True),
    (240, 1, 2048, 6, 1, 128, True),
    (32, 1, 3584, 32, 8, 128, True),
    (64, 1, 3584, 16, 4, 128, True),
    (70, 1, 3584, 4, 1, 128, True),
    (80, 1, 3584, 32, 4, 128, True),
    (100, 1, 3584, 16, 2, 128, True),
    (80, 1, 3584, 8, 1, 128, True),
    (24, 1, 2048, 8, 1, 128, True),
    (32, 1, 2048, 8, 1, 128, True),
    (48, 1, 2048, 8, 1, 128, True),
    (48, 1, 1514, 10, 2, 128, True),
    (2, 1, 32402, 10, 2, 128, True),
    (1, 1, 51200, 10, 2, 128, True),
    (1, 1, 455, 24, 1, 128, True),
    (10, 1, 2048, 16, 2, 128, True),

    (1, 1, 1025, 16, 16, 256, True),
    (20, 1, 16384, 28, 4, 256, True),
    (8, 1, 17408, 16, 2, 256, True),
    (240, 1, 2048, 6, 1, 256, True),
    (32, 1, 3584, 32, 8, 256, True),
    (64, 1, 3584, 16, 4, 256, True),
    (70, 1, 3584, 4, 1, 256, True),
    (80, 1, 3584, 32, 4, 256, True),
    (100, 1, 3584, 16, 2, 256, True),
    (80, 1, 3584, 8, 1, 256, True),
    (24, 1, 2048, 8, 1, 256, True),
    (32, 1, 2048, 8, 1, 256, True),
    (48, 1, 2048, 8, 1, 256, True),
    (48, 1, 1514, 10, 2, 256, True),
    (2, 1, 32402, 10, 2, 256, True),
    (1, 1, 51200, 10, 2, 256, True),
    (1, 1, 455, 24, 1, 256, True),
    (10, 1, 2048, 16, 2, 256, True),
]


@pytest.mark.parametrize("layout", [0, 1, 2], ids=["custom", "bhsd", "bshd"])
@pytest.mark.parametrize("b,s_q,mean_sk,h_q,h_kv,d,causal", test_configs)
@pytest.mark.parametrize("torch_dtype,is_fp8",[
        (torch.bfloat16, False),
        (torch.float16, False),
        (torch.bfloat16, True),
    ])
def test_flash_kvcache(b, s_q, mean_sk, h_q, h_kv, d, causal, torch_dtype, is_fp8, layout):
    run_single_test(b, s_q, mean_sk, h_q, h_kv, d, causal, is_fp8, torch_dtype, layout)

# ============================================================================
# Expanded parameter-matrix tests
# Matrix focus: head_dim 64/192/64-256 with block_size 128, multi-query rows
#               (s_q>1), non-causal contract for s_q>1, varying cache_seqlens
#               with permuted block tables, layout parity, deterministic
#               repeat, error paths (dims / layout / rows / block size /
#               softcap / fp8 output dtype) and non-contiguous q.
# ============================================================================

def _exp_pa_case(b=2, s_q=1, h_q=8, h_kv=2, d=128, causal=True, is_fp8=False,
                 torch_dtype=torch.bfloat16, layout=2, block_size=64,
                 cache_seqlens=None, permute=False, seed=0, max_seqlen_k=None):
    device = torch.device("cuda:0")
    torch.manual_seed(seed)
    random.seed(seed)
    if cache_seqlens is None:
        cache_seqlens = [130, 200] if b == 2 else [130] * b
    cs_list = list(cache_seqlens)
    b = len(cs_list)
    cs = torch.tensor(cs_list, dtype=torch.int32, device=device)
    max_sk = max(cs_list)
    max_seqlen_pad = ((max_sk + block_size - 1) // block_size) * block_size
    nblocks = max_seqlen_pad // block_size
    n_pages = b * nblocks
    block_table = torch.arange(n_pages, dtype=torch.int32, device=device).view(b, nblocks).clone()
    if permute:
        block_table = torch.randperm(n_pages, dtype=torch.int64, device=device).to(
            torch.int32
        ).view(b, nblocks)
    blocked_k = torch.randn(n_pages, block_size, h_kv, d, device=device, dtype=torch_dtype)
    blocked_v = torch.randn(n_pages, block_size, h_kv, d, device=device, dtype=torch_dtype)
    q = torch.randn(b, s_q, h_q, d, device=device, dtype=torch_dtype)
    if is_fp8:
        fp8type = torch.float8_e5m2 if _uses_e5m2_kv(_get_gfx_arch()) else torch.float8_e4m3fn
        q = q.to(fp8type).to(torch_dtype)
        blocked_k = blocked_k.to(fp8type)
        blocked_v = blocked_v.to(fp8type)
    blocked_k_ref = blocked_k.to(torch_dtype)
    blocked_v_ref = blocked_v.to(torch_dtype)
    blocked_k_, blocked_v_ = _format_kv_cache(blocked_k, blocked_v, layout)
    out = flash_attn_with_kvcache(
        q,
        blocked_k_,
        blocked_v_,
        block_table=block_table,
        cache_seqlens=cs,
        causal=causal,
        num_splits=0,
        max_seqlen_k=max_sk if max_seqlen_k is None else max_seqlen_k,
        return_softmax_lse=False,
        layout=layout,
    )
    out_ref = torch.empty(b, s_q, h_q, d, dtype=torch.float32, device=device)
    k_ref_flat = blocked_k_ref.reshape(n_pages * block_size, h_kv, d)
    v_ref_flat = blocked_v_ref.reshape(n_pages * block_size, h_kv, d)
    for i in range(b):
        blocks = [int(x) for x in block_table[i].tolist()]
        n = cs_list[i]
        k_i = torch.cat(
            [k_ref_flat[p * block_size:(p + 1) * block_size] for p in blocks], dim=0
        )[:n]
        v_i = torch.cat(
            [v_ref_flat[p * block_size:(p + 1) * block_size] for p in blocks], dim=0
        )[:n]
        out_ref[i] = scaled_dot_product_attention(
            q[i].transpose(0, 1), k_i.transpose(0, 1), v_i.transpose(0, 1),
            h_q=h_q, h_kv=h_kv, is_causal=causal,
        ).transpose(0, 1)
    return out, out_ref.to(q.dtype)


def _exp_pa_assert(out, out_ref, tag, is_fp8=False):
    assert torch.isfinite(out).all(), f"{tag}: non-finite output"
    atol = 7e-2 if is_fp8 else 1e-2
    md = (out.float() - out_ref.float()).abs().max().item()
    assert torch.allclose(out, out_ref, atol=atol, rtol=1e-2), (
        f"{tag}: maxdiff={md:.6g} atol={atol}"
    )


_EXP_PA_CFGS = [
    ("bf16", torch.bfloat16, False),
    ("fp16", torch.float16, False),
    ("fp8_bf16", torch.bfloat16, True),
]


@pytest.mark.parametrize("layout", [0, 1, 2], ids=["custom", "bhsd", "bshd"])
@pytest.mark.parametrize("cfg_name,torch_dtype,is_fp8", _EXP_PA_CFGS)
@pytest.mark.parametrize("d", [64, 192])
def test_exp_pa_head_dim_layout_matrix(d, cfg_name, torch_dtype, is_fp8, layout):
    out, out_ref = _exp_pa_case(
        b=2, s_q=1, h_q=8, h_kv=2, d=d, causal=True, is_fp8=is_fp8,
        torch_dtype=torch_dtype, layout=layout, block_size=64,
        cache_seqlens=[130, 200], seed=4100 + d + layout,
    )
    _exp_pa_assert(out, out_ref, f"d={d} {cfg_name} layout={layout}", is_fp8=is_fp8)


@pytest.mark.parametrize("layout", [0, 1, 2], ids=["custom", "bhsd", "bshd"])
@pytest.mark.parametrize("torch_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("d", [64, 128, 192, 256])
def test_exp_pa_block_size_128_matrix(d, torch_dtype, layout):
    out, out_ref = _exp_pa_case(
        b=2, s_q=1, h_q=8, h_kv=2, d=d, causal=True,
        torch_dtype=torch_dtype, layout=layout, block_size=128,
        cache_seqlens=[130, 200], seed=4200 + d + layout,
    )
    _exp_pa_assert(out, out_ref, f"bs128 d={d} dtype={torch_dtype} layout={layout}")


_EXP_PA_MQ_SHAPES = [
    ("rows16_hq32_hkv8", 4, 32, 8, 128),
    ("rows64_hq8_hkv2", 16, 8, 2, 128),
    ("rows16_hq8_hkv1", 2, 8, 1, 128),
]


@pytest.mark.parametrize("layout", [0, 1, 2], ids=["custom", "bhsd", "bshd"])
@pytest.mark.parametrize("name,s_q,h_q,h_kv,d", _EXP_PA_MQ_SHAPES,
                         ids=[x[0] for x in _EXP_PA_MQ_SHAPES])
def test_exp_pa_multi_query_rows_positive(name, s_q, h_q, h_kv, d, layout):
    out, out_ref = _exp_pa_case(
        b=2, s_q=s_q, h_q=h_q, h_kv=h_kv, d=d, causal=True,
        torch_dtype=torch.bfloat16, layout=layout, block_size=64,
        cache_seqlens=[130, 200], seed=4300 + s_q + layout,
    )
    _exp_pa_assert(out, out_ref, f"mq {name} layout={layout}")


@pytest.mark.parametrize("layout", [0, 1, 2], ids=["custom", "bhsd", "bshd"])
@pytest.mark.parametrize("d", [64, 192, 256])
def test_exp_pa_multi_query_rows_bshd_head_dim(d, layout):
    out, out_ref = _exp_pa_case(
        b=2, s_q=4, h_q=32, h_kv=8, d=d, causal=True,
        torch_dtype=torch.bfloat16, layout=layout, block_size=64,
        cache_seqlens=[130, 200], seed=4400 + d + layout,
    )
    _exp_pa_assert(out, out_ref, f"mq d={d} layout={layout}")


@pytest.mark.parametrize("layout", [0, 1, 2], ids=["custom", "bhsd", "bshd"])
@pytest.mark.parametrize(
    "s_q,h_q,h_kv,d",
    [(2, 8, 1, 128), (4, 32, 8, 128), (16, 8, 2, 128)],
)
def test_exp_pa_causal_s_q_gt_1_matches(s_q, h_q, h_kv, d, layout):
    out, out_ref = _exp_pa_case(
        b=2, s_q=s_q, h_q=h_q, h_kv=h_kv, d=d, causal=True,
        torch_dtype=torch.bfloat16, layout=layout, block_size=64,
        cache_seqlens=[64, 128], seed=4500 + s_q + layout,
    )
    _exp_pa_assert(out, out_ref, f"causal s_q={s_q} layout={layout}")


@pytest.mark.parametrize("layout", [0, 1, 2], ids=["custom", "bhsd", "bshd"])
@pytest.mark.parametrize(
    "s_q,h_q,h_kv,d",
    [(2, 8, 1, 128), (4, 32, 8, 128), (16, 8, 2, 128)],
)
def test_exp_pa_non_causal_s_q_gt_1_regression(s_q, h_q, h_kv, d, layout):
    """Known defect: causal=False is ignored when s_q > 1 (output == causal)."""
    out_c, _ = _exp_pa_case(
        b=2, s_q=s_q, h_q=h_q, h_kv=h_kv, d=d, causal=True,
        torch_dtype=torch.bfloat16, layout=layout, block_size=64,
        cache_seqlens=[64, 128], seed=4500 + s_q + layout,
    )
    out_nc, ref_nc = _exp_pa_case(
        b=2, s_q=s_q, h_q=h_q, h_kv=h_kv, d=d, causal=False,
        torch_dtype=torch.bfloat16, layout=layout, block_size=64,
        cache_seqlens=[64, 128], seed=4500 + s_q + layout,
    )
    md = (out_nc.float() - ref_nc.float()).abs().max().item()
    assert not torch.equal(out_nc, out_c), (
        f"layout={layout} s_q={s_q}: causal=False output is bitwise equal to causal=True "
        f"(causal flag ignored); md vs non-causal ref={md:.4g}"
    )
    assert torch.allclose(out_nc, ref_nc, atol=1e-2, rtol=1e-2), (
        f"layout={layout} s_q={s_q}: non-causal maxdiff={md:.4g}"
    )


@pytest.mark.parametrize("permute", [False, True])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("layout", [0, 1, 2], ids=["custom", "bhsd", "bshd"])
def test_exp_pa_varying_cache_seqlens_permuted_blocks(layout, d, permute):
    out, out_ref = _exp_pa_case(
        b=3, s_q=1, h_q=8, h_kv=2, d=d, causal=True,
        torch_dtype=torch.bfloat16, layout=layout, block_size=64,
        cache_seqlens=[17, 70, 129], permute=permute, seed=4600 + d + layout,
    )
    _exp_pa_assert(
        out, out_ref, f"varying permute={permute} d={d} layout={layout}"
    )


def test_exp_pa_layout_parity_and_repeat_determinism():
    outs = []
    for layout in (0, 1, 2):
        out, _ = _exp_pa_case(
            b=2, s_q=1, h_q=8, h_kv=2, d=128, causal=True,
            torch_dtype=torch.bfloat16, layout=layout, block_size=64,
            cache_seqlens=[130, 200], seed=4700,
        )
        outs.append(out)
    assert torch.equal(outs[0], outs[1]), "layout custom vs bhsd outputs differ"
    assert torch.equal(outs[0], outs[2]), "layout custom vs bshd outputs differ"
    again, _ = _exp_pa_case(
        b=2, s_q=1, h_q=8, h_kv=2, d=128, causal=True,
        torch_dtype=torch.bfloat16, layout=2, block_size=64,
        cache_seqlens=[130, 200], seed=4700,
    )
    assert torch.equal(outs[2], again), "repeated PA call is not bitwise deterministic"


def _exp_pa_raw_inputs(b=2, s_q=1, h_q=8, h_kv=2, d=128, block_size=64, max_sk=128,
                       dtype=torch.bfloat16, layout=2, seed=0):
    device = torch.device("cuda:0")
    torch.manual_seed(seed)
    nblocks = (max_sk + block_size - 1) // block_size
    n_pages = b * nblocks
    cs = torch.full((b,), max_sk, dtype=torch.int32, device=device)
    bt = torch.arange(n_pages, dtype=torch.int32, device=device).view(b, nblocks)
    q = torch.randn(b, s_q, h_q, d, device=device, dtype=dtype)
    k = torch.randn(n_pages, block_size, h_kv, d, device=device, dtype=dtype)
    v = torch.randn_like(k)
    if layout == 2:
        kf, vf = k, v
    elif layout == 1:
        kf, vf = k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()
    else:
        kf = k.transpose(1, 2).contiguous()
        vf = v.transpose(1, 2).transpose(2, 3).contiguous()
    return q, kf, vf, bt, cs, max_sk


@pytest.mark.parametrize("d", [32, 48, 80, 96, 160, 320])
def test_exp_pa_unsupported_head_dim(d):
    q, kf, vf, bt, cs, max_sk = _exp_pa_raw_inputs(d=d, seed=4800 + d)
    with pytest.raises(AssertionError, match=r"UnSupport q\.shape\[-1\]"):
        flash_attn_with_kvcache(
            q, kf, vf, block_table=bt, cache_seqlens=cs, causal=True,
            num_splits=0, max_seqlen_k=max_sk, return_softmax_lse=False, layout=2,
        )


@pytest.mark.parametrize("d", [64, 192])
def test_exp_pa_fp8_requires_bf16_output(d):
    device = torch.device("cuda:0")
    torch.manual_seed(4900 + d)
    b, block_size, max_sk, h_q, h_kv = 2, 64, 128, 8, 2
    n_pages = b * (max_sk // block_size)
    cs = torch.full((b,), max_sk, dtype=torch.int32, device=device)
    bt = torch.arange(n_pages, dtype=torch.int32, device=device).view(b, max_sk // block_size)
    q = torch.randn(b, 1, h_q, d, device=device, dtype=torch.float16)
    k = torch.randn(n_pages, block_size, h_kv, d, device=device, dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    v = torch.randn(n_pages, block_size, h_kv, d, device=device, dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    with pytest.raises(RuntimeError, match="BF16 output"):
        flash_attn_with_kvcache(
            q, k, v, block_table=bt, cache_seqlens=cs, causal=True,
            num_splits=0, max_seqlen_k=max_sk, return_softmax_lse=False, layout=2,
        )


def test_exp_pa_softcap_unsupported():
    q, kf, vf, bt, cs, max_sk = _exp_pa_raw_inputs(seed=4990)
    with pytest.raises(ValueError, match="softcap is not supported by paged attention"):
        flash_attn_with_kvcache(
            q, kf, vf, block_table=bt, cache_seqlens=cs, causal=True,
            num_splits=0, max_seqlen_k=max_sk, return_softmax_lse=False,
            layout=2, softcap=1.0,
        )


def test_exp_pa_invalid_layout_regression_or_contract():
    q, kf, vf, bt, cs, max_sk = _exp_pa_raw_inputs(seed=4991)
    with pytest.raises(RuntimeError, match="PA layout must be 0, 1 or 2"):
        flash_attn_with_kvcache(
            q, kf, vf, block_table=bt, cache_seqlens=cs, causal=True,
            num_splits=0, max_seqlen_k=max_sk, return_softmax_lse=False, layout=3,
        )


@pytest.mark.parametrize("block_size", [16, 32, 256])
def test_exp_pa_invalid_block_size(block_size):
    q, kf, vf, bt, cs, max_sk = _exp_pa_raw_inputs(
        block_size=block_size, max_sk=block_size, seed=4992 + block_size
    )
    with pytest.raises(RuntimeError, match="64-token or 128-token"):
        flash_attn_with_kvcache(
            q, kf, vf, block_table=bt, cache_seqlens=cs, causal=True,
            num_splits=0, max_seqlen_k=max_sk, return_softmax_lse=False, layout=2,
        )


def test_exp_pa_rows_over_64_rejected():
    q, kf, vf, bt, cs, max_sk = _exp_pa_raw_inputs(
        s_q=17, h_q=8, h_kv=2, d=128, layout=2, seed=4993
    )
    with pytest.raises(RuntimeError, match="at most 64 query rows"):
        flash_attn_with_kvcache(
            q, kf, vf, block_table=bt, cache_seqlens=cs, causal=True,
            num_splits=0, max_seqlen_k=max_sk, return_softmax_lse=False, layout=2,
        )


def test_exp_pa_odd_rows_over_32_rejected():
    q, kf, vf, bt, cs, max_sk = _exp_pa_raw_inputs(
        s_q=11, h_q=3, h_kv=1, d=128, layout=0, seed=4994
    )
    with pytest.raises(RuntimeError, match="even number of query rows"):
        flash_attn_with_kvcache(
            q, kf, vf, block_table=bt, cache_seqlens=cs, causal=True,
            num_splits=0, max_seqlen_k=max_sk, return_softmax_lse=False, layout=0,
        )


def test_exp_pa_noncontiguous_q_matches_contiguous():
    device = torch.device("cuda:0")
    torch.manual_seed(4995)
    b, s_q, h_q, h_kv, d, block_size, max_sk = 2, 1, 8, 2, 128, 64, 128
    n_pages = b * (max_sk // block_size)
    cs = torch.full((b,), max_sk, dtype=torch.int32, device=device)
    bt = torch.arange(n_pages, dtype=torch.int32, device=device).view(b, max_sk // block_size)
    k = torch.randn(n_pages, block_size, h_kv, d, device=device, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    q_big = torch.randn(b, 2, h_q, d, device=device, dtype=torch.bfloat16)
    q_strided = q_big[:, :1]
    assert not q_strided.is_contiguous()
    out_s = flash_attn_with_kvcache(
        q_strided, k, v, block_table=bt, cache_seqlens=cs, causal=True,
        num_splits=0, max_seqlen_k=max_sk, return_softmax_lse=False, layout=2,
    )
    out_c = flash_attn_with_kvcache(
        q_strided.contiguous(), k, v, block_table=bt, cache_seqlens=cs, causal=True,
        num_splits=0, max_seqlen_k=max_sk, return_softmax_lse=False, layout=2,
    )
    assert torch.isfinite(out_s).all()
    assert torch.equal(out_s, out_c), "non-contiguous q output differs from contiguous q"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-s"]))
