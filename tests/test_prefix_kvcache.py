# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import math
import random

import torch
import triton

from flash_attn import flash_attn_varlen_func
torch.set_printoptions(precision=4, profile="default", sci_mode=False)

# ----------------- scaled dot-product -----------------
def scaled_dot_product_attention(query, key, value, h_q, h_kv, is_causal=False):
    query = query.float()
    key = key.float()
    value = value.float()
    key = key.repeat_interleave(h_q // h_kv, dim=0)
    value = value.repeat_interleave(h_q // h_kv, dim=0)
    tmp = query @ key.transpose(-2, -1)
    attn_weight = query @ key.transpose(-2, -1) / math.sqrt(query.size(-1))
    if is_causal:
        s_q = query.shape[-2]
        s_k = key.shape[-2]
        attn_bias = torch.zeros(s_q, s_k, dtype=query.dtype)
        temp_mask = torch.ones(s_q, s_k, dtype=torch.bool).tril(diagonal=s_k - s_q)
        attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
        attn_bias.to(query.dtype)
        attn_weight += attn_bias
    lse = attn_weight.logsumexp(dim=-1)
    attn_weight = torch.softmax(attn_weight, dim=-1, dtype=torch.float32)
    return attn_weight @ value, lse

def scaled_dot_product_attention_int8(query, key, value, h_q, h_kv, k_scale, v_scale, is_causal=False):
    query = query.float()
    key = key.float()
    value = value.float()
    for i in range(key.shape[0]):
        key[i] = key[i] * k_scale[i]
        value[i] = value[i] * v_scale[i]
    key = key.repeat_interleave(h_q // h_kv, dim=0)
    value = value.repeat_interleave(h_q // h_kv, dim=0)
    attn_weight_temp = query @ key.transpose(-2, -1)
    attn_weight = query @ key.transpose(-2, -1) / math.sqrt(query.size(-1))
    if is_causal:
        s_q = query.shape[-2]
        s_k = key.shape[-2]
        attn_bias = torch.zeros(s_q, s_k, dtype=query.dtype)
        temp_mask = torch.ones(s_q, s_k, dtype=torch.bool).tril(diagonal=s_k - s_q)
        attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
        attn_bias.to(query.dtype)
        attn_weight += attn_bias
    lse = attn_weight.logsumexp(dim=-1)
    attn_weight = torch.softmax(attn_weight, dim=-1, dtype=torch.float32)
    return attn_weight @ value, lse

# ----------------- 对比函数 -----------------
def cal_diff(x: torch.Tensor, y: torch.Tensor, name: str, use_fp8: bool = False, is_e5m2: bool = False) -> None:
    torch_dtype = x.dtype
    x, y = x.double(), y.double()
    RMSE = ((x - y) * (x - y)).mean().sqrt().item()
    cos_diff = 1 - 2 * (x * y).sum().item() / max((x * x + y * y).sum().item(), 1e-12)
    amax_diff = (x - y).abs().max().item()
    print(f"{name}: {cos_diff=}, {RMSE=}, {amax_diff=}")
    if is_e5m2:
        assert cos_diff < 1e-2
    elif use_fp8:
        assert cos_diff < 1e-3
    else:
        assert cos_diff < (1e-4 if torch_dtype == torch.bfloat16 else 1e-5)


# ================= test_flash_kvcache (fp16/bf16) =================
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("varlen", [True])
@pytest.mark.parametrize("mha_type", ["mha", "mqa", "gqa"])
# @pytest.mark.parametrize("mha_type", ["mha", "mqa", "gqa"])
@pytest.mark.parametrize("d", [64, 128, 192, 256])
@pytest.mark.parametrize("b", [4])
@pytest.mark.parametrize(
    "s_q,mean_sk",
    [
        (16,   128),
        (64,   256),
        (128,  512),
        (256,  512),
        (512,  1024),
        (1024, 2048),
        (2048, 2048),
        (4096, 4096),
    ],
)
def test_flash_kvcache(b, s_q, mean_sk, mha_type, d, causal, varlen, dtype):
    if mha_type == "mha":
        h_q, h_kv = 16, 16
    elif mha_type == "mqa":
        h_q, h_kv = 16, 1
    else:  # gqa
        h_q, h_kv = 16, 4

    device = torch.device("cuda:0")
    torch.set_default_dtype(dtype)
    torch.set_default_device(device)
    random.seed(42)
    torch.manual_seed(42)

    print(f"{b=}, {s_q=}, {mean_sk=}, {h_q=}, {h_kv=}, {d=}, {causal=}, {varlen=}, {dtype=}")

    cache_seqlens = torch.full((b,), mean_sk, dtype=torch.int32)
    if varlen:
        for i in range(b):
            cache_seqlens[i] = max(int(random.normalvariate(mean_sk, mean_sk / 2)), s_q)
    total_seqlens = cache_seqlens.sum().item()
    max_seqlen = cache_seqlens.max().item()
    max_seqlen_pad = triton.cdiv(max_seqlen, 64) * 64

    q = torch.randn(b, s_q, h_q, d)
    block_size = 64
    block_table = torch.arange(b * max_seqlen_pad // block_size, dtype=torch.int32).view(b, max_seqlen_pad // block_size)
    blocked_k = torch.randn(block_table.numel(), block_size, h_kv, d)
    blocked_v = torch.randn(block_table.numel(), block_size, h_kv, d)
    for i in range(b):
        blocked_k.view(b, max_seqlen_pad, h_kv, d)[i, cache_seqlens[i].item():] = float("nan")
        blocked_v.view(b, max_seqlen_pad, h_kv, d)[i, cache_seqlens[i].item():] = float("nan")

    blocked_k_ = blocked_k.permute(0, 2, 1, 3).contiguous()
    blocked_v_ = blocked_v.permute(0, 2, 3, 1).contiguous()

    cu_seqlens_q = torch.arange(0, (b + 1) * s_q, step=s_q, dtype=torch.int32, device=q.device)
    q_varlen = q.reshape(b * s_q, h_q, d)

    out = flash_attn_varlen_func(
        q=q_varlen,
        k=blocked_k_,
        v=blocked_v_,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=s_q,
        seqused_k=cache_seqlens,
        max_seqlen_k=max_seqlen,
        block_table=block_table,
        causal=causal,
        layout="custom"
    )
    out_flash = out.view(b, s_q, h_q, d)

    out_torch = torch.empty(b, s_q, h_q, d, dtype=torch.float32)
    lse_torch = torch.empty(b, h_q, s_q, dtype=torch.float32)
    for i in range(b):
        begin = i * max_seqlen_pad
        end = begin + cache_seqlens[i]
        O, LSE = scaled_dot_product_attention(
            q[i].transpose(0, 1),
            blocked_k.view(-1, h_kv, d)[begin:end].transpose(0, 1),
            blocked_v.view(-1, h_kv, d)[begin:end].transpose(0, 1),
            h_q=h_q,
            h_kv=h_kv,
            is_causal=causal,
        )
        out_torch[i] = O.transpose(0, 1)
        lse_torch[i] = LSE

    print("Max abs diff out:", (out_flash - out_torch).abs().max().item())
    cal_diff(out_flash, out_torch, "out")


# ================= test_flash_kvcache_fp8 (e4m3/e5m2) =================
@pytest.mark.parametrize("torch_dtype", [torch.float8_e4m3fn])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize("mha_type", ["mha", "mqa", "gqa"])
@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize("b", [4])
@pytest.mark.parametrize("output_dtype", [torch.bfloat16])
@pytest.mark.parametrize(
    "s_q,mean_sk",
    [
        (16,   128),
        (64,   256),
        (128,  512),
        (256,  512),
        (512,  1024),
        (1024, 2048),
        (2043, 2048),
        (4077, 4096),
    ],
)
@torch.inference_mode()
def test_flash_kvcache_fp8(s_q, mean_sk, b, d, mha_type, causal, varlen, torch_dtype, output_dtype):
    arch = torch.cuda.get_device_properties("cuda").gcnArchName
    if "gfx928" in arch or "gfx936" in arch:
        pytest.skip(
            "FP8 Prefix KV-cache is not validated on gfx928/gfx936 because the "
            "required native FP8 kernel is unavailable on those architectures"
        )
    if d == 64:
        pytest.skip(
            "FP8 Prefix KV-cache D=64 has no supported CUTLASS kernel; current "
            "implementation supports only the D=128/256 kernel widths"
        )
    if arch.split(":", 1)[0] == "gfx92a" and d == 256 and torch_dtype == torch.float8_e4m3fn:
        pytest.skip(
            "FP8 E4M3 Prefix KV-cache D=256 is not supported by the gfx92a "
            "kernel capability boundary"
        )
    if mha_type == "mha":
        h_q, h_kv = 16, 16
    elif mha_type == "mqa":
        h_q, h_kv = 16, 1
    else:  # gqa
        h_q, h_kv = 16, 4

    device = torch.device("cuda:0")
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device(device)
    torch.manual_seed(42)
    random.seed(42)

    print(f"{b=}, {s_q=}, {mean_sk=}, {h_q=}, {h_kv=}, {d=}, {causal=}, {varlen=}, {torch_dtype=}, {output_dtype=}")

    cache_seqlens = torch.full((b,), mean_sk, dtype=torch.int32)
    if varlen:
        for i in range(b):
            cache_seqlens[i] = max(random.normalvariate(mean_sk, mean_sk / 2), s_q)

    total_seqlens = cache_seqlens.sum().item()
    max_seqlen = cache_seqlens.max().item()
    max_seqlen_pad = triton.cdiv(max_seqlen, 64) * 64
    print(f"{total_seqlens=}, {max_seqlen=}, {max_seqlen_pad=}")

    q = torch.randn(b, s_q, h_q, d)
    block_size = 64
    block_table = torch.arange(b * max_seqlen_pad // block_size, dtype=torch.int32).view(b, max_seqlen_pad // block_size)
    blocked_k = torch.randn(block_table.numel(), block_size, h_kv, d)
    blocked_v = torch.randn(block_table.numel(), block_size, h_kv, d)

    for i in range(b):
        blocked_k.view(b, max_seqlen_pad, h_kv, d)[i, cache_seqlens[i].item():] = float("nan")
        blocked_v.view(b, max_seqlen_pad, h_kv, d)[i, cache_seqlens[i].item():] = float("nan")

    q_fp8 = q.to(torch_dtype)
    blocked_k_fp8 = blocked_k.to(torch_dtype)
    blocked_v_fp8 = blocked_v.to(torch_dtype)

    q = q_fp8
    blocked_k_ = blocked_k_fp8.permute(0, 2, 1, 3).contiguous()
    blocked_v_ = blocked_v_fp8.permute(0, 2, 3, 1).contiguous()

    # FP8 descale contract: only None or a one-element 1.0 placeholder.
    q_descale, k_descale, v_descale = None, None, None

    cu_seqlens_q = torch.arange(0, (b + 1) * s_q, step=s_q, dtype=torch.int32, device=q.device)
    q_varlen = q.reshape(b * s_q, h_q, d)

    output = torch.zeros(b, s_q, h_q, d, dtype=output_dtype, device=q.device)  # 改用 output_dtype

    def flash_kvcache():
        out= flash_attn_varlen_func(
            q=q_varlen,
            k=blocked_k_,
            v=blocked_v_,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=s_q,
            seqused_k=cache_seqlens,
            max_seqlen_k=max_seqlen,
            block_table=block_table,
            causal=causal,
            layout="custom",
            out=output.view(b * s_q, h_q, d),
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
        )
        return out.view(b, s_q, h_q, d)

    def ref_kvcache():
        q_ = q_fp8.to(torch.float)
        blocked_k_ref = blocked_k_fp8.to(torch.float)
        blocked_v_ref = blocked_v_fp8.to(torch.float)
        out = torch.empty(b, s_q, h_q, d, dtype=torch.float32)
        lse = torch.empty(b, h_q, s_q, dtype=torch.float32)
        for i in range(b):
            begin = i * max_seqlen_pad
            end = begin + cache_seqlens[i]
            O, LSE = scaled_dot_product_attention(
                q_[i].transpose(0, 1),
                blocked_k_ref.view(-1, h_kv, d)[begin:end].transpose(0, 1),
                blocked_v_ref.view(-1, h_kv, d)[begin:end].transpose(0, 1),
                h_q=h_q,
                h_kv=h_kv,
                is_causal=causal,
            )
            out[i] = O.transpose(0, 1)
            lse[i] = LSE
        return out, lse

    out_flash = flash_kvcache()
    out_torch, lse_torch = ref_kvcache()

    cal_diff(out_flash, out_torch, "out", use_fp8=True, is_e5m2=(torch_dtype == torch.float8_e5m2))

# ============================================================================
# Expanded parameter-matrix tests
# Matrix focus: head_dim x layout x causal for block_size 64, seqlen/s_q
#               boundary matrix, mha/mqa/fp16/permuted block table, decode
#               head dims, FP8 head_dim/layout/descale, block_size 128/256/32
#               interface asymmetry, block_size 128 bshd d=256 regression,
#               deterministic repeat, error paths.
# NOTE: original tests use torch.set_default_device / set_default_dtype, so
#       every tensor here is created with an explicit device and dtype.
# ============================================================================

def _exp_prefix_ref_sdpa(query, key, value, h_q, h_kv, is_causal):
    query = query.float()
    key = key.float()
    value = value.float()
    key = key.repeat_interleave(h_q // h_kv, dim=0)
    value = value.repeat_interleave(h_q // h_kv, dim=0)
    attn = query @ key.transpose(-2, -1) / math.sqrt(query.size(-1))
    if is_causal:
        sq, sk = attn.shape[-2], attn.shape[-1]
        mask = torch.ones(sq, sk, dtype=torch.bool, device=query.device).tril(
            diagonal=sk - sq
        )
        attn = attn.masked_fill(~mask, float("-inf"))
    probs = torch.softmax(attn, dim=-1, dtype=torch.float32)
    probs = torch.nan_to_num(probs, nan=0.0)
    return probs @ value


def _exp_prefix_fmt_cache(k, v, layout):
    # k, v: [pages, block, hkv, d]
    if layout == "bshd":
        return k.contiguous(), v.contiguous()
    if layout == "bhsd":
        return k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()
    if layout == "custom":
        return (
            k.transpose(1, 2).contiguous(),
            v.transpose(1, 2).transpose(2, 3).contiguous(),
        )
    raise ValueError(f"Unsupported layout: {layout}")


def _exp_prefix_case(block_size=64, layout="custom", d=128, mha_type="gqa", s_q=16,
                     cache_seqlens=None, causal=True, dtype=torch.bfloat16, fp8=False,
                     permute=False, descale=None, use_out=False, seed=None, h_q=16,
                     poison=True):
    device = torch.device("cuda:0")
    if cache_seqlens is None:
        cache_seqlens = [256, 128]
    cs_list = [int(x) for x in cache_seqlens]
    b = len(cs_list)
    if mha_type == "mha":
        h_kv = h_q
    elif mha_type == "mqa":
        h_kv = 1
    else:
        h_kv = 4 if h_q == 16 else max(1, h_q // 4)
    layout_idx = {"custom": 0, "bhsd": 1, "bshd": 2}[layout]
    if seed is None:
        seed = 1000 + block_size + d + 3 * layout_idx + (1 if causal else 0) + s_q
        if fp8:
            seed += 7
    torch.manual_seed(seed)
    max_sk = max(cs_list)
    max_pad = ((max_sk + block_size - 1) // block_size) * block_size
    nblocks = max_pad // block_size
    n_pages = b * nblocks
    block_table = torch.arange(
        n_pages, dtype=torch.int32, device=device
    ).view(b, nblocks).clone()
    if permute:
        block_table = torch.randperm(
            n_pages, dtype=torch.int64, device=device
        ).to(torch.int32).view(b, nblocks)
    k_pages = torch.randn(n_pages, block_size, h_kv, d, device=device, dtype=dtype)
    v_pages = torch.randn(n_pages, block_size, h_kv, d, device=device, dtype=dtype)
    if poison:
        for i in range(b):
            n = cs_list[i]
            for j in range(nblocks):
                page = int(block_table[i, j].item())
                valid = max(0, min(block_size, n - j * block_size))
                if valid < block_size:
                    k_pages[page, valid:] = float("nan")
                    v_pages[page, valid:] = float("nan")
    q = torch.randn(b, s_q, h_q, d, device=device, dtype=dtype)
    if fp8:
        q_in = q.to(torch.float8_e4m3fn)
        k_in = k_pages.to(torch.float8_e4m3fn)
        v_in = v_pages.to(torch.float8_e4m3fn)
        q_ref, k_ref, v_ref = q_in.to(dtype), k_in.to(dtype), v_in.to(dtype)
        out_dtype = torch.bfloat16
    else:
        q_in, k_in, v_in = q, k_pages, v_pages
        q_ref, k_ref, v_ref = q, k_pages, v_pages
        out_dtype = dtype
    kf_in, vf_in = _exp_prefix_fmt_cache(k_in, v_in, layout)
    cs = torch.tensor(cs_list, dtype=torch.int32, device=device)
    cu_q = torch.arange(0, (b + 1) * s_q, step=s_q, dtype=torch.int32, device=device)
    q_varlen = q_in.reshape(b * s_q, h_q, d)
    out_arg = (
        torch.zeros(b * s_q, h_q, d, dtype=out_dtype, device=device)
        if use_out else None
    )
    if descale is None:
        qd = kd = vd = None
    elif descale == "scalar1":
        qd = kd = vd = torch.ones(1, device=device, dtype=torch.float32)
    elif descale == "bh1":
        qd = torch.ones(b, h_q, device=device, dtype=torch.float32)
        kd = vd = torch.ones(b, h_kv, device=device, dtype=torch.float32)
    else:
        raise ValueError(f"Unsupported descale: {descale}")
    out = flash_attn_varlen_func(
        q=q_varlen,
        k=kf_in,
        v=vf_in,
        cu_seqlens_q=cu_q,
        max_seqlen_q=s_q,
        seqused_k=cs,
        max_seqlen_k=max_sk,
        block_table=block_table,
        causal=causal,
        layout=layout,
        out=out_arg,
        q_descale=qd,
        k_descale=kd,
        v_descale=vd,
    )
    out = out.reshape(b, s_q, h_q, d)
    k_ref_flat = k_ref.reshape(n_pages * block_size, h_kv, d)
    v_ref_flat = v_ref.reshape(n_pages * block_size, h_kv, d)
    out_ref = torch.empty(b, s_q, h_q, d, dtype=torch.float32, device=device)
    for i in range(b):
        blocks = [int(x) for x in block_table[i].tolist()]
        n = cs_list[i]
        k_i = torch.cat(
            [k_ref_flat[p * block_size:(p + 1) * block_size] for p in blocks], dim=0
        )[:n]
        v_i = torch.cat(
            [v_ref_flat[p * block_size:(p + 1) * block_size] for p in blocks], dim=0
        )[:n]
        out_ref[i] = _exp_prefix_ref_sdpa(
            q_ref[i].transpose(0, 1),
            k_i.transpose(0, 1),
            v_i.transpose(0, 1),
            h_q,
            h_kv,
            causal,
        ).transpose(0, 1)
    return out, out_ref


def _exp_prefix_check(out, out_ref, tag, use_fp8=False):
    assert torch.isfinite(out).all(), (
        f"{tag}: non-finite output nan={int(torch.isnan(out).sum().item())}"
    )
    x, y = out.double(), out_ref.double()
    cos_diff = 1 - 2 * (x * y).sum().item() / max((x * x + y * y).sum().item(), 1e-12)
    amax = (x - y).abs().max().item()
    if use_fp8:
        thresh = 1e-3
    else:
        thresh = 1e-4 if out.dtype == torch.bfloat16 else 1e-5
    assert cos_diff < thresh, (
        f"{tag}: cos_diff={cos_diff:.6g} amax={amax:.6g} thresh={thresh}"
    )


def _exp_prefix_gfx_arch():
    if not torch.cuda.is_available() or torch.version.hip is None:
        return ""
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return getattr(props, "gcnArchName", "")


def _exp_prefix_skip_fp8_on_old_arch():
    arch = _exp_prefix_gfx_arch()
    if "gfx928" in arch or "gfx936" in arch:
        pytest.skip(
            "FP8 Prefix KV-cache is not validated on gfx928/gfx936 because the "
            "required native FP8 kernel is unavailable on those architectures"
        )


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("d", [64, 128, 192, 256])
@pytest.mark.parametrize("layout", ["custom", "bhsd", "bshd"])
def test_exp_prefix_block64_layout_head_dim_matrix(layout, d, causal):
    out, ref = _exp_prefix_case(
        block_size=64, layout=layout, d=d, mha_type="gqa", s_q=16,
        cache_seqlens=[256, 128], causal=causal, dtype=torch.bfloat16,
        seed=6100 + d + {"custom": 0, "bhsd": 1, "bshd": 2}[layout]
        + (7 if causal else 0),
    )
    _exp_prefix_check(out, ref, f"bs64 layout={layout} d={d} causal={causal}")


@pytest.mark.parametrize(
    "s_q,mean_sk,varlen",
    [
        (1, 64, False),
        (1, 65, False),
        (1, 127, False),
        (1, 129, False),
        (1, 2048, False),
        (2, 65, False),
        (4, 127, False),
        (7, 129, False),
        (15, 127, False),
        (16, 65, False),
        (16, 129, False),
        (16, 513, False),
        (65, 513, False),
        (128, 512, False),
        (256, 512, False),
        (16, 128, True),
        (64, 256, True),
        (1, 257, True),
    ],
)
def test_exp_prefix_seqlen_boundaries(s_q, mean_sk, varlen):
    if varlen:
        cs = [max(mean_sk, s_q), max(mean_sk // 2, s_q)]
    else:
        cs = [mean_sk, mean_sk]
    out, ref = _exp_prefix_case(
        block_size=64, layout="custom", d=128, mha_type="gqa", s_q=s_q,
        cache_seqlens=cs, causal=True, dtype=torch.bfloat16,
        seed=6200 + s_q + mean_sk,
    )
    _exp_prefix_check(
        out, ref, f"seqlen s_q={s_q} mean_sk={mean_sk} varlen={varlen}"
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mha_type", ["mha", "mqa"])
def test_exp_prefix_mha_mqa_dtype(mha_type, dtype):
    out, ref = _exp_prefix_case(
        block_size=64, layout="custom", d=128, mha_type=mha_type, s_q=16,
        cache_seqlens=[256, 128], causal=True, dtype=dtype,
        seed=6300 + (1 if dtype == torch.float16 else 0),
    )
    _exp_prefix_check(out, ref, f"mha_type={mha_type} dtype={dtype}")


@pytest.mark.parametrize("layout", ["custom", "bhsd", "bshd"])
def test_exp_prefix_permuted_block_table(layout):
    out, ref = _exp_prefix_case(
        block_size=64, layout=layout, d=128, mha_type="gqa", s_q=16,
        cache_seqlens=[256, 128], causal=True, dtype=torch.bfloat16,
        permute=True, seed=6350,
    )
    _exp_prefix_check(out, ref, f"permute layout={layout}")


@pytest.mark.parametrize(
    "layout,d,s_q,cs",
    [
        ("bshd", 256, 1, [257, 130]),
        ("bhsd", 192, 1, [257, 130]),
        ("bshd", 192, 1, [257, 130]),
        ("custom", 256, 1, [257, 130]),
    ],
)
def test_exp_prefix_decode_head_dim_layout(layout, d, s_q, cs):
    out, ref = _exp_prefix_case(
        block_size=64, layout=layout, d=d, mha_type="gqa", s_q=s_q,
        cache_seqlens=cs, causal=True, dtype=torch.bfloat16, seed=6400 + d,
    )
    _exp_prefix_check(out, ref, f"decode layout={layout} d={d}")


@pytest.mark.parametrize("layout", ["custom", "bshd"])
@pytest.mark.parametrize("d", [128, 192, 256])
def test_exp_prefix_fp8_head_dim_layout(d, layout):
    _exp_prefix_skip_fp8_on_old_arch()
    out, ref = _exp_prefix_case(
        block_size=64, layout=layout, d=d, mha_type="gqa", s_q=16,
        cache_seqlens=[256, 128], causal=True, dtype=torch.bfloat16,
        fp8=True, use_out=True,
        seed=6500 + d + (3 if layout == "bshd" else 0),
    )
    _exp_prefix_check(out, ref, f"fp8 d={d} layout={layout}", use_fp8=True)


@pytest.mark.parametrize("descale", ["scalar1", "bh1"])
def test_exp_prefix_fp8_descale_placeholder(descale):
    _exp_prefix_skip_fp8_on_old_arch()
    out, ref = _exp_prefix_case(
        block_size=64, layout="custom", d=128, mha_type="gqa", s_q=16,
        cache_seqlens=[256, 128], causal=True, dtype=torch.bfloat16,
        fp8=True, use_out=True, descale=descale, seed=6550,
    )
    _exp_prefix_check(out, ref, f"fp8 descale={descale}", use_fp8=True)


def test_exp_prefix_fp8_head_dim_64_unsupported():
    _exp_prefix_skip_fp8_on_old_arch()
    with pytest.raises(RuntimeError, match="CUTLASS FP8 supports head dim 128 or 256"):
        _exp_prefix_case(
            block_size=64, layout="custom", d=64, mha_type="gqa", s_q=16,
            cache_seqlens=[256, 128], causal=True, dtype=torch.bfloat16,
            fp8=True, use_out=True, seed=6560,
        )


@pytest.mark.parametrize(
    "layout,d",
    [("bshd", 128), ("bshd", 192), ("bhsd", 192), ("custom", 192)],
)
def test_exp_prefix_block_size_128_positive(layout, d):
    out, ref = _exp_prefix_case(
        block_size=128, layout=layout, d=d, mha_type="gqa", s_q=16,
        cache_seqlens=[256, 128], causal=True, dtype=torch.bfloat16,
        seed=6600 + d,
    )
    _exp_prefix_check(out, ref, f"bs128 layout={layout} d={d}")


def test_exp_prefix_bs128_bshd_d256_regression():
    """Known defect: block_size=128 layout=bshd head_dim=256 is unstable/NaN."""
    runs = []
    for _ in range(4):
        out, ref = _exp_prefix_case(
            block_size=128, layout="bshd", d=256, mha_type="gqa", s_q=16,
            cache_seqlens=[256, 128], causal=True, dtype=torch.bfloat16,
            seed=439, poison=False,
        )
        runs.append((out, ref))
    summary = []
    for i, (out, ref) in enumerate(runs):
        finite = bool(torch.isfinite(out).all().item())
        amax = (
            (out.float() - ref.float()).abs().max().item() if finite else float("nan")
        )
        summary.append(
            (i, finite, int(torch.isnan(out).sum().item()),
             float(out.float().abs().max().item()) if finite else float("nan"),
             amax)
        )
    deterministic = all(torch.equal(runs[0][0], r[0]) for r in runs[1:])
    assert deterministic, (
        f"bs128 bshd d256 repeated runs are not bitwise equal "
        f"(run, finite, nan, out_max, amax): {summary}"
    )
    for i, finite, nans, out_max, amax in summary:
        assert finite and amax < 1e-2, (
            f"bs128 bshd d256 run {i} wrong: finite={finite} nan={nans} "
            f"out_max={out_max} amax={amax}"
        )


@pytest.mark.parametrize("layout", ["custom", "bhsd", "bshd"])
def test_exp_prefix_block_size_32_rejected(layout):
    with pytest.raises(RuntimeError, match="divisible by 64"):
        _exp_prefix_case(
            block_size=32, layout=layout, d=128, mha_type="gqa", s_q=16,
            cache_seqlens=[256, 128], causal=True, dtype=torch.bfloat16,
            seed=6700,
        )


@pytest.mark.parametrize("layout", ["custom", "bhsd"])
def test_exp_prefix_block_size_128_layout_d128_rejected(layout):
    with pytest.raises(RuntimeError, match="divisible by 64"):
        _exp_prefix_case(
            block_size=128, layout=layout, d=128, mha_type="gqa", s_q=16,
            cache_seqlens=[256, 128], causal=True, dtype=torch.bfloat16,
            seed=6710,
        )


def test_exp_prefix_block_size_128_bshd_d64_rejected():
    with pytest.raises(
        RuntimeError, match="Prefix prefill only supports page block_size 128"
    ):
        _exp_prefix_case(
            block_size=128, layout="bshd", d=64, mha_type="gqa", s_q=16,
            cache_seqlens=[256, 128], causal=True, dtype=torch.bfloat16,
            seed=6720,
        )


def test_exp_prefix_block_size_256_bshd_rejected():
    with pytest.raises(
        RuntimeError, match="Prefix prefill only supports page block_size 128"
    ):
        _exp_prefix_case(
            block_size=256, layout="bshd", d=128, mha_type="gqa", s_q=16,
            cache_seqlens=[256, 128], causal=True, dtype=torch.bfloat16,
            seed=6730,
        )


@pytest.mark.parametrize("d", [96, 160])
def test_exp_prefix_unsupported_head_dim(d):
    with pytest.raises(AssertionError, match=r"UnSupport q\.shape\[-1\]"):
        _exp_prefix_case(
            block_size=64, layout="custom", d=d, mha_type="gqa", s_q=16,
            cache_seqlens=[256, 128], causal=True, dtype=torch.bfloat16,
            seed=6740 + d,
        )


@pytest.mark.parametrize(
    "block_size,layout,d,s_q,cs",
    [
        (64, "custom", 128, 16, [256, 128]),
        (64, "custom", 192, 16, [256, 128]),
        (64, "bshd", 128, 1, [257, 130]),
        (128, "bshd", 128, 1, [200, 200]),
    ],
)
def test_exp_prefix_repeat_deterministic(block_size, layout, d, s_q, cs):
    outs = []
    for _ in range(3):
        out, _ = _exp_prefix_case(
            block_size=block_size, layout=layout, d=d, mha_type="gqa", s_q=s_q,
            cache_seqlens=cs, causal=True, dtype=torch.bfloat16,
            seed=6800 + d + block_size,
        )
        outs.append(out)
    assert torch.equal(outs[0], outs[1]) and torch.equal(outs[0], outs[2]), (
        f"prefix repeat differs bs={block_size} layout={layout} d={d} s_q={s_q}"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-s"]))
