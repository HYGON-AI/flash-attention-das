# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""Noncausal draft attention and BF16 to E5M2 paged cache writes."""

import pytest
import torch


@pytest.fixture(scope="module")
def fa():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires a HIP device")
    import flash_attn

    return flash_attn


def _cache(layout, page):
    # Return the whole allocation and the per-layer views in the requested layout.
    if layout == "BLHNC":
        pool = torch.zeros(4, 3, 2, page, 512, dtype=torch.uint8, device="cuda")
        k, v = pool[:, 1].transpose(1, 2).chunk(2, dim=-1)
    else:
        shape = (2, page) if layout == "HND" else (page, 2)
        pool = torch.zeros(2, 4, *shape, 256, dtype=torch.float8_e5m2, device="cuda")
        k, v = pool.unbind()
    return pool, k, v


@pytest.mark.parametrize("layout", ["NHD", "HND", "BLHNC"])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_store_kv_fp8(fa, layout, slot_dtype):
    torch.manual_seed(12)
    page = 7
    slots = torch.tensor([27, -1, 7, 6, 0], device="cuda", dtype=slot_dtype)
    k, v = torch.randn(2, 5, 2, 256, device="cuda", dtype=torch.bfloat16).unbind()
    # At this rounding boundary, taking the reciprocal in FP64 changes the E5M2 byte.
    v[0].fill_(1.03125)
    pool, kc, vc = _cache(layout, page)
    expected, ek, ev = _cache(layout, page)
    pool.view(torch.uint8).fill_(85)
    expected.view(torch.uint8).fill_(85)
    live = slots[slots >= 0].long()
    for x, target, scale in ((k, ek, 0.5), (v, ev, 0.275)):
        if layout == "HND":
            target = target.transpose(1, 2)
        inv = torch.tensor(scale, device="cuda", dtype=torch.float32).reciprocal()
        quantized = (x.float() * inv).to(torch.float8_e5m2).view(torch.uint8)
        target.view(torch.uint8)[live // page, live % page] = quantized[slots >= 0]
    fa.store_kv_fp8_func(k, v, kc, vc, slots, kv_layout=layout, k_scale=0.5, v_scale=0.275)
    # Includes untouched slots and adjacent layers of the shared allocation.
    assert torch.equal(pool.view(torch.uint8), expected.view(torch.uint8))


def _attention_ref(q, k, v, table, lengths, window):
    result = torch.zeros_like(q, dtype=torch.float32)
    page = k.size(1)
    group = q.size(2) // k.size(2)
    for i, length in enumerate(lengths.tolist()):
        first = max(0, length - window) if window > 0 else 0
        pos = torch.arange(first, length, device=q.device)
        pages = table[i, pos // page].long()
        valid = (pages >= 0) & (pages < k.size(0))
        if not valid.any():
            continue
        idx = (pages[valid], pos[valid] % page)
        keys = k.float()[idx].repeat_interleave(group, dim=1)
        values = v.float()[idx].repeat_interleave(group, dim=1)
        logits = torch.einsum("qhd,khd->qhk", q[i].float(), keys) * (0.5 / 16)
        result[i] = torch.einsum("qhk,khd->qhd", logits.softmax(-1), values) * 2.0
    return result


@pytest.mark.parametrize("q_len,heads,page,window,layout", [
    (4, 16, 64, -1, "NHD"),
    (8, 16, 17, 41, "HND"),
    (5, 6, 7, 18, "BLHNC"),
    (9, 16, 16, -1, "BLHNC"),
])
@pytest.mark.parametrize("splits", [1, 3, None])
def test_dmtp_paged_attention(fa, q_len, heads, page, window, layout, splits):
    torch.manual_seed(51)
    q = torch.randn(3, q_len, heads, 256, device="cuda", dtype=torch.bfloat16) * 0.25
    _, k, v = _cache(layout, page)
    for x in (k, v):
        x.view(torch.float8_e5m2).copy_(torch.randn_like(x, dtype=torch.float32) * 0.5)
    table = torch.tensor(
        [[2, 0, -1, 1], [1, 7, 3, 0], [0, 1, 2, 3]], device="cuda", dtype=torch.int32
    )
    lengths = table.new_tensor([4 * page - 1, 3 * page - 2, 0])
    nk, nv = (x.view(torch.float8_e5m2) for x in (k, v))
    if layout == "HND":
        nk, nv = nk.transpose(1, 2), nv.transpose(1, 2)
    expected = _attention_ref(q, nk, nv, table, lengths, window)

    workspace = None
    if splits == 3:
        slots = q.numel() // 256 * splits
        workspace = (torch.empty(slots, 256, device="cuda"), torch.empty(slots, device="cuda"))
        q = q.flatten(0, 1)
    out = torch.full_like(q, float("nan"))
    actual = fa.dmtp_paged_attn_fp8_func(
        q, k, v, table, lengths, kv_layout=layout, window_size=window, num_splits=splits,
        workspace=workspace, out=out, k_scale=0.5, v_scale=2.0,
    )
    assert actual is out
    torch.testing.assert_close(actual.float().view_as(expected), expected, atol=0.004, rtol=0.01)
    assert not actual.view_as(expected)[2].count_nonzero()


@pytest.mark.parametrize("splits", [1, 2])
def test_missing_pages_excluded_from_softmax(fa, splits):
    # A zero-filled missing page in the denominator would turn 1.0 into 0.5.
    q = torch.zeros(3, 4, 16, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(1, 16, 2, 256, device="cuda", dtype=torch.float8_e5m2)
    v = torch.ones_like(k, dtype=torch.bfloat16).to(k.dtype)
    table = torch.tensor([[0, -1], [-1, 0], [-1, -1]], device="cuda", dtype=torch.int32)
    lengths = table.new_full((3,), 32)
    out = fa.dmtp_paged_attn_fp8_func(q, k, v, table, lengths, num_splits=splits)
    assert (out[:2] == 1).all()
    assert not out[2].count_nonzero()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fa.dmtp_paged_attn_fp8_func(q, k, v, table, lengths, num_splits=splits, out=out)
    lengths[0] = 0
    table[2, 1] = 0
    out.fill_(float("nan"))
    graph.replay()
    assert not out[0].count_nonzero()
    assert (out[1:] == 1).all()
