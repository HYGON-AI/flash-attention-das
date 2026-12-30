# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""Noncausal draft attention and BF16 to E5M2 paged cache writes."""

import pytest
import torch


@pytest.fixture(scope="module")
def fa():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip(
            "DMTP paged FP8 tests require a visible HYGON HIP accelerator; "
            "CPU-only and CUDA-only hosts cannot execute this path"
        )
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


def _store_slots(tokens, page):
    total = 4 * page
    assert tokens <= total
    values = [0, page - 1, page, page + 1, 2 * page - 1, 2 * page, 3 * page, total - 1]
    slots = []
    for value in values + list(range(total)):
        value %= total
        if value not in slots:
            slots.append(value)
        if len(slots) == tokens:
            break
    if tokens > 1:
        slots[1] = -1
    return slots


def _check_store_kv_fp8(fa, layout, slot_dtype, slots, page):
    tokens = len(slots)
    slots = torch.tensor(slots, device="cuda", dtype=slot_dtype)
    k, v = torch.randn(2, tokens, 2, 256, device="cuda", dtype=torch.bfloat16).unbind()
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


@pytest.mark.parametrize("layout", ["NHD", "HND", "BLHNC"])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_store_kv_fp8(fa, layout, slot_dtype):
    torch.manual_seed(12)
    _check_store_kv_fp8(fa, layout, slot_dtype, [27, -1, 7, 6, 0], 7)


SIZE_STORE_TOKENS = (1, 2, 3, 4, 7, 8, 16, 17, 31, 32, 33, 64, 65, 129)
SIZE_STORE_PAGES = (7, 16, 17, 32, 63, 64, 65)
SIZE_STORE_CASES = ((5, 7),) + tuple(
    (tokens, candidates[i % len(candidates)])
    for i, tokens in enumerate(SIZE_STORE_TOKENS)
    for candidates in ([p for p in SIZE_STORE_PAGES if 4 * p >= tokens],)
)


@pytest.mark.parametrize("layout", ["NHD", "HND", "BLHNC"])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64], ids=["int32", "int64"])
@pytest.mark.parametrize("tokens,page", SIZE_STORE_CASES)
def test_store_kv_fp8_sizes(fa, layout, slot_dtype, tokens, page):
    torch.manual_seed(16000 + tokens + page)
    _check_store_kv_fp8(fa, layout, slot_dtype, _store_slots(tokens, page), page)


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


SIZE_Q_LENS = (1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65)
# The paged cache has 2 KV heads, so query heads must be a multiple of 2.
SIZE_HEADS = (2, 4, 8, 16, 32)
SIZE_PAGES = (7, 16, 17, 32, 63, 64, 65)
SIZE_WINDOWS = (-1, 1, 18, 41)
SIZE_LAYOUTS = ("NHD", "HND", "BLHNC")


def _dmtp_size_configs():
    configs = []
    for i, q_len in enumerate(SIZE_Q_LENS):
        configs.append((
            q_len,
            SIZE_HEADS[(i * 2) % len(SIZE_HEADS)],
            SIZE_PAGES[i % len(SIZE_PAGES)],
            SIZE_WINDOWS[i % len(SIZE_WINDOWS)],
            SIZE_LAYOUTS[i % len(SIZE_LAYOUTS)],
        ))
    for i, page in enumerate(SIZE_PAGES):
        configs.append((
            SIZE_Q_LENS[(i * 3) % len(SIZE_Q_LENS)],
            SIZE_HEADS[i % len(SIZE_HEADS)],
            page,
            SIZE_WINDOWS[(i + 1) % len(SIZE_WINDOWS)],
            SIZE_LAYOUTS[(i + 1) % len(SIZE_LAYOUTS)],
        ))
    return tuple(configs)


DMTP_CONFIGS = (
    (4, 16, 64, -1, "NHD"),
    (8, 16, 17, 41, "HND"),
    (5, 6, 7, 18, "BLHNC"),
    (9, 16, 16, -1, "BLHNC"),
) + _dmtp_size_configs()


@pytest.mark.parametrize("q_len,heads,page,window,layout", DMTP_CONFIGS)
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
