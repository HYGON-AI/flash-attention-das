# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""Check fused sigmoid gating against the public ungated sparse attention API."""

import pytest
import torch


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e5m2, torch.float8_e4m3fn])
@pytest.mark.parametrize("rows,heads,kv_heads,dim,width", [
    (5, 6, 2, 64, 31),      # Generic path
    (1, 12, 1, 256, 2051),  # Split-K decode
    (16, 16, 2, 256, 2051),
    (129, 8, 1, 256, 515),
    pytest.param(7, 8, 2, 64, 63, id="size_ext-r7-h8-kv2-d64-w63"),
    pytest.param(15, 8, 2, 64, 64, id="size_ext-r15-h8-kv2-d64-w64"),
    pytest.param(17, 8, 2, 64, 65, id="size_ext-r17-h8-kv2-d64-w65"),
    pytest.param(31, 8, 1, 256, 127, id="size_ext-r31-h8-kv1-d256-w127"),
    pytest.param(32, 8, 1, 256, 128, id="size_ext-r32-h8-kv1-d256-w128"),
    pytest.param(33, 8, 1, 256, 129, id="size_ext-r33-h8-kv1-d256-w129"),
    pytest.param(63, 16, 2, 256, 255, id="size_ext-r63-h16-kv2-d256-w255"),
    pytest.param(64, 16, 2, 256, 256, id="size_ext-r64-h16-kv2-d256-w256"),
    pytest.param(65, 16, 2, 256, 257, id="size_ext-r65-h16-kv2-d256-w257"),
    pytest.param(127, 8, 1, 256, 511, id="size_ext-r127-h8-kv1-d256-w511"),
    pytest.param(128, 8, 1, 256, 512, id="size_ext-r128-h8-kv1-d256-w512"),
    pytest.param(129, 8, 1, 256, 513, id="size_ext-r129-h8-kv1-d256-w513"),
    pytest.param(1, 16, 2, 256, 2047, id="size_ext-r1-h16-kv2-d256-w2047"),
    pytest.param(1, 16, 2, 256, 2048, id="size_ext-r1-h16-kv2-d256-w2048"),
    pytest.param(1, 16, 2, 256, 2049, id="size_ext-r1-h16-kv2-d256-w2049"),
    pytest.param(15, 6, 2, 64, 1023, id="size_ext_more-r15-h6-kv2-d64-w1023"),
    pytest.param(16, 6, 2, 64, 1024, id="size_ext_more-r16-h6-kv2-d64-w1024"),
    pytest.param(17, 6, 2, 64, 1025, id="size_ext_more-r17-h6-kv2-d64-w1025"),
    pytest.param(31, 12, 4, 64, 255, id="size_ext_more-r31-h12-kv4-d64-w255"),
    pytest.param(32, 12, 4, 64, 256, id="size_ext_more-r32-h12-kv4-d64-w256"),
    pytest.param(33, 12, 4, 64, 257, id="size_ext_more-r33-h12-kv4-d64-w257"),
    pytest.param(1, 12, 1, 256, 4095, id="size_ext_more-r1-h12-kv1-d256-w4095"),
    pytest.param(1, 12, 1, 256, 4096, id="size_ext_more-r1-h12-kv1-d256-w4096"),
    pytest.param(1, 12, 1, 256, 4097, id="size_ext_more-r1-h12-kv1-d256-w4097"),
])
def test_sparse_gqa_paged_gate(dtype, rows, heads, kv_heads, dim, width):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip(
            "sparse GQA paged attention requires a visible HYGON HIP accelerator; "
            "CPU-only and CUDA-only hosts cannot execute this path"
        )
    from flash_attn import sparse_gqa_paged_attn_fp8_func, sparse_gqa_paged_attn_func

    torch.manual_seed(71)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.randn(rows, heads, dim, **opts)
    gate = torch.randn(rows, heads, 2 * dim, **opts)[..., :dim]
    storage = torch.randn(2, kv_heads, 3200, 2 * dim, **opts).to(dtype)
    k, v = storage.transpose(1, 2).chunk(2, dim=-1)
    indices = torch.randint(6400, (rows, width), device="cuda", dtype=torch.int32)
    indices[:, -3:] = -1
    if rows > 1:
        indices[1].fill_(-1)
    args = (q, k, v, indices, indices.new_tensor([[1, 0]]), indices.new_zeros(rows))
    fn, scales = sparse_gqa_paged_attn_func, {}
    if dtype != torch.bfloat16:
        fn = sparse_gqa_paged_attn_fp8_func
        scales = dict(
            k_scale=torch.tensor(0.5, device="cuda"), v_scale=torch.tensor(1.5, device="cuda")
        )

    plain = fn(*args, **scales)
    assert plain[0].count_nonzero()
    out = torch.full((rows, heads, dim + 8), float("nan"), **opts)
    view = out[..., :dim]

    def check():
        expected = (plain.float() * gate.float().sigmoid()).bfloat16()
        torch.testing.assert_close(view, expected, atol=3e-5, rtol=0.008)
        assert out[..., dim:].isnan().all()
        if rows > 1:
            assert not view[1].count_nonzero()

    assert fn(*args, out=view, gate=gate, **scales) is view
    check()
    if dtype == torch.float8_e5m2 and rows == 16:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn(*args, out=view, gate=gate, **scales)
        gate.neg_()
        view.fill_(float("nan"))
        graph.replay()
        check()


@pytest.mark.parametrize("page,group", [(64, 8), (2144, 8), (2176, 8), (3200, 8),
                                        (2048, 12), (2144, 12), (2176, 12), (3200, 12), (4096, 12)])
def test_sparse_gqa_paged_prefill_page_lookup(page, group):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip(
            "sparse GQA page lookup requires a visible HYGON HIP accelerator; "
            "CPU-only and CUDA-only hosts cannot execute this path"
        )
    from flash_attn import sparse_gqa_paged_attn_fp8_func

    torch.manual_seed(4203)
    rows, heads, length = 4097, (1 if group == 12 else 2), 131072
    pages = (length + page - 1) // page
    q = torch.randn(rows, heads * group, 256, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(pages, heads, page, 512, device="cuda", dtype=q.dtype).to(torch.float8_e5m2)
    k, v = kv.transpose(1, 2).chunk(2, dim=-1)
    ids = torch.randint(length, (rows, 2051), device="cuda", dtype=torch.int32)
    ids[:, :3] = ids.new_tensor([page - 1, page, page + 1])
    table = torch.arange(pages - 1, -1, -1, device="cuda", dtype=torch.int32)[None, :]
    scale = torch.ones((), device="cuda")
    out = sparse_gqa_paged_attn_fp8_func(q, k, v, ids, table, ids.new_zeros(rows),
                                        k_scale=scale, v_scale=scale)
    # Keep the reference independent of the device page lookup.
    sample = torch.tensor([0, 1, rows // 2, rows - 1], device="cuda")
    logical = ids[sample].long()
    selected = kv.float().transpose(1, 2)[pages - 1 - logical // page, logical % page]
    keys, values = selected.transpose(1, 2).chunk(2, dim=-1)
    query = q[sample].float().reshape(-1, heads, group, 256)
    prob = ((query @ keys.transpose(-1, -2)) / 16).softmax(-1)
    torch.testing.assert_close(out[sample].float(), (prob @ values).reshape_as(out[sample]),
                               atol=0.01, rtol=0.01)


@pytest.mark.parametrize("page,kv_heads", [(2176, 2), (2144, 1)])
def test_sparse_gqa_paged_g8_grouped_prefill(page, kv_heads):
    """Overlapping rows, partial quads, an odd tail and device-side rerouting."""
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip(
            "G8 grouped sparse prefill requires a visible HYGON HIP accelerator; "
            "CPU-only and CUDA-only hosts cannot execute this path"
        )
    from flash_attn import sparse_gqa_paged_attn_fp8_func

    torch.manual_seed(1729)
    rows, heads = 4097, 8 * kv_heads
    opts = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.randn(rows, heads, 256, **opts)
    gate = torch.randn(rows, heads, 512, **opts)[..., :256]
    kv = torch.randn(2, kv_heads, page, 512, **opts).to(torch.float8_e5m2)
    k, v = kv.transpose(1, 2).chunk(2, dim=-1)
    # Logical page 1 maps to physical page 0. Use padded metadata and out.
    ids = torch.full((rows, 2056), -1, device="cuda", dtype=torch.int32)[:, :2051]
    ids[:, :2048] = torch.arange(2048, device="cuda")
    ids[1::2, :2048] += 128
    ids[:, 2048:] = ids.new_tensor([2800, 2801, 2802])
    ids[0, 2049] = -1
    ids[2].fill_(-1)
    table = ids.new_tensor([[1, 0, -1], [0, 1, -1]])[:, :2]
    owner = ids.new_zeros(rows)
    ks, vs = torch.tensor(0.5, device="cuda"), torch.tensor(1.25, device="cuda")
    buf = torch.full((rows + 2, heads, 264), float("nan"), **opts)
    out = buf[1:-1, :, :256]
    sample = [0, 1, 2, 3, rows - 1]

    def run():
        return sparse_gqa_paged_attn_fp8_func(q, k, v, ids, table, owner,
                                               out=out, k_scale=ks, v_scale=vs, gate=gate)

    def check():
        assert buf[0].isnan().all() and buf[-1].isnan().all() and buf[..., 256:].isnan().all()
        assert out.isfinite().all()
        for row in sample:
            logical = ids[row][ids[row] >= 0].long()
            if not logical.numel():
                assert not out[row].count_nonzero()
                continue
            physical = table[owner[row].long(), logical // page].long()
            tokens = kv.view(torch.uint8)[physical, :, logical % page].view(kv.dtype).float().transpose(0, 1)
            keys, values = tokens.chunk(2, dim=-1)
            query = q[row].float().reshape(kv_heads, 8, 256)
            p = ((query @ keys.transpose(-1, -2)) * (ks / 16)).softmax(-1)
            y = ((p @ values) * vs).reshape(heads, 256).bfloat16()
            expected = (y.float() * gate[row].float().sigmoid()).bfloat16()
            torch.testing.assert_close(out[row], expected, atol=0.01, rtol=0.01)

    assert run() is out
    check()
    original = out.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    # A duplicate contributes twice. Request ownership and device scales
    # may also change between replays without changing any tensor address.
    saved = ids[0].clone()
    ids[0, :2048] = ids[0, :4].clone().repeat(512)
    vs.fill_(0.75)
    out.fill_(float("nan"))
    graph.replay()
    check()
    ids[0].copy_(saved)
    owner[1] = 1
    out.fill_(float("nan"))
    graph.replay()
    check()
    owner[1] = 0
    vs.fill_(1.25)
    out.fill_(float("nan"))
    graph.replay()
    assert torch.equal(out, original)
