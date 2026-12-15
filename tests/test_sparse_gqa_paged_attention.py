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
])
def test_sparse_gqa_paged_gate(dtype, rows, heads, kv_heads, dim, width):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires a HIP device")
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
