# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""Public-API regressions for QSA backward, independent of captured training data."""

import pytest
import torch

from flash_attn import sparse_gqa_attention_backward


def _blocks(live):
    n = live.size(1)
    ids = torch.arange(n, device=live.device, dtype=torch.int32)
    indices = torch.where(live, ids, n).sort(dim=1).values.contiguous()
    return live.sum(dim=1, dtype=torch.int32), indices


def _pack(mask):
    shifts = torch.arange(8, dtype=torch.uint8, device=mask.device)
    groups = mask.view(-1, mask.size(-2), mask.size(-1) // 8, 8)
    return (groups.byte() << shifts).sum(-1, dtype=torch.uint8)


def _lists(partial, full):
    n, c, width = partial.shape
    tensors = (*_blocks(partial.reshape(-1, width)), *_blocks(full.reshape(-1, width)))
    return tuple(x.reshape(n, 1, c, *x.shape[1:]) for x in tensors)


@pytest.mark.parametrize("s,h", [
    (448, 8), (2048, 16), (16256, 16), (16384, 16),
    pytest.param(64, 8, id="size_ext-s64-h8"),
    pytest.param(128, 16, id="size_ext-s128-h16"),
    pytest.param(192, 8, id="size_ext-s192-h8"),
    pytest.param(256, 16, id="size_ext-s256-h16"),
    pytest.param(512, 8, id="size_ext-s512-h8"),
    pytest.param(1024, 16, id="size_ext-s1024-h16"),
])
def test_sparse_gqa_backward_masks(s, h):
    if not torch.cuda.is_available() or not getattr(
        torch.cuda.get_device_properties(0), "gcnArchName", ""
    ).startswith(("gfx936", "gfx938")):
        pytest.skip(
            "QSA backward is implemented and validated only on gfx936/gfx938; "
            "the current architecture is outside that support boundary"
        )
    torch.manual_seed(71)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.randn((1, h, s, 256), **opts)
    k = torch.randn((1, h // 8, s, 256), **opts)
    v = torch.randn((1, s, h // 8, 256), **opts).transpose(1, 2)
    dout = torch.randn_like(q)
    # Each query block attends within a two-block document. Use a local
    # oracle so even S=16384 never needs a dense [1, H, S, S] score tensor.
    pos = torch.arange(s, device="cuda")
    mask = (pos[:, None] // 128 == pos[None, :] // 128) & (pos[:, None] >= pos[None, :])
    mask[::128] = False
    mask[::128, 0] = True
    dout[:, :, ::128] = 0
    grid = mask.view(s // 64, 64, s // 64, 64)
    full = grid.all(3).all(1)
    partial = grid.any(3).any(1) & ~full
    kv_blocks = (*_blocks(partial), *_blocks(full))
    q_blocks = (*_blocks(partial.T), *_blocks(full.T))
    out = torch.empty_like(q)
    lse = torch.empty(q.shape[:-1], dtype=torch.float32, device="cuda")
    refs = [torch.empty_like(x, dtype=torch.float32) for x in (q, k, v)]
    for start in range(0, s, 128):
        sl = slice(start, min(start + 128, s))
        a, b, c = (x[:, :, sl].float().requires_grad_() for x in (q, k, v))
        scores = (a @ b.repeat_interleave(8, dim=1).transpose(-1, -2)) / 16
        # Dummy queries use the global first key and have zero upstream gradient.
        valid = pos[sl] % 128 != 0
        local = mask[sl, sl] | (~valid[:, None] & (pos[sl] == start))
        scores = scores.masked_fill(~local, -torch.inf)
        values = scores.softmax(-1) @ c.repeat_interleave(8, dim=1)
        out[:, :, sl] = values.detach()
        lse[:, :, sl] = scores.detach().logsumexp(-1) * 1.4426950408889634
        grads = torch.autograd.grad(values, (a, b, c), dout[:, :, sl].float())
        for ref, grad in zip(refs, grads):
            ref[:, :, sl] = grad
    out[:, :, ::128] = v[:, :, :1].repeat_interleave(8, dim=1)
    first = k[:, :, :1].repeat_interleave(8, dim=1).float()
    lse[:, :, ::128] = (q[:, :, ::128].float() * first).sum(-1) * (1.4426950408889634 / 16)
    args = (q, k, v, out, lse, dout, kv_blocks, q_blocks)
    expanded = sparse_gqa_attention_backward(*args, mask)
    packed = sparse_gqa_attention_backward(*args, _pack(mask))
    for a, b, original, ref in zip(expanded, packed, (q, k, v), refs):
        assert torch.equal(a, b)
        assert a.dtype == original.dtype and a.stride() == original.stride()
        assert (a.float() - ref).norm() / ref.norm() < 0.01
    assert not torch.count_nonzero(packed[0][:, :, ::128])


@pytest.mark.parametrize("s", [8192, 16384])
def test_sparse_gqa_backward_workspace_replay(s):
    """A captured graph must adapt to new pair counts, including ordinal 65535."""
    if not torch.cuda.is_available() or not getattr(
        torch.cuda.get_device_properties(0), "gcnArchName", ""
    ).startswith(("gfx936", "gfx938")):
        pytest.skip(
            "QSA backward is implemented and validated only on gfx936/gfx938; "
            "the current architecture is outside that support boundary"
        )
    c = s // 64
    opts = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.zeros((1, 8, s, 256), **opts)
    k = torch.zeros((1, 1, s, 256), **opts)
    v = torch.zeros((1, s, 1, 256), **opts).transpose(1, 2)
    out = torch.zeros_like(q)
    dout = torch.ones_like(q)
    lse = torch.full(q.shape[:-1], 6.0, dtype=torch.float32, device="cuda")
    mask = torch.zeros((1, s, s // 8), dtype=torch.uint8, device="cuda")
    i = torch.arange(c, dtype=torch.int32, device="cuda")
    count = torch.ones_like(i)
    empty, unused = torch.zeros_like(i), torch.full((c, c), -1, device="cuda", dtype=torch.int32)
    kv = (empty, unused, count, (i[:, None] + i) % c)
    rev = (empty, unused, count, (i[:, None] - i) % c)
    args = (q, k, v, out, lse, dout, kv, rev, mask)
    sparse_gqa_attention_backward(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dq, dk, dv = sparse_gqa_attention_backward(*args)
    # Uniform attention and balanced cyclic lists give exactly eight per key.
    for width, log2_tokens in ((1, 6), (8, 9), (16, 10), (32, 11), (64, 12), (c, 13 if s == 8192 else 14), (1, 6)):
        count.fill_(width)
        lse.fill_(log2_tokens)
        # Poison captured outputs so stale data cannot mask a missing launch.
        for grad in (dq, dk, dv):
            grad.fill_(float("nan"))
        graph.replay()
        assert not dq.count_nonzero() and not dk.count_nonzero()
        assert torch.all(dv == 8)


@pytest.mark.parametrize(
    "batch,kv_heads,scale,token_major,shared",
    [(1, 2, 0.0625, True, False), (2, 3, 0.1, False, False),
     (3, 1, 0.03125, True, True), (4, 2, 0.0625, True, False),
     (8, 1, 0.125, False, False),
     pytest.param(6, 2, 0.0625, True, False, id="size_ext_more-b6-kv2"),
     pytest.param(7, 1, 0.03125, True, True, id="size_ext_more-b7-kv1"),
     pytest.param(16, 1, 0.125, False, False, id="size_ext_more-b16-kv1"),
     pytest.param(1, 8, 0.0625, True, False, id="size_ext_axes-b1-h64-kv8"),
     pytest.param(2, 5, 0.0625, False, False, id="size_ext_axes-b2-h40-kv5"),
     pytest.param(3, 4, 0.0625, True, True, id="size_ext_axes-b3-h32-kv4"),
     pytest.param(5, 3, 0.0625, False, False, id="size_ext_axes-b5-h24-kv3"),
     pytest.param(8, 4, 0.0625, True, False, id="size_ext_axes-b8-h32-kv4"),
     pytest.param(15, 2, 0.0625, False, True, id="size_ext_axes-b15-h16-kv2"),
     pytest.param(17, 2, 0.0625, True, False, id="size_ext_axes-b17-h16-kv2"),
     pytest.param(32, 1, 0.0625, False, False, id="size_ext_axes-b32-h8-kv1")],
)
def test_sparse_gqa_backward_batch(batch, kv_heads, scale, token_major, shared):
    """Independent masks, both V layouts and forward/backward scale agreement."""
    if not torch.cuda.is_available() or not getattr(
        torch.cuda.get_device_properties(0), "gcnArchName", ""
    ).startswith(("gfx936", "gfx938")):
        pytest.skip(
            "QSA backward is implemented and validated only on gfx936/gfx938; "
            "the current architecture is outside that support boundary"
        )
    torch.manual_seed(43)
    s, c = 256, 4
    n = 1 if shared else batch
    opts = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.randn((batch, kv_heads * 8, s, 256), **opts)
    k = torch.randn((batch, kv_heads, s, 256), **opts)
    if token_major:
        v = torch.randn((batch, s, kv_heads, 256), **opts).transpose(1, 2)
    else:
        v = torch.randn_like(k)
    dout = torch.randn_like(q)
    positions = torch.arange(s, device="cuda")
    start = torch.arange(n, device="cuda")[:, None, None] * 37
    mask = (positions[None, :, None] - positions - start) % s < (128 + start % 64)
    mask[:, -1] = False
    mask[:, -1, 0] = True
    dout[:, :, -1] = 0
    tiles = mask.view(n, c, 64, c, 64)
    full = tiles.all(4).all(2)
    partial = tiles.any(4).any(2) & ~full

    kv_blocks = _lists(partial, full)
    q_blocks = _lists(partial.mT, full.mT)
    a, b, d = (x.float().requires_grad_() for x in (q, k, v))
    scores = (a @ b.repeat_interleave(8, dim=1).mT) * scale
    scores = scores.masked_fill(~mask[:, None], -torch.inf)
    out = scores.softmax(-1) @ d.repeat_interleave(8, dim=1)
    lse = scores.detach().logsumexp(-1) * 1.4426950408889634
    refs = torch.autograd.grad(out, (a, b, d), dout.float())
    args = (q, k, v, out.detach().bfloat16(), lse, dout, kv_blocks, q_blocks)
    packed = _pack(mask)
    got = sparse_gqa_attention_backward(*args, packed, scale=scale)
    other = sparse_gqa_attention_backward(*args, mask, scale=scale)
    for grad, expanded, original, ref in zip(got, other, (q, k, v), refs):
        assert grad.stride() == original.stride()
        assert torch.equal(grad, expanded)
        err = (grad.float() - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1)
        assert torch.all(err < 0.01)
    assert not got[0][:, :, -1].count_nonzero()
    with pytest.raises(RuntimeError, match="scale"):
        sparse_gqa_attention_backward(*args, mask, scale=float("nan"))
    if batch > 1 and not shared:
        with pytest.raises(RuntimeError, match="both block directions"):
            sparse_gqa_attention_backward(*args[:7], tuple(x[:1] for x in q_blocks), mask)
        with pytest.raises(RuntimeError, match="mask"):
            sparse_gqa_attention_backward(*args, packed[:, :-1].contiguous())


@pytest.mark.parametrize(
    "batch,sq,sk,scale",
    [(1, 1, 73, 0.0625), (2, 31, 7, 0.0625), (3, 63, 65, 0.1),
     (2, 64, 192, 0.0625), (2, 65, 65, 0.0625), (1, 191, 128, 0.0625),
     (2, 193, 257, 0.0625), (1, 129, 8193, 0.0625), (1, 8193, 71, 0.0625),
     pytest.param(1, 1, 8192, 0.0625, id="size_ext-b1-sq1-sk8192"),
     pytest.param(3, 17, 31, 0.0625, id="size_ext-b3-sq17-sk31"),
     pytest.param(4, 33, 32, 0.0625, id="size_ext-b4-sq33-sk32"),
     pytest.param(2, 63, 64, 0.0625, id="size_ext-b2-sq63-sk64"),
     pytest.param(2, 64, 65, 0.0625, id="size_ext-b2-sq64-sk65"),
     pytest.param(2, 65, 63, 0.0625, id="size_ext-b2-sq65-sk63"),
     pytest.param(1, 113, 203, 0.0625, id="size_ext-b1-sq113-sk203"),
     pytest.param(2, 128, 217, 0.0625, id="size_ext-b2-sq128-sk217"),
     pytest.param(3, 129, 127, 0.0625, id="size_ext-b3-sq129-sk127"),
     pytest.param(6, 196, 392, 0.0625, id="size_ext-b6-sq196-sk392"),
     pytest.param(1, 256, 512, 0.0625, id="size_ext-b1-sq256-sk512"),
     pytest.param(1, 512, 256, 0.0625, id="size_ext-b1-sq512-sk256"),
     pytest.param(1, 257, 255, 0.0625, id="size_ext-b1-sq257-sk255"),
     pytest.param(2, 113, 211, 0.0625, id="size_ext_more-b2-sq113-sk211"),
     pytest.param(2, 108, 256, 0.0625, id="size_ext_more-b2-sq108-sk256"),
     pytest.param(1, 211, 113, 0.0625, id="size_ext_more-b1-sq211-sk113"),
     # QSA backward accepts lengths up to 16384 on both axes.
     pytest.param(1, 7, 16383, 0.0625, id="size_ext_more-b1-sq7-sk16383"),
     pytest.param(1, 7, 16384, 0.0625, id="size_ext_more-b1-sq7-sk16384"),
     pytest.param(1, 16384, 7, 0.0625, id="size_ext_more-b1-sq16384-sk7"),
     # Cross both sides of 64-token mask tiles, including partial bytes.
     *[pytest.param(2, sq, sk, 0.0625, id=f"size_ext_axes-b2-sq{sq}-sk{sk}")
       for sq in (127, 128, 129) for sk in (127, 128, 129)],
     *[pytest.param(1, sq, sk, 0.0625, id=f"size_ext_axes-b1-sq{sq}-sk{sk}")
       for n in (511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097, 8191, 8192, 8193)
       for sq, sk in ((17, n), (n, 17))]],
)
def test_sparse_gqa_backward_rectangular(batch, sq, sk, scale):
    """Cover both aspect ratios, truncated full blocks and packed row tails."""
    if not torch.cuda.is_available() or not getattr(
        torch.cuda.get_device_properties(0), "gcnArchName", ""
    ).startswith(("gfx936", "gfx938")):
        pytest.skip(
            "QSA backward is implemented and validated only on gfx936/gfx938; "
            "the current architecture is outside that support boundary"
        )
    torch.manual_seed(21)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.randn((batch, 8, sq, 256), **opts)
    k = torch.randn((batch, 1, sk, 256), **opts)
    v = torch.randn((batch, sk, 1, 256), **opts).transpose(1, 2)
    dout = torch.randn_like(q)
    rows, cols = (sq + 63) // 64, (sk + 63) // 64
    mask = torch.rand((batch, sq, sk), device="cuda") > 0.25
    mask[:, :, :2] = True
    # A final full block covers only its in-range elements. Treat the
    # outside as true when testing fullness, false when testing occupancy.
    mask[:, (rows - 1) * 64:, (cols - 1) * 64:] = True
    if sq > 1:
        mask[:, 0, 1:] = False
        dout[:, :, 0] = 0
    pad = (0, cols * 64 - sk, 0, rows * 64 - sq)
    padded = torch.nn.functional.pad(mask, pad)
    touched = padded.view(batch, rows, 64, cols, 64).any(4).any(2)
    full = torch.nn.functional.pad(mask, pad, value=True).view(batch, rows, 64, cols, 64)
    full = full.all(4).all(2)
    partial = touched & ~full
    kv = _lists(partial, full)
    rev = _lists(partial.mT, full.mT)
    a, b, d = (x.float().requires_grad_() for x in (q, k, v))
    scores = ((a @ b.mT) * scale).masked_fill(~mask[:, None], -torch.inf)
    out = scores.softmax(-1) @ d
    lse = scores.detach().logsumexp(-1) * 1.4426950408889634
    refs = torch.autograd.grad(out, (a, b, d), dout.float())
    args = (q, k, v, out.detach().bfloat16(), lse, dout, kv, rev)
    # The kernel must ignore unused high bits and must never flatten bits across rows.
    packed = _pack(torch.nn.functional.pad(mask, (0, -sk % 8), value=True))
    got = sparse_gqa_attention_backward(*args, packed, scale=scale)
    dense = sparse_gqa_attention_backward(*args, mask, scale=scale)
    for grad, other, original, ref in zip(got, dense, (q, k, v), refs):
        assert grad.shape == original.shape and grad.stride() == original.stride()
        assert torch.equal(grad, other)
        assert (grad.float() - ref).norm() / ref.norm() < 0.01
    if rows != cols:
        with pytest.raises(RuntimeError, match="block"):
            sparse_gqa_attention_backward(*args[:6], rev, kv, mask)
