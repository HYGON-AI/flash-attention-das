# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available()
    or not torch.cuda.get_device_properties(0).gcnArchName.startswith(("gfx936", "gfx938")),
    reason="MSA2 forward requires gfx936 or gfx938",
)


@pytest.fixture(scope="module")
def attend():
    from flash_attn import sparse_mqa_paged_attn_fp8_func

    return sparse_mqa_paged_attn_fp8_func


def _inputs(rows, heads, width, dtype):
    gen = torch.Generator().manual_seed(281)
    # Holes between logical blocks and padding between Q heads and index rows.
    ids = torch.arange(0, 512, 3, dtype=torch.int32)
    b = torch.stack([ids[torch.randperm(len(ids), generator=gen)[:width]] for _ in range(rows)])
    b[:, 0] = 0
    if width >= 6:
        b[:, 1:6] = torch.tensor([-1, 3, 3, 4, 9999], dtype=b.dtype)
    pos = torch.linspace(30, int(ids[-1])*16 + 15, rows).long()
    q = torch.randn((rows, heads, 264), generator=gen).to(dtype).cuda()[..., :256]
    kv = torch.randn((len(ids), 16, 256), generator=gen).to(torch.float8_e4m3fn).cuda()
    padded = torch.nn.functional.pad(b, (0, 2), value=-1).cuda()
    return q, kv.view(torch.uint8), padded[:, :width], pos.cuda(), ids.cuda()


def _reference(q, pages, block_ids, positions, page_ids):
    cache = dict(zip(page_ids.tolist(), pages.cpu().view(torch.float8_e4m3fn).double()))
    out = []
    for x, bids, pos in zip(q.cpu().double(), block_ids.tolist(), positions.tolist()):
        live = [cache[b][:min(16, pos - b * 16 + 1)] for b in bids if b in cache and b*16 <= pos]
        if not live:
            out.append(torch.full((q.shape[1]*192,), torch.nan, dtype=torch.float64))
            continue
        k = torch.cat(live)
        out.append(((x @ k.T / 16).softmax(-1) @ k[:, 64:]).flatten())
    return torch.stack(out)


def _check(out, inputs):
    q = inputs[0]
    assert out.dtype == q.dtype and out.device == q.device
    expected = _reference(*inputs)
    actual = out.cpu().double()
    bf = q.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected, equal_nan=True,
                               rtol=0.016 if bf else 1e-4, atol=0.004 if bf else 3e-5)


@pytest.mark.parametrize("heads", [32, 64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rows,width", [(1, 1), (3, 7), (16, 128), (2, 129)])
def test_msa2(attend, rows, heads, width, dtype):
    args = _inputs(rows, heads, width, dtype)
    _check(attend(*args), args)


@pytest.mark.parametrize("heads", [16, 32, 48, 64, 128])
@pytest.mark.parametrize("rows,resident,contiguous", [(2, 171, False), (1, 128, False), (1, 128, True)])
def test_msa2_graph(attend, heads, rows, resident, contiguous):
    with torch.cuda.stream(torch.cuda.Stream()):
        q, p, b, pos, ids = _inputs(rows, heads, 128, torch.bfloat16)
        if contiguous:
            q = q.contiguous()
        p, ids = p[:resident], ids[:resident]
        args = q, p.view(torch.float8_e4m3fn), b, pos, ids
        attend(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = attend(*args)
        for end in (0, 8191, 49, 8189, -1):
            pos.fill_(end)
            b[:, -1] = 48 if end > 0 else -1
            ids[1] = 2 if end == 8191 else 3
            p[0, 0].zero_()
            graph.replay()
            _check(out, args)


def test_msa2_empty_and_metadata(attend):
    q, p, b, pos, ids = _inputs(2, 32, 128, torch.bfloat16)
    assert attend(q[:0], p, b[:0], pos[:0], ids).shape == (0, 32*192)
    assert torch.isnan(attend(q, p[:0], b, pos, ids[:0])).all()
    for invalid in [(q[:, :17], p, b, pos, ids), (q, p, b.long(), pos, ids),
                    (q, p, b, pos.int(), ids), (q, p, b, pos, ids[:-1])]:
        with pytest.raises(RuntimeError):
            attend(*invalid)


@pytest.mark.parametrize("scale,small", [(4096.0, 0.00090), (128.0, 2.9e-5), (16.0, 3.6e-6)])
@pytest.mark.parametrize("rows", [1, 16])
def test_msa2_cancellation(attend, scale, small, rows):
    q = torch.zeros((rows, 32, 256), dtype=torch.bfloat16, device="cuda")
    q[..., 0], q[..., 1] = scale, small
    p = torch.zeros((128, 16, 256), device="cuda")
    p[:, ::2, 1] = 448
    p[:, 1::2, 1] = -448
    p[:, ::2, 64:] = 1
    p[:, 1::2, 64:] = -1
    ids = torch.arange(128, device="cuda", dtype=torch.int32)
    pos = torch.full((rows,), 2047, device="cuda")
    args = q, p.to(torch.float8_e4m3fn), ids.expand(rows, -1), pos, ids
    torch.testing.assert_close(attend(*args).cpu().double(), _reference(*args), rtol=0.01, atol=3e-6)


@pytest.mark.parametrize("heads", [32, 64, 128])
def test_msa2_packed_graph(attend, heads):
    """One captured grid must recheck FP8 representability and page IDs on each replay."""
    with torch.cuda.stream(torch.cuda.Stream()):
        q, p, b, pos, ids = _inputs(16, heads, 128, torch.bfloat16)
        q = q.contiguous()
        args = q, p, b, pos, ids
        # Exact high + low for all heads, then fall back on selected waves.
        q.copy_(q.clamp(-4, 4).mul(128).round().div(128))
        normal = q.clone()
        attend(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = attend(*args)
        for mode in range(4):
            q.copy_(normal)
            if mode == 1:
                q[:, ::16, 0] = 4096.0
                q[:, ::16, 1] = 0.00090
                b[:, 1::2] = -1
                ids[1] = 2
            elif mode == 2:
                q[::2, 0, 0] = 16
                q[::2, 0, 1] = 3.6e-6
                b[:, 0] = -1
                b[:, 1] = 0
                p[0].zero_()
            elif mode == 3:
                ids[1] = 3
                b[0] = -1
                pos[1] = 0
            graph.replay()
            _check(out, args)


@pytest.mark.parametrize("count", [1, 61, 127, 128, 129, 255, 256, 257, 479, 511, 512, 513])
@pytest.mark.parametrize("width", [63, 64, 127, 128])
def test_msa2_decode_resident_boundaries(attend, count, width):
    q, _, b, pos, _ = _inputs(1, 64, width, torch.bfloat16)
    ids = torch.arange(count, dtype=torch.int32, device=q.device) * 3
    gen = torch.Generator().manual_seed(96)
    pages = torch.randn(count, 16, 256, generator=gen).to(torch.float8_e4m3fn).cuda()
    pos.fill_(count * 3 * 16)
    b[0, :5] = torch.tensor([0, 2, (count - 1) * 3, -1, 2147483647], device=q.device)
    args = q, pages, b, pos, ids
    _check(attend(*args), args)


@pytest.mark.parametrize("resident", [1024, 1025, 1536, 1537, 2049])
def test_msa2_wide_split_graph(attend, resident):
    """Exercise wide grids and resident-page staging boundaries."""
    with torch.cuda.stream(torch.cuda.Stream()):
        q, _, b, pos, _ = _inputs(16, 128, 128, torch.bfloat16)
        q = q.contiguous()
        gen = torch.Generator().manual_seed(351)
        p = torch.randn(resident, 16, 256, generator=gen).to(torch.float8_e4m3fn).cuda()
        ids = torch.arange(resident, device=q.device, dtype=torch.int32) * 2
        b.copy_(ids[torch.linspace(0, resident - 1, 128).long().cuda()])
        pos.fill_((resident - 1) * 32 + 7)
        args = q, p, b, pos, ids
        attend(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = attend(*args)
        graph.replay()
        _check(out, args)

        # Leave data only on either side of each split boundary. Include
        # missing and duplicate blocks, an empty row and inexact Q values.
        b.fill_(-1)
        for j in (0, 20, 42, 64, 84, 106, 128):
            if j:
                b[:, j - 1] = 2
            if j < 128:
                b[:, j] = 4
        b[0].fill_(-1)
        ids[1] = 1
        pos[1] = 65
        q[::2, ::4, 0] = 4096.0
        q[::2, ::4, 1] = 0.0009
        graph.replay()
        _check(out, args)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rows", [1, 16])
def test_msa2_finite_e4m3fn(attend, rows, dtype):
    """One visible token makes V observable without softmax rounding."""
    q = torch.zeros(rows, 32, 256, dtype=dtype, device="cuda")
    pages = torch.zeros(1, 16, 256, dtype=torch.uint8, device=q.device)
    blocks = torch.full((rows, 128), -1, dtype=torch.int32, device=q.device)
    blocks[:, 0] = 0
    positions = torch.zeros(rows, dtype=torch.int64, device=q.device)
    ids = torch.zeros(1, dtype=torch.int32, device=q.device)
    codes = torch.arange(256, dtype=torch.uint8)
    codes = codes[(codes & 127) != 127]
    for offset in (0, len(codes) - 192):
        raw = codes[offset:offset + 192]
        pages[0, 0, 64:] = raw.cuda()
        expected = raw.view(torch.float8_e4m3fn).to(dtype).expand(rows, 32, 192)
        out = attend(q, pages, blocks, positions, ids)
        torch.testing.assert_close(out.view(rows, 32, 192).cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("rows,heads", [(33, 128), (65, 64), (129, 32), (48, 128), (49, 128), (513, 64)])
def test_msa2_prefill_panel(attend, rows, heads):
    q, pages, b, pos, ids = _inputs(rows, heads, 128, torch.bfloat16)
    # Exercise both halves of a page pair independently, plus a fully masked row.
    b[::3, ::2] = -1
    b[1::3, 1::2] = -1
    b[-2] = -1
    q = q.contiguous()
    out = attend(q, pages, b, pos, ids)
    sample = [0, 1, 2, 15, 16, rows // 2, rows - 2, rows - 1]
    _check(out[sample], (q[sample], pages, b[sample], pos[sample], ids))


@pytest.mark.parametrize("rows,heads,prefix", [(4096, 128, 0), (8192, 32, 8192)])
def test_msa2_full_request(attend, rows, heads, prefix):
    """One launch per request, including a partial causal page at each row."""
    gen = torch.Generator().manual_seed(419)
    end = prefix + rows
    ids = torch.arange(end // 16, dtype=torch.int32)
    pages = torch.randn(len(ids), 16, 256, generator=gen).to(torch.float8_e4m3fn)
    positions = torch.arange(prefix, end)
    recent = (positions[:, None] // 16 - torch.arange(128)).clamp_min(-1).int()
    q = torch.randn(rows, heads, 256, dtype=torch.bfloat16, generator=gen, device="cpu")
    args = tuple(t.cuda() for t in (q, pages, recent, positions, ids))
    out = attend(*args)
    assert out.shape == (rows, heads * 192)
    sample = [0, 1, 15, 16, 31, 32, 2047, 2048, rows - 1]
    _check(out[sample], (args[0][sample], args[1], args[2][sample], args[3][sample], args[4]))
