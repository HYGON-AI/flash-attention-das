# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""GQA decode on interleaved E5M2 pages, including graph padding and replay."""

import pytest
import torch


@pytest.mark.parametrize("batch,active", [(8, 8), (24, 20), (32, 28), (32, 32), (4, 4)])
def test_split_decode(monkeypatch, batch, active):
    if not torch.cuda.is_available():
        pytest.skip("HCU required")
    device = torch.cuda.get_device_properties(0)
    if (
        not getattr(device, "gcnArchName", "").startswith("gfx936")
        or device.multi_processor_count != 64
    ):
        pytest.skip("requires 64-CU gfx936")
    import flash_attn_2_cuda as native

    gen = torch.Generator(device="cuda").manual_seed(309)
    width = 640
    q = torch.randn(
        (batch, 1, 16, 256), device="cuda", dtype=torch.bfloat16, generator=gen
    )
    pages = torch.randn(
        (batch * width * 2 + 1, 2, 64, 256),
        device="cuda",
        dtype=torch.bfloat16,
        generator=gen,
    ).to(torch.float8_e5m2)
    table = (
        torch.randperm(
            batch * width, device="cuda", dtype=torch.int32, generator=gen
        ).reshape(batch, width)
        * 2
    )
    lengths = torch.zeros(batch, device="cuda", dtype=torch.int32)
    lengths[:active] = 17291
    out, baseline = torch.empty_like(q), torch.empty_like(q)

    def run(dst):
        native.paged_attention(
            dst,
            q,
            pages[:-1],
            pages[1:],
            0.0625,
            table,
            lengths,
            None,
            "",
            None,
            None,
            None,
            40960,
            None,
            1,
            -1,
            -1,
            True,
        )

    def capture(dst, enabled):
        monkeypatch.setenv("FLASH_ATTN_GFX936_SPLIT_DECODE", enabled)
        run(dst)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(dst)
        return graph

    original = capture(baseline, "0")
    split = capture(out, "1")
    cases = [1, 63, 64, 65, 129, 511, 512, 1025, 8191, 8192, 16193, 23003, 38057, 40960]
    for turn in range(2):
        values = [cases[(i + 7 * turn) % len(cases)] for i in range(active)]
        lengths[:active] = torch.tensor(values, device="cuda", dtype=torch.int32)
        table.copy_(table.roll(13, dims=1))
        original.replay()
        split.replay()
        got = out[:active].clone()
        run(out)
        assert torch.equal(got, out[:active])
        if batch == 4:
            assert torch.equal(got, baseline[:active])
        else:
            assert not torch.equal(got, baseline[:active])
        # Accumulate QK, softmax and PV in FP32 on the same quantized bytes.
        for i, length in enumerate(values):
            idx = table[i, : (length + 63) // 64].long()
            k, v = [
                pages.view(torch.uint8)
                .index_select(0, idx + offset)
                .view(pages.dtype)
                .transpose(0, 1)
                .reshape(2, -1, 256)[:, :length]
                .float()
                for offset in (0, 1)
            ]
            scores = q[i].float().view(2, 8, 256) @ k.transpose(1, 2)
            ref = (torch.softmax(scores * 0.0625, dim=-1) @ v).reshape(1, 16, 256)
            torch.testing.assert_close(got[i].float(), ref, atol=0.02, rtol=0.01)
