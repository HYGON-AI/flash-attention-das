# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""D72 vision forward and generic fallbacks on gfx936."""

from itertools import accumulate

import pytest
import torch

FLAG = "FLASH_ATTN_GFX936_VISION_D72"


@pytest.mark.parametrize(
    "lengths,heads,width,step,causal",
    [
        ((1, 63, 64, 128, 129, 257), 16, 72, 1, False),
        ((1056, 1344, 1536, 1672, 1728, 2304), 16, 72, 1, False),
        ((33, 65), 16, 72, 1, False),
        ((113, 255), 16, 72, 2, False),
        ((128, 256), 8, 72, 1, False),
        ((96, 513), 16, 96, 1, False),
        ((129, 255), 16, 72, 1, True),
    ],
)
def test_vision_d72(monkeypatch, lengths, heads, width, step, causal):
    if not torch.cuda.is_available() or not getattr(
        torch.cuda.get_device_properties(0), "gcnArchName", ""
    ).startswith("gfx936"):
        pytest.skip("requires gfx936")
    from flash_attn.flash_attn_interface import flash_attn_varlen_func

    gen = torch.Generator(device="cuda").manual_seed(936)
    data = torch.randn(
        (3, sum(lengths) * step, heads, width),
        generator=gen,
        device="cuda",
        dtype=torch.bfloat16,
    )
    q, k, v = data[:, ::step].unbind()
    cu = torch.tensor([0, *accumulate(lengths)], device="cuda", dtype=torch.int32)

    def forward():
        return flash_attn_varlen_func(
            q, k, v, cu, cu, max(lengths), max(lengths), causal=causal
        )

    monkeypatch.delenv(FLAG, raising=False)
    original = forward()
    assert torch.isfinite(original).all()
    monkeypatch.setenv(FLAG, "1")
    assert torch.equal(forward(), original)
    if heads == 16 and width == 72 and not causal and step == 1 and max(lengths) >= 128:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = forward()
        q.neg_()
        graph.replay()
        monkeypatch.setenv(FLAG, "0")
        assert torch.equal(out, forward())
