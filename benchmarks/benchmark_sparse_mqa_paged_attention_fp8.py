# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""MSA2 Stage 3. Time one whole request per FA call, after an FP32 check.

HIP_VISIBLE_DEVICES=1 python3 -m benchmarks.benchmark_sparse_mqa_paged_attention_fp8
Use --rows 1 4096 8192 --heads 32 64 128 --prefix 0 --dtype bfloat16.
The same seed reuses the pages and selected blocks across head counts.
"""
import argparse
from statistics import median

import torch
from flash_attn import sparse_mqa_paged_attn_fp8_func as attend


def inputs(m, h, prefix, dtype, seed):
    gen = torch.Generator().manual_seed(seed)
    positions = torch.arange(prefix, prefix + m)
    width = min(128, (prefix + m + 15) // 16)
    blocks = torch.full((m, width), -1, dtype=torch.int32)
    for i, pos in enumerate(positions.tolist()):
        last = pos // 16
        picks = sorted({0, max(0, last - 1), last})
        order = torch.randperm(max(0, last - 2), generator=gen)[:width - len(picks)]
        picks.extend((order + 1).tolist())
        blocks[i, :len(picks)] = torch.tensor(picks, dtype=torch.int32)
    ids = blocks[blocks >= 0].unique(sorted=True)
    kv = torch.randn(len(ids), 16, 256, generator=gen).to(torch.float8_e4m3fn)
    q = torch.randn(m, h, 256, generator=gen).to(dtype)
    return tuple(x.cuda() for x in (q, kv.view(torch.uint8), blocks, positions, ids))


def check(out, q, pages, blocks, positions, ids):
    # Bound memory for the independent reference. FA receives all rows at once.
    kv = pages.view(torch.float8_e4m3fn).float()
    loc = torch.arange(16, device=q.device, dtype=torch.int32)
    errors = []
    for start in range(0, len(q), 32):
        sl = slice(start, start + 32)
        logical = (blocks[sl, :, None] * 16 + loc).flatten(1)
        live = (logical >= 0) & (logical <= positions[sl, None])
        keys = kv[torch.searchsorted(ids, blocks[sl].clamp_min(0))].flatten(1, 2)
        scores = (q[sl].float() @ keys.transpose(1, 2)) / 16
        ref = scores.masked_fill(~live[:, None], -torch.inf).softmax(-1) @ keys[..., 64:]
        ref = ref.flatten(1)
        diff = out[sl].float() - ref
        errors.append(torch.stack([diff.square().sum(), ref.square().sum(), diff.abs().max()]))
    stats = torch.stack(errors)
    error, norm, _ = stats.sum(0)
    rel = (error / norm.clamp_min(1e-24)).sqrt().item()
    if not rel < (0.005 if q.dtype == torch.bfloat16 else 2e-5):
        raise RuntimeError(f"relative L2 error {rel} exceeds tolerance")
    return rel, stats[:, 2].max().item()


def benchmark(args, samples):
    check_result = check(attend(*args), *args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = attend(*args)
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    events = []
    repeats = 1 if len(out) >= 256 else 20
    for _ in range(samples):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(repeats):
            graph.replay()
        end.record()
        events.append((start, end))
    torch.cuda.synchronize()
    us = median(s.elapsed_time(e) * 1000 / repeats for s, e in events)
    return us, *check_result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--heads", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 4096, 8192])
    parser.add_argument("--prefix", type=int, default=8192)
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--samples", type=int, default=21)
    parser.add_argument("--seed", type=int, default=123)
    cfg = parser.parse_args()
    if min(cfg.rows + cfg.heads + [cfg.samples]) <= 0 or cfg.prefix < 0:
        parser.error("rows, heads and samples must be positive, prefix must be nonnegative")
    if any(h % 16 for h in cfg.heads):
        parser.error("heads must be a multiple of 16")
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.cuda.get_device_properties(0).gcnArchName, cfg)
    with torch.cuda.stream(torch.cuda.Stream()):
        for m in cfg.rows:
            for h in cfg.heads:
                args = inputs(m, h, cfg.prefix, getattr(torch, cfg.dtype), cfg.seed)
                us, rel, mx = benchmark(args, cfg.samples)
                print(f"M={m} G={h} K={args[2].size(1)} FA={us:.2f} us "
                      f"rel_L2={rel:.6g} max_abs={mx:.6g}")


if __name__ == "__main__":
    main()
