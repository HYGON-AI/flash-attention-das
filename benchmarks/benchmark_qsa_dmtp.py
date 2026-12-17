# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""Forward benchmarks for QSA and DMTP on HIP.

Run all cases with python benchmarks/benchmark_qsa_dmtp.py, or select e.g.
--op selector_prefill. Graph times exclude setup and capture. Eager times
include Python dispatch. M counts input rows, including padding in store_kv.
Inputs are synthetic, with BF16 Q, BF16 index K and E5M2 main KV.
"""

import argparse
import csv
import math
import statistics
from functools import partial

import torch

import flash_attn as fa
from flash_attn.utils.benchmark import benchmark_forward


# (batch, sequence length, all tied), four query tokens per request.
SELECTOR = [(1, 8192, False)] + [(b, 60000, False) for b in (4, 8, 16, 24)] + [
    (4, 250000, False), (8, 250000, False), (16, 250000, False),
    (4, 60000, True), (16, 60000, True), (16, 250000, True),
]
# (rows, batch, sequence length, page size, table width) for long prefills.
SELECTOR_PREFILL = [(m, b, length, 536, 124) for m, b, length in (
    (128, 1, 60000), (128, 1, 250000), (256, 1, 250000),
    (601, 1, 60000), (601, 1, 128000), (601, 1, 250000), (601, 2, 250000),
    (8576, 1, 250000), (9856, 2, 250000),
)]
# Compare page sizes at a fixed 64000 score columns, including a mixed packet.
SELECTOR_PREFILL += [(601, b, 250000, p, 64000 // p) for p in (16, 800, 3200) for b in (1, 2)]
PREPARE_HEADS = [(16, 2), (8, 1), (4, 1)]
PREPARE_BATCHES = [1, 2, 4, 8, 16, 32, 64]
DMTP_LENGTHS = [(2048, 2048), (60000, -1), (250000, -1)]  # length, window
DMTP_BATCHES = [1, 4, 8, 16, 32, 64]
DMTP_Q_LENS = [4, 8]
STORE_LAYOUTS = [("NHD", 64), ("HND", 2208)]
STORE_TOKENS = [4, 16, 64, 256, 1024, 4096]
GATE_ROWS = [4, 16, 32, 64, 128, 256, 1024, 4096]


def rand(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 0.5


def ids(n):
    return torch.arange(n, device="cuda", dtype=torch.int32)


def selector():
    page = 536
    for batch, length, tied in SELECTOR:
        rows = batch * 4
        cols = math.ceil(length / (4 * page))
        pages = max(cols + 4, 64)
        q = rand(rows, 4, 128) * 0.5
        k = rand(pages, page, 1, 128) * 0.5
        if tied:
            k.zero_()
        # Requests share compressed pages, with a different starting page per request.
        table = (ids(cols)[None] + 3 * ids(batch)[:, None]) % pages
        req = ids(rows) // 4
        positions = length - 4 + ids(rows).long() % 4
        lens = req.new_full((batch,), length)
        out = req.new_empty((rows, 2051))
        call = partial(fa.qsa_paged_select_tokens_func, q, k, table, req, positions, lens, out=out)
        yield f"B={batch} L={length} page={page} tied={tied}", rows, call


def selector_prefill():
    # Long prefill with a padded page table and disjoint, shuffled physical pages.
    for rows, batch, length, page, width in SELECTOR_PREFILL:
        q = torch.randn(rows, 4, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(batch * width, page, 1, 128, device="cuda", dtype=q.dtype)
        table = torch.randperm(batch * width, device="cuda", dtype=torch.int32).view(batch, width)
        req = (ids(rows) // (rows // batch)).clamp_max(batch - 1)
        ends = torch.where(req == batch - 1, rows, (req + 1) * (rows // batch))
        positions = length + ids(rows).long() - ends
        lens = req.new_full((batch,), length)
        out = req.new_empty((rows, 2051))
        call = partial(fa.qsa_paged_select_tokens_func, q, k, table, req, positions, lens, out=out)
        yield f"B={batch} L={length} page={page}", rows, call


def prepare():
    # Four fresh keys per request. Each replay rewrites the same complete group.
    for h, hk in PREPARE_HEADS:
        for batch in PREPARE_BATCHES:
            rows = batch * 4
            logical = ids(rows) % 4
            pos = torch.stack((logical, logical + 3, logical + 7)).long()
            angles = torch.randn(16, 32, device="cuda")
            table = torch.cat((angles.cos(), angles.sin()), -1)
            slots = ids(rows).long()
            end = logical == 3
            comp_slots = torch.where(end, slots // 4, -1)
            requests = ids(batch)
            work = torch.stack((requests, torch.zeros_like(requests)), dim=1)
            kv = torch.empty(
                math.ceil(rows / 16), hk, 16, 512, device="cuda", dtype=torch.float8_e5m2
            )
            k, v = kv.transpose(1, 2).chunk(2, dim=-1)
            q = rand(rows, 4, 128)
            scale = torch.ones(1, device="cuda")
            call = partial(
                fa.qsa_prepare_fp8_func, q, rand(rows, 128), pos, table, rand(128), rand(128),
                1e-6, torch.empty_like(q), q.new_zeros(batch, 4, 144), slots, requests[:, None],
                ids(batch + 1) * 4, logical, q.new_zeros(math.ceil(batch / 16), 16, 128),
                comp_slots, work, main_qkv=rand(rows, 512 * (h + hk)),
                main_q_norm_weight=rand(256), main_k_norm_weight=rand(256), main_eps=1e-6,
                main_k_cache=k, main_v_cache=v, main_slot_mapping=slots,
                main_k_scale=scale, main_v_scale=scale,
                main_q_out=q.new_empty(rows, h, 256), main_gate_out=q.new_empty(rows, h, 256),
            )
            yield f"B={batch} Hq/Hkv={h}/{hk} q_len=4", rows, call


def store_kv():
    for layout, page in STORE_LAYOUTS:
        for rows in STORE_TOKENS:
            pages = math.ceil((rows + 7) / page)
            shape = (page, 2) if layout == "NHD" else (2, page)
            k, v = torch.empty(2, pages, *shape, 256, device="cuda", dtype=torch.float8_e5m2)
            slots = ids(rows).long() + 7
            slots[1] = -1
            call = partial(
                fa.store_kv_fp8_func, rand(rows, 2, 256), rand(rows, 2, 256),
                k, v, slots, kv_layout=layout,
            )
            yield f"layout={layout} page={page} Hkv=2", rows, call


def gate():
    for rows in GATE_ROWS:
        q = rand(rows, 16, 256) * 0.5
        gate = torch.randn_like(q)
        pool = (rand(32, 2, 2144, 512) * 0.5).to(torch.float8_e5m2)
        k, v = pool.transpose(1, 2).chunk(2, dim=-1)
        indices = torch.randint(60000, (rows, 2051), device="cuda", dtype=torch.int32)
        scale = torch.ones(1, device="cuda")
        # Includes attention and the gated epilogue. There is no standalone gate kernel.
        call = partial(
            fa.sparse_gqa_paged_attn_fp8_func, q, k, v, indices, ids(32)[None],
            indices.new_zeros(rows), out=torch.empty_like(q), gate=gate,
            k_scale=scale, v_scale=scale,
        )
        yield "Hq/Hkv=16/2 L=60000 page=2144 topk=2051", rows, call


def dmtp():
    page = 64
    for length, window in DMTP_LENGTHS:
        for q_len in DMTP_Q_LENS:
            for batch in DMTP_BATCHES:
                rows = batch * q_len
                cols = math.ceil(length / page)
                # Cap the physical cache at 512 MiB. Larger batches share pages.
                pages = min(batch * cols, 8192)
                perm = torch.randperm(pages, device="cuda", dtype=torch.int32)
                table = perm[ids(batch * cols).long() % pages].view(batch, cols)
                lens = table.new_full((batch,), length)
                q = rand(rows, 16, 256)
                k = rand(pages, page, 2, 256).to(torch.float8_e5m2)
                v = rand(pages, page, 2, 256).to(torch.float8_e5m2)
                call = partial(
                    fa.dmtp_paged_attn_fp8_func, q, k, v, table, lens,
                    q_len=q_len, window_size=window, out=torch.empty_like(q),
                )
                config = (
                    f"B={batch} q_len={q_len} L={length} window={window} "
                    f"Hq/Hkv=16/2 page={page} pages={pages}"
                )
                yield config, rows, call


SUITES = {
    "selector": selector,
    "selector_prefill": selector_prefill,
    "prepare": prepare,
    "store_kv": store_kv,
    "gate": gate,
    "dmtp": dmtp,
}


def time_forward(call, repeats, eager):
    for _ in range(5):
        call()
    torch.cuda.synchronize()
    if eager:
        _, measurement = benchmark_forward(call, repeats=repeats, verbose=False)
        return measurement.mean * 1e6

    graph = torch.cuda.CUDAGraph()
    calls_per_graph = 10
    with torch.cuda.graph(graph):
        for _ in range(calls_per_graph):
            call()
    graph.replay()
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(repeats)
    ]
    for start, end in events:
        start.record()
        graph.replay()
        end.record()
    torch.cuda.synchronize()
    ms = statistics.median(start.elapsed_time(end) for start, end in events)
    return ms * 1e3 / calls_per_graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", choices=["all", *SUITES], default="all")
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--eager", action="store_true", help="Use benchmark_forward without graphs")
    parser.add_argument("--csv", help="Optional CSV output path")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if not torch.version.hip or not torch.cuda.is_available():
        parser.error("requires a HIP device")

    mode = "eager_mean" if args.eager else "graph_median"
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    kv = "index K=BF16" if args.op.startswith("selector") else "main KV=E5M2"
    print(f"{arch}  {mode}  repeats={args.repeats}  Q=BF16  {kv}")
    print(f"{'op':<16} {'M':>6} {'time_us':>11} {'Mtoken/s':>10}  config")
    results = []
    for name, cases in SUITES.items():
        if args.op not in ("all", name):
            continue
        torch.manual_seed(71)
        for config, rows, call in cases():
            us = time_forward(call, args.repeats, args.eager)
            print(f"{name:<16} {rows:6d} {us:11.3f} {rows/us:10.4f}  {config}")
            results.append([arch, mode, args.repeats, name, rows, config, us, rows / us])
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["arch", "mode", "repeats", "op", "M", "config", "time_us", "Mtoken_per_s"]
            )
            writer.writerows(results)


if __name__ == "__main__":
    main()
