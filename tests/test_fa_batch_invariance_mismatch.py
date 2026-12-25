# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""FlashAttention batch-invariance mismatch regression test.

质量检查方向：数值一致性 / 批量不变性（batch invariance）与结果可复现性。
本脚本检查当前 flash_attn 包在开启 ``FA_BATCH_INVARIANCE_ENABLE=1`` 时，
同一请求在不同 batch 大小、不同 batch 组合（纯 decode、mixed
decode/prefill、重复基线）以及两个独立 Python 进程之间，是否保持逐 bit
（byte-exact）一致，避免推理结果随 batch 组成变化而漂移。这里检查的是
确定性/一致性，不是允许误差范围内的精度对比。

With ``FA_BATCH_INVARIANCE_ENABLE=1`` the public paged decode path must return
bit-identical outputs regardless of batch size or batching pattern.  This test
sweeps BF16 and FP8 E5M2 KV caches over several sequence lengths and compares
every batch layout (pure decode, mixed decode/prefill and a repeated baseline)
against the batch-size-1 reference.

Run with pytest from the repository root::

    python -m pytest -q tests/test_fa_batch_invariance_mismatch.py

or directly for a manual check::

    FA_BATCH_INVARIANCE_ENABLE=1 python tests/test_fa_batch_invariance_mismatch.py --sweep --check

The pytest entry point re-executes this file in two isolated Python processes
with ``FA_BATCH_INVARIANCE_ENABLE=1`` so the variable is set before
``flash_attn`` is imported, and requires all 280 result hashes to match across
both processes.  A second test repeats the check on the sequence-length
boundaries from the size regression (63/64/65, 127, 255/256/257, 511, 1023,
2047/2048/2049).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import pytest
import torch

BF = torch.bfloat16
E5 = torch.float8_e5m2

SCRIPT = Path(__file__).resolve()
REPOSITORY = SCRIPT.parents[1]
DEFAULT_LOG_DIR = Path("/tmp/flash_attn_fa_bi_logs")

SWEEP_LENGTHS = (128, 129, 256, 320, 512, 513, 1024, 1025, 2048, 4096)
QUICK_LENGTHS = (129, 513, 1024, 4096)
SIZE_SWEEP_LENGTHS = (63, 64, 65, 127, 255, 256, 257, 511, 1023, 2047, 2048, 2049)
DECODE_BATCHES = (1, 2, 3, 4, 6, 7, 8, 10, 12, 16, 32, 64)
MIXED_BATCH = 4
EXPECTED_SWEEP_RECORDS = 280
SIZE_DECODE_BATCHES = (1, 2, 3, 4, 7, 8, 16, 64)
SIZE_EXPECTED_RECORDS = 2 * len(SIZE_SWEEP_LENGTHS) * (len(SIZE_DECODE_BATCHES) + 2)

torch.set_num_threads(1)


def make_inputs(n, dtype):
    torch.manual_seed(1217 + n)
    q, k, v = [
        torch.randn(*s, dtype=BF)
        for s in ((32, 128), (n, 4, 128), (n, 4, 128))
    ]
    return q, k.to(dtype).to(BF), v.to(dtype).to(BF)


def run(inputs, dtype, batch, mixed=False):
    # Import lazily: FA_BATCH_INVARIANCE_ENABLE is read at module import time.
    from flash_attn import flash_attn_varlen_func

    q0, k0, v0 = inputs
    n = len(k0)
    pages = (n + 63) // 64
    table = torch.arange(batch * pages, dtype=torch.int32).reshape(batch, pages)
    # Physical HND pages, V interleaved with K, just like the service.
    cache = torch.zeros(batch * pages, 2, 4, 64, 128, dtype=BF)
    t = torch.arange(n)
    cache[table[:, t // 64], 0, :, t % 64, :] = k0
    cache[table[:, t // 64], 1, :, t % 64, :] = v0
    k, v = cache.to(dtype).cuda().unbind(1)
    assert k.shape[1:] == (4, 64, 128)
    # Keep the prefill request within the pages allocated for n tokens.
    mixed_len = min(72, n)
    qlens = [1] + [mixed_len if mixed else 1] * (batch - 1)
    klens = [n] + [mixed_len if mixed else n] * (batch - 1)
    q = q0.expand(sum(qlens), -1, -1).contiguous().cuda()
    scale = torch.ones(1, device="cuda", dtype=torch.float32)
    out = torch.full_like(q, float("nan"))
    flash_attn_varlen_func(
        q=q,
        k=k,
        v=v,
        out=out,
        layout="bhsd",
        causal=True,
        cu_seqlens_q=torch.tensor([0] + qlens, device="cuda").cumsum(
            0, dtype=torch.int32
        ),
        max_seqlen_q=max(qlens),
        max_seqlen_k=n,
        softmax_scale=128**-0.5,
        seqused_k=torch.tensor(klens, dtype=torch.int32, device="cuda"),
        block_table=table.cuda(),
        window_size=(-1, -1),
        softcap=0.0,
        k_descale=scale,
        v_descale=scale,
        num_splits=0,
    )
    y = out[0].cpu()
    assert y.dtype == BF and y.isfinite().all()
    return y


def ordered(y):
    # Monotone BF16 index. Treat -0 and +0 as equal for ULP distance only.
    raw = y.view(torch.int16).int()
    return torch.where(raw < 0, -32768 - raw, raw)


def _tensor_bytes(y):
    # Avoid requiring numpy, which may be absent from minimal test images.
    return bytes(y.view(torch.uint8).contiguous().flatten().tolist())


def report(ref, y, mode, b):
    absdiff = (ref.float() - y.float()).abs()
    ulps = (ordered(y) - ordered(ref)).abs()
    bits_diff = int((ref.view(torch.int16) != y.view(torch.int16)).sum())
    sha256 = hashlib.sha256(_tensor_bytes(y)).hexdigest()
    print(
        mode,
        b,
        "diff",
        int((ref != y).sum()),
        "bits_different_elements",
        bits_diff,
        "max_abs",
        absdiff.max().item(),
        "over_1ulp",
        int((ulps > 1).sum()),
        "sha256",
        sha256,
    )
    return {
        "mode": mode,
        "batch": b,
        "bits_different_elements": bits_diff,
        "sha256": sha256,
    }


def _run_cases(lengths, decode_batches=DECODE_BATCHES):
    failures = []
    records = []
    print(version("flash-attn"), torch.__version__, torch.cuda.get_device_properties(0))
    for dt in (BF, E5):
        for n in lengths:
            print("case", dt, n)
            inputs = make_inputs(n, dt)
            ref = run(inputs, dt, 1)
            cases = [("decode", b) for b in decode_batches]
            cases += [("mixed", MIXED_BATCH), ("repeat", 1)]
            for mode, b in cases:
                y = run(inputs, dt, b, mixed=mode == "mixed")
                record = report(ref, y, mode, b)
                record["dtype"] = str(dt)
                record["seq_len"] = n
                records.append(record)
                if not torch.equal(ref.view(torch.int16), y.view(torch.int16)):
                    failures.append((str(dt), n, mode, b))
    return records, failures


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument(
        "--sizes",
        action="store_true",
        help="Sweep the sequence-length boundaries from the size regression",
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="Fail on any bit difference with BI enabled",
    )
    ap.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Optional path to dump the per-case result records as JSON",
    )
    a = ap.parse_args(argv)
    if a.check and os.environ.get("FA_BATCH_INVARIANCE_ENABLE") != "1":
        ap.error("Set FA_BATCH_INVARIANCE_ENABLE=1 before starting Python")
    if a.sizes:
        lengths, decode_batches = SIZE_SWEEP_LENGTHS, SIZE_DECODE_BATCHES
    elif a.sweep:
        lengths, decode_batches = SWEEP_LENGTHS, DECODE_BATCHES
    else:
        lengths, decode_batches = QUICK_LENGTHS, DECODE_BATCHES
    records, failures = _run_cases(lengths, decode_batches)
    if a.json is not None:
        a.json.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    if a.check and failures:
        raise SystemExit(
            f"FA batch invariance failed on {len(failures)} cases: {failures[:5]}"
        )
    print("PUBLIC_DONE")
    return 0


def _log_dir():
    log_dir = Path(os.environ.get("FA_BI_TEST_LOG_DIR", DEFAULT_LOG_DIR))
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir


def _run_process(log_path, json_path, sizes=False):
    """Run the public API sweep in a clean process with BI enabled."""
    env = os.environ.copy()
    env["FA_BATCH_INVARIANCE_ENABLE"] = "1"
    command = [
        sys.executable,
        "-I",
        "-u",
        str(SCRIPT),
        "--sizes" if sizes else "--sweep",
        "--check",
        "--json",
        str(json_path),
    ]
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            command,
            cwd=REPOSITORY,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=1800,
            check=False,
        )
    output = log_path.read_text(encoding="utf-8", errors="replace")
    assert result.returncode == 0, (
        f"public FA operator check failed (rc={result.returncode})\n"
        f"command={' '.join(command)}\n"
        f"log={log_path}\n{output}"
    )
    records = json.loads(json_path.read_text(encoding="utf-8"))
    return records


def test_flash_attn_public_api_batch_invariance():
    assert torch.cuda.is_available(), "A visible HCU/GPU device is required"
    log_dir = _log_dir()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    runs = []
    for index in (1, 2):
        log_path = log_dir / f"{stamp}_fa-bi-operator-{index}.log"
        json_path = log_dir / f"{stamp}_fa-bi-operator-{index}.json"
        runs.append(_run_process(log_path, json_path))

    first, second = runs
    assert len(first) == len(second) == EXPECTED_SWEEP_RECORDS, (
        f"expected {EXPECTED_SWEEP_RECORDS} sweep records, "
        f"got {len(first)} and {len(second)}; logs={log_dir}"
    )

    for dtype in ("torch.bfloat16", "torch.float8_e5m2"):
        rows = [r for r in first if r["dtype"] == dtype]
        assert len(rows) == 140, (dtype, len(rows))
        assert sum(
            1 for r in rows if r["mode"] == "decode" and r["batch"] != 1
        ) == 110, dtype
        assert sum(1 for r in rows if r["mode"] == "mixed") == 10, dtype
        bad = [r for r in rows if r["bits_different_elements"] != 0]
        assert not bad, (dtype, bad[:5])

    def key(record):
        return (
            record["dtype"],
            record["seq_len"],
            record["mode"],
            record["batch"],
        )

    first_hashes = {key(r): r["sha256"] for r in first}
    second_hashes = {key(r): r["sha256"] for r in second}
    assert len(first_hashes) == EXPECTED_SWEEP_RECORDS
    assert first_hashes == second_hashes, (
        f"FA output hashes differ between the two operator processes; logs={log_dir}"
    )


def test_flash_attn_public_api_batch_invariance_size_boundaries():
    """Bit-exact batch invariance on the sequence-length size boundaries."""
    assert torch.cuda.is_available(), "A visible HCU/GPU device is required"
    log_dir = _log_dir()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"{stamp}_fa-bi-operator-sizes.log"
    json_path = log_dir / f"{stamp}_fa-bi-operator-sizes.json"
    records = _run_process(log_path, json_path, sizes=True)
    assert len(records) == SIZE_EXPECTED_RECORDS, (
        f"expected {SIZE_EXPECTED_RECORDS} size records, got {len(records)}; logs={log_dir}"
    )
    per_dtype = len(SIZE_SWEEP_LENGTHS) * (len(SIZE_DECODE_BATCHES) + 2)
    for dtype in ("torch.bfloat16", "torch.float8_e5m2"):
        rows = [r for r in records if r["dtype"] == dtype]
        assert len(rows) == per_dtype, (dtype, len(rows))
        bad = [r for r in rows if r["bits_different_elements"] != 0]
        assert not bad, (dtype, bad[:5])


if __name__ == "__main__":
    raise SystemExit(main())
