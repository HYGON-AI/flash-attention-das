# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Regression test: importing flash_attn_2_cuda must not abort when no GPU is visible."""

import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "env_override",
    [
        {"HIP_VISIBLE_DEVICES": ""},
        {"HIP_VISIBLE_DEVICES": "-1"},
        {"ROCR_VISIBLE_DEVICES": ""},
        {"ROCR_VISIBLE_DEVICES": "-1"},
    ],
)
@pytest.mark.parametrize(
    "import_stmt",
    [
        "import torch, flash_attn_2_cuda",
        "import torch; from flash_attn.flash_attn_interface import flash_attn_func",
    ],
)
def test_headless_import_no_sigabrt(env_override, import_stmt):
    env = os.environ.copy()
    env.update(env_override)
    proc = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", import_stmt],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"Headless import failed with rc={proc.returncode} under {env_override} "
        f"for `{import_stmt}`:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
