"""官方 test_flash_attn.py 的历史 PASS 回归用例。

对齐 A800 的官方 JUnit 记录和 2027-01-02 汇总的 BW、NMZ 最新结果。
按原脚本、函数和全部参数匹配。每个用例都会实际运行并执行官方断言。
在已安装 PyTorch、FlashAttention、einops 和 pytest 的 GPU 环境单独运行即可。

    pytest -q test_nv_pass_flash_attn.py --tb=short
    pytest -sv 'test_nv_pass_flash_attn.py::test_flash_attn_qkvpacked[0.0-97-32-False-False-False-False-dtype0]'

默认选择 A800、BW、NMZ 均通过的 34,233 条。
FA_PASS_TARGET=bw 选择 A800 与 BW 均通过的 34,491 条。
FA_PASS_TARGET=nmz 选择 A800 与 NMZ 均通过的 34,351 条。
筛选条件只影响用例集合，实际用卡由 HIP_VISIBLE_DEVICES 等控制。
dtype0 为 FP16，dtype1 为 BF16。swap_sq_sk=True 时实际 Q/K 长度会交换。
保留 250 次 race_condition 和 50 次 deterministic 循环。历史 PASS 仍可能出现波动。
"""

# Adapted from Dao-AILab/flash-attention (928cdea0), tests/test_flash_attn.py
# Upstream test SHA-256: b4b645903c054a11cacc5038fac87b05d099b6db04fe6a76a01e5e87fac2c6af
# BSD 3-Clause License

# Copyright (c) 2022, the respective contributors, as shown by the AUTHORS file.
# All rights reserved.

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.

# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.

# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.


import itertools
import math
import os
import sys

import pytest
import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from flash_attn import (
    flash_attn_func,
    flash_attn_kvpacked_func,
    flash_attn_qkvpacked_func,
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
)
from flash_attn.flash_attn_interface import _get_block_size_n

MAX_HEADDIM_SM8x = 192
is_sm80 = torch.cuda.get_device_capability("cuda") == (8, 0)
is_sm90 = torch.cuda.get_device_capability("cuda") == (9, 0)


_TARGET = os.getenv("FA_PASS_TARGET", "common").strip().lower()
if _TARGET not in ("common", "bw", "nmz"):
    raise pytest.UsageError("FA_PASS_TARGET must be common, bw or nmz")

FP16, BF16 = torch.float16, torch.bfloat16
_DTYPES = (FP16, BF16)
_BOOL = (False, True)
_DIMS = (32, 40, 59, 64, 80, 96, 111, 128, 160, 192, 224, 256)
_OUTPUT_DIMS = (32, 40, 59, 64, 96, 111, 128, 160, 192, 224, 256)
_OUTPUT_LENGTHS = (
    (113, 203), (128, 217), (113, 211), (108, 256), (256, 512),
    (512, 256), (1024, 1024), (1023, 1024), (1024, 1023), (2048, 2048),
)
_CAUSAL_LENGTHS = (
    (1, 239), (3, 799), (127, 512), (127, 513), (113, 203),
    (128, 217), (113, 211), (108, 256), (256, 512), (1023, 1024),
)
_RACE_LENGTHS = (
    (1, 239), (239, 1), (3, 799), (799, 3), (1024, 128), (97, 97), (128, 128),
    (200, 200), (256, 256), (257, 257), (384, 384), (512, 512), (768, 768), (1024, 1024),
)
_SPLITKV_LENGTHS = (
    (3, 1024), (1, 339), (64, 800), (3, 799), (64, 2048), (16, 20000),
    (16, 100000), (128, 128), (256, 256),
)


def _id_token(value):
    if value is FP16:
        return "dtype0"
    if value is BF16:
        return "dtype1"
    return str(value)


def _matrix(*axes, exclude=(), bw_only=(), nmz_only=()):
    """按完整参数元组筛选。exclude 永不收集，单卡通过的组合仅在指定该卡型时收集。"""
    omit = set(exclude)
    if _TARGET != "bw":
        omit.update(bw_only)
    if _TARGET != "nmz":
        omit.update(nmz_only)

    params = []
    for combination in itertools.product(*axes):
        # Q/K 长度按官方给出的二元组配对，不能对两个序列长度再做笛卡尔积。
        row = tuple(v for item in combination for v in (item if isinstance(item, tuple) else (item,)))
        if row not in omit:
            params.append(pytest.param(*row, id="-".join(map(_id_token, row))))
    return params


@pytest.fixture(autouse=True)
def _release_failed_tensors():
    """失败报告生成后，释放本测试保留的大张量，避免后续用例受显存占用影响。"""
    yield
    tb = getattr(sys, "last_traceback", None)
    while tb is not None:
        frame = tb.tb_frame
        if frame.f_globals is globals() and frame.f_code.co_name.startswith("test_"):
            frame.clear()
            _ = frame.f_locals
        tb = tb.tb_next


def _qkvpacked_cases():
    """三端共同通过 2,834 条，NV 与 BW 通过 2,949 条，NV 与 NMZ 通过 2,872 条。"""
    # dropout_p, seqlen, d, causal, local, alibi, deterministic, dtype
    return _matrix(
        (0.0,), (97, 128, 200, 384, 768, 1024, 1025, 2048), _DIMS,
        _BOOL, _BOOL, _BOOL, _BOOL, _DTYPES,
        exclude={
            # dropout_p, seqlen, d, causal, local, alibi, deterministic, dtype
            (0.0, 768, 40, True, True, True, True, BF16),
            (0.0, 768, 64, True, False, False, False, FP16),
            (0.0, 768, 64, True, False, False, True, FP16),
            (0.0, 768, 80, False, False, False, False, FP16),
            (0.0, 1024, 40, False, False, False, False, BF16),
            (0.0, 1024, 40, False, False, False, True, FP16),
            (0.0, 1024, 40, False, False, False, True, BF16),
            (0.0, 1024, 40, False, False, True, False, FP16),
            (0.0, 1024, 40, False, False, True, False, BF16),
            (0.0, 1024, 40, False, False, True, True, FP16),
            (0.0, 1024, 40, False, True, False, False, FP16),
            (0.0, 1024, 40, False, True, False, False, BF16),
            (0.0, 1024, 40, False, True, False, True, BF16),
            (0.0, 1024, 40, False, True, True, False, FP16),
            (0.0, 1024, 40, False, True, True, False, BF16),
            (0.0, 1024, 40, False, True, True, True, FP16),
            (0.0, 1024, 40, False, True, True, True, BF16),
            (0.0, 1024, 40, True, True, False, False, FP16),
            (0.0, 1024, 40, True, True, True, False, FP16),
            (0.0, 1024, 40, True, True, True, False, BF16),
            (0.0, 1024, 40, True, True, True, True, FP16),
            (0.0, 1024, 40, True, True, True, True, BF16),
            (0.0, 1024, 80, False, False, False, False, FP16),
            (0.0, 1024, 80, False, False, False, False, BF16),
            (0.0, 1024, 80, False, False, False, True, BF16),
            (0.0, 1024, 80, False, False, True, False, FP16),
            (0.0, 1024, 80, False, False, True, False, BF16),
            (0.0, 1024, 80, False, False, True, True, FP16),
            (0.0, 1024, 80, False, True, False, False, BF16),
            (0.0, 1024, 80, False, True, False, True, FP16),
            (0.0, 1024, 80, False, True, True, False, FP16),
            (0.0, 1024, 80, False, True, True, False, BF16),
            (0.0, 1024, 80, False, True, True, True, FP16),
            (0.0, 1024, 80, True, False, True, True, BF16),
            (0.0, 1024, 80, True, True, False, False, FP16),
            (0.0, 1025, 40, False, False, False, True, BF16),
            (0.0, 1025, 40, False, True, False, False, BF16),
            (0.0, 1025, 40, False, True, False, True, FP16),
            (0.0, 1025, 40, False, True, True, False, FP16),
            (0.0, 1025, 40, False, True, True, True, BF16),
            (0.0, 1025, 40, True, True, False, False, BF16),
            (0.0, 1025, 80, False, False, False, False, BF16),
            (0.0, 1025, 80, False, False, False, True, FP16),
            (0.0, 1025, 80, False, False, True, True, BF16),
            (0.0, 1025, 80, False, True, False, False, FP16),
            (0.0, 1025, 80, False, True, False, False, BF16),
            (0.0, 1025, 80, False, True, False, True, FP16),
            (0.0, 1025, 80, False, True, True, True, FP16),
            (0.0, 1025, 80, True, False, False, True, FP16),
            (0.0, 1025, 80, True, False, True, False, FP16),
            (0.0, 1025, 80, True, True, True, False, FP16),
            (0.0, 2048, 40, False, False, False, False, FP16),
            (0.0, 2048, 40, False, False, False, False, BF16),
            (0.0, 2048, 40, False, False, False, True, FP16),
            (0.0, 2048, 40, False, False, True, True, FP16),
            (0.0, 2048, 40, False, False, True, True, BF16),
            (0.0, 2048, 40, False, True, False, False, FP16),
            (0.0, 2048, 40, False, True, False, False, BF16),
            (0.0, 2048, 40, False, True, True, False, FP16),
            (0.0, 2048, 40, False, True, True, False, BF16),
            (0.0, 2048, 40, False, True, True, True, FP16),
            (0.0, 2048, 40, False, True, True, True, BF16),
            (0.0, 2048, 40, True, False, False, False, FP16),
            (0.0, 2048, 40, True, False, False, True, FP16),
            (0.0, 2048, 40, True, False, True, False, FP16),
            (0.0, 2048, 40, True, False, True, False, BF16),
            (0.0, 2048, 40, True, True, False, False, FP16),
            (0.0, 2048, 40, True, True, True, False, FP16),
            (0.0, 2048, 40, True, True, True, True, FP16),
            (0.0, 2048, 80, False, False, False, False, BF16),
            (0.0, 2048, 80, False, False, True, False, BF16),
            (0.0, 2048, 80, False, False, True, True, FP16),
            (0.0, 2048, 80, False, False, True, True, BF16),
            (0.0, 2048, 80, False, True, False, True, FP16),
            (0.0, 2048, 80, False, True, True, False, FP16),
            (0.0, 2048, 80, False, True, True, True, BF16),
            (0.0, 2048, 80, True, False, False, False, FP16),
            (0.0, 2048, 80, True, False, False, False, BF16),
            (0.0, 2048, 80, True, False, False, True, FP16),
            (0.0, 2048, 80, True, False, False, True, BF16),
            (0.0, 2048, 80, True, False, True, True, FP16),
            (0.0, 2048, 80, True, True, False, False, BF16),
            (0.0, 2048, 80, True, True, False, True, FP16),
            (0.0, 2048, 80, True, True, True, False, BF16),
            (0.0, 2048, 80, True, True, True, True, FP16),
        },
        bw_only={
            # dropout_p, seqlen, d, causal, local, alibi, deterministic, dtype
            (0.0, 97, 40, False, False, True, False, FP16),
            (0.0, 97, 40, False, False, True, True, FP16),
            (0.0, 97, 40, False, True, True, False, FP16),
            (0.0, 97, 40, False, True, True, True, FP16),
            (0.0, 128, 40, True, True, True, False, FP16),
            (0.0, 128, 40, True, True, True, True, FP16),
            (0.0, 128, 256, True, False, True, False, FP16),
            (0.0, 128, 256, True, False, True, True, FP16),
            (0.0, 128, 256, True, True, True, False, FP16),
            (0.0, 128, 256, True, True, True, True, FP16),
            (0.0, 200, 80, True, False, False, False, FP16),
            (0.0, 200, 80, True, False, False, True, FP16),
            (0.0, 384, 40, False, False, True, False, BF16),
            (0.0, 384, 40, False, False, True, True, FP16),
            (0.0, 384, 40, False, True, True, False, FP16),
            (0.0, 384, 40, False, True, True, True, FP16),
            (0.0, 384, 40, True, True, True, True, BF16),
            (0.0, 384, 80, True, True, False, False, FP16),
            (0.0, 384, 80, True, True, True, False, FP16),
            (0.0, 384, 80, True, True, True, False, BF16),
            (0.0, 384, 80, True, True, True, True, BF16),
            (0.0, 384, 192, True, False, True, False, FP16),
            (0.0, 384, 192, True, False, True, True, FP16),
            (0.0, 768, 40, False, False, False, False, BF16),
            (0.0, 768, 40, False, False, True, False, FP16),
            (0.0, 768, 40, False, True, True, False, FP16),
            (0.0, 768, 40, True, True, False, False, FP16),
            (0.0, 768, 59, True, False, False, False, FP16),
            (0.0, 768, 59, True, False, False, True, FP16),
            (0.0, 768, 59, True, True, False, False, FP16),
            (0.0, 768, 59, True, True, False, True, FP16),
            (0.0, 768, 80, False, False, False, False, BF16),
            (0.0, 768, 80, False, False, False, True, BF16),
            (0.0, 768, 80, False, True, False, False, BF16),
            (0.0, 768, 80, False, True, False, True, FP16),
            (0.0, 768, 80, False, True, False, True, BF16),
            (0.0, 768, 80, False, True, True, False, FP16),
            (0.0, 768, 80, False, True, True, False, BF16),
            (0.0, 768, 80, False, True, True, True, FP16),
            (0.0, 768, 80, False, True, True, True, BF16),
            (0.0, 768, 80, True, False, False, False, BF16),
            (0.0, 768, 80, True, False, False, True, BF16),
            (0.0, 768, 80, True, False, True, True, FP16),
            (0.0, 768, 80, True, False, True, True, BF16),
            (0.0, 768, 80, True, True, True, False, FP16),
            (0.0, 768, 80, True, True, True, False, BF16),
            (0.0, 1024, 40, False, False, False, False, FP16),
            (0.0, 1024, 40, False, False, True, True, BF16),
            (0.0, 1024, 40, False, True, False, True, FP16),
            (0.0, 1024, 40, True, True, False, False, BF16),
            (0.0, 1024, 40, True, True, False, True, FP16),
            (0.0, 1024, 40, True, True, False, True, BF16),
            (0.0, 1024, 80, False, False, False, True, FP16),
            (0.0, 1024, 80, False, False, True, True, BF16),
            (0.0, 1024, 80, False, True, False, False, FP16),
            (0.0, 1024, 80, False, True, False, True, BF16),
            (0.0, 1024, 80, False, True, True, True, BF16),
            (0.0, 1024, 80, True, False, False, False, FP16),
            (0.0, 1024, 80, True, False, False, False, BF16),
            (0.0, 1024, 80, True, False, False, True, FP16),
            (0.0, 1024, 80, True, False, False, True, BF16),
            (0.0, 1024, 80, True, False, True, False, FP16),
            (0.0, 1024, 80, True, False, True, False, BF16),
            (0.0, 1024, 80, True, False, True, True, FP16),
            (0.0, 1024, 80, True, True, False, False, BF16),
            (0.0, 1024, 80, True, True, False, True, FP16),
            (0.0, 1024, 80, True, True, False, True, BF16),
            (0.0, 1024, 80, True, True, True, False, FP16),
            (0.0, 1024, 80, True, True, True, False, BF16),
            (0.0, 1024, 80, True, True, True, True, FP16),
            (0.0, 1024, 80, True, True, True, True, BF16),
            (0.0, 1025, 32, True, False, False, False, FP16),
            (0.0, 1025, 32, True, False, False, True, FP16),
            (0.0, 1025, 32, True, True, False, False, FP16),
            (0.0, 1025, 32, True, True, False, True, FP16),
            (0.0, 1025, 40, False, False, False, False, FP16),
            (0.0, 1025, 40, False, False, True, False, FP16),
            (0.0, 1025, 40, False, False, True, False, BF16),
            (0.0, 1025, 40, False, True, True, False, BF16),
            (0.0, 1025, 40, True, True, False, True, FP16),
            (0.0, 1025, 40, True, True, True, False, FP16),
            (0.0, 1025, 64, True, False, True, False, FP16),
            (0.0, 1025, 64, True, False, True, True, FP16),
            (0.0, 1025, 64, True, True, True, False, FP16),
            (0.0, 1025, 64, True, True, True, True, FP16),
            (0.0, 1025, 80, False, False, False, True, BF16),
            (0.0, 1025, 80, False, False, True, False, FP16),
            (0.0, 1025, 80, False, True, True, False, BF16),
            (0.0, 1025, 80, True, False, False, False, FP16),
            (0.0, 1025, 80, True, False, True, True, BF16),
            (0.0, 1025, 80, True, True, False, False, FP16),
            (0.0, 1025, 80, True, True, True, True, FP16),
            (0.0, 2048, 40, False, False, False, True, BF16),
            (0.0, 2048, 40, False, False, True, False, FP16),
            (0.0, 2048, 40, False, False, True, False, BF16),
            (0.0, 2048, 40, False, True, False, True, FP16),
            (0.0, 2048, 40, False, True, False, True, BF16),
            (0.0, 2048, 40, True, False, False, False, BF16),
            (0.0, 2048, 40, True, False, True, True, BF16),
            (0.0, 2048, 40, True, True, False, False, BF16),
            (0.0, 2048, 40, True, True, False, True, FP16),
            (0.0, 2048, 40, True, True, False, True, BF16),
            (0.0, 2048, 40, True, True, True, False, BF16),
            (0.0, 2048, 40, True, True, True, True, BF16),
            (0.0, 2048, 80, False, False, False, False, FP16),
            (0.0, 2048, 80, False, False, False, True, FP16),
            (0.0, 2048, 80, False, False, False, True, BF16),
            (0.0, 2048, 80, False, False, True, False, FP16),
            (0.0, 2048, 80, False, True, False, False, FP16),
            (0.0, 2048, 80, False, True, True, True, FP16),
            (0.0, 2048, 80, True, False, True, False, FP16),
            (0.0, 2048, 80, True, False, True, False, BF16),
            (0.0, 2048, 80, True, False, True, True, BF16),
            (0.0, 2048, 80, True, True, False, False, FP16),
            (0.0, 2048, 80, True, True, True, False, FP16),
        },
        nmz_only={
            # dropout_p, seqlen, d, causal, local, alibi, deterministic, dtype
            (0.0, 128, 96, True, True, True, False, FP16),
            (0.0, 128, 96, True, True, True, True, FP16),
            (0.0, 200, 80, True, False, True, False, FP16),
            (0.0, 200, 80, True, False, True, True, FP16),
            (0.0, 200, 80, True, True, True, False, FP16),
            (0.0, 200, 80, True, True, True, True, FP16),
            (0.0, 384, 32, True, False, False, False, FP16),
            (0.0, 384, 32, True, False, False, True, FP16),
            (0.0, 384, 59, True, False, True, False, FP16),
            (0.0, 384, 59, True, False, True, True, FP16),
            (0.0, 768, 40, False, True, True, True, FP16),
            (0.0, 768, 80, False, False, True, False, BF16),
            (0.0, 1025, 40, False, True, False, False, FP16),
            (0.0, 1025, 40, False, True, False, True, BF16),
            (0.0, 1025, 40, True, False, False, False, FP16),
            (0.0, 1025, 40, True, False, False, False, BF16),
            (0.0, 1025, 40, True, False, False, True, FP16),
            (0.0, 1025, 40, True, False, False, True, BF16),
            (0.0, 1025, 40, True, False, True, False, FP16),
            (0.0, 1025, 40, True, False, True, False, BF16),
            (0.0, 1025, 40, True, False, True, True, FP16),
            (0.0, 1025, 40, True, False, True, True, BF16),
            (0.0, 1025, 40, True, True, False, False, FP16),
            (0.0, 1025, 40, True, True, False, True, BF16),
            (0.0, 1025, 40, True, True, True, False, BF16),
            (0.0, 1025, 40, True, True, True, True, BF16),
            (0.0, 1025, 80, False, True, False, True, BF16),
            (0.0, 1025, 80, False, True, True, True, BF16),
            (0.0, 1025, 80, True, True, False, False, BF16),
            (0.0, 1025, 80, True, True, False, True, FP16),
            (0.0, 1025, 80, True, True, True, False, BF16),
            (0.0, 2048, 40, True, False, False, True, BF16),
            (0.0, 2048, 40, True, False, True, True, FP16),
            (0.0, 2048, 80, True, True, False, True, BF16),
            (0.0, 2048, 96, True, False, True, False, FP16),
            (0.0, 2048, 96, True, False, True, True, FP16),
            (0.0, 2048, 96, True, True, True, False, FP16),
            (0.0, 2048, 96, True, True, True, True, FP16),
        },
    )


def _output_cases():
    """三端共同通过 21,036 条，NV 与 BW 通过 21,090 条，NV 与 NMZ 通过 21,062 条。"""
    # softcap, dropout_p, seqlen_q, seqlen_k, d, causal, local, alibi, deterministic, mha_type, dtype, kvpacked
    return _matrix(
        (0.0,), (0.0,), _OUTPUT_LENGTHS, _OUTPUT_DIMS,
        _BOOL, _BOOL, _BOOL, _BOOL, ("mha", "mqa", "gqa"), _DTYPES, (True, False),
        exclude={
            # softcap, dropout_p, seqlen_q, seqlen_k, d, causal, local, alibi, deterministic, mha_type, dtype, kvpacked
            (0.0, 0.0, 256, 512, 32, True, False, True, False, "mqa", FP16, True),
            (0.0, 0.0, 256, 512, 32, True, False, True, True, "mqa", FP16, True),
            (0.0, 0.0, 512, 256, 32, False, True, False, False, "gqa", FP16, False),
            (0.0, 0.0, 512, 256, 32, False, True, False, True, "gqa", FP16, False),
        },
        bw_only={
            # softcap, dropout_p, seqlen_q, seqlen_k, d, causal, local, alibi, deterministic, mha_type, dtype, kvpacked
            (0.0, 0.0, 128, 217, 160, False, True, False, False, "mha", FP16, False),
            (0.0, 0.0, 128, 217, 160, False, True, False, True, "mha", FP16, False),
            (0.0, 0.0, 512, 256, 32, False, False, True, False, "mha", FP16, True),
            (0.0, 0.0, 512, 256, 32, False, False, True, True, "mha", FP16, True),
            (0.0, 0.0, 512, 256, 32, True, False, True, False, "mha", FP16, True),
            (0.0, 0.0, 512, 256, 32, True, False, True, True, "mha", FP16, True),
            (0.0, 0.0, 512, 256, 32, True, True, False, False, "mha", FP16, True),
            (0.0, 0.0, 512, 256, 32, True, True, False, True, "mha", FP16, True),
            (0.0, 0.0, 512, 256, 32, True, True, True, False, "mha", FP16, True),
            (0.0, 0.0, 512, 256, 32, True, True, True, True, "mha", FP16, True),
            (0.0, 0.0, 512, 256, 160, False, True, True, False, "gqa", FP16, False),
            (0.0, 0.0, 512, 256, 160, False, True, True, True, "gqa", FP16, False),
            (0.0, 0.0, 512, 256, 160, True, False, True, False, "mqa", FP16, True),
            (0.0, 0.0, 512, 256, 160, True, False, True, True, "mqa", FP16, True),
            (0.0, 0.0, 512, 256, 160, True, True, True, False, "mqa", FP16, True),
            (0.0, 0.0, 512, 256, 160, True, True, True, True, "mqa", FP16, True),
            (0.0, 0.0, 512, 256, 192, False, False, True, False, "gqa", FP16, True),
            (0.0, 0.0, 512, 256, 192, False, False, True, True, "gqa", FP16, True),
            (0.0, 0.0, 512, 256, 192, False, True, False, False, "mqa", FP16, False),
            (0.0, 0.0, 512, 256, 192, False, True, False, False, "gqa", FP16, True),
            (0.0, 0.0, 512, 256, 192, False, True, False, True, "mqa", FP16, False),
            (0.0, 0.0, 512, 256, 192, False, True, False, True, "gqa", FP16, True),
            (0.0, 0.0, 512, 256, 192, False, True, True, False, "gqa", FP16, True),
            (0.0, 0.0, 512, 256, 192, False, True, True, True, "gqa", FP16, True),
            (0.0, 0.0, 512, 256, 224, True, False, False, False, "mha", FP16, False),
            (0.0, 0.0, 512, 256, 224, True, False, False, True, "mha", FP16, False),
            (0.0, 0.0, 512, 256, 256, False, True, True, False, "mqa", FP16, False),
            (0.0, 0.0, 512, 256, 256, False, True, True, True, "mqa", FP16, False),
            (0.0, 0.0, 1024, 1024, 160, False, False, True, False, "mha", FP16, False),
            (0.0, 0.0, 1024, 1024, 160, False, False, True, True, "mha", FP16, False),
            (0.0, 0.0, 1024, 1024, 160, False, True, True, False, "mha", FP16, False),
            (0.0, 0.0, 1024, 1024, 160, False, True, True, True, "mha", FP16, False),
            (0.0, 0.0, 1024, 1024, 224, True, False, False, False, "mqa", FP16, False),
            (0.0, 0.0, 1024, 1024, 224, True, False, False, True, "mqa", FP16, False),
            (0.0, 0.0, 1024, 1024, 224, True, True, False, False, "mqa", FP16, False),
            (0.0, 0.0, 1024, 1024, 224, True, True, False, True, "mqa", FP16, False),
            (0.0, 0.0, 1023, 1024, 160, True, False, True, False, "mha", FP16, False),
            (0.0, 0.0, 1023, 1024, 160, True, False, True, True, "mha", FP16, False),
            (0.0, 0.0, 1023, 1024, 160, True, True, True, False, "mha", FP16, False),
            (0.0, 0.0, 1023, 1024, 160, True, True, True, True, "mha", FP16, False),
            (0.0, 0.0, 1023, 1024, 192, True, True, False, False, "gqa", FP16, True),
            (0.0, 0.0, 1023, 1024, 192, True, True, False, True, "gqa", FP16, True),
            (0.0, 0.0, 1024, 1023, 192, True, False, True, False, "mha", FP16, False),
            (0.0, 0.0, 1024, 1023, 192, True, False, True, True, "mha", FP16, False),
            (0.0, 0.0, 1024, 1023, 192, True, True, True, False, "mha", FP16, False),
            (0.0, 0.0, 1024, 1023, 192, True, True, True, True, "mha", FP16, False),
            (0.0, 0.0, 2048, 2048, 224, True, False, True, False, "mha", FP16, False),
            (0.0, 0.0, 2048, 2048, 224, True, False, True, True, "mha", FP16, False),
            (0.0, 0.0, 2048, 2048, 224, True, True, True, False, "mha", FP16, False),
            (0.0, 0.0, 2048, 2048, 224, True, True, True, True, "mha", FP16, False),
            (0.0, 0.0, 2048, 2048, 256, True, False, True, False, "mha", FP16, True),
            (0.0, 0.0, 2048, 2048, 256, True, False, True, True, "mha", FP16, True),
            (0.0, 0.0, 2048, 2048, 256, True, True, True, False, "mha", FP16, True),
            (0.0, 0.0, 2048, 2048, 256, True, True, True, True, "mha", FP16, True),
        },
        nmz_only={
            # softcap, dropout_p, seqlen_q, seqlen_k, d, causal, local, alibi, deterministic, mha_type, dtype, kvpacked
            (0.0, 0.0, 512, 256, 32, False, False, True, False, "gqa", FP16, False),
            (0.0, 0.0, 512, 256, 32, False, False, True, True, "gqa", FP16, False),
            (0.0, 0.0, 512, 256, 128, False, True, True, False, "mha", FP16, False),
            (0.0, 0.0, 512, 256, 128, False, True, True, True, "mha", FP16, False),
            (0.0, 0.0, 512, 256, 160, False, True, True, False, "mha", FP16, False),
            (0.0, 0.0, 512, 256, 160, False, True, True, False, "mqa", FP16, False),
            (0.0, 0.0, 512, 256, 160, False, True, True, True, "mha", FP16, False),
            (0.0, 0.0, 512, 256, 160, False, True, True, True, "mqa", FP16, False),
            (0.0, 0.0, 512, 256, 224, False, True, False, False, "mha", FP16, True),
            (0.0, 0.0, 512, 256, 224, False, True, False, True, "mha", FP16, True),
            (0.0, 0.0, 512, 256, 224, False, True, True, False, "mha", FP16, True),
            (0.0, 0.0, 512, 256, 224, False, True, True, False, "mha", FP16, False),
            (0.0, 0.0, 512, 256, 224, False, True, True, True, "mha", FP16, True),
            (0.0, 0.0, 512, 256, 224, False, True, True, True, "mha", FP16, False),
            (0.0, 0.0, 512, 256, 256, False, True, True, False, "mha", FP16, True),
            (0.0, 0.0, 512, 256, 256, False, True, True, True, "mha", FP16, True),
            (0.0, 0.0, 1024, 1024, 256, True, True, False, False, "mha", FP16, False),
            (0.0, 0.0, 1024, 1024, 256, True, True, False, True, "mha", FP16, False),
            (0.0, 0.0, 1023, 1024, 192, True, True, True, False, "gqa", FP16, True),
            (0.0, 0.0, 1023, 1024, 192, True, True, True, True, "gqa", FP16, True),
            (0.0, 0.0, 1024, 1023, 192, True, False, False, False, "mha", FP16, True),
            (0.0, 0.0, 1024, 1023, 192, True, False, False, False, "gqa", FP16, False),
            (0.0, 0.0, 1024, 1023, 192, True, False, False, True, "mha", FP16, True),
            (0.0, 0.0, 1024, 1023, 192, True, False, False, True, "gqa", FP16, False),
            (0.0, 0.0, 2048, 2048, 160, True, False, False, False, "mha", FP16, False),
            (0.0, 0.0, 2048, 2048, 160, True, False, False, True, "mha", FP16, False),
        },
    )


def _causal_cases():
    """三端共同通过 904 条，NV 与 BW 通过 938 条，NV 与 NMZ 通过 922 条。"""
    # seqlen_q, seqlen_k, swap_sq_sk, d, local, dtype
    return _matrix(
        _CAUSAL_LENGTHS, _BOOL, _DIMS, _BOOL, _DTYPES,
        exclude={
            # seqlen_q, seqlen_k, swap_sq_sk, d, local, dtype
            (127, 512, True, 80, False, FP16),
            (127, 513, True, 80, True, FP16),
            (113, 203, True, 40, False, FP16),
            (113, 211, True, 64, False, FP16),
        },
        bw_only={
            # seqlen_q, seqlen_k, swap_sq_sk, d, local, dtype
            (1, 239, False, 32, False, FP16),
            (3, 799, True, 192, False, FP16),
            (3, 799, True, 192, True, FP16),
            (127, 512, True, 40, True, FP16),
            (127, 512, True, 59, False, FP16),
            (127, 512, True, 192, True, FP16),
            (127, 512, True, 224, False, FP16),
            (127, 512, True, 224, True, FP16),
            (127, 513, True, 64, False, FP16),
            (127, 513, True, 64, True, FP16),
            (127, 513, True, 192, False, FP16),
            (113, 203, False, 192, True, FP16),
            (113, 203, True, 192, True, FP16),
            (128, 217, True, 40, False, FP16),
            (128, 217, True, 40, True, FP16),
            (113, 211, True, 224, False, FP16),
            (108, 256, True, 59, False, FP16),
            (108, 256, True, 59, True, FP16),
            (108, 256, True, 96, False, FP16),
            (108, 256, True, 160, False, FP16),
            (108, 256, True, 192, True, FP16),
            (256, 512, True, 111, True, FP16),
            (256, 512, True, 128, False, FP16),
            (256, 512, True, 224, False, FP16),
            (256, 512, True, 224, True, FP16),
            (1023, 1024, False, 224, False, FP16),
            (1023, 1024, False, 224, True, FP16),
            (1023, 1024, True, 32, True, FP16),
            (1023, 1024, True, 64, False, FP16),
            (1023, 1024, True, 64, True, FP16),
            (1023, 1024, True, 160, False, FP16),
            (1023, 1024, True, 160, True, FP16),
            (1023, 1024, True, 256, False, FP16),
            (1023, 1024, True, 256, True, FP16),
        },
        nmz_only={
            # seqlen_q, seqlen_k, swap_sq_sk, d, local, dtype
            (3, 799, True, 160, False, FP16),
            (3, 799, True, 160, True, FP16),
            (127, 512, True, 80, True, FP16),
            (127, 512, True, 160, False, FP16),
            (127, 512, True, 160, True, FP16),
            (127, 513, True, 80, False, FP16),
            (113, 203, True, 80, False, FP16),
            (113, 203, True, 160, False, FP16),
            (113, 203, True, 160, True, FP16),
            (113, 211, True, 160, False, FP16),
            (113, 211, True, 160, True, FP16),
            (113, 211, True, 224, True, FP16),
            (108, 256, True, 32, False, FP16),
            (108, 256, True, 32, True, FP16),
            (1023, 1024, True, 59, False, FP16),
            (1023, 1024, True, 59, True, FP16),
            (1023, 1024, True, 224, False, FP16),
            (1023, 1024, True, 224, True, FP16),
        },
    )


def _splitkv_cases():
    """三端共同通过 6,804 条，NV 与 BW 通过 6,858 条，NV 与 NMZ 通过 6,836 条。"""
    # seqlen_q, seqlen_k, swap_sq_sk, d, causal, local, alibi, deterministic, dtype
    return _matrix(
        _SPLITKV_LENGTHS, _BOOL, _DIMS, _BOOL, _BOOL, _BOOL, _BOOL, _DTYPES,
        exclude={
            # seqlen_q, seqlen_k, swap_sq_sk, d, causal, local, alibi, deterministic, dtype
            (3, 799, True, 80, False, True, False, False, FP16),
            (3, 799, True, 80, False, True, False, True, FP16),
            (3, 799, True, 80, True, False, False, False, FP16),
            (3, 799, True, 80, True, False, False, True, FP16),
            (3, 799, True, 80, True, True, False, False, FP16),
            (3, 799, True, 80, True, True, False, True, FP16),
            (16, 20000, True, 192, False, True, False, False, FP16),
            (16, 20000, True, 192, False, True, False, True, FP16),
            (16, 100000, True, 192, True, True, False, False, FP16),
            (16, 100000, True, 192, True, True, False, True, FP16),
            (128, 128, False, 32, True, False, False, False, FP16),
            (128, 128, False, 32, True, False, False, True, FP16),
            (128, 128, False, 32, True, True, False, False, FP16),
            (128, 128, False, 32, True, True, False, True, FP16),
            (128, 128, True, 32, True, False, False, False, FP16),
            (128, 128, True, 32, True, False, False, True, FP16),
            (128, 128, True, 32, True, True, False, False, FP16),
            (128, 128, True, 32, True, True, False, True, FP16),
            (256, 256, False, 32, True, True, False, False, FP16),
            (256, 256, False, 32, True, True, False, True, FP16),
            (256, 256, True, 32, True, True, False, False, FP16),
            (256, 256, True, 32, True, True, False, True, FP16),
        },
        bw_only={
            # seqlen_q, seqlen_k, swap_sq_sk, d, causal, local, alibi, deterministic, dtype
            (3, 1024, True, 80, False, True, False, False, FP16),
            (3, 1024, True, 80, False, True, False, True, FP16),
            (3, 1024, True, 80, True, False, False, False, FP16),
            (3, 1024, True, 80, True, False, False, True, FP16),
            (3, 1024, True, 80, True, True, False, False, FP16),
            (3, 1024, True, 80, True, True, False, True, FP16),
            (3, 1024, True, 160, False, True, False, False, FP16),
            (3, 1024, True, 160, False, True, False, True, FP16),
            (3, 1024, True, 160, True, False, False, False, FP16),
            (3, 1024, True, 160, True, False, False, True, FP16),
            (3, 1024, True, 160, True, True, False, False, FP16),
            (3, 1024, True, 160, True, True, False, True, FP16),
            (64, 800, True, 192, True, True, False, False, FP16),
            (64, 800, True, 192, True, True, False, True, FP16),
            (3, 799, True, 96, False, True, False, False, FP16),
            (3, 799, True, 96, False, True, False, True, FP16),
            (3, 799, True, 96, True, False, False, False, FP16),
            (3, 799, True, 96, True, False, False, True, FP16),
            (3, 799, True, 96, True, True, False, False, FP16),
            (3, 799, True, 96, True, True, False, True, FP16),
            (3, 799, True, 128, False, True, False, False, FP16),
            (3, 799, True, 128, False, True, False, True, FP16),
            (3, 799, True, 128, True, False, False, False, FP16),
            (3, 799, True, 128, True, False, False, True, FP16),
            (3, 799, True, 128, True, True, False, False, FP16),
            (3, 799, True, 128, True, True, False, True, FP16),
            (3, 799, True, 192, False, True, False, False, FP16),
            (3, 799, True, 192, False, True, False, True, FP16),
            (3, 799, True, 192, True, False, False, False, FP16),
            (3, 799, True, 192, True, False, False, True, FP16),
            (3, 799, True, 192, True, True, False, False, FP16),
            (3, 799, True, 192, True, True, False, True, FP16),
            (64, 2048, True, 32, False, True, False, False, FP16),
            (64, 2048, True, 32, False, True, False, True, FP16),
            (16, 20000, True, 160, True, False, False, False, FP16),
            (16, 20000, True, 160, True, False, False, True, FP16),
            (16, 20000, True, 160, True, True, False, False, FP16),
            (16, 20000, True, 160, True, True, False, True, FP16),
            (16, 20000, True, 256, True, False, False, False, FP16),
            (16, 20000, True, 256, True, False, False, True, FP16),
            (16, 20000, True, 256, True, True, False, False, FP16),
            (16, 20000, True, 256, True, True, False, True, FP16),
            (16, 100000, True, 192, True, False, False, False, FP16),
            (16, 100000, True, 192, True, False, False, True, FP16),
            (16, 100000, True, 224, False, True, False, False, FP16),
            (16, 100000, True, 224, False, True, False, True, FP16),
            (256, 256, False, 224, True, False, False, False, FP16),
            (256, 256, False, 224, True, False, False, True, FP16),
            (256, 256, False, 224, True, True, False, False, FP16),
            (256, 256, False, 224, True, True, False, True, FP16),
            (256, 256, True, 224, True, False, False, False, FP16),
            (256, 256, True, 224, True, False, False, True, FP16),
            (256, 256, True, 224, True, True, False, False, FP16),
            (256, 256, True, 224, True, True, False, True, FP16),
        },
        nmz_only={
            # seqlen_q, seqlen_k, swap_sq_sk, d, causal, local, alibi, deterministic, dtype
            (3, 1024, True, 59, False, True, False, False, FP16),
            (3, 1024, True, 59, False, True, False, True, FP16),
            (3, 1024, True, 59, True, False, False, False, FP16),
            (3, 1024, True, 59, True, False, False, True, FP16),
            (3, 1024, True, 59, True, True, False, False, FP16),
            (3, 1024, True, 59, True, True, False, True, FP16),
            (1, 339, True, 160, False, False, False, False, BF16),
            (1, 339, True, 160, False, False, False, True, BF16),
            (1, 339, True, 160, False, False, True, False, BF16),
            (1, 339, True, 160, False, False, True, True, BF16),
            (1, 339, True, 192, False, False, True, False, BF16),
            (1, 339, True, 192, False, False, True, True, BF16),
            (1, 339, True, 224, False, False, False, False, BF16),
            (1, 339, True, 224, False, False, False, True, BF16),
            (1, 339, True, 224, False, False, True, False, BF16),
            (1, 339, True, 224, False, False, True, True, BF16),
            (64, 800, True, 32, True, False, False, False, FP16),
            (64, 800, True, 32, True, False, False, True, FP16),
            (3, 799, True, 160, False, False, False, False, FP16),
            (3, 799, True, 160, False, False, False, True, FP16),
            (64, 2048, True, 256, False, True, False, False, FP16),
            (64, 2048, True, 256, False, True, False, True, FP16),
            (16, 20000, True, 192, True, True, False, False, FP16),
            (16, 20000, True, 192, True, True, False, True, FP16),
            (16, 100000, False, 96, True, False, True, False, FP16),
            (16, 100000, False, 96, True, False, True, True, FP16),
            (16, 100000, False, 160, True, False, True, False, FP16),
            (16, 100000, False, 160, True, False, True, True, FP16),
            (16, 100000, True, 160, True, False, False, False, FP16),
            (16, 100000, True, 160, True, False, False, True, FP16),
            (16, 100000, True, 160, True, True, False, False, FP16),
            (16, 100000, True, 160, True, True, False, True, FP16),
        },
    )


def _race_condition_cases():
    """三端共同通过 670 条，NV 与 BW 通过 671 条，NV 与 NMZ 通过 670 条。"""
    # dropout_p, seqlen_q, seqlen_k, d, causal, dtype
    return _matrix(
        (0.0, 0.17), _RACE_LENGTHS, _DIMS, _BOOL, (FP16,),
        exclude={
            # dropout_p, seqlen_q, seqlen_k, d, causal, dtype
            (0.0, 1024, 128, 32, True, FP16),
        },
        bw_only={
            # dropout_p, seqlen_q, seqlen_k, d, causal, dtype
            (0.17, 1024, 128, 32, True, FP16),
        },
    )


def _bwd_overflow_cases():
    """三端共同通过 25 条，NV 与 BW 通过 25 条，NV 与 NMZ 通过 29 条。"""
    # seqlen, d, causal, dtype
    return _matrix(
        (1, 2, 5, 17, 128), (16, 32, 64), _BOOL, (FP16,),
        exclude={
            # seqlen, d, causal, dtype
            (2, 32, True, FP16),
        },
        nmz_only={
            # seqlen, d, causal, dtype
            (2, 16, False, FP16),
            (5, 16, False, FP16),
            (17, 16, False, FP16),
            (128, 16, False, FP16),
        },
    )


def _bwd_transpose_cases():
    """三端共同通过 32 条，NV 与 BW 通过 32 条，NV 与 NMZ 通过 32 条。"""
    # seqlen, d, causal, dtype
    return _matrix(
        (97, 128, 200, 256), (64, 128), _BOOL, _DTYPES,
    )


def _bwd_varlen_overflow_cases():
    """三端共同通过 6 条，NV 与 BW 通过 6 条，NV 与 NMZ 通过 6 条。"""
    # d, causal, dtype
    return _matrix(
        (16, 32, 64), _BOOL, (FP16,),
    )


def _deterministic_cases():
    """三端共同通过 1,920 条，NV 与 BW 通过 1,920 条，NV 与 NMZ 通过 1,920 条。"""
    # seqlen_q, seqlen_k, swap_sq_sk, d, causal, local, dtype
    return _matrix(
        _CAUSAL_LENGTHS, _BOOL, _DIMS, _BOOL, _BOOL, _DTYPES,
    )


def _cuda_graph_replay_cases():
    """三端共同通过 2 条，NV 与 BW 通过 2 条，NV 与 NMZ 通过 2 条。"""
    # mode
    return _matrix(
        ("dense", "varlen"),
    )


def attn_bias_from_alibi_slopes(
    slopes, seqlen_q, seqlen_k, query_padding_mask=None, key_padding_mask=None, causal=False, key_leftpad=None
):
    batch, nheads = slopes.shape
    device = slopes.device
    slopes = rearrange(slopes, "b h -> b h 1 1")
    if causal:
        return torch.arange(-seqlen_k + 1, 1, device=device, dtype=torch.float32) * slopes
    else:
        row_idx = rearrange(torch.arange(seqlen_q, device=device, dtype=torch.long), "s -> s 1")
        col_idx = torch.arange(seqlen_k, device=device, dtype=torch.long)
        if key_leftpad is not None:
            key_leftpad = rearrange(key_leftpad, "b -> b 1 1 1")
            col_idx = repeat(col_idx, "s -> b 1 1 s", b=key_leftpad.shape[0])
            col_idx = torch.where(col_idx >= key_leftpad, col_idx - key_leftpad, 2**32)
        sk = (
            seqlen_k
            if key_padding_mask is None
            else rearrange(key_padding_mask.sum(-1), "b -> b 1 1 1")
        )
        sq = (
            seqlen_q
            if query_padding_mask is None
            else rearrange(query_padding_mask.sum(-1), "b -> b 1 1 1")
        )
        relative_pos = torch.abs(row_idx + sk - sq - col_idx)
        return -slopes * relative_pos.to(dtype=slopes.dtype)


def construct_local_mask(
    seqlen_q,
    seqlen_k,
    window_size=(-1, -1),  # -1 means infinite window size
    query_padding_mask=None,
    key_padding_mask=None,
    device=None,
    key_leftpad=None,
):
    row_idx = rearrange(torch.arange(seqlen_q, device=device, dtype=torch.long), "s -> s 1")
    col_idx = torch.arange(seqlen_k, device=device, dtype=torch.long)
    if key_leftpad is not None:
        key_leftpad = rearrange(key_leftpad, "b -> b 1 1 1")
        col_idx = repeat(col_idx, "s -> b 1 1 s", b=key_leftpad.shape[0])
        col_idx = torch.where(col_idx >= key_leftpad, col_idx - key_leftpad, 2**32)
    sk = (
        seqlen_k
        if key_padding_mask is None
        else rearrange(key_padding_mask.sum(-1), "b -> b 1 1 1")
    )
    sq = (
        seqlen_q
        if query_padding_mask is None
        else rearrange(query_padding_mask.sum(-1), "b -> b 1 1 1")
    )
    if window_size[0] < 0:
        return col_idx > row_idx + sk - sq + window_size[1]
    else:
        sk = torch.full_like(col_idx, seqlen_k) if key_padding_mask is None else sk
        return torch.logical_or(
            col_idx > torch.minimum(row_idx + sk - sq + window_size[1], sk),
            col_idx < row_idx + sk - sq - window_size[0],
        )


def attention_ref(
    q,
    k,
    v,
    query_padding_mask=None,
    key_padding_mask=None,
    attn_bias=None,
    dropout_p=0.0,
    dropout_mask=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite window size
    softcap=0.0,
    upcast=True,
    reorder_ops=False,
    key_leftpad=None,
):
    """
    Arguments:
        q: (batch_size, seqlen_q, nheads, head_dim)
        k: (batch_size, seqlen_k, nheads_k, head_dim)
        v: (batch_size, seqlen_k, nheads_k, head_dim)
        query_padding_mask: (batch_size, seqlen_q)
        key_padding_mask: (batch_size, seqlen_k)
        attn_bias: broadcastable to (batch_size, nheads, seqlen_q, seqlen_k)
        dropout_p: float
        dropout_mask: (batch_size, nheads, seqlen_q, seqlen_k)
        causal: whether to apply causal masking
        window_size: (int, int), left and right window size
        upcast: whether to cast all inputs to fp32, do all computation in fp32, then cast
            output back to fp16/bf16.
        reorder_ops: whether to change the order of operations (scaling k instead of scaling q, etc.)
            without changing the math. This is to estimate the numerical error from operation
            reordering.
    Output:
        output: (batch_size, seqlen_q, nheads, head_dim)
        attention: (batch_size, nheads, seqlen_q, seqlen_k), softmax after dropout
    """
    if causal:
        window_size = (window_size[0], 0)
    dtype_og = q.dtype
    if upcast:
        q, k, v = q.float(), k.float(), v.float()
    seqlen_q, seqlen_k = q.shape[1], k.shape[1]
    k = repeat(k, "b s h d -> b s (h g) d", g=q.shape[2] // k.shape[2])
    v = repeat(v, "b s h d -> b s (h g) d", g=q.shape[2] // v.shape[2])
    d = q.shape[-1]
    if not reorder_ops:
        scores = torch.einsum("bthd,bshd->bhts", q / math.sqrt(d), k)
    else:
        scores = torch.einsum("bthd,bshd->bhts", q, k / math.sqrt(d))
    if softcap > 0:
        scores = scores / softcap
        scores = scores.tanh()
        scores = scores * softcap
    if key_padding_mask is not None:
        scores.masked_fill_(rearrange(~key_padding_mask, "b s -> b 1 1 s"), float("-inf"))
    if window_size[0] >= 0 or window_size[1] >= 0:
        local_mask = construct_local_mask(
            seqlen_q,
            seqlen_k,
            window_size,
            query_padding_mask,
            key_padding_mask,
            q.device,
            key_leftpad=key_leftpad,
        )
        scores.masked_fill_(local_mask, float("-inf"))
    if attn_bias is not None:
        scores = scores + attn_bias
    attention = torch.softmax(scores, dim=-1).to(v.dtype)
    # Some rows might be completely masked out so we fill them with zero instead of NaN
    if window_size[0] >= 0 or window_size[1] >= 0:
        attention = attention.masked_fill(torch.all(local_mask, dim=-1, keepdim=True), 0.0)
    # We want to mask here so that the attention matrix doesn't have any NaNs
    # Otherwise we'll get NaN in dV
    if query_padding_mask is not None:
        attention = attention.masked_fill(rearrange(~query_padding_mask, "b s -> b 1 s 1"), 0.0)
    dropout_scaling = 1.0 / (1 - dropout_p)
    # attention_drop = attention.masked_fill(~dropout_mask, 0.0) * dropout_scaling
    # output = torch.einsum('bhts,bshd->bthd', attention_drop , v)
    if dropout_mask is not None:
        attention_drop = attention.masked_fill(~dropout_mask, 0.0)
    else:
        attention_drop = attention
    output = torch.einsum("bhts,bshd->bthd", attention_drop, v * dropout_scaling)
    if query_padding_mask is not None:
        output.masked_fill_(rearrange(~query_padding_mask, "b s -> b s 1 1"), 0.0)
    return output.to(dtype=dtype_og), attention.to(dtype=dtype_og)


def attention_kvpacked_ref(
    q,
    kv,
    query_padding_mask=None,
    key_padding_mask=None,
    attn_bias=None,
    dropout_p=0.0,
    dropout_mask=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite window size
    softcap=0.0,
    upcast=True,
    reorder_ops=False,
    key_leftpad=None,
):
    return attention_ref(
        q,
        kv[:, :, 0],
        kv[:, :, 1],
        query_padding_mask,
        key_padding_mask,
        attn_bias,
        dropout_p,
        dropout_mask,
        upcast=upcast,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        reorder_ops=reorder_ops,
        key_leftpad=key_leftpad,
    )


def attention_qkvpacked_ref(
    qkv,
    key_padding_mask=None,
    attn_bias=None,
    dropout_p=0.0,
    dropout_mask=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite window size
    softcap=0.0,
    upcast=True,
    reorder_ops=False,
):
    return attention_ref(
        qkv[:, :, 0],
        qkv[:, :, 1],
        qkv[:, :, 2],
        key_padding_mask,
        key_padding_mask,
        attn_bias,
        dropout_p,
        dropout_mask,
        upcast=upcast,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        reorder_ops=reorder_ops,
    )


def convert_flash_attn_S_to_softmax(
    S,
    seqlen_q,
    seqlen_k,
    query_padding_mask,
    key_padding_mask,
    head_dim,
    is_dropout,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite window size
):
    """FlashAttention stores the S matrix in a different way.
    Arguments:
        S: (batch_size, nheads, seqlen_q_rounded, seqlen_k_rounded)
        query_padding_mask: (batch_size, seqlen_q_rounded)
        key_padding_mask: (batch_size, seqlen_k_rounded)
    """
    if causal:
        window_size = (window_size[0], 0)
    seqlen_q_rounded, seqlen_k_rounded = S.shape[-2:]
    S_converted = S
    if window_size[0] >= 0 or window_size[1] >= 0:
        local_mask = construct_local_mask(
            seqlen_q,
            seqlen_k,
            window_size,
            query_padding_mask,
            key_padding_mask,
            S.device,
        )
        local_mask = F.pad(
            local_mask,
            (0, seqlen_k_rounded - seqlen_k, 0, seqlen_q_rounded - seqlen_q),
            value=True,
        )
        S_converted = S_converted.masked_fill(local_mask, 0.0)

    # Need to zero out things not in attention_mask in case S was initialized with random values
    # and some of those values aren't overwritten.
    seqlen_q_og = (
        query_padding_mask.shape[-1] if query_padding_mask is not None else seqlen_q_rounded
    )
    if query_padding_mask is not None:
        query_padding_mask = F.pad(query_padding_mask, (0, seqlen_q_rounded - seqlen_q_og))
        S_converted = S_converted.masked_fill(rearrange(~query_padding_mask, "b s -> b 1 s 1"), 0.0)
    seqlen_k_og = key_padding_mask.shape[-1] if key_padding_mask is not None else seqlen_k
    if key_padding_mask is not None:
        key_padding_mask = F.pad(key_padding_mask, (0, seqlen_k_rounded - seqlen_k_og))
        S_converted = S_converted.masked_fill(rearrange(~key_padding_mask, "b s -> b 1 1 s"), 0.0)
    S_converted = F.pad(S_converted, (0, 0, 0, seqlen_q_og - seqlen_q_rounded))
    S_converted = F.pad(S_converted, (0, seqlen_k_og - seqlen_k_rounded))
    return S_converted[:, :, :seqlen_q, :seqlen_k]


def normalize_flash_attn_S(
    attn_unnorm,
    q,
    k,
    v,
    query_padding_mask=None,
    key_padding_mask=None,
    attn_bias=None,
    is_dropout=False,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite window size
):
    """
    Arguments:
        q: (batch_size, seqlen_q, nheads, head_dim)
        k, v: (batch_size, seqlen_k, nheads, head_dim)
        key_padding_mask: (batch_size, seqlen_q)
        attn_bias: broadcastable to (batch_size, nheads, seqlen_q, seqlen_k)
    Output:
        softmax_lse: (batch_size, nheads, seqlen_q)
        softmax_max: (batch_size, nheads, seqlen_q)
    """
    if causal:
        window_size = (window_size[0], 0)
    q, k, v = q.float(), k.float(), v.float()
    _, seqlen_q, _, head_dim = q.shape
    seqlen_k = k.shape[1]
    scores = torch.einsum("bthd,bshd->bhts", q / math.sqrt(head_dim), k)
    if key_padding_mask is not None:
        scores.masked_fill_(rearrange(~key_padding_mask, "b s -> b 1 1 s"), float("-inf"))
    if window_size[0] >= 0 or window_size[1] >= 0:
        local_mask = construct_local_mask(
            seqlen_q,
            seqlen_k,
            window_size,
            query_padding_mask,
            key_padding_mask,
            q.device,
        )
        scores.masked_fill_(local_mask, float("-inf"))
    if attn_bias is not None:
        scores = scores + attn_bias.to(dtype=scores.dtype)
    block_size_n = _get_block_size_n(scores.device, head_dim, is_dropout, causal)
    scores_block = scores.split(block_size_n, dim=-1)
    lse_block = torch.stack([torch.logsumexp(s, dim=-1) for s in scores_block], dim=-1)
    lse = torch.logsumexp(lse_block, dim=-1)
    # lse could be -inf (i.e. all values in scores are -inf), and we want to set those to inf
    # so that when we do torch.exp(m - lse), we get 0.0 instead of NaN.
    lse[lse == float("-inf")] = float("inf")
    scores_max_block = torch.stack([torch.amax(s, dim=-1) for s in scores_block], dim=-1)
    cummax_block = torch.cummax(scores_max_block.flip(-1), dim=-1).values.flip(-1).unbind(dim=-1)
    attn_unnorm_block = attn_unnorm.split(block_size_n, dim=-1)
    attn_norm = torch.cat(
        [
            a * rearrange(torch.exp(m - lse), "b h s -> b h s 1")
            for a, m in zip(attn_unnorm_block, cummax_block)
        ],
        dim=-1,
    )
    if query_padding_mask is not None:
        attn_norm.masked_fill_(rearrange(~query_padding_mask, "b s -> b 1 s 1"), 0.0)
    return attn_norm.to(dtype=attn_unnorm.dtype)


def get_dropout_fraction(
    dropout_mask,
    query_padding_mask=None,
    key_padding_mask=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite window size
):
    """
    dropout_mask: (batch_size, nheads, seqlen_q, seqlen_k), bool. True means keep, False means drop.
    query_padding_mask: (batch_size, seqlen_q)
    key_padding_mask: (batch_size, seqlen_k)
    """
    if causal:
        window_size = (window_size[0], 0)
    batch_size, nheads, seqlen_q, seqlen_k = dropout_mask.shape
    dropped = ~dropout_mask
    valid = torch.ones_like(dropout_mask)
    if query_padding_mask is not None:
        dropped.masked_fill_(rearrange(~query_padding_mask, "b s -> b 1 s 1"), False)
        valid.masked_fill_(rearrange(~query_padding_mask, "b s -> b 1 s 1"), False)
    if key_padding_mask is not None:
        dropped.masked_fill_(rearrange(~key_padding_mask, "b s -> b 1 1 s"), False)
        valid.masked_fill_(rearrange(~key_padding_mask, "b s -> b 1 1 s"), False)
    if window_size[0] >= 0 or window_size[1] >= 0:
        local_mask = construct_local_mask(
            seqlen_q,
            seqlen_k,
            window_size,
            query_padding_mask,
            key_padding_mask,
            dropout_mask.device,
        )
        dropped.masked_fill_(local_mask, False)
        valid.masked_fill_(local_mask, False)
    dropped_total = dropped.sum()
    return dropped.sum() / valid.sum()


@pytest.mark.parametrize(
    "dropout_p,seqlen,d,causal,local,alibi,deterministic,dtype",
    _qkvpacked_cases(),
)
def test_flash_attn_qkvpacked(seqlen, d, dropout_p, causal, local, alibi, deterministic, dtype):
    if seqlen >= 2048 and torch.cuda.get_device_properties("cuda").total_memory <= 16 * 2**30:
        pytest.skip()  # Reference implementation OOM
    device = "cuda"
    # set seed
    torch.random.manual_seed(0)
    batch_size = 4
    nheads = 9
    window_size = (-1, -1) if not local else torch.randint(0, seqlen, (2,))
    qkv = torch.randn(
        batch_size, seqlen, 3, nheads, d, device=device, dtype=dtype, requires_grad=True
    )
    if alibi:
        alibi_slopes = torch.rand(batch_size, nheads, device=device, dtype=torch.float32) * 0.3
        attn_bias = attn_bias_from_alibi_slopes(alibi_slopes, seqlen, seqlen, causal=causal)
    else:
        alibi_slopes, attn_bias = None, None
    out, lse, S_dmask = flash_attn_qkvpacked_func(
        qkv,
        dropout_p,
        causal=causal,
        window_size=window_size,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=True,
    )
    if dropout_p > 0.0:
        S_dmask_converted = convert_flash_attn_S_to_softmax(
            S_dmask,
            seqlen,
            seqlen,
            None,
            None,
            d,
            dropout_p > 0.0,
            causal=causal,
            window_size=window_size,
        )
        dropout_mask = S_dmask_converted >= 0
        attn_unnorm = S_dmask_converted.abs()
        attn = normalize_flash_attn_S(
            attn_unnorm,
            qkv[:, :, 0],
            qkv[:, :, 1],
            qkv[:, :, 2],
            None,
            None,
            attn_bias,
            dropout_p > 0.0,
            causal=causal,
            window_size=window_size,
        )
        dropout_fraction = get_dropout_fraction(
            dropout_mask, None, None, causal=causal, window_size=window_size
        ).item()
        print(f"Actual dropout fraction: {dropout_fraction}")
    else:
        dropout_mask = None

    out_ref, attn_ref = attention_qkvpacked_ref(
        qkv, None, attn_bias, dropout_p, dropout_mask, causal=causal, window_size=window_size
    )
    out_pt, attn_pt = attention_qkvpacked_ref(
        qkv,
        None,
        attn_bias,
        dropout_p,
        dropout_mask,
        causal=causal,
        window_size=window_size,
        upcast=False,
        reorder_ops=True,
    )
    print(f"Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")
    print(f"Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
    print(f"Pytorch mean diff: {(out_pt - out_ref).abs().mean().item()}")
    if dropout_p > 0.0:
        print(f"Attention max diff: {(attn - attn_ref).abs().max().item()}")
        print(f"Attention Pytorch max diff: {(attn_pt - attn_ref).abs().max().item()}")

    g = torch.randn_like(out)
    if (d <= MAX_HEADDIM_SM8x or dropout_p == 0) or (is_sm80 or is_sm90):
        (dqkv,) = torch.autograd.grad(out, qkv, g)
        (dqkv_ref,) = torch.autograd.grad(out_ref, qkv, g)
        (dqkv_pt,) = torch.autograd.grad(out_pt, qkv, g)
        print(f"dQ max diff: {(dqkv[:, :, 0] - dqkv_ref[:, :, 0]).abs().max().item()}")
        print(f"dK max diff: {(dqkv[:, :, 1] - dqkv_ref[:, :, 1]).abs().max().item()}")
        print(f"dV max diff: {(dqkv[:, :, 2] - dqkv_ref[:, :, 2]).abs().max().item()}")
        print(f"dQKV mean diff: {(dqkv - dqkv_ref).abs().mean().item()}")
        print(f"dQ Pytorch max diff: {(dqkv_pt[:, :, 0] - dqkv_ref[:, :, 0]).abs().max().item()}")
        print(f"dK Pytorch max diff: {(dqkv_pt[:, :, 1] - dqkv_ref[:, :, 1]).abs().max().item()}")
        print(f"dV Pytorch max diff: {(dqkv_pt[:, :, 2] - dqkv_ref[:, :, 2]).abs().max().item()}")
        print(f"dQKV Pytorch mean diff: {(dqkv_pt - dqkv_ref).abs().mean().item()}")

    # Check that FlashAttention's numerical error is at most twice the numerical error
    # of a Pytorch implementation.
    assert (out - out_ref).abs().max().item() <= 2 * (out_pt - out_ref).abs().max().item()

    if dropout_p > 0.0:
        assert (attn - attn_ref).abs().max().item() <= 2 * (attn_pt - attn_ref).abs().max().item()
        # With alibi, many of the prob values are 0.0 & -0.0 so dropout_fraction isn't accurate
        if not alibi:
            assert abs(dropout_fraction - dropout_p) <= (0.01 if not local else 0.025)

    if (d <= MAX_HEADDIM_SM8x or dropout_p == 0) or (is_sm80 or is_sm90):
        assert (dqkv - dqkv_ref).abs().max().item() <= 2 * (dqkv_pt - dqkv_ref).abs().max().item()


@pytest.mark.parametrize(
    "softcap,dropout_p,seqlen_q,seqlen_k,d,causal,local,alibi,deterministic,mha_type,dtype,kvpacked",
    _output_cases(),
)
def test_flash_attn_output(
    seqlen_q, seqlen_k, d, dropout_p, causal, local, alibi, deterministic, mha_type, dtype, kvpacked, softcap
):
    if (
        max(seqlen_q, seqlen_k) >= 2048
        and torch.cuda.get_device_properties("cuda").total_memory <= 16 * 2**30
    ):
        pytest.skip()  # Reference implementation OOM
    if softcap > 0.0 and dropout_p > 0.0:
        pytest.skip("Softcap and dropout not supported together")
    device = "cuda"
    # set seed
    torch.random.manual_seed(0)
    batch_size = 4
    nheads = 6 if softcap == 0.0 else 4  # softcap reference impl takes more memory
    nheads_k = nheads if mha_type == "mha" else (1 if mha_type == "mqa" else 2)
    assert nheads % nheads_k == 0
    window_size = (-1, -1) if not local else torch.randint(0, seqlen_k, (2,))
    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype, requires_grad=True)
    if softcap > 0:
        # Ensure the values of qk are at least within softcap range.
        q = q * softcap
    if kvpacked:
        kv = torch.randn(
            batch_size, seqlen_k, 2, nheads_k, d, device=device, dtype=dtype, requires_grad=True
        )
    else:
        k = torch.randn(
            batch_size, seqlen_k, nheads_k, d, device=device, dtype=dtype, requires_grad=True
        )
        v = torch.randn(
            batch_size, seqlen_k, nheads_k, d, device=device, dtype=dtype, requires_grad=True
        )
    if alibi:
        alibi_slopes = torch.rand(batch_size, nheads, device=device, dtype=torch.float32) * 0.3
        attn_bias = attn_bias_from_alibi_slopes(alibi_slopes, seqlen_q, seqlen_k, causal=causal)
    else:
        alibi_slopes, attn_bias = None, None

    if kvpacked:
        out, lse, S_dmask = flash_attn_kvpacked_func(
            q,
            kv,
            dropout_p,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            deterministic=deterministic,
            return_attn_probs=True,
        )
    else:
        out, lse, S_dmask = flash_attn_func(
            q,
            k,
            v,
            dropout_p,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            deterministic=deterministic,
            return_attn_probs=True,
        )
    if dropout_p > 0.0:
        S_dmask_converted = convert_flash_attn_S_to_softmax(
            S_dmask,
            seqlen_q,
            seqlen_k,
            None,
            None,
            d,
            dropout_p > 0.0,
            causal=causal,
            window_size=window_size,
        )
        dropout_mask = S_dmask_converted >= 0
        attn_unnorm = S_dmask_converted.abs()
        if kvpacked:
            kv_rep = repeat(kv, "b s two h d -> b s two (h g) d", g=nheads // nheads_k)
            k_rep, v_rep = kv_rep.unbind(dim=2)
        else:
            k_rep = repeat(k, "b s h d -> b s (h g) d", g=nheads // nheads_k)
            v_rep = repeat(v, "b s h d -> b s (h g) d", g=nheads // nheads_k)
        attn = normalize_flash_attn_S(
            attn_unnorm,
            q,
            k_rep,
            v_rep,
            None,
            None,
            attn_bias,
            dropout_p > 0.0,
            causal=causal,
            window_size=window_size,
        )
        dropout_fraction = get_dropout_fraction(
            dropout_mask, None, None, causal=causal, window_size=window_size
        ).item()
        print(f"Actual dropout fraction: {dropout_fraction}")
    else:
        dropout_mask = None

    if kvpacked:
        out_ref, attn_ref = attention_kvpacked_ref(
            q,
            kv,
            None,
            None,
            attn_bias,
            dropout_p,
            dropout_mask,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
        )
        out_pt, attn_pt = attention_kvpacked_ref(
            q,
            kv,
            None,
            None,
            attn_bias,
            dropout_p,
            dropout_mask,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            upcast=False,
            reorder_ops=True,
        )
    else:
        out_ref, attn_ref = attention_ref(
            q,
            k,
            v,
            None,
            None,
            attn_bias,
            dropout_p,
            dropout_mask,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
        )
        out_pt, attn_pt = attention_ref(
            q,
            k,
            v,
            None,
            None,
            attn_bias,
            dropout_p,
            dropout_mask,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            upcast=False,
            reorder_ops=True,
        )

    print(f"Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")
    print(f"Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
    print(f"Pytorch mean diff: {(out_pt - out_ref).abs().mean().item()}")
    if dropout_p > 0.0:
        print(f"Attention max diff: {(attn - attn_ref).abs().max().item()}")
        print(f"Attention Pytorch max diff: {(attn_pt - attn_ref).abs().max().item()}")

    g = torch.randn_like(out)
    do_o = (g.float() * out.float()).sum(-1)
    if (d <= MAX_HEADDIM_SM8x or dropout_p == 0) or (is_sm80 or is_sm90):
        if kvpacked:
            (
                dq,
                dkv,
            ) = torch.autograd.grad(out, (q, kv), g)
            dk, dv = dkv.unbind(2)
            (
                dq_ref,
                dkv_ref,
            ) = torch.autograd.grad(out_ref, (q, kv), g)
            dk_ref, dv_ref = dkv_ref.unbind(2)
            (
                dq_pt,
                dkv_pt,
            ) = torch.autograd.grad(out_pt, (q, kv), g)
            dk_pt, dv_pt = dkv_pt.unbind(2)
        else:
            (
                dq,
                dk,
                dv,
            ) = torch.autograd.grad(out, (q, k, v), g)
            (
                dq_ref,
                dk_ref,
                dv_ref,
            ) = torch.autograd.grad(out_ref, (q, k, v), g)
            (
                dq_pt,
                dk_pt,
                dv_pt,
            ) = torch.autograd.grad(out_pt, (q, k, v), g)
        print(f"dQ max diff: {(dq - dq_ref).abs().max().item()}")
        print(f"dK max diff: {(dk - dk_ref).abs().max().item()}")
        print(f"dV max diff: {(dv - dv_ref).abs().max().item()}")
        print(f"dQ mean diff: {(dq - dq_ref).abs().mean().item()}")
        print(f"dK mean diff: {(dk - dk_ref).abs().mean().item()}")
        print(f"dV mean diff: {(dv - dv_ref).abs().mean().item()}")
        print(f"dQ Pytorch max diff: {(dq_pt - dq_ref).abs().max().item()}")
        print(f"dK Pytorch max diff: {(dk_pt - dk_ref).abs().max().item()}")
        print(f"dV Pytorch max diff: {(dv_pt - dv_ref).abs().max().item()}")
        print(f"dQ Pytorch mean diff: {(dq_pt - dq_ref).abs().mean().item()}")
        print(f"dK Pytorch mean diff: {(dk_pt - dk_ref).abs().mean().item()}")
        print(f"dV Pytorch mean diff: {(dv_pt - dv_ref).abs().mean().item()}")

    # Check that FlashAttention's numerical error is at most twice the numerical error
    # of a Pytorch implementation.
    assert (out - out_ref).abs().max().item() <= 2 * (out_pt - out_ref).abs().max().item()

    if dropout_p > 0.0:
        assert (attn - attn_ref).abs().max().item() <= 2 * (attn_pt - attn_ref).abs().max().item()
        # With alibi, many of the prob values are 0.0 & -0.0 so dropout_fraction isn't accurate
        if not alibi:
            assert abs(dropout_fraction - dropout_p) <= (0.01 if not local else 0.025)

    if (d <= MAX_HEADDIM_SM8x or dropout_p == 0) or (is_sm80 or is_sm90):
        assert (dq - dq_ref).abs().max().item() <= 3 * (dq_pt - dq_ref).abs().max().item()
        assert (dk - dk_ref).abs().max().item() <= 3 * (dk_pt - dk_ref).abs().max().item()
        assert (dv - dv_ref).abs().max().item() <= 3 * (dv_pt - dv_ref).abs().max().item()


@pytest.mark.parametrize(
    "seqlen_q,seqlen_k,swap_sq_sk,d,local,dtype",
    _causal_cases(),
)
def test_flash_attn_causal(seqlen_q, seqlen_k, swap_sq_sk, d, local, dtype):
    if (
        max(seqlen_q, seqlen_k) >= 2048
        and torch.cuda.get_device_properties("cuda").total_memory <= 16 * 2**30
    ):
        pytest.skip()  # Reference implementation OOM
    if swap_sq_sk:
        seqlen_q, seqlen_k = seqlen_k, seqlen_q
    device = "cuda"
    causal = True
    # set seed
    torch.random.manual_seed(0)
    batch_size = 8
    nheads = 9
    window_size = (-1, -1) if not local else torch.randint(0, seqlen_k, (2,))
    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype, requires_grad=True)
    out = flash_attn_func(q, k, v, 0.0, causal=causal, window_size=window_size)
    out_ref, attn_ref = attention_ref(
        q, k, v, None, None, None, 0.0, None, causal=causal, window_size=window_size
    )
    out_pt, attn_pt = attention_ref(
        q,
        k,
        v,
        None,
        None,
        None,
        0.0,
        None,
        causal=causal,
        window_size=window_size,
        upcast=False,
        reorder_ops=True,
    )

    print(f"Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")
    print(f"Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
    print(f"Pytorch mean diff: {(out_pt - out_ref).abs().mean().item()}")

    g = torch.randn_like(out)
    do_o = (g.float() * out.float()).sum(-1)
    (
        dq,
        dk,
        dv,
    ) = torch.autograd.grad(out, (q, k, v), g)
    (
        dq_ref,
        dk_ref,
        dv_ref,
    ) = torch.autograd.grad(out_ref, (q, k, v), g)
    (
        dq_pt,
        dk_pt,
        dv_pt,
    ) = torch.autograd.grad(out_pt, (q, k, v), g)
    print(f"dQ max diff: {(dq - dq_ref).abs().max().item()}")
    print(f"dK max diff: {(dk - dk_ref).abs().max().item()}")
    print(f"dV max diff: {(dv - dv_ref).abs().max().item()}")
    print(f"dQ mean diff: {(dq - dq_ref).abs().mean().item()}")
    print(f"dK mean diff: {(dk - dk_ref).abs().mean().item()}")
    print(f"dV mean diff: {(dv - dv_ref).abs().mean().item()}")
    print(f"dQ Pytorch max diff: {(dq_pt - dq_ref).abs().max().item()}")
    print(f"dK Pytorch max diff: {(dk_pt - dk_ref).abs().max().item()}")
    print(f"dV Pytorch max diff: {(dv_pt - dv_ref).abs().max().item()}")
    print(f"dQ Pytorch mean diff: {(dq_pt - dq_ref).abs().mean().item()}")
    print(f"dK Pytorch mean diff: {(dk_pt - dk_ref).abs().mean().item()}")
    print(f"dV Pytorch mean diff: {(dv_pt - dv_ref).abs().mean().item()}")

    # Check that FlashAttention's numerical error is at most twice the numerical error
    # of a Pytorch implementation.
    assert (out - out_ref).abs().max().item() <= 2 * (out_pt - out_ref).abs().max().item() + 1e-5

    assert (dq - dq_ref).abs().max().item() <= 2 * (dq_pt - dq_ref).abs().max().item() + 1e-5
    assert (dk - dk_ref).abs().max().item() <= 2 * (dk_pt - dk_ref).abs().max().item() + 1e-5
    assert (dv - dv_ref).abs().max().item() <= 2 * (dv_pt - dv_ref).abs().max().item() + 1e-5


@pytest.mark.parametrize(
    "seqlen_q,seqlen_k,swap_sq_sk,d,causal,local,alibi,deterministic,dtype",
    _splitkv_cases(),
)
def test_flash_attn_splitkv(
    seqlen_q, seqlen_k, swap_sq_sk, d, causal, local, alibi, deterministic, dtype
):
    if swap_sq_sk:
        seqlen_q, seqlen_k = seqlen_k, seqlen_q
    device = "cuda"
    # set seed
    torch.random.manual_seed(0)
    batch_size = 1
    nheads = 12
    window_size = (-1, -1) if not local else torch.randint(0, seqlen_k, (2,))
    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype, requires_grad=True)
    if alibi:
        alibi_slopes = torch.rand(batch_size, nheads, device=device, dtype=torch.float32) * 0.3
        attn_bias = attn_bias_from_alibi_slopes(alibi_slopes, seqlen_q, seqlen_k, causal=causal)
    else:
        alibi_slopes, attn_bias = None, None
    out, lse, _ = flash_attn_func(
        q,
        k,
        v,
        0.0,
        causal=causal,
        window_size=window_size,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=True,
    )
    out_ref, attn_ref = attention_ref(
        q, k, v, None, None, attn_bias, 0.0, None, causal=causal, window_size=window_size
    )
    out_pt, attn_pt = attention_ref(
        q,
        k,
        v,
        None,
        None,
        attn_bias,
        0.0,
        None,
        causal=causal,
        window_size=window_size,
        upcast=False,
        reorder_ops=True,
    )

    print(f"Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")
    print(f"Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
    print(f"Pytorch mean diff: {(out_pt - out_ref).abs().mean().item()}")

    g = torch.randn_like(out)
    do_o = (g.float() * out.float()).sum(-1)
    (
        dq,
        dk,
        dv,
    ) = torch.autograd.grad(out, (q, k, v), g)
    (
        dq_ref,
        dk_ref,
        dv_ref,
    ) = torch.autograd.grad(out_ref, (q, k, v), g)
    (
        dq_pt,
        dk_pt,
        dv_pt,
    ) = torch.autograd.grad(out_pt, (q, k, v), g)
    print(f"dQ max diff: {(dq - dq_ref).abs().max().item()}")
    print(f"dK max diff: {(dk - dk_ref).abs().max().item()}")
    print(f"dV max diff: {(dv - dv_ref).abs().max().item()}")
    print(f"dQ mean diff: {(dq - dq_ref).abs().mean().item()}")
    print(f"dK mean diff: {(dk - dk_ref).abs().mean().item()}")
    print(f"dV mean diff: {(dv - dv_ref).abs().mean().item()}")
    print(f"dQ Pytorch max diff: {(dq_pt - dq_ref).abs().max().item()}")
    print(f"dK Pytorch max diff: {(dk_pt - dk_ref).abs().max().item()}")
    print(f"dV Pytorch max diff: {(dv_pt - dv_ref).abs().max().item()}")
    print(f"dQ Pytorch mean diff: {(dq_pt - dq_ref).abs().mean().item()}")
    print(f"dK Pytorch mean diff: {(dk_pt - dk_ref).abs().mean().item()}")
    print(f"dV Pytorch mean diff: {(dv_pt - dv_ref).abs().mean().item()}")

    # Check that FlashAttention's numerical error is at most twice the numerical error
    # of a Pytorch implementation.
    assert (out - out_ref).abs().max().item() <= 2 * (out_pt - out_ref).abs().max().item() + 1e-5

    mult = 2 if not alibi else 8
    assert (dq - dq_ref).abs().max().item() <= mult * (dq_pt - dq_ref).abs().max().item() + 2e-4
    assert (dk - dk_ref).abs().max().item() <= mult * (dk_pt - dk_ref).abs().max().item() + 2e-4
    assert (dv - dv_ref).abs().max().item() <= mult * (dv_pt - dv_ref).abs().max().item() + 2e-4


@pytest.mark.parametrize(
    "dropout_p,seqlen_q,seqlen_k,d,causal,dtype",
    _race_condition_cases(),
)
def test_flash_attn_race_condition(seqlen_q, seqlen_k, d, dropout_p, causal, dtype):
    device = "cuda"
    # set seed
    torch.random.manual_seed(0)
    batch_size = 60  # Sometimes we need large batch size for the race conditions to trigger
    nheads = 4
    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype, requires_grad=True)
    torch.random.manual_seed(42)
    out0, lse0, _ = flash_attn_func(q, k, v, dropout_p, causal=causal, return_attn_probs=True)
    g = torch.randn_like(out0)
    if (d <= MAX_HEADDIM_SM8x or dropout_p == 0) or (is_sm80 or is_sm90):
        (
            dq0,
            dk0,
            dv0,
        ) = torch.autograd.grad(out0, (q, k, v), g)
        # Numerical error if we just do any arithmetic on dq
        dq_atol = 2 * ((dq0 + 0.3 - 0.3) - dq0).abs().max().item()

    for i in range(250):
        torch.random.manual_seed(42)
        out, lse, _ = flash_attn_func(q, k, v, dropout_p, causal=causal, return_attn_probs=True)
        assert torch.equal(out, out0)
        assert torch.equal(lse, lse0)

        if (d <= MAX_HEADDIM_SM8x or dropout_p == 0) or (is_sm80 or is_sm90):
            (
                dq,
                dk,
                dv,
            ) = torch.autograd.grad(out, (q, k, v), g)
            dq_equal = torch.allclose(dq, dq0, atol=dq_atol)
            if not dq_equal:
                print(f"Iter {i}, {dq_atol = }, dQ max diff: {(dq - dq0).abs().max().item()}")
            assert torch.equal(dv, dv0)
            assert torch.equal(dk, dk0)
            assert dq_equal


@pytest.mark.parametrize(
    "seqlen,d,causal,dtype",
    _bwd_overflow_cases(),
)
def test_flash_attn_bwd_overflow(seqlen, d, causal, dtype):
    """We previously had a bug where not masking elements beyond seqlen_k caused NaN in dQ,
    in the case where seqlen % 128 != 0.
    """
    device = "cuda"
    # set seed
    torch.random.manual_seed(0)
    batch_size = 2
    nheads = 5
    q = torch.randn([batch_size, seqlen, nheads, d], dtype=dtype, device="cuda") * 5
    k, v = [
        torch.randn([batch_size, seqlen, nheads, d], dtype=dtype, device="cuda") * 3
        for _ in range(2)
    ]
    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)
    out = flash_attn_func(q, k, v, causal=causal)
    g = torch.randn_like(out)
    out.backward(g)
    q_pt = q.detach().clone().requires_grad_(True)
    k_pt = k.detach().clone().requires_grad_(True)
    v_pt = v.detach().clone().requires_grad_(True)
    out_pt, _ = attention_ref(q_pt, k_pt, v_pt, causal=causal, upcast=False, reorder_ops=True)
    out_pt.backward(g)
    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)
    out_ref, attn_ref = attention_ref(q_ref, k_ref, v_ref, causal=causal)
    out_ref.backward(g)
    print(f"dQ max diff: {(q.grad - q_ref.grad).abs().max().item()}")
    print(f"dK max diff: {(k.grad - k_ref.grad).abs().max().item()}")
    print(f"dV max diff: {(v.grad - v_ref.grad).abs().max().item()}")
    print(f"dQ Pytorch max diff: {(q_pt.grad - q_ref.grad).abs().max().item()}")
    print(f"dK Pytorch max diff: {(k_pt.grad - k_ref.grad).abs().max().item()}")
    print(f"dV Pytorch max diff: {(v_pt.grad - v_ref.grad).abs().max().item()}")
    assert (out - out_ref).abs().max().item() <= 2 * (out_pt - out_ref).abs().max().item()
    assert (q.grad - q_ref.grad).abs().max().item() <= 5 * (
        q_pt.grad - q_ref.grad
    ).abs().max().item() + 1e-3
    assert (k.grad - k_ref.grad).abs().max().item() <= 5 * (
        k_pt.grad - k_ref.grad
    ).abs().max().item() + 1e-3
    assert (v.grad - v_ref.grad).abs().max().item() <= 5 * (
        v_pt.grad - v_ref.grad
    ).abs().max().item() + 1e-3


@pytest.mark.parametrize(
    "seqlen,d,causal,dtype",
    _bwd_transpose_cases(),
)
def test_flash_attn_bwd_transpose(seqlen, d, causal, dtype):
    """We previously had a bug where we were using the wrong strides of dout, which shows up
    when dout is not contiguous.
    """
    device = "cuda"
    # set seed
    torch.random.manual_seed(0)
    batch_size = 5
    nheads = 2
    q, k, v = [
        torch.randn([batch_size, seqlen, nheads, d], dtype=dtype, device="cuda", requires_grad=True)
        for _ in range(3)
    ]
    out = rearrange(flash_attn_func(q, k, v, causal=causal), "b s ... -> s b ...")
    # So g is not contiguous
    g = torch.randn(seqlen, 2 * batch_size, nheads, d, dtype=dtype, device="cuda")[:, ::2]
    out.backward(g)
    q_pt = q.detach().clone().requires_grad_(True)
    k_pt = k.detach().clone().requires_grad_(True)
    v_pt = v.detach().clone().requires_grad_(True)
    out_pt, attn_pt = attention_ref(q_pt, k_pt, v_pt, causal=causal, upcast=False, reorder_ops=True)
    out_pt = rearrange(out_pt, "b s ... -> s b ...")
    out_pt.backward(g)
    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)
    out_ref, attn_ref = attention_ref(q_ref, k_ref, v_ref, causal=causal)
    out_ref = rearrange(out_ref, "b s ... -> s b ...")
    out_ref.backward(g)
    print(f"dQ max diff: {(q.grad - q_ref.grad).abs().max().item()}")
    print(f"dK max diff: {(k.grad - k_ref.grad).abs().max().item()}")
    print(f"dV max diff: {(v.grad - v_ref.grad).abs().max().item()}")
    print(f"dQ Pytorch max diff: {(q_pt.grad - q_ref.grad).abs().max().item()}")
    print(f"dK Pytorch max diff: {(k_pt.grad - k_ref.grad).abs().max().item()}")
    print(f"dV Pytorch max diff: {(v_pt.grad - v_ref.grad).abs().max().item()}")
    assert (out - out_ref).abs().max().item() <= 2 * (out_pt - out_ref).abs().max().item()
    assert (q.grad - q_ref.grad).abs().max().item() <= 2 * (
        q_pt.grad - q_ref.grad
    ).abs().max().item()
    assert (k.grad - k_ref.grad).abs().max().item() <= 2 * (
        k_pt.grad - k_ref.grad
    ).abs().max().item()
    assert (v.grad - v_ref.grad).abs().max().item() <= 2 * (
        v_pt.grad - v_ref.grad
    ).abs().max().item()


@pytest.mark.parametrize(
    "d,causal,dtype",
    _bwd_varlen_overflow_cases(),
)
def test_flash_attn_bwd_varlen_overflow(d, causal, dtype):
    """We previously had a bug where not masking elements beyond seqlen_k caused NaN in dQ,
    in the case where seqlen % 128 != 0 or varlen.
    """
    device = "cuda"
    # set seed
    torch.random.manual_seed(0)
    nheads = 5
    q_cuseqlen = torch.tensor([0, 76, 110, 256], device=device, dtype=torch.int32)
    k_cuseqlen = torch.tensor([0, 1, 2, 3], device=device, dtype=torch.int32)
    Mq = 256
    Mk = 3

    q = torch.randn([Mq, nheads, d], dtype=dtype, device=device) * 3
    k, v = [torch.randn([Mk, nheads, d], dtype=dtype, device=device) * 3 for _ in range(2)]
    q.requires_grad_(True)
    k.requires_grad_(True)
    v.requires_grad_(True)

    out = flash_attn_varlen_func(q, k, v, q_cuseqlen, k_cuseqlen, Mq, Mk, causal=causal)
    g = torch.randn_like(out)
    out.backward(g)

    assert not q.grad.isnan().any()
    assert not k.grad.isnan().any()
    assert not v.grad.isnan().any()


@pytest.mark.parametrize(
    "seqlen_q,seqlen_k,swap_sq_sk,d,causal,local,dtype",
    _deterministic_cases(),
)
def test_flash_attn_deterministic(seqlen_q, seqlen_k, swap_sq_sk, d, causal, local, dtype):
    if (
        max(seqlen_q, seqlen_k) >= 2048
        and torch.cuda.get_device_properties("cuda").total_memory <= 16 * 2**30
    ):
        pytest.skip()  # Reference implementation OOM
    if swap_sq_sk:
        seqlen_q, seqlen_k = seqlen_k, seqlen_q
    device = "cuda"
    # set seed
    torch.random.manual_seed(0)
    batch_size = 4
    nheads = 9
    window_size = (-1, -1) if not local else torch.randint(0, seqlen_k, (2,))
    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype, requires_grad=True)
    out = flash_attn_func(q, k, v, 0.0, causal=causal, window_size=window_size, deterministic=True)

    g = torch.randn_like(out)
    dq0, dk0, dv0 = torch.autograd.grad(out, (q, k, v), g, retain_graph=True)
    for _ in range(50):
        dq, dk, dv = torch.autograd.grad(out, (q, k, v), g, retain_graph=True)
        assert torch.equal(dv, dv0)
        assert torch.equal(dk, dk0)
        assert torch.equal(dq, dq0)


@pytest.mark.parametrize(
    "mode",
    _cuda_graph_replay_cases(),
)
def test_flash_attn_cuda_graph_replay(mode):
    """Capture one call of each entry point in a CUDA graph and replay it with new inputs.

    A captured call may not synchronize with the host (.item(), .tolist()), must launch on
    the capturing stream, and must read every per-sequence length from device memory, so a
    replay must match eager execution on the same inputs. The paged KV cache is covered by
    test_flash_attn_kvcache_paged_cuda_graph; this covers dense and varlen forward+backward
    and the non-paged cache with rotary, cache_batch_idx and appended keys.
    """
    torch.manual_seed(0)
    device, dtype = "cuda", torch.float16
    batch_size, nheads, nheads_k, d = 2, 4, 1, 64
    replays = []  # (set_inputs, active_rows) per replay

    def randomize(*tensors):
        with torch.no_grad():
            for t in tensors:
                t.normal_()

    if mode == "dense":
        q = torch.randn(batch_size, 256, nheads, d, device=device, dtype=dtype, requires_grad=True)
        k = torch.randn(batch_size, 384, nheads_k, d, device=device, dtype=dtype, requires_grad=True)
        v = torch.randn_like(k, requires_grad=True)
        dout = torch.randn_like(q)

        def run():
            out = flash_attn_func(q, k, v, causal=True, deterministic=True)
            return (out.detach(), *torch.autograd.grad(out, (q, k, v), dout))

        replays = [(lambda: randomize(q, k, v, dout), None)] * 2
    elif mode == "varlen":
        capacity = 640
        q = torch.randn(capacity, nheads, d, device=device, dtype=dtype, requires_grad=True)
        k = torch.randn(capacity, nheads_k, d, device=device, dtype=dtype, requires_grad=True)
        v = torch.randn_like(k, requires_grad=True)
        dout = torch.randn_like(q)
        # Static cu_seqlens buffer; only its device values change between replays.
        cu_seqlens = torch.tensor([0, 256, 384, 640], device=device, dtype=torch.int32)

        def run():
            out = flash_attn_varlen_func(
                q, k, v, cu_seqlens, cu_seqlens, capacity, capacity, causal=True, deterministic=True
            )
            return (out.detach(), *torch.autograd.grad(out, (q, k, v), dout))

        def set_lengths(lengths):
            cu_seqlens.copy_(torch.tensor([0, *itertools.accumulate(lengths)], device=device))
            randomize(q, k, v, dout)

        # Ragged tiles, an empty middle slot, and a single short sequence.
        for lengths in ([256, 128, 256], [129, 0, 257], [64, 0, 0]):
            replays.append((lambda lengths=lengths: set_lengths(lengths), sum(lengths)))
    else:
        capacity = 512
        q = torch.randn(batch_size, 1, nheads, d, device=device, dtype=dtype)
        k_cache = torch.randn(batch_size, capacity, nheads_k, d, device=device, dtype=dtype)
        v_cache = torch.randn_like(k_cache)
        k_new = torch.randn(batch_size, 1, nheads_k, d, device=device, dtype=dtype)
        v_new = torch.randn_like(k_new)
        angle = torch.rand(capacity, d // 2, device=device) * 2 * math.pi
        rotary_cos, rotary_sin = angle.cos().to(dtype), angle.sin().to(dtype)
        cache_batch_idx = torch.tensor([1, 0], device=device, dtype=torch.int32)
        cache_seqlens = torch.tensor([127, 256], device=device, dtype=torch.int32)

        def run():
            return flash_attn_with_kvcache(
                q, k_cache, v_cache, k=k_new, v=v_new, rotary_cos=rotary_cos, rotary_sin=rotary_sin,
                cache_seqlens=cache_seqlens, cache_batch_idx=cache_batch_idx, causal=True,
            )

        def set_lengths(lengths):
            cache_seqlens.copy_(torch.tensor(lengths, device=device, dtype=torch.int32))
            randomize(q, k_new, v_new)

        # Cross a tile boundary and append into the last slot of the cache.
        for lengths in ([127, 256], [capacity - 1, 300]):
            replays.append((lambda lengths=lengths: set_lengths(lengths), None))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static = run()
    if not isinstance(static, tuple):
        static = (static,)

    for set_inputs, active_rows in replays:
        set_inputs()
        graph.replay()
        expected = run()  # eager on the same inputs (re-appends the same keys to the same slots)
        if not isinstance(expected, tuple):
            expected = (expected,)
        for got, want in zip(static, expected):
            # Packed rows beyond cu_seqlens[-1] belong to no sequence and are undefined.
            got, want = got[:active_rows], want[:active_rows]
            torch.testing.assert_close(got, want, atol=1e-3, rtol=1e-3)
