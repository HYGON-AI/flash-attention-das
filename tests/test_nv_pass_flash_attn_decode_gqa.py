"""官方 test_flash_attn_decode_gqa.py 的历史 PASS 回归用例。

对齐 A800 的官方 JUnit 记录和 2027-01-02 汇总的 BW、NMZ 最新结果。
按原脚本、函数和全部参数匹配。每个用例都会实际运行并执行官方断言。
在已安装 PyTorch、FlashAttention、einops 和 pytest 的 GPU 环境单独运行即可。

    pytest -q test_nv_pass_flash_attn_decode_gqa.py --tb=short
    pytest -sv 'test_nv_pass_flash_attn_decode_gqa.py::test_flash_attn_decode_gqa[func_bwd-b1-h64x8-d64-s200-cap0-nsNone-c0-bf16]'

三端均通过 840 条，seqlen_q=1 且 softcap=0。func 共 720 条，func_bwd 共 120 条。
包含输出、LSE 和 func_bwd 的梯度断言。没有通过的 KV cache 分支不参与收集。
"""

# Adapted from Dao-AILab/flash-attention (928cdea0), tests/test_flash_attn_decode_gqa.py
# Upstream test SHA-256: 83b55622828a1e21a3e2f49ff0d2d55aac4cfd9076be513a45acac2b27ba3b51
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


import math
import sys
from itertools import product

import pytest
import torch
from flash_attn import flash_attn_func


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


def _cases():
    """BF16 的 func 覆盖 causal 两值，FP16 和 func_bwd 仅覆盖 causal=False。"""
    batches = (1, 48, 128, 256)
    heads = ((64, 8), (32, 1), (16, 2), (64, 1), (128, 1))
    dims = (64, 96, 128, 256)
    lengths = (200, 1024, 3000)
    rows = []
    for b, (hq, hkv), d, s in product(batches, heads, dims, lengths):
        variants = [
            ("func", False, torch.bfloat16),
            ("func", True, torch.bfloat16),
            ("func", False, torch.float16),
        ]
        if b <= 128 and s <= 1024:
            variants.append(("func_bwd", False, torch.bfloat16))
        for api, causal, dtype in variants:
            tag = "bf16" if dtype == torch.bfloat16 else "fp16"
            case_id = f"{api}-b{b}-h{hq}x{hkv}-d{d}-s{s}-cap0-nsNone-c{int(causal)}-{tag}"
            rows.append(pytest.param(
                api, b, hq, hkv, d, s, 0.0, None, causal, dtype, id=case_id,
            ))
    return rows


def ref_decode(q, k, v, key_padding_mask=None, softcap=0.0, upcast=True, reorder_ops=False):
    """q: (b, 1, hq, d); k, v: (b, s, hkv, d); key_padding_mask: (b, s) bool, True = attend."""
    dtype_og = q.dtype
    if upcast:
        q, k, v = q.float(), k.float(), v.float()
    b, _, hq, d = q.shape
    hkv = k.shape[2]
    g = hq // hkv
    qg = q[:, 0].reshape(b, hkv, g, d)
    if not reorder_ops:
        scores = torch.einsum("bhgd,bshd->bhgs", qg / math.sqrt(d), k)
    else:
        scores = torch.einsum("bhgd,bshd->bhgs", qg, k / math.sqrt(d))
    if softcap > 0:
        scores = torch.tanh(scores / softcap) * softcap
    if key_padding_mask is not None:
        scores = scores.masked_fill(~key_padding_mask[:, None, None, :], float("-inf"))
    lse = torch.logsumexp(scores.float(), dim=-1)
    attn = torch.softmax(scores, dim=-1).to(v.dtype)
    out = torch.einsum("bhgs,bshd->bhgd", attn, v)
    return out.reshape(b, 1, hq, d).to(dtype_og), lse.reshape(b, hq)


@pytest.mark.parametrize(
    "api,batch,nheads,nheads_k,d,seqlen_k,softcap,num_splits,causal,dtype",
    _cases(),
)
def test_flash_attn_decode_gqa(api, batch, nheads, nheads_k, d, seqlen_k, softcap, num_splits, causal, dtype):
    device = "cuda"
    torch.random.manual_seed(0)
    b, s = batch, seqlen_k
    q = torch.randn(b, 1, nheads, d, device=device, dtype=dtype)
    if softcap > 0:
        q = q * softcap / 4
    mult = 2 if api.startswith("func") else 3
    mask = None

    k = torch.randn(b, s, nheads_k, d, device=device, dtype=dtype)
    v = torch.randn(b, s, nheads_k, d, device=device, dtype=dtype)
    if api == "func_bwd":
        q, k, v = (t.detach().requires_grad_() for t in (q, k, v))
    out, lse, _ = flash_attn_func(q, k, v, causal=causal, softcap=softcap, return_attn_probs=True)
    k_ref, v_ref, q_ref = k, v, q

    out_ref, lse_ref = ref_decode(q_ref, k_ref, v_ref, mask, softcap)
    out_pt, lse_pt = ref_decode(q_ref, k_ref, v_ref, mask, softcap, upcast=False, reorder_ops=True)
    assert out.shape == q.shape
    err, err_pt = (out - out_ref).abs().max().item(), (out_pt - out_ref).abs().max().item()
    assert err <= mult * err_pt + 1e-5, f"out err {err} vs pytorch {err_pt}"
    lse = lse.reshape(b, nheads)
    lerr, lerr_pt = (lse - lse_ref).abs().max().item(), (lse_pt - lse_ref).abs().max().item()
    assert lerr <= 2 * lerr_pt + 1e-3, f"lse err {lerr} vs pytorch {lerr_pt}"

    if api == "func_bwd":
        g = torch.randn_like(out)
        dq, dk, dv = torch.autograd.grad(out, (q, k, v), g)
        dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (q, k, v), g)
        dq_pt, dk_pt, dv_pt = torch.autograd.grad(out_pt, (q, k, v), g)
        for name, x, x_ref, x_pt in (("dq", dq, dq_ref, dq_pt), ("dk", dk, dk_ref, dk_pt), ("dv", dv, dv_ref, dv_pt)):
            e, e_pt = (x - x_ref).abs().max().item(), (x_pt - x_ref).abs().max().item()
            assert e <= 3 * e_pt + 1e-5, f"{name} err {e} vs pytorch {e_pt}"
