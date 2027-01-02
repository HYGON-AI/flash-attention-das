"""Run pytest -vs tests/test_fa_numerical_stability.py on a visible HCU.

Set FA_STABILITY_REPEATS=20 for a longer run. Run -k extreme_varlen in a
fresh pytest process for an isolated first call. All inputs use dropout=0.
"""
import math
import os
from importlib.metadata import version

import pytest
import torch


@pytest.fixture(scope="module")
def fa():
    import flash_attn
    import flash_attn_2_cuda

    assert torch.cuda.is_available(), "A visible accelerator is required"
    print("FA", version("flash-attn"), flash_attn.__file__, flash_attn_2_cuda.__file__)
    print("torch", torch.__version__, torch.cuda.get_device_properties(0))
    return flash_attn


@pytest.fixture(scope="module")
def repeats():
    count = int(os.getenv("FA_STABILITY_REPEATS", "3"))
    assert count >= 1, "FA_STABILITY_REPEATS must be positive"
    return count


def cpu_inputs(shape, dtype, seed=19418):
    generator = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(shape, generator=generator).to(dtype) for _ in range(4))


def perturb(fa, mode):
    if mode == "repeat":
        return
    if mode == "nonzero":
        mask = torch.ones(1 << 20, dtype=torch.bool, device="cuda")
        indices = mask.nonzero()
    elif mode == "reuse":
        # Fill released blocks with nonfinite data to expose stale scratch reads.
        buffers = [torch.full((size,), torch.nan, device="cuda")
                   for size in (32768, 262144, 1048576, 2097152)]
    elif mode == "gemm":
        matrix = torch.ones((513, 257), device="cuda", dtype=torch.float16)
        product = matrix @ matrix.T
        assert product[0, 0].item() == 257
    elif mode == "alternate":
        for length, dim, dtype in [(1025, 128, torch.float16), (33, 64, torch.bfloat16)]:
            x = torch.ones((1, length, 2, dim), device="cuda", dtype=dtype)
            out = fa.flash_attn_func(x, x, x, causal=True)
            torch.testing.assert_close(out, x, rtol=0, atol=0.01)
    else:
        raise ValueError(mode)
    torch.cuda.synchronize()


def check(actual, expected, label, *, atol, rtol, relative=None):
    assert actual.shape == expected.shape, label
    assert torch.isfinite(actual).all(), f"{label}: NaN/Inf in result"
    assert torch.isfinite(expected).all(), f"{label}: nonfinite reference"
    actual, expected = actual.float(), expected.float()
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol,
                               msg=lambda reason: f"{label}: {reason}")
    if relative is not None:
        norm = expected.norm().item()
        if norm > 1e-6:
            error = (actual - expected).norm().item() / norm
            assert error <= relative, f"{label}: relative L2={error:.6g} > {relative}"


def peak_probe(fa, length, dim, key, position, varlen, label, *, constant_v=False):
    # One nonzero logit. Its attention mass is visible in output channel 0.
    q = torch.zeros((length, 1, dim), device="cuda", dtype=torch.bfloat16)
    k, v = torch.zeros_like(q), torch.ones_like(q)
    q[:, 0, 0] = 1
    k[position, 0, 0] = key
    if not constant_v:
        v[:, :, 0] = 0
        v[position, 0, 0] = 1
    if varlen:
        cu = torch.tensor([0, length], dtype=torch.int32, device="cuda")
        out, lse, _ = fa.flash_attn_varlen_func(
            q, k, v, cu, cu, length, length, return_attn_probs=True)
    else:
        out, lse, _ = fa.flash_attn_func(q[None], k[None], v[None], return_attn_probs=True)
        out = out[0]
    assert out.dtype == q.dtype and out.shape == q.shape
    assert lse.dtype == torch.float32 and lse.numel() >= length
    peak = key / math.sqrt(dim)
    logsum = max(peak, 0) + math.log(math.exp(min(peak, 0)) +
                                     (length - 1) * math.exp(-max(peak, 0)))
    expected = torch.ones_like(out, dtype=torch.float32)
    if not constant_v:
        expected[:, :, 0] = math.exp(peak - logsum)
    check(out, expected, label + " O", atol=2 ** -7, rtol=0)
    valid = lse.reshape(-1)[:length]
    check(valid, torch.full_like(valid, logsum), label + " LSE", atol=0.1, rtol=0)


@torch.no_grad()
def test_extreme_varlen(fa, repeats):
    # Keep the incident sequence together: first call, then nonzero -> large -> safe.
    peak_probe(fa, 19418, 128, 1536, 0, True, "initial", constant_v=True)
    for trial in range(repeats):
        perturb(fa, "nonzero")
        for key in (1536, 768):
            peak_probe(fa, 19418, 128, key, 0, True, f"nonzero #{trial} key={key}",
                       constant_v=True)


@pytest.mark.skipif(
    os.getenv("FA_RUN_PRESSURE_TESTS") != "1",
    reason=(
        "Uniform key-shift invariance is an opt-in numerical pressure test. "
        "Set FA_RUN_PRESSURE_TESTS=1 to run it; it is not a model-loss gate."
    ),
)
def test_varlen_uniform_key_shift_invariance_pressure(fa):
    """Check a row-constant score shift on the reported long varlen shape.

    Adding the same value to one key channel should add a constant to the
    focus row's logits, leaving its softmax output and dQ unchanged in exact
    arithmetic.  The 19,418/38, H=56, D=128 shape and shift=1392 match the
    full-scan pressure scenario.  The test is opt-in because the 1e-3 L2
    bound measures numerical stress rather than a direct training-loss error.
    """
    device = torch.device("cuda")
    dtype = torch.bfloat16
    q_lengths = (19418, 38)
    k_lengths = (19418, 38)
    total_q = sum(q_lengths)
    total_k = sum(k_lengths)
    generator = torch.Generator(device=device).manual_seed(1392)
    q_base = torch.randn((total_q, 56, 128), device=device, dtype=dtype, generator=generator)
    k_base = torch.randn((total_k, 56, 128), device=device, dtype=dtype, generator=generator)
    v_base = torch.randn((total_k, 56, 128), device=device, dtype=dtype, generator=generator)
    # Make the first query's shifted channel explicit.  All keys receive the
    # same BF16 shift in that channel, so this row's score shift is constant.
    q_base[0, :, 0] = 0
    q_base[0, 0, 0] = 1
    q_a = q_base.clone().requires_grad_()
    k_a = k_base.clone().requires_grad_()
    v_a = v_base.clone().requires_grad_()
    q_b = q_base.clone().requires_grad_()
    k_b = k_base.clone()
    k_b[..., 0] = k_b[..., 0] + torch.tensor(1392, device=device, dtype=dtype)
    k_b.requires_grad_()
    v_b = v_base.clone().requires_grad_()
    cu_q = torch.tensor([0, q_lengths[0], total_q], device=device, dtype=torch.int32)
    cu_k = torch.tensor([0, k_lengths[0], total_k], device=device, dtype=torch.int32)
    out_a = fa.flash_attn_varlen_func(
        q_a, k_a, v_a, cu_q, cu_k, max(q_lengths), max(k_lengths), causal=False
    )
    out_b = fa.flash_attn_varlen_func(
        q_b, k_b, v_b, cu_q, cu_k, max(q_lengths), max(k_lengths), causal=False
    )
    grad_out = torch.randn(out_a.shape, device=device, dtype=dtype, generator=generator)
    (dq_a,) = torch.autograd.grad(out_a, (q_a,), grad_out, retain_graph=False)
    (dq_b,) = torch.autograd.grad(out_b, (q_b,), grad_out, retain_graph=False)
    out_l2 = (out_a[0, 0].float() - out_b[0, 0].float()).norm().item()
    dq_l2 = (dq_a[0, 0].float() - dq_b[0, 0].float()).norm().item()
    assert torch.isfinite(out_a[0, 0]).all() and torch.isfinite(out_b[0, 0]).all()
    assert torch.isfinite(dq_a[0, 0]).all() and torch.isfinite(dq_b[0, 0]).all()
    failures = []
    if out_l2 > 1e-3:
        failures.append(f"output L2={out_l2:.6g}")
    if dq_l2 > 1e-3:
        failures.append(f"dQ L2={dq_l2:.6g}")
    assert not failures, "focus-row drift after uniform key shift: " + ", ".join(failures)


@pytest.mark.parametrize("varlen", [False, True], ids=["dense", "varlen"])
@pytest.mark.parametrize("length,dim,key,position", [
    (8191, 128, 100, -1), (8192, 128, 992, 127), (8193, 128, 1000, 128),
    (8193, 256, 1536, -1), (19417, 128, -1536, 0), (19419, 128, 1536, -1),
])
@torch.no_grad()
def test_softmax_boundaries(fa, length, dim, key, position, varlen):
    for phase in ("initial", "reuse"):
        if phase == "reuse":
            perturb(fa, phase)
        peak_probe(fa, length, dim, key, position, varlen, phase)


def reference(q, k, v, grad, causal):
    # Independent CPU FP64 calculation on the same quantized inputs.
    q, k, v = [x.double().requires_grad_() for x in (q, k, v)]
    scores = q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2) / math.sqrt(q.size(-1))
    if causal:
        scores = scores.masked_fill(torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf)
    out = (scores.softmax(-1) @ v.transpose(1, 2)).transpose(1, 2)
    return (out.detach(), *torch.autograd.grad(out, (q, k, v), grad.double()))


def training_step(fa, data, causal, *, check_inputs=False):
    q, k, v, grad = (x.cuda() for x in data)
    inputs = tuple(x.requires_grad_() for x in (q, k, v))
    out = fa.flash_attn_func(*inputs, causal=causal)
    grads = torch.autograd.grad(out, inputs, grad)
    if check_inputs:
        for name, actual, saved in zip(("Q", "K", "V"), inputs, data):
            assert torch.equal(actual.detach().cpu(), saved), f"{name} was modified in place"
    assert all(x.dtype == q.dtype for x in (out, *grads))
    return tuple(x.detach().cpu() for x in (out, *grads))


@pytest.mark.parametrize("mode", ["repeat", "nonzero", "reuse", "gemm", "alternate"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("length,dim,causal", [(127, 64, False), (257, 80, True)])
def test_training_state(fa, repeats, mode, dtype, length, dim, causal):
    data = cpu_inputs((1, length, 4, dim), dtype)
    ref = reference(*data, causal)
    baseline = training_step(fa, data, causal)
    for trial in range(repeats + 1):
        if trial:
            perturb(fa, mode)
            result = training_step(fa, data, causal)
        else:
            result = baseline
        for name, value, target, first in zip(("O", "dQ", "dK", "dV"), result, ref, baseline):
            tag = f"{mode} trial={trial} {name}"
            check(value, target, tag, atol=0.025, rtol=0.06, relative=0.02 if name == "O" else 0.05)
            if trial:
                check(value, first, tag + " vs initial", atol=0.005, rtol=0.015, relative=0.01)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("factor", [2 ** -8, 1.0, 2 ** 8])
def test_reciprocal_scaling(fa, dtype, factor):
    q, k, v, grad = cpu_inputs((1, 129, 2, 128), dtype)
    # Q*c and K/c preserve the scores; chain rule rescales dQ and dK inversely.
    ref = reference(q, k, v, grad, False)
    out, dq, dk, dv = training_step(fa, (q * factor, k / factor, v, grad), False)
    for label, value, target in zip(("O", "dQ", "dK", "dV"),
                                    (out, dq.float() * factor, dk.float() / factor, dv), ref):
        check(value, target, label, atol=0.02, rtol=0.05, relative=0.04)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("length", [128, 129])
def test_uniform_cancellation(fa, length, dtype):
    # Balanced signed values cancel. Only the residual tail contributes to O.
    q = torch.zeros((1, length, 2, 64), device="cuda", dtype=dtype, requires_grad=True)
    k = torch.zeros_like(q, requires_grad=True)
    v = torch.ones_like(q)
    v[:, :64], v[:, 64:128] = 16, -16
    v.requires_grad_()
    out = fa.flash_attn_func(q, k, v)
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), torch.ones_like(out))
    expected = torch.full_like(out, (length - 128) / length, dtype=torch.float32)
    check(out, expected, "signed cancellation", atol=0.001, rtol=0)
    assert torch.count_nonzero(dq) == 0 and torch.count_nonzero(dk) == 0
    check(dv, torch.ones_like(dv), "uniform dV", atol=0.008, rtol=0)


@pytest.mark.parametrize("length", [63, 64, 65, 129])
@torch.no_grad()
def test_decode_recycled_pages(fa, length):
    # A -> B -> A in the same allocations. Only unused cache rows retain B.
    rand_seed = 17
    q, _, _, _ = cpu_inputs((1, 1, 8, 128), torch.bfloat16, rand_seed)
    k, v, _, _ = cpu_inputs((1, length, 2, 128), torch.bfloat16, rand_seed + 1)
    query = q.cuda()
    kc = torch.empty((4, 64, 2, 128), device="cuda", dtype=q.dtype)
    vc = torch.empty_like(kc)
    table = torch.tensor([[2, 0, 3, 1]], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([length], device="cuda", dtype=torch.int32)
    logical = torch.arange(length, device="cuda")
    slots = table[0, logical // 64].long() * 64 + logical % 64
    for step, sign in enumerate((1, -1, 1)):
        for cache, data in ((kc, k), (vc, v)):
            if step < 2:
                cache.fill_(31 if step == 0 else -29)
            cache.view(256, 2, 128)[slots] = sign * data[0].cuda()
        out = fa.flash_attn_with_kvcache(query, kc, vc, block_table=table,
                                         cache_seqlens=lengths, causal=True)
        keys, values = [(sign * x.float()).repeat_interleave(4, dim=2).transpose(1, 2)
                        for x in (k, v)]
        scores = q.float().transpose(1, 2) @ keys.transpose(-1, -2) / math.sqrt(128)
        expected = (scores.softmax(-1) @ values).transpose(1, 2)
        check(out.cpu(), expected, f"decode step={step}", atol=0.015, rtol=0.04, relative=0.02)


# ---------------------------------------------------------------------------
# FP64 reference head-dim sweep (from repro_fa48.py)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("head_dim", [48, 59, 111, 128, 192, 240])
def test_fp64_reference_head_dims(fa, head_dim):
    data = cpu_inputs((1, 65, 2, head_dim), torch.bfloat16, seed=2000 + head_dim)
    ref = reference(*data, causal=True)
    actual = training_step(fa, data, causal=True, check_inputs=True)
    for name, value, target in zip(("O", "dQ", "dK", "dV"), actual, ref):
        check(value, target, f"fp64_d{head_dim}_{name}", atol=0.05, rtol=0.06, relative=0.05)
