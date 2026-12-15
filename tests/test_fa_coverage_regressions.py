"""Run with pytest on the installed FA wheel. Cases from the 2026-12-14 coverage audit."""

from importlib.metadata import version
from itertools import accumulate

import pytest
import torch


@pytest.fixture(scope="module")
def fa():
    import flash_attn
    import flash_attn_2_cuda

    assert torch.cuda.is_available(), "This suite requires a visible HCU"
    print(f"FA={version('flash-attn')} Torch={torch.__version__} "
          f"device={torch.cuda.get_device_properties(0)} "
          f"package={flash_attn.__file__} extension={flash_attn_2_cuda.__file__}")
    return flash_attn


def offsets(lengths):
    return torch.tensor([0, *accumulate(lengths)], dtype=torch.int32, device="cuda")


def data(qs, ks, hq, hk, dim, dtype):
    generator = torch.Generator().manual_seed(1234)
    return tuple(torch.randn((n, h, dim), generator=generator).to(dtype)
                 for n, h in ((qs, hq), (ks, hk), (ks, hk), (qs, hq)))


def gpu_inputs(inputs):
    return tuple(x.cuda().requires_grad_() for x in inputs[:3])


def results(out, inputs, grad):
    return tuple(x.detach().cpu() for x in (out, *torch.autograd.grad(out, inputs, grad)))


def reference(inputs, q_lengths, k_lengths, *, used=None, causal=False):
    q, k, v = (x.double().requires_grad_() for x in inputs[:3])
    chunks = []
    for i, (qi, ki, vi) in enumerate(zip(q.split(q_lengths), k.split(k_lengths),
                                          v.split(k_lengths))):
        if used is not None:
            ki, vi = ki[:used[i]], vi[:used[i]]
        group = qi.size(1) // ki.size(1)
        keys = ki.repeat_interleave(group, dim=1).transpose(0, 1)
        values = vi.repeat_interleave(group, dim=1).transpose(0, 1)
        scores = qi.transpose(0, 1) @ keys.transpose(-1, -2) * qi.size(-1) ** -0.5
        if causal:
            visible = torch.arange(len(ki))[None, :] <= (
                torch.arange(len(qi))[:, None] + len(ki) - len(qi))
            scores = scores.masked_fill(~visible, -torch.inf)
            scores = scores.masked_fill(~visible.any(-1, keepdim=True), 0)
            weights = scores.softmax(-1).masked_fill(~visible, 0)
        else:
            weights = scores.softmax(-1)
        chunks.append((weights @ values).transpose(0, 1))
    return results(torch.cat(chunks), (q, k, v), inputs[3].double())


def errors(actual, expected, tag):
    failures = []
    for name, value, ref in zip(("O", "dQ", "dK", "dV"), actual, expected):
        assert value.shape == ref.shape
        assert torch.isfinite(value).all(), f"{tag} {name}: nonfinite output"
        value, ref = value.double(), ref.double()
        delta = value - ref
        magnitude = ref.square().sum(dim=(0, 2)).sqrt()
        relative = delta.square().sum(dim=(0, 2)).sqrt() / magnitude.clamp_min(1e-12)
        maximum = delta.abs().amax(dim=(0, 2))
        limit = 0.02 if name == "O" else 0.08
        failing = torch.where(magnitude > 1e-5, relative > limit, maximum > 1e-5)
        if failing.any():
            failures.append(f"{tag} {name}: heads={failing.nonzero().flatten().tolist()}, "
                            f"max relative L2={relative.max():.6g}, max abs={maximum.max():.6g}")
    return failures


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("dim", [64, 128])
def test_varlen_mask_seqused_k_backward(fa, dtype, dim):
    lengths, used = (64, 64), (31, 63)
    tensors = data(128, 128, 4, 4, dim, dtype)
    expected = reference(tensors, lengths, lengths, used=used)
    cu = offsets(lengths)
    used_gpu = torch.tensor(used, device="cuda", dtype=torch.int32)
    valid = torch.arange(64, device="cuda")[None, :] < used_gpu[:, None]
    failures = []
    for mode in ("explicit_mask", "seqused_k", "perturbed_tail"):
        inputs = gpu_inputs(tensors)
        q, k, v = inputs
        mask = torch.ones((2, 4, 64, 64), device="cuda", dtype=torch.bool)
        effective = used_gpu
        if mode == "explicit_mask":
            mask &= valid[:, None, None, :]
            effective = None
        if mode == "perturbed_tail":
            with torch.no_grad():
                k[~valid.flatten()] += 2
                v[~valid.flatten()] -= 3
        out = fa.flash_attn_varlen_with_mask_func(
            q, k, v, mask, cu, cu, 64, 64, seqused_k=effective, zero_tensors=True)
        actual = results(out, inputs, tensors[3].cuda())
        failures.extend(errors(actual, expected, mode))
        for name, grad in zip(("dK", "dV"), actual[2:]):
            count = grad[~valid.flatten().cpu()].count_nonzero().item()
            if count:
                failures.append(f"{mode}: {count} nonzero values in masked {name}")
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("lengths,causal,window,output,dvalue", [
    pytest.param((2,), True, None, (0, 1), (1.5, .5), id="single_segment"),
    pytest.param((0, 2), True, None, (0, 1), (1.5, .5), id="left_empty_default"),
    pytest.param((2, 0), True, None, (0, 1), (1.5, .5), id="right_empty_default"),
    pytest.param((0, 2), True, (-1, 0), (0, 1), (1.5, .5), id="left_empty_explicit"),
    pytest.param((2, 0), True, (-1, 0), (0, 1), (1.5, .5), id="right_empty_explicit"),
    pytest.param((1, 1), True, None, (0, 2), (1, 1), id="two_singletons"),
    pytest.param((0, 2), False, None, (1, 1), (1, 1), id="left_empty_noncausal"),
])
def test_varlen_empty_segment(fa, dtype, lengths, causal, window, output, dvalue):
    q, k, v = (torch.zeros((2, 1, 64), dtype=dtype, device="cuda") for _ in range(3))
    v[1] = 2
    inputs = tuple(x.requires_grad_() for x in (q, k, v))
    cu = offsets(lengths)
    options = {} if window is None else {"window_size": window}
    out = fa.flash_attn_varlen_func(*inputs, cu, cu, max(lengths), max(lengths),
                                   causal=causal, **options)
    actual = results(out, inputs, torch.ones_like(out))
    expected = tuple(torch.tensor(x, dtype=dtype)[:, None, None].expand_as(actual[0])
                     for x in (output, (0, 0), (0, 0), dvalue))
    print("O,dV:", actual[0][:, 0, 0].tolist(), actual[3][:, 0, 0].tolist())
    for value, ref in zip(actual, expected):
        torch.testing.assert_close(value, ref, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("hk", [8, 2, 1], ids=["mha", "gqa", "mqa"])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("varlen", [False, True], ids=["dense", "varlen"])
def test_kvpacked_unequal(fa, dtype, hk, causal, varlen):
    ql, kl = ((113, 31), (203, 7)) if varlen else ((113,), (203,))
    tensors = data(sum(ql), sum(kl), 8, hk, 64, dtype)
    inputs = gpu_inputs(tensors)
    q, k, v = inputs
    kv = torch.stack((k, v), dim=1)
    if varlen:
        out = fa.flash_attn_varlen_kvpacked_func(
            q, kv, offsets(ql), offsets(kl), max(ql), max(kl), causal=causal)
    else:
        out = fa.flash_attn_kvpacked_func(q[None], kv[None], causal=causal)[0]
    actual = results(out, inputs, tensors[3].cuda())
    failures = errors(actual, reference(tensors, ql, kl, causal=causal), "KV packed")
    if varlen and causal:
        for name, value in zip(("O", "dQ"), actual[:2]):
            assert value[113:137].count_nonzero() == 0, f"masked prefix {name} must be zero"
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("varlen", [False, True], ids=["dense", "varlen"])
@pytest.mark.parametrize("tail_only", [False, True], ids=["full_grad", "tail_grad"])
def test_qkvpacked_d72_tail(fa, varlen, tail_only):
    lengths = (400, 512) if varlen else (936,)
    tensors = data(sum(lengths), sum(lengths), 8, 8, 72, torch.bfloat16)
    if tail_only:
        tensors[3][..., :64] = 0
    inputs = gpu_inputs(tensors)
    qkv = torch.stack(inputs, dim=1)
    # Insert storage gaps between heads without changing logical values.
    qkv = torch.stack((qkv, torch.zeros_like(qkv)), dim=-2).flatten(-3, -2)[..., ::2, :]
    assert qkv.shape == (sum(lengths), 3, 8, 72) and not qkv.is_contiguous()
    if varlen:
        out = fa.flash_attn_varlen_qkvpacked_func(qkv, offsets(lengths), max(lengths))
    else:
        out = fa.flash_attn_qkvpacked_func(qkv[None])[0]
    actual = results(out, inputs, tensors[3].cuda())
    expected = reference(tensors, lengths, lengths)
    failures = errors(actual, expected, "all channels")
    failures += errors([x[..., -8:] for x in actual], [x[..., -8:] for x in expected], "last 8")
    assert not failures, "\n".join(failures)
