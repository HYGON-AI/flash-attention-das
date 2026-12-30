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
        assert torch.isfinite(ref).all(), f"{tag} {name}: nonfinite reference"
        value, ref = value.double(), ref.double()
        delta = value - ref
        magnitude = ref.square().sum(dim=(0, 2)).sqrt()
        relative = delta.square().sum(dim=(0, 2)).sqrt() / magnitude.clamp_min(1e-12)
        maximum = delta.abs().amax(dim=(0, 2))
        limit = 0.02 if name == "O" else 0.08
        # For a single key the exact dQ/dK are zero. Only report absolute
        # error on such heads, since a relative error is undefined.
        for metric, values, bound, mask in (
            ("relative L2", relative, limit, magnitude > 1e-5),
            ("absolute", maximum, 1e-5, magnitude <= 1e-5),
        ):
            failing = mask & (values > bound)
            if failing.any():
                failures.append(f"{tag} {name}: heads={failing.nonzero().flatten().tolist()}, "
                                f"max {metric} error={values[failing].max():.6g} > {bound}")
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


# The cross product covers single-key and fully masked rows as well as tile
# boundaries. Rotate D and head grouping instead of multiplying all four axes.
_LENGTHS = (1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 196, 255, 256, 257, 392)
_WIDTHS = (16, 31, 32, 33, 40, 47, 48, 49, 56, 57, 64, 65, 72, 80, 96, 111,
           128, 160, 191, 192, 193, 224, 239, 248, 256)
_RAGGED = [
    pytest.param((1, 17, 65), (1, 17, 65), 4, id="singleton-mha"),
    pytest.param((1, 31, 127), (7, 64, 129), 2, id="short-query-gqa"),
    pytest.param((33, 65, 129), (31, 64, 127), 1, id="masked-prefix-mqa"),
    pytest.param((1, 63, 196), (129, 33, 392), 4, id="mixed-mha"),
]


def _check_size(fa, dtype, causal, dim, ql, kl, hk, *, varlen, repeat=False):
    # The CPU tensors are both the untouched reference inputs and the snapshots.
    tensors = data(sum(ql), sum(kl), 4, hk, dim, dtype)
    expected = reference(tensors, ql, kl, causal=causal)
    previous = None
    for _ in range(2 if repeat else 1):
        inputs = gpu_inputs(tensors)
        if varlen:
            out = fa.flash_attn_varlen_func(
                *inputs, offsets(ql), offsets(kl), max(ql), max(kl),
                causal=causal, deterministic=repeat,
            )
        else:
            out = fa.flash_attn_func(
                *(x.unflatten(0, (len(ql), -1)) for x in inputs),
                causal=causal, deterministic=repeat,
            ).flatten(0, 1)
        assert out.dtype == dtype and out.shape == inputs[0].shape
        assert torch.isfinite(out).all(), "non-finite output before backward"
        actual = results(out, inputs, tensors[3].cuda())
        for name, tensor, saved in zip(("Q", "K", "V"), inputs, tensors):
            assert torch.equal(tensor.detach().cpu(), saved), f"{name} mutated"
        if causal:
            for name, tensor in zip(("O", "dQ"), actual):
                for block, sq, sk in zip(tensor.split(ql), ql, kl):
                    if sq > sk:
                        assert not block[:sq - sk].count_nonzero(), f"masked {name} must be zero"
        # A single key gives legitimate zero dQ/dK. errors() uses absolute
        # error for those heads and per-head relative norms otherwise.
        failures = errors(actual, expected, f"D={dim} Sq={ql} Sk={kl} Hkv={hk}")
        assert not failures, "\n".join(failures)
        if previous is not None:
            for name, x, y in zip(("O", "dQ", "dK", "dV"), actual, previous):
                assert torch.equal(x, y), f"deterministic repeat mismatch in {name}"
        previous = actual


def _cross_shapes():
    for i, sq in enumerate(_LENGTHS):
        for j, sk in enumerate(_LENGTHS):
            d = _WIDTHS[(3 * i + j) % len(_WIDTHS)]
            hk = (4, 2, 1)[(i + j) % 3]
            yield pytest.param(sq, sk, d, hk, id=f"q{sq}-k{sk}-d{d}-h4x{hk}")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("sq,sk,dim,hk", list(_cross_shapes()))
def test_size_cross(fa, dtype, causal, sq, sk, dim, hk):
    _check_size(fa, dtype, causal, dim, (sq, sq), (sk, sk), hk, varlen=False)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("ql,kl,hk", _RAGGED)
@pytest.mark.parametrize("dim", range(16, 257), ids=lambda d: f"d{d}")
def test_size_ragged(fa, dtype, causal, ql, kl, hk, dim):
    _check_size(fa, dtype, causal, dim, ql, kl, hk, varlen=True)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("dim", [33, 40, 48, 56, 64, 128, 192], ids=lambda d: f"d{d}")
@pytest.mark.parametrize("varlen", [False, True], ids=["dense", "varlen"])
@pytest.mark.parametrize("hk", [4, 2, 1], ids=["mha", "gqa", "mqa"])
def test_size_deterministic_repeat(fa, dtype, causal, dim, varlen, hk):
    ql, kl = ((1, 17, 65), (1, 17, 65)) if varlen else ((196,) * 6, (392,) * 6)
    _check_size(fa, dtype, causal, dim, ql, kl, hk, varlen=varlen, repeat=True)


@pytest.mark.parametrize("length", [2047, 2048, 2049, 8191, 8192, 8193])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_size_varlen_long_key(fa, length, causal, dtype):
    _check_size(fa, dtype, causal, 128, (1, 17), (63, length), 4, varlen=True)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
def test_size_varlen_d192_singleton(fa, dtype, causal):
    # The failure depends on call order. Repeat FA with a per-segment MATH
    # reference in between so the test does not depend on the previous node.
    for _ in range(2):
        _check_d192_singleton(fa, dtype, causal)


def _check_d192_singleton(fa, dtype, causal):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    lengths = (1, 17, 65)
    generator = torch.Generator(device="cuda").manual_seed(51192)
    shape = (sum(lengths), 4, 192)
    base = [torch.randn(shape, generator=generator, device="cuda", dtype=dtype) for _ in range(3)]
    inputs = [x.clone().requires_grad_() for x in base]
    cu_q, cu_k = offsets(lengths), offsets(lengths)
    out = fa.flash_attn_varlen_func(*inputs, cu_q, cu_k, max(lengths), max(lengths), causal=causal)
    before = out.detach().cpu()
    grad = torch.randn(shape, generator=generator, device="cuda", dtype=dtype)
    actual = results(out, inputs, grad)
    refs = []
    for seq in zip(*(x.split(lengths) for x in (*base, grad))):
        q, k, v = [x.float().requires_grad_() for x in seq[:3]]
        with sdpa_kernel(SDPBackend.MATH):
            ref = torch.nn.functional.scaled_dot_product_attention(
                *(x.transpose(0, 1) for x in (q, k, v)), is_causal=causal,
            ).transpose(0, 1)
        refs.append((ref.detach(), *torch.autograd.grad(ref, (q, k, v), seq[3].float())))
    expected = [torch.cat(t).cpu() for t in zip(*refs)]
    for name, x, saved in zip(("Q", "K", "V"), inputs, base):
        assert torch.equal(x, saved), f"{name} mutated"
    bad = (~before.isfinite()).nonzero()
    assert not len(bad), f"{len(bad)} nonfinite values before backward, first indices={bad[:6].tolist()}"
    torch.testing.assert_close(before[0], base[2][0].cpu())
    assert torch.equal(before, actual[0]), "output mutated during backward"
    failures = errors(actual, expected, "D192 singleton")
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("dim", [40, 48, 56, 64], ids=lambda d: f"d{d}")
@pytest.mark.parametrize("varlen", [False, True], ids=["dense", "varlen"])
def test_size_single_key(fa, dtype, causal, dim, varlen):
    # With one key, the output is V on each visible row, independent of Q/K.
    _check_size(fa, dtype, causal, dim, (196, 196), (1, 1), 4, varlen=varlen)


# ---------------------------------------------------------------------------
# Additional coverage gaps ported from repo suites and repro_fa48.py
# ---------------------------------------------------------------------------

def _cov_rel_l2(a, b, eps=1e-8):
    a = a.float()
    b = b.float()
    return float(torch.linalg.vector_norm(a - b) / (torch.linalg.vector_norm(b) + eps))


def _cov_reference_attention(
    q, k, v, *, causal=False, alibi_slopes=None, window_size=(-1, -1),
    softcap=0.0, s_aux=None, ref_dtype=torch.float32,
):
    q, k, v = q.to(ref_dtype), k.to(ref_dtype), v.to(ref_dtype)
    b, sq, hq, d = q.shape
    sk, hkv = k.shape[1], k.shape[2]
    group = hq // hkv
    if group > 1:
        k = k.repeat_interleave(group, dim=2)
        v = v.repeat_interleave(group, dim=2)
    qh = q.permute(0, 2, 1, 3)
    kh = k.permute(0, 2, 1, 3)
    vh = v.permute(0, 2, 1, 3)
    scores = qh @ kh.transpose(-1, -2) * (d ** -0.5)

    if alibi_slopes is not None:
        slopes = alibi_slopes.to(ref_dtype)
        if slopes.ndim == 1:
            slopes = slopes.unsqueeze(0).expand(b, -1)
        slopes = slopes[:, :, None, None]
        if causal:
            bias = torch.arange(-sk + 1, 1, device=q.device, dtype=ref_dtype)[None, None, None, :] * slopes
        else:
            row = torch.arange(sq, device=q.device, dtype=ref_dtype)[:, None]
            col = torch.arange(sk, device=q.device, dtype=ref_dtype)[None, :]
            bias = -slopes * (row + sk - sq - col).abs()[None, None, :, :]
        scores = scores + bias

    if softcap and softcap > 0.0:
        scores = softcap * torch.tanh(scores / softcap)

    row_pos = torch.arange(sq, device=q.device)[:, None] + (sk - sq)
    col_pos = torch.arange(sk, device=q.device)[None, :]
    mask = torch.zeros((sq, sk), dtype=torch.bool, device=q.device)
    if causal:
        mask |= col_pos > row_pos
    wl, wr = window_size
    if wl >= 0:
        mask |= col_pos < (row_pos - wl)
    if wr >= 0:
        mask |= col_pos > (row_pos + wr)
    scores = scores.masked_fill(mask[None, None, :, :], float("-inf"))

    if s_aux is not None:
        aux = s_aux.to(ref_dtype).reshape(1, hq, 1, 1).expand(b, hq, sq, 1)
        scores = torch.cat([scores, aux], dim=-1)

    finite_rows = torch.isfinite(scores).any(-1, keepdim=True)
    safe_scores = torch.where(finite_rows, scores, torch.zeros_like(scores))
    attn = torch.softmax(safe_scores, dim=-1).masked_fill(~finite_rows, 0.0)
    lse = safe_scores.logsumexp(-1).masked_fill(~finite_rows.squeeze(-1), float("-inf"))
    if s_aux is not None:
        attn = attn[..., :-1]
    return (attn @ vh).permute(0, 2, 1, 3), lse


def _cov_check_pair(name, got, ref, failures, tol=5e-2, check_nonzero=True):
    if not bool(torch.isfinite(got).all()):
        failures.append(f"{name}_not_finite")
        return
    if not bool(torch.isfinite(ref).all()):
        failures.append(f"{name}_ref_not_finite")
        return
    got_norm = float(torch.linalg.vector_norm(got.float()))
    ref_norm = float(torch.linalg.vector_norm(ref.float()))
    if ref_norm <= 1e-6:
        err = float((got.float() - ref.float()).abs().max()) if got.numel() else 0.0
        if not (err <= tol):
            failures.append(f"{name}_abs_err={err:.3g}")
        return
    err = _cov_rel_l2(got, ref)
    if check_nonzero and got_norm <= max(1e-12, 1e-3 * ref_norm):
        failures.append(f"{name}_zero(norm={got_norm:.3g},ref={ref_norm:.3g})")
    if not (err <= tol):
        failures.append(f"{name}_rel_l2={err:.3g}")


def _cov_run_dense_feature(
    fa, dtype, causal, head_dim=64, *, B=2, N=129, Hq=4, Hkv=None, Dv=None,
    seed=18000, kwargs=None, check_ref=True, alibi=False, s_aux_scale=None,
):
    Hkv = Hq if Hkv is None else Hkv
    Dv = head_dim if Dv is None else Dv
    kwargs = dict(kwargs or {})
    if alibi:
        kwargs["alibi_slopes"] = torch.rand(B, Hq, device="cuda", dtype=torch.float32) * 0.3
    if s_aux_scale is not None:
        kwargs["s_aux"] = torch.randn(Hq, device="cuda", dtype=dtype) * s_aux_scale
    g = torch.Generator(device="cuda").manual_seed(seed)
    q0 = torch.randn(B, N, Hq, head_dim, generator=g, device="cuda", dtype=dtype)
    k0 = torch.randn(B, N, Hkv, head_dim, generator=g, device="cuda", dtype=dtype)
    v0 = torch.randn(B, N, Hkv, Dv, generator=g, device="cuda", dtype=dtype)
    q, k, v = (x.clone().requires_grad_() for x in (q0, k0, v0))
    out = fa.flash_attn_func(q, k, v, causal=causal, **kwargs)
    go = torch.randn(out.shape, generator=g, device="cuda", dtype=out.dtype)
    grads = torch.autograd.grad(out, (q, k, v), go)

    failures = []
    if not bool(torch.isfinite(out).all()):
        failures.append("out_not_finite")
    for name, cur, orig in zip(("Q", "K", "V"), (q, k, v), (q0, k0, v0)):
        if not torch.equal(cur, orig):
            failures.append(f"{name}_mutated")
    if check_ref:
        qr, kr, vr = (x.detach().float().requires_grad_() for x in (q0, k0, v0))
        ref_out, _ = _cov_reference_attention(
            qr, kr, vr, causal=causal,
            alibi_slopes=kwargs.get("alibi_slopes"),
            window_size=kwargs.get("window_size", (-1, -1)),
            softcap=kwargs.get("softcap", 0.0),
            s_aux=kwargs.get("s_aux"),
        )
        ref_grads = torch.autograd.grad(ref_out, (qr, kr, vr), go.float())
        _cov_check_pair("out", out, ref_out, failures, check_nonzero=False)
        for name, got, ref in zip(("dQ", "dK", "dV"), grads, ref_grads):
            _cov_check_pair(name, got, ref, failures)
    else:
        for name, got in zip(("dQ", "dK", "dV"), grads):
            if not bool(torch.isfinite(got).all()):
                failures.append(f"{name}_not_finite")
            elif float(torch.linalg.vector_norm(got.float())) <= 1e-12:
                failures.append(f"{name}_zero")
    assert not failures, f"failures={failures}"


@pytest.mark.parametrize("hk", [8, 4, 2, 1], ids=["mha", "gqa4", "gqa2", "mqa"])
@pytest.mark.parametrize("varlen", [False, True], ids=["dense", "varlen"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
def test_gqa_patterns_dense_and_varlen(fa, hk, varlen, causal, dtype):
    if varlen:
        ql, kl = (63, 129), (63, 129)
        tensors = data(sum(ql), sum(kl), 8, hk, 64, dtype)
        inputs = gpu_inputs(tensors)
        out = fa.flash_attn_varlen_func(
            *inputs, offsets(ql), offsets(kl), max(ql), max(kl), causal=causal
        )
        actual = results(out, inputs, tensors[3].cuda())
        failures = errors(actual, reference(tensors, ql, kl, causal=causal), f"gqa_varlen_hk{hk}")
        assert not failures, "\n".join(failures)
    else:
        _cov_run_dense_feature(fa, dtype, causal, 64, B=1, N=129, Hq=8, Hkv=hk, seed=7000 + hk)


@pytest.mark.parametrize("packed", ["qkv", "kv"])
@pytest.mark.parametrize("varlen", [False, True], ids=["dense", "varlen"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
def test_packed_forms_dense_and_varlen(fa, packed, varlen, causal, dtype):
    nq, nk, hq, hkv, d = 63, (129 if packed == "kv" else 63), 4, (2 if packed == "kv" else 4), 64
    tensors = data(nq, nk, hq, hkv, d, dtype)
    inputs = gpu_inputs(tensors)
    q, k, v = inputs
    if varlen:
        cu_q, cu_k = offsets((nq,)), offsets((nk,))
        if packed == "qkv":
            out = fa.flash_attn_varlen_qkvpacked_func(torch.stack((q, k, v), dim=1), cu_q, nq, causal=causal)
        else:
            out = fa.flash_attn_varlen_kvpacked_func(q, torch.stack((k, v), dim=1), cu_q, cu_k, nq, nk, causal=causal)
    else:
        if packed == "qkv":
            out = fa.flash_attn_qkvpacked_func(torch.stack((q, k, v), dim=1)[None], causal=causal)[0]
        else:
            out = fa.flash_attn_kvpacked_func(q[None], torch.stack((k, v), dim=1)[None], causal=causal)[0]
    actual = results(out, inputs, tensors[3].cuda())
    failures = errors(actual, reference(tensors, (nq,), (nk,), causal=causal), f"{packed}_varlen={varlen}")
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("length,dim", [(1, 128), (257, 80), (513, 64)])
@pytest.mark.parametrize("packed", ["kv", "qkv"])
def test_packed_training_gradients_shapes(fa, length, dim, packed):
    tensors = data(length, length, 4, 4, dim, torch.bfloat16)
    inputs = gpu_inputs(tensors)
    q, k, v = inputs
    if packed == "qkv":
        out = fa.flash_attn_qkvpacked_func(torch.stack(inputs, dim=1)[None])[0]
    else:
        out = fa.flash_attn_kvpacked_func(q[None], torch.stack((k, v), dim=1)[None])[0]
    actual = results(out, inputs, tensors[3].cuda())
    expected = reference(tensors, (length,), (length,))
    failures = errors(actual, expected, f"packed_{packed}_{length}x{dim}")
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
def test_alibi_regression(fa, causal, dtype):
    _cov_run_dense_feature(fa, dtype, causal, 64, seed=18000, alibi=True)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
def test_local_window_regression(fa, causal, dtype):
    _cov_run_dense_feature(fa, dtype, causal, 64, seed=18100, kwargs={"window_size": (32, 32)})


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("softcap", [0.0])
def test_softcap_regression(fa, causal, dtype, softcap):
    _cov_run_dense_feature(fa, dtype, causal, 64, seed=18200, kwargs={"softcap": softcap})


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
def test_s_aux_regression(fa, causal, dtype):
    _cov_run_dense_feature(fa, dtype, causal, 64, seed=18300, s_aux_scale=0.5)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
def test_dropout_regression(fa, causal, dtype):
    _cov_run_dense_feature(fa, dtype, causal, 64, seed=18400, kwargs={"dropout_p": 0.17}, check_ref=False)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("deterministic", [False, True], ids=["nondet", "det"])
def test_deterministic_flag_regression(fa, deterministic, dtype):
    _cov_run_dense_feature(fa, dtype, True, 64, seed=18500, kwargs={"deterministic": deterministic})


def test_deterministic_repeatability(fa):
    g = torch.Generator(device="cuda").manual_seed(18600)
    q0 = torch.randn(2, 129, 4, 64, generator=g, device="cuda", dtype=torch.bfloat16)
    k0 = torch.randn(2, 129, 4, 64, generator=g, device="cuda", dtype=torch.bfloat16)
    v0 = torch.randn(2, 129, 4, 64, generator=g, device="cuda", dtype=torch.bfloat16)
    go = torch.randn(2, 129, 4, 64, generator=g, device="cuda", dtype=torch.bfloat16)
    runs = []
    for _ in range(2):
        q, k, v = (x.clone().requires_grad_() for x in (q0, k0, v0))
        out = fa.flash_attn_func(q, k, v, causal=True, deterministic=True)
        runs.append((out, *torch.autograd.grad(out, (q, k, v), go)))
    for name, a, b in zip(("out", "dQ", "dK", "dV"), runs[0], runs[1]):
        assert torch.equal(a, b), f"deterministic repeat mismatch: {name}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
def test_lse_regression(fa, causal, dtype):
    g = torch.Generator(device="cuda").manual_seed(18700)
    q0 = torch.randn(2, 129, 4, 64, generator=g, device="cuda", dtype=dtype)
    k0 = torch.randn(2, 129, 4, 64, generator=g, device="cuda", dtype=dtype)
    v0 = torch.randn(2, 129, 4, 64, generator=g, device="cuda", dtype=dtype)
    out, lse, _ = fa.flash_attn_func(q0, k0, v0, causal=causal, return_attn_probs=True)
    ref_out, ref_lse = _cov_reference_attention(q0, k0, v0, causal=causal)
    failures = []
    _cov_check_pair("out", out, ref_out, failures, check_nonzero=False)
    if not bool(torch.isfinite(lse).all()):
        failures.append("lse_not_finite")
    else:
        err = _cov_rel_l2(lse, ref_lse)
        if err > 5e-2:
            failures.append(f"lse_rel_l2={err:.3g}")
    assert not failures, f"lse failures={failures}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_rotary_emb_regression(dtype):
    import math
    from flash_attn.layers.rotary import apply_rotary_emb, apply_rotary_emb_torch

    g = torch.Generator(device="cuda").manual_seed(18800)
    x0 = torch.randn(2, 33, 4, 64, generator=g, device="cuda", dtype=dtype)
    angle = torch.rand(33, 32, generator=g, device="cuda") * 2 * math.pi
    cos, sin = torch.cos(angle).to(dtype), torch.sin(angle).to(dtype)
    x, x_ref = x0.clone().requires_grad_(), x0.clone().requires_grad_()
    out = apply_rotary_emb(x, cos, sin, interleaved=False, inplace=False)
    out_ref = apply_rotary_emb_torch(x_ref.float(), cos.float(), sin.float(), interleaved=False).to(dtype)
    go = torch.randn_like(out)
    out.backward(go)
    out_ref.backward(go)
    failures = []
    _cov_check_pair("out", out, out_ref, failures, check_nonzero=False)
    _cov_check_pair("dx", x.grad, x_ref.grad, failures)
    assert not failures, f"rotary failures={failures}"


def test_cuda_graph_forward_regression(fa):
    g = torch.Generator(device="cuda").manual_seed(18900)
    q = torch.randn(1, 128, 4, 64, generator=g, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 128, 4, 64, generator=g, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, 128, 4, 64, generator=g, device="cuda", dtype=torch.bfloat16)
    eager = fa.flash_attn_func(q, k, v, causal=True)
    out = torch.empty_like(eager)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out.copy_(fa.flash_attn_func(q, k, v, causal=True))
    graph.replay()
    assert torch.equal(out, eager), "CUDA graph replay output differs from eager"
    assert bool(torch.isfinite(out).all())


@pytest.mark.parametrize("layout", ["custom", "bhsd", "bshd"])
def test_paged_kv_layouts_regression(fa, layout):
    b, s_q, sk, hq, hkv, d, block_size = 2, 1, 129, 4, 2, 128, 64
    max_pad = ((sk // block_size) + 1) * block_size
    table = torch.arange(b * max_pad // block_size, device="cuda", dtype=torch.int32).view(b, max_pad // block_size)
    g = torch.Generator(device="cuda").manual_seed(12000)
    q = torch.randn(b * s_q, hq, d, generator=g, device="cuda", dtype=torch.bfloat16)
    k_base = torch.randn(table.numel(), block_size, hkv, d, generator=g, device="cuda", dtype=torch.bfloat16)
    v_base = torch.randn(table.numel(), block_size, hkv, d, generator=g, device="cuda", dtype=torch.bfloat16)
    if layout == "bshd":
        k, v = k_base, v_base
    elif layout == "bhsd":
        k, v = k_base.transpose(1, 2).contiguous(), v_base.transpose(1, 2).contiguous()
    else:
        k = k_base.transpose(1, 2).contiguous()
        v = v_base.transpose(1, 2).transpose(2, 3).contiguous()
    cu = torch.arange(0, (b + 1) * s_q, s_q, device="cuda", dtype=torch.int32)
    out = fa.flash_attn_varlen_func(
        q, k, v, cu_seqlens_q=cu, max_seqlen_q=s_q,
        seqused_k=torch.full((b,), sk, device="cuda", dtype=torch.int32),
        max_seqlen_k=sk, block_table=table, causal=True, layout=layout,
    ).view(b, s_q, hq, d)
    failures = []
    for i in range(b):
        pages = table[i].long()
        k_seq = k_base[pages].reshape(-1, hkv, d)[:sk]
        v_seq = v_base[pages].reshape(-1, hkv, d)[:sk]
        ref, _ = _cov_reference_attention(q[i:i + 1].view(1, s_q, hq, d), k_seq[None], v_seq[None], causal=True)
        _cov_check_pair(f"out_b{i}", out[i:i + 1], ref, failures, check_nonzero=False)
    assert not failures, f"paged layout={layout} failures={failures}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_prefix_kvcache_poisoned_tail(fa, dtype):
    b, sq, h, d, block_size = 2, 16, 4, 64, 64
    cache_seqlens = [96, 128]
    pages = max(cache_seqlens) // block_size
    g = torch.Generator(device="cuda").manual_seed(13000)
    q = torch.randn(b, sq, h, d, generator=g, device="cuda", dtype=dtype)
    flat_k = torch.randn(b * pages * block_size, h, d, generator=g, device="cuda", dtype=dtype)
    flat_v = torch.randn(b * pages * block_size, h, d, generator=g, device="cuda", dtype=dtype)
    for i, sl in enumerate(cache_seqlens):
        base = i * pages * block_size
        flat_k[base + sl:base + pages * block_size] = float("nan")
        flat_v[base + sl:base + pages * block_size] = float("nan")
    blocked_k = flat_k.view(b * pages, block_size, h, d).permute(0, 2, 1, 3).contiguous()
    blocked_v = flat_v.view(b * pages, block_size, h, d).permute(0, 2, 3, 1).contiguous()
    block_table = torch.arange(b * pages, device="cuda", dtype=torch.int32).view(b, pages)
    out = fa.flash_attn_varlen_func(
        q=q.reshape(b * sq, h, d), k=blocked_k, v=blocked_v,
        cu_seqlens_q=offsets((sq, sq)), cu_seqlens_k=None,
        max_seqlen_q=sq, max_seqlen_k=max(cache_seqlens),
        seqused_k=torch.tensor(cache_seqlens, device="cuda", dtype=torch.int32),
        block_table=block_table, causal=True, layout="custom",
    ).view(b, sq, h, d)
    failures = []
    for i, sl in enumerate(cache_seqlens):
        base = i * pages * block_size
        ref, _ = _cov_reference_attention(q[i:i + 1], flat_k[base:base + sl][None], flat_v[base:base + sl][None], causal=True)
        _cov_check_pair(f"out_b{i}", out[i:i + 1], ref, failures, check_nonzero=False)
    assert not failures, f"prefix_kvcache failures={failures}"


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_sparse_region_native_fp8_regression(fa, phase, monkeypatch):
    import math
    monkeypatch.setenv("FLASH_ATTENTION_REGION_NATIVE_FP8", "1")
    valid = 7
    q = torch.randn(3, 4, 192, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(32, 1, 192, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(32, 1, 192, device="cuda", dtype=torch.bfloat16)
    packed = torch.full((3, 16), -1, dtype=torch.int32, device="cuda")
    packed[0, :2] = torch.tensor([(8 << 24) | 2, valid << 24], device="cuda", dtype=torch.int32)
    packed[1, 0] = (valid << 24) | 1
    options = dict(num_kv_groups=1)
    if phase == "decode":
        packed = torch.zeros_like(packed, dtype=torch.int64)
        packed[0, 0], packed[0, 1], packed[1, 0] = 2 << 32, 8, 1 << 32
        options.update(kv_seqlens=torch.tensor([8 + valid, valid, 0], device="cuda", dtype=torch.int32), num_splits=2)
    k, v = k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn)
    options.update(k_scale=0.5, v_scale=2.0)
    entry = "fa_sparse_attention_" + phase + "_fp8"
    out, lse = getattr(fa, entry)(q, k, v, packed, torch.tensor([2, 1, 0], device="cuda", dtype=torch.int32), **options)
    failures = []
    if not bool(torch.isfinite(out).all()):
        failures.append("out_not_finite")
    if not bool(torch.isfinite(lse[:2]).all()):
        failures.append("lse_not_finite")
    kf = k.float() * options.get("k_scale", 1.0)
    vf = v.float() * options.get("v_scale", 1.0)
    for row, slots in enumerate([list(range(16, 24)) + list(range(valid)), list(range(8, 8 + valid))]):
        keys = kf[slots].repeat_interleave(4, dim=1).permute(1, 0, 2)
        vals = vf[slots].repeat_interleave(4, dim=1).permute(1, 0, 2)
        scores = (q[row].float().unsqueeze(1) @ keys.transpose(-1, -2)).squeeze(1) / math.sqrt(192)
        ref = (scores.softmax(-1).unsqueeze(1) @ vals).squeeze(1)
        _cov_check_pair(f"out_row{row}", out[row], ref, failures, check_nonzero=False)
        if _cov_rel_l2(lse[row], scores.logsumexp(-1)) > 5e-2:
            failures.append(f"lse_row{row}_mismatch")
    if torch.count_nonzero(out[2]) != 0:
        failures.append("empty_row_nonzero")
    assert not failures, f"sparse_region failures={failures}"


@pytest.mark.parametrize("dtype", [
    pytest.param(torch.float8_e4m3fn, id="e4m3"),
    pytest.param(
        torch.float8_e5m2,
        marks=pytest.mark.skip(
            reason="FP8 E5M2 is outside the current supported validation scope "
            "and is retained as an explicit architecture/interface skip"
        ),
        id="e5m2",
    ),
])
def test_sparse_gqa_paged_fp8_regression(fa, dtype):
    import math
    torch.manual_seed(14000)
    rows, heads, kv_heads, dim, width = 5, 6, 2, 64, 31
    q = torch.randn(rows, heads, dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 3200, kv_heads, dim, device="cuda", dtype=torch.bfloat16).to(dtype)
    v = torch.randn(2, 3200, kv_heads, dim, device="cuda", dtype=torch.bfloat16).to(dtype)
    indices = torch.randint(6400, (rows, width), device="cuda", dtype=torch.int32)
    indices[:, -3:] = -1
    indices[1].fill_(-1)
    table = torch.tensor([[1, 0]], device="cuda", dtype=torch.int32)
    req = torch.zeros(rows, device="cuda", dtype=torch.int32)
    k_scale, v_scale = torch.tensor(0.5, device="cuda"), torch.tensor(1.5, device="cuda")
    out = fa.sparse_gqa_paged_attn_fp8_func(q, k, v, indices, table, req, k_scale=k_scale, v_scale=v_scale)
    failures = []
    if not bool(torch.isfinite(out).all()):
        failures.append("out_not_finite")
    kf, vf = k.float() * float(k_scale), v.float() * float(v_scale)
    for row in range(rows):
        idx = indices[row].long()
        valid = idx >= 0
        if not bool(valid.any()):
            if torch.count_nonzero(out[row]) != 0:
                failures.append(f"row{row}_should_be_zero")
            continue
        logical = idx[valid]
        phys = table[0, logical // 3200].long()
        good = (phys >= 0) & (phys < 2)
        keys = kf[phys[good], logical[good] % 3200].repeat_interleave(heads // kv_heads, dim=1).permute(1, 0, 2)
        vals = vf[phys[good], logical[good] % 3200].repeat_interleave(heads // kv_heads, dim=1).permute(1, 0, 2)
        scores = (q[row].float().unsqueeze(1) @ keys.transpose(-1, -2)).squeeze(1) / math.sqrt(dim)
        ref = (scores.softmax(-1).unsqueeze(1) @ vals).squeeze(1)
        _cov_check_pair(f"out_row{row}", out[row], ref, failures, check_nonzero=False)
    assert not failures, f"sparse_gqa_paged_fp8 failures={failures}"


def test_qsa_paged_select_tokens_regression(fa):
    page, rows, ratio, topk = 5, 5, 2, 8
    table = torch.tensor([[2, 0], [1, 3]], device="cuda", dtype=torch.int32)
    keys = torch.randn(4, page, 1, 128, device="cuda", dtype=torch.bfloat16)
    q = torch.randn(rows, 4, 128, device="cuda", dtype=torch.bfloat16)
    req = torch.tensor([0, 0, 1, 0, 1], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([2 * page * ratio - 1, 2 * page * ratio - 3], device="cuda", dtype=torch.int32)
    pos = torch.tensor([0, 1, 1, lengths[0] - 3, lengths[1] - 1], device="cuda", dtype=torch.int64)
    out = fa.qsa_paged_select_tokens_func(q, keys, table, req, pos, lengths, token_topk=topk, compress_ratio=ratio)
    assert out.shape == (rows, topk + ratio - 1) and out.dtype == torch.int32
    failures = []
    for i in range(rows):
        req_i, pos_i = int(req[i]), int(pos[i])
        length = int(lengths[req_i])
        visible = min(length, pos_i + 1) // ratio
        count = min(visible, topk // ratio)
        row = out[i].cpu()
        if count:
            groups = row[:count * ratio].reshape(count, ratio).long()
            blocks = groups[:, 0] // ratio
            if len(blocks.unique()) != count or not bool(((blocks >= 0) & (blocks < visible)).all()):
                failures.append(f"row{i}_invalid_blocks")
            if not torch.equal(groups, blocks[:, None] * ratio + torch.arange(ratio)):
                failures.append(f"row{i}_group_not_contiguous")
        end = count * ratio
        tail = torch.arange(((pos_i + 1) // ratio) * ratio, min(pos_i + 1, length), dtype=torch.int32)
        if not torch.equal(row[end:end + len(tail)], tail):
            failures.append(f"row{i}_tail_mismatch")
        if not bool((row[end + len(tail):] == -1).all()):
            failures.append(f"row{i}_unused_not_minus1")
    assert not failures, f"qsa selector failures={failures}"


def _dmtp_cache_view(layout, page):
    if layout == "BLHNC":
        pool = torch.zeros(4, 3, 2, page, 512, dtype=torch.uint8, device="cuda")
        return pool, *pool[:, 1].transpose(1, 2).chunk(2, dim=-1)
    shape = (2, page) if layout == "HND" else (page, 2)
    pool = torch.zeros(2, 4, *shape, 256, dtype=torch.float8_e5m2, device="cuda")
    return pool, *pool.unbind()


@pytest.mark.parametrize("layout", ["NHD", "HND", "BLHNC"])
def test_dmtp_paged_fp8_layouts_regression(fa, layout):
    torch.manual_seed(15000)
    q_len, heads, page = 4, 16, 64
    q = torch.randn(3, q_len, heads, 256, device="cuda", dtype=torch.bfloat16) * 0.25
    _, k, v = _dmtp_cache_view(layout, page)
    for x in (k, v):
        x.view(torch.float8_e5m2).copy_(torch.randn_like(x, dtype=torch.float32) * 0.5)
    table = torch.tensor([[2, 0, -1, 1], [1, 7, 3, 0], [0, 1, 2, 3]], device="cuda", dtype=torch.int32)
    lengths = table.new_tensor([4 * page - 1, 3 * page - 2, 0])
    nk, nv = (x.view(torch.float8_e5m2) for x in (k, v))
    if layout == "HND":
        nk, nv = nk.transpose(1, 2), nv.transpose(1, 2)
    expected = torch.zeros_like(q, dtype=torch.float32)
    for i, length in enumerate(lengths.tolist()):
        pos = torch.arange(0, length, device=q.device)
        pages = table[i, pos // page].long()
        valid = (pages >= 0) & (pages < nk.size(0))
        if not bool(valid.any()):
            continue
        idx = (pages[valid], pos[valid] % page)
        keys = nk.float()[idx].repeat_interleave(heads // nk.size(2), dim=1)
        vals = nv.float()[idx].repeat_interleave(heads // nv.size(2), dim=1)
        logits = torch.einsum("qhd,khd->qhk", q[i].float(), keys) * 0.0625
        expected[i] = torch.einsum("qhk,khd->qhd", logits.softmax(-1), vals)
    out = fa.dmtp_paged_attn_fp8_func(
        q, k, v, table, lengths, kv_layout=layout, window_size=-1,
        num_splits=1, k_scale=1.0, v_scale=1.0,
    )
    assert bool(torch.isfinite(out).all())
    assert _cov_rel_l2(out, expected) <= 5e-2
    assert torch.count_nonzero(out[2]) == 0


def test_sparse_gqa_backward_mask_dtypes_regression(fa):
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    if not arch.startswith(("gfx936", "gfx938")):
        pytest.skip(
            "QSA backward is implemented and validated only on gfx936/gfx938; "
            "the current architecture is outside that support boundary"
        )

    def _blocks(live):
        n = live.size(1)
        ids = torch.arange(n, device=live.device, dtype=torch.int32)
        indices = torch.where(live, ids, n).sort(dim=1).values.contiguous()
        return live.sum(dim=1, dtype=torch.int32), indices

    def _block_lists(partial, full):
        n, c, width = partial.shape
        tensors = (*_blocks(partial.reshape(-1, width)), *_blocks(full.reshape(-1, width)))
        return tuple(x.reshape(n, 1, c, *x.shape[1:]) for x in tensors)

    torch.manual_seed(17000)
    s, c = 256, 4
    opts = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.randn((1, 8, s, 256), **opts)
    k = torch.randn((1, 1, s, 256), **opts)
    v = torch.randn((1, s, 1, 256), **opts).transpose(1, 2)
    dout = torch.randn_like(q)
    mask = torch.rand((1, s, s), device="cuda") > 0.25
    mask[:, :, :2] = True
    tiles = mask.view(1, c, 64, c, 64)
    full = tiles.all(4).all(2)
    partial = tiles.any(4).any(2) & ~full
    kv_blocks = _block_lists(partial, full)
    q_blocks = _block_lists(partial.mT, full.mT)
    scale = 0.0625
    a, b, d = (x.float().requires_grad_() for x in (q, k, v))
    scores = ((a @ b.mT) * scale).masked_fill(~mask[:, None], float("-inf"))
    out = scores.softmax(-1) @ d
    lse = scores.detach().logsumexp(-1) * 1.4426950408889634
    refs = torch.autograd.grad(out, (a, b, d), dout.float())
    args = (q, k, v, out.detach().bfloat16(), lse, dout, kv_blocks, q_blocks)
    shifts = torch.arange(8, dtype=torch.uint8, device=mask.device)
    packed_mask = (mask.view(-1, s, s // 8, 8).byte() << shifts).sum(-1, dtype=torch.uint8)
    got_bool = fa.sparse_gqa_attention_backward(*args, mask, scale=scale)
    got_u8 = fa.sparse_gqa_attention_backward(*args, packed_mask, scale=scale)
    failures = []
    for name, gb, gu, ref in zip(("dQ", "dK", "dV"), got_bool, got_u8, refs):
        if not torch.equal(gb, gu):
            failures.append(f"{name}_bool_uint8_mismatch")
        _cov_check_pair(name, gb, ref, failures)
    assert not failures, f"sparse_gqa_backward failures={failures}"


@pytest.mark.parametrize("dtype", [
    pytest.param(torch.float8_e4m3fn, id="e4m3"),
    pytest.param(
        torch.float8_e5m2,
        marks=pytest.mark.skip(
            reason="FP8 E5M2 is outside the current supported validation scope "
            "and is retained as an explicit architecture/interface skip"
        ),
        id="e5m2",
    ),
])
def test_fp8_varlen_arch_support_regression(fa, dtype):
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
    if "gfx936" in arch or "gfx928" in arch:
        pytest.skip(
            "varlen FP8 accuracy requires the native gfx938-or-newer path; "
            "the current architecture does not provide that kernel"
        )
    q = torch.randn(64, 4, 128, device="cuda", dtype=torch.bfloat16).to(dtype)
    k = torch.randn(64, 4, 128, device="cuda", dtype=torch.bfloat16).to(dtype)
    v = torch.randn(64, 4, 128, device="cuda", dtype=torch.bfloat16).to(dtype)
    cu = offsets((64,))
    out, lse, _ = fa.flash_attn_varlen_func(q, k, v, cu, cu, 64, 64, causal=True, return_attn_probs=True)
    assert out.dtype in (torch.bfloat16, torch.float16, dtype)
    assert bool(torch.isfinite(out.float()).all()) and bool(torch.isfinite(lse.float()).all())


def test_batch_invariance_paged_decode_regression():
    import os
    import subprocess
    import sys

    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip(
            "paged FP8 regression requires a visible HYGON HIP accelerator; "
            "CPU-only and CUDA-only hosts cannot execute this path"
        )
    code = r"""
import os, torch
assert os.environ.get("FA_BATCH_INVARIANCE_ENABLE") == "1"
from flash_attn import flash_attn_varlen_func

def run(batch, n=129):
    torch.manual_seed(1217 + n)
    q0 = torch.randn(32, 128, dtype=torch.bfloat16)
    k0 = torch.randn(n, 4, 128, dtype=torch.bfloat16)
    v0 = torch.randn(n, 4, 128, dtype=torch.bfloat16)
    pages = (n + 63) // 64
    table = torch.arange(batch * pages, dtype=torch.int32).reshape(batch, pages)
    cache = torch.zeros(batch * pages, 2, 4, 64, 128, dtype=torch.bfloat16)
    t = torch.arange(n)
    cache[table[:, t // 64], 0, :, t % 64, :] = k0
    cache[table[:, t // 64], 1, :, t % 64, :] = v0
    k, v = cache.cuda().unbind(1)
    q = q0.expand(batch, -1, -1).contiguous().cuda()
    out = torch.full_like(q, float("nan"))
    scale = torch.ones(1, device="cuda", dtype=torch.float32)
    flash_attn_varlen_func(
        q=q, k=k, v=v, out=out, layout="bhsd", causal=True,
        cu_seqlens_q=torch.arange(0, batch + 1, dtype=torch.int32, device="cuda"),
        max_seqlen_q=1, max_seqlen_k=n, softmax_scale=128 ** -0.5,
        seqused_k=torch.full((batch,), n, dtype=torch.int32, device="cuda"),
        block_table=table.cuda(), window_size=(-1, -1), softcap=0.0,
        k_descale=scale, v_descale=scale, num_splits=0,
    )
    return out.cpu()

print("EQUAL", torch.equal(run(1), run(4)[0:1]))
"""
    env = os.environ.copy()
    env["FA_BATCH_INVARIANCE_ENABLE"] = "1"
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=180)
    assert res.returncode == 0, res.stderr
    assert "EQUAL True" in res.stdout, res.stdout + "\n" + res.stderr



SIZE_HEAD_DIMS = (
    16, 32, 40, 48, 56, 59, 64, 72, 80, 96, 104, 111, 112, 120, 128, 160, 192,
    224, 232, 239, 240, 248, 256,
)
SIZE_SEQ_LENS = (1, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 196, 255, 256, 257, 392)
SIZE_HEADS = ((1, 1), (2, 2), (4, 4), (8, 8), (8, 4), (8, 2), (8, 1), (16, 4))
SIZE_QK_PAIRS = (
    (1, 239), (3, 799), (113, 203), (128, 217), (113, 211), (108, 256),
    (127, 512), (127, 513), (256, 512), (512, 256), (1024, 1024),
)
SIZE_RAGGED = (
    ((1, 17, 65), (1, 17, 65)),
    ((1, 31, 127), (7, 64, 129)),
    ((33, 65, 129), (31, 64, 127)),
    ((1, 63, 196), (129, 33, 392)),
)


def _mask_size_lengths():
    return (1, 17, 32, 33, 63, 64, 65, 127, 129, 255)


def _empty_size_lengths():
    return (1, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 196, 255, 256)


def _kv_size_cases():
    cases = []
    for i, (ql, kl) in enumerate(SIZE_QK_PAIRS):
        if max(ql, kl) > 512:
            dim = (32, 48, 64, 128)[i % 4]
        else:
            dim = SIZE_HEAD_DIMS[(i * 5) % len(SIZE_HEAD_DIMS)]
        cases.append((ql, kl, (8, 2, 1)[i % 3], dim))
    return tuple(cases)


def _qkv_size_cases():
    cases = []
    for i, length in enumerate(SIZE_SEQ_LENS):
        if length > 129:
            dim = (32, 48, 64, 96, 128)[i % 5]
        else:
            dim = SIZE_HEAD_DIMS[(i * 5 + 3) % len(SIZE_HEAD_DIMS)]
        cases.append((length, dim))
    return tuple(cases)


def _ragged_size_cases():
    cases = []
    for i, (q_lengths, k_lengths) in enumerate(SIZE_RAGGED):
        hq, hkv = SIZE_HEADS[(i + 2) % len(SIZE_HEADS)]
        cases.append((
            q_lengths, k_lengths, hq, hkv,
            SIZE_HEAD_DIMS[(i * 4 + 2) % len(SIZE_HEAD_DIMS)],
        ))
    for i, (q_len, k_len) in enumerate(SIZE_QK_PAIRS):
        if max(q_len, k_len) > 512:
            dim = (32, 48, 64, 128)[i % 4]
        else:
            dim = SIZE_HEAD_DIMS[(i * 5) % len(SIZE_HEAD_DIMS)]
        hq, hkv = SIZE_HEADS[i % len(SIZE_HEADS)]
        cases.append(((q_len,), (k_len,), hq, hkv, dim))
    return tuple(cases)


@pytest.mark.parametrize("dim", (64, 128))
@pytest.mark.parametrize("length", _mask_size_lengths())
def test_varlen_mask_seqused_k_backward_sizes(fa, dim, length):
    # attnmask backward only supports head_dim 64 or 128.
    used = (max(1, length // 2), max(1, length - 1))
    tensors = data(2 * length, 2 * length, 4, 4, dim, torch.bfloat16)
    expected = reference(tensors, (length, length), (length, length), used=used)
    cu = offsets((length, length))
    used_gpu = torch.tensor(used, device="cuda", dtype=torch.int32)
    valid = torch.arange(length, device="cuda")[None, :] < used_gpu[:, None]
    failures = []
    for mode in ("explicit_mask", "seqused_k", "perturbed_tail"):
        inputs = gpu_inputs(tensors)
        q, k, v = inputs
        mask = torch.ones((2, 4, length, length), device="cuda", dtype=torch.bool)
        effective = used_gpu
        if mode == "explicit_mask":
            mask &= valid[:, None, None, :]
            effective = None
        if mode == "perturbed_tail":
            with torch.no_grad():
                k[~valid.flatten()] += 2
                v[~valid.flatten()] -= 3
        out = fa.flash_attn_varlen_with_mask_func(
            q, k, v, mask, cu, cu, length, length, seqused_k=effective, zero_tensors=True)
        actual = results(out, inputs, tensors[3].cuda())
        failures.extend(errors(actual, expected, mode))
        for name, grad in zip(("dK", "dV"), actual[2:]):
            count = grad[~valid.flatten().cpu()].count_nonzero().item()
            if count:
                failures.append(f"{mode}: {count} nonzero values in masked {name}")
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("length", _empty_size_lengths())
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("causal", [False, True])
def test_varlen_empty_segment_sizes(fa, length, side, causal):
    lengths = (0, length) if side == "left" else (length, 0)
    generator = torch.Generator().manual_seed(1234 + length)
    tensors = tuple(
        torch.randn((length, 1, 64), generator=generator).to(torch.bfloat16)
        for _ in range(4)
    )
    inputs = gpu_inputs(tensors)
    cu = offsets(lengths)
    out = fa.flash_attn_varlen_func(
        *inputs, cu, cu, max(lengths), max(lengths), causal=causal)
    actual = results(out, inputs, tensors[3].cuda())
    failures = errors(actual, reference(tensors, lengths, lengths, causal=causal),
                      f"empty {side}")
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("varlen", [False, True], ids=["dense", "varlen"])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("ql,kl,hk,dim", _kv_size_cases())
def test_kvpacked_unequal_sizes(fa, ql, kl, hk, dim, causal, varlen):
    qlens, klens = (ql,), (kl,)
    tensors = data(ql, kl, 8, hk, dim, torch.bfloat16)
    inputs = gpu_inputs(tensors)
    q, k, v = inputs
    kv = torch.stack((k, v), dim=1)
    if varlen:
        out = fa.flash_attn_varlen_kvpacked_func(
            q, kv, offsets(qlens), offsets(klens), max(qlens), max(klens), causal=causal)
    else:
        out = fa.flash_attn_kvpacked_func(q[None], kv[None], causal=causal)[0]
    actual = results(out, inputs, tensors[3].cuda())
    failures = errors(actual, reference(tensors, qlens, klens, causal=causal), "KV packed size")
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("varlen", [False, True], ids=["dense", "varlen"])
@pytest.mark.parametrize("length,dim", _qkv_size_cases())
def test_qkvpacked_size_sweep(fa, varlen, length, dim):
    tensors = data(length, length, 8, 8, dim, torch.bfloat16)
    inputs = gpu_inputs(tensors)
    qkv = torch.stack(inputs, dim=1)
    if varlen:
        out = fa.flash_attn_varlen_qkvpacked_func(qkv, offsets((length,)), length)
    else:
        out = fa.flash_attn_qkvpacked_func(qkv[None])[0]
    actual = results(out, inputs, tensors[3].cuda())
    failures = errors(actual, reference(tensors, (length,), (length,)), "qkvpacked size")
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("q_lengths,k_lengths,hq,hkv,dim", _ragged_size_cases())
def test_varlen_ragged_size_sweep(fa, q_lengths, k_lengths, hq, hkv, dim, causal):
    total_q, total_k = sum(q_lengths), sum(k_lengths)
    tensors = data(total_q, total_k, hq, hkv, dim, torch.bfloat16)
    inputs = gpu_inputs(tensors)
    out = fa.flash_attn_varlen_func(
        *inputs, offsets(q_lengths), offsets(k_lengths),
        max(q_lengths), max(k_lengths), causal=causal)
    actual = results(out, inputs, tensors[3].cuda())
    failures = errors(
        actual, reference(tensors, q_lengths, k_lengths, causal=causal), "varlen size")
    assert not failures, "\n".join(failures)
