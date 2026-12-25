"""BF16 SDPA backward correctness tests.

Verifies that BF16 scaled_dot_product_attention backward returns correct and
finite gradients when V is a non-contiguous view.

Run:
    pytest -v tests/test_bf16_sdpa_backward.py
"""

from contextlib import nullcontext

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel


# Relative L2 error limit for the FP64 CPU reference check (baseline was ~1.07).
REFERENCE_REL_L2_LIMIT = 0.02
# Relative L2 error limit between the non-contiguous view and contiguous V.
CONTIGUOUS_REL_L2_LIMIT = 0.05


def _sample_bf16(*shape):
    return torch.randn(shape).bfloat16()


@pytest.mark.parametrize("seed", [7, 42, 2026])
def test_bf16_sdpa_noncontiguous_v_backward(seed):
    """BF16 SDPA backward with a non-contiguous V view must match the FP64 reference."""
    assert torch.cuda.is_available(), "SDPA BF16 regression requires an accelerator"
    torch.manual_seed(seed)
    q, k, dy = [_sample_bf16(2, 4, 128, 64) for _ in range(3)]
    v = _sample_bf16(2, 128, 3, 4, 64)

    # Independent CPU reference, FP64 computation on exactly the BF16 values.
    a, b, c = [x.double().requires_grad_() for x in (q, k, v[:, :, 2].transpose(1, 2))]
    ref = ((a @ b.transpose(-1, -2)) / 8).softmax(-1) @ c
    truth = (ref, *torch.autograd.grad(ref, (a, b, c), dy.double()))

    q, k, v, dy = [x.cuda() for x in (q, k, v, dy)]
    view = v[:, :, 2].transpose(1, 2)
    packed = view.contiguous()
    assert tuple(view.shape) == (2, 4, 128, 64)
    assert tuple(view.stride()) == (98304, 64, 768, 1)
    assert view.stride(-1) == 1 and not view.is_contiguous()
    assert torch.equal(view, packed) and packed.is_contiguous()

    failures = []
    for case, value in (("view", view), ("contiguous", packed), ("math_view", view)):
        x = [z.detach().requires_grad_() for z in (q, k, value)]
        if case == "math_view":
            with sdpa_kernel([SDPBackend.MATH]):
                y = F.scaled_dot_product_attention(*x)
        else:
            y = F.scaled_dot_product_attention(*x)
        got = (y, *torch.autograd.grad(y, x, dy))
        for key, actual, expected in zip(("out", "dQ", "dK", "dV"), got, truth):
            actual = actual.detach().cpu().double()
            if not torch.isfinite(actual).all():
                failures.append(f"seed={seed} case={case} {key}: non-finite")
                continue
            rel = float((actual - expected).norm() / expected.norm())
            print(f"seed={seed} case={case} {key}: rel_l2={rel:.6f}", flush=True)
            if rel > REFERENCE_REL_L2_LIMIT:
                failures.append(
                    f"seed={seed} case={case} {key}: rel_l2={rel:.6f} "
                    f"> {REFERENCE_REL_L2_LIMIT}"
                )
    assert not failures, "\n".join(failures)


class _RmsNorm(nn.Module):
    """Variance-based RMSNorm used by the original repro (not torch.nn.RMSNorm)."""

    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        v = torch.var(x, dim=(-1,), keepdim=True)
        return x * torch.rsqrt(v + 1e-6) * self.weight


class _CrossAttention(nn.Module):
    def __init__(self, dim=1024, num_heads=16):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim, bias=True)
        self.kv = nn.Linear(dim, dim * 2, bias=True)
        self.q_norm = _RmsNorm(self.head_dim)
        self.k_norm = _RmsNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, c):
        B, N, C = x.shape
        _, L, _ = c.shape
        q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        kv = (
            self.kv(c)
            .reshape(B, L, 2, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        k, v = kv[0], kv[1]
        q, k = self.q_norm(q), self.k_norm(k)
        out = F.scaled_dot_product_attention(
            query=q, key=k, value=v, dropout_p=0.0, attn_mask=None
        )
        self.trace = (q, k, v, out)
        for tensor in self.trace:
            tensor.retain_grad()
        return self.proj(out.permute(0, 2, 1, 3).reshape(B, N, C))


def _make_cross_attention(dim=1024, heads=16):
    layer = _CrossAttention(dim, heads)
    for module in layer.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)
    return layer.cuda()


def test_bf16_cross_attention_backward_finite():
    """BF16 cross-attention with non-contiguous V view must produce finite gradients."""
    assert torch.cuda.is_available(), "SDPA BF16 regression requires an accelerator"
    torch.manual_seed(42)
    layer = _make_cross_attention()

    x = torch.randn(1, 32, 1024, device="cuda", requires_grad=True)
    c = torch.randn(1, 588, 1024, device="cuda", requires_grad=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = layer(x, c)
        loss = y.float().square().mean()
    loss.backward()

    q, k, v, out = layer.trace
    assert tuple(q.shape) == (1, 16, 32, 64)
    assert tuple(k.shape) == (1, 16, 588, 64)
    assert tuple(v.shape) == (1, 16, 588, 64)
    assert v.dtype == torch.bfloat16
    assert v.stride(-1) == 1 and not v.is_contiguous() and v.storage_offset() > 0

    # The original repro only checked isfinite; keep that exact symptom check.
    named_tensors = {
        "loss": loss, "x": x, "c": c, "Q": q, "K": k, "V": v, "out": out, "y": y,
        "dOut": out.grad, "dx": x.grad, "dc": c.grad,
        "dQ": q.grad, "dK": k.grad, "dV": v.grad,
    }
    nonfinite = [
        name for name, tensor in named_tensors.items()
        if tensor is None or not torch.isfinite(tensor).all()
    ]
    assert not nonfinite, f"non-finite or missing tensors: {nonfinite}"

    # Additional numerical check: rerun the same SDPA with only V made contiguous.
    q_ref = q.detach().requires_grad_()
    k_ref = k.detach().requires_grad_()
    v_ref = v.detach().contiguous().requires_grad_()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_ref = F.scaled_dot_product_attention(
            query=q_ref, key=k_ref, value=v_ref, dropout_p=0.0, attn_mask=None
        )
    grad_ref = torch.autograd.grad(out_ref, (q_ref, k_ref, v_ref), out.grad)

    failures = []
    for name, actual, expected in zip(
        ("dQ", "dK", "dV"), (q.grad, k.grad, v.grad), grad_ref
    ):
        actual, expected = actual.detach().float(), expected.detach().float()
        if not torch.isfinite(expected).all():
            failures.append(f"{name}: contiguous reference is non-finite")
            continue
        rel = float(
            (actual - expected).norm() / expected.norm().clamp_min(1e-8)
        )
        print(f"cross_attention {name} vs contiguous: rel_l2={rel:.6f}", flush=True)
        if rel > CONTIGUOUS_REL_L2_LIMIT:
            failures.append(
                f"{name}: rel_l2 vs contiguous={rel:.6f} > {CONTIGUOUS_REL_L2_LIMIT}"
            )
    assert not failures, "\n".join(failures)


@pytest.fixture(params=["default", "plain", "math"])
def sdpa_mode(request, monkeypatch):
    """Reproduce the deterministic, plain and MATH runs without leaking process flags."""
    mode = request.param
    deterministic = mode != "plain"
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", deterministic)
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(deterministic)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.random.default_generator.manual_seed(42)
            torch.cuda.manual_seed(42)
            yield mode
    finally:
        torch.set_deterministic_debug_mode(previous)


# Sweep every raw width around the 32/64 dispatch boundaries for the original
# cross-attention model. Also exercise odd lengths with Sq < Sk and Sq > Sk.
_CROSS_SIZES = [
    pytest.param(b, sq, sk, h, d, id=f"b{b}-q{sq}-k{sk}-h{h}-d{d}")
    for b, sq, sk, h, dims in (
        (6, 196, 392, 4, range(31, 66)),
        (2, 129, 63, 4, (40, 48, 56, 64)),
        (3, 127, 257, 8, (40, 48, 56, 64)),
    )
    for d in dims
]


@pytest.mark.parametrize("batch,sq,sk,heads,head_dim", _CROSS_SIZES)
def test_size_bf16_cross_attention_backward(sdpa_mode, batch, sq, sk, heads, head_dim):
    """Check the autocast model's SDPA against FP32 MATH on the same rounded inputs."""
    dim = heads * head_dim
    layer = _make_cross_attention(dim, heads)
    x = torch.randn(batch, sq, dim, device="cuda", requires_grad=True)
    c = torch.randn(batch, sk, dim, device="cuda", requires_grad=True)
    ctx = sdpa_kernel(SDPBackend.MATH) if sdpa_mode == "math" else nullcontext()
    with ctx, torch.autocast("cuda", dtype=torch.bfloat16):
        y = layer(x, c)
        loss = y.float().square().mean()

    q, k, v, out = layer.trace
    assert v.stride(-1) == 1 and not v.is_contiguous() and v.storage_offset() > 0
    # PyTorch slices off padding after Flash SDPA for non-multiples of eight.
    node = out.grad_fn
    while type(node).__name__.startswith("SliceBackward"):
        node = node.next_functions[0][0]
    backend = type(node).__name__
    assert ("FlashAttention" in backend) == (sdpa_mode != "math"), backend

    snapshots = [t.detach().clone() for t in (q, k, v)]
    loss.backward()
    for name, t, saved in zip(("Q", "K", "V"), (q, k, v), snapshots):
        assert torch.equal(t, saved), f"{name} mutated during backward"
    for name, t in (("loss", loss), ("dx", x.grad), ("dc", c.grad), ("dOut", out.grad)):
        assert t is not None and torch.isfinite(t).all(), name

    # RMSNorm weights can promote Q and K to FP32 before SDPA autocast.
    inputs = [t.bfloat16().float().requires_grad_() for t in snapshots]
    with sdpa_kernel(SDPBackend.MATH):
        ref = F.scaled_dot_product_attention(*inputs)
    grads = torch.autograd.grad(ref, inputs, out.grad.float())
    for name, got, expected in zip(
        ("out", "dQ", "dK", "dV"), (out, q.grad, k.grad, v.grad), (ref, *grads)
    ):
        assert got is not None and got.shape == expected.shape, name
        assert torch.isfinite(got).all() and torch.isfinite(expected).all(), name
        assert expected.norm() > 0 and got.float().norm() > 0, f"zero {name}"
        rel = float((got.detach().float() - expected.detach()).norm() / expected.detach().norm())
        assert rel <= REFERENCE_REL_L2_LIMIT, f"{backend} {name} rel_l2={rel:.6g}"


# ---------------------------------------------------------------------------
# Size coverage (mirrors repro_fa48.py / test_flash_attn.py size sets)
# ---------------------------------------------------------------------------

SIZE_HEAD_DIMS = (
    16, 32, 40, 48, 56, 59, 64, 72, 80, 96, 104, 111, 112, 120, 128, 160, 192,
    224, 232, 239, 240, 248, 256,
)
SIZE_SEQ_LENS = (1, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 196, 255, 256, 257, 392)
SIZE_BATCHES = (1, 2, 3, 4, 6, 7, 8, 16)
SIZE_HEADS = ((1, 1), (2, 2), (4, 4), (8, 8), (8, 4), (8, 2), (8, 1), (16, 4))
SIZE_QK_PAIRS = (
    (1, 239), (3, 799), (113, 203), (128, 217), (113, 211), (108, 256),
    (127, 512), (127, 513), (256, 512), (512, 256), (1024, 1024),
)


def _sdpa_fp64_reference(q, k, v, dy, causal):
    """FP64 CPU reference; reduces GQA gradients back to the KV head count."""
    a, b, c = [x.detach().cpu().double().requires_grad_() for x in (q, k, v)]
    heads_kv = b.size(1)
    group = a.size(1) // heads_kv
    if group > 1:
        b = b.repeat_interleave(group, dim=1)
        c = c.repeat_interleave(group, dim=1)
    scores = a @ b.transpose(-1, -2) * (a.size(-1) ** -0.5)
    if causal:
        n, m = a.size(-2), b.size(-2)
        # torch SDPA aligns the causal mask to the top-left for non-square inputs.
        mask = torch.ones(n, m, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(mask, float("-inf"))
    ref = scores.softmax(-1) @ c
    dq, dk, dv = torch.autograd.grad(ref, (a, b, c), dy.detach().cpu().double())
    if group > 1:
        dk = dk.reshape(dk.size(0), heads_kv, group, *dk.shape[2:]).sum(2)
        dv = dv.reshape(dv.size(0), heads_kv, group, *dv.shape[2:]).sum(2)
    return ref, dq, dk, dv


def _check_sdpa_size_case(tag, q, k, v, dy, causal, enable_gqa=False):
    q, k, v, dy = (x if x.is_cuda else x.cuda() for x in (q, k, v, dy))
    truth = _sdpa_fp64_reference(q, k, v, dy, causal)
    x = [z.detach().requires_grad_() for z in (q, k, v)]
    y = F.scaled_dot_product_attention(*x, is_causal=causal, enable_gqa=enable_gqa)
    got = (y, *torch.autograd.grad(y, x, dy))
    failures = []
    for key, actual, expected in zip(("out", "dQ", "dK", "dV"), got, truth):
        actual = actual.detach().cpu().double()
        if actual.shape != expected.shape:
            failures.append(f"{tag} {key}: shape {tuple(actual.shape)} != {tuple(expected.shape)}")
            continue
        if not torch.isfinite(actual).all():
            failures.append(f"{tag} {key}: non-finite")
            continue
        ref_norm = float(expected.norm())
        if ref_norm <= 1e-6:
            # Relative error is meaningless when the reference gradient is zero
            # (e.g. seqlen=1 backward); fall back to absolute error.
            err = float((actual - expected).abs().max()) if actual.numel() else 0.0
            if not (err <= REFERENCE_REL_L2_LIMIT):
                failures.append(f"{tag} {key}: abs_err={err:.6f} > {REFERENCE_REL_L2_LIMIT}")
            continue
        rel = float((actual - expected).norm() / ref_norm)
        if rel > REFERENCE_REL_L2_LIMIT:
            failures.append(f"{tag} {key}: rel_l2={rel:.6f} > {REFERENCE_REL_L2_LIMIT}")
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("head_dim", SIZE_HEAD_DIMS)
def test_bf16_sdpa_head_dim_sizes(head_dim, causal):
    """Sweep every aligned and non-aligned head_dim, including the 224..256 tail."""
    assert torch.cuda.is_available(), "SDPA BF16 regression requires an accelerator"
    torch.manual_seed(1000 + head_dim)
    q, k, v, dy = [_sample_bf16(1, 2, 65, head_dim) for _ in range(4)]
    _check_sdpa_size_case(f"d={head_dim} causal={causal}", q, k, v, dy, causal)


@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("seq", SIZE_SEQ_LENS)
def test_bf16_sdpa_seqlen_sizes(seq, causal):
    assert torch.cuda.is_available(), "SDPA BF16 regression requires an accelerator"
    torch.manual_seed(1500 + seq)
    q, k, v, dy = [_sample_bf16(1, 2, seq, 64) for _ in range(4)]
    _check_sdpa_size_case(f"seq={seq} causal={causal}", q, k, v, dy, causal)


@pytest.mark.parametrize("batch", SIZE_BATCHES)
def test_bf16_sdpa_batch_sizes(batch):
    assert torch.cuda.is_available(), "SDPA BF16 regression requires an accelerator"
    torch.manual_seed(1800 + batch)
    q, k, v, dy = [_sample_bf16(batch, 2, 17, 64) for _ in range(4)]
    _check_sdpa_size_case(f"batch={batch}", q, k, v, dy, True)


@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("heads", SIZE_HEADS, ids=lambda h: f"h{h[0]}x{h[1]}")
def test_bf16_sdpa_head_pattern_sizes(heads, causal):
    """MHA/MQA/GQA head patterns from the size regression."""
    assert torch.cuda.is_available(), "SDPA BF16 regression requires an accelerator"
    hq, hkv = heads
    torch.manual_seed(2000 + hq * 10 + hkv)
    q = _sample_bf16(2, hq, 129, 64)
    k = _sample_bf16(2, hkv, 129, 64)
    v = _sample_bf16(2, hkv, 129, 64)
    dy = _sample_bf16(2, hq, 129, 64)
    _check_sdpa_size_case(
        f"hq={hq} hkv={hkv} causal={causal}", q, k, v, dy, causal,
        enable_gqa=hkv != hq,
    )


@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("qk", SIZE_QK_PAIRS, ids=lambda p: f"q{p[0]}k{p[1]}")
def test_bf16_sdpa_cross_size_sizes(qk, causal):
    """Unequal Q/K lengths from test_flash_attn.py with a non-contiguous V view."""
    assert torch.cuda.is_available(), "SDPA BF16 regression requires an accelerator"
    sq, sk = qk
    if causal and sq > sk:
        pytest.skip("causal bottom-right mask leaves fully masked rows")
    idx = SIZE_QK_PAIRS.index(qk) + (0 if causal else 5)
    head_dim = SIZE_HEAD_DIMS[idx % len(SIZE_HEAD_DIMS)]
    torch.manual_seed(3000 + sq + sk + head_dim)
    q = _sample_bf16(1, 2, sq, head_dim).cuda()
    k = _sample_bf16(1, 2, sk, head_dim).cuda()
    v_storage = _sample_bf16(1, sk, 3, 2, head_dim).cuda()
    v = v_storage[:, :, 2].transpose(1, 2)
    dy = _sample_bf16(1, 2, sq, head_dim).cuda()
    assert not v.is_contiguous() and v.stride(-1) == 1
    _check_sdpa_size_case(
        f"sq={sq} sk={sk} d={head_dim} causal={causal}", q, k, v, dy, causal
    )
