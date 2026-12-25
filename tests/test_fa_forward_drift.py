"""Dense and varlen forward regressions for non-contiguous BF16 inputs."""
import math

import pytest
import torch

from flash_attn import flash_attn_func, flash_attn_varlen_func


def _inputs(dim=128):
    generator = torch.Generator(device="cuda").manual_seed(88)
    q = torch.randn(16, 261, 32, dim, device="cuda", dtype=torch.bfloat16, generator=generator)
    # K and V intentionally alias Q and retain its 32-head row stride.
    k = q[:, :, :8]
    assert not k.is_contiguous() and k.stride(-1) == 1
    return q, k, k


def _repeat(forward, count):
    first = forward().clone()
    assert torch.isfinite(first).all()
    changed = torch.empty(count - 1, device=first.device, dtype=torch.bool)
    for i in range(count - 1):
        current = forward()
        changed[i] = (current.view(torch.int16) != first.view(torch.int16)).any()
    hits = changed.nonzero().flatten()
    if hits.numel():
        pytest.fail(f"{hits.numel()} drifted calls out of {count}, first at call {hits[0].item() + 2}")
    return first


def _assert_reference(q, k, v, out, causal):
    group = q.size(2) // k.size(2)
    q = q.float().transpose(1, 2)
    k = k.float().transpose(1, 2).repeat_interleave(group, dim=1)
    v = v.float().transpose(1, 2).repeat_interleave(group, dim=1)
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1))
    if causal:
        mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=q.device).triu(1)
        scores.masked_fill_(mask, -torch.inf)
    ref = (scores.softmax(-1) @ v).transpose(1, 2)
    torch.testing.assert_close(out.float(), ref, atol=0.03, rtol=0.01)
    assert (out.float() - ref).norm() <= 0.01 * ref.norm()


@pytest.mark.parametrize("deterministic", [False, True])
@torch.no_grad()
def test_customer_forward_drift(deterministic):
    q, k, v = _inputs()
    kc, vc = k.contiguous(), v.contiguous()
    kwargs = dict(causal=True, dropout_p=0.0, deterministic=deterministic)
    view = _repeat(lambda: flash_attn_func(q, k, v, **kwargs), 1000)
    dense = _repeat(lambda: flash_attn_func(q, kc, vc, **kwargs), 1000)
    assert torch.equal(view, dense)
    _assert_reference(q, k, v, view, causal=True)


@pytest.mark.parametrize("layout", ["all", "q_only", "kv_only"])
@torch.no_grad()
def test_permuted_noncontiguous(layout):
    g = torch.Generator(device="cuda").manual_seed(88)
    q, k, v = [
        torch.randn(16, h, 261, 128, device="cuda", dtype=torch.bfloat16, generator=g).transpose(1, 2)
        for h in (32, 8, 8)
    ]
    if layout == "q_only":
        k, v = k.contiguous(), v.contiguous()
    elif layout == "kv_only":
        q = q.contiguous()
    out = _repeat(lambda: flash_attn_func(q, k, v, causal=True), 50)
    _assert_reference(q, k, v, out, causal=True)


@pytest.mark.parametrize("path", ["noncausal", "d256", "bhsd", "varlen"])
@torch.no_grad()
def test_noncontiguous_forward_paths(path):
    q, k, v = _inputs(256 if path == "d256" else 128)
    causal = path != "noncausal"
    dense = flash_attn_func(q, k.contiguous(), v.contiguous(), causal=causal)
    if path == "varlen":
        cu = torch.arange(q.size(0) + 1, device=q.device, dtype=torch.int32) * q.size(1)
        inputs = [x.flatten(0, 1) for x in (q, k, v)]
        assert not inputs[1].is_contiguous()
        out = _repeat(
            lambda: flash_attn_varlen_func(*inputs, cu, cu, q.size(1), q.size(1), causal=True), 50
        ).reshape_as(q)
    elif path == "bhsd":
        inputs = [x.transpose(1, 2) for x in (q, k, v)]
        out = _repeat(lambda: flash_attn_func(*inputs, causal=True, bhsd=True), 50).transpose(1, 2)
    else:
        out = _repeat(lambda: flash_attn_func(q, k, v, causal=causal), 50)
    torch.testing.assert_close(out, dense, atol=0.03, rtol=0.01)
    _assert_reference(q, k, v, out, causal)


# ---------------------------------------------------------------------------
# SDPA backward layout & CrossAttention regressions (from test_bf16_sdpa_* and repro_fa48.py)
# ---------------------------------------------------------------------------

def _rel_l2(a, b, eps=1e-8):
    a, b = a.float(), b.float()
    return float(torch.linalg.vector_norm(a - b) / (torch.linalg.vector_norm(b) + eps))


def _make_sdpa_layout(inputs, layout):
    import torch.nn.functional as F
    if layout == "contiguous":
        return inputs
    if layout == "packed_qkv":
        packed = torch.stack([t.transpose(1, 2) for t in inputs], dim=2).contiguous()
        q, k, v = packed.unbind(dim=2)
        return tuple(t.transpose(1, 2) for t in (q, k, v))
    if layout == "offset":
        return tuple(F.pad(t, (1, 1))[..., 1:-1] for t in inputs)
    transposed = tuple(t.transpose(1, 2).contiguous().transpose(1, 2) for t in inputs)
    if layout == "mixed":
        return inputs[0], transposed[1], transposed[2]
    return transposed


@pytest.mark.parametrize("layout", ["contiguous", "transposed", "packed_qkv", "mixed", "offset"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_sdpa_layouts_backward(layout, dtype):
    import torch.nn.functional as F
    b, h, n, d = 2, 4, 129, 64
    g = torch.Generator(device="cuda").manual_seed(10000)
    q0 = torch.randn(b, h, n, d, generator=g, device="cuda", dtype=dtype)
    k0 = torch.randn(b, h, n, d, generator=g, device="cuda", dtype=dtype)
    v0 = torch.randn(b, h, n, d, generator=g, device="cuda", dtype=dtype)
    go = torch.randn(b, h, n, d, generator=g, device="cuda", dtype=dtype)
    # Clone before creating the views so packed strides and storage offsets survive.
    inputs = tuple(t.clone() for t in (q0, k0, v0))
    qt, kt, vt = (t.detach().requires_grad_() for t in _make_sdpa_layout(inputs, layout))
    out = F.scaled_dot_product_attention(qt, kt, vt, is_causal=False)
    grads = torch.autograd.grad(out, (qt, kt, vt), go)
    qr, kr, vr = (x.detach().float().requires_grad_() for x in (q0, k0, v0))
    scores = (qr @ kr.transpose(-1, -2)) * (d ** -0.5)
    ref_out = scores.softmax(-1) @ vr
    ref_grads = torch.autograd.grad(ref_out, (qr, kr, vr), go.float())
    failures = []
    for name, got, ref in zip(("out", "dQ", "dK", "dV"), (out, *grads), (ref_out, *ref_grads)):
        if not bool(torch.isfinite(got).all()):
            failures.append(f"{name}_not_finite")
        elif _rel_l2(got, ref) > 5e-2:
            failures.append(f"{name}_rel_l2={_rel_l2(got, ref):.3g}")
    assert not failures, f"layout={layout} dtype={dtype} failures={failures}"


class _RmsNorm(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(torch.var(x, dim=(-1,), keepdim=True) + 1e-6) * self.weight


class _CrossAttention(torch.nn.Module):
    def __init__(self, dim=192, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = torch.nn.Linear(dim, dim, bias=True)
        self.kv = torch.nn.Linear(dim, dim * 2, bias=True)
        self.q_norm = _RmsNorm(self.head_dim)
        self.k_norm = _RmsNorm(self.head_dim)
        self.proj = torch.nn.Linear(dim, dim)

    def forward(self, x, c):
        import torch.nn.functional as F
        b, n, ch = x.shape
        l = c.shape[1]
        q = self.q(x).reshape(b, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        kv = self.kv(c).reshape(b, l, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        q, k = self.q_norm(q), self.k_norm(k)
        out = F.scaled_dot_product_attention(query=q, key=k, value=v, dropout_p=0.0, attn_mask=None)
        self.trace = (q, k, v, out)
        for tensor in self.trace:
            if tensor.requires_grad:
                tensor.retain_grad()
        return self.proj(out.permute(0, 2, 1, 3).reshape(b, n, ch))


@pytest.mark.parametrize("mode", ["default", "plain", "math"])
def test_cross_attention_backward(mode, monkeypatch):
    from contextlib import nullcontext
    from torch.nn.attention import SDPBackend, sdpa_kernel

    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", mode != "plain")
    previous = torch.get_deterministic_debug_mode()
    torch.use_deterministic_algorithms(mode != "plain")
    ctx = sdpa_kernel(SDPBackend.MATH) if mode == "math" else nullcontext()
    try:
        torch.manual_seed(42)
        layer = _CrossAttention()
        for module in layer.modules():
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                torch.nn.init.zeros_(module.bias)
        layer.cuda()
        x = torch.randn(6, 196, 192, device="cuda", requires_grad=True)
        c = torch.randn(6, 392, 192, device="cuda", requires_grad=True)
        x0, c0 = x.detach().clone(), c.detach().clone()
        with ctx:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = layer(x, c)
                loss = y.float().square().mean()
            loss.backward()
        q, k, v, out = layer.trace

        layer_ref = _CrossAttention()
        layer_ref.load_state_dict(layer.state_dict())
        layer_ref.cuda()
        x_ref, c_ref = x0.clone().requires_grad_(), c0.clone().requires_grad_()
        with sdpa_kernel(SDPBackend.MATH):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y_ref = layer_ref(x_ref, c_ref)
                loss_ref = y_ref.float().square().mean()
            loss_ref.backward()
        q_ref, k_ref, v_ref, _ = layer_ref.trace

        layer_snap = _CrossAttention()
        layer_snap.load_state_dict(layer.state_dict())
        layer_snap.cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            _ = layer_snap(x0, c0)
        qs, ks, vs, _ = layer_snap.trace

        failures = []
        for name, tensor in zip(
            ("x", "c", "Q", "K", "V", "out", "y", "dOut"), (x, c, q, k, v, out, y, out.grad)
        ):
            assert tensor is not None and torch.isfinite(tensor).all(), name
        for name, cur, snap in (("Q", q, qs), ("K", k, ks), ("V", v, vs)):
            if not torch.equal(cur, snap):
                failures.append(f"{name}_mutated")
        for name, got, ref in (
            ("dQ", q.grad, q_ref.grad), ("dK", k.grad, k_ref.grad),
            ("dV", v.grad, v_ref.grad), ("dx", x.grad, x_ref.grad), ("dc", c.grad, c_ref.grad),
        ):
            if got is None or ref is None or not bool(got.isfinite().all()):
                failures.append(f"{name}_not_finite")
            elif not torch.isfinite(ref).all():
                failures.append(f"{name}_ref_not_finite")
            elif name in ("dQ", "dK", "dV") and got.float().norm() <= max(1e-12, 1e-3 * ref.float().norm()):
                failures.append(f"{name}_zero")
            elif _rel_l2(got, ref) > 2e-2:
                failures.append(f"{name}_rel_l2={_rel_l2(got, ref):.4g}")
        assert not failures, f"cross_attention mode={mode} failures={failures}"
    finally:
        torch.set_deterministic_debug_mode(previous)
