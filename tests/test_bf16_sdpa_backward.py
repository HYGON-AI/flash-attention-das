"""BF16 SDPA backward correctness tests.

Verifies that BF16 scaled_dot_product_attention backward returns correct and
finite gradients when V is a non-contiguous view.

Run:
    pytest -v tests/test_bf16_sdpa_backward.py
"""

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


def test_bf16_cross_attention_backward_finite():
    """BF16 cross-attention with non-contiguous V view must produce finite gradients."""
    assert torch.cuda.is_available(), "SDPA BF16 regression requires an accelerator"
    torch.manual_seed(42)
    layer = _CrossAttention()
    for module in layer.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)
    layer.cuda()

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
