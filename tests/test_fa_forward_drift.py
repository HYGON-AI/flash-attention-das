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
