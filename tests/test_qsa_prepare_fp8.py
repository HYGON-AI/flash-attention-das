# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""QSA prepare: RMSNorm, rotary embeddings, compressed keys and paged KV writes."""

import pytest
import torch


def _norm_rope(x, weight, positions, table):
    x = x.float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
    x = (x * (1 + weight.float())).bfloat16().float()
    # The default (11, 11, 10) sections interleave the three position axes.
    channels = torch.arange(32, device=x.device)
    pos = positions[:, None] if positions.ndim == 1 else positions[channels % 3].T
    cos = table[pos, channels].float()[:, None]
    sin = table[pos, channels + 32].float()[:, None]
    a, b = x[..., :32], x[..., 32:64]
    return torch.cat((a * cos - b * sin, b * cos + a * sin, x[..., 64:]), -1).bfloat16()


@pytest.mark.parametrize("heads,kv_heads,dtype", [
    (16, 2, torch.float8_e5m2), (8, 1, torch.uint8), (4, 1, torch.bfloat16),
])
@pytest.mark.parametrize("mrope", [True, False])
def test_qsa_prepare_fp8(heads, kv_heads, dtype, mrope):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires a HIP device")
    from flash_attn import qsa_prepare_fp8_func

    torch.manual_seed(817)
    opts = dict(device="cuda", dtype=torch.bfloat16)

    def rand(*shape):
        return torch.randn(*shape, **opts) * 0.5

    def ids(values):
        return torch.tensor(values, device="cuda", dtype=torch.int32)

    # Request 0 completes a group using two cached keys, then a fresh group.
    # Request 1 only updates the ring. Request 2 completes a fresh group.
    logical = ids([6, 7, 8, 9, 10, 11, 0, 0, 1, 2, 3])
    n = logical.numel()
    state_slots = ids([6, 7, 4, 5, 6, 7, 8, 0, 1, 2, 3]).long()
    blocks = ids([[1], [2], [0]])
    offsets = ids([0, 6, 7, 11])
    comp_slots = ids([-1, 5, -1, -1, -1, 1, -1, -1, -1, -1, 3]).long()
    work = ids([[0, 0], [0, 1], [1, 0], [2, 0]])
    pos = logical.long()
    if mrope:
        pos = torch.stack((pos, pos + 3, pos + 7))
    angles = torch.randn(24, 32, device="cuda")
    table = torch.cat((angles.cos(), angles.sin()), -1)
    if not mrope:
        table = table.bfloat16()
    q, k = rand(n, 4, 128), rand(n, 128)
    qw, kw = rand(128), rand(128)
    mqw, mkw = rand(256), rand(256)
    q_out = torch.empty_like(q)
    state = rand(3, 4, 144 if mrope else 128)
    if mrope:
        state[..., 128:140].view(torch.int64).zero_()
        state[1, 0, 128:140].view(torch.int64).copy_(pos.new_tensor([4, 7, 11]))
    compressed = torch.zeros(2, 3, 128, **opts)
    main = rand(n, (heads + kv_heads) * 512)
    qg, mk, mv = main.view(n, -1, 256).split([2 * heads, kv_heads, kv_heads], dim=1)
    mv[0].fill_(1.03125)
    kv = torch.zeros(3, kv_heads, 4, 512, dtype=dtype, device="cuda")
    kc, vc = kv.transpose(1, 2).chunk(2, dim=-1)
    slots = torch.arange(n, 0, -1, device="cuda")
    slots[6] = -1
    scale = torch.tensor(0.275, device="cuda") if mrope else 0.275

    # Build references before the operator overwrites the history.
    groups = torch.stack((torch.cat((state[1, :2, :128], k[:2])), k[2:6], k[7:]))
    pooled = groups.float().mean(1, keepdim=True).bfloat16()
    starts = pos.new_tensor([4, 8, 0])
    if mrope:
        starts = torch.stack((starts, starts + 3, starts + 7))
    ref_comp = torch.zeros_like(compressed)
    ref_comp.view(-1, 128)[[5, 1, 3]] = _norm_rope(pooled, kw, starts, table)[:, 0]
    ref_state = state.clone()
    # The ring retains the last four keys for each request, including positions.
    # Physical blocks 0, 1, 2 belong to requests 2, 0, 1 respectively.
    keep = [7, 8, 9, 10, 2, 3, 4, 5, 6]
    ref_state.view(12, -1)[:9, :128] = k[keep]
    if mrope:
        ref_state.view(12, -1)[:9, 128:140].view(torch.int64).copy_(pos[:, keep].T)

    def run():
        return qsa_prepare_fp8_func(
            q, k, pos, table, qw, kw, 1e-6, q_out, state,
            state_slots, blocks, offsets, logical, compressed, comp_slots, work,
            cache_has_rope_pos=mrope, mrope_section=(11, 11, 10) if mrope else None,
            main_qkv=main, main_q_norm_weight=mqw, main_k_norm_weight=mkw, main_eps=1e-6,
            main_k_cache=kc, main_v_cache=vc, main_slot_mapping=slots,
            main_k_scale=0.5, main_v_scale=scale,
        )

    main_q, gate = run()
    torch.testing.assert_close(gate, qg[:, 1::2], atol=0, rtol=0)
    assert torch.equal(state.view(torch.uint8), ref_state.view(torch.uint8))
    for actual, ref in (
        (q_out, _norm_rope(q, qw, pos, table)),
        (main_q, _norm_rope(qg[:, ::2], mqw, pos, table)),
        (compressed, ref_comp),
    ):
        torch.testing.assert_close(actual, ref, atol=0.001, rtol=0.01)

    def check_cache(cache, values, divisor):
        expected = torch.zeros_like(cache, dtype=torch.bfloat16)
        live = slots[slots >= 0]
        expected[live // 4, live % 4] = values[slots >= 0]
        if dtype == torch.bfloat16:
            torch.testing.assert_close(cache, expected, atol=0.001, rtol=0.01)
        else:
            inv = torch.as_tensor(divisor, device="cuda", dtype=torch.float32).reciprocal()
            quantized = (expected.float() * inv).to(torch.float8_e5m2)
            assert torch.equal(cache.view(torch.uint8), quantized.view(torch.uint8))

    check_cache(kc, _norm_rope(mk, mkw, pos, table), 0.5)
    check_cache(vc, mv, scale)
    if mrope and dtype == torch.float8_e5m2:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        scale.fill_(0.5)
        graph.replay()
        check_cache(vc, mv, scale)


@pytest.mark.parametrize("heads,kv_heads", [(16, 2), (8, 1), (4, 1)])
@pytest.mark.parametrize("warm", [False, True], ids=["handoff", "local"])
def test_qsa_prepare_rope_history(heads, kv_heads, warm):
    """A 1-D decode can finish a group whose first token used three RoPE axes."""
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires a HIP device")
    from flash_attn import qsa_prepare_fp8_func

    torch.manual_seed(1019)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda") * 0.25

    def ids(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    # Requests 0 and 1 have identical K and suffix positions but different first axes.
    first = ids([[32, 32, 32], [31, 31, 32], [42, 42, 42], [0, 35, 63]]).long()
    second = ids([[33, 33, 33], [33, 33, 33], [43, 43, 43], [9, 23, 8]]).long()
    prefix = torch.stack((first, second), 1)
    suffix = ids([34, 35, 34, 35, 44, 45, 24, 25]).long()
    blocks = ids([3, 1, 4, 2])
    slots = (blocks.long()[:, None] * 8 + ids([0, 1])).flatten()
    starts, before, after = ids([0, 2, 4, 6, 8]), ids([32, 33] * 4), ids([34, 35] * 4)
    writes = ids([[-1, i * 16 + 8] for i in range(4)]).long().flatten()
    work = ids([[i, 0] for i in range(4)])
    state = rand(5, 8, 1, 140)
    tails = state[..., 128:].view(torch.int64)
    compressed = rand(4, 16, 1, 128)
    out = compressed[:, 8]
    kv = torch.zeros(2, 4, 64, kv_heads, 256, device="cuda", dtype=torch.uint8)
    table, qw, kw = rand(64, 64), rand(128), rand(128)
    q, k, qout = rand(8, 4, 128), rand(8, 128), rand(8, 4, 128)
    k[2:4].copy_(k[:2])
    main = dict(main_qkv=rand(8, (heads + kv_heads) * 512), main_eps=1e-6,
                main_q_norm_weight=rand(256), main_k_norm_weight=rand(256),
                main_k_cache=kv[0], main_v_cache=kv[1], main_slot_mapping=slots)
    flag = ids(1)

    def run(pos, logical, state_slots, valid=None):
        qsa_prepare_fp8_func(q, k, pos, table, qw, kw, 1e-6, qout, state, state_slots,
                             blocks[:, None], starts, logical, compressed, writes, work,
                             **main, rope_valid=valid)

    if warm:
        run(prefix.reshape(-1, 3).T, before, slots)
    else:
        # Simulate a cache received from another worker without a local copy.
        state[blocks, :2, 0, :128] = k.view(4, 2, 128)
        tails[blocks, :2, 0] = prefix

    decode = (suffix, after, slots + 2)
    run(*decode, flag)
    clean = out.clone()
    pooled = k.view(4, 2, 128).float().mean(1, keepdim=True).bfloat16()
    torch.testing.assert_close(clean, _norm_rope(pooled, kw, first.T, table), atol=0.001, rtol=0.01)
    assert flag.item() == 1 and not torch.equal(clean[0], clean[1])

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(*decode)
    bad = [-(1 << 62), -29, -7]
    tails[blocks, 0, 0] = suffix.new_tensor([bad, bad, [42, 64, 42], [0, 35, 1 << 62]])
    out.fill_(5)
    graph.replay()
    if warm:
        assert torch.equal(out, clean)
    else:
        # The same visible inputs admit both a text and a visual prefix.
        # Estimating the text position cannot recover both answers.
        assert torch.equal(out[:2], clean[:1].expand_as(out[:2]))
        assert out[2:].count_nonzero().item() == 0
    out.fill_(5)
    run(*decode, flag)
    assert flag.item() == int(warm)

    if warm:
        assert torch.equal(out, clean)
        # A changed K in either historical row disqualifies the local copy.
        for row in (0, 1):
            state[3, row, 0, 127] = 7
            state[3, 2:4].zero_()
            flag.fill_(1)
            out.fill_(5)
            run(*decode, flag)
            assert flag.item() == 0 and out[0].count_nonzero().item() == 0
            assert torch.equal(out[1:], clean[1:])
            assert torch.equal(state[3, 2:4, 0, :128], k[:2])
            assert torch.equal(tails[3, 2:4, 0], suffix[:2, None].expand(2, 3))
            state[3, row, 0, 127] = k[row, 127]

    tails[blocks, 0, 0] = first
    run(*decode, flag)
    assert flag.item() == 0 and torch.equal(out, clean)  # Previous failure stays visible.
    flag.fill_(1)
    blocks[0] = -1
    out.fill_(5)
    run(*decode, flag)
    assert flag.item() == 0 and out[0].count_nonzero().item() == 0
    assert torch.equal(out[1:], clean[1:])

    # An invalid current position must not replace the ring key or its coordinates.
    blocks[0] = 3
    flag.fill_(1)
    suffix[0] = -1
    saved = state[3, 2].clone()
    k[0].fill_(2)
    run(*decode, flag)
    assert flag.item() == 0
    assert torch.equal(state[3, 2].view(torch.uint8), saved.view(torch.uint8))
    with pytest.raises(RuntimeError, match="single int32"):
        run(*decode, flag.long())
