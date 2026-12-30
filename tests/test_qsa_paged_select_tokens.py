"""Public QSA selector: logical block ranking, causal tail, padding and graph replay."""

import pytest
import torch


@pytest.fixture(scope="module")
def select():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip(
            "QSA paged selector requires a visible HYGON HIP accelerator; "
            "CPU-only and CUDA-only hosts cannot execute this path"
        )
    from flash_attn import qsa_paged_select_tokens_func

    return qsa_paged_select_tokens_func


def inputs(page_size, pages, requests, positions, lengths):
    # Encode each physical slot into two exact BF16 values. Even queries rank
    # larger physical IDs first, odd queries rank smaller ones first. The CPU
    # oracle can therefore predict the exact cutoff without GPU score rounding.
    table = torch.tensor(pages, dtype=torch.int32)
    nphysical = int(table.max()) + 1
    slots = torch.arange(nphysical * page_size)
    keys = torch.zeros(nphysical * page_size, 128, dtype=torch.bfloat16)
    for start, rank in ((0, slots), (2, len(slots) - 1 - slots)):
        keys[:, start] = rank // 128
        keys[:, start + 1] = (rank % 128) / 128
    keys = keys.view(nphysical, page_size, 1, 128)
    q = torch.zeros(len(requests), 4, 128, dtype=torch.bfloat16)
    q[::2, :, :2] = 1
    q[1::2, :, 2:4] = 1
    metadata = (table, torch.tensor(requests, dtype=torch.int32),
                torch.tensor(positions, dtype=torch.int64), torch.tensor(lengths, dtype=torch.int32))
    return tuple(x.cuda() for x in (q, keys, *metadata))


def check_indices(result, args, token_topk, ratio, *, unique_scores=True, rows_to_check=None):
    _, keys, table, requests, positions, lengths = args
    assert result.device == keys.device and result.dtype == torch.int32
    assert result.shape == (len(requests), token_topk + ratio - 1)
    page_size = keys.size(1)
    table, requests, positions, lengths = (x.cpu() for x in (table, requests, positions, lengths))
    result = result.cpu()
    if rows_to_check is None:
        rows_to_check = range(len(requests))
    for i in rows_to_check:
        row = result[i]
        req, pos = int(requests[i]), int(positions[i])
        if not (0 <= req < len(lengths)) or pos < 0:
            assert torch.all(row == -1)
            continue
        length = int(lengths[req])
        visible = min(length, pos + 1) // ratio
        count = min(visible, token_topk // ratio)
        groups = row[:count * ratio].reshape(count, ratio)
        blocks = groups[:, 0].long() // ratio
        assert len(blocks.unique()) == count
        assert torch.all((blocks >= 0) & (blocks < visible))
        torch.testing.assert_close(groups.long(), blocks[:, None] * ratio + torch.arange(ratio))

        if unique_scores:
            logical = torch.arange(visible)
            page_ids = table[req, logical // page_size].long()
            good = (page_ids >= 0) & (page_ids < keys.size(0))
            logical, page_ids = logical[good], page_ids[good]
            physical = page_ids * page_size + logical % page_size
            winners = logical[physical.argsort(descending=i % 2 == 0)][:count]
            # Masked pages score -inf. If there are too few finite scores, the
            # remaining IDs may be any distinct members of the visible prefix.
            assert torch.isin(winners, blocks).all()
        end = count * ratio
        start_tail = ((pos + 1) // ratio) * ratio
        tail = torch.tensor(list(range(start_tail, min(pos + 1, length))), dtype=torch.int32)
        torch.testing.assert_close(row[end:end + len(tail)], tail)
        assert torch.all(row[end + len(tail):] == -1)


@pytest.mark.parametrize("topk,ratio,page_size", [(2048, 4, 800), (8, 2, 5), (9, 3, 5), (16, 8, 4)])
@pytest.mark.parametrize("max_bound", [False, True])
def test_requests_tail_padding_and_page_permutation(select, topk, ratio, page_size, max_bound):
    lengths = [2 * page_size * ratio - 1, 2 * page_size * ratio - 3]
    pos = [0, ratio - 2, ratio - 1, lengths[0] - 3, lengths[1] - 1, -1, 5, 8]
    args = inputs(page_size, [[2, 0], [1, 3]], [0, 0, 1, 0, 1, 1, -1, 3], pos, lengths)
    out = torch.full((len(pos), topk + ratio - 1), -777, device="cuda", dtype=torch.int32)
    returned = select(*args, topk, ratio, out=out, max_seq_len=max(lengths) if max_bound else None)
    assert returned.data_ptr() == out.data_ptr()
    check_indices(returned, args, topk, ratio)


@pytest.mark.parametrize("empty", [False, True])
def test_fewer_blocks_than_requested(select, empty):
    args = inputs(3, [[0]], [] if empty else [0, 0], [] if empty else [1, 10], [11])
    check_indices(select(*args), args, 2048, 4)


def test_strided_inputs_and_chunking(select):
    rows = 164
    args = list(inputs(800, [[2, 0, 1], [1, 2, 0]], [i % 2 for i in range(rows)],
                       [7100 + i for i in range(rows)], [7800, 7812]))
    for i in (0, 1, 2):
        x = args[i]
        storage = x.new_empty(x.shape[:-1] + (x.shape[-1] * 2,))
        view = storage[..., ::2]
        view.copy_(x)
        args[i] = view
    # 1 MiB of FP32 scores at this width fits fewer than 164 rows.
    check_indices(select(*args, workspace_mib=1, score_scale=2.0), args, 2048, 4)


def test_page800_multi_request_score_dispatch(select):
    # A 16-query packet straddles requests at row 251. 11 pages and 513
    # queries exercise the long gfx936 multi-request MQA and radix selector.
    ids = [7, 1, 3, 0, 10, 4, 8, 2, 6, 9, 5]
    req = [0] * 251 + [1] * 262
    args = inputs(800, [ids, ids[::-1]], req, range(32400, 32400 + len(req)), [35000, 35100])
    result = select(*args, max_seq_len=35100)
    check_indices(result, args, 2048, 4, rows_to_check=[0, 15, 16, 249, 250, 251, 252, 255, 256, 512])


@pytest.mark.parametrize("page,rows", [
    (536, 127), (536, 128), (536, 193), (530, 193), (544, 193),
    pytest.param(536, 129, id="size_ext-p536-r129"),
    pytest.param(530, 255, id="size_ext-p530-r255"),
    pytest.param(530, 256, id="size_ext-p530-r256"),
    pytest.param(530, 257, id="size_ext-p530-r257"),
    pytest.param(544, 127, id="size_ext-p544-r127"),
    pytest.param(544, 128, id="size_ext-p544-r128"),
    pytest.param(544, 129, id="size_ext-p544-r129"),
])
def test_prefill_runtime_page_boundaries(select, page, rows):
    # A 16-column score tile can cross two unrelated physical pages.
    # 536 splits it 8+8, 530 splits it 2+14, and 544 is aligned.
    pages = [8, 2, 4, 12, 0, 7, 10, 11, 6, 1, 14, 3, 13, 5, 15, 9]
    length = len(pages) * page * 4 - 1
    # The boundary at row 73 cuts across a 64-row group and a 16-row subgroup.
    requests = [int(i >= 73) for i in range(rows)]
    positions = [length - 1 - i % 4 for i in range(rows)]
    positions[:4] = [4 * page + delta for delta in (-1, 0, 3, 4)]
    args = inputs(page, [pages, pages[::-1]], requests, positions, [length, length])
    result = select(*args)
    check_indices(result, args, 2048, 4)
    ordered = select(*args, deterministic=True)
    torch.testing.assert_close(ordered, result.sort(dim=1, descending=True).values)


@pytest.mark.parametrize("page", [16, 800, 3200])
@pytest.mark.parametrize("batch", [
    1, 3, 16, 33,
    pytest.param(2, id="size_ext-b2"), pytest.param(8, id="size_ext-b8"),
])
def test_prefill_aligned_pages(select, page, batch):
    # Three requests cut packets at rows 43 and 86. Larger batches exercise
    # both column schedules on 33 four-row groups, with a partial stripe.
    rows = 129
    width = (8192 + page - 1) // page
    length = width * page * 4
    tables = [[(i + b) % width for i in range(width)] for b in range(batch)]
    req = [i * batch // rows for i in range(rows)]
    positions = [length - 1 - i % 4 for i in range(rows)]
    args = inputs(page, tables, req, positions, [length] * batch)
    check_indices(select(*args), args, 2048, 4)
    if batch > 1:
        args[3].copy_(torch.arange(rows, device=args[3].device) % batch)
        check_indices(select(*args), args, 2048, 4)


def test_prefill_runtime_page_scores(select):
    from flash_attn.flash_attn_interface import _mqa_paged_score_func

    page, rows = 536, 129
    pages = [8, 2, 4, 12, 0, 7, 10, 11, 6, 1, 14, 3, 13, 5, 15, 9]
    length = len(pages) * page * 4
    positions = [length - 1] * rows
    positions[:4] = [4 * page + delta for delta in (-1, 0, 3, 4)]
    args = inputs(page, [pages], [0] * rows, positions, [length])
    args[2][0, 3] = -1
    scores, visible = _mqa_paged_score_func(*args, 4, num_columns=8193, score_scale=1.0)
    expected_counts = (args[4] + 1) // 4
    torch.testing.assert_close(visible, expected_counts.int())
    # Check both sides of the first crossing, a hole and a partial final tile.
    cols = torch.tensor([527, 528, 535, 536, 537, 543, 3 * page, 8192])
    physical = args[2].cpu()[0, cols // page].long()
    keys = args[1].cpu()[physical.clamp_min(0), cols % page, 0].float()
    expected = (args[0].cpu().float() @ keys.T).relu().sum(1)
    expected.masked_fill_((physical < 0) | (cols >= expected_counts.cpu()[:, None]), -torch.inf)
    torch.testing.assert_close(scores.cpu()[:, cols], expected, rtol=0, atol=0)


def test_prefill_runtime_page_replay(select):
    # One captured graph must handle both shared K and mixed requests.
    rows, page = 193, 536
    pages = list(range(16))
    length = len(pages) * page * 4
    args = inputs(page, [pages, pages[::-1]], [0] * rows, [length - 1] * rows, [length] * 2)
    out = torch.empty((rows, 2051), dtype=torch.int32, device=args[0].device)
    select(*args, out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        select(*args, out=out)
    for group in (1, 64, 73, rows):
        args[3].copy_(torch.arange(rows, device=out.device) // group % 2)
        out.fill_(-1)
        graph.replay()
        check_indices(out, args, 2048, 4, rows_to_check=[0, 1, 63, 64, 72, 73, 127, 128, 192])


def test_equal_scores_choose_legal_visible_groups(select):
    # 3000+ identical visible logits overflow the radix final-sort scratch.
    args = inputs(800, [[1, 0, 3, 2, 4]], [0, 0, 0], [2093, 12078, 15602], [16000])
    args[0].zero_()
    check_indices(select(*args), args, 2048, 4, unique_scores=False)


def test_radix_refines_scores_in_the_same_fp16_bin(select):
    blocks = 4096
    args = inputs(512, [list(range(8))], [0] * 4, [blocks * 4 - 1] * 4, [blocks * 4])
    q, keys = args[:2]
    q.zero_()
    q[:, :, 0] = 1
    q[:, :, 1] = 2**-22
    k = keys.view(blocks, 128)
    k.zero_()
    k[:, 0] = 1
    k[::6, 1] = 1
    # All 4096 FP32 scores round to the same FP16 value. The 683 elevated
    # keys share the maximum FP32 score. Each of the 512 winners must be one
    # of these, regardless of the order or tie-break among them.
    for _ in range(3):
        result = select(*args, score_scale=1.0)
        check_indices(result, args, 2048, 4, unique_scores=False)
        assert torch.all((result[:, :2048:4] // 4) % 6 == 0)


@pytest.mark.parametrize("topk,ratio", [(2048, 4), (512, 1), (8, 1)])
def test_extreme_query_positions(select, topk, ratio):
    limit = torch.iinfo(torch.int64)
    # INT64_MAX would overflow position + 1 with ratio=1. Row 0 must select
    # the best K blocks within its length; row 1 must include every short
    # request block; a negative sentinel on row 2 writes only padding.
    lengths = [max(800, topk + ratio * 10), 7]
    args = inputs(800, [[1, 0], [0, 1]], [0, 1, 0], [limit.max, limit.max, limit.min], lengths)
    out = select(*args, topk, ratio)
    check_indices(out, args, topk, ratio)
    if ratio == 1:
        torch.testing.assert_close(out[1, :7].cpu(), torch.arange(7, dtype=torch.int32))
        assert torch.all(out[1, 7:] == -1)


def test_invalid_pages_cannot_displace_finite_scores(select):
    args = inputs(128, [[2, -1, -1, -1, -1, 0]], [0, 0], [3001, 2872], [3069])
    check_indices(select(*args), args, 2048, 4)


def test_graph_replays_new_positions_and_page_table(select):
    args = inputs(800, [[0, 1], [1, 0]], [0, 1], [4423, 5101], [5500, 5600])
    out = torch.empty((2, 2051), device="cuda", dtype=torch.int32)
    select(*args, max_seq_len=5600, out=out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        select(*args, max_seq_len=5600, out=out)
    graph.replay()
    check_indices(out, args, 2048, 4)
    before = out.clone()
    args[2].copy_(args[2].flip([1]))
    args[4].copy_(torch.tensor([7, 5520], dtype=torch.int64, device="cuda"))
    out.fill_(-777)
    graph.replay()
    check_indices(out, args, 2048, 4)
    assert not torch.equal(before, out)


def test_rejects_malformed_or_aliased_output(select):
    args = list(inputs(8, [[0]], [0], [25], [28]))
    with pytest.raises((ValueError, RuntimeError)):
        select(*args, out=torch.empty((1, 2051), device="cuda", dtype=torch.float))
    shared = torch.zeros(2051, dtype=torch.int32, device="cuda")
    args[2] = shared[:1].view(1, 1)
    with pytest.raises((ValueError, RuntimeError)):
        select(*args, out=shared.view(1, -1))



def test_graph_replay_grows_past_capture_length(select):
    # Decode first fits entirely. Mixed replay must rank >512 groups from the
    # same static page table and observe the new request mapping and lengths.
    args = inputs(800, [[2, 0, 1], [1, 2, 0]], [0, 1, 1, 0], [6, 9, 10, 7], [8, 11])
    out = torch.empty((4, 2051), dtype=torch.int32, device="cuda")
    select(*args, out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        select(*args, out=out)
    graph.replay()
    check_indices(out, args, 2048, 4)
    args[2].copy_(args[2].flip([1]))
    args[3].copy_(args[3].new_tensor([1, 0, 0, 1]))
    args[4].copy_(args[4].new_tensor([8911, 8498, 8499, 8912]))
    args[5].copy_(args[5].new_tensor([8500, 8913]))
    out.fill_(-777)
    graph.replay()
    check_indices(out, args, 2048, 4)


def test_decode_cutoff_ties_at_batch_boundary(select):
    # 500 +inf scores and 32 equal finite scores straddle Top-512.
    # Both dispatches must return every +inf and exactly 12 distinct ties.
    dev = "cuda"
    keys = torch.zeros((1, 1024, 1, 1), dtype=torch.bfloat16, device=dev)
    keys[0, :500] = torch.inf
    keys[0, 500:532] = 5
    q = torch.ones((65, 1, 1), dtype=torch.bfloat16, device=dev)
    table = torch.zeros((1, 1), dtype=torch.int32, device=dev)
    req = torch.zeros(65, dtype=torch.int32, device=dev)
    positions = torch.full((65,), 4098, dtype=torch.int64, device=dev)
    lengths = torch.tensor([4099], dtype=torch.int32, device=dev)
    for rows in (64, 65):
        out = select(q[:rows], keys, table, req[:rows], positions[:rows], lengths)
        groups = out[:, :2048:4].sort(dim=1).values // 4
        assert torch.all(groups[:, :500] == torch.arange(500, device=dev))
        assert torch.all((groups[:, 500:] >= 500) & (groups[:, 500:] < 532))
        assert torch.all(groups[:, 1:] > groups[:, :-1])
        assert torch.all(out[:, -3:] == torch.arange(4096, 4099, device=dev))


@pytest.mark.parametrize("rows", [64, 513])
def test_long_prefill_graph_reuses_scores_after_short_prefix(select, rows):
    # A live-prefix selector can leave the unused score suffix uninitialized.
    # Replaying a wider prefix must recompute every score that becomes visible.
    pages = [7, 1, 3, 0, 10, 4, 8, 2, 6, 9, 5]
    requests = [0] * rows if rows == 64 else [i % 2 for i in range(rows)]
    tables = [pages] if rows == 64 else [pages, pages[::-1]]
    args = inputs(800, tables, requests, [0] * rows, [1] * len(tables))
    out = torch.empty((rows, 2051), dtype=torch.int32, device=args[0].device)
    select(*args, out=out, workspace_mib=8)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        select(*args, out=out, workspace_mib=8)
    for length in (37, 34998, 255, 34003):
        args[4].fill_(length - 1)
        args[5].fill_(length)
        out.fill_(-777)
        graph.replay()
        check_indices(out, args, 2048, 4, rows_to_check=[0, 1, 15, 16, rows - 2, rows - 1])


def _deterministic_inputs(scores, rows, page_size, ratio=4):
    length = len(scores) * ratio + ratio - 1
    pages = (len(scores) + page_size - 1) // page_size
    slots = torch.zeros((pages, page_size, 1, 128), dtype=torch.bfloat16)
    slots.view(-1, 128)[:len(scores), 0] = 1
    slots.view(-1, 128)[:len(scores), 1] = scores
    keys = slots.flip(0).cuda()
    table = torch.arange(pages - 1, -1, -1, dtype=torch.int32, device="cuda")[None]
    q = torch.zeros((rows, 4, 128), dtype=torch.bfloat16, device="cuda")
    q[:, :, :2] = 1
    return (
        q, keys, table, torch.zeros(rows, dtype=torch.int32, device="cuda"),
        torch.full((rows,), length - 1, dtype=torch.int64, device="cuda"),
        torch.tensor([length], dtype=torch.int32, device="cuda"),
    )


def _deterministic_expected(scores, length, top, ratio):
    complete, tail = divmod(length, ratio)
    # Start from descending IDs. Stable FP32 sorting keeps this order for ties.
    group_ids = torch.arange(complete - 1, -1, -1, dtype=torch.int32)
    order = scores[:complete].flip(0).argsort(descending=True, stable=True)
    groups = group_ids[order[:top]].sort(descending=True).values
    tokens = (groups[:, None] * ratio + torch.arange(ratio - 1, -1, -1, dtype=torch.int32)).flatten()
    output = torch.full((top * ratio + ratio - 1,), -1, dtype=torch.int32)
    output[:tail] = torch.arange(length - 1, length - 1 - tail, -1, dtype=torch.int32)
    output[tail:tail + len(tokens)] = tokens
    return output


@pytest.mark.parametrize("groups,rows,page,top,ratio", [
    (512, 1, 16, 512, 4),   # Everything visible fits.
    (513, 1, 16, 512, 4),   # Decode with a cutoff tie.
    (513, 65, 16, 512, 4),  # Short prefill with a cutoff tie.
    (8193, 65, 800, 512, 4),  # Long prefill.
    (62500, 1, 16, 512, 4),   # Oversized cutoff bucket.
    (513, 1, 16, 31, 3),     # Generic K and compression ratio.
    pytest.param(511, 1, 16, 512, 4, id="size_ext-g511-r1"),
    pytest.param(513, 63, 16, 512, 4, id="size_ext-g513-r63"),
    pytest.param(513, 64, 16, 512, 4, id="size_ext-g513-r64"),
    pytest.param(8191, 65, 800, 512, 4, id="size_ext-g8191-r65"),
    pytest.param(8192, 65, 800, 512, 4, id="size_ext-g8192-r65"),
    pytest.param(513, 1, 32, 31, 1, id="size_ext_more-g513-r1-p32-top31"),
    pytest.param(513, 1, 32, 32, 1, id="size_ext_more-g513-r1-p32-top32"),
    pytest.param(513, 1, 32, 33, 1, id="size_ext_more-g513-r1-p32-top33"),
    pytest.param(1025, 17, 64, 127, 1, id="size_ext_more-g1025-r17-p64-top127"),
    pytest.param(1025, 17, 64, 128, 1, id="size_ext_more-g1025-r17-p64-top128"),
    pytest.param(1025, 17, 64, 129, 1, id="size_ext_more-g1025-r17-p64-top129"),
    pytest.param(2049, 33, 128, 511, 1, id="size_ext_more-g2049-r33-p128-top511"),
    pytest.param(2049, 33, 128, 512, 1, id="size_ext_more-g2049-r33-p128-top512"),
    pytest.param(2049, 33, 128, 513, 1, id="size_ext_more-g2049-r33-p128-top513"),
])
def test_deterministic_cutoff_and_token_order(select, groups, rows, page, top, ratio):
    scores = torch.zeros(groups)
    if groups > 2048:
        # Some groups at low IDs must outrank every tied high-ID group even
        # though their BF16 operands differ by much less than one FP16 score ULP.
        scores[2:96:3] = 2**-14
    args = _deterministic_inputs(scores, rows, page, ratio)
    length = groups * ratio + ratio - 1
    expected = _deterministic_expected(scores, length, top, ratio).expand(rows, -1)
    width = expected.size(1)
    storage = torch.full((rows * width + 128,), -123456, dtype=torch.int32, device="cuda")
    out = storage[64:-64].view(rows, width)
    for bound in (None, length):
        actual = select(*args, top * ratio, ratio, out=out, max_seq_len=bound, deterministic=True)
        assert actual is out
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    assert torch.all(storage[:64] == -123456)
    assert torch.all(storage[-64:] == -123456)


def test_deterministic_graph_and_batch(select):
    scores = torch.full((513,), 0.5)
    scores[0] = scores[-1] = 0
    args = list(_deterministic_inputs(scores, 3, 16))
    q, keys, table, owner, positions, lengths = args
    out = torch.empty((3, 2051), device="cuda", dtype=torch.int32)
    select(*args, out=out, deterministic=True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        select(*args, out=out, deterministic=True)

    for length in (2054, 2051, 507, 2054):
        lengths.fill_(length)
        positions.fill_(length - 1)
        positions[1] = -1
        expected = _deterministic_expected(scores, length, 512, 4)
        graph.replay()
        torch.testing.assert_close(out[0].cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(out[2].cpu(), expected, rtol=0, atol=0)
        assert torch.all(out[1] == -1)
        # Compare a one-row call with a different physical page assignment.
        single = select(q[:1], keys.flip(0), table.flip(1), owner[:1],
                        positions[:1], lengths, deterministic=True)
        torch.testing.assert_close(single[0].cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("rows,blocks,tied", [
    (7, 8192, False), (8, 8191, False), (8, 8192, False), (9, 8193, False),
    (64, 16385, True), (96, 17003, False), (97, 17003, False),
    pytest.param(31, 8191, False, id="size_ext_more-r31-blocks8191"),
    pytest.param(32, 8192, False, id="size_ext_more-r32-blocks8192"),
    pytest.param(33, 8193, False, id="size_ext_more-r33-blocks8193"),
    pytest.param(63, 16383, True, id="size_ext_more-r63-blocks16383"),
    pytest.param(64, 16384, True, id="size_ext_more-r64-blocks16384"),
    pytest.param(65, 16385, True, id="size_ext_more-r65-blocks16385"),
])
def test_grouped_decode_boundaries(select, rows, blocks, tied):
    # Grouped decode covers 8..96 rows and >=8192 columns on gfx936.
    # Mix short and long prefixes, interleave requests and reverse the physical pages.
    lengths = [blocks * 4, blocks * 4 - 5]
    requests = [i % 2 for i in range(rows)]
    positions = [lengths[r] - 1 - i % 19 for i, r in enumerate(requests)]
    positions[0] = 16
    args = inputs((blocks + 1) // 2, [[0, 1], [1, 0]], requests, positions, lengths)
    if tied:
        # More than 16K identical candidates must still give distinct, visible groups.
        args[0].zero_()
    result = select(*args, max_seq_len=max(lengths))
    check_indices(result, args, 2048, 4, unique_scores=not tied)


@pytest.mark.parametrize("page", [512, 536, 544, 800, 1024])
def test_prefill_short_packet_tail(select, page):
    # A mixed 16-row packet, a partial final packet and fewer than 8192 columns.
    rows, length = 529, 4 * 4896 + 3
    pages = list(range((length + 4 * page - 1) // (4 * page)))
    requests = [int(i >= 73) for i in range(rows)]
    positions = [length - 1 - i % 4 for i in range(rows)]
    args = inputs(page, [pages, pages[::-1]], requests, positions, [length] * 2)
    ids = select(*args, max_seq_len=length)
    check_indices(ids, args, 2048, 4, rows_to_check=[0, 72, 73, 74, 511, 512, 528])
    ordered = select(*args, max_seq_len=length, deterministic=True)
    torch.testing.assert_close(ordered, ids.sort(dim=1, descending=True).values)


# ============================================================================
# Expanded parameter-matrix tests
# Matrix focus: head_dim {4..512}, nheads {1..128}, page_size {1..257},
#               topk/ratio combinations, boundary positions (length 63/64),
#               invalid pages/requests/positions, empty queries, deterministic
#               repeat, out writeback/workspace, cross-dimension combinations,
#               error paths with exact RuntimeError messages.
# ============================================================================

def _exp_qsa_inputs(head_dim, nheads, page_size, pages, requests, positions, lengths):
    table = torch.tensor(pages, dtype=torch.int32)
    nphysical = int(table.max()) + 1 if table.numel() else 0
    slots = torch.arange(nphysical * page_size)
    keys = torch.zeros(nphysical * page_size, head_dim, dtype=torch.bfloat16)
    for start, rank in ((0, slots), (2, len(slots) - 1 - slots)):
        keys[:, start] = rank // 128
        keys[:, start + 1] = (rank % 128) / 128
    keys = keys.view(nphysical, page_size, 1, head_dim)
    q = torch.zeros(len(requests), nheads, head_dim, dtype=torch.bfloat16)
    q[::2, :, :2] = 1
    q[1::2, :, 2:4] = 1
    metadata = (table, torch.tensor(requests, dtype=torch.int32),
                torch.tensor(positions, dtype=torch.int64), torch.tensor(lengths, dtype=torch.int32))
    return tuple(x.cuda() for x in (q, keys, *metadata))


@pytest.mark.parametrize("d", [4, 8, 16, 32, 64, 96, 128, 160, 192, 256, 384, 512])
def test_exp_qsa_head_dim_matrix(select, d):
    pos = [0, 1, 2, 5, 10, 17, 31, 62]
    args = _exp_qsa_inputs(
        head_dim=d, nheads=4, page_size=16, pages=[[2, 0], [1, 3]],
        requests=[0, 0, 1, 0, 1, 1, 0, 0], positions=pos, lengths=[63, 63],
    )
    res = select(*args, 8, 2)
    check_indices(res, args, 8, 2)


@pytest.mark.parametrize("h", [1, 2, 3, 5, 7, 8, 16, 33, 64, 65, 96, 128])
def test_exp_qsa_nheads_matrix(select, h):
    pos = [0, 1, 2, 5, 10, 17, 31, 62]
    args = _exp_qsa_inputs(
        head_dim=128, nheads=h, page_size=16, pages=[[2, 0], [1, 3]],
        requests=[0, 0, 1, 0, 1, 1, 0, 0], positions=pos, lengths=[63, 63],
    )
    res = select(*args, 8, 2)
    check_indices(res, args, 8, 2)


@pytest.mark.parametrize(
    "page", [1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 31, 32, 33, 63, 64, 65,
             127, 128, 129, 193, 255, 256, 257],
)
def test_exp_qsa_page_size_matrix(select, page):
    ratio = 4
    length = 2 * page * ratio - 1
    pos = [0, ratio - 2, ratio - 1, length - 3, length - 1]
    args = _exp_qsa_inputs(
        head_dim=128, nheads=4, page_size=page, pages=[[2, 0], [1, 3]],
        requests=[0, 0, 1, 0, 1], positions=pos, lengths=[length, length],
    )
    res = select(*args, 8, ratio)
    check_indices(res, args, 8, ratio)


@pytest.mark.parametrize(
    "ratio,topk",
    [
        (1, 1), (1, 4), (1, 512), (1, 2048),
        (2, 2), (2, 8), (2, 64),
        (3, 3), (3, 9), (3, 24),
        (4, 4), (4, 16), (4, 40), (4, 2048),
        (8, 8), (8, 32),
        (16, 16), (16, 48),
    ],
)
def test_exp_qsa_topk_ratio_matrix(select, ratio, topk):
    page = 4
    length = 10 * ratio + ratio - 1
    pos = [0, ratio - 1, ratio, 5 * ratio, length - 1, length - 2]
    args = _exp_qsa_inputs(
        head_dim=128, nheads=4, page_size=page, pages=[[1, 0, 2]],
        requests=[0] * 6, positions=pos, lengths=[length],
    )
    res = select(*args, topk, ratio)
    check_indices(res, args, topk, ratio)


@pytest.mark.parametrize(
    "length,pos",
    [
        (length, pos)
        for length in (63, 64)
        for pos in (0, 1, 2, 3, length - 1, length, length + 1, length + 100)
    ],
)
def test_exp_qsa_boundary_positions(select, length, pos):
    ratio = 2
    args = _exp_qsa_inputs(
        head_dim=128, nheads=4, page_size=16, pages=[[2, 0], [1, 3]],
        requests=[0, 0], positions=[pos, pos], lengths=[length, length],
    )
    res = select(*args, 8, ratio)
    check_indices(res, args, 8, ratio)


@pytest.mark.parametrize("length", [64 * 4 - 1, 20 * 4])
def test_exp_qsa_invalid_pages_masked(select, length):
    ratio = 4
    pos = [0, length - 1]
    args = _exp_qsa_inputs(
        head_dim=128, nheads=4, page_size=16,
        pages=[[2, -1, -2, 0], [0, 1, -2, 2]],
        requests=[0, 0], positions=pos, lengths=[length, length],
    )
    res = select(*args, 32, ratio)
    check_indices(res, args, 32, ratio, unique_scores=False)


def test_exp_qsa_invalid_requests_and_negative_position(select):
    args = _exp_qsa_inputs(
        head_dim=128, nheads=4, page_size=16, pages=[[2, 0], [1, 3]],
        requests=[0, -1, 2, 1, 0], positions=[5, 5, 5, 5, -1],
        lengths=[63, 63],
    )
    res = select(*args, 8, 2)
    check_indices(res, args, 8, 2)
    assert torch.all(res[1] == -1) and torch.all(res[2] == -1)
    assert torch.all(res[4] == -1)


def test_exp_qsa_empty_queries(select):
    args = _exp_qsa_inputs(
        head_dim=256, nheads=8, page_size=16, pages=[[2, 0], [1, 3]],
        requests=[], positions=[], lengths=[63, 63],
    )
    res = select(*args, 8, 2)
    assert res.shape == (0, 9) and res.dtype == torch.int32
    check_indices(res, args, 8, 2)


def test_exp_qsa_deterministic_repeat(select):
    pos = [0, 1, 2, 5, 10, 17, 31, 62]
    args = _exp_qsa_inputs(
        head_dim=128, nheads=4, page_size=16, pages=[[2, 0], [1, 3]],
        requests=[0, 0, 1, 0, 1, 1, 0, 0], positions=pos, lengths=[63, 63],
    )
    det = [select(*args, 8, 2, deterministic=True) for _ in range(3)]
    assert torch.equal(det[0], det[1]) and torch.equal(det[0], det[2]), (
        "deterministic selector repeat differs"
    )
    dflt = [select(*args, 8, 2) for _ in range(3)]
    assert torch.equal(dflt[0], dflt[1]) and torch.equal(dflt[0], dflt[2]), (
        "default selector repeat differs"
    )
    # check_indices assumes the default ascending within-block order;
    # deterministic=True emits valid tokens in descending logical order but
    # must select the same token set when scores are unique.
    check_indices(dflt[0], args, 8, 2)
    assert torch.equal(
        det[0].sort(dim=1, descending=True).values,
        dflt[0].sort(dim=1, descending=True).values,
    ), "deterministic output token set differs from default output"


def test_exp_qsa_out_writeback_and_workspace(select):
    pos = [0, 1, 2, 5, 10, 17, 31, 62]
    args = _exp_qsa_inputs(
        head_dim=256, nheads=8, page_size=16, pages=[[2, 0], [1, 3]],
        requests=[0, 0, 1, 0, 1, 1, 0, 0], positions=pos, lengths=[63, 63],
    )
    out = torch.full((len(pos), 8 + 2 - 1), -777, dtype=torch.int32, device=args[0].device)
    ret = select(*args, 8, 2, out=out, workspace_mib=1, max_seq_len=64)
    assert ret.data_ptr() == out.data_ptr()
    check_indices(ret, args, 8, 2)


@pytest.mark.parametrize(
    "d,h,page,ratio,topk",
    [
        (4, 1, 3, 1, 4),
        (64, 3, 5, 2, 8),
        (192, 33, 17, 4, 32),
        (256, 64, 64, 8, 64),
        (512, 128, 129, 4, 16),
    ],
)
def test_exp_qsa_cross_dimension_combinations(select, d, h, page, ratio, topk):
    length = 2 * page * ratio - 1
    pos = [0, ratio - 1, ratio, min(length - 1, 2 * ratio + 1), length - 1]
    args = _exp_qsa_inputs(
        head_dim=d, nheads=h, page_size=page, pages=[[1, 0]],
        requests=[0] * len(pos), positions=pos, lengths=[length],
    )
    res = select(*args, topk, ratio)
    check_indices(res, args, topk, ratio)


def _exp_qsa_base_args():
    pos = [0, 1, 2, 5, 10, 17, 31, 62]
    args = _exp_qsa_inputs(
        head_dim=128, nheads=4, page_size=16, pages=[[2, 0], [1, 3]],
        requests=[0, 0, 1, 0, 1, 1, 0, 0], positions=pos, lengths=[63, 63],
    )
    return list(args), pos


def _exp_qsa_error_call(kind, select, base, pos):
    q, keys, table, req, positions, lengths = base
    dev = q.device
    rows = len(pos)
    width = 8 + 2 - 1
    if kind == "topk_zero":
        return select(*base, 0, 2)
    if kind == "topk_negative":
        return select(*base, -8, 2)
    if kind == "topk_not_multiple":
        return select(*base, 7, 2)
    if kind == "topk_lt_ratio":
        return select(*base, 2, 4)
    if kind == "ratio_zero":
        return select(*base, 8, 0)
    if kind == "ratio_negative":
        return select(*base, 8, -2)
    if kind == "ratio_huge":
        return select(*base, 2 ** 31, 2 ** 31)
    if kind == "max_seq_len_negative":
        return select(*base, 8, 2, max_seq_len=-1)
    if kind == "workspace_zero":
        return select(*base, 8, 2, workspace_mib=0)
    if kind == "workspace_negative":
        return select(*base, 8, 2, workspace_mib=-1)
    if kind == "out_wrong_width":
        return select(*base, 8, 2, out=torch.empty(
            rows, width + 1, dtype=torch.int32, device=dev))
    if kind == "out_wrong_rows":
        return select(*base, 8, 2, out=torch.empty(
            rows + 1, width, dtype=torch.int32, device=dev))
    if kind == "out_float":
        return select(*base, 8, 2, out=torch.empty(
            rows, width, dtype=torch.float32, device=dev))
    if kind == "out_int64":
        return select(*base, 8, 2, out=torch.empty(
            rows, width, dtype=torch.int64, device=dev))
    if kind == "out_cpu":
        return select(*base, 8, 2, out=torch.empty(rows, width, dtype=torch.int32))
    if kind == "out_noncontig":
        return select(*base, 8, 2, out=torch.empty(
            rows, width * 2, dtype=torch.int32, device=dev)[:, ::2])
    if kind == "out_alias_input":
        alias = q.view(torch.int32).view(-1)[:rows * width].view(rows, width)
        return select(*base, 8, 2, out=alias)
    if kind == "q_float16":
        return select(q.half(), *base[1:], 8, 2)
    if kind == "k_float32":
        return select(q, keys.float(), *base[2:], 8, 2)
    if kind == "q_cpu":
        return select(q.cpu(), *base[1:], 8, 2)
    if kind == "k_cpu":
        return select(q, keys.cpu(), *base[2:], 8, 2)
    if kind == "q_2d":
        return select(q.reshape(-1, q.shape[-1]), *base[1:], 8, 2)
    if kind == "k_not_4d":
        return select(q, keys.reshape(-1, keys.shape[-2], keys.shape[-1]), *base[2:], 8, 2)
    if kind == "qk_dim_mismatch":
        return select(q[..., :64].contiguous(), *base[1:], 8, 2)
    if kind == "table_int64":
        return select(q, keys, table.long(), *base[3:], 8, 2)
    if kind == "table_cpu":
        return select(q, keys, table.cpu(), *base[3:], 8, 2)
    if kind == "requests_int64":
        return select(q, keys, table, req.long(), *base[4:], 8, 2)
    if kind == "requests_noncontig":
        return select(q, keys, table, torch.zeros(rows * 2, dtype=torch.int32, device=dev)[::2],
                      positions, lengths, 8, 2)
    if kind == "positions_int32":
        return select(q, keys, table, req, positions.int(), lengths, 8, 2)
    if kind == "positions_noncontig":
        return select(q, keys, table, req, torch.zeros(rows * 2, dtype=torch.int64, device=dev)[::2],
                      lengths, 8, 2)
    if kind == "lengths_int64":
        return select(q, keys, table, req, positions, lengths.long(), 8, 2)
    if kind == "lengths_mismatch":
        return select(q, keys, table, req, positions, lengths[:1].clone(), 8, 2)
    if kind == "score_scale_zero":
        return select(*base, 8, 2, score_scale=0.0)
    if kind == "score_scale_negative":
        return select(*base, 8, 2, score_scale=-1.0)
    if kind == "score_scale_nan":
        return select(*base, 8, 2, score_scale=float("nan"))
    if kind == "score_scale_inf":
        return select(*base, 8, 2, score_scale=float("inf"))
    if kind == "empty_cache":
        return select(
            q[:2].clone(), keys[:0].clone(), table[:1].clone(),
            req[:2].clone(), positions[:2].clone(), lengths[:1].clone(), 8, 2)
    if kind == "empty_table":
        return select(
            q[:2].clone(), keys, table[:0].clone(),
            req[:2].clone(), positions[:2].clone(), lengths[:0].clone(), 8, 2)
    raise ValueError(f"unknown kind: {kind}")


@pytest.mark.parametrize(
    "kind,match",
    [
        ("topk_zero", "token_topk must be a positive multiple of compress_ratio"),
        ("topk_negative", "token_topk must be a positive multiple of compress_ratio"),
        ("topk_not_multiple", "token_topk must be a positive multiple of compress_ratio"),
        ("topk_lt_ratio", "token_topk must be a positive multiple of compress_ratio"),
        ("ratio_zero", "compress_ratio must be positive"),
        ("ratio_negative", "compress_ratio must be positive"),
        ("ratio_huge", "selector output width exceeds int32"),
        ("max_seq_len_negative", "max_seq_len must be nonnegative"),
        ("workspace_zero", "workspace_mib must be a positive representable MiB budget"),
        ("workspace_negative", "workspace_mib must be a positive representable MiB budget"),
        ("out_wrong_width", "out must be contiguous"),
        ("out_wrong_rows", "out must be contiguous"),
        ("out_float", "out must be int32"),
        ("out_int64", "out must be int32"),
        ("out_cpu", "out must be on the accelerator"),
        ("out_noncontig", "out must be contiguous"),
        ("out_alias_input", "out must not overlap selector input storage"),
        ("q_float16", "mqa_paged_score requires BF16 q and k_cache"),
        ("k_float32", "mqa_paged_score requires BF16 q and k_cache"),
        ("q_cpu", "q must be"),
        ("k_cpu", "k_cache must be on the accelerator"),
        ("q_2d", "q must be"),
        ("k_not_4d", "k_cache must be"),
        ("qk_dim_mismatch", "k_cache must be"),
        ("table_int64", "page_table must be int32"),
        ("table_cpu", "page_table must be on the accelerator"),
        ("requests_int64", "token_to_req must be int32"),
        ("requests_noncontig", "token_to_req must be contiguous"),
        ("positions_int32", "query_positions must be int64"),
        ("positions_noncontig", "query_positions must be contiguous"),
        ("lengths_int64", "sequence_lengths must be int32"),
        ("lengths_mismatch", "sequence_lengths must be contiguous"),
        ("score_scale_zero", "score_scale must be finite and positive"),
        ("score_scale_negative", "score_scale must be finite and positive"),
        ("score_scale_nan", "score_scale must be finite and positive"),
        ("score_scale_inf", "score_scale must be finite and positive"),
        ("empty_cache", "nonempty queries require nonempty cache and page table"),
        ("empty_table", "nonempty queries require nonempty cache and page table"),
    ],
)
def test_exp_qsa_error_paths(select, kind, match):
    base, pos = _exp_qsa_base_args()
    with pytest.raises(RuntimeError, match=match):
        _exp_qsa_error_call(kind, select, base, pos)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-s"]))
