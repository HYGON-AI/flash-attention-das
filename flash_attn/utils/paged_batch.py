"""Partition packed queries and paged KV metadata by request length."""

import torch
import triton
import triton.language as tl


@triton.jit
def _plan(CuQ, UsedK, DecodePrefix, PrefillKPrefix, Sizes, batch, BLOCK: tl.constexpr):
    row = tl.arange(0, BLOCK)
    q_end = tl.load(CuQ + row + 1, row < batch, other=0)
    q_start = tl.load(CuQ + row, row < batch, other=0)
    q_len = q_end - q_start
    k_len = tl.load(UsedK + row, row < batch, other=0)
    decode = q_len == 1
    prefill_k = tl.where(decode, 0, k_len)
    tl.store(DecodePrefix + row, tl.cumsum(decode.to(tl.int32), 0), row < batch)
    tl.store(PrefillKPrefix + row, tl.cumsum(prefill_k, 0), row < batch)
    tl.store(Sizes, tl.sum(decode.to(tl.int32), 0))
    tl.store(Sizes + 1, tl.sum(prefill_k, 0))
    tl.store(Sizes + 2, tl.max(tl.where(decode, k_len, 0), 0))
    tl.store(Sizes + 3, tl.max(prefill_k, 0))
    tl.store(Sizes + 4, tl.max(tl.where(decode, 0, q_len), 0))


def plan_paged_batch(cu_q, used_k):
    batch = used_k.numel()
    decode_prefix = torch.empty_like(used_k)
    prefill_k_prefix = torch.empty_like(used_k)
    sizes = torch.empty(5, dtype=torch.int32, device=used_k.device)
    _plan[(1,)](cu_q, used_k, decode_prefix, prefill_k_prefix, sizes, batch,
                triton.next_power_of_2(batch), num_warps=8 if batch > 512 else 4)
    # The native launch sizes and the decision to omit an empty group are host-side.
    return decode_prefix, prefill_k_prefix, sizes.tolist()


@triton.jit
def _split_metadata(
    CuQ, UsedK, Table, DecodePrefix, PrefillKPrefix,
    DecodeLengths, DecodeTable, PrefillLengths, PrefillTable, PrefillCuQ, PrefillCuK,
    pages, table_row_stride, table_col_stride, HAS_PREFILL: tl.constexpr, BLOCK: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    q_start = tl.load(CuQ + batch_idx)
    q_end = tl.load(CuQ + batch_idx + 1)
    dec_end = tl.load(DecodePrefix + batch_idx)
    page_ids = tl.load(Table + batch_idx * table_row_stride + col * table_col_stride, col < pages, other=0)
    if q_end - q_start == 1:
        row = dec_end - 1
        tl.store(DecodeTable + row * pages + col, page_ids, col < pages)
        if tile == 0:
            tl.store(DecodeLengths + row, tl.load(UsedK + batch_idx))
    elif HAS_PREFILL:
        row = batch_idx - dec_end
        tl.store(PrefillTable + row * pages + col, page_ids, col < pages)
        if tile == 0:
            tl.store(PrefillLengths + row, tl.load(UsedK + batch_idx))
            tl.store(PrefillCuQ + row + 1, q_end - dec_end)
            tl.store(PrefillCuK + row + 1, tl.load(PrefillKPrefix + batch_idx))
    if HAS_PREFILL:
        if batch_idx == 0 and tile == 0:
            tl.store(PrefillCuQ, 0)
            tl.store(PrefillCuK, 0)


@triton.jit
def _copy_rows(
    CuQ, DecodePrefix, Full, Decode, Prefill, batch,
    full_row_stride, full_head_stride, full_dim_stride,
    HEADS: tl.constexpr, DIM: tl.constexpr, SEARCH_STEPS: tl.constexpr,
    PACK: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    lo = 0
    hi = batch - 1
    # Locate the request for this query token, including repeated offsets for empty requests.
    for _ in tl.static_range(SEARCH_STEPS):
        mid = (lo + hi) // 2
        after = row >= tl.load(CuQ + mid + 1)
        lo = tl.where(after, mid + 1, lo)
        hi = tl.where(after, hi, mid)
    q_start = tl.load(CuQ + lo)
    q_end = tl.load(CuQ + lo + 1)
    dec_end = tl.load(DecodePrefix + lo)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    full = Full + row.to(tl.int64) * full_row_stride + col // DIM * full_head_stride + col % DIM * full_dim_stride
    if q_end - q_start == 1:
        packed = Decode + (dec_end - 1).to(tl.int64) * (HEADS * DIM) + col
        if PACK:
            tl.store(packed, tl.load(full, col < HEADS * DIM, other=0), col < HEADS * DIM)
        else:
            tl.store(full, tl.load(packed, col < HEADS * DIM, other=0), col < HEADS * DIM)
    else:
        packed = Prefill + (row - dec_end).to(tl.int64) * (HEADS * DIM) + col
        if PACK:
            tl.store(packed, tl.load(full, col < HEADS * DIM, other=0), col < HEADS * DIM)
        else:
            tl.store(full, tl.load(packed, col < HEADS * DIM, other=0), col < HEADS * DIM)


def _copy_queries(cu_q, decode_prefix, full, decode, prefill, *, pack):
    total, heads, dim = full.shape
    batch = decode_prefix.numel()
    if full.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        full, decode, prefill = (t.view(torch.uint8) for t in (full, decode, prefill))
    block = min(4096, triton.next_power_of_2(heads * dim))
    _copy_rows[(total, triton.cdiv(heads * dim, block))](
        cu_q, decode_prefix, full, decode, prefill, batch, *full.stride(), heads, dim,
        (batch - 1).bit_length(), pack, block,
    )


def split_paged_batch(q, cu_q, used_k, table, decode_prefix, prefill_k_prefix, num_decode):
    batch, pages = table.shape
    num_prefill = batch - num_decode
    decode_lengths = used_k.new_empty(num_decode)
    prefill_lengths = used_k.new_empty(num_prefill)
    decode_table = table.new_empty((num_decode, pages))
    prefill_table = table.new_empty((num_prefill, pages))
    prefill_cu_q = cu_q.new_empty(num_prefill + 1)
    prefill_cu_k = cu_q.new_empty(num_prefill + 1)
    _split_metadata[(batch, max(1, triton.cdiv(pages, 256)))](
        cu_q, used_k, table, decode_prefix, prefill_k_prefix,
        decode_lengths, decode_table, prefill_lengths, prefill_table, prefill_cu_q, prefill_cu_k,
        pages, *table.stride(), num_prefill > 0, 256,
    )
    if q.shape[0] == num_decode:
        decode_q, prefill_q = q, q[:0]
    else:
        decode_q = q.new_empty((num_decode, *q.shape[1:]))
        prefill_q = q.new_empty((q.shape[0] - num_decode, *q.shape[1:]))
        _copy_queries(cu_q, decode_prefix, q, decode_q, prefill_q, pack=True)
    return (decode_q, decode_lengths, decode_table), (prefill_q, prefill_lengths, prefill_table, prefill_cu_q, prefill_cu_k)


def merge_paged_batch(decode_out, prefill_out, cu_q, decode_prefix, out):
    if out is None:
        out = decode_out.new_empty((decode_out.shape[0] + prefill_out.shape[0], *decode_out.shape[1:]))
    _copy_queries(cu_q, decode_prefix, out, decode_out, prefill_out, pack=False)
    return out
