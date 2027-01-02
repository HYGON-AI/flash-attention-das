# Copyright (c) 2023, Tri Dao.

from typing import Optional, Union
from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import weakref
import flash_attn_2_cuda as flash_attn_cuda

DEFAULT_FA_VERSION = 2
FA_BATCH_INVARIANCE_ENABLE = os.environ.get("FA_BATCH_INVARIANCE_ENABLE", "0") == "1"

def _check_softcap(softcap):
    if softcap is None or softcap <= 0.0:
        return
    raise ValueError(
        "softcap is not supported by flash-attention-das; set softcap <= 0 to disable it."
    )

def maybe_contiguous(x):
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x

def round_multiple(x, m):
    return (x + m - 1) // m * m

def _get_block_size_n(device, head_dim, is_dropout, is_causal):
    assert head_dim <= 512
    return 128

if torch.__version__ >= "2.4.0":
    _torch_custom_op_wrapper = torch.library.custom_op
    _torch_register_fake_wrapper = torch.library.register_fake
else:
    def noop_custom_op_wrapper(name, fn=None, /, *, mutates_args, device_types=None, schema=None):
        def wrap(func):
            return func
        if fn is None:
            return wrap
        return fn
    def noop_register_fake_wrapper(op, fn=None, /, *, lib=None, _stacklevel=1):
        def wrap(func):
            return func
        if fn is None:
            return wrap
        return fn
    _torch_custom_op_wrapper = noop_custom_op_wrapper
    _torch_register_fake_wrapper = noop_register_fake_wrapper


@_torch_custom_op_wrapper("flash_attn::_flash_attn_forward", mutates_args=(), device_types="cuda")
def _flash_attn_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    softcap: float,
    alibi_slopes: Optional[torch.Tensor],
    return_softmax: bool,
    bhsd:bool = False,
    s_aux :Optional[torch.Tensor] = None,
    needs_backward: bool = False,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    _check_softcap(softcap)
    q, k, v = [maybe_contiguous(x) for x in (q, k, v)]
    out, q, k, v, out_padded, softmax_lse, S_dmask, rng_state = flash_attn_cuda.fwd(
        q,
        k,
        v,
        None,
        alibi_slopes,
        dropout_p,
        softmax_scale,
        causal,
        window_size_left,
        window_size_right,
        softcap,
        return_softmax,
        None, bhsd, s_aux, needs_backward,
    )
    return out, softmax_lse, S_dmask, rng_state


def _fake_softmax(q, batch, heads, sq, sk, dropout_p, return_softmax, causal=False, empty_varlen=False):
    if not return_softmax or dropout_p <= 0:
        return q.new_empty((0,))
    if not empty_varlen and flash_attn_cuda.use_hg_hdim16_fwd(q, sq, sk, causal):
        block_q = block_k = 16
    else:
        block_q = 256 if round_multiple(q.size(-1), 32) == 64 else 128
        block_k = 128
    return q.new_empty((batch, heads, round_multiple(sq, block_q), round_multiple(sk, block_k)))


@_torch_register_fake_wrapper("flash_attn::_flash_attn_forward")
def _flash_attn_forward_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    softcap: float,
    alibi_slopes: Optional[torch.Tensor],
    return_softmax: bool,
    bhsd:bool = False,
    s_aux :Optional[torch.Tensor] = None,
    needs_backward: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _check_softcap(softcap)
    q = maybe_contiguous(q)
    batch_size, num_heads, seqlen_q, head_size = (q if bhsd else q.transpose(1, 2)).shape
    seqlen_k = k.size(2 if bhsd else 1)
    value_dim = v.size(-1)
    if head_size == value_dim and value_dim % 8 == 0:
        out = torch.empty_like(q)
    else:
        out = q.new_empty((*q.shape[:-1], round_multiple(value_dim, 8)))[..., :value_dim]
    softmax_lse = q.new_empty((batch_size, num_heads, seqlen_q), dtype=torch.float32)
    p = _fake_softmax(q, batch_size, num_heads, seqlen_q, seqlen_k, dropout_p, return_softmax,
                      causal and not (seqlen_q == 1 and alibi_slopes is None))
    rng_state = torch.empty((2,), dtype=torch.int64, device=q.device)
    return out, softmax_lse, p, rng_state


if torch.__version__ >= "2.4.0":
    _wrapped_flash_attn_forward = torch.ops.flash_attn._flash_attn_forward
else:
    _wrapped_flash_attn_forward = _flash_attn_forward


def _flash_attn_varlen_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q:float,
    max_seqlen_k:float,
    dropout_p:float,
    softmax_scale:float,
    causal:bool,
    window_size_left:int,
    window_size_right:int,
    softcap:float,
    alibi_slopes:Optional[torch.Tensor],
    return_softmax:bool,
    q_descale:Optional[torch.Tensor] = None,
    k_descale:Optional[torch.Tensor] = None,
    v_descale:Optional[torch.Tensor] = None,
    block_table:Optional[torch.Tensor]=None,
    leftpad_k:Optional[torch.Tensor]=None,
    s_aux:Optional[torch.Tensor]=None,
    out:Optional[torch.Tensor]=None,
    needs_backward: bool = False,
)-> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _check_softcap(softcap)
    q, k, v = [maybe_contiguous(x) for x in (q, k, v)]
    out, q, k, v, out_padded, softmax_lse, S_dmask, rng_state = flash_attn_cuda.varlen_fwd(
        q,
        k,
        v,
        out,
        cu_seqlens_q,
        cu_seqlens_k,
        None,
        leftpad_k,
        block_table,
        alibi_slopes,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p,
        softmax_scale,
        False,
        causal,
        window_size_left,
        window_size_right,
        softcap,
        return_softmax,
        q_descale,
        k_descale,
        v_descale,
        None,
        s_aux,
        needs_backward,
    )
    # if out.isnan().any() or softmax_lse.isnan().any():
    #     breakpoint()
    return out, softmax_lse, S_dmask, rng_state

@_torch_register_fake_wrapper("flash_attn2_c_op::varlen_fwd")
def varlen_fwd_fake(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: Optional[torch.Tensor],
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        seqused_k: Optional[torch.Tensor],
        leftpad_k_: Optional[torch.Tensor],
        block_table: Optional[torch.Tensor],
        alibi_slopes: Optional[torch.Tensor],
        max_seqlen_q: int,
        max_seqlen_k: int,
        p_dropout: float,
        softmax_scale: float,
        zero_tensors: bool,
        is_causal: bool,
        window_size_left: int,
        window_size_right: int,
        softcap: float,
        return_softmax: bool,
        needs_backward: bool = False,) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # q shape:total_q x num_heads x head_size
    _check_softcap(softcap)
    num_heads = q.size(1)
    total_q = q.size(0)
    batch_size = cu_seqlens_q.size(0) - 1
    value_dim = v.size(-1)
    # Native varlen returns a V-width view, preserving aligned external outputs.
    if out is None or value_dim % 8:
        dtype = torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype
        if out is not None:
            dtype = out.dtype
        out = q.new_empty((total_q, num_heads, round_multiple(value_dim, 8)), dtype=dtype)
        if value_dim % 8:
            out = out[..., :value_dim]
    softmax_lse = q.new_empty((num_heads, total_q), dtype=torch.float32)
    # Empty varlen inputs bypass HG D16 and use CUTLASS softmax padding.
    empty_varlen = return_softmax and p_dropout > 0 and (
        max_seqlen_q <= 0 or max_seqlen_k <= 0 or total_q <= 0
        or (block_table is None and k.size(0) <= 0)
    )
    p = _fake_softmax(q, batch_size, num_heads, max_seqlen_q, max_seqlen_k, p_dropout, return_softmax,
                      empty_varlen=empty_varlen)
    rng_state = torch.empty([2], dtype=torch.int64, device=q.device)
    return out, softmax_lse, p, rng_state


_wrapped_flash_attn_varlen_forward = torch.ops.flash_attn2_c_op.varlen_fwd

@_torch_register_fake_wrapper("flash_attn2_c_op::fwd_kvcache")
def fwd_kvcache_fake(
    q: torch.Tensor,
    kcache: torch.Tensor,
    vcache: torch.Tensor,
    k_: Optional[torch.Tensor],
    v_: Optional[torch.Tensor],
    seqlens_k_: Optional[torch.Tensor],
    rotary_cos_: Optional[torch.Tensor],
    rotary_sin_: Optional[torch.Tensor],
    cache_batch_idx_: Optional[torch.Tensor],
    leftpad_k_: Optional[torch.Tensor],
    block_table_: Optional[torch.Tensor],
    alibi_slopes_: Optional[torch.Tensor],
    out_: Optional[torch.Tensor],
    softmax_scale: float,
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    softcap: float,
    is_rotary_interleaved: bool,
    num_splits: int,
) -> Tuple[torch.Tensor, torch.Tensor]:

    _check_softcap(softcap)
    batch_size, seqlen_q, num_heads, head_size = q.shape
    
    # 创建输出张量的形状
    # out: batch_size x seqlen_q x num_heads x head_size
    out_shape = q.shape
    out = torch.empty(out_shape, dtype=q.dtype, device=q.device)
    
    # softmax_lse: batch_size x num_heads x seqlen_q
    softmax_lse_shape = (batch_size, num_heads, seqlen_q)
    softmax_lse = torch.empty(softmax_lse_shape, dtype=torch.float32, device=q.device)
    
    return out, softmax_lse


@_torch_custom_op_wrapper("flash_attn::_flash_attn_backward", mutates_args=("dq", "dk", "dv"), device_types="cuda")
def _flash_attn_backward(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    dq: Optional[torch.Tensor],
    dk: Optional[torch.Tensor],
    dv: Optional[torch.Tensor],
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    softcap: float,
    alibi_slopes: Optional[torch.Tensor],
    deterministic: bool,
    rng_state: Optional[torch.Tensor] = None,
    bhsd:bool = False,
) -> torch.Tensor:
    _check_softcap(softcap)
    dout, q, k, v, out = [maybe_contiguous(x) for x in (dout, q, k, v, out)]
    return flash_attn_cuda.bwd(
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        dq,
        dk,
        dv,
        alibi_slopes,
        dropout_p,
        softmax_scale,
        causal,
        window_size_left,
        window_size_right,
        softcap,
        deterministic,
        None,
        rng_state,
        bhsd
    )[3]


@_torch_register_fake_wrapper("flash_attn::_flash_attn_backward")
def _flash_attn_backward_fake(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    dq: Optional[torch.Tensor],
    dk: Optional[torch.Tensor],
    dv: Optional[torch.Tensor],
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    softcap: float,
    alibi_slopes: Optional[torch.Tensor],
    deterministic: bool,
    rng_state: Optional[torch.Tensor] = None,
    bhsd:bool = False,
) -> torch.Tensor:
    _check_softcap(softcap)
    batch_size, num_heads, seqlen_q, _ = (q if bhsd else q.transpose(1, 2)).shape
    return q.new_empty((batch_size, num_heads, round_multiple(seqlen_q, 128)), dtype=torch.float32)


if torch.__version__ >= "2.4.0":
    _wrapped_flash_attn_backward = torch.ops.flash_attn._flash_attn_backward
else:
    _wrapped_flash_attn_backward = _flash_attn_backward


def _pad_varlen_bwd(q, k, v, out):
    # Match forward padding before allocating gradients. The binding already pads dout.
    return [torch.nn.functional.pad(x, (0, -x.size(-1) % 8)) if x.size(-1) % 8 else x
            for x in (q, k, v, out)]


def _flash_attn_varlen_backward_impl(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    dq: Optional[torch.Tensor],
    dk: Optional[torch.Tensor],
    dv: Optional[torch.Tensor],
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    softcap: float,
    alibi_slopes: Optional[torch.Tensor],
    deterministic: bool,
    rng_state: Optional[torch.Tensor] = None,
    zero_tensors: bool = False,
) -> torch.Tensor:
    _check_softcap(softcap)
    dout, q, k, v, out = [maybe_contiguous(x) for x in (dout, q, k, v, out)]
    (
        dq,
        dk,
        dv,
        softmax_d,
    ) = flash_attn_cuda.varlen_bwd(
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        dq,
        dk,
        dv,
        cu_seqlens_q,
        cu_seqlens_k,
        alibi_slopes,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p,
        softmax_scale,
        zero_tensors,
        causal,
        window_size_left,
        window_size_right,
        softcap,
        deterministic,
        None,
        rng_state,
    )
    # if dk.isnan().any() or dk.isnan().any() or dv.isnan().any() or softmax_d.isnan().any():
    #     breakpoint()
    return softmax_d


_flash_attn_varlen_backward = _torch_custom_op_wrapper(
    "flash_attn::_flash_attn_varlen_backward",
    mutates_args=("dq", "dk", "dv"),
    device_types="cuda",
)(_flash_attn_varlen_backward_impl)


@_torch_register_fake_wrapper("flash_attn::_flash_attn_varlen_backward")
def _flash_attn_varlen_backward_fake(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    dq: Optional[torch.Tensor],
    dk: Optional[torch.Tensor],
    dv: Optional[torch.Tensor],
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    softcap: float,
    alibi_slopes: Optional[torch.Tensor],
    deterministic: bool,
    rng_state: Optional[torch.Tensor] = None,
    zero_tensors: bool = False,
) -> torch.Tensor:
    _check_softcap(softcap)
    shape = flash_attn_cuda.varlen_bwd_output_shape(
        q, k, v, cu_seqlens_q, max_seqlen_q, max_seqlen_k, dropout_p, causal,
        window_size_left, window_size_right, softcap, alibi_slopes,
    )
    return torch.empty(shape, device=q.device, dtype=torch.float32)


@_torch_custom_op_wrapper(
    "flash_attn::_flash_attn_varlen_packed_backward",
    mutates_args=("dq", "dpacked"),
    device_types="cuda",
)
def _flash_attn_varlen_packed_backward(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    dq: Optional[torch.Tensor],
    dpacked: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    softcap: float,
    alibi_slopes: Optional[torch.Tensor],
    deterministic: bool,
    qkv_packed: bool,
    rng_state: Optional[torch.Tensor] = None,
    zero_tensors: bool = False,
) -> torch.Tensor:
    # Keep writable views inside the opaque op so Inductor only handles their
    # complete base buffer and cannot lose the individual storage offsets.
    if qkv_packed:
        if dq is not None:
            raise ValueError("QKV-packed backward expects dq=None")
        dq, dk, dv = dpacked.unbind(1)
    else:
        if dq is None:
            raise ValueError("KV-packed backward requires dq")
        dk, dv = dpacked.unbind(1)
    return _flash_attn_varlen_backward_impl(
        dout, q, k, v, out, softmax_lse, dq, dk, dv,
        cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
        dropout_p, softmax_scale, causal, window_size_left, window_size_right,
        softcap, alibi_slopes, deterministic, rng_state, zero_tensors,
    )


@_torch_register_fake_wrapper("flash_attn::_flash_attn_varlen_packed_backward")
def _flash_attn_varlen_packed_backward_fake(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    dq: Optional[torch.Tensor],
    dpacked: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float,
    softmax_scale: float,
    causal: bool,
    window_size_left: int,
    window_size_right: int,
    softcap: float,
    alibi_slopes: Optional[torch.Tensor],
    deterministic: bool,
    qkv_packed: bool,
    rng_state: Optional[torch.Tensor] = None,
    zero_tensors: bool = False,
) -> torch.Tensor:
    return _flash_attn_varlen_backward_fake(
        dout, q, k, v, out, softmax_lse, dq, None, None,
        cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
        dropout_p, softmax_scale, causal, window_size_left, window_size_right,
        softcap, alibi_slopes, deterministic, rng_state, zero_tensors,
    )


if torch.__version__ >= "2.4.0":
    _wrapped_flash_attn_varlen_backward = torch.ops.flash_attn._flash_attn_varlen_backward
    _wrapped_flash_attn_varlen_packed_backward = torch.ops.flash_attn._flash_attn_varlen_packed_backward
else:
    _wrapped_flash_attn_varlen_backward = _flash_attn_varlen_backward
    _wrapped_flash_attn_varlen_packed_backward = _flash_attn_varlen_packed_backward


####################################################################################################
# Attnmask functions - FlashAttention with explicit attention mask
####################################################################################################

def _flash_attn_attnmask_forward(
    q,
    k,
    v,
    attn_mask,
    dropout_p,
    softmax_scale,
    causal,
    window_size,
    softcap,
    alibi_slopes,
    return_softmax,
    bhsd=False,
    s_aux=None,
    bias=None
):
    """
    Forward pass for FlashAttention with explicit attention mask.

    Args:
        q: Query tensor, shape [batch, seqlen_q, nheads, headdim] or [batch, nheads, seqlen_q, headdim] if bhsd
        k: Key tensor, shape [batch, seqlen_k, nheads_k, headdim]
        v: Value tensor, shape [batch, seqlen_k, nheads_k, headdim]
        attn_mask: Attention mask, shape [batch, nheads, seqlen_q, seqlen_k], dtype bool or uint8.
                   True/1 = attend, False/0 = mask out.
        dropout_p: Dropout probability
        softmax_scale: Softmax scale factor
        causal: Whether to apply causal masking
        window_size: (left, right) window sizes
        softcap: Softcapping is unsupported; values <= 0 disable it.
        alibi_slopes: ALiBi slopes
        return_softmax: Whether to return softmax probabilities
        bhsd: Whether input is in [batch, heads, seq, dim] format
        s_aux: (nheads,), optional. Precomputed LogSumExp values for Attention Sinks.

    Returns:
        out, q, k, v, out_padded, softmax_lse, S_dmask, rng_state
    """
    _check_softcap(softcap)
    q, k, v = [maybe_contiguous(x) for x in (q, k, v)]
    if attn_mask.stride(-1) != 1:
        attn_mask = attn_mask.contiguous()

    # masked_value must be -inf for backward correctness
    masked_value = float('-inf')

    out, q, k, v, out_padded, softmax_lse, S_dmask, rng_state = flash_attn_cuda.fwd_attnmask(
        q,
        k,
        v,
        attn_mask,
        None,  # out_
        alibi_slopes,
        dropout_p,
        softmax_scale,
        causal,
        window_size[0],
        window_size[1],
        softcap,
        masked_value,
        return_softmax,
        None,  # generator
        bhsd,
        s_aux,  # Attention Sinks
        bias
    )
    return out, q, k, v, out_padded, softmax_lse, S_dmask, rng_state


def _flash_attn_attnmask_backward(
    dout,
    q,
    k,
    v,
    out,
    softmax_lse,
    attn_mask,
    dq,
    dk,
    dv,
    dropout_p,
    softmax_scale,
    causal,
    window_size,
    softcap,
    alibi_slopes,
    deterministic,
    rng_state=None,
    bhsd=False,
):
    """
    Backward pass for FlashAttention with explicit attention mask.
    """
    _check_softcap(softcap)
    dout, q, k, v, out = [maybe_contiguous(x) for x in (dout, q, k, v, out)]
    if attn_mask.stride(-1) != 1:
        attn_mask = attn_mask.contiguous()

    (
        dq,
        dk,
        dv,
        softmax_d,
    ) = flash_attn_cuda.bwd_attnmask(
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        attn_mask,
        dq,
        dk,
        dv,
        alibi_slopes,
        dropout_p,
        softmax_scale,
        causal,
        window_size[0],
        window_size[1],
        softcap,
        deterministic,
        None,  # generator
        rng_state,
        bhsd,
    )
    return dq, dk, dv, softmax_d


def _flash_attn_varlen_attnmask_forward(
    q,
    k,
    v,
    attn_mask,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p,
    softmax_scale,
    causal,
    window_size,
    softcap,
    alibi_slopes,
    return_softmax,
    zero_tensors=False,
    seqused_k=None,
    s_aux=None,
):
    """
    Variable-length forward pass for FlashAttention with explicit attention mask.

    Args:
        q: Query tensor, shape [total_q, nheads, headdim]
        k: Key tensor, shape [total_k, nheads_k, headdim]
        v: Value tensor, shape [total_k, nheads_k, headdim]
        attn_mask: Attention mask, shape [batch, nheads, max_seqlen_q, max_seqlen_k]
        cu_seqlens_q: Cumulative sequence lengths for queries, shape [batch + 1]
        cu_seqlens_k: Cumulative sequence lengths for keys, shape [batch + 1]
        max_seqlen_q: Maximum query sequence length
        max_seqlen_k: Maximum key sequence length
        s_aux: (nheads,), optional. Precomputed LogSumExp values for Attention Sinks.
        ...
    """
    _check_softcap(softcap)
    q, k, v = [maybe_contiguous(x) for x in (q, k, v)]
    if attn_mask.stride(-1) != 1:
        attn_mask = attn_mask.contiguous()

    masked_value = float('-inf')

    out, q, k, v, out_padded, softmax_lse, S_dmask, rng_state = flash_attn_cuda.varlen_fwd_attnmask(
        q,
        k,
        v,
        attn_mask,
        None,  # out_
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_k,
        alibi_slopes,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p,
        softmax_scale,
        zero_tensors,
        causal,
        window_size[0],
        window_size[1],
        softcap,
        masked_value,
        return_softmax,
        None,  # generator
        s_aux,  # Attention Sinks
    )
    return out, q, k, v, out_padded, softmax_lse, S_dmask, rng_state


def _flash_attn_varlen_attnmask_backward(
    dout,
    q,
    k,
    v,
    out,
    softmax_lse,
    attn_mask,
    dq,
    dk,
    dv,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p,
    softmax_scale,
    causal,
    window_size,
    softcap,
    alibi_slopes,
    deterministic,
    rng_state=None,
    zero_tensors=False,
    seqused_k=None,
):
    """
    Variable-length backward pass for FlashAttention with explicit attention mask.
    """
    _check_softcap(softcap)
    dout, q, k, v, out = [maybe_contiguous(x) for x in (dout, q, k, v, out)]
    if attn_mask.stride(-1) != 1:
        attn_mask = attn_mask.contiguous()

    (
        dq,
        dk,
        dv,
        softmax_d,
    ) = flash_attn_cuda.varlen_bwd_attnmask(
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        attn_mask,
        dq,
        dk,
        dv,
        cu_seqlens_q,
        cu_seqlens_k,
        alibi_slopes,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p,
        softmax_scale,
        zero_tensors,
        causal,
        window_size[0],
        window_size[1],
        softcap,
        deterministic,
        None,  # generator
        rng_state,
        seqused_k,
    )
    return dq, dk, dv, softmax_d


class FlashAttnQKVPackedFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qkv,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_softmax,
        is_grad_enabled,
        bhsd = False
    ):
        _check_softcap(softcap)
        is_grad = is_grad_enabled and qkv.requires_grad
        if softmax_scale is None:
            softmax_scale = qkv.shape[-1] ** (-0.5)
        q, k, v = qkv[:, :, 0].detach(), qkv[:, :, 1].detach(), qkv[:, :, 2].detach()
        head_size_og = q.size(3)
        if head_size_og % 8 != 0:
            q = torch.nn.functional.pad(q, [0, 8 - head_size_og % 8])
            k = torch.nn.functional.pad(k, [0, 8 - head_size_og % 8])
            v = torch.nn.functional.pad(v, [0, 8 - head_size_og % 8])
        out_padded, softmax_lse, S_dmask, rng_state =  _wrapped_flash_attn_forward(
            q,
            k,
            v,
            dropout_p,
            softmax_scale,
            causal=causal,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            return_softmax=return_softmax and dropout_p > 0 and is_grad,
            needs_backward=is_grad,
            bhsd=bhsd,
        )
        if is_grad:
            ctx.save_for_backward(q, k, v, out_padded, softmax_lse, rng_state)
            ctx.dropout_p = dropout_p
            ctx.softmax_scale = softmax_scale
            ctx.causal = causal
            ctx.window_size = window_size
            ctx.softcap = softcap
            ctx.alibi_slopes = alibi_slopes
            ctx.deterministic = deterministic
            ctx.bhsd = bhsd
        out = out_padded[..., :head_size_og]
        return out if not return_softmax else (out, softmax_lse, S_dmask)

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse, rng_state = ctx.saved_tensors
        qkv_shape = q.shape[:-2] + (3, *q.shape[-2:])
        dqkv = torch.empty(qkv_shape, dtype=q.dtype, device=q.device)
        _wrapped_flash_attn_backward(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            dqkv[:, :, 0],
            dqkv[:, :, 1],
            dqkv[:, :, 2],
            ctx.dropout_p,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size[0],
            ctx.window_size[1],
            ctx.softcap,
            ctx.alibi_slopes,
            ctx.deterministic,
            rng_state=rng_state,
            bhsd=ctx.bhsd
        )
        dqkv = dqkv[..., : dout.shape[-1]]  # We could have padded the head dimension
        return dqkv, None, None, None, None, None, None, None, None, None, None


class FlashAttnVarlenQKVPackedFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qkv,
        cu_seqlens,
        max_seqlen,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_softmax,
        needs_backward,
    ):
        _check_softcap(softcap)
        is_grad = torch.is_grad_enabled() and qkv.requires_grad 
        if is_grad:
            cu_seqlens=cu_seqlens.clamp(max = qkv.shape[0])

        if softmax_scale is None:
            softmax_scale = qkv.shape[-1] ** (-0.5)
        out, softmax_lse, S_dmask, rng_state = _wrapped_flash_attn_varlen_forward(
            qkv[:, 0],
            qkv[:, 1],
            qkv[:, 2],
            None,
            cu_seqlens,
            cu_seqlens,
            None,
            None,
            None,
            alibi_slopes,
            max_seqlen,
            max_seqlen,
            dropout_p,
            softmax_scale,
            False,
            causal,
            window_size[0],
            window_size[1],
            softcap=softcap,
            needs_backward=needs_backward,
            return_softmax=return_softmax and dropout_p > 0,
        )
        ctx.save_for_backward(qkv[:, 0], qkv[:, 1], qkv[:, 2], out, softmax_lse, cu_seqlens, rng_state)
        ctx.dropout_p = dropout_p
        ctx.max_seqlen = max_seqlen
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_size = window_size
        ctx.softcap = softcap
        ctx.alibi_slopes = alibi_slopes
        ctx.deterministic = deterministic
        return out if not return_softmax else (out, softmax_lse, S_dmask)

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse, cu_seqlens, rng_state = ctx.saved_tensors
        q, k, v, out = _pad_varlen_bwd(q, k, v, out)
        qkv_shape = q.shape[:-2] + (3, *q.shape[-2:])
        dqkv = torch.empty(qkv_shape, dtype=q.dtype, device=q.device)
        _wrapped_flash_attn_varlen_packed_backward(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            None,
            dqkv,
            cu_seqlens,
            cu_seqlens,
            ctx.max_seqlen,
            ctx.max_seqlen,
            ctx.dropout_p,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size[0],
            ctx.window_size[1],
            ctx.softcap,
            ctx.alibi_slopes,
            ctx.deterministic,
            qkv_packed=True,
            rng_state=rng_state,
        )
        dqkv = dqkv[..., : dout.shape[-1]]  # We could have padded the head dimension
        return dqkv, None, None, None, None, None, None, None, None, None, None, None


class FlashAttnKVPackedFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        kv,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_softmax,
        is_grad_enabled,
        bhsd=False
    ):
        _check_softcap(softcap)
        is_grad = is_grad_enabled and any(
            x.requires_grad for x in [q, kv]
        )
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)
        k, v = kv[:, :, 0].detach(), kv[:, :, 1].detach()
        head_size_og = q.size(3)
        if head_size_og % 8 != 0:
            q = torch.nn.functional.pad(q, [0, 8 - head_size_og % 8])
            k = torch.nn.functional.pad(k, [0, 8 - head_size_og % 8])
            v = torch.nn.functional.pad(v, [0, 8 - head_size_og % 8])
        out_padded, softmax_lse, S_dmask, rng_state = _wrapped_flash_attn_forward(
            q,
            k,
            v,
            dropout_p,
            softmax_scale,
            causal=causal,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            return_softmax=return_softmax and dropout_p > 0 and is_grad,
            needs_backward=is_grad,
            bhsd=bhsd
        )
        if is_grad:
            ctx.save_for_backward(q, k, v, out_padded, softmax_lse, rng_state)
            ctx.dropout_p = dropout_p
            ctx.softmax_scale = softmax_scale
            ctx.causal = causal
            ctx.window_size = window_size
            ctx.softcap = softcap
            ctx.alibi_slopes = alibi_slopes
            ctx.deterministic = deterministic
            ctx.bhsd = bhsd
        out = out_padded[..., :head_size_og]
        return out if not return_softmax else (out, softmax_lse, S_dmask)

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse, rng_state = ctx.saved_tensors
        dq = torch.empty_like(q)
        kv_shape = k.shape[:-2] + (2, *k.shape[-2:])
        dkv = torch.empty(kv_shape, dtype=k.dtype, device=k.device)
        _wrapped_flash_attn_backward(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            dq,
            dkv[:, :, 0],
            dkv[:, :, 1],
            ctx.dropout_p,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size[0],
            ctx.window_size[1],
            ctx.softcap,
            ctx.alibi_slopes,
            ctx.deterministic,
            rng_state=rng_state,
            bhsd=ctx.bhsd
        )
        dq = dq[..., : dout.shape[-1]]  # We could have padded the head dimension
        dkv = dkv[..., : dout.shape[-1]]
        return dq, dkv, None, None, None, None, None, None, None, None, None, None


class FlashAttnVarlenKVPackedFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        kv,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_softmax,
        needs_backward,
    ):
        _check_softcap(softcap)
        is_grad = torch.is_grad_enabled() and any(x.requires_grad for x in [q, kv])
        if is_grad:
            cu_seqlens_q=cu_seqlens_q.clamp(max=q.shape[0])
            cu_seqlens_k=cu_seqlens_k.clamp(max= kv.shape[0])

        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)
        out, softmax_lse, S_dmask, rng_state = _wrapped_flash_attn_varlen_forward(
            q,
            kv[:, 0],
            kv[:, 1],
            None,
            cu_seqlens_q,
            cu_seqlens_k,
            None,
            None,
            None,
            alibi_slopes,
            max_seqlen_q,
            max_seqlen_k,
            dropout_p,
            softmax_scale,
            False,
            causal,
            window_size[0],
            window_size[1],
            softcap=softcap,
            needs_backward=needs_backward,
            return_softmax=return_softmax and dropout_p > 0,
        )
        ctx.save_for_backward(
            q, kv[:, 0], kv[:, 1], out, softmax_lse, cu_seqlens_q, cu_seqlens_k, rng_state
        )
        ctx.dropout_p = dropout_p
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_size = window_size
        ctx.softcap = softcap
        ctx.alibi_slopes = alibi_slopes
        ctx.deterministic = deterministic
        return out if not return_softmax else (out, softmax_lse, S_dmask)

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k, rng_state = ctx.saved_tensors
        q, k, v, out = _pad_varlen_bwd(q, k, v, out)
        dq = torch.empty_like(q)
        kv_shape = k.shape[:-2] + (2, *k.shape[-2:])
        dkv = torch.empty(kv_shape, dtype=k.dtype, device=k.device)
        _wrapped_flash_attn_varlen_packed_backward(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            dq,
            dkv,
            cu_seqlens_q,
            cu_seqlens_k,
            ctx.max_seqlen_q,
            ctx.max_seqlen_k,
            ctx.dropout_p,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size[0],
            ctx.window_size[1],
            ctx.softcap,
            ctx.alibi_slopes,
            ctx.deterministic,
            qkv_packed=False,
            rng_state=rng_state,
        )
        dq = dq[..., : dout.shape[-1]]  # We could have padded the head dimension
        dkv = dkv[..., : dout.shape[-1]]
        return dq, dkv, None, None, None, None, None, None, None, None, None, None, None, None, None


def _single_key_output(out, v, lse, cu_q=None, cu_k=None):
    # A visible singleton has probability one. Keep the kernel's LSE (inf
    # marks masked rows), but avoid rounding the FP16 weight below one.
    if cu_q is not None:
        rows = torch.arange(out.size(0), device=out.device, dtype=cu_q.dtype)
        batch = torch.searchsorted(cu_q[1:], rows, right=True)
        # A trailing empty sequence can start one past the last value.
        v = v.index_select(0, cu_k[batch].clamp_max(v.size(0) - 1))
    out.unflatten(-2, (v.size(-2), -1)).copy_(v.unsqueeze(-2))
    out.masked_fill_(lse.transpose(-2, -1).isinf().unsqueeze(-1), 0)


def _single_key_dv(dout, v, lse, cu_q=None, cu_k=None):
    # O is independent of Q and K. Sum visible rows and grouped query heads.
    grad = dout.masked_fill(lse.transpose(-2, -1).isinf().unsqueeze(-1), 0)
    grad = grad.unflatten(-2, (v.size(-2), -1))
    if cu_q is None:
        return grad.sum((1, 3)).unsqueeze(1)
    dv = torch.segment_reduce(grad.sum(-2, dtype=torch.float32), "sum", offsets=cu_q)
    if v.size(0) != cu_k.numel() - 1:
        rows = torch.arange(v.size(0), device=v.device, dtype=cu_k.dtype)
        dv = dv.index_select(0, torch.searchsorted(cu_k[1:], rows, right=True))
    return dv.to(v.dtype)


class FlashAttnFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_softmax,
        is_grad_enabled,
        bhsd = False,
        s_aux = None  # Attention Sinks
    ):
        _check_softcap(softcap)
        is_grad = is_grad_enabled and any(
            x.requires_grad for x in [q, k, v]
        )
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)
        head_size_og = q.size(3)
        head_size_v_og = v.size(3)
        if not (head_size_og == head_size_v_og or (head_size_og == 192 and head_size_v_og == 128)):
            raise ValueError("FlashAttention forward only supports equal Q/K and V head dimensions or Q/K=192 and V=128")
        qk_pad = (-head_size_og) % 8
        v_pad = (-head_size_v_og) % 8
        if qk_pad:
            q = torch.nn.functional.pad(q, [0, qk_pad])
            k = torch.nn.functional.pad(k, [0, qk_pad])
        if v_pad:
            v = torch.nn.functional.pad(v, [0, v_pad])
        out_padded, softmax_lse, S_dmask, rng_state = _wrapped_flash_attn_forward(
            q,
            k,
            v,
            dropout_p,
            softmax_scale,
            causal=causal,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            return_softmax=return_softmax and dropout_p > 0 and is_grad,
            needs_backward=is_grad,
            bhsd = bhsd,
            s_aux = s_aux,
        )
        ctx.single_key = k.size(2 if bhsd else 1) == 1 and q.dtype == torch.float16 and dropout_p == 0 and s_aux is None
        if ctx.single_key:
            if bhsd:
                _single_key_output(out_padded.transpose(1, 2), v.transpose(1, 2), softmax_lse)
            else:
                _single_key_output(out_padded, v, softmax_lse)
        if is_grad:
            ctx.save_for_backward(q, k, v, out_padded, softmax_lse, rng_state)
            ctx.dropout_p = dropout_p
            ctx.softmax_scale = softmax_scale
            ctx.causal = causal
            ctx.window_size = window_size
            ctx.softcap = softcap
            ctx.alibi_slopes = alibi_slopes
            ctx.deterministic = deterministic
            ctx.bhsd = bhsd
            ctx.qk_headdim = head_size_og
            ctx.v_headdim = head_size_v_og
        # Q/K and V may have different head dimensions (MLA uses 192/128).
        # The output follows V's dimension, while Q/K and their gradients keep
        # the Q/K dimension.
        out = out_padded[..., :head_size_v_og]
        return out if not return_softmax else (out, softmax_lse, S_dmask)

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse, rng_state = ctx.saved_tensors
        if ctx.single_key:
            if ctx.bhsd:
                dv = _single_key_dv(dout.transpose(1, 2), v.transpose(1, 2), softmax_lse).transpose(1, 2)
            else:
                dv = _single_key_dv(dout, v, softmax_lse)
            dv = dv[..., :ctx.v_headdim]
            return (torch.zeros_like(q[..., :ctx.qk_headdim]), torch.zeros_like(k[..., :ctx.qk_headdim]), dv) + (None,) * 11
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        _wrapped_flash_attn_backward(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            dq,
            dk,
            dv,
            ctx.dropout_p,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size[0],
            ctx.window_size[1],
            ctx.softcap,
            ctx.alibi_slopes,
            ctx.deterministic,
            rng_state=rng_state,
            bhsd=ctx.bhsd
        )
        # dq = dq[..., : dout.shape[-1]]  # We could have padded the head dimension
        # dk = dk[..., : dout.shape[-1]]
        # dv = dv[..., : dout.shape[-1]]
        dq = dq[..., : ctx.qk_headdim]  # We could have padded the head dimension
        dk = dk[..., : ctx.qk_headdim]
        dv = dv[..., : dout.shape[-1]]
        return dq, dk, dv, None, None, None, None, None, None, None, None, None, None, None


class FlashAttnVarlenFunc(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_softmax,
        q_descale,
        k_descale,
        v_descale,
        block_table,
        s_aux,
        is_grad_enabled,
        out
    ):
        _check_softcap(softcap)
        is_grad = is_grad_enabled and any(x.requires_grad for x in [q, k, v])
        if is_grad:
            cu_seqlens_q=cu_seqlens_q.clamp(max= q.shape[0])
            cu_seqlens_k=cu_seqlens_k.clamp(max= k.shape[0])
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)
        # Unset lengths use a shape-only upper bound, including singleton batches.
        # Reading GPU offsets with .item() would prevent CUDA Graph capture.
        if max_seqlen_q is None or max_seqlen_q == 0:
            max_seqlen_q = q.shape[0]
        if max_seqlen_k is None or max_seqlen_k == 0:
            max_seqlen_k = k.shape[0]
        ctx.single_key = (
            max_seqlen_k == 1 and k.size(0) > 0 and q.dtype == torch.float16 and dropout_p == 0
            and s_aux is None and block_table is None and q_descale is k_descale is v_descale is None
        )
        out_buffer = out
        if any(x is not None for x in (q_descale, k_descale, v_descale, block_table, s_aux)):
            out, softmax_lse, S_dmask, rng_state = _flash_attn_varlen_forward(
                q,
                k,
                v,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                dropout_p,
                softmax_scale,
                causal,
                window_size[0],
                window_size[1],
                softcap,
                alibi_slopes,
                return_softmax and dropout_p > 0 and is_grad,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                block_table=block_table,
                s_aux=s_aux,
                out=out,
                needs_backward=is_grad,
            )
        else:
            out, softmax_lse, S_dmask, rng_state = _wrapped_flash_attn_varlen_forward(
                q,
                k,
                v,
                out,
                cu_seqlens_q,
                cu_seqlens_k,
                None,
                None,
                None,
                alibi_slopes,
                max_seqlen_q,
                max_seqlen_k,
                dropout_p,
                softmax_scale,
                False,
                causal,
                window_size[0],
                window_size[1],
                softcap=softcap,
                return_softmax=return_softmax and dropout_p > 0 and is_grad,
                needs_backward=is_grad,
            )
        if ctx.single_key:
            _single_key_output(out, v, softmax_lse, cu_seqlens_q, cu_seqlens_k)
            if out_buffer is not None and out.size(-1) % 8:
                out_buffer.copy_(out)
        if is_grad:
            ctx.qk_headdim = q.shape[-1]
            ctx.save_for_backward(
                q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k, rng_state
            )
            ctx.dropout_p = dropout_p
            ctx.max_seqlen_q = max_seqlen_q
            ctx.max_seqlen_k = max_seqlen_k
            ctx.softmax_scale = softmax_scale
            ctx.causal = causal
            ctx.window_size = window_size
            ctx.softcap = softcap
            ctx.alibi_slopes = alibi_slopes
            ctx.deterministic = deterministic
        return out if not return_softmax else (out, softmax_lse, S_dmask)

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k, rng_state = ctx.saved_tensors
        if ctx.single_key:
            dv = _single_key_dv(dout, v, softmax_lse, cu_seqlens_q, cu_seqlens_k)
            return (torch.zeros_like(q), torch.zeros_like(k), dv) + (None,) * 19
        q, k, v, out = _pad_varlen_bwd(q, k, v, out)
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        _wrapped_flash_attn_varlen_backward(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            dq,
            dk,
            dv,
            cu_seqlens_q,
            cu_seqlens_k,
            ctx.max_seqlen_q,
            ctx.max_seqlen_k,
            ctx.dropout_p,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size[0],
            ctx.window_size[1],
            ctx.softcap,
            ctx.alibi_slopes,
            ctx.deterministic,
            rng_state=rng_state,
        )
        dq = dq[..., : ctx.qk_headdim]  # We could have padded the head dimension
        dk = dk[..., : ctx.qk_headdim]
        dv = dv[..., : dout.shape[-1]]
        return dq, dk, dv, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None


####################################################################################################
# Attnmask autograd.Function classes
####################################################################################################

class FlashAttnAttnmaskFunc(torch.autograd.Function):
    """
    FlashAttention with explicit attention mask - fixed length version.
    """

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        attn_mask,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_softmax,
        bhsd,
        s_aux,
        bias
    ):
        _check_softcap(softcap)
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)
        out, q, k, v, out_padded, softmax_lse, S_dmask, rng_state = _flash_attn_attnmask_forward(
            q,
            k,
            v,
            attn_mask,
            dropout_p,
            softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            return_softmax=return_softmax and dropout_p > 0,
            bhsd=bhsd,
            s_aux=s_aux,
            bias=bias
        )
        ctx.qk_headdim = q.shape[-1]
        ctx.save_for_backward(q, k, v, out_padded, softmax_lse, attn_mask, rng_state)
        ctx.dropout_p = dropout_p
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_size = window_size
        ctx.softcap = softcap
        ctx.alibi_slopes = alibi_slopes
        ctx.deterministic = deterministic
        ctx.bhsd = bhsd
        return out if not return_softmax else (out, softmax_lse, S_dmask)

    @staticmethod
    def backward(ctx, dout, *args):
        q, k, v, out, softmax_lse, attn_mask, rng_state = ctx.saved_tensors
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        _flash_attn_attnmask_backward(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            attn_mask,
            dq,
            dk,
            dv,
            ctx.dropout_p,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size,
            ctx.softcap,
            ctx.alibi_slopes,
            ctx.deterministic,
            rng_state=rng_state,
            bhsd=ctx.bhsd,
        )
        dq = dq[..., : ctx.qk_headdim]
        dk = dk[..., : ctx.qk_headdim]
        dv = dv[..., : dout.shape[-1]]
        return dq, dk, dv, None, None, None, None, None, None, None, None, None, None, None, None


class FlashAttnVarlenAttnmaskFunc(torch.autograd.Function):
    """
    FlashAttention with explicit attention mask - variable length version.
    """

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        attn_mask,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_softmax,
        zero_tensors,
        seqused_k,
        s_aux,
    ):
        _check_softcap(softcap)
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)
        out, q, k, v, out_padded, softmax_lse, S_dmask, rng_state = _flash_attn_varlen_attnmask_forward(
            q,
            k,
            v,
            attn_mask,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            dropout_p,
            softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            alibi_slopes=alibi_slopes,
            return_softmax=return_softmax and dropout_p > 0,
            zero_tensors=zero_tensors,
            seqused_k=seqused_k,
            s_aux=s_aux,
        )
        ctx.qk_headdim = q.shape[-1]
        ctx.save_for_backward(
            q, k, v, out_padded, softmax_lse, attn_mask, cu_seqlens_q, cu_seqlens_k, rng_state, seqused_k
        )
        ctx.dropout_p = dropout_p
        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_k = max_seqlen_k
        ctx.softmax_scale = softmax_scale
        ctx.causal = causal
        ctx.window_size = window_size
        ctx.softcap = softcap
        ctx.alibi_slopes = alibi_slopes
        ctx.deterministic = deterministic
        ctx.zero_tensors = zero_tensors
        return out if not return_softmax else (out, softmax_lse, S_dmask)

    @staticmethod
    def backward(ctx, dout, *args):
        (q, k, v, out, softmax_lse, attn_mask, cu_seqlens_q, cu_seqlens_k,
         rng_state, seqused_k) = ctx.saved_tensors
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        _flash_attn_varlen_attnmask_backward(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            attn_mask,
            dq,
            dk,
            dv,
            cu_seqlens_q,
            cu_seqlens_k,
            ctx.max_seqlen_q,
            ctx.max_seqlen_k,
            ctx.dropout_p,
            ctx.softmax_scale,
            ctx.causal,
            ctx.window_size,
            ctx.softcap,
            ctx.alibi_slopes,
            ctx.deterministic,
            rng_state=rng_state,
            zero_tensors=ctx.zero_tensors,
            seqused_k=seqused_k,
        )
        dq = dq[..., : ctx.qk_headdim]
        dk = dk[..., : ctx.qk_headdim]
        dv = dv[..., : dout.shape[-1]]
        return dq, dk, dv, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None


def flash_attn_qkvpacked_func(
    qkv,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    softcap=0.0,  # <=0.0 means deactivate
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    bhsd = False
):
    """dropout_p should be set to 0.0 during evaluation
    If Q, K, V are already stacked into 1 tensor, this function will be faster than
    calling flash_attn_func on Q, K, V since the backward pass avoids explicit concatenation
    of the gradients of Q, K, V.
    For multi-query and grouped-query attention (MQA/GQA), please see
    flash_attn_kvpacked_func and flash_attn_func.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between [i - window_size[0], i + window_size[1]] inclusive.

    Arguments:
        qkv: (batch_size, seqlen, 3, nheads, headdim)
        dropout_p: float. Dropout probability.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        softcap: float. Softcapping is unsupported; values <= 0 disable it.
        alibi_slopes: (nheads,) or (batch_size, nheads), fp32. A bias of (-alibi_slope * |i - j|) is added to
            the attention score of query i and key j.
        deterministic: bool. Whether to use the deterministic implementation of the backward pass,
            which is slightly slower and uses more memory. The forward pass is always deterministic.
        return_attn_probs: bool. Whether to return the attention probabilities. This option is for
           testing only. The returned probabilities are not guaranteed to be correct
           (they might not have the right scaling).
    Return:
        out: (batch_size, seqlen, nheads, headdim).
        softmax_lse [optional, if return_attn_probs=True]: (batch_size, nheads, seqlen). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
        S_dmask [optional, if return_attn_probs=True]: (batch_size, nheads, seqlen, seqlen).
            The output of softmax (possibly with different scaling). It also encodes the dropout
            pattern (negative means that location was dropped, nonnegative means it was kept).
    """
    _check_softcap(softcap)
    return FlashAttnQKVPackedFunc.apply(
        qkv,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_attn_probs,
        torch.is_grad_enabled(),
        bhsd
    )


def flash_attn_kvpacked_func(
    q,
    kv,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    softcap=0.0,  # 0.0 means deactivated
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    bhsd = False
):
    """dropout_p should be set to 0.0 during evaluation
    If K, V are already stacked into 1 tensor, this function will be faster than
    calling flash_attn_func on Q, K, V since the backward pass avoids explicit concatenation
    of the gradients of K, V.
    Supports multi-query and grouped-query attention (MQA/GQA) by passing in KV with fewer heads
    than Q. Note that the number of heads in Q must be divisible by the number of heads in KV.
    For example, if Q has 6 heads and K, V have 2 heads, head 0, 1, 2 of Q will attention to head
    0 of K, V, and head 3, 4, 5 of Q will attention to head 1 of K, V.

    If causal=True, the causal mask is aligned to the bottom right corner of the attention matrix.
    For example, if seqlen_q = 2 and seqlen_k = 5, the causal mask (1 = keep, 0 = masked out) is:
        1 1 1 1 0
        1 1 1 1 1
    If seqlen_q = 5 and seqlen_k = 2, the causal mask is:
        0 0
        0 0
        0 0
        1 0
        1 1
    If the row of the mask is all zero, the output will be zero.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between
    [i + seqlen_k - seqlen_q - window_size[0], i + seqlen_k - seqlen_q + window_size[1]] inclusive.

    Arguments:
        q: (batch_size, seqlen, nheads, headdim)
        kv: (batch_size, seqlen, 2, nheads_k, headdim)
        dropout_p: float. Dropout probability.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        softcap: float. Softcapping is unsupported; values <= 0 disable it.
        alibi_slopes: (nheads,) or (batch_size, nheads), fp32. A bias of
            (-alibi_slope * |i + seqlen_k - seqlen_q - j|)
            is added to the attention score of query i and key j.
        deterministic: bool. Whether to use the deterministic implementation of the backward pass,
            which is slightly slower and uses more memory. The forward pass is always deterministic.
        return_attn_probs: bool. Whether to return the attention probabilities. This option is for
           testing only. The returned probabilities are not guaranteed to be correct
           (they might not have the right scaling).
    Return:
        out: (batch_size, seqlen, nheads, headdim).
        softmax_lse [optional, if return_attn_probs=True]: (batch_size, nheads, seqlen). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
        S_dmask [optional, if return_attn_probs=True]: (batch_size, nheads, seqlen, seqlen).
            The output of softmax (possibly with different scaling). It also encodes the dropout
            pattern (negative means that location was dropped, nonnegative means it was kept).
    """
    _check_softcap(softcap)
    return FlashAttnKVPackedFunc.apply(
        q,
        kv,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_attn_probs,
        torch.is_grad_enabled(),
        bhsd
    )


def padding_bmhk(t):   # BMHK 
    batch, seqlen, nheads, dim = t.shape
    t_tmp = torch.nn.functional.pad(t.reshape(batch, seqlen, nheads*dim), (0, 32), 'constant', 0)[:,:,:-32].reshape(batch, seqlen, nheads, dim)
    return t_tmp

def flash_attn_func(
    q,
    k,
    v,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    softcap=0.0, # 0.0 means deactivated
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    bhsd = False,
    s_aux=None  # Attention Sinks: [nheads]
):
    """dropout_p should be set to 0.0 during evaluation
    Supports multi-query and grouped-query attention (MQA/GQA) by passing in KV with fewer heads
    than Q. Note that the number of heads in Q must be divisible by the number of heads in KV.
    For example, if Q has 6 heads and K, V have 2 heads, head 0, 1, 2 of Q will attention to head
    0 of K, V, and head 3, 4, 5 of Q will attention to head 1 of K, V.

    If causal=True, the causal mask is aligned to the bottom right corner of the attention matrix.
    For example, if seqlen_q = 2 and seqlen_k = 5, the causal mask (1 = keep, 0 = masked out) is:
        1 1 1 1 0
        1 1 1 1 1
    If seqlen_q = 5 and seqlen_k = 2, the causal mask is:
        0 0
        0 0
        0 0
        1 0
        1 1
    If the row of the mask is all zero, the output will be zero.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between
    [i + seqlen_k - seqlen_q - window_size[0], i + seqlen_k - seqlen_q + window_size[1]] inclusive.

    Arguments:
        q: (batch_size, seqlen, nheads, headdim)
        k: (batch_size, seqlen, nheads_k, headdim)
        v: (batch_size, seqlen, nheads_k, headdim)
        dropout_p: float. Dropout probability.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        alibi_slopes: (nheads,) or (batch_size, nheads), fp32. A bias of
            (-alibi_slope * |i + seqlen_k - seqlen_q - j|)
            is added to the attention score of query i and key j.
        deterministic: bool. Whether to use the deterministic implementation of the backward pass,
            which is slightly slower and uses more memory. The forward pass is always deterministic.
        return_attn_probs: bool. Whether to return the attention probabilities. This option is for
           testing only. The returned probabilities are not guaranteed to be correct
           (they might not have the right scaling).
        s_aux: (nheads,), optional, dtype float16 or bfloat16 (must match Q/K/V dtype).
            Precomputed LogSumExp values for sink tokens in Streaming LLM.
            Used to implement Attention Sinks for maintaining attention to initial tokens.
            IMPORTANT: s_aux.dtype must equal q.dtype (enforced by runtime check).
            Storage uses FP16/BF16 for bandwidth efficiency (50% reduction vs FP32).
            Computation uses FP32 internally for numerical stability.
            If provided, enables Attention Sinks with <0.5% overhead. Maximum 64 heads supported.
    Return:
        out: (batch_size, seqlen, nheads, headdim).
        softmax_lse [optional, if return_attn_probs=True]: (batch_size, nheads, seqlen). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
        S_dmask [optional, if return_attn_probs=True]: (batch_size, nheads, seqlen, seqlen).
            The output of softmax (possibly with different scaling). It also encodes the dropout
            pattern (negative means that location was dropped, nonnegative means it was kept).
    """
    _check_softcap(softcap)
    if not torch.is_grad_enabled() and not bhsd and k.shape[-2]>=16 and k.shape[1]>=8192:
        k=padding_bmhk(k)
    return FlashAttnFunc.apply(
        q,
        k,
        v,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_attn_probs,
        torch.is_grad_enabled(),
        bhsd,
        s_aux  # Attention Sinks
    )

####################################################################################################
# Attnmask high-level user interface functions
####################################################################################################

def flash_attn_with_mask_func(
    q,
    k,
    v,
    attn_mask,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    bhsd=False,
    s_aux=None,
    bias=None
):
    """FlashAttention with explicit attention mask.

    This function applies FlashAttention with a user-provided attention mask.
    The mask allows fine-grained control over which query-key pairs attend to each other.

    Constraints:
        - headdim must be 128
        - attn_mask's last dimension (seqlen_k) must be contiguous
        - q/k/v dtype must be fp16 or bf16
        - True in mask = attend, False = mask out. Non-bool is converted: integer 1/0 -> True/False; float 0/-inf -> True/False.

    Arguments:
        q: (batch_size, seqlen_q, nheads, headdim) or (batch_size, nheads, seqlen_q, headdim) if bhsd
        k: (batch_size, seqlen_k, nheads_k, headdim)
        v: (batch_size, seqlen_k, nheads_k, headdim)
        attn_mask: (batch_size, nheads, seqlen_q, seqlen_k), dtype bool, integer, or float.
            If bool: True = attend, False = mask out.
            If integer (uint8/int8/...): 1 = attend, 0 = mask out.
            If float: 0 = attend, -inf = mask out (converted to bool internally).
        dropout_p: float. Dropout probability.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal attention mask (combined with attn_mask).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        softcap: float. Softcapping is unsupported; values <= 0 disable it.
        alibi_slopes: (nheads,) or (batch_size, nheads), fp32. ALiBi slopes.
        deterministic: bool. Whether to use the deterministic implementation of the backward pass.
        return_attn_probs: bool. Whether to return the attention probabilities.
        bhsd: bool. Whether input is in [batch, heads, seq, dim] format.
        s_aux: (nheads,), optional, dtype float16 or bfloat16 (must match Q/K/V dtype).
            Precomputed LogSumExp values for sink tokens in Streaming LLM.
            Used to implement Attention Sinks for maintaining attention to initial tokens.

    Returns:
        out: (batch_size, seqlen_q, nheads, headdim) or (batch_size, nheads, seqlen_q, headdim) if bhsd.
        softmax_lse [optional]: (batch_size, nheads, seqlen_q). The logsumexp values.
        S_dmask [optional]: The softmax output (for testing only).

    Example:
        >>> q = torch.randn(2, 128, 8, 128, dtype=torch.float16, device='cuda')
        >>> k = torch.randn(2, 256, 8, 128, dtype=torch.float16, device='cuda')
        >>> v = torch.randn(2, 256, 8, 128, dtype=torch.float16, device='cuda')
        >>> # Create mask: first 128 K positions are visible
        >>> attn_mask = torch.zeros(2, 8, 128, 256, dtype=torch.bool, device='cuda')
        >>> attn_mask[:, :, :, :128] = True
        >>> out = flash_attn_with_mask_func(q, k, v, attn_mask)
    """
    _check_softcap(softcap)
    if bias is not None:
        # The additive-mask+bias kernel expects the mask and bias in the
        # Q/K/V dtype. Preserve additive float masks; convert boolean/integer
        # masks to the equivalent 0 / -inf additive representation.
        integer_mask = attn_mask.dtype in (
            torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64
        )
        if attn_mask.dtype == torch.bool or integer_mask:
            mask_bool = attn_mask if attn_mask.dtype == torch.bool else (attn_mask != 0)
            zero = torch.zeros((), dtype=q.dtype, device=q.device)
            neg_inf = torch.full((), float("-inf"), dtype=q.dtype, device=q.device)
            attn_mask = torch.where(mask_bool, zero, neg_inf)
        else:
            attn_mask = attn_mask.to(dtype=q.dtype)
    else:
        # Kernel expects bool mask. Convert non-bool:
        # - Integer (uint8/int8/...): 1 -> True (attend), 0 -> False (mask out).
        # - Float: 0 -> True (attend), -inf -> False (mask out).
        if attn_mask.dtype != torch.bool:
            if attn_mask.dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
                attn_mask = (attn_mask != 0)
            else:
                attn_mask = (attn_mask == 0)
    return FlashAttnAttnmaskFunc.apply(
        q,
        k,
        v,
        attn_mask,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_attn_probs,
        bhsd,
        s_aux,
        bias
    )


def flash_attn_varlen_with_mask_func(
    q,
    k,
    v,
    attn_mask,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    zero_tensors=False,
    seqused_k=None,
    s_aux=None,
):
    """Variable-length FlashAttention with explicit attention mask.

    This function applies FlashAttention with variable-length sequences and a user-provided
    attention mask.

    Constraints:
        - headdim must be 128
        - attn_mask's last dimension must be contiguous
        - q/k/v dtype must be fp16 or bf16

    Arguments:
        q: (total_q, nheads, headdim), where total_q = sum of seqlen_q across batch.
        k: (total_k, nheads_k, headdim), where total_k = sum of seqlen_k across batch.
        v: (total_k, nheads_k, headdim).
        attn_mask: (batch_size, nheads, max_seqlen_q, max_seqlen_k), dtype bool, integer, or float.
            If bool: True = attend, False = mask out. If integer: 1 = attend, 0 = mask out. If float: 0 = attend, -inf = mask out.
        cu_seqlens_q: (batch_size + 1,), dtype int32. Cumulative sequence lengths for queries.
        cu_seqlens_k: (batch_size + 1,), dtype int32. Cumulative sequence lengths for keys.
        max_seqlen_q: int. Maximum query sequence length in the batch.
        max_seqlen_k: int. Maximum key sequence length in the batch.
        dropout_p: float. Dropout probability.
        softmax_scale: float. The scaling of QK^T before applying softmax.
        causal: bool. Whether to apply causal attention mask.
        window_size: (left, right). Sliding window size.
        softcap: float. Softcapping is unsupported; values <= 0 disable it.
        alibi_slopes: ALiBi slopes.
        deterministic: bool. Whether to use deterministic backward.
        return_attn_probs: bool. Whether to return attention probabilities.
        zero_tensors: bool. Whether to zero output tensors before computation.
        seqused_k: (batch_size,), optional. Actual K length used per sample.
        s_aux: (nheads,), optional, dtype float16 or bfloat16 (must match Q/K/V dtype).
            Precomputed LogSumExp values for sink tokens in Streaming LLM.
            Used to implement Attention Sinks for maintaining attention to initial tokens.

    Returns:
        out: (total_q, nheads, headdim).
    """
    _check_softcap(softcap)
    # Kernel expects bool mask. Convert non-bool:
    # - Integer (uint8/int8/...): 1 -> True (attend), 0 -> False (mask out).
    # - Float: 0 -> True (attend), -inf -> False (mask out).
    if attn_mask.dtype != torch.bool:
        if attn_mask.dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            attn_mask = (attn_mask != 0)
        else:
            attn_mask = (attn_mask == 0)
    return FlashAttnVarlenAttnmaskFunc.apply(
        q,
        k,
        v,
        attn_mask,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_attn_probs,
        zero_tensors,
        seqused_k,
        s_aux,
    )


def flash_attn_varlen_qkvpacked_func(
    qkv,
    cu_seqlens,
    max_seqlen,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    softcap=0.0, # 0.0 means deactivated
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
):
    """dropout_p should be set to 0.0 during evaluation
    If Q, K, V are already stacked into 1 tensor, this function will be faster than
    calling flash_attn_varlen_func on Q, K, V since the backward pass avoids explicit concatenation
    of the gradients of Q, K, V.
    For multi-query and grouped-query attention (MQA/GQA), please see
    flash_attn_varlen_kvpacked_func and flash_attn_varlen_func.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between [i - window_size[0], i + window_size[1]] inclusive.

    Arguments:
        qkv: (total, 3, nheads, headdim), where total = total number of tokens in the batch.
        cu_seqlens: (batch_size + 1,), dtype torch.int32. The cumulative sequence lengths
           of the sequences in the batch, used to index into qkv.
        max_seqlen: int. Maximum sequence length in the batch.
        dropout_p: float. Dropout probability.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        softcap: float. Softcapping is unsupported; values <= 0 disable it.
        alibi_slopes: (nheads,) or (batch_size, nheads), fp32. A bias of (-alibi_slope * |i - j|)
            is added to the attention score of query i and key j.
        deterministic: bool. Whether to use the deterministic implementation of the backward pass,
            which is slightly slower and uses more memory. The forward pass is always deterministic.
        return_attn_probs: bool. Whether to return the attention probabilities. This option is for
           testing only. The returned probabilities are not guaranteed to be correct
           (they might not have the right scaling).
    Return:
        out: (total, nheads, headdim).
        softmax_lse [optional, if return_attn_probs=True]: (nheads, total_q_seqlen). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
        S_dmask [optional, if return_attn_probs=True]: (batch_size, nheads, seqlen, seqlen).
            The output of softmax (possibly with different scaling). It also encodes the dropout
            pattern (negative means that location was dropped, nonnegative means it was kept).
    """
    _check_softcap(softcap)
    return FlashAttnVarlenQKVPackedFunc.apply(
        qkv,
        cu_seqlens,
        max_seqlen,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_attn_probs,
        torch.is_grad_enabled() and qkv.requires_grad,
    )


def flash_attn_varlen_kvpacked_func(
    q,
    kv,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    softcap=0.0, # 0.0 means deactivated
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
):
    """dropout_p should be set to 0.0 during evaluation
    If K, V are already stacked into 1 tensor, this function will be faster than
    calling flash_attn_func on Q, K, V since the backward pass avoids explicit concatenation
    of the gradients of K, V.
    Supports multi-query and grouped-query attention (MQA/GQA) by passing in KV with fewer heads
    than Q. Note that the number of heads in Q must be divisible by the number of heads in KV.
    For example, if Q has 6 heads and K, V have 2 heads, head 0, 1, 2 of Q will attention to head
    0 of K, V, and head 3, 4, 5 of Q will attention to head 1 of K, V.

    If causal=True, the causal mask is aligned to the bottom right corner of the attention matrix.
    For example, if seqlen_q = 2 and seqlen_k = 5, the causal mask (1 = keep, 0 = masked out) is:
        1 1 1 1 0
        1 1 1 1 1
    If seqlen_q = 5 and seqlen_k = 2, the causal mask is:
        0 0
        0 0
        0 0
        1 0
        1 1
    If the row of the mask is all zero, the output will be zero.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between
    [i + seqlen_k - seqlen_q - window_size[0], i + seqlen_k - seqlen_q + window_size[1]] inclusive.

    Arguments:
        q: (total_q, nheads, headdim), where total_q = total number of query tokens in the batch.
        kv: (total_k, 2, nheads_k, headdim), where total_k = total number of key tokens in the batch.
        cu_seqlens_q: (batch_size + 1,), dtype torch.int32. The cumulative sequence lengths
           of the sequences in the batch, used to index into q.
        cu_seqlens_k: (batch_size + 1,), dtype torch.int32. The cumulative sequence lengths
           of the sequences in the batch, used to index into kv.
        max_seqlen_q: int. Maximum query sequence length in the batch.
        max_seqlen_k: int. Maximum key sequence length in the batch.
        dropout_p: float. Dropout probability.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        softcap: float. Softcapping is unsupported; values <= 0 disable it.
        alibi_slopes: (nheads,) or (batch_size, nheads), fp32. A bias of
            (-alibi_slope * |i + seqlen_k - seqlen_q - j|)
            is added to the attention score of query i and key j.
        deterministic: bool. Whether to use the deterministic implementation of the backward pass,
            which is slightly slower and uses more memory. The forward pass is always deterministic.
        return_attn_probs: bool. Whether to return the attention probabilities. This option is for
           testing only. The returned probabilities are not guaranteed to be correct
           (they might not have the right scaling).
    Return:
        out: (total, nheads, headdim).
        softmax_lse [optional, if return_attn_probs=True]: (nheads, total_q_seqlen). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
        S_dmask [optional, if return_attn_probs=True]: (batch_size, nheads, seqlen, seqlen).
            The output of softmax (possibly with different scaling). It also encodes the dropout
            pattern (negative means that location was dropped, nonnegative means it was kept).
    """
    _check_softcap(softcap)
    return FlashAttnVarlenKVPackedFunc.apply(
        q,
        kv,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        return_attn_probs,
        torch.is_grad_enabled() and (q.requires_grad or kv.requires_grad),
    )

# This interface references vLLM flash attention and is compatible with both FA2 and FA3. 
def flash_attn_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q=None,
    cu_seqlens_k=None,# only used for non-paged prefill
    max_seqlen_q=0,
    max_seqlen_k=0,
    dropout_p=0.0,
    seqused_k=None,
    q_v=None,
    softmax_scale=None,
    causal=False,
    window_size: Optional[List[int]] = (-1, -1),
    softcap=0.0, # 0.0 means deactivated
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    block_table=None,
    return_softmax_lse=False,
    out=None,
    layout="bshd",# bhsd,bshd,custom. The bhsd layout is recommended
    # FA3 Only
    scheduler_metadata=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    num_splits: int = 0,
    # Version selector
    fa_version: int = DEFAULT_FA_VERSION,
    s_aux=None,
    cp_world_size=1,
    cp_rank=0,
    cp_tot_seqused_k=None,
):
    """dropout_p should be set to 0.0 during evaluation
    Supports multi-query and grouped-query attention (MQA/GQA) by passing in K, V with fewer heads
    than Q. Note that the number of heads in Q must be divisible by the number of heads in KV.
    For example, if Q has 6 heads and K, V have 2 heads, head 0, 1, 2 of Q will attention to head
    0 of K, V, and head 3, 4, 5 of Q will attention to head 1 of K, V.

    If causal=True, the causal mask is aligned to the bottom right corner of the attention matrix.
    For example, if seqlen_q = 2 and seqlen_k = 5, the causal mask (1 = keep, 0 = masked out) is:
        1 1 1 1 0
        1 1 1 1 1
    If seqlen_q = 5 and seqlen_k = 2, the causal mask is:
        0 0
        0 0
        0 0
        1 0
        1 1
    If the row of the mask is all zero, the output will be zero.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between
    [i + seqlen_k - seqlen_q - window_size[0], i + seqlen_k - seqlen_q + window_size[1]] inclusive.

    Arguments:
        q: (total_q, nheads, headdim), where total_q = total number of query tokens in the batch.
        k: (total_k, nheads_k, headdim), where total_k = total number of key tokens in the batch.
        v: (total_k, nheads_k, headdim), where total_k = total number of key tokens in the batch.
        cu_seqlens_q: (batch_size + 1,), dtype torch.int32. The cumulative sequence lengths
           of the sequences in the batch, used to index into q.
        cu_seqlens_k: (batch_size + 1,), dtype torch.int32. The cumulative sequence lengths
           of the sequences in the batch, used to index into kv.
        max_seqlen_q: int. Maximum query sequence length in the batch.
        max_seqlen_k: int. Maximum key sequence length in the batch.
        dropout_p: float. Dropout probability.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        softcap: float. Softcapping is unsupported; values <= 0 disable it.
        alibi_slopes: (nheads,) or (batch_size, nheads), fp32. A bias of
            (-alibi_slope * |i + seqlen_k - seqlen_q - j|)
            is added to the attention score of query i and key j.
        deterministic: bool. Whether to use the deterministic implementation of the backward pass,
            which is slightly slower and uses more memory. The forward pass is always deterministic.
        return_attn_probs: bool. Whether to return the attention probabilities. This option is for
           testing only. The returned probabilities are not guaranteed to be correct
           (they might not have the right scaling).
    Return:
        out: (total, nheads, headdim).
        softmax_lse [optional, if return_attn_probs=True]: (nheads, total_q_seqlen). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
        S_dmask [optional, if return_attn_probs=True]: (batch_size, nheads, seqlen, seqlen).
            The output of softmax (possibly with different scaling). It also encodes the dropout
            pattern (negative means that location was dropped, nonnegative means it was kept).
    """
    _check_softcap(softcap)
    if block_table is None:
        return FlashAttnVarlenFunc.apply(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            dropout_p,
            softmax_scale,
            causal,
            (-1, -1) if window_size is None else window_size,
            softcap,
            alibi_slopes,
            deterministic,
            return_attn_probs,
            q_descale, k_descale, v_descale,
            block_table,
            s_aux,
            torch.is_grad_enabled(),
            out
        )
    if layout=='custom':
        pa_layout = 0 
        block_size = k.shape[-2]
        head_dim_v = v.shape[-2]
        nheads_kv = k.shape[1]
    elif layout == "bhsd":
        pa_layout = 1
        block_size = k.shape[-2]
        head_dim_v = v.shape[-1]
        nheads_kv = k.shape[1]
    else :
        pa_layout = 2
        block_size = k.shape[1]
        head_dim_v = v.shape[-1]
        nheads_kv = k.shape[-2]
    head_dim_qk = q.shape[-1]
    nheads_q = q.shape[-2]
    assert head_dim_qk %64 == 0 and head_dim_qk<=512, f"UnSupport q.shape[-1]: {head_dim_qk}"
    assert not (layout != "bshd" and head_dim_qk == 192 and head_dim_v == 128),f"Only support bshd for qkdim 192 vdim 128"
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)
    dummy_cu_seqlens_k = torch.empty_like(cu_seqlens_q)
    real_window_size: Tuple[int, int]
    if window_size is None:
        real_window_size = (-1, -1)
    else:
        assert len(window_size) == 2
        real_window_size = (window_size[0], window_size[1])
    bs = cu_seqlens_q.shape[0] - 1
    total_q = q.shape[0]
    # max_seqlen_q*bs==total_q and max_seqlen_q<=4 means mtp
    is_mtp = (max_seqlen_q*bs==total_q and max_seqlen_q>1 and max_seqlen_q<16 and max_seqlen_q*nheads_q/nheads_kv<=64)
    gcn_arch_name = torch.cuda.get_device_properties("cuda").gcnArchName
    is_gfx936 = "gfx936" in gcn_arch_name
    is_gfx938 = "gfx938" in gcn_arch_name
    # Keep the existing prefix decode/prefill boundary.  This path only
    # replaces prefix prefill; prefix decode remains on its original backend.
    is_prefix_prefill = max_seqlen_q >= 16
    use_b16_d192_contiguous_prefill = (
        (is_gfx936 or is_gfx938)
        and is_prefix_prefill
        and block_size in (64, 128)
        and head_dim_qk == 192
        and (head_dim_v == 192 or (is_gfx936 and head_dim_v == 128 and layout == "bshd"))
        and q.dtype in (torch.float16, torch.bfloat16)
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and dropout_p == 0.0
        and softcap == 0.0
        and alibi_slopes is None
        and q_descale is None
        and k_descale is None
        and v_descale is None
    )
    use_fp8_d192_d128_contiguous_prefill = (
        is_gfx938
        and is_prefix_prefill
        and causal
        and real_window_size[0] < 0
        and max_seqlen_k > 0
        and block_size in (64, 128)
        and layout == "bshd"
        and head_dim_qk == 192
        and head_dim_v == 128
        and q.dtype == torch.float8_e4m3fn
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and dropout_p == 0.0
        and softcap == 0.0
        and alibi_slopes is None
        # The existing HG varlen interface limits attention sinks to 64 heads.
        and (s_aux is None or nheads_q <= 64)
        and not return_attn_probs
        and (
            (q_descale is None and k_descale is None and v_descale is None)
            or all(s is not None for s in (q_descale, k_descale, v_descale))
        )
    )
    pa_q_rows = max_seqlen_q * (nheads_q // nheads_kv) if nheads_kv > 0 else 0
    pa_q_rows_valid = (
        nheads_kv > 0
        and nheads_q % nheads_kv == 0
        and pa_q_rows <= 64
        and (pa_q_rows <= 32 or pa_q_rows % 2 == 0)
    )
    # HG misses D256 K/V tiles on gfx938 and doesn't return LSE on gfx936.
    # Use direct PA for uniform queries that fit, otherwise gather K/V for CUTLASS.
    d256_prefill = (
        (is_gfx938 or (is_gfx936 and return_softmax_lse))
        and is_prefix_prefill and block_size == 128 and layout == "bshd"
        and head_dim_qk == head_dim_v == 256 and q.dtype in (torch.float16, torch.bfloat16)
        and k.dtype == v.dtype == q.dtype and dropout_p == 0 and softcap == 0
    )
    use_direct_paged = pa_q_rows_valid and (
        ((max_seqlen_q == 1 or is_mtp) and block_size == 64 and head_dim_qk == head_dim_v)
        or (d256_prefill and total_q == bs * max_seqlen_q and not return_softmax_lse
            and not return_attn_probs and (out is None or out.is_contiguous()))
    )
    if use_direct_paged and not FA_BATCH_INVARIANCE_ENABLE:
        if out==None:
            if q.dtype == torch.float8_e4m3fn or q.dtype == torch.float8_e5m2:
                out = torch.empty(total_q, nheads_q, head_dim_v, device=q.device, dtype=torch.bfloat16)
            else :
                out = torch.empty(total_q, nheads_q, head_dim_v, device=q.device, dtype=q.dtype)
        if out.shape != (total_q, nheads_q, head_dim_v):
            raise ValueError(
                "direct paged attention out must have shape "
                f"{(total_q, nheads_q, head_dim_v)}, got {tuple(out.shape)}"
            )
        if not out.is_contiguous():
            raise ValueError("direct paged attention out must be contiguous")
        if q.dtype == torch.float8_e5m2:
            q=q.to(out.dtype)
        q_pa = q.reshape(bs, max_seqlen_q, nheads_q, head_dim_qk)
        # PA expects 4D output metadata; keep the public 3D tensor and its storage.
        out_pa = out.view(bs, max_seqlen_q, nheads_q, head_dim_v)
        if pa_layout==2 and nheads_kv==1:# bshd且khead=1时的特殊优化
            flash_attn_cuda.paged_attention(out_pa,q_pa,k.permute(0, 2, 1, 3),v.permute(0, 2, 1, 3),
                                            softmax_scale,block_table,seqused_k,alibi_slopes,"",q_descale,k_descale,v_descale,max_seqlen_k,s_aux,1,
                                            real_window_size[0],real_window_size[1],causal)
        else:
            flash_attn_cuda.paged_attention(out_pa,q_pa,k,v,softmax_scale,block_table,
                seqused_k,alibi_slopes,"",q_descale,k_descale,v_descale,max_seqlen_k,s_aux,pa_layout,
                real_window_size[0],real_window_size[1],causal)
        return out
    use_kv_contiguous = (
        block_size == 64 and head_dim_qk == head_dim_v
    ) or d256_prefill or use_b16_d192_contiguous_prefill or use_fp8_d192_d128_contiguous_prefill or (head_dim_qk==512 and block_size==32)
    if use_kv_contiguous:
        kv_dtype = k.dtype
        if k.dtype == torch.float8_e5m2:
            kv_dtype = torch.bfloat16
        q=q.to(kv_dtype)
        total_k = bs * max_seqlen_k if d256_prefill else 0
        if not torch.cuda.is_current_stream_capturing():
            total_k = seqused_k.sum()
        if total_k < 16384 : #total_k不设置最小值，Qwen2.5 7B 会出现core dump，是崩溃在框架侧，而不是fa中，原因不明
            total_k = 16384 
        kt = torch.zeros([total_k,nheads_kv,head_dim_qk],device = q.device,dtype=kv_dtype)
        vt = (torch.zeros_like(kt) if head_dim_qk == head_dim_v else
              torch.zeros([total_k, nheads_kv, head_dim_v], device=q.device, dtype=kv_dtype))
        cu_seqlens_k = torch.empty_like(cu_seqlens_q)
        flash_attn_cuda.pagedkv_to_contiguouskv(kt,vt,k,v,block_table,seqused_k,cu_seqlens_k,max_seqlen_k,pa_layout)
        k = kt
        v = vt
        block_table = None
        seqused_k = None
    q=q.to(k.dtype)
    out, q, k, v, out_padded, softmax_lse, S_dmask, rng_state = flash_attn_cuda.varlen_fwd(
        q,
        k,
        v,
        out,
        cu_seqlens_q,
        # cu_seqlens_k not used since we use seqused_k, but flash_api.cpp
        # still wants it so we pass all zeros
        dummy_cu_seqlens_k if cu_seqlens_k is None else cu_seqlens_k,
        seqused_k,
        #leftpad_k,
        None,
        block_table,
        alibi_slopes,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p,
        softmax_scale,
        False,
        causal,
        real_window_size[0],
        real_window_size[1],
        softcap,
        False,
        q_descale,
        k_descale,
        v_descale,
        None,
        s_aux,
    )
    return out if not return_softmax_lse else (out, softmax_lse, S_dmask)

hg_flash_attn_varlen_func = flash_attn_varlen_func
varlen_fwd_unified = flash_attn_varlen_func

def vllm_flash_attn_varlen_func(
    q,
    k,
    v,
    max_seqlen_q,
    cu_seqlens_q,
    max_seqlen_k,
    cu_seqlens_k=None, # only used for non-paged prefill
    seqused_k=None,
    q_v=None,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size: Optional[List[int]] = None,
    softcap=0.0, # 0.0 means deactivated
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    block_table=None,
    return_softmax_lse=False,
    out=None,
    is_prefix_cache = True,
    # FA3 Only
    scheduler_metadata=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    kv_cache_dtype = "auto",
    # Version selector
    fa_version: int = DEFAULT_FA_VERSION,
    s_aux=None
):
    _check_softcap(softcap)
    return flash_attn_varlen_func(
            q,
            k,
            v,
            max_seqlen_q=max_seqlen_q,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_k=max_seqlen_k,
            cu_seqlens_k=cu_seqlens_k, # only used for non-paged prefill
            seqused_k=seqused_k,
            q_v=q_v,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap, # 0.0 means deactivated
            alibi_slopes=alibi_slopes,
            deterministic=deterministic,
            return_attn_probs=return_attn_probs,
            block_table=block_table,
            return_softmax_lse=return_softmax_lse,
            out=out,
            layout="custom",# bhsd,bshd,custom. The bhsd layout is recommended
            # FA3 Only
            scheduler_metadata=scheduler_metadata,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            num_splits = 0,
            # Version selector
            fa_version = fa_version,
            s_aux=s_aux,
            cp_world_size=1,
            cp_rank=0,
            cp_tot_seqused_k=None,
        )
    
def flash_attn_with_kvcache(
    q,
    k_cache,
    v_cache,
    k=None,
    v=None,
    rotary_cos=None,
    rotary_sin=None,
    cache_seqlens: Optional[Union[(int, torch.Tensor)]] = None,
    cache_batch_idx: Optional[torch.Tensor] = None,
    cache_leftpad: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    softcap=0.0, # 0.0 means deactivated
    rotary_interleaved=True,
    alibi_slopes=None,
    num_splits=0,
    s_aux=None,  # Attention Sinks: [nheads]
    return_softmax_lse=False,
    *,

    out = None
):
    """
    If k and v are not None, k_cache and v_cache will be updated *inplace* with the new values from
    k and v. This is useful for incremental decoding: you can pass in the cached keys/values from
    the previous step, and update them with the new keys/values from the current step, and do
    attention with the updated cache, all in 1 kernel.

    If you pass in k / v, you must make sure that the cache is large enough to hold the new values.
    For example, the KV cache could be pre-allocated with the max sequence length, and you can use
    cache_seqlens to keep track of the current sequence lengths of each sequence in the batch.

    Also apply rotary embedding if rotary_cos and rotary_sin are passed in. The key @k will be
    rotated by rotary_cos and rotary_sin at indices cache_seqlens, cache_seqlens + 1, etc.
    If causal or local (i.e., window_size != (-1, -1)), the query @q will be rotated by rotary_cos
    and rotary_sin at indices cache_seqlens, cache_seqlens + 1, etc.
    If not causal and not local, the query @q will be rotated by rotary_cos and rotary_sin at
    indices cache_seqlens only (i.e. we consider all tokens in @q to be at position cache_seqlens).

    See tests/test_flash_attn.py::test_flash_attn_kvcache for examples of how to use this function.

    Supports multi-query and grouped-query attention (MQA/GQA) by passing in KV with fewer heads
    than Q. Note that the number of heads in Q must be divisible by the number of heads in KV.
    For example, if Q has 6 heads and K, V have 2 heads, head 0, 1, 2 of Q will attention to head
    0 of K, V, and head 3, 4, 5 of Q will attention to head 1 of K, V.

    If causal=True, the causal mask is aligned to the bottom right corner of the attention matrix.
    For example, if seqlen_q = 2 and seqlen_k = 5, the causal mask (1 = keep, 0 = masked out) is:
        1 1 1 1 0
        1 1 1 1 1
    If seqlen_q = 5 and seqlen_k = 2, the causal mask is:
        0 0
        0 0
        0 0
        1 0
        1 1
    If the row of the mask is all zero, the output will be zero.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between
    [i + seqlen_k - seqlen_q - window_size[0], i + seqlen_k - seqlen_q + window_size[1]] inclusive.

    Note: Does not support backward pass.

    Arguments:
        q: (batch_size, seqlen, nheads, headdim)
        k_cache: (batch_size_cache, seqlen_cache, nheads_k, headdim) if there's no block_table,
            or (num_blocks, page_block_size, nheads_k, headdim) if there's a block_table (i.e. paged KV cache)
            page_block_size must be a multiple of 256.
        v_cache: (batch_size_cache, seqlen_cache, nheads_k, headdim) if there's no block_table,
            or (num_blocks, page_block_size, nheads_k, headdim) if there's a block_table (i.e. paged KV cache)
        k [optional]: (batch_size, seqlen_new, nheads_k, headdim). If not None, we concatenate
            k with k_cache, starting at the indices specified by cache_seqlens.
        v [optional]: (batch_size, seqlen_new, nheads_k, headdim). Similar to k.
        rotary_cos [optional]: (seqlen_ro, rotary_dim / 2). If not None, we apply rotary embedding
            to k and q. Only applicable if k and v are passed in. rotary_dim must be divisible by 16.
        rotary_sin [optional]: (seqlen_ro, rotary_dim / 2). Similar to rotary_cos.
        cache_seqlens: int, or (batch_size,), dtype torch.int32. The sequence lengths of the
            KV cache.
        cache_batch_idx: (batch_size,), dtype torch.int32. The indices used to index into the KV cache.
            If None, we assume that the batch indices are [0, 1, 2, ..., batch_size - 1].
            If the indices are not distinct, and k and v are provided, the values updated in the cache
                 might come from any of the duplicate indices.
        cache_leftpad: (batch_size,), dtype torch.int32. The index that the KV cache starts. If None, assume 0.
        block_table [optional]: (batch_size, max_num_blocks_per_seq), dtype torch.int32.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        softcap: float. Softcapping is unsupported; values <= 0 disable it.
        rotary_interleaved: bool. Only applicable if rotary_cos and rotary_sin are passed in.
            If True, rotary embedding will combine dimensions 0 & 1, 2 & 3, etc. If False,
            rotary embedding will combine dimensions 0 & rotary_dim / 2, 1 & rotary_dim / 2 + 1
            (i.e. GPT-NeoX style).
        alibi_slopes: (nheads,) or (batch_size, nheads), fp32. A bias of
            (-alibi_slope * |i + seqlen_k - seqlen_q - j|)
            is added to the attention score of query i and key j.
        num_splits: int. If > 1, split the key/value into this many chunks along the sequence.
           If num_splits == 1, we don't split the key/value. If num_splits == 0, we use a heuristic
           to automatically determine the number of splits.
           Don't change this unless you know what you are doing.
        return_softmax_lse: bool. Whether to return the logsumexp of the attention scores.

    Return:
        out: (batch_size, seqlen, nheads, headdim).
        softmax_lse [optional, if return_softmax_lse=True]: (batch_size, nheads, seqlen). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
    """
    _check_softcap(softcap)
    assert k_cache.stride(-1) == 1, "k_cache must have contiguous last dimension"
    assert v_cache.stride(-1) == 1, "v_cache must have contiguous last dimension"
    q, k, v = [maybe_contiguous(x) for x in (q, k, v)]
    s_aux = maybe_contiguous(s_aux)
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)
    if cache_seqlens is not None and isinstance(cache_seqlens, int):
        cache_seqlens = torch.full(
            (k_cache.shape[0],), cache_seqlens, dtype=torch.int32, device=k_cache.device
        )
        cache_seqlens = maybe_contiguous(cache_seqlens)
    cache_batch_idx = maybe_contiguous(cache_batch_idx)
    block_table = maybe_contiguous(block_table)
    out, softmax_lse = flash_attn_cuda.fwd_kvcache(
        q,
        k_cache,
        v_cache,
        k,
        v,
        cache_seqlens,
        rotary_cos,
        rotary_sin,
        cache_batch_idx,
        cache_leftpad,
        block_table,
        alibi_slopes,
        out,
        softmax_scale,
        causal,
        window_size[0],
        window_size[1],
        softcap,
        rotary_interleaved,
        num_splits,
        s_aux,  # Attention Sinks
    )
    return (out, softmax_lse) if return_softmax_lse else out


def vllm_flash_attn_with_kvcache(
    q,
    k_cache,
    v_cache,
    k=None,
    v=None,
    rotary_cos=None,
    rotary_sin=None,
    cache_seqlens: Optional[Union[(int, torch.Tensor)]] = None,
    cache_batch_idx: Optional[torch.Tensor] = None,
    cache_leftpad: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    softcap=0.0, # 0.0 means deactivated
    rotary_interleaved=True,
    alibi_slopes=None,
    num_splits=0,
    s_aux=None,  # Attention Sinks: [nheads]
    return_softmax_lse=False,
    *,
    q_scale=None,
    k_scale=None,
    v_scale=None,
    kv_cache_dtype = "auto",
    out = None,
    max_seqlen_k = 0,
    layout = 0
):
    """
    If k and v are not None, k_cache and v_cache will be updated *inplace* with the new values from
    k and v. This is useful for incremental decoding: you can pass in the cached keys/values from
    the previous step, and update them with the new keys/values from the current step, and do
    attention with the updated cache, all in 1 kernel.

    If you pass in k / v, you must make sure that the cache is large enough to hold the new values.
    For example, the KV cache could be pre-allocated with the max sequence length, and you can use
    cache_seqlens to keep track of the current sequence lengths of each sequence in the batch.

    Also apply rotary embedding if rotary_cos and rotary_sin are passed in. The key @k will be
    rotated by rotary_cos and rotary_sin at indices cache_seqlens, cache_seqlens + 1, etc.
    If causal or local (i.e., window_size != (-1, -1)), the query @q will be rotated by rotary_cos
    and rotary_sin at indices cache_seqlens, cache_seqlens + 1, etc.
    If not causal and not local, the query @q will be rotated by rotary_cos and rotary_sin at
    indices cache_seqlens only (i.e. we consider all tokens in @q to be at position cache_seqlens).

    See tests/test_flash_attn.py::test_flash_attn_kvcache for examples of how to use this function.

    Supports multi-query and grouped-query attention (MQA/GQA) by passing in KV with fewer heads
    than Q. Note that the number of heads in Q must be divisible by the number of heads in KV.
    For example, if Q has 6 heads and K, V have 2 heads, head 0, 1, 2 of Q will attention to head
    0 of K, V, and head 3, 4, 5 of Q will attention to head 1 of K, V.

    If causal=True, the causal mask is aligned to the bottom right corner of the attention matrix.
    For example, if seqlen_q = 2 and seqlen_k = 5, the causal mask (1 = keep, 0 = masked out) is:
        1 1 1 1 0
        1 1 1 1 1
    If seqlen_q = 5 and seqlen_k = 2, the causal mask is:
        0 0
        0 0
        0 0
        1 0
        1 1
    If the row of the mask is all zero, the output will be zero.

    If window_size != (-1, -1), implements sliding window local attention. Query at position i
    will only attend to keys between
    [i + seqlen_k - seqlen_q - window_size[0], i + seqlen_k - seqlen_q + window_size[1]] inclusive.

    Note: Does not support backward pass.

    Arguments:
        q: (batch_size, seqlen, nheads, headdim)
        k_cache: (batch_size_cache, seqlen_cache, nheads_k, headdim) if there's no block_table,
            or (num_blocks, page_block_size, nheads_k, headdim) if there's a block_table (i.e. paged KV cache)
            page_block_size must be a multiple of 256.
        v_cache: (batch_size_cache, seqlen_cache, nheads_k, headdim) if there's no block_table,
            or (num_blocks, page_block_size, nheads_k, headdim) if there's a block_table (i.e. paged KV cache)
        k [optional]: (batch_size, seqlen_new, nheads_k, headdim). If not None, we concatenate
            k with k_cache, starting at the indices specified by cache_seqlens.
        v [optional]: (batch_size, seqlen_new, nheads_k, headdim). Similar to k.
        rotary_cos [optional]: (seqlen_ro, rotary_dim / 2). If not None, we apply rotary embedding
            to k and q. Only applicable if k and v are passed in. rotary_dim must be divisible by 16.
        rotary_sin [optional]: (seqlen_ro, rotary_dim / 2). Similar to rotary_cos.
        cache_seqlens: int, or (batch_size,), dtype torch.int32. The sequence lengths of the
            KV cache.
        cache_batch_idx: (batch_size,), dtype torch.int32. The indices used to index into the KV cache.
            If None, we assume that the batch indices are [0, 1, 2, ..., batch_size - 1].
            If the indices are not distinct, and k and v are provided, the values updated in the cache
                 might come from any of the duplicate indices.
        cache_leftpad: (batch_size,), dtype torch.int32. The index that the KV cache starts. If None, assume 0.
        block_table [optional]: (batch_size, max_num_blocks_per_seq), dtype torch.int32.
        softmax_scale: float. The scaling of QK^T before applying softmax.
            Default to 1 / sqrt(headdim).
        causal: bool. Whether to apply causal attention mask (e.g., for auto-regressive modeling).
        window_size: (left, right). If not (-1, -1), implements sliding window local attention.
        softcap: float. Softcapping is unsupported; values <= 0 disable it.
        rotary_interleaved: bool. Only applicable if rotary_cos and rotary_sin are passed in.
            If True, rotary embedding will combine dimensions 0 & 1, 2 & 3, etc. If False,
            rotary embedding will combine dimensions 0 & rotary_dim / 2, 1 & rotary_dim / 2 + 1
            (i.e. GPT-NeoX style).
        alibi_slopes: (nheads,) or (batch_size, nheads), fp32. A bias of
            (-alibi_slope * |i + seqlen_k - seqlen_q - j|)
            is added to the attention score of query i and key j.
        num_splits: int. If > 1, split the key/value into this many chunks along the sequence.
           If num_splits == 1, we don't split the key/value. If num_splits == 0, we use a heuristic
           to automatically determine the number of splits.
           Don't change this unless you know what you are doing.
        return_softmax_lse: bool. Whether to return the logsumexp of the attention scores.

    Return:
        out: (batch_size, seqlen, nheads, headdim).
        softmax_lse [optional, if return_softmax_lse=True]: (batch_size, nheads, seqlen). The
            logsumexp of each row of the matrix QK^T * scaling (e.g., log of the softmax
            normalization factor).
    """
    _check_softcap(softcap)
    assert k_cache.stride(-1) == 1, "k_cache must have contiguous last dimension"
    assert v_cache.stride(-1) == 1, "v_cache must have contiguous last dimension"
    q, k, v = [maybe_contiguous(x) for x in (q, k, v)]
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)
    if cache_seqlens is not None and isinstance(cache_seqlens, int):
        cache_seqlens = torch.full(
            (k_cache.shape[0],), cache_seqlens, dtype=torch.int32, device=k_cache.device
        )
        cache_seqlens = maybe_contiguous(cache_seqlens)
    cache_batch_idx = maybe_contiguous(cache_batch_idx)
    block_table = maybe_contiguous(block_table)
    assert q.shape[-1] %64 == 0 and q.shape[-1]<=256, f"UnSupport q.shape[-1]: {q.shape[-1]}"
    if out==None:
        if q.dtype == torch.float8_e4m3fn or q.dtype == torch.float8_e5m2:
            out = torch.empty(q.size(),device = q.device,dtype=torch.bfloat16)
        else :
            out = torch.empty_like(q)
    flash_attn_cuda.paged_attention(out,q,k_cache,v_cache,softmax_scale,block_table,
        cache_seqlens,alibi_slopes,kv_cache_dtype,q_scale,k_scale,v_scale,max_seqlen_k,s_aux,layout,
        window_size[0],window_size[1],causal)
    return out


def fa_sparse_attention_prefill(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    packed_regions: torch.Tensor,
    region_counts: torch.Tensor,
    *,
    num_kv_groups: int,
    region_size: int = 8,
    softmax_scale: Optional[float] = None,
    block_regions: int = 16,
    logical_regions: Optional[torch.Tensor] = None,
    q_positions: Optional[torch.Tensor] = None,
    request_indices: Optional[torch.Tensor] = None,
    block_q: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """BF16 Stage-5 region attention, with the standard Triton call signature.

    Q is [M,H,D], K/V [tokens,G,D], packed int32 [G*M,topk] and counts
    int32 [G*M]. Packing is physical_region | (valid_tokens << 24).
    Returns BF16 output and FP32 natural-log LSE; empty rows are (0,-inf).
    Requires D=192; supports 1..16 heads/group and vector-aligned rows.
    The optional query-tiled path is not part of this Stage-5/6 port.
    block_regions is a compatibility hint; the FA kernel uses a fixed tile.
    """
    if logical_regions is not None:
        raise NotImplementedError("query-tiled sparse prefill is not included in the Stage-5/6 port")
    if block_regions <= 0:
        raise ValueError("block_regions must be positive")
    out, lse = flash_attn_cuda.fa_sparse_attention_prefill(
        query, key_cache, value_cache, packed_regions, region_counts,
        num_kv_groups, region_size, softmax_scale,
    )
    return out, lse


def fa_sparse_attention_decode(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    packed_regions: torch.Tensor,
    region_counts: torch.Tensor,
    kv_seqlens: torch.Tensor,
    *,
    num_kv_groups: int,
    region_size: int = 8,
    softmax_scale: Optional[float] = None,
    num_splits: int = 1,
    block_regions: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stage-6 decode with BF16 Q/K/V and output.

    num_splits is accepted for call compatibility but ignored. Internal parts
    are selected and merged before returning final BF16 [B,H,192] output and
    FP32 natural-log [B,H] LSE. No public partial states are returned.
    Requires D=192; other shape/alignment rules match fa_sparse_attention_prefill.
    Empty states are (0,-inf). block_regions is accepted as a compatibility tuning hint.
    """
    if block_regions <= 0:
        raise ValueError("block_regions must be positive")
    # The C++ entry point also enforces final-state output for direct callers.
    num_splits = 1
    out, lse = flash_attn_cuda.fa_sparse_attention_decode(
        query, key_cache, value_cache, packed_regions, region_counts, kv_seqlens,
        num_kv_groups, region_size, softmax_scale, num_splits,
    )
    return out, lse


def fa_sparse_attention_prefill_fp8(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    packed_regions: torch.Tensor,
    region_counts: torch.Tensor,
    *,
    num_kv_groups: int,
    region_size: int = 8,
    softmax_scale: Optional[float] = None,
    block_regions: int = 16,
    logical_regions: Optional[torch.Tensor] = None,
    q_positions: Optional[torch.Tensor] = None,
    request_indices: Optional[torch.Tensor] = None,
    block_q: int = 128,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stage-5 region attention with BF16 Q/output and E4M3FN K/V.

    Q is [M,H,D], K/V [tokens,G,D], packed int32 [G*M,topk] and counts
    int32 [G*M]. Packing is physical_region | (valid_tokens << 24).
    FP8 values represent cache * k_scale/v_scale (positive finite host scalars).
    Returns BF16 output and FP32 natural-log LSE; empty rows are (0,-inf).
    Requires D=192; supports 1..16 heads/group and vector-aligned rows.
    The optional query-tiled path is not part of this Stage-5/6 port.
    block_regions is a compatibility hint; the FA kernel uses a fixed tile.
    """
    if logical_regions is not None:
        raise NotImplementedError("query-tiled sparse prefill is not included in the Stage-5/6 port")
    if block_regions <= 0:
        raise ValueError("block_regions must be positive")
    out, lse = flash_attn_cuda.fa_sparse_attention_prefill_fp8(
        query, key_cache, value_cache, packed_regions, region_counts,
        num_kv_groups, region_size, softmax_scale, k_scale, v_scale,
    )
    return out, lse


def fa_sparse_attention_decode_fp8(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    packed_regions: torch.Tensor,
    region_counts: torch.Tensor,
    kv_seqlens: torch.Tensor,
    *,
    num_kv_groups: int,
    region_size: int = 8,
    softmax_scale: Optional[float] = None,
    num_splits: int = 1,
    block_regions: int = 16,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stage-6 decode with BF16 Q/output and E4M3FN K/V.

    num_splits is accepted for call compatibility but ignored. Internal parts
    are selected and merged before returning final BF16 [B,H,192] output and
    FP32 natural-log [B,H] LSE. No public partial states are returned.
    Requires D=192; other shape/alignment rules match fa_sparse_attention_prefill_fp8.
    FP8 values represent cache * k_scale/v_scale (positive finite host scalars).
    Empty states are (0,-inf). block_regions is accepted as a compatibility tuning hint.
    """
    if block_regions <= 0:
        raise ValueError("block_regions must be positive")
    # The C++ entry point also enforces final-state output for direct callers.
    num_splits = 1
    out, lse = flash_attn_cuda.fa_sparse_attention_decode_fp8(
        query, key_cache, value_cache, packed_regions, region_counts, kv_seqlens,
        num_kv_groups, region_size, softmax_scale, num_splits, k_scale, v_scale,
    )
    return out, lse


def _mqa_paged_score_func(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    num_columns: Optional[int] = None,
    score_scale: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """BF16 paged MQA scores and visible compressed-block counts.

    Matches QSA's qsa_mqa_paged argument order. Each head's FP32 dot product
    is rectified before summing; score_scale is a DIVISOR (default sqrt(D)).
    Returns FP32 [M, columns] logits and int32 [M] counts. Invalid scores
    are -inf. Q/K and page-table strides are preserved, not copied.
    Positions are contiguous int64; request IDs/lengths are contiguous int32.
    Zero columns return zero counts (the source leaves those uninitialized).
    """
    logits, visible_blocks = flash_attn_cuda._mqa_paged_score(
        q, k_cache, page_table, token_to_req, query_positions,
        sequence_lengths, compress_ratio, num_columns, score_scale,
    )
    return logits, visible_blocks


def qsa_paged_select_tokens_func(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_topk: int = 2048,
    compress_ratio: int = 4,
    *,
    max_seq_len: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
    score_scale: Optional[float] = None,
    workspace_mib: int = 128,
    deterministic: bool = False,
) -> torch.Tensor:
    """Select request-relative token positions for sparse paged attention.

    q is BF16 [rows, index_heads, dim]. k_cache holds compressed BF16 index
    keys [pages, compressed_page_size, 1, dim]. page_table maps requests to
    these compressed pages. token_to_req and sequence_lengths are int32;
    query_positions are zero-based int64 positions in the original sequence.

    The selector scores visible, completed compression groups, takes up to
    token_topk // compress_ratio groups, and appends the visible unfinished
    group's tokens. token_topk must be a positive multiple of compress_ratio.
    By default, cutoff ties and block order are unspecified, and tokens
    within a block are emitted in ascending order. With deterministic=True,
    equal FP32 scores prefer larger request-relative block indices. Valid
    tokens, including the causal tail, are emitted in descending logical
    order. This fixes selection and ordering for identical scores.
    The int32 result has shape [rows, token_topk + compress_ratio - 1],
    with -1 in unused slots.
    Supply a contiguous out of this shape for
    writeback. Pass the result directly to either sparse paged attention API.

    max_seq_len is an optional host upper bound on the batch sequence length
    in original tokens. It must cover all requests, including every replay
    when used with a graph. Omitting it uses the compressed page table capacity.
    workspace_mib budgets the FP32 logits per row chunk; a single row can
    exceed this budget. Grouped decode also uses per-row histogram, metadata
    and candidate storage (up to 130 KiB plus metadata per row).
    score_scale is the positive divisor of the summed
    rectified head scores, defaulting to sqrt(dim).
    """
    selector = flash_attn_cuda.qsa_paged_select_tokens
    args = (
        q, k_cache, page_table, token_to_req, query_positions, sequence_lengths,
        token_topk, compress_ratio, max_seq_len, out, score_scale, workspace_mib,
    )
    result = selector(*args, deterministic=True) if deterministic else selector(*args)
    return result if out is None else out


def _kv_page_views(k_cache, v_cache, kv_layout, block_size):
    # BLHNC is a per-layer NHD view with non-standard outer strides.
    layout = kv_layout.upper()
    if layout == "HND":
        k_cache, v_cache = k_cache.transpose(1, 2), v_cache.transpose(1, 2)
    elif layout not in ("NHD", "BLHNC"):
        raise ValueError("expected NHD, HND or BLHNC KV views")
    if block_size is not None and block_size != k_cache.shape[1]:
        raise ValueError("block_size must match the page dimension")
    return k_cache, v_cache


def _dmtp_splits(batch, window_size, kv_heads):
    # Measured on gfx936 (80 CU, two KV heads). num_splits overrides this default.
    profile = ((1, 16), (4, 10), (16, 5), (32, 2)) if window_size > 0 else (
        (1, 80), (4, 40), (8, 20), (16, 10), (32, 5), (64, 3))
    for limit, splits in profile:
        if batch <= limit:
            return max(1, (2 * splits + kv_heads - 1) // kv_heads)
    return 1


@_torch_custom_op_wrapper("flash_attn::_dmtp_paged_attention_fp8",
                          mutates_args=("out", "partial_o", "partial_lse"), device_types="cuda")
def _dmtp_paged_attention_fp8(
    q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
    block_table: torch.Tensor, seq_lens: torch.Tensor, out: torch.Tensor,
    partial_o: Optional[torch.Tensor], partial_lse: Optional[torch.Tensor],
    q_len: int, window_size: int, softmax_scale: float, num_splits: int,
    k_scale: float, v_scale: float,
) -> None:
    flash_attn_cuda.dmtp_paged_attention_fp8(
        q, k_cache, v_cache, block_table, seq_lens, out, partial_o, partial_lse,
        q_len, window_size, softmax_scale, num_splits, k_scale, v_scale,
    )


def dmtp_paged_attn_fp8_func(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    q_len: Optional[int] = None,
    window_size: int = -1,
    softmax_scale: float = 0.0625,
    num_splits: Optional[int] = None,
    block_size: Optional[int] = None,
    kv_layout: str = "NHD",
    out: Optional[torch.Tensor] = None,
    workspace=None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> torch.Tensor:
    """Noncausal paged draft attention with BF16 Q and E5M2 (or raw byte) KV.

    Q is [B,L,Hq,256] or [B*L,Hq,256]. All L queries use the same visible KV
    prefix per request, restricted to its last window_size tokens if positive.
    Invalid physical pages inside the window are masked. An empty window
    returns zeros. The block table and per-request lengths use int32.
    Optional FP32 workspace (partial_o, partial_lse) needs B*L*Hq*num_splits
    slots of 256 and 1 elements respectively. No per-device shared scratch.
    """
    k_cache, v_cache = _kv_page_views(k_cache, v_cache, kv_layout, block_size)
    batch = seq_lens.numel()
    if out is None:
        out = torch.empty_like(q)
    if not q.numel():
        return out
    if q_len is None:
        q_len = q.shape[1] if q.ndim == 4 else q.shape[0] // max(1, batch)
    if num_splits is None:
        num_splits = _dmtp_splits(batch, window_size, max(1, k_cache.size(2)))
    partial_o = partial_lse = None
    if num_splits > 1:
        if workspace is None:
            slots = q.numel() // q.shape[-1] * num_splits
            partial_o = q.new_empty((slots, q.shape[-1]), dtype=torch.float32)
            partial_lse = q.new_empty((slots,), dtype=torch.float32)
        elif hasattr(workspace, "partial_o"):
            partial_o, partial_lse = workspace.partial_o, workspace.partial_lse
        else:
            partial_o, partial_lse = workspace
    _dmtp_paged_attention_fp8(
        q, k_cache, v_cache, block_table, seq_lens, out, partial_o, partial_lse,
        q_len, window_size, softmax_scale, num_splits, k_scale, v_scale,
    )
    return out


@_torch_custom_op_wrapper("flash_attn::_store_kv_fp8",
                          mutates_args=("k_cache", "v_cache"), device_types="cuda")
def _store_kv_fp8(
    k: torch.Tensor, v: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
    slot_mapping: torch.Tensor, k_scale: float, v_scale: float,
) -> None:
    flash_attn_cuda.store_kv_fp8(k, v, k_cache, v_cache, slot_mapping, k_scale, v_scale)


def store_kv_fp8_func(
    k: torch.Tensor, v: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
    slot_mapping: torch.Tensor, *, block_size: Optional[int] = None,
    kv_layout: str = "NHD", k_scale: float = 1.0, v_scale: float = 1.0,
) -> None:
    """Write BF16 K/V [T,Hkv,256] divided by their scales into E5M2 cache slots.
    Negative slots skip padding. Cache tensors are updated in place.
    Scales are positive FP32 values. Both KV writers multiply BF16 by the
    FP32 reciprocal before rounding to E5M2.
    """
    k_cache, v_cache = _kv_page_views(k_cache, v_cache, kv_layout, block_size)
    _store_kv_fp8(k, v, k_cache, v_cache, slot_mapping, k_scale, v_scale)


# A local copy follows the lifetime of the backing storage. A physical page
# number or an allocator address alone can be reused by unrelated requests.
_qsa_rope_copies = weakref.WeakKeyDictionary()


def _qsa_rope_copy(state):
    storage = state.untyped_storage()
    layers = _qsa_rope_copies.setdefault(storage, {})
    layout = (state.storage_offset(), state.shape[:2], state.stride()[:2])
    copy = layers.get(layout)
    if copy is None:
        # Allocate during warmup. A zero fill captured in a graph would erase
        # history on every replay. Only warm caches participate in recovery.
        if torch.cuda.is_current_stream_capturing():
            return None
        width = 128 + 4 * 4  # BF16 key and four int64 fields, matching HistoryRow.
        copy = state.new_zeros((state.size(0) * state.size(1) + 1, width))
        layers[layout] = copy
    return copy


# Keep defaults on the public wrapper only. Torch may elide a trailing
# defaulted mutable tensor before its custom-op version counter is updated.
@_torch_custom_op_wrapper(
    "flash_attn::_qsa_prepare_fp8", device_types="cuda",
    mutates_args=(
        "idx_q_out",
        "state_cache",
        "compressed_cache",
        "main_q_out",
        "main_gate_out",
        "main_k_cache",
        "main_v_cache",
        "rope_valid",
    ),
)
def _qsa_prepare_fp8(
    idx_q: torch.Tensor,
    idx_k: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    idx_q_norm_w: torch.Tensor,
    idx_k_norm_w: torch.Tensor,
    idx_eps: float,
    idx_q_out: torch.Tensor,
    state_cache: torch.Tensor,
    state_slots: torch.Tensor,
    state_block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_cache: torch.Tensor,
    compressed_slots: torch.Tensor,
    k_work_metadata: torch.Tensor,
    compress_ratio: int,
    mrope_sec1: int,
    mrope_sec2: int,
    is_k_mrope: bool,
    cache_has_rope_pos: bool,
    main_qkv: torch.Tensor,
    main_q_norm_w: torch.Tensor,
    main_k_norm_w: torch.Tensor,
    main_eps: float,
    main_q_out: torch.Tensor,
    main_gate_out: torch.Tensor,
    main_k_cache: torch.Tensor,
    main_v_cache: torch.Tensor,
    main_slot_mapping: torch.Tensor,
    main_k_scale_t: Optional[torch.Tensor],
    main_v_scale_t: Optional[torch.Tensor],
    main_k_scale: float,
    main_v_scale: float,
    rope_valid: Optional[torch.Tensor],
) -> None:
    flash_attn_cuda.qsa_prepare_fp8(
        idx_q, idx_k, positions, cos_sin_cache, idx_q_norm_w, idx_k_norm_w, idx_eps,
        idx_q_out, state_cache, state_slots, state_block_table, query_start_loc,
        logical_positions, compressed_cache, compressed_slots, k_work_metadata,
        compress_ratio, mrope_sec1, mrope_sec2, is_k_mrope, cache_has_rope_pos,
        main_qkv, main_q_norm_w, main_k_norm_w, main_eps, main_q_out, main_gate_out,
        main_k_cache, main_v_cache, main_slot_mapping, main_k_scale_t, main_v_scale_t,
        main_k_scale, main_v_scale, rope_valid,
        _qsa_rope_copy(state_cache) if cache_has_rope_pos else None,
    )


@_torch_register_fake_wrapper("flash_attn::_dmtp_paged_attention_fp8")
@_torch_register_fake_wrapper("flash_attn::_store_kv_fp8")
@_torch_register_fake_wrapper("flash_attn::_qsa_prepare_fp8")
def _qsa_inplace_fake(*args, **kwargs):
    # All three operators write into caller-supplied tensors.
    return None


def _qsa_scale_args(scale):
    # Keep tensor scales on device so graph replays observe updated values.
    return (scale, 1.0) if isinstance(scale, torch.Tensor) else (None, float(scale))


def qsa_prepare_fp8_func(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    eps: float,
    q_out: torch.Tensor,
    state_cache: torch.Tensor,
    state_slots: torch.Tensor,
    state_block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_cache: torch.Tensor,
    compressed_slots: torch.Tensor,
    k_work_metadata: torch.Tensor,
    *,
    compress_ratio: int = 4,
    mrope_section: Optional[Tuple[int, int, int]] = (11, 11, 10),
    cache_has_rope_pos: bool = True,
    main_qkv: torch.Tensor,
    main_q_norm_weight: torch.Tensor,
    main_k_norm_weight: torch.Tensor,
    main_eps: float,
    main_k_cache: torch.Tensor,
    main_v_cache: torch.Tensor,
    main_slot_mapping: torch.Tensor,
    main_k_scale: Union[float, torch.Tensor] = 1.0,
    main_v_scale: Union[float, torch.Tensor] = 1.0,
    main_q_out: Optional[torch.Tensor] = None,
    main_gate_out: Optional[torch.Tensor] = None,
    rope_valid: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fuse QSA indexer and main Q/K/V preparation for E5M2 or BF16 KV.

    The indexer uses 128 channels and the main attention uses 256. Positions
    are [T] or [3,T] with 64 rotary channels. Writes q_out, state, compressed K
    and both paged caches in place. Returns main Q and its unactivated gate.
    Main KV uses [pages, page_size, heads, 256] views. For FP8, pass positive
    scales as numbers or scalar FP32 tensors on the same device.
    k_work_metadata contains (request, group) rows, including group 0 for
    a request that only updates its history and emits no compressed key.

    A 1-D decode can follow a visual prefix. Restore damaged historical
    coordinates only when a local copy matches every required key and index.
    Without a match the result is unreliable (estimated or zero placeholder).
    To detect this, pass an int32 device scalar rope_valid initialized to 1.
    Any failure clears it to 0. Discard outputs and cache updates on failure.
    Invalid current coordinates trigger a device trap if no flag was supplied.
    """
    T = q.size(0)
    q, k = q.flatten(1), k.flatten(1)
    main_hk = main_k_cache.size(2)
    main_d = main_k_cache.size(3)
    main_hq = main_qkv.size(1) // (2 * main_d) - main_hk
    if main_q_out is None:
        main_q_out = torch.empty((T, main_hq, main_d), dtype=torch.bfloat16, device=q.device)
    if main_gate_out is None:
        main_gate_out = torch.empty((T, main_hq, main_d), dtype=torch.bfloat16, device=q.device)
    if T == 0:
        return main_q_out, main_gate_out

    sec = mrope_section if mrope_section is not None else (0, 0, 0)
    ks_t, ks_f = _qsa_scale_args(main_k_scale)
    vs_t, vs_f = _qsa_scale_args(main_v_scale)

    _qsa_prepare_fp8(
        maybe_contiguous(q), maybe_contiguous(k), positions.to(torch.int64),
        cos_sin_cache.contiguous(),
        q_norm_weight.to(torch.bfloat16).contiguous(),
        k_norm_weight.to(torch.bfloat16).contiguous(),
        float(eps),
        q_out,
        state_cache,
        state_slots.to(torch.int64).contiguous(),
        state_block_table.to(torch.int32).contiguous(),
        query_start_loc.to(torch.int32).contiguous(),
        logical_positions.to(torch.int32).contiguous(),
        compressed_cache,
        compressed_slots.to(torch.int64).contiguous(),
        k_work_metadata.to(torch.int32).contiguous(),
        int(compress_ratio),
        int(sec[1]),
        int(sec[2]),
        bool(mrope_section),
        bool(cache_has_rope_pos),
        maybe_contiguous(main_qkv),
        main_q_norm_weight.to(torch.bfloat16).contiguous(),
        main_k_norm_weight.to(torch.bfloat16).contiguous(),
        float(main_eps),
        main_q_out,
        main_gate_out,
        main_k_cache,
        main_v_cache,
        main_slot_mapping.to(torch.int64).contiguous(),
        ks_t,
        vs_t,
        ks_f,
        vs_f,
        rope_valid,
    )
    return main_q_out, main_gate_out


def sparse_gqa_paged_attn_func(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """BF16 sparse GQA directly over paged K/V, without repacking.

    Matches QSA's qsa_sparse_paged_attention argument order and out writeback.
    Q/out are [M,Hq,D]; caches [pages,page_size,Hkv,D]; indices [M,topk].
    Indices are request-relative, retain duplicates, and already encode the
    causal selection. Negative indices, invalid requests/pages are masked;
    empty rows return zero. Only the last dimensions must be contiguous.
    Metadata is int32. D is a power of two >=16. Scale is fixed at D**-0.5
    and applied after FP32 QK. Split-K uses FP32 partials and log2 LSE.
    No host synchronization; uses the current stream and supports graphs.
    Optional BF16 gate [M,Hq,D] applies sigmoid gating at the final store.
    """
    result = flash_attn_cuda.sparse_gqa_paged_attention(
        q, k_cache, v_cache, logical_indices, block_table, token_to_req, out, gate,
    )
    return result if out is None else out


def sparse_gqa_paged_attn_fp8_func(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    k_scale: Optional[torch.Tensor] = None,
    v_scale: Optional[torch.Tensor] = None,
    *,
    kv_cache_dtype: Optional[str] = None,
    gate: Optional[torch.Tensor] = None,
    context_lengths: Optional[Union[List[int], Tuple[int, ...]]] = None,
    query_lengths: Optional[Union[List[int], Tuple[int, ...]]] = None,
) -> torch.Tensor:
    """Paged QSA with BF16 Q/output, E4M3FN or E5M2 KV, and device scales.

    Preserves sparse_gqa_paged_attn_func metadata, strides and out identity.
    k_scale/v_scale are required same-device contiguous FP32 tensors, numel=1;
    valid finite scales are the caller/writer's responsibility. No host read.
    K scale multiplies FP32 QK; V scale multiplies normalized FP32 partials.
    Native FP8 dtype selects the format. Raw uint8 requires kv_cache_dtype
    ('fp8_e4m3' or 'fp8_e5m2'); bytes are reinterpreted, never re-quantized.
    FNUZ and per-head scales are not supported. Uses the current stream and
    reads scales on every graph replay. BF16 Q/P MMAC, not FP8 Q/P compute.
    Optional BF16 gate [M,Hq,D] applies sigmoid gating at the final store.
    Optional context_lengths is a list or tuple of host KV lengths in tokens,
    in block_table row order. It sizes the gfx936 G8 paired reader workspace
    independently of page-table padding. When both hints are omitted, eligible
    gfx936 G8 long prefill batches infer consecutive request ranges from
    token_to_req on device and pack selected KV within a bounded workspace.
    Other batches keep the default workspace policy. Indices outside the
    workspace use the regular reader, including when KV grows on graph replay.
    query_lengths optionally describes the consecutive query rows per request,
    in the same order. The sum must equal the row count. Both host hints are
    for scheduling only. The device token_to_req always selects the KV pages.
    """
    kwargs = {}
    for name, values in (("context_lengths", context_lengths), ("query_lengths", query_lengths)):
        if values is not None:
            if not isinstance(values, (tuple, list)) or any(type(n) is not int for n in values):
                raise TypeError(f"{name} must be a list or tuple of host integers")
            kwargs[name] = values
    result = flash_attn_cuda.sparse_gqa_paged_attention_fp8(
        q, k_cache, v_cache, logical_indices, block_table, token_to_req,
        out, k_scale, v_scale, kv_cache_dtype, gate, **kwargs,
    )
    return result if out is None else out


def sparse_gqa_attention_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    dout: torch.Tensor,
    kv_blocks: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    q_blocks: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    mask: torch.Tensor,
    scale: float = 0.0625,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """BF16 sparse GQA backward with shared or per-sample FlexAttention masks.

    Q/out/dout are contiguous [B, Hq, Sq, 256]. K is contiguous
    [B, Hkv, Sk, 256]. V has the same shape as K, with contiguous or
    token-major storage. Hq = 8 * Hkv. Sq and Sk independently range
    from 1 to 16384. Use the forward scale, raw output, FP32 log2 LSE
    [B, Hq, Sq] and zero dout for dummy-only queries.

    For R = ceil(Sq/64), C = ceil(Sk/64), kv_blocks has int32 partial
    counts [N, 1, R] and indices [N, 1, R, C] followed by full counts
    and indices. q_blocks lists the transposed relations, swapping R/C.
    Lists must be unique and disjoint. N is B or 1 for shared lists.
    All heads share the contiguous partial mask, bool [B or 1, Sq, Sk]
    (or flattened) or uint8 [B or 1, Sq, ceil(Sk/8)], low bit first.
    Full blocks include only in-range tokens.
    """
    return tuple(flash_attn_cuda.sparse_gqa_attention_backward(
        q, k, v, out, lse, dout, kv_blocks, q_blocks, mask, scale
    ))



def spas_fa2_attn_meansim_cuda(
    q,
    k,
    v,
    *,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    smooth_k=True,
    simthreshd1=0.6,
    cdfthreshd=0.98,
    attention_sink=False,
    block_m=64,
    block_k=64,
    pv_threshold=50.0,
    enable_dynamic_skip=False,
    return_softmax_lse=False,
    return_sparsity=False,
    out=None,
):
    raise ValueError("Not surpport spas_fa2_attn_meansim_cuda.Please use SpargeAttn")

def spas_fa2_attn_meansim_topk_cuda(
    q,
    k,
    v,
    *,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    smooth_k=True,
    simthreshd1=-0.1,
    topk=0.5,
    attention_sink=False,
    block_m=64,
    block_k=64,
    pv_threshold=50.0,
    enable_dynamic_skip=False,
    return_softmax_lse=False,
    return_sparsity=False,
    out=None,
):
    raise ValueError("Not surpport spas_fa2_attn_meansim_cuda.Please use SpargeAttn")

def sparse_attn_with_sla(
    q,
    k,
    v,
    topk=0.2,
    feature_map="softmax",
    use_bf16=True,
    use_fp8=False,
    *,
    return_sparsity=False,
):
    raise ValueError("Not surpport sparse_attn_with_sla.Please use SpargeAttn")


def sparse_attn_func(
    q,
    k,
    v,
    block_count,
    block_offset,
    column_count,
    column_index,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    softcap=0.0, # 0.0 means deactivated
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    *,
    return_softmax_lse=False,
    out=None,
    pv_threshold=50.0,         # Dynamic PV skip threshold
    enable_dynamic_skip=False, # Enable dynamic PV skip optimization (disabled by default for dense scenarios)
    is_sla=False,
    lse_out=None,
):
    raise ValueError("Not surpport sparse_attn_func. Please use SpargeAttn")

def _require_hg_varlen_symbol(name: str):
    symbol = getattr(flash_attn_cuda, name, None)
    if symbol is None:
        raise RuntimeError(
            f"{name} is unavailable in this build. Rebuild flash_attn with HAS_HG_DISPATCH enabled."
        )
    return symbol


def _validate_hg_paged_kv_contract(k_cache, v_cache) -> None:
    if k_cache.dim() != 4 or v_cache.dim() != 4:
        raise ValueError("HG paged KV cache expects k and v to both be 4D tensors")
    if k_cache.shape[0] != v_cache.shape[0]:
        raise ValueError("HG paged KV cache expects k and v to agree on num_blocks")
    if k_cache.shape[1] != v_cache.shape[1] or k_cache.shape[2] != v_cache.shape[2]:
        raise ValueError(
            "HG paged KV cache expects "
            "k=[num_blocks, page_block_size, num_heads_k, d_qk], "
            "v=[num_blocks, page_block_size, num_heads_k, d_v]"
        )
