"""Batch-invariant attention for CUDA: each row's output is the same alone, padded beside longer rows, or packed with others.

PyTorch's SDPA picks its kernel from the mask (flash attention without one,
the memory-efficient kernel with one), so a decoder row padded beside longer
rows runs another kernel than the row alone, and its attention moves by
rounding. This kernel runs one program per row, head and block of ``BLOCK_M``
queries, and reduces the keys in blocks of ``BLOCK_N`` in order, from the
first key, whatever the batch, padding or mask form: a key outside the row,
past a causal query, or masked by a boolean or additive mask adds an exact
zero. Queries and keys multiply in the input dtype with FP32 accumulation, and
the probabilities round to the input dtype before the value product, as flash
attention does. Their row sums come from a matrix product with ones too: a
``tl.sum`` adds in the order of the layout the compiler picks, and a mask
changes that layout. It is the ``invariant`` variant of ``sdpa`` and
``varlen_attention``.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

BLOCK_M = 64
BLOCK_N = 64


@triton.jit
def _attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    mask_ptr,
    cu_ptr,
    stride_qb,
    stride_qh,
    stride_qt,
    stride_kb,
    stride_kh,
    stride_kt,
    stride_vb,
    stride_vh,
    stride_vt,
    stride_ob,
    stride_oh,
    stride_ot,
    stride_mb,
    stride_mh,
    stride_mq,
    stride_mk,
    heads,
    groups,
    q_len,
    k_len,
    scale,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CAUSAL: tl.constexpr,
    ADDITIVE_MASK: tl.constexpr,
    VARLEN: tl.constexpr,
    IEEE: tl.constexpr,
):
    block = tl.program_id(0)
    row = tl.program_id(1) // heads
    head = tl.program_id(1) % heads
    kv_head = head // groups
    if VARLEN:
        start = tl.load(cu_ptr + row)
        q_len = tl.load(cu_ptr + row + 1) - start
        k_len = q_len
        first = start.to(tl.int64)
        q_base = q_ptr + first * stride_qt + head * stride_qh
        k_base = k_ptr + first * stride_kt + kv_head * stride_kh
        v_base = v_ptr + first * stride_vt + kv_head * stride_vh
        o_base = o_ptr + first * stride_ot + head * stride_oh
    else:
        index = row.to(tl.int64)
        q_base = q_ptr + index * stride_qb + head * stride_qh
        k_base = k_ptr + index * stride_kb + kv_head * stride_kh
        v_base = v_ptr + index * stride_vb + kv_head * stride_vh
        o_base = o_ptr + index * stride_ob + head * stride_oh
        m_base = mask_ptr + index * stride_mb + head * stride_mh
    if block * BLOCK_M < q_len:
        queries = block * BLOCK_M + tl.arange(0, BLOCK_M)
        dims = tl.arange(0, BLOCK_D)
        q_inside = (queries[:, None] < q_len) & (dims[None, :] < D)
        q = tl.load(
            q_base + queries[:, None] * stride_qt + dims[None, :],
            mask=q_inside,
            other=0.0,
        )
        m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)
        end = k_len
        if CAUSAL:
            end = tl.minimum(k_len, (block + 1) * BLOCK_M)
        for start_n in range(0, end, BLOCK_N):
            keys = start_n + tl.arange(0, BLOCK_N)
            k = tl.load(
                k_base + keys[None, :] * stride_kt + dims[:, None],
                mask=(keys[None, :] < k_len) & (dims[:, None] < D),
                other=0.0,
            )
            if IEEE:
                s = tl.dot(q, k, input_precision="ieee")
            else:
                s = tl.dot(q, k)
            s = s * scale
            valid = keys[None, :] < k_len
            if CAUSAL:
                valid = valid & (keys[None, :] <= queries[:, None])
            s = tl.where(valid, s, float("-inf"))
            if ADDITIVE_MASK:
                inside = (queries[:, None] < q_len) & (keys[None, :] < k_len)
                m_offsets = queries[:, None] * stride_mq + keys[None, :] * stride_mk
                s = s + tl.load(m_base + m_offsets, mask=inside, other=0.0).to(
                    tl.float32
                )
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp(m_i - m_safe)
            v = tl.load(
                v_base + keys[:, None] * stride_vt + dims[None, :],
                mask=(keys[:, None] < k_len) & (dims[None, :] < D),
                other=0.0,
            )
            p = tl.exp(s - m_safe[:, None]).to(v.dtype)
            ones = tl.full([BLOCK_N, 16], 1.0, v.dtype)
            if IEEE:
                sums = tl.dot(p, ones, input_precision="ieee")
                acc = tl.dot(p, v, acc * alpha[:, None], input_precision="ieee")
            else:
                sums = tl.dot(p, ones)
                acc = tl.dot(p, v, acc * alpha[:, None])
            l_i = l_i * alpha + tl.max(sums, 1)
            m_i = m_new
        out = tl.where(l_i[:, None] > 0, acc / l_i[:, None], 0.0)
        tl.store(
            o_base + queries[:, None] * stride_ot + dims[None, :],
            out.to(o_ptr.dtype.element_ty),
            mask=q_inside,
        )


def _last_dim_contiguous(x: torch.Tensor) -> torch.Tensor:
    return x if x.stride(-1) == 1 else x.contiguous()


def _attend(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    out: torch.Tensor,
    grid: tuple[int, int],
    strides: tuple[tuple[int, ...], ...],
    mask: torch.Tensor | None,
    mask_strides: tuple[int, ...],
    cu_seqlens: torch.Tensor | None,
    *,
    heads: int,
    groups: int,
    q_len: int,
    k_len: int,
    scale: float,
    causal: bool,
    varlen: bool,
) -> torch.Tensor:
    dim = query.shape[-1]
    block_d = max(16, triton.next_power_of_2(dim))
    _attention_kernel[grid](
        query,
        key,
        value,
        out,
        query if mask is None else mask,
        query if cu_seqlens is None else cu_seqlens,
        *strides[0],
        *strides[1],
        *strides[2],
        *strides[3],
        *mask_strides,
        heads,
        groups,
        q_len,
        k_len,
        scale,
        D=dim,
        BLOCK_D=block_d,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        CAUSAL=causal,
        ADDITIVE_MASK=mask is not None,
        VARLEN=varlen,
        IEEE=query.dtype == torch.float32,
        num_warps=4 if block_d <= 64 else 8,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return out


def sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None,
    *,
    scale: float,
    is_causal: bool,
    enable_gqa: bool,
) -> torch.Tensor:
    """``sdpa_ref`` over ``[B, H, T, D]`` inputs (keys with ``H / groups`` heads), batch-invariant.

    ``attn_mask`` is boolean (True attends) or additive, broadcast to
    ``[B, H, T, S]``; ``is_causal`` masks keys past each query. A boolean mask
    runs as its additive form (0 or -inf): loaded as booleans in the kernel, it
    moved padded rows by one bf16 ulp on sm_89.
    """
    query, key, value = (_last_dim_contiguous(x) for x in (query, key, value))
    batch, heads, length, _ = query.shape
    keys = key.shape[-2]
    out = torch.empty_like(query, memory_format=torch.contiguous_format)
    mask_strides: tuple[int, ...] = (0, 0, 0, 0)
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            attn_mask = torch.zeros_like(attn_mask, dtype=query.dtype).masked_fill_(
                ~attn_mask, float("-inf")
            )
        attn_mask = attn_mask.expand(batch, heads, length, keys)
        mask_strides = attn_mask.stride()
    return _attend(
        query,
        key,
        value,
        out,
        (triton.cdiv(length, BLOCK_M), batch * heads),
        tuple(x.stride()[:3] for x in (query, key, value, out)),
        attn_mask,
        mask_strides,
        None,
        heads=heads,
        groups=heads // key.shape[1],
        q_len=length,
        k_len=keys,
        scale=scale,
        causal=is_causal,
        varlen=False,
    )


def varlen_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    packed: Any,
    *,
    scale: float,
    groups: int,
) -> torch.Tensor:
    """``varlen_attention_ref`` over packed ``[T, H, D]`` rows, batch-invariant."""
    query, key, value = (_last_dim_contiguous(x) for x in (query, key, value))
    _, heads, _ = query.shape
    out = torch.empty_like(query, memory_format=torch.contiguous_format)
    return _attend(
        query,
        key,
        value,
        out,
        (triton.cdiv(packed.max_length, BLOCK_M), packed.rows * heads),
        tuple((0, x.stride(1), x.stride(0)) for x in (query, key, value, out)),
        None,
        (0, 0, 0, 0),
        packed.cu_seqlens_int32,
        heads=heads,
        groups=groups,
        q_len=packed.max_length,
        k_len=packed.max_length,
        scale=scale,
        causal=False,
        varlen=True,
    )
