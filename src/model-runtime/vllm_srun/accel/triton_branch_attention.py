"""State-once attention in one launch per layer: every state and every question block, without copying a key.

A state-once forward (``engines/native/models/branch.py``) packs states and the
question blocks that branch from them in one row, and a block's queries attend
to its state's keys and to its own. A variable-length kernel reads one run of
keys per segment, so each block needs a copy of its state's keys in front of
its own: a request of 1,024 questions over an 18,000-token state copies 18
million keys a layer. This kernel takes a work list instead
(``models/branch_tiles.py``): each tile of queries names the state keys all of
its queries read, in place, and the run of keys that holds its queries' own
segments, where a query sees only its segment (up to itself where the layer is
causal). States within themselves are tiles of the same list, so a layer's
attention is one launch.

The softmax accumulates ``exp2(score)`` without a running maximum. That is
exact as long as no score leaves FP32's exponent range, so the kernel is only
for models that norm their queries and keys (``fits``): Muse Glimmer's scores
stay within +-44, 2**63 at most. Queries and keys multiply in BF16 with FP32
accumulation and the probabilities round to BF16 before the value product, as
flash attention computes them. Without a running maximum the largest
probability is no exact 1, so the row's sum adds the rounded probabilities: a
query that attends to one key then gets that key's value exactly.

One program per tile and head reads ``KEYS`` keys at a time. ``QUERIES``,
``KEYS`` and the launch options are the fastest of a sweep on one MI300X: 450
TFLOP/s over an 18,000-token state, against about 200 for 64 x 64 tiles.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from ..engines.native.models.branch_tiles import Tiles

QUERIES = 128
KEYS = 32
LOG2E = math.log2(math.e)
# Bits of FP32's exponent the largest score may use: room for a sum over 2**24 keys and for the values.
MAX_BITS = 96.0
OPTIONS = {
    "num_warps": 4,
    "num_stages": 1,
    "waves_per_eu": 2,
    "matrix_instr_nonkdim": 16,
    "allow_flush_denorm": True,
}


def fits(largest_score: float) -> bool:
    """Whether scores of at most ``largest_score`` keep every sum of the kernel in FP32's range."""
    return largest_score * LOG2E <= MAX_BITS


@triton.jit
def _branch_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    tiles_ptr,
    rows_ptr,
    H,
    KV,
    groups,
    scale,
    window,
    D: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    WINDOWED: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    head = tl.program_id(1)
    tile = tiles_ptr + tl.program_id(0) * 6
    first, count = tl.load(tile), tl.load(tile + 1)
    state, state_end = tl.load(tile + 2), tl.load(tile + 3)
    own, own_end = tl.load(tile + 4), tl.load(tile + 5)
    lanes, dims = tl.arange(0, M), tl.arange(0, D)
    inside = lanes < count
    rows = (first + lanes).to(tl.int64)
    q_rows = rows * (H * D) + head * D
    q = tl.load(
        q_ptr + q_rows[:, None] + dims[None, :], mask=inside[:, None], other=0.0
    )
    # Each query's own key, and its segment's first key and end.
    place = tl.load(rows_ptr + rows * 3, mask=inside, other=0)
    begin = tl.load(rows_ptr + rows * 3 + 1, mask=inside, other=0)
    end = tl.load(rows_ptr + rows * 3 + 2, mask=inside, other=0)
    k_base = k_ptr + head // groups * D
    v_base = v_ptr + head // groups * D
    total = tl.zeros([M], tl.float32)
    acc = tl.zeros([M, D], tl.float32)
    for start in range(state, state_end, N):
        keys = start + tl.arange(0, N)
        held = keys < state_end
        k_rows = keys.to(tl.int64) * (KV * D)
        k = tl.load(
            k_base + k_rows[None, :] + dims[:, None], mask=held[None, :], other=0.0
        )
        seen = held[None, :]
        if WINDOWED:
            # A block's positions follow its state's: query ``place - begin`` of it reaches this far back.
            seen = seen & (
                keys[None, :] > (state_end + place - begin)[:, None] - window
            )
        p = tl.where(seen, tl.math.exp2(tl.dot(q, k) * scale), 0.0).to(
            v_ptr.dtype.element_ty
        )
        total += tl.sum(p.to(tl.float32), axis=1)
        v = tl.load(
            v_base + k_rows[:, None] + dims[None, :], mask=held[:, None], other=0.0
        )
        acc = tl.dot(p, v, acc)
    for start in range(own, own_end, N):
        keys = start + tl.arange(0, N)
        held = keys < own_end
        k_rows = keys.to(tl.int64) * (KV * D)
        k = tl.load(
            k_base + k_rows[None, :] + dims[:, None], mask=held[None, :], other=0.0
        )
        seen = (keys[None, :] >= begin[:, None]) & (keys[None, :] < end[:, None])
        if CAUSAL:
            seen = seen & (keys[None, :] <= place[:, None])
        if WINDOWED:
            seen = seen & (keys[None, :] > place[:, None] - window)
        p = tl.where(seen, tl.math.exp2(tl.dot(q, k) * scale), 0.0).to(
            v_ptr.dtype.element_ty
        )
        total += tl.sum(p.to(tl.float32), axis=1)
        v = tl.load(
            v_base + k_rows[:, None] + dims[None, :], mask=held[:, None], other=0.0
        )
        acc = tl.dot(p, v, acc)
    tl.store(
        o_ptr + q_rows[:, None] + dims[None, :],
        (acc / total[:, None]).to(o_ptr.dtype.element_ty),
        mask=inside[:, None],
    )


def branch_attention(
    q: Any, k: Any, v: Any, tiles: Tiles, scale: float, window: int | None = None
) -> Any:
    """Attention of the queries ``q`` ``[rows, heads, d]`` over the keys and values ``k`` / ``v`` ``[keys, kv
    heads, d]``, each tile of ``tiles`` over the keys it names; contiguous BF16 or FP16 tensors, ``d`` a power of
    two, scores within ``fits``.

    ``window`` (with the tiles of a sliding layer) keeps a query to the keys
    of the last ``window`` positions up to its own.
    """
    rows, heads, d = q.shape
    kv = k.shape[1]
    out = torch.empty((rows, heads, d), dtype=q.dtype, device=q.device)
    _branch_attention_kernel[(tiles.count, heads)](
        q,
        k,
        v,
        out,
        tiles.tiles,
        tiles.rows,
        heads,
        kv,
        heads // kv,
        scale * LOG2E,
        window or 0,
        D=d,
        M=QUERIES,
        N=KEYS,
        WINDOWED=window is not None,
        CAUSAL=tiles.causal,
        **OPTIONS,
    )
    return out


# What a caller needs of the kernel besides calling it: its tile's queries, and whether a model's scores fit it.
branch_attention.queries = QUERIES  # type: ignore[attr-defined]
branch_attention.fits = fits  # type: ignore[attr-defined]
