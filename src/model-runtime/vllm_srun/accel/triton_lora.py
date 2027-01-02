"""LoRA updates of a few rows of a packed forward in two small kernels around the factors' matrix products.

A branch adapter (``engines/native/models/branch_lora.py``) adds ``scaling * B A x`` in FP32, rounded to the rows'
dtype, to a projection's product at its own rows. In PyTorch operations that is six or seven launches a projection:
the rows picked, widened, two products, the scale, the rounding, the sum put back. Most of a forward of a few hundred
rows went there. Here the rows are picked and widened once for every projection that reads the same input
(``take_rows``), their A factors multiply in one product, and each projection's B product, its rounding and its sum
are one launch (``add_update``), in place.

``add_update`` works in tiles of ``TILE`` rows that share one adapter, so a tile loads its B factors once. A listed
row of -1 is padding: it reads zeros and writes nothing. On an MI325X it takes 6 us for 160 rows of 12,288 columns and
51 us for 2,304, half of what the B product alone takes before its rounding and its sum.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

TILE = 32
COLUMNS = 64
BLOCK = 4096


@triton.jit
def _take_rows(X, ROWS, OUT, stride, n_cols, BLOCK: tl.constexpr):
    listed = tl.program_id(0).to(tl.int64)
    row = tl.load(ROWS + listed)
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < n_cols
        x = tl.load(X + row * stride + cols, mask=mask & (row >= 0), other=0.0)
        tl.store(OUT + listed * n_cols + cols, x.to(tl.float32), mask=mask)


def take_rows(x: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """``x[rows].float()`` of a ``[T, C]`` tensor, zeros where a row is -1."""
    count, cols = rows.shape[0], x.shape[1]
    out = torch.empty((count, cols), dtype=torch.float32, device=x.device)
    _take_rows[(count,)](
        x,
        rows,
        out,
        x.stride(0),
        cols,
        BLOCK=min(triton.next_power_of_2(cols), BLOCK),
        num_warps=8,
    )
    return out


@triton.jit
def _add_update(
    Y, H, B, ROWS, SLOTS, stride_y, stride_h, n_cols,
    RANK: tl.constexpr, TILE: tl.constexpr, COLUMNS: tl.constexpr,
):  # fmt: skip
    tile = tl.program_id(0).to(tl.int64)
    listed = tile * TILE + tl.arange(0, TILE)
    cols = tl.program_id(1) * COLUMNS + tl.arange(0, COLUMNS)
    in_row = cols < n_cols
    slot = tl.load(SLOTS + tile)
    row = tl.load(ROWS + listed)
    ranks = tl.arange(0, RANK)
    h = tl.load(H + listed[:, None] * stride_h + ranks[None, :])
    factors = B + (slot * n_cols + cols[:, None]) * RANK + ranks[None, :]
    b = tl.load(factors, mask=in_row[:, None], other=0.0)
    # Full FP32: this GPU's fast FP32 product keeps ten bits of the mantissa.
    update = tl.dot(h, tl.trans(b), input_precision="ieee", out_dtype=tl.float32)
    where = Y + row[:, None] * stride_y + cols[None, :]
    mask = (row >= 0)[:, None] & in_row[None, :]
    y = tl.load(where, mask=mask, other=0.0).to(tl.float32)
    rounded = update.to(Y.dtype.element_ty).to(tl.float32)
    tl.store(where, (y + rounded).to(Y.dtype.element_ty), mask=mask)


def add_update(
    y: torch.Tensor,
    h: torch.Tensor,
    b: torch.Tensor,
    rows: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    """``y[rows] += (h @ b[slot].T).to(y.dtype)`` in place: ``y`` ``[T, out]``, ``h`` ``[listed, rank]``, ``b``
    ``[adapters, out, rank]`` with their scaling, ``rows`` the listed rows (-1: none) and ``slots`` each tile's
    adapter."""
    _, cols, rank = b.shape
    _add_update[(slots.shape[0], triton.cdiv(cols, COLUMNS))](
        y,
        h,
        b,
        rows,
        slots,
        y.stride(0),
        h.stride(0),
        cols,
        RANK=rank,
        TILE=TILE,
        COLUMNS=COLUMNS,
        num_warps=2,
    )
