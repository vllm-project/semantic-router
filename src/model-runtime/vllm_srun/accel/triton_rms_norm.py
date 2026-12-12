"""Batch-invariant RMS normalization in one Triton kernel (the ``invariant`` variant of ``rms_norm``).

PyTorch's ``mean`` over the last dimension picks its reduction from the row
count, so a row's FP32 sum of squares can round differently alone and inside
a batch (on an H200, 1,024 and 4,096 columns from 16 rows on). Here one
program reduces one row in fixed blocks, whatever the row count. Ported from
``rms_norm_batch_invariant`` in vLLM's
``vllm/model_executor/determinism/batch_invariant.py`` (Apache-2.0), without
its weight and residual: the modules apply their own weight to the result.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

BLOCK = 1024


@triton.jit
def _normalize_rows(X, Y, n_cols, stride_x, eps, BLOCK: tl.constexpr):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)  # rows * stride passes 2**31 on long prompts
    x_row = X + row * stride_x
    total = tl.zeros((1,), dtype=tl.float32)
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(x_row + cols, mask=cols < n_cols, other=0.0).to(tl.float32)
        total += tl.sum(x * x)
    scale = tl.rsqrt(total / n_cols + eps)
    y_row = Y + row * n_cols
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < n_cols
        x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(y_row + cols, x * scale, mask=mask)


def rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """``kernels.rms_norm_ref`` with each row reduced on its own, so its result never depends on the batch."""
    rows = x.reshape(-1, x.shape[-1])
    if rows.stride(-1) != 1:
        rows = rows.contiguous()
    out = torch.empty(rows.shape, dtype=torch.float32, device=x.device)
    _normalize_rows[(rows.shape[0],)](
        rows, out, rows.shape[1], rows.stride(0), eps, BLOCK=BLOCK
    )
    return out.view(x.shape)
