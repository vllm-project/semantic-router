"""The sandwich between two blocks of a decoder that norms each block's output, in one kernel.

A Muse Glimmer layer norms a block's output, adds it to the residual stream
and norms the sum for the next block: five kernels a layer in
``triton_gfx942``'s exact fusions, each writing rows the next one reads back.
``norm_add_rmsnorm`` holds a row in registers from the block's output to the
next block's input, so it reads and writes each value once: 0.155 ms against
0.30 at 8,192 rows of 6,656 on one MI300X. An FP8 model takes the normed rows
as FP8 codes and their scales, which saves the quantizer's pass too (0.14 ms
against 0.34).

The kernel sums a row in the order its threads hold it, not in ATen's, so a
norm can round otherwise: 3 in a million sums and 1 in 100,000 normed values
move by one BF16 step. It is an approximate kernel, for families that consent
to it on a record.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def _norm_add_rmsnorm_kernel(
    delta_ptr,
    res_ptr,
    post_ptr,
    weight_ptr,
    hidden_ptr,
    out_ptr,
    scale_ptr,
    H,
    inv_h,
    post_eps,
    eps,
    fmax,
    inverse_fmax,
    CODES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < H
    offs = row * H + cols
    d = tl.load(delta_ptr + offs, mask=m, other=0.0).to(tl.float32)
    d = d * tl.math.rsqrt(tl.sum(d * d, axis=0) * inv_h + post_eps)
    d = (d * tl.load(post_ptr + cols, mask=m, other=0.0)).to(tl.bfloat16)
    x = tl.load(res_ptr + offs, mask=m, other=0.0).to(tl.float32)
    x = (x + d.to(tl.float32)).to(tl.bfloat16)
    tl.store(hidden_ptr + offs, x, mask=m)
    x = x.to(tl.float32)
    x = x * tl.math.rsqrt(tl.sum(x * x, axis=0) * inv_h + eps)
    y = (x * tl.load(weight_ptr + cols, mask=m, other=0.0)).to(tl.bfloat16)
    if CODES:
        # as ``triton_fp8.quantize_rows``
        y = y.to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(y), axis=0), 1e-12) * inverse_fmax
        tl.store(scale_ptr + row, scale)
        y = tl.minimum(tl.maximum(y * tl.math.div_rn(1.0, scale), -fmax), fmax)
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=m)


def norm_add_rmsnorm(
    delta: Any,
    residual: Any,
    post_weight: Any,
    post_eps: float,
    weight: Any,
    eps: float,
    codes: torch.dtype | None = None,
) -> tuple[Any, Any, Any]:
    """``hidden = residual + norm(delta)`` and the norm of ``hidden``, on contiguous BF16 rows.

    Each norm is ``x * rsqrt(mean(x^2) + eps) * weight`` with an FP32 weight
    (``1 + w`` of a centred norm), rounded to BF16, and the sum rounds to
    BF16. With ``codes``, an FP8 dtype, the normed rows come quantized as
    ``triton_fp8.quantize_rows`` quantizes them: codes, and scales ``[rows,
    1]`` as the third value (else None).
    """
    H = residual.shape[-1]
    rows = residual.numel() // H
    device = residual.device
    hidden = torch.empty_like(residual)
    out = torch.empty(residual.shape, dtype=codes or torch.bfloat16, device=device)
    scale = torch.empty((rows, 1), device=device) if codes is not None else None
    fmax = torch.finfo(codes).max if codes is not None else 1.0
    _norm_add_rmsnorm_kernel[(rows,)](
        delta,
        residual,
        post_weight,
        weight,
        hidden,
        out,
        post_weight if scale is None else scale,
        H,
        1.0 / H,
        post_eps,
        eps,
        fmax,
        (torch.tensor(1.0) / torch.tensor(fmax)).item(),
        CODES=codes is not None,
        BLOCK=triton.next_power_of_2(H),
        num_warps=4,
    )
    return hidden, out, scale
