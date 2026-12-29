"""Per-row FP8 quantization of activations in one Triton kernel.

An FP8 linear layer (``engines/native/reduced.py``) multiplies FP8 weights with
FP8 activations scaled per row: each row's scale is its largest magnitude over
the FP8 format's largest value. Written with PyTorch operations the scaling
takes five kernels per call, which costs more than the FP8 matrix product
saves at the row counts the decision models run; this kernel reads each row
twice (its maximum, then the scaled values) and writes the FP8 row and its
scale, both equal bit for bit to the PyTorch quantization the released
remote code of FP8 packages runs (``mobius_quant.quantize_rows``).

Triton's launcher binds and specializes the arguments on every call, about
17 us of host time on an MI300X, more than the kernel itself takes, and
without graphs a model pays it once per FP8 layer and forward. The compiled
kernel of each argument shape is therefore launched directly after its first
call, once a direct launch has written the same bytes as the JIT path.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

BLOCK = 4096
# compiled kernel per argument shape, or None where only the JIT path launches it
_launches: dict[tuple, object] = {}


@triton.jit
def _quantize_rows(
    X, Q, S, n_cols, stride_x, stride_q, fmax, inverse_fmax, BLOCK: tl.constexpr
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)  # rows * stride passes 2**31 on long prompts
    x_row = X + row * stride_x
    peak = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(x_row + cols, mask=cols < n_cols, other=0.0).to(tl.float32)
        peak = tl.maximum(peak, tl.abs(x))
    # PyTorch's ``peak / fmax`` and ``1.0 / scale``, rounded as it rounds them: a tensor divided by a host scalar is
    # multiplied by the scalar's FP32 reciprocal, and a reciprocal is rounded to nearest.
    scale = tl.maximum(tl.max(peak, axis=0), 1e-12) * inverse_fmax
    tl.store(S + row, scale)
    inverse = tl.math.div_rn(1.0, scale)
    q_row = Q + row * stride_q
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(x_row + cols, mask=cols < n_cols, other=0.0).to(tl.float32)
        q = tl.minimum(tl.maximum(x * inverse, -fmax), fmax)
        tl.store(q_row + cols, q.to(Q.dtype.element_ty), mask=cols < n_cols)


def quantize_rows(
    x: torch.Tensor, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` [rows, cols] with unit column stride as ``dtype`` and its per-row FP32 scales [rows, 1]."""
    rows, cols = x.shape
    q = torch.empty((rows, cols), device=x.device, dtype=dtype)
    scale = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
    if not rows:
        return q, scale
    block = min(triton.next_power_of_2(cols), BLOCK)
    fmax = torch.finfo(dtype).max
    inverse_fmax = (torch.tensor(1.0) / torch.tensor(fmax)).item()
    args = (x, q, scale, cols, x.stride(0), q.stride(0), fmax, inverse_fmax)
    # every argument Triton specializes on: integer values, pointer alignment and each tensor's
    # 2**31-byte class (on AMD it reads a smaller tensor with 32-bit buffer offsets)
    large = tuple(t.numel() * t.element_size() >= 2**31 for t in (x, q, scale))
    key = (x.device, x.dtype, dtype, cols, x.stride(0), x.data_ptr() % 16, large)
    kernel = _launches.get(key)
    # Triton before 3.4 has no knobs; its launches take the JIT path only
    knobs = getattr(triton, "knobs", None)
    hooks = (
        None
        if knobs is None
        else (knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook)
    )
    # a hook (a profiler's) wants the launch metadata only the JIT path builds
    if (
        kernel is not None
        and hooks is not None
        and not any(getattr(h, "calls", h) for h in hooks)
    ):
        _launch(kernel, rows, (*args, block))
        return q, scale
    compiled = _quantize_rows[(rows,)](*args, BLOCK=block, num_warps=8)
    if key not in _launches and not torch.cuda.is_current_stream_capturing():
        _launches[key] = compiled if _direct_matches(compiled, args, block) else None
    return q, scale


@triton.jit
def _silu_mul_codes(
    G, U, Q, S, n_cols, stride_g, stride_u, fmax, inverse_fmax, BLOCK: tl.constexpr
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    g = tl.load(G + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U + row * stride_u + cols, mask=mask, other=0.0).to(tl.float32)
    s = (g / (1.0 + libdevice.exp(-g))).to(tl.bfloat16).to(tl.float32)
    x = (s * u).to(tl.bfloat16).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-12) * inverse_fmax
    tl.store(S + row, scale)
    q = tl.minimum(tl.maximum(x * tl.math.div_rn(1.0, scale), -fmax), fmax)
    tl.store(Q + row * n_cols + cols, q.to(Q.dtype.element_ty), mask=mask)


def silu_mul_codes(
    gate: torch.Tensor, up: torch.Tensor, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """``quantize_rows(silu_mul(gate, up), dtype)``, the same bits, without writing the product.

    One program holds a whole row in registers, so a row is read once.
    """
    rows, cols = gate.shape
    q = torch.empty((rows, cols), device=gate.device, dtype=dtype)
    scale = torch.empty((rows, 1), device=gate.device, dtype=torch.float32)
    fmax = torch.finfo(dtype).max
    _silu_mul_codes[(rows,)](
        gate,
        up,
        q,
        scale,
        cols,
        gate.stride(0),
        up.stride(0),
        fmax,
        (torch.tensor(1.0) / torch.tensor(fmax)).item(),
        BLOCK=triton.next_power_of_2(cols),
        num_warps=8,
        enable_fp_fusion=False,
    )
    return q, scale


@triton.jit
def _sigmoid_gate_codes(
    A, G, Q, S, n_cols, fmax, inverse_fmax, BLOCK: tl.constexpr
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    a = tl.load(A + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    s = (1.0 / (1.0 + libdevice.exp(-g))).to(tl.bfloat16).to(tl.float32)
    x = (a * s).to(tl.bfloat16).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-12) * inverse_fmax
    tl.store(S + row, scale)
    q = tl.minimum(tl.maximum(x * tl.math.div_rn(1.0, scale), -fmax), fmax)
    tl.store(Q + row * n_cols + cols, q.to(Q.dtype.element_ty), mask=mask)


def sigmoid_gate_codes(
    attended: torch.Tensor, gate: torch.Tensor, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """``quantize_rows(attended * sigmoid(gate), dtype)`` on contiguous BF16 rows, the bits of ``sigmoid_gate`` and
    ``quantize_rows``, without writing the product."""
    rows, cols = gate.shape
    q = torch.empty((rows, cols), device=gate.device, dtype=dtype)
    scale = torch.empty((rows, 1), device=gate.device, dtype=torch.float32)
    fmax = torch.finfo(dtype).max
    _sigmoid_gate_codes[(rows,)](
        attended,
        gate,
        q,
        scale,
        cols,
        fmax,
        (torch.tensor(1.0) / torch.tensor(fmax)).item(),
        BLOCK=triton.next_power_of_2(cols),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return q, scale


def _launch(kernel, rows: int, args: tuple) -> None:
    """``kernel`` on ``rows`` programs, its arguments as the JIT launcher passes them."""
    stream = triton.runtime.driver.active.get_current_stream(args[0].device.index)
    meta = kernel.function, kernel.packed_metadata, None, None, None
    kernel.run(rows, 1, 1, stream, *meta, *args)


def _direct_matches(kernel, args: tuple, block: int) -> bool:
    """Whether launching ``kernel`` directly writes what the JIT launch of ``args`` wrote."""
    x, q, scale = args[:3]
    q2, scale2 = torch.empty_like(q), torch.empty_like(scale)
    try:
        _launch(kernel, q.shape[0], (x, q2, scale2, *args[3:], block))
    except Exception:  # a Triton whose launcher takes other arguments
        return False
    return torch.equal(q2.view(torch.uint8), q.view(torch.uint8)) and torch.equal(
        scale2, scale
    )
