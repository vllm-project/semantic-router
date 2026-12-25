"""A linear layer whose rows never depend on the batch: one Triton matrix product with a fixed tiling (CUDA).

cuBLAS picks its algorithm, tiling and split-K from the product's shape, so a
row can round differently alone and inside a batch. This kernel is vLLM's
persistent matrix product (``model_executor/determinism/batch_invariant.py``,
Apache-2.0) with one tiling per dtype, never chosen from the row count: each
output element sums its ``BLOCK_K`` slices of K in order, in one program, and
the row count is not specialized on. It rounds differently from cuBLAS, as any
other tiling would. The CUDA accelerator registers ``InvariantLinear`` as the
``invariant`` variant of the ``linear`` slot.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
from torch import nn

# vLLM's tilings: BF16 and FP16 inputs sum K in slices of 64, FP32 in slices of 32.
CONFIGS = {
    torch.bfloat16: {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64},
    torch.float16: {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64},
    torch.float32: {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32},
}
GROUP_M = 8


@triton.jit
def _tile(tile, group_tiles, tiles_m, GROUP_M: tl.constexpr):
    first_m = (tile // group_tiles) * GROUP_M
    group_m = min(tiles_m - first_m, GROUP_M)
    return first_m + (tile % group_m), (tile % group_tiles) // group_m


@triton.jit(do_not_specialize=["M"])
def _matmul(
    a_ptr,
    w_ptr,
    out_ptr,
    bias_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    IEEE: tl.constexpr,
):
    tiles_m = tl.cdiv(M, BLOCK_M)
    tiles_n = tl.cdiv(N, BLOCK_N)
    group_tiles = GROUP_M * tiles_n
    slice_k = tl.arange(0, BLOCK_K)
    for tile in tl.range(tl.program_id(axis=0), tiles_m * tiles_n, NUM_SMS):
        pid_m, pid_n = _tile(tile, group_tiles, tiles_m, GROUP_M)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rows = tl.max_contiguous(
            tl.multiple_of(tl.where(offs_m < M, offs_m, 0), BLOCK_M), BLOCK_M
        )
        cols = tl.max_contiguous(
            tl.multiple_of(tl.where(offs_n < N, offs_n, 0), BLOCK_N), BLOCK_N
        )
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for start in range(0, K, BLOCK_K):
            offs_k = start + slice_k
            a = tl.load(
                a_ptr + rows[:, None] * stride_am + offs_k[None, :] * stride_ak,
                mask=offs_k[None, :] < K,
                other=0.0,
            )
            w = tl.load(
                w_ptr + offs_k[:, None] * stride_wk + cols[None, :] * stride_wn,
                mask=offs_k[:, None] < K,
                other=0.0,
            )
            if IEEE:
                acc = tl.dot(a, w, acc, input_precision="ieee")
            else:
                acc = tl.dot(a, w, acc)
        if HAS_BIAS:
            acc += tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            acc.to(out_ptr.dtype.element_ty),
            mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
        )


@functools.cache
def _sms(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def matmul(
    rows: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    """``rows @ weight.T + bias`` for ``[M, K]`` rows and an ``[N, K]`` weight of the rows' dtype."""
    (m, k), n = rows.shape, weight.shape[0]
    out = torch.empty((m, n), device=rows.device, dtype=rows.dtype)
    if m == 0:
        return out
    config = CONFIGS[rows.dtype]
    sms = _sms(rows.device.index or 0)
    tiles = triton.cdiv(m, config["BLOCK_M"]) * triton.cdiv(n, config["BLOCK_N"])
    _matmul[(min(sms, tiles),)](
        rows,
        weight,
        out,
        bias,
        m,
        n,
        k,
        rows.stride(0),
        rows.stride(1),
        weight.stride(0),
        weight.stride(1),
        out.stride(0),
        out.stride(1),
        GROUP_M=GROUP_M,
        NUM_SMS=sms,
        HAS_BIAS=bias is not None,
        IEEE=rows.dtype == torch.float32,
        num_warps=8,
        num_stages=3,
        **config,
    )
    return out


class InvariantLinear(nn.Module):
    """An ``nn.Linear`` whose product runs ``matmul``, in the autocast dtype as ``F.linear`` would."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.weight = linear.weight
        self.bias = linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled("cuda")
            else x.dtype
        )
        out = matmul(
            x.reshape(-1, self.in_features).to(dtype).contiguous(),
            self.weight.to(dtype),
            None if self.bias is None else self.bias.to(dtype),
        )
        return out.reshape(*x.shape[:-1], self.out_features)
