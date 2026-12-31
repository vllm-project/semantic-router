"""FP32 products from weights held in BF16, for a CPU without the memory to hold them in FP32.

A checkpoint stores its linear weights in BF16, and widening one to FP32 is
exact. So a layer that holds the stored weight and widens it for each product
gives ``F.linear`` the operands it gets from a weight held in FP32: the answers
are the same bit for bit, in about half the memory. The price is the widening,
once per layer and forward, which weighs most on short inputs
(``docs/records/cpu-bf16-held-fp32.md``). The runtime takes it only where the
FP32 weights would not fit (``placement.place``).
"""

from __future__ import annotations

import threading

import torch
from torch import nn
from torch.nn import functional as F

_SCRATCH = threading.local()


def _widened(weight: torch.Tensor) -> torch.Tensor:
    """``weight`` in FP32, in memory the thread's next call reuses: fresh pages would cost more than the copy."""
    if weight.dtype == torch.float32:
        return weight
    held: torch.Tensor | None = getattr(_SCRATCH, "held", None)
    if held is None or held.numel() < weight.numel():
        with torch.inference_mode(False):
            held = _SCRATCH.held = torch.empty(weight.numel(), dtype=torch.float32)
    return held[: weight.numel()].view(weight.shape).copy_(weight)


class WidenedLinear(nn.Linear):
    """An ``nn.Linear`` that holds a BF16 weight and multiplies in FP32."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, _widened(self.weight), self.bias)


def hold_stored(linear: nn.Linear) -> nn.Module:
    """``linear`` (on the meta device, before its checkpoint loads) as a layer that keeps a weight stored in BF16."""
    with torch.device("meta"):
        held = WidenedLinear(
            linear.in_features, linear.out_features, linear.bias is not None
        )
    held.weight, held.bias = linear.weight, linear.bias
    return held
