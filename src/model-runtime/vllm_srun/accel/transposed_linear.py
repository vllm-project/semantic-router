"""Wide BF16 products with the weight held transposed, the operand order hipBLASLt multiplies fastest on gfx942.

``F.linear`` hands the GEMM a weight stored ``[out, in]``. Stored ``[in, out]``,
the same product takes other Tensile kernels: on one MI300X, MOBIUS-1's
projections of 1,024 to 65,536 rows run at 640 TFLOP/s on average instead of
595, and a request of 1,024 questions in 4.8 s instead of 5.2. A GEMM's
result depends on the order its kernel sums in, so the layer rounds otherwise
than ``F.linear``: it is an approximate kernel, for families that consent to it
on a record, and only where the family names the ``transposed`` variant.

The layer keeps the transposed weight only, so a model takes no more memory.
"""

from __future__ import annotations

import torch
from torch import nn

TRANSPOSED = "transposed"
# Narrower products (a key or value projection onto two heads, a vision tower's) keep ``F.linear``: they gain nothing.
MIN_FEATURES = 4096


class TransposedLinear(nn.Module):
    """``F.linear(x, weight, bias)`` as ``x @ packed`` with ``packed`` the weight transposed."""

    packed: torch.Tensor

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.register_buffer("packed", linear.weight.detach().t().contiguous())
        self.bias = linear.bias

    @property
    def weight_elements(self) -> int:
        return self.in_features * self.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.mm(x.reshape(-1, self.in_features), self.packed)
        if self.bias is not None:
            out = out + self.bias
        return out.view(*x.shape[:-1], self.out_features)


def lay_out(linear: nn.Linear) -> nn.Module:
    """``linear`` with its weight transposed when both sides are wide and it is BF16, else unchanged."""
    if (
        min(linear.in_features, linear.out_features) < MIN_FEATURES
        or linear.weight.dtype != torch.bfloat16
    ):
        return linear
    return TransposedLinear(linear)
