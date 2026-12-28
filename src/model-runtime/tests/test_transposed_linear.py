"""Wide BF16 products with the weight held transposed: ``F.linear``'s values, and no second copy of the weight."""

from __future__ import annotations

import torch
from torch import nn
from vllm_srun.accel.transposed_linear import MIN_FEATURES, TransposedLinear, lay_out


def _linear(inputs: int, outputs: int, bias: bool, dtype: torch.dtype) -> nn.Linear:
    torch.manual_seed(0)
    return nn.Linear(inputs, outputs, bias=bias, dtype=dtype)


def test_wide_bf16_layers_are_transposed() -> None:
    for bias in (False, True):
        linear = _linear(MIN_FEATURES, MIN_FEATURES + 32, bias, torch.bfloat16)
        laid = lay_out(linear)
        assert isinstance(laid, TransposedLinear)
        assert laid.weight_elements == linear.weight.numel()
        assert [b.shape for b in laid.buffers()] == [linear.weight.t().shape]
        for shape in ((3,), (2, 5)):
            x = torch.randn(*shape, MIN_FEATURES, dtype=torch.bfloat16)
            out = laid(x)
            assert out.shape == (*shape, linear.out_features)
            assert torch.allclose(out.float(), linear(x).float(), rtol=0, atol=0.05)


def test_other_layers_stay() -> None:
    for linear in (
        _linear(MIN_FEATURES, 256, False, torch.bfloat16),
        _linear(MIN_FEATURES, MIN_FEATURES, False, torch.float32),
    ):
        assert lay_out(linear) is linear
