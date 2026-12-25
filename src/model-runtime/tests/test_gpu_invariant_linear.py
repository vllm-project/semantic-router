"""CUDA: the ``invariant`` linear variant answers each row the same alone or in any batch."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from vllm_srun.accel.cuda import CUDAAccelerator
from vllm_srun.accel.kernels import INVARIANT

pytestmark = pytest.mark.gpu

# Decision-2.0-Kai-0.6B's (out, in) linear shapes: q, k and v, o, gate and up, down.
SHAPES = ((2048, 1024), (1024, 1024), (1024, 2048), (3072, 1024), (1024, 3072))
ROWS = 256


def invariant_linear():
    accelerator = CUDAAccelerator()
    if not accelerator.available():
        pytest.skip("needs a CUDA GPU")
    kernels = accelerator.kernels(accelerator.devices()[0])
    kernels.use_variants({"linear": INVARIANT})
    kernel = kernels.select("linear")
    if kernel.variant != INVARIANT:
        pytest.skip("needs Triton on Ampere or newer")
    return kernel.fn


@pytest.mark.parametrize("bias", [False, True])
def test_each_row_answers_the_same_alone_and_in_any_batch(bias):
    make = invariant_linear()
    torch.manual_seed(0)
    for out_features, in_features in SHAPES:
        linear = nn.Linear(in_features, out_features, bias=bias, device="cuda")
        layer = make(linear)
        rows = torch.randn(ROWS, in_features, device="cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            alone = torch.cat([layer(rows[i : i + 1]) for i in range(ROWS)])
            for count in (2, 3, 8, 17, 64, 129, ROWS):
                assert torch.equal(layer(rows[:count]), alone[:count])
            assert torch.equal(layer(rows.view(16, 16, -1)).view(ROWS, -1), alone)
            reference = F.linear(rows, linear.weight, linear.bias)
        assert alone.dtype == torch.bfloat16
        torch.testing.assert_close(alone, reference, rtol=1.6e-2, atol=1e-2)


def test_fp32_rows_multiply_in_full_precision():
    make = invariant_linear()
    torch.manual_seed(0)
    for out_features, in_features in SHAPES:
        linear = nn.Linear(in_features, out_features, device="cuda")
        rows = torch.randn(ROWS, in_features, device="cuda")
        with torch.inference_mode():
            out = make(linear)(rows)
            exact = F.linear(
                rows.double(), linear.weight.double(), linear.bias.double()
            )
        assert out.dtype == torch.float32
        assert (out - exact).abs().max() < 1e-5 * exact.abs().max()
