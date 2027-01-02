"""The ``rms_norm`` slot: its reference keeps the norms' answers, its invariant variant keeps each row's."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from vllm_srun.accel.cuda import CUDAAccelerator
from vllm_srun.accel.kernels import INVARIANT, rms_norm_ref
from vllm_srun.accel.rocm import ROCmAccelerator
from vllm_srun.engines.native.models.common import (
    GatedRMSNorm,
    RMSNorm,
    ZeroCenteredRMSNorm,
)

EPS = 1e-6


def transformers_norm(kind: str, x, weight, gate):
    """The Transformers 5.17 Qwen3 and Qwen3.5 norms the modules reproduce."""
    hidden = x.to(torch.float32)
    hidden = hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + EPS)
    if kind == "zero":
        return (hidden * (1.0 + weight.float())).type_as(x)
    hidden = weight * hidden.to(x.dtype)
    if kind == "gated":
        return (hidden * F.silu(gate.to(torch.float32))).to(x.dtype)
    return hidden


@pytest.mark.parametrize("kind", ["rms", "zero", "gated"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_the_reference_slot_keeps_each_norms_answers(kind, dtype):
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(3, 5, 256, generator=generator).to(dtype) * 3
    gate = torch.randn(3, 5, 256, generator=generator).to(dtype)
    module = {"rms": RMSNorm, "zero": ZeroCenteredRMSNorm, "gated": GatedRMSNorm}[kind](
        256, EPS
    )
    with torch.no_grad():
        module.weight.normal_(generator=generator)
    assert module.normalize is rms_norm_ref
    with torch.no_grad():
        out = module(x, gate) if kind == "gated" else module(x)
    assert torch.equal(out, transformers_norm(kind, x, module.weight, gate))


@pytest.mark.gpu
@pytest.mark.parametrize("columns", [128, 256, 1024, 1025, 1500, 2048, 4096, 5120])
@pytest.mark.parametrize("strided", [False, True])
def test_the_invariant_variant_answers_each_row_the_same_in_any_batch(columns, strided):
    accelerator = ROCmAccelerator() if torch.version.hip else CUDAAccelerator()
    if not accelerator.available():
        pytest.skip("needs a CUDA or ROCm GPU")
    pytest.importorskip("triton")
    device = accelerator.devices()[0]
    if device.accelerator == "rocm" and device.arch != "gfx942":
        pytest.skip("needs gfx942 on ROCm")
    kernels = accelerator.kernels(device)
    assert kernels.select("rms_norm").source == "torch-reference"
    kernels.use_variants({"rms_norm": INVARIANT})
    if device.accelerator == "cuda" and kernels.select("rms_norm").source != "triton":
        pytest.skip("needs Triton on Ampere or newer")
    assert kernels.select("rms_norm").source == "triton"
    normalize = kernels("rms_norm")
    generator = torch.Generator().manual_seed(0)
    full = torch.randn(8192, columns * (2 if strided else 1), generator=generator)
    x = (full.to(torch.bfloat16) * 3).to(accelerator.torch_device(device))[:, :columns]
    alone = torch.cat([normalize(x[row : row + 1], EPS) for row in range(16)])
    torch.testing.assert_close(alone, rms_norm_ref(x[:16], EPS))
    for rows in (2, 8, 15, 16, 17, 100, 1024, 8192):
        batch = normalize(x[:rows], EPS)
        assert batch.dtype == torch.float32
        assert torch.equal(batch[: min(rows, 16)], alone[: min(rows, 16)])
        assert torch.equal(batch[rows - 1 :], normalize(x[rows - 1 : rows], EPS))
    assert normalize(x[:0], EPS).shape == (0, columns)
    padded = normalize(x[: 4 * 64].view(4, 64, columns), EPS)
    assert torch.equal(padded[0, :16], alone)


def test_approximate_normalize_falls_back_when_permission_cleared():
    """A bound approximate ``rms_norm`` falls back to the reference when permission is cleared."""
    from vllm_srun.accel.kernels import Kernel, reference_kernels
    from vllm_srun.engines.native.engine import _bound_kernel

    kernels = reference_kernels("npu:0")
    calls = []

    def approximate(x, eps):
        calls.append(1)
        return torch.zeros_like(x)

    kernels.register(Kernel("rms_norm", approximate, "torch-npu-fused", exact=False))
    kernels.consent(True)
    generator = torch.Generator().manual_seed(2)
    x = torch.randn(3, 5, 16, generator=generator).to(torch.bfloat16)
    module = RMSNorm(16, EPS)
    with torch.no_grad():
        module.weight.normal_(generator=generator)
    module.normalize = _bound_kernel(kernels, "rms_norm")
    with torch.no_grad():
        got = module(x)
    assert calls == [1]
    assert torch.equal(got, torch.zeros_like(x))
    kernels.allow_approximate = False
    with torch.no_grad():
        fallback = module(x)
    assert calls == [1]
    assert torch.equal(fallback, transformers_norm("rms", x, module.weight, None))


def test_generate_clears_a_bound_approximate_norm(monkeypatch):
    """``generate()`` disables a load-time bound approximate norm for greedy label text."""
    import threading
    from contextlib import nullcontext
    from types import SimpleNamespace

    from vllm_srun.accel.kernels import Kernel, reference_kernels
    from vllm_srun.engines.native import engine
    from vllm_srun.engines.native.models.qwen3_5 import Qwen3_5Backbone

    kernels = reference_kernels("npu:0")
    calls = []

    def approximate(x, eps):
        calls.append(1)
        return torch.zeros_like(x)

    kernels.register(Kernel("rms_norm", approximate, "torch-npu-fused", exact=False))
    kernels.consent(True)
    module = RMSNorm(16, EPS)
    module.normalize = engine._bound_kernel(kernels, "rms_norm")
    x = torch.zeros(1, 16, dtype=torch.bfloat16)
    backbone = Qwen3_5Backbone.__new__(Qwen3_5Backbone)
    object.__setattr__(backbone, "split", None)
    model = engine.NativeEngineModel.__new__(engine.NativeEngineModel)
    model.gate = SimpleNamespace(on=lambda _a: nullcontext())
    model.lm_head = torch.zeros(4, 4)
    model.device = torch.device("cpu")
    model.backbone = backbone
    model._backbone_lock = threading.Lock()
    model.threads_resolver = None
    model._cpu_threads = torch.get_num_threads()
    model.autocast = nullcontext
    model.kernels = kernels
    seen = []

    def fake_greedy(*_a, **_kw):
        with torch.no_grad():
            module(x)
        seen.append(kernels.allow_approximate)
        return [[1, 2]]

    monkeypatch.setattr("vllm_srun.engines.native.engine.greedy", fake_greedy)
    assert model.generate([[1]], max_new_tokens=2, eos_token_id=2, pad_token_id=0) == [
        [1, 2]
    ]
    assert seen == [False]
    assert calls == []
    assert kernels.allow_approximate is True
    with torch.no_grad():
        module(x)
    assert len(calls) == 1
