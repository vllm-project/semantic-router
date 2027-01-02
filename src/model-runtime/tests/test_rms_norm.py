"""The ``rms_norm`` slot: its reference keeps the norms' answers, its invariant variant keeps each row's."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from vllm_srun.accel.cuda import CUDAAccelerator
from vllm_srun.accel.kernels import INVARIANT, rms_norm_ref
from vllm_srun.accel.rocm import ROCmAccelerator
from vllm_srun.engines.native.models.common import (
    GatedMLP,
    GatedRMSNorm,
    RMSNorm,
    ZeroCenteredRMSNorm,
    fuse_swiglu,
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


@pytest.mark.parametrize("kind", ["rms", "zero", "gated"])
def test_the_weighted_slot_is_used_when_bound(kind):
    """A bound weighted slot receives the module's gamma and replaces its weight multiply."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(3, 5, 256, generator=generator).to(torch.bfloat16) * 3
    gate = torch.randn(3, 5, 256, generator=generator).to(torch.bfloat16)
    module = {"rms": RMSNorm, "zero": ZeroCenteredRMSNorm, "gated": GatedRMSNorm}[kind](
        256, EPS
    )
    with torch.no_grad():
        module.weight.normal_(generator=generator)
    seen = []

    def weighted(value, gamma, eps):
        seen.append(gamma)
        row = value.float()
        norm = row * torch.rsqrt(row.pow(2).mean(-1, keepdim=True) + eps)
        return (norm * gamma.float()).to(value.dtype)

    module.normalize_weighted = weighted
    with torch.no_grad():
        out = module(x, gate) if kind == "gated" else module(x)
    assert len(seen) == 1
    assert seen[0].dtype == x.dtype
    expected_gamma = (
        (1.0 + module.weight.float()).to(x.dtype)
        if kind == "zero"
        else module.weight.to(x.dtype)
    )
    assert torch.equal(seen[0], expected_gamma)
    torch.testing.assert_close(
        out,
        transformers_norm(kind, x, module.weight, gate).to(x.dtype),
        atol=2e-2,
        rtol=2e-2,
    )


def test_the_weighted_slot_declines_to_the_reference():
    """A weighted slot that returns None keeps the original normalize + weight path."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(3, 5, 256, generator=generator).to(torch.bfloat16) * 3
    module = ZeroCenteredRMSNorm(256, EPS)
    with torch.no_grad():
        module.weight.normal_(generator=generator)
    module.normalize_weighted = lambda value, gamma, eps: None
    with torch.no_grad():
        out = module(x)
    assert torch.equal(out, transformers_norm("zero", x, module.weight, None))


def test_add_fuses_residual_and_norm_when_bound():
    """``ZeroCenteredRMSNorm.add`` returns the residual sum and its norm from one slot."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(3, 5, 256, generator=generator).to(torch.bfloat16) * 3
    residual = torch.randn(3, 5, 256, generator=generator).to(torch.bfloat16)
    module = ZeroCenteredRMSNorm(256, EPS)
    with torch.no_grad():
        module.weight.normal_(generator=generator)
    calls = []

    def add(value, res, gamma, eps):
        calls.append((value, res, gamma, eps))
        summed = res + value
        row = summed.float()
        norm = row * torch.rsqrt(row.pow(2).mean(-1, keepdim=True) + eps)
        return summed, (norm * gamma.float()).to(value.dtype)

    module.add_normalize = add
    with torch.no_grad():
        summed, normed = module.add(x, residual)
    assert len(calls) == 1
    assert torch.equal(summed, residual + x)
    torch.testing.assert_close(normed, module(summed), atol=2e-2, rtol=2e-2)
    module.add_normalize = lambda value, res, gamma, eps: None
    with torch.no_grad():
        fallback_sum, fallback_norm = module.add(x, residual)
    assert torch.equal(fallback_sum, residual + x)
    assert torch.equal(fallback_norm, module(fallback_sum))


def test_swiglu_fusion_packs_the_projections_and_falls_back():
    """``fuse_swiglu`` merges gate/up into one linear and uses the bound op when it answers."""
    generator = torch.Generator().manual_seed(0)
    mlp = GatedMLP(32, 64).to(torch.bfloat16)
    x = torch.randn(4, 32, generator=generator).to(torch.bfloat16)
    with torch.no_grad():
        mlp.gate_proj.weight.normal_(generator=generator)
        mlp.up_proj.weight.normal_(generator=generator)
        mlp.down_proj.weight.normal_(generator=generator)
    with torch.no_grad():
        expected = mlp(x)

    calls = []

    def swiglu(packed):
        calls.append(packed.shape)
        gate, up = packed.split(packed.shape[-1] // 2, dim=-1)
        return torch.nn.functional.silu(gate) * up

    assert fuse_swiglu(mlp, swiglu) is True
    assert fuse_swiglu(mlp, swiglu) is False
    with torch.no_grad():
        got = mlp(x)
    assert calls == [(4, 128)]
    torch.testing.assert_close(got, expected, atol=2e-2, rtol=2e-2)
    mlp.swiglu = lambda packed: None
    with torch.no_grad():
        fallback = mlp(x)
    torch.testing.assert_close(fallback, expected, atol=2e-2, rtol=2e-2)


def test_gated_norm_uses_the_swiglu_slot_when_bound_and_falls_back():
    """``GatedRMSNorm`` packs ``[gate, normed]`` for the SwiGLU slot and falls back when it declines."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(4, 5, 128, generator=generator).to(torch.bfloat16) * 3
    gate = torch.randn(4, 5, 128, generator=generator).to(torch.bfloat16)
    module = GatedRMSNorm(128, EPS)
    with torch.no_grad():
        module.weight.normal_(generator=generator)
    with torch.no_grad():
        expected = module(x, gate)

    def weighted(value, gamma, eps):
        row = value.float()
        norm = row * torch.rsqrt(row.pow(2).mean(-1, keepdim=True) + eps)
        return (norm * gamma.float()).to(value.dtype)

    seen = []

    def swiglu(packed):
        seen.append(packed.shape)
        a, b = packed.split(packed.shape[-1] // 2, dim=-1)
        return torch.nn.functional.silu(a) * b

    module.normalize_weighted = weighted
    module.gate_swiglu = swiglu
    with torch.no_grad():
        got = module(x, gate)
    assert seen == [(4, 5, 256)]
    torch.testing.assert_close(got, expected, atol=2e-2, rtol=2e-2)
    module.gate_swiglu = lambda packed: None
    with torch.no_grad():
        fallback = module(x, gate)
    torch.testing.assert_close(fallback, expected, atol=2e-2, rtol=2e-2)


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


def test_bound_approximate_norm_rechecks_permission_at_dispatch():
    """An approximate norm selected at load stops when ``allows`` turns false."""
    from vllm_srun.accel.kernels import Kernel, reference_kernels
    from vllm_srun.engines.native.engine import _bound_kernel

    kernels = reference_kernels("npu:0")
    calls = []

    def approximate(value, gamma, eps):
        calls.append(1)
        return torch.zeros_like(value)

    kernels.register(
        Kernel("rms_norm_weighted", approximate, "torch-npu-fused", exact=False)
    )
    kernels.consent(True)
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(3, 5, 16, generator=generator).to(torch.bfloat16)
    module = RMSNorm(16, EPS)
    with torch.no_grad():
        module.weight.normal_(generator=generator)
    module.normalize_weighted = _bound_kernel(kernels, "rms_norm_weighted")
    with torch.no_grad():
        got = module(x)
    assert calls == [1]
    assert torch.equal(got, torch.zeros_like(x))
    kernels.allow_approximate = False
    with torch.no_grad():
        fallback = module(x)
    assert calls == [1]
    assert torch.equal(fallback, transformers_norm("rms", x, module.weight, None))


def test_approximate_normalize_falls_back_when_permission_cleared():
    """A bound approximate ``rms_norm`` (not weighted) also falls back to the reference."""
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
    kernels.allow_approximate = False
    with torch.no_grad():
        fallback = module(x)
    assert calls == []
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

    def approximate(value, gamma, eps):
        calls.append(1)
        return torch.zeros_like(value)

    kernels.register(
        Kernel("rms_norm_weighted", approximate, "torch-npu-fused", exact=False)
    )
    kernels.consent(True)
    module = RMSNorm(16, EPS)
    module.normalize_weighted = engine._bound_kernel(kernels, "rms_norm_weighted")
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
