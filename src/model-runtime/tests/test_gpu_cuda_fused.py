"""CUDA: Qwen3.5 fused layers and graph replay work without causal-conv1d, and fused layers keep gated adapters."""

from __future__ import annotations

import pytest
import torch
from vllm_srun.accel import gpu
from vllm_srun.accel.cuda import CUDAAccelerator
from vllm_srun.engines.native import fast
from vllm_srun.engines.native.models.gated_lora import Gate, GatedLinear
from vllm_srun.plugins.base import AdapterGate

from .test_gpu_fast_path import LENGTHS, batch, build, qwen3_5

pytestmark = pytest.mark.gpu


def _device():
    accelerator = CUDAAccelerator()
    if not accelerator.available():
        pytest.skip("needs a CUDA GPU")
    device = accelerator.devices()[0]
    if int((device.arch or "sm_0").removeprefix("sm_")) < 80:
        pytest.skip("fused kernels need Ampere or newer")
    return accelerator, device


def test_qwen35_fused_layers_and_graphs_without_causal_conv1d(monkeypatch):
    accelerator, device = _device()
    optional = gpu._optional
    monkeypatch.setattr(
        gpu,
        "_optional",
        lambda module, attribute: (
            None if module == "causal_conv1d" else optional(module, attribute)
        ),
    )
    module = build(qwen3_5(4, 256, 16, 2), 7, False, accelerator, device)
    kernels = module.kernels
    kernels.allow_approximate = True
    if kernels.select("chunk_gated_delta_rule").source != "fla":
        pytest.skip("needs FLA")
    if not kernels.has("add_rmsnorm"):
        pytest.skip("needs Triton")
    assert kernels.select("causal_conv1d").source == "torch-reference"
    assert kernels.has("gdn_prep")
    assert fast.fused_unavailable(module, kernels) is None
    assert fast.install_fused(module) == 4
    graphs = fast.Graphs(module, fast.causal_masks)
    generator = torch.Generator().manual_seed(11)
    for lengths in ([13], [5, 17, 33]):
        ids, mask = batch(lengths, generator, accelerator.torch_device(device))
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            eager = graphs(ids, mask, lengths).clone()
            assert torch.isfinite(eager).all()
            for _ in range(2):
                assert torch.equal(eager, graphs(ids, mask, lengths))
    assert not any(layer._fused_failed for layer in module.layers)
    receipt = graphs.receipt()
    assert receipt["failed"] == 0
    assert receipt["replays"] > 0


def gated(module, gate: Gate) -> None:
    generator = torch.Generator().manual_seed(5)
    device = next(module.parameters()).device
    for name, layer in list(module.named_modules()):
        if not isinstance(layer, torch.nn.Linear):
            continue
        parent, _, attr = name.rpartition(".")
        wrapped = GatedLinear(layer, gate)
        for adapter in ("one", "two"):
            a = torch.randn(8, layer.in_features, generator=generator) * 0.02
            b = torch.randn(layer.out_features, 8, generator=generator) * 0.02
            wrapped.add(adapter, a.to(device), b.to(device), 2.0)
        setattr(module.get_submodule(parent), attr, wrapped)


def test_fused_layers_keep_gated_adapters():
    """Decision 3.0 sizes as vela3 holds them: BF16 without autocast, noncausal, left-padded rows.

    The fused layers add each adapter's update on its rows only, and drift from
    the eager layers no more with an adapter on than with every adapter off.
    """
    accelerator, device = _device()
    config = {**qwen3_5(4, 1024, 16, 8), "attention_mode": "noncausal_full_attention"}
    gate = Gate()
    reference, module = (
        build(config, 7, False, accelerator, device).to(torch.bfloat16)
        for _ in range(2)
    )
    for backbone in (reference, module):
        gated(backbone, gate)
    module.kernels.allow_approximate = True
    if fast.fused_unavailable(module, module.kernels) is not None:
        pytest.skip("needs Triton and FLA")
    assert fast.install_fused(module) == len(module.layers)
    generator = torch.Generator().manual_seed(17)
    torch_device = accelerator.torch_device(device)
    for lengths in LENGTHS:
        ids, mask = batch(lengths, generator, torch_device)
        ids, mask = ids.flip(1), mask.flip(1)
        rows = tuple(row % 2 == 0 for row in range(len(lengths)))
        out, drift = {}, {}
        with torch.inference_mode():
            for adapter in (None, AdapterGate("one"), AdapterGate("two", rows)):
                with gate.on(adapter):
                    want = reference(ids, mask)
                    got = module(ids, mask)
                name = adapter and adapter.name
                out[name] = got
                drift[name] = (got - want).float().norm() / want.float().norm()
            with gate.on(AdapterGate("two")):
                every = module(ids, mask)
        assert max(drift["one"], drift["two"]) <= 2 * drift[None], (lengths, drift)
        assert not torch.equal(every, out[None])
        for row, on in enumerate(rows):
            assert torch.equal(out["two"][row], (every if on else out[None])[row])
        assert not torch.equal(out["one"], out[None])
    assert not any(layer._fused_failed for layer in module.layers)
