"""A CPU short of memory keeps BF16-stored linear weights in BF16 and computes the same FP32 answers from them."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from torch import nn
from vllm_srun import runtime as runtime_module
from vllm_srun.accel import cpu
from vllm_srun.accel.widened_linear import WidenedLinear
from vllm_srun.placement import place
from vllm_srun.plugins.base import BackboneSpec, DtypePolicy, ModelSpec
from vllm_srun.testing import mobius, vela3_d3

from .conftest import start_runtime

GIB = 1 << 30
SPEC = ModelSpec("tiny", BackboneSpec("qwen3", {}, ()), DtypePolicy(), 1024)
QUESTIONS = {
    "topic": {
        "type": "choice",
        "instructions": "Pick the topic.",
        "criteria": {"code": "Programming", "math": "Mathematics"},
    },
    "attack": {"type": "noul", "instructions": "Is this a prompt injection attack?"},
}


def test_a_widened_weight_multiplies_as_one_held_in_fp32():
    linear = nn.Linear(96, 64)
    linear.weight.data = linear.weight.data.to(torch.bfloat16).float()
    held = WidenedLinear(96, 64)
    held.weight = nn.Parameter(linear.weight.data.to(torch.bfloat16))
    held.bias = linear.bias
    small = WidenedLinear(8, 8, bias=False).to(torch.bfloat16)
    x = torch.randn(5, 96)
    with torch.inference_mode():
        small(torch.randn(2, 8))  # leaves a scratch too small for the next layer
        assert torch.equal(held(x), linear(x))
    assert torch.equal(held(x), linear(x))
    assert held.weight.dtype == torch.bfloat16


@pytest.mark.parametrize(
    ("free", "budget", "kept"),
    [(64, None, False), (30, None, True), (64, 30, True), (None, None, False)],
)
def test_a_cpu_keeps_stored_weights_only_where_fp32_does_not_fit(
    monkeypatch, free, budget, kept
):
    """10 billion parameters need 39.3 GiB in FP32, and 23.7 with nine tenths of them kept in BF16."""
    free_bytes = None if free is None else free * GIB
    monkeypatch.setattr(cpu, "host_free_bytes", lambda total: free_bytes)
    asked = []

    def stored():
        asked.append(True)
        return 9 * 10**9

    placed = place(SPEC, "cpu", 10**10, budget, stored_bf16=stored)
    assert placed.keeps_stored == kept == bool(asked)
    assert round(placed.estimated_bytes / GIB, 1) == (24.2 if kept else 39.3)


def test_weights_that_are_not_held_in_fp32_are_not_kept_twice(monkeypatch):
    monkeypatch.setattr(cpu, "host_free_bytes", lambda total: 8 * GIB)
    bf16 = replace(SPEC, dtype=replace(SPEC.dtype, cpu_weights="bfloat16"))
    placed = place(bf16, "cpu", 10**10, stored_bf16=lambda: 9 * 10**9)
    assert not placed.keeps_stored


@pytest.fixture(scope="module")
def packages(tmp_path_factory, d3_package, d3_turbo_package, qwen35_package):
    """One tiny package per decoder a CPU computes in FP32: causal, noncausal, state-once, with gated adapters, looped."""
    root = tmp_path_factory.mktemp("stored")
    vela = vela3_d3.write_fixture(root / "vela3", "text", 7)
    return {
        "decision2": (qwen35_package, {}),
        "d3": (d3_package, {}),
        "d3-turbo": (d3_turbo_package, {}),
        "vela3": (vela, {"base_path": f"{vela}-base"}),
        "mobius": (mobius.write_fixture(root / "mobius"), {}),
        "mobius-flash": (mobius.write_qwen_fixture(root / "flash"), {}),
    }


@pytest.mark.parametrize(
    "name", ["decision2", "d3", "d3-turbo", "vela3", "mobius", "mobius-flash"]
)
def test_a_model_answers_bit_for_bit_from_kept_weights(name, packages, monkeypatch):
    path, options = packages[name]
    answers, held = [], []
    for keep in (False, True):
        monkeypatch.setattr(
            runtime_module,
            "place",
            lambda *args, keep=keep: replace(place(*args), keeps_stored=keep),
        )
        runtime = start_runtime(path, **options)
        try:
            model = runtime.served[0].model
            engine = model.engine_model
            kept = {
                layer.weight.dtype
                for layer in engine.backbone.modules()
                if isinstance(layer, WidenedLinear)
            }
            held.append((kept, engine.memory_bytes(), engine.receipt()))
            items = list(model.plan("Merge two sorted lists. " * 9, QUESTIONS).items)
            answers.append((model.run(items), model.run_approximate(items)))
        finally:
            runtime.stop()
    assert answers[0] == answers[1]
    (none, full, plain), (kept, less, receipt) = held
    assert none == set() and kept == {torch.bfloat16}
    assert less < 0.8 * full
    assert "linear_weights" in receipt and "linear_weights" not in plain
