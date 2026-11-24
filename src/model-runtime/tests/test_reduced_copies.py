"""Reduced copies of an encoder's linear layers, which batches that merge requests run."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm_srun.accel import onednn
from vllm_srun.accel.cpu import native_bf16
from vllm_srun.accel.onednn import PackedLinear
from vllm_srun.engines.native.reduced import (
    linear_bytes,
    reduced_view,
    unavailable,
)

from .test_modernbert import CONFIGS, batch, native

CPU = torch.device("cpu")


@pytest.mark.parametrize("machine", ["x86_64", "amd64", "aarch64", "arm64"])
def test_packed_linear_is_available_on_supported_cpus(monkeypatch, machine):
    monkeypatch.setattr(onednn.platform, "machine", lambda: machine)
    monkeypatch.setattr(onednn.torch.backends.mkldnn, "is_available", lambda: True)
    monkeypatch.setattr(
        onednn.torch.ops,
        "mkldnn",
        SimpleNamespace(
            _reorder_linear_weight=object(),
            _linear_pointwise=object(),
        ),
    )
    assert onednn.available()


@pytest.mark.parametrize("machine", ["x86_64", "aarch64"])
def test_packed_linear_needs_the_reorder_op(monkeypatch, machine):
    monkeypatch.setattr(onednn.platform, "machine", lambda: machine)
    monkeypatch.setattr(onednn.torch.backends.mkldnn, "is_available", lambda: True)
    monkeypatch.setattr(
        onednn.torch.ops,
        "mkldnn",
        SimpleNamespace(_linear_pointwise=object()),
    )
    assert not onednn.available()
    reason = unavailable("float32-packed", CPU)
    assert reason is not None and "PyTorch build lacks" in reason


def test_packed_linear_reports_an_unsupported_cpu(monkeypatch):
    monkeypatch.setattr(onednn.platform, "machine", lambda: "ppc64le")
    reason = unavailable("float32-packed", CPU)
    assert reason is not None and "CPU architecture 'ppc64le'" in reason


def runnable(kind):
    reason = unavailable(kind, CPU, native_bf16())
    if reason:
        pytest.skip(reason)


@pytest.mark.parametrize("kind", ["bfloat16", "int8", "float32-packed"])
def test_a_view_shares_everything_but_its_linear_layers(kind):
    runnable(kind)
    backbone, _ = native(CONFIGS["yarn"], seed=1)
    exact = {name: value.clone() for name, value in backbone.state_dict().items()}
    view = reduced_view(backbone, kind)
    assert (
        view.embeddings.tok_embeddings.weight
        is backbone.embeddings.tok_embeddings.weight
    )
    assert view.layers[1].attn_norm.weight is backbone.layers[1].attn_norm.weight
    assert view.final_norm.weight is backbone.final_norm.weight
    assert view.layers[0].attn.Wqkv is not backbone.layers[0].attn.Wqkv
    assert not any(
        isinstance(m, nn.Linear) and m.weight.dtype == torch.float32
        for m in view.modules()
    )
    assert linear_bytes(view) > 0
    for name, value in backbone.state_dict().items():
        assert torch.equal(value, exact[name]), name


@pytest.mark.parametrize(
    ("kind", "tolerance"), [("bfloat16", 0.1), ("int8", 0.1), ("float32-packed", 1e-4)]
)
def test_a_view_computes_close_to_the_exact_backbone(kind, tolerance):
    runnable(kind)
    backbone, _ = native(CONFIGS["yarn"], seed=2)
    view = reduced_view(backbone, kind)
    view.kernels = backbone.kernels
    lengths = [9, 3, 14]
    ids, mask = batch(lengths, seed=3)
    flat = ids[mask.bool()]
    layout = backbone.packed(lengths, "cpu")
    context = (
        torch.autocast("cpu", dtype=torch.bfloat16)
        if kind == "bfloat16"
        else torch.no_grad()
    )
    with torch.inference_mode():
        expected = backbone.encode(flat, layout)[backbone.num_layers]
        with context:
            actual = view.encode(flat, layout)[backbone.num_layers]
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=tolerance)


def test_the_probe_says_whether_a_packed_linear_gives_a_row_the_same_result_in_any_batch():
    runnable("float32-packed")
    torch.manual_seed(0)
    # a narrow product and ModernBERT's wide-K down-projection, which oneDNN
    # 3.7 splits differently from 81 rows at some thread counts
    for features in ((64, 96), (1152, 768)):
        linear = PackedLinear(nn.Linear(*features))
        rows = onednn.probe_rows(features[0], torch.Generator().manual_seed(0))
        with torch.inference_mode():
            pairs = torch.cat(
                [linear(rows[i : i + 2]) for i in range(0, rows.shape[0], 2)]
            )
            same = all(
                torch.equal(linear(rows[:count]), pairs[:count])
                for count in onednn.PROBE_ROWS
            )
            assert onednn.invariant([linear]) == same
            assert linear(rows[None, :5]).shape == (1, 5, features[1])


class _Drifting(PackedLinear):
    """A packed linear whose rows move once a batch exceeds the 2-row reference."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x) + (x.shape[0] > 2) * 1e-6


def test_the_probe_fails_a_product_whose_rows_move_with_the_batch():
    runnable("float32-packed")
    torch.manual_seed(0)
    assert not onednn.invariant([_Drifting(nn.Linear(64, 96))])
    assert onednn.invariant([]) is True


def test_copies_that_cannot_run_on_a_device_say_why():
    assert "unknown" in unavailable("fp4", CPU)
    assert "CPUs" in unavailable("int8", torch.device("cuda"))
    assert "CPUs" in unavailable("float32-packed", torch.device("cuda"))
    assert unavailable("bfloat16", torch.device("cuda")) is None


@pytest.mark.parametrize("asked", [True, False])
def test_the_engine_runs_reduced_batches_on_the_copy_only(tmp_path, asked):
    runnable("int8")
    from vllm_srun.accel.cpu import CPUAccelerator
    from vllm_srun.engines.native.engine import NativeEngine
    from vllm_srun.plugins.base import (
        BackboneSpec,
        DtypePolicy,
        EncoderBatch,
        EngineOptions,
        ModelSpec,
    )
    from vllm_srun.testing.fixtures import random_backbone, save

    config = CONFIGS["yarn"]
    state = random_backbone("modernbert", config, seed=7)
    save({f"model.{n}": v for n, v in state.items()}, tmp_path / "model.safetensors")
    spec = ModelSpec(
        "tiny",
        BackboneSpec("modernbert", config, (tmp_path / "model.safetensors",), "model."),
        DtypePolicy(autocast=None, bf16_resident=False, reduced_cpu="int8"),
        max_input_tokens=4096,
        encoder=True,
    )
    accelerator = CPUAccelerator()
    model = NativeEngine().load(
        spec,
        accelerator,
        accelerator.devices()[0],
        EngineOptions(reduced_precision=asked, exact_kernels_only=not asked),
    )
    lengths = [9, 3]
    ids, mask = batch(lengths, seed=4)
    flat = ids[mask.bool()]
    exact = model.encode(EncoderBatch(flat, None, lengths=lengths)).hidden[4]
    reduced = model.encode(
        EncoderBatch(flat, None, lengths=lengths, reduced=True)
    ).hidden[4]
    again = model.encode(EncoderBatch(flat, None, lengths=lengths)).hidden[4]
    assert torch.equal(again, exact)
    assert (model.receipt().get("reduced", {}).get("kind") == "int8") is asked
    assert torch.equal(reduced, exact) is not asked
    torch.testing.assert_close(reduced, exact, rtol=0, atol=0.1)
