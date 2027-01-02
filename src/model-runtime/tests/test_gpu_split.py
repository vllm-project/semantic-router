"""GPU: a Qwen3.5 backbone split across two identical CUDA GPUs answers bit for bit like one GPU.

A random backbone at Eos-0.8B's layer dimensions (eight layers; with an unmerged LoRA, as Vega-27B),
held as the engine holds it (BF16-resident Linear weights, everything else FP32), runs eager or with the
fused layers. One copy runs on the first GPU. The other runs its layers in two stages, or all on the
second GPU with the embeddings on the first. Padded, packed, forest and tree forwards must equal the
first copy's (``torch.equal``) and come back on the first GPU; no fused call may fall back to eager. Its
padded forwards also replay each stage's graphs on the stage's GPU (``fast.StageGraphs``), and must equal
the first copy's forward outside a graph. A state-once fixture loaded split in two stages must branch, run
its rows and decode like the same fixture on the first GPU, eager, each layer's cache held on its own GPU.
"""

from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")

from vllm_srun.accel.cuda import CUDAAccelerator  # noqa: E402
from vllm_srun.engines.native import fast  # noqa: E402
from vllm_srun.engines.native.engine import NativeEngine  # noqa: E402
from vllm_srun.engines.native.models.qwen3_5_decode import (  # noqa: E402
    pad_batch,
    prefill,
)
from vllm_srun.families.decision2.family import Decision2Family  # noqa: E402
from vllm_srun.families.decision3.family import Decision3Family  # noqa: E402
from vllm_srun.plugins.base import EngineOptions, ForwardBatch, PackageRef  # noqa: E402
from vllm_srun.split import Split  # noqa: E402
from vllm_srun.testing.decision3 import write_fixture  # noqa: E402
from vllm_srun.testing.fixtures import write_package  # noqa: E402

from .test_gpu_fast_path import batch, build, qwen3_5  # noqa: E402
from .test_split import answers, state_once_answers  # noqa: E402

pytestmark = pytest.mark.gpu

STAGES = {"two stages": (0, 0, 0, 0, 1, 1, 1, 1), "second GPU": (1,) * 8}


def _devices():
    accelerator = CUDAAccelerator()
    devices = accelerator.devices() if accelerator.available() else []
    if len(devices) < 2:
        pytest.skip("needs two CUDA GPUs")
    return accelerator, devices[:2]


def _fuse(whole, split):
    whole.kernels.allow_approximate = True
    reason = fast.fused_unavailable(whole, whole.kernels)
    if reason:
        pytest.skip(reason)
    assert fast.install_fused(whole) == fast.install_fused(split) == len(split.layers)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("lora", [False, True])
@pytest.mark.parametrize("stages", sorted(STAGES))
def test_a_split_backbone_answers_like_one_gpu(stages, lora, fused):
    accelerator, devices = _devices()
    first, second = (accelerator.torch_device(device) for device in devices)
    whole = build(qwen3_5(8, 1024, 16, 8), 7, lora, accelerator, devices[0])
    split = copy.deepcopy(whole)
    split.kernels = whole.kernels
    split.split_across(Split((first, second), STAGES[stages]))
    assert next(split.layers[-1].parameters()).device == second
    if fused:
        _fuse(whole, split)
    with torch.cuda.device(first), torch.autocast("cuda", dtype=torch.bfloat16):
        want, got = answers(whole, first), answers(split, first)
    for a, b in zip(want, got, strict=True):
        assert b.device == first
        assert torch.equal(a, b), stages
    if fused:
        assert not any(layer._fused_failed for layer in (*whole.layers, *split.layers))


def _split(stages, fused=False):
    accelerator, devices = _devices()
    first, second = (accelerator.torch_device(device) for device in devices)
    whole = build(qwen3_5(8, 1024, 16, 8), 7, False, accelerator, devices[0])
    split = copy.deepcopy(whole)
    split.kernels = whole.kernels
    split.split_across(Split((first, second), stages))
    if fused:
        _fuse(whole, split)
    return whole, fast.StageGraphs(split, fast.causal_masks), first


def _replays(whole, graphs, first):
    generator = torch.Generator().manual_seed(11)
    for lengths in ([13], [5, 17, 33], [64] * 8):
        ids, mask = batch(lengths, generator, first)
        with (
            torch.cuda.device(first),
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            want = whole(ids, mask).clone()
            for _ in range(3):
                got = graphs(ids, mask, lengths).clone()
                assert got.device == first
                assert torch.equal(want, got), lengths


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("stages", sorted(STAGES))
def test_each_stage_replays_its_graphs_on_its_gpu(stages, fused):
    whole, graphs, first = _split(STAGES[stages], fused)
    _replays(whole, graphs, first)
    for device, _, stage in graphs.stages:
        assert stage.stream.device == device and stage.spent > 0
        receipt = stage.receipt()
        assert (receipt["captures"], receipt["replays"], receipt["failed"]) == (3, 6, 0)
    if fused:
        layers = (*whole.layers, *graphs.backbone.layers)
        assert not any(layer._fused_failed for layer in layers)


def test_a_stage_whose_capture_is_refused_runs_eager():
    whole, graphs, first = _split(STAGES["two stages"])
    graphs.stages[1][2].max_graphs = 0
    _replays(whole, graphs, first)
    captured, refused = graphs.receipt()
    assert (captured["captures"], captured["replays"]) == (3, 6)
    assert (refused["captures"], refused["replays"], refused["eager"]) == (0, 0, 9)


def test_the_engine_replays_a_split_model_as_it_runs_eager(tmp_path):
    accelerator, devices = _devices()
    first, second = (accelerator.torch_device(device) for device in devices)
    family = Decision2Family()
    root = write_package(tmp_path / "qwen3_5", backbone="qwen3_5", seed=2)
    spec = family.describe(family.verify(PackageRef(root)))
    split = Split((first, second), (0, 0, 1, 1))
    graphed, eager = (
        NativeEngine().load(
            spec, accelerator, devices[0], EngineOptions(split=split, graphs=graphs)
        )
        for graphs in (True, False)
    )
    ids = torch.randint(1, 100, (2, 9), generator=torch.Generator().manual_seed(3))
    mask = torch.ones_like(ids)
    mask[1, 6:] = 0
    forward = ForwardBatch(
        input_ids=ids,
        attention_mask=mask,
        gather=torch.tensor([[7, 8], [4, 5]]),
        query=torch.tensor([8, 5]),
        lengths=[9, 6],
    )
    with torch.cuda.device(first):
        want = eager.forward(forward)
        for _ in range(3):
            got = graphed.forward(forward)
            assert torch.equal(want.gathered, got.gathered)
            assert torch.equal(want.query, got.query)
    assert eager.receipt()["fused_skipped"].startswith("kernels missing")
    assert [
        (stage["device"], stage["captures"], stage["replays"])
        for stage in graphed.receipt()["graphs"]
    ] == [(str(first), 1, 2), (str(second), 1, 2)]


def test_a_split_state_once_model_answers_like_one_gpu(tmp_path):
    accelerator, devices = _devices()
    first, second = (accelerator.torch_device(device) for device in devices)
    family = Decision3Family()
    spec = family.describe(
        family.verify(PackageRef(write_fixture(tmp_path / "turbo", "turbo", seed=31)))
    )
    stages = STAGES["two stages"]
    whole = NativeEngine().load(
        spec, accelerator, devices[0], EngineOptions(graphs=False, fused_kernels=False)
    )
    split = NativeEngine().load(
        spec,
        accelerator,
        devices[0],
        EngineOptions(split=Split((first, second), stages)),
    )
    with torch.cuda.device(first):
        want, got = state_once_answers(whole), state_once_answers(split)
        ids, mask = pad_batch([[5, 6, 7], [8, 9]], 0, first)
        with torch.inference_mode():
            hidden, past = prefill(split.backbone, ids, mask)
    for a, b in zip(want, got, strict=True):
        assert torch.equal(a, b)
    assert hidden.device == first
    held = [(first, second)[stage] for stage in stages]
    assert [state[0].device for state in past] == held
    assert [state[1].device for state in past] == held
