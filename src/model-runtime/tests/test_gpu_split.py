"""GPU: a Qwen3.5 backbone split across two identical CUDA GPUs answers bit for bit like one GPU.

A random backbone at Eos-0.8B's layer dimensions (eight layers; with an unmerged LoRA, as Vega-27B),
held as the engine holds it (BF16-resident Linear weights, everything else FP32), runs eager. One copy
runs on the first GPU. The other runs its layers in two stages, or all on the second GPU with the
embeddings on the first. Padded, packed, forest and tree forwards must equal the first copy's
(``torch.equal``) and come back on the first GPU. A state-once fixture loaded split in two stages must
branch, run its rows and decode like the same fixture on the first GPU, eager, each layer's cache held
on its own GPU.
"""

from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")

from vllm_srun.accel.cuda import CUDAAccelerator  # noqa: E402
from vllm_srun.engines.native.engine import NativeEngine  # noqa: E402
from vllm_srun.engines.native.models.qwen3_5_decode import (  # noqa: E402
    pad_batch,
    prefill,
)
from vllm_srun.families.decision3.family import Decision3Family  # noqa: E402
from vllm_srun.plugins.base import EngineOptions, PackageRef  # noqa: E402
from vllm_srun.split import Split  # noqa: E402
from vllm_srun.testing.decision3 import write_fixture  # noqa: E402

from .test_gpu_fast_path import build, qwen3_5  # noqa: E402
from .test_split import answers, state_once_answers  # noqa: E402

pytestmark = pytest.mark.gpu

STAGES = {"two stages": (0, 0, 0, 0, 1, 1, 1, 1), "second GPU": (1,) * 8}


def _devices():
    accelerator = CUDAAccelerator()
    devices = accelerator.devices() if accelerator.available() else []
    if len(devices) < 2:
        pytest.skip("needs two CUDA GPUs")
    return accelerator, devices[:2]


@pytest.mark.parametrize("lora", [False, True])
@pytest.mark.parametrize("stages", sorted(STAGES))
def test_a_split_backbone_answers_like_one_gpu(stages, lora):
    accelerator, devices = _devices()
    first, second = (accelerator.torch_device(device) for device in devices)
    whole = build(qwen3_5(8, 1024, 16, 8), 7, lora, accelerator, devices[0])
    split = copy.deepcopy(whole)
    split.kernels = whole.kernels
    split.split_across(Split((first, second), STAGES[stages]))
    assert next(split.layers[-1].parameters()).device == second
    with torch.cuda.device(first), torch.autocast("cuda", dtype=torch.bfloat16):
        want, got = answers(whole, first), answers(split, first)
    for a, b in zip(want, got, strict=True):
        assert b.device == first
        assert torch.equal(a, b), stages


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
