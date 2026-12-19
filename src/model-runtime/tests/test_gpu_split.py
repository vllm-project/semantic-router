"""GPU: a Qwen3.5 backbone split across two identical CUDA GPUs answers bit for bit like one GPU.

A random backbone at Eos-0.8B's layer dimensions (eight layers; with an unmerged LoRA, as Vega-27B),
held as the engine holds it (BF16-resident Linear weights, everything else FP32), runs eager or with the
fused layers. One copy runs on the first GPU. The other runs its layers in two stages, or all on the
second GPU with the embeddings on the first. Padded, packed, forest and tree forwards must equal the
first copy's (``torch.equal``) and come back on the first GPU; no fused call may fall back to eager.
"""

from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")

from vllm_srun.accel.cuda import CUDAAccelerator  # noqa: E402
from vllm_srun.engines.native import fast  # noqa: E402
from vllm_srun.split import Split  # noqa: E402

from .test_gpu_fast_path import build, qwen3_5  # noqa: E402
from .test_split import answers  # noqa: E402

pytestmark = pytest.mark.gpu

STAGES = {"two stages": (0, 0, 0, 0, 1, 1, 1, 1), "second GPU": (1,) * 8}


def _devices():
    accelerator = CUDAAccelerator()
    devices = accelerator.devices() if accelerator.available() else []
    if len(devices) < 2:
        pytest.skip("needs two CUDA GPUs")
    return accelerator, devices[:2]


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
        whole.kernels.allow_approximate = True
        reason = fast.fused_unavailable(whole, whole.kernels)
        if reason:
            pytest.skip(reason)
        assert (
            fast.install_fused(whole) == fast.install_fused(split) == len(split.layers)
        )
    with torch.cuda.device(first), torch.autocast("cuda", dtype=torch.bfloat16):
        want, got = answers(whole, first), answers(split, first)
    for a, b in zip(want, got, strict=True):
        assert b.device == first
        assert torch.equal(a, b), stages
    if fused:
        assert not any(layer._fused_failed for layer in (*whole.layers, *split.layers))
