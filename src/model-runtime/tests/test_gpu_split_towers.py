"""GPU: a Decision 3.0 model whose vision tower runs on a second GPU answers like one GPU, bit for bit.

The text model stays on the first GPU and the tower's features move to it
before they replace the placeholders, so the same kernels run on the same
shapes as on one GPU.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from vllm_srun.accel.cuda import CUDAAccelerator  # noqa: E402
from vllm_srun.split import Split  # noqa: E402
from vllm_srun.testing.decision3 import write_fixture  # noqa: E402

from .test_decision3_family import load_split, media_answers  # noqa: E402

pytestmark = pytest.mark.gpu


def test_a_tower_on_another_gpu_answers_like_one_gpu(tmp_path, png_url, mp4_url):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("needs CUDA GPUs")
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two CUDA GPUs")
    package = write_fixture(tmp_path / "d3-vision", "vision", seed=11)
    accelerator = CUDAAccelerator()
    split = Split(
        (torch.device("cuda", 0), torch.device("cuda", 1)), (0, 0, 0, 0), towers=1
    )
    whole = load_split(package, accelerator, None)
    apart = load_split(package, accelerator, split)
    tower = apart.engine_model.towers["vision"]
    assert next(tower.parameters()).device == torch.device("cuda", 1)
    assert next(apart.engine_model.backbone.parameters()).device == torch.device(
        "cuda", 0
    )
    assert media_answers(apart, png_url, mp4_url) == media_answers(
        whole, png_url, mp4_url
    )
