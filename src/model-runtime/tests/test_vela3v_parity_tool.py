"""The vela3-fast-vision parity tool: its cases cover the record's claims and its runtime side runs as served."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch
from vllm_srun.accel.cpu import CPUAccelerator
from vllm_srun.engines.native.engine import NativeEngine
from vllm_srun.families.vela3 import vision_images
from vllm_srun.families.vela3.family import Vela3Family
from vllm_srun.families.vela3.vision_render import read_decision
from vllm_srun.plugins.base import (
    DeviceInfo,
    EncoderBatch,
    EngineOptions,
    ImageInputs,
    PackageRef,
)
from vllm_srun.testing.vela3v import data_url, pattern_image, write_vision_package

from .conftest import needs_lanczos

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

TOOLS = Path(__file__).parents[1] / "tools"
spec = importlib.util.spec_from_file_location(
    "vela3v_parity", TOOLS / "vela3v_parity.py"
)
assert spec is not None and spec.loader is not None
parity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parity)
CPU = DeviceInfo(accelerator="cpu", index=None, name="cpu")


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    root = write_vision_package(tmp_path_factory.mktemp("vela3v") / "vision")
    family = Vela3Family()
    verified = family.verify(PackageRef(root))
    spec = family.describe(verified)
    engine_model = NativeEngine().load(
        spec, CPUAccelerator(), CPU, EngineOptions(threads=2)
    )
    return family.load(verified, spec, engine_model)


def test_the_cases_cover_what_the_record_claims() -> None:
    counts = {len(images) for _, images, _, _, _ in parity.CASES}
    assert counts == {0, 1, 2, 3}
    questions = [q for _, _, _, qs, _ in parity.CASES for q in qs]
    assert {q["type"] for q in questions} == {"choice", "noul"}
    assert any(isinstance(q.get("criteria"), list) for q in questions)
    assert any(isinstance(q.get("instructions"), dict) for q in questions)
    assert any(isinstance(state, dict) for _, _, state, _, _ in parity.CASES)
    assert max(len(qs) for _, _, _, qs, _ in parity.CASES) >= 4
    assert any(stages for *_, stages in parity.CASES)
    assert max(s[0] for _, _, s, _, _ in parity.CASES if isinstance(s, tuple)) >= 8000


def test_every_case_is_a_valid_runtime_question() -> None:
    """The package's spellings the runtime refuses (an empty description) never reach it."""
    for _, _, _, questions, _ in parity.CASES:
        for question in questions:
            read_decision(parity.runtime_question(question))
    listed = parity.runtime_question(parity.COLOUR)
    assert listed["criteria"] == {"red": None, "green": None, "blue": None}
    assert parity.runtime_question(parity.DOCUMENT) is parity.DOCUMENT


def test_any_difference_fails_the_run() -> None:
    row = {
        "case": "c",
        "question": "q0",
        "staged": True,
        "frames": 5,
        "probabilities_max_abs": 0.0,
        **dict.fromkeys(
            parity.QUESTION_CHECKS + parity.STAGE_CHECKS + parity.IMAGE_STAGE_CHECKS,
            True,
        ),
    }
    request = {"case": "c", "usage_identical": True}
    counts = {"reference": 7, "runtime": 7, "pin": 7}
    assert parity.failures([row], [request], counts) == []
    for check in (
        parity.QUESTION_CHECKS + parity.STAGE_CHECKS + parity.IMAGE_STAGE_CHECKS
    ):
        assert parity.failures([{**row, check: False}], [request], counts) == [
            f"c, q0: not {check}"
        ]
    assert parity.failures([{**row, "probabilities_max_abs": 1e-9}], [request], counts)
    assert parity.failures([row], [{**request, "usage_identical": False}], counts)
    assert parity.failures([row], [request], {**counts, "runtime": 8})
    # A staged image row without a stage's result fails the run instead of passing it.
    with pytest.raises(KeyError):
        parity.failures(
            [{k: v for k, v in row.items() if k != "features_identical"}],
            [request],
            counts,
        )


def test_a_gpu_run_holds_the_decisions_and_the_bar() -> None:
    row = {
        "case": "c",
        "question": "q0",
        "staged": True,
        "frames": 5,
        "probabilities_max_abs": 0.01,
        **dict.fromkeys(
            parity.QUESTION_CHECKS + parity.STAGE_CHECKS + parity.IMAGE_STAGE_CHECKS,
            False,
        ),
        "input_ids_identical": True,
        "answer_identical": True,
    }
    request = {"case": "c", "usage_identical": True}
    counts = {"reference": 7, "runtime": 7, "pin": 7}
    assert parity.failures([row], [request], counts, parity.GPU_BAR) == []
    assert parity.failures([row], [request], counts)
    assert parity.failures(
        [{**row, "probabilities_max_abs": 0.03}], [request], counts, parity.GPU_BAR
    )
    for check in ("input_ids_identical", "answer_identical"):
        assert parity.failures(
            [{**row, check: False}], [request], counts, parity.GPU_BAR
        ) == [f"c, q0: not {check}"]


@needs_lanczos
def test_the_runtime_side_answers_as_served_and_the_mask_diagnostic_agrees(
    model,
) -> None:
    images = [data_url(pattern_image(800, 600, salt=1))]
    body = {
        "state": "Scanned page.",
        "questions": {
            "q0": parity.runtime_question(parity.COLOUR),
            "q1": parity.TABLE,
        },
        "images": images,
    }
    plan, results, answered = parity.answer_request(model, body)
    assert [item.question_id for item in plan.items] == ["q0", "q1"]
    assert results == model.run(list(plan.items))
    assert list(answered["answers"]) == ["q0", "q1"]
    item = plan.items[0]
    window = int(model.package.config["text_config"]["sliding_window"])
    assert len(item.ids) > window
    frames = vision_images.normalized(item.images.pixels, model.settings)
    features = model.engine_model.tower_features("vision", frames, item.images.grids)
    row = torch.tensor([item.ids])
    padded = model.engine_model.encode(
        EncoderBatch(
            row,
            torch.ones_like(row),
            images=ImageInputs(
                None, item.images.grids, model.image_token, features=features
            ),
        )
    )
    masked = parity.native_layout_diagnostic(model, item.ids, features, window)
    assert torch.equal(masked, padded.hidden[max(padded.hidden)])
