"""The Vela 3.0 and 3.1 built-in table: every member's pins, identity formula and the vela3v detection."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from vllm_srun.families.vela3.family import Vela3Family
from vllm_srun.families.vela3.package import (
    RENDER31_SHA256,
    VELA3V_CONFIG_FILE,
    VELA3V_ENCODER,
    member_of,
    member_of_vision,
)
from vllm_srun.families.vela3.vision_model import (
    GOLDEN_IMAGE_QUESTIONS,
    GOLDEN_QUESTIONS,
)
from vllm_srun.plugins.base import PackageRef
from vllm_srun.plugins.decisions import compare_answers, well_formed
from vllm_srun.registry import builtin
from vllm_srun.registry.artifacts import sha256_json
from vllm_srun.supervision.readiness import GPU_TOLERANCE
from vllm_srun.testing.vela3 import write_encoder_package
from vllm_srun.testing.vela3v import write_vision_package

from .conftest import needs_lanczos

MODELS = builtin.all_models("vela3")
DIGEST = re.compile(r"[0-9a-f]{64}\Z")
VISION = builtin.lookup("vela3-fast-vision")
FAST31 = builtin.lookup("vela3.1-fast")
# The weight files vela3.1-fast's identity is the digest set of: the backbone
# and the nine adapters it routes to.
FAST31_WEIGHTS = (
    "model.safetensors",
    "domain_adapter.safetensors",
    "evidence_adapter.safetensors",
    "factcheck_adapter.safetensors",
    "feedback_df_adapter.safetensors",
    "ner_adapter.safetensors",
    "relation_adapter.safetensors",
    "router_adapter.safetensors",
    "span_adapter.safetensors",
    "span_sets_adapter.safetensors",
)
# The weight files the image package's identity is the digest set of: the
# decision task's backbone and its rank-0 head.
VISION_WEIGHTS = (
    "backbone_h2.safetensors",
    "decision_adapter.safetensors",
)
VISION_PARAMETERS = 254_088_960 + 592_897


@pytest.fixture(scope="module")
def package(tmp_path_factory) -> Path:
    return write_encoder_package(tmp_path_factory.mktemp("vela3") / "fast")


def test_the_table_pins_every_member() -> None:
    assert [model.repo_id for model in MODELS] == [
        "vllm-sr/vela3-fast",
        "vllm-sr/vela3.1-fast",
        "vllm-sr/vela3-fast-vision",
    ]
    assert [model.backbone for model in MODELS] == [
        "ultrabert",
        "ultrabert",
        "ultravbert",
    ]
    for model in MODELS:
        assert re.fullmatch(r"[0-9a-f]{40}", model.revision), model.repo_id
        assert model.access == "public"
        assert builtin.lookup(model.repo_id.split("/", 1)[1]) is model
        assert builtin.by_identity(model.model_sha256) is model


def test_every_entry_has_its_recorded_golden_answers() -> None:
    fast, fast31, vision = MODELS
    assert fast.golden_answers, "vela3-fast must keep its recorded references"
    assert fast31.golden_answers, "vela3.1-fast must keep its recorded references"
    # The CPU reference answers the text request and the inline-image request.
    answers = vision.golden_answers["cpu"]
    assert set(answers) == {*GOLDEN_QUESTIONS, *GOLDEN_IMAGE_QUESTIONS}
    assert all(well_formed(answer) for answer in answers.values())
    for model in MODELS:
        cpu = model.golden_answers["cpu"]
        for device in (
            "cuda:sm_89",
            "cuda:sm_90",
            "cuda:sm_100",
            "cuda:sm_103",
            "cuda:sm_120",
            "rocm:gfx942",
        ):
            gpu = model.golden_answers[device]
            assert compare_answers(cpu, gpu, GPU_TOLERANCE) == (len(cpu), len(cpu))


def test_the_vela31_fast_pin_carries_the_released_renderer() -> None:
    assert FAST31.files["render31.py"] == RENDER31_SHA256
    for name, digest in FAST31.files.items():
        assert DIGEST.fullmatch(digest), name
    weights = {name: FAST31.files[name] for name in FAST31_WEIGHTS}
    assert sha256_json(weights) == FAST31.model_sha256


def test_the_vision_identity_is_the_weight_digest_set() -> None:
    assert set(VISION.files) == {
        "config.json",
        VELA3V_CONFIG_FILE,
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        *VISION_WEIGHTS,
    }
    for name, digest in VISION.files.items():
        assert DIGEST.fullmatch(digest), name
    weights = {name: VISION.files[name] for name in VISION_WEIGHTS}
    assert sha256_json(weights) == VISION.model_sha256
    assert sorted(weights) == sorted(set(VISION_WEIGHTS))
    assert VISION.loaded_parameters == VISION_PARAMETERS


def test_the_vision_pins_match_the_published_sha256sums() -> None:
    """The pins re-derived from the release's own SHA256SUMS, transcribed at review time."""
    sums = """65e0c0284eb8c6e494c058d1988ad1b3d2eab60c368bb3d704e09174d1220bd5  backbone_h2.safetensors
96c0a13f682092cb4b7289ec10d54179dd0085bbc988cba269a7b3d1ace1c079  config.json
8a8ddc13ccc09ebe41f4200b8685a72a7c19d4567c7c1a85f600b25dad53ae55  decision_adapter.safetensors
0657d91d3b77ff66812ae4527aa0fad027dfd532df237e73c5b794cc2fcbac5c  processor_config.json
bda9af747539d9444eca3fc9df922811ae318d93ced0b83ecf2001c77a925e8a  tokenizer.json
5c983bf0fa140fd6005da8b8239df4de0c85243e08be553896be2527cad8186f  tokenizer_config.json
f8d159468b49ee268c29d29c99ec488226ef7524fd967caa34d8d71f333f71f2  vela3v_config.json
"""
    published = {}
    for line in sums.splitlines():
        digest, _, name = line.strip().partition(" ")
        published[name.strip()] = digest
    assert published == VISION.files


def test_the_vision_package_is_detected(tmp_path) -> None:
    root = write_vision_package(tmp_path / "vision")
    assert member_of_vision(root) == VELA3V_ENCODER
    assert Vela3Family().detect(PackageRef(root))


@needs_lanczos
def test_the_vision_package_is_served_with_its_tower(tmp_path) -> None:
    family = Vela3Family()
    verified = family.verify(PackageRef(write_vision_package(tmp_path / "vision")))
    assert verified.family == "vela3" and "vision" in verified.details
    assert family.describe(verified).towers["vision"].model_type == "ultravbert_vision"


def test_a_text_package_is_never_detected_as_vision(package, tmp_path) -> None:
    assert member_of(package) == "vela3-encoder/1"
    assert member_of_vision(package) is None
    family = Vela3Family()
    assert family.detect(PackageRef(package))
    verified = family.verify(PackageRef(package))
    assert verified.family == "vela3"
    assert "package" in verified.details and "vision" not in verified.details
    assert family.describe(verified).towers == {}


def test_vision_detection_rejects_garbage(tmp_path) -> None:
    root = tmp_path / "other"
    root.mkdir()
    (root / VELA3V_CONFIG_FILE).write_text(
        json.dumps({"format": "vela3v/9"}), encoding="utf-8"
    )
    assert member_of_vision(root) is None
    assert not Vela3Family().detect(PackageRef(root))
