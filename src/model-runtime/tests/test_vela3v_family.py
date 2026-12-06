"""vela3-fast-vision served by the vela3 family: verification, the card, answers against stock classes, limits and errors."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import load_file
from starlette.testclient import TestClient
from torch import nn
from vllm_srun import media
from vllm_srun.accel.cpu import CPUAccelerator
from vllm_srun.api.app import create_app
from vllm_srun.cli import main
from vllm_srun.config import ModelConfig, ServeConfig
from vllm_srun.engines.native.engine import NativeEngine
from vllm_srun.errors import PackageError
from vllm_srun.families.vela3 import vision_images, vision_model
from vllm_srun.families.vela3.family import Vela3Family
from vllm_srun.families.vela3.package import VELA3V_CONFIG_FILE
from vllm_srun.plugins.base import (
    DEADLINE,
    DeviceInfo,
    EngineOptions,
    PackageRef,
    SurfaceRequest,
)
from vllm_srun.runtime import Runtime
from vllm_srun.testing.vela3v import data_url, pattern_image, write_vision_package

from .conftest import needs_lanczos
from .test_api_contract import check, schema
from .test_vela3v_engine import ULTRABERT, stock, stock_features

# Verification refuses the package on older PyTorch (test_vela3v_package).
pytestmark = [pytest.mark.filterwarnings("ignore::UserWarning"), needs_lanczos]

CPU = DeviceInfo(accelerator="cpu", index=None, name="cpu")
STATE = "Scanned page from the finance team."
QUESTIONS = {
    "document": {
        "type": "choice",
        "instructions": "Which document type does this show?",
        "criteria": {"invoice": "a bill to pay", "contract": None, "other": None},
    },
    "table": {"type": "noul", "instructions": "Does the image contain a table?"},
    "colour": {
        "type": "choice",
        "instructions": "Which colour dominates?",
        "criteria": {"red": None, "green": None, "blue": None},
    },
}
# A square (2 x 2 tiles), a tall (2 x 1) and a wide (1 x 2) image: 11 frames.
SIZES = ((800, 800), (420, 900), (1600, 500))


@pytest.fixture(scope="module")
def package(tmp_path_factory) -> Path:
    return write_vision_package(tmp_path_factory.mktemp("vela3v") / "vision")


@pytest.fixture(scope="module")
def config(package) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((package / "config.json").read_text())
    return loaded


@pytest.fixture(scope="module")
def runtime(package):
    runtime = Runtime(
        ServeConfig(models=(ModelConfig(model=str(package), device="cpu"),))
    )
    runtime.start(background=False)
    yield runtime
    runtime.stop()


@pytest.fixture(scope="module")
def client(runtime):
    return TestClient(create_app(runtime))


@pytest.fixture(scope="module")
def model(runtime):
    return runtime.lookup(None).model


@pytest.fixture(scope="module")
def images() -> list[str]:
    return [
        data_url(pattern_image(width, height, salt=number))
        for number, (width, height) in enumerate(SIZES)
    ]


@pytest.fixture()
def workers():
    """Set the media worker count for one test; the pool stops after it."""

    def configure(count):
        media.stop()
        media.configure(count)

    yield configure
    media.stop()
    media.configure(None)


def decide(client, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    response = client.post("/v1/decisions", json=body)
    return response.status_code, response.json()


def asset(url: str) -> dict[str, str]:
    return {"type": "image", "data_base64": url.split(",", 1)[1]}


class Reference:
    """The decision forward from stock Transformers classes and ``uvb_core``'s head, loaded from the package."""

    def __init__(self, package: Path, config: dict[str, Any]):
        self.config = config
        self.tensors = load_file(str(package / "backbone_h2.safetensors"))
        text = {k: v for k, v in config["text_config"].items() if k != "model_type"}
        self.text = stock(ULTRABERT, "UltrabertModel")(
            stock("transformers", "UltrabertConfig")(**text, attn_implementation="sdpa")
        ).eval()
        self.text.load_state_dict(
            {
                name.removeprefix("text_model."): tensor
                for name, tensor in self.tensors.items()
                if name.startswith("text_model.")
            },
            strict=True,
        )
        hidden = config["text_config"]["hidden_size"]
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 1),
        ).eval()
        head = load_file(str(package / "decision_adapter.safetensors"))
        self.head.load_state_dict(
            {name.removeprefix("head.net."): value for name, value in head.items()},
            strict=True,
        )

    def features(self, pixels: torch.Tensor) -> torch.Tensor:
        return stock_features(self.config, self.tensors, pixels)

    def logits(
        self,
        ids: list[int],
        spans: tuple[tuple[int, int], ...],
        features: torch.Tensor | None,
    ) -> torch.Tensor:
        row = torch.tensor([ids])
        with torch.inference_mode():
            embeds = self.text.embed_tokens(row)
            if features is not None:
                embeds[row == self.config["image_token_id"]] = features
            hidden = self.text(
                inputs_embeds=embeds, attention_mask=torch.ones_like(row)
            ).last_hidden_state
            means = torch.stack([hidden[0, a:b].mean(0) for a, b in spans])
            return self.head(means.float())[:, 0]


# -- verification, description and the card -------------------------------------------------


def test_the_package_verifies_describes_and_loads(runtime, client, package) -> None:
    verified = Vela3Family().verify(PackageRef(package))
    details = verified.details["vision"]
    assert (verified.family, verified.model_name) == ("vela3", "vela3v-tiny")
    assert verified.licence == "mit"
    assert verified.max_input_tokens == 2048
    spec = Vela3Family().describe(verified)
    text = spec.backbone
    assert (text.model_type, text.weight_prefix) == ("ultrabert", "text_model.")
    assert text.config["attention_windows"] == [4, None]
    assert text.config["rope_theta"] == [10_000.0, 2_560_000.0]
    tower = spec.towers["vision"]
    assert (tower.model_type, tower.weight_prefix) == ("ultravbert_vision", "")
    assert tower.weight_files == text.weight_files
    assert spec.encoder and spec.dtype.autocast is None
    models = client.get("/v1/models").json()
    check("ModelList", models)
    card = models["models"][0]["card"]
    assert card["question_types"] == ["choice", "noul"]
    assert card["modalities"] == ["text", "image"]
    assert card["image_placements"] == ["state"]
    assert card["dtype"] == "fp32"
    assert card["limits"] == {
        "max_input_tokens": 2048,
        "min_options": 2,
        "max_options": 255,
        "max_images": 3,
        "image_source_max_pixels": 16_000_000,
        "image_max_bytes": 16 << 20,
    }
    # Every tensor of both weight files is loaded, the SigLIP pooling head included.
    assert card["parameters"] == details.parameters
    assert "usage" not in card
    assert set(card["limits"]) <= set(schema("ModelLimits")["properties"])


def test_the_fixture_command_writes_this_package(package, tmp_path) -> None:
    # The router image writes the served-path E2E's package with this command.
    output = tmp_path / "vision"
    assert (
        main(["fixture", str(output), "--family", "vela3", "--variant", "vision"]) == 0
    )
    assert Vela3Family().detect(PackageRef(output))
    assert (output / "SHA256SUMS").read_text() == (package / "SHA256SUMS").read_text()
    # The family's default fixture stays the vela3-fast text encoder.
    assert main(["fixture", str(tmp_path / "text"), "--family", "vela3"]) == 0
    assert not (tmp_path / "text" / VELA3V_CONFIG_FILE).exists()


def test_the_engine_count_plus_the_head_must_be_the_header_sum_and_the_pin(
    package,
) -> None:
    family = Vela3Family()
    verified = family.verify(PackageRef(package))
    spec = family.describe(verified)
    engine_model = NativeEngine().load(
        spec, CPUAccelerator(), CPU, EngineOptions(threads=2)
    )
    loaded = family.load(verified, spec, engine_model)
    assert loaded.info.parameters == verified.details["vision"].parameters
    tower = engine_model.towers["vision"]
    assert any(
        name.startswith("vision_model.head.") for name, _ in tower.named_parameters()
    )
    pinned = replace(verified, loaded_parameters=loaded.info.parameters + 1)
    with pytest.raises(PackageError, match="the pinned revision has"):
        family.load(pinned, spec, engine_model)


def test_the_golden_requests_include_an_image_and_are_answered(client, package) -> None:
    verified = Vela3Family().verify(PackageRef(package))
    requests = Vela3Family().golden(verified)
    assert [request["surface"] for request in requests] == ["decisions", "decisions"]
    text, image = (request["body"] for request in requests)
    assert "images" not in text and image["images"] == [vision_model.GOLDEN_IMAGE]
    assert not set(text["questions"]) & set(image["questions"])
    assert all(request["expected"] == {} for request in requests)
    for body in (text, image):
        status, answered = decide(client, body)
        assert status == 200
        assert all("error" not in answer for answer in answered["answers"].values())


# -- answers ----------------------------------------------------------------------------------


@pytest.mark.reference
@pytest.mark.parametrize("count", [0, 1, 3])
def test_answers_equal_the_stock_class_forward(
    client, model, package, config, images, count
) -> None:
    """Logits bit for bit, the package's float32 probabilities, the first maximum and the summed usage."""
    reference = Reference(package, config)
    sent = images[:count]
    status, body = decide(
        client, {"state": STATE, "questions": QUESTIONS, "images": sent}
    )
    assert status == 200
    assert list(body["answers"]) == list(QUESTIONS)
    plan = (
        model.plan_images(STATE, QUESTIONS, sent)
        if sent
        else model.plan(STATE, QUESTIONS)
    )
    features = None
    if sent:
        frames = torch.cat(
            [vision_images.load(url, model.settings).pixels for url in sent]
        )
        features = reference.features(vision_images.normalized(frames, model.settings))
    assert [item.question_id for item in plan.items] == list(QUESTIONS)
    for item, logits in zip(plan.items, model.run(plan.items), strict=True):
        expected = reference.logits(item.ids, item.spans, features)
        assert torch.equal(torch.tensor(logits), expected)
        values = expected.numpy().astype(np.float32)
        probabilities = np.exp(values - values.max())
        probabilities = probabilities / probabilities.sum()
        answer = body["answers"][item.question_id]
        if item.question.kind == "noul":
            assert answer == {"type": "noul", "noul": float(probabilities[1])}
        else:
            names = item.question.names
            assert answer["probabilities"] == dict(
                zip(names, (float(p) for p in probabilities), strict=True)
            )
            assert answer["choice"] == names[int(np.argmax(probabilities))]
    assert body["usage"]["input_tokens"] == sum(len(item.ids) for item in plan.items)


def test_first_maximum_breaks_ties() -> None:
    question = vision_model.read_decision(QUESTIONS["colour"])
    answer = vision_model.answer(question, [0.5, 0.5, 0.25])
    assert answer["choice"] == "red"
    assert answer["probabilities"]["red"] == answer["probabilities"]["green"]


@pytest.mark.parametrize(
    "logits",
    [[0.1, float("nan"), 0.2], [0.1, float("inf"), 0.2], [0.1, 0.2]],
    ids=["nan", "inf", "one_short"],
)
def test_a_non_finite_or_missing_logit_is_an_invalid_model_output(logits) -> None:
    question = vision_model.read_decision(QUESTIONS["colour"])
    assert vision_model.answer(question, logits) == {
        "type": "choice",
        "error": "invalid_model_output",
    }


def test_an_expired_request_answers_deadline_exceeded_and_keeps_question_errors(
    model,
) -> None:
    questions = {**QUESTIONS, "box": {"type": "box", "instructions": "Where?"}}
    request = SurfaceRequest(
        "decisions", {"state": STATE, "questions": questions}, None, False, time.time()
    )
    plan = model.plan_surface("decisions", request)
    expired = model.finish_surface(plan, DEADLINE)["answers"]
    assert expired["box"]["reason"] == "box_unsupported"
    assert all(
        expired[question_id] == {"type": question["type"], "error": "deadline_exceeded"}
        for question_id, question in QUESTIONS.items()
    )
    results: list[Any] = model.run(plan.items)
    results[0] = DEADLINE
    partly = model.finish_surface(plan, results)["answers"]
    first, *rest = (item.question_id for item in plan.items)
    assert partly[first]["error"] == "deadline_exceeded"
    assert all("error" not in partly[question_id] for question_id in rest)


def test_the_tower_runs_once_per_request_and_never_its_pooling_head(
    client, model, images, monkeypatch
) -> None:
    engine_model = model.engine_model
    calls: list[int] = []
    original = engine_model.tower_features

    def counted(name, pixels, grids, packed=False):
        calls.append(pixels.shape[0])
        return original(name, pixels, grids, packed)

    monkeypatch.setattr(engine_model, "tower_features", counted)
    pooled: list[bool] = []
    head = engine_model.towers["vision"].vision_model.head
    hook = head.register_forward_hook(lambda *_: pooled.append(True))
    try:
        body = {"state": STATE, "questions": QUESTIONS, "images": images}
        status, _ = decide(client, body)
        assert status == 200 and calls == [11]
        status, _ = decide(client, {"state": STATE, "questions": QUESTIONS})
        assert status == 200 and calls == [11]
    finally:
        hook.remove()
    assert not pooled


def test_planning_reads_the_same_images_with_and_without_workers(
    model, images, workers
) -> None:
    plans = []
    for count in (0, 1):
        workers(count)
        plans.append(model.plan_images(STATE, QUESTIONS, images))
    inline, pooled = plans
    assert [item.ids for item in inline.items] == [item.ids for item in pooled.items]
    assert inline.items[0].images.grids == pooled.items[0].images.grids
    assert torch.equal(inline.items[0].images.pixels, pooled.items[0].images.pixels)
    # Every question of a request reads one set of frames.
    assert all(item.images is inline.items[0].images for item in inline.items)


# -- limits and errors ------------------------------------------------------------------------


def test_more_than_three_images_fail_the_request_before_any_decode(
    client, images, monkeypatch
) -> None:
    decoded: list[Any] = []
    monkeypatch.setattr(
        vision_model.vision_images, "load", lambda *args: decoded.append(args)
    )
    four = [*images, images[0]]
    status, body = decide(
        client, {"state": STATE, "questions": QUESTIONS, "images": four}
    )
    assert status == 400
    assert body["error"]["reason"] == "image_count" and body["error"]["limit"] == 3
    # A state asset is one more image.
    status, body = decide(
        client,
        {
            "state": "Compare with ref1.",
            "questions": QUESTIONS,
            "images": images,
            "assets": {"ref1": asset(images[0])},
        },
    )
    assert status == 400
    assert (body["error"]["reason"], body["error"]["limit"]) == ("image_count", 3)
    assert decoded == []


def test_a_state_asset_reads_as_an_image(client, images) -> None:
    status, body = decide(
        client,
        {
            "state": "Compare with ref1.",
            "questions": {"table": QUESTIONS["table"]},
            "images": images[:2],
            "assets": {"ref1": asset(images[2])},
        },
    )
    assert status == 200 and "noul" in body["answers"]["table"]


def test_a_malformed_image_fails_the_request_with_its_index(client, images) -> None:
    status, body = decide(
        client,
        {
            "state": STATE,
            "questions": QUESTIONS,
            "images": [images[0], "data:image/png;base64,AAAA"],
        },
    )
    assert status == 400
    assert body["error"]["reason"] == "image_malformed"
    assert body["error"]["message"].startswith("images[1]:")


def test_a_state_over_its_limit_fails_every_question_untruncated(client) -> None:
    status, body = decide(client, {"state": "word " * 200, "questions": QUESTIONS})
    assert status == 200
    for answer in body["answers"].values():
        assert (answer["error"], answer["reason"]) == (
            "max_length_exceeded",
            "question_tokens",
        )
        assert "never truncates" in answer["message"]
    assert body["usage"]["input_tokens"] == 0


def test_a_question_that_requires_its_full_input_reports_reading_it(
    client, images
) -> None:
    full = {**QUESTIONS["table"], "require_full_input": True}
    status, body = decide(
        client,
        {
            "state": STATE,
            "questions": {"full": full, "plain": QUESTIONS["table"]},
            "images": images,
        },
    )
    assert status == 200
    assert body["answers"]["full"]["input_coverage"] == "complete"
    assert "input_coverage" not in body["answers"]["plain"]
    assert body["answers"]["full"]["noul"] == body["answers"]["plain"]["noul"]
    status, body = decide(client, {"state": "word " * 200, "questions": {"full": full}})
    assert status == 200
    assert body["answers"]["full"]["error"] == "max_length_exceeded"
    assert "input_coverage" not in body["answers"]["full"]


def test_a_question_fails_one_token_over_the_sequence_limit(model, monkeypatch) -> None:
    questions = {"table": QUESTIONS["table"]}
    length = len(model.plan(STATE, questions).items[0].ids)
    monkeypatch.setattr(model, "max_len", length)
    assert len(model.plan(STATE, questions).items) == 1
    monkeypatch.setattr(model, "max_len", length - 1)
    plan = model.plan(STATE, questions)
    assert plan.items == []
    assert plan.errors["table"]["error"] == "max_length_exceeded"


def test_unsupported_questions_fail_alone(client, images) -> None:
    status, body = decide(
        client,
        {
            "state": "Look at ref1.",
            "questions": {
                "span": {
                    "type": "span",
                    "instructions": "Which spans?",
                    "criteria": {"a": None},
                },
                "box": {"type": "box", "instructions": "Where is the logo?"},
                "preset": {"preset": "pii"},
                "single": {
                    "type": "choice",
                    "instructions": "Pick",
                    "criteria": {"a": None},
                },
                "own_image": {"type": "noul", "instructions": "Is ref2 red?"},
                "table": QUESTIONS["table"],
            },
            "assets": {"ref1": asset(images[0]), "ref2": asset(images[1])},
        },
    )
    assert status == 200
    reasons = {
        question_id: answer.get("reason")
        for question_id, answer in body["answers"].items()
    }
    assert reasons == {
        "span": "type_unsupported",
        "box": "box_unsupported",
        "preset": "preset_unknown",
        "single": "question_malformed",
        "own_image": "question_images_unsupported",
        "table": None,
    }
    assert "noul" in body["answers"]["table"]


def test_the_released_text_config_translates_layer_by_layer() -> None:
    """The release's 24 layers: sliding, sliding, full, repeated; the windows and bases its config names."""
    cases = json.loads(
        resources.files("vllm_srun.testing")
        .joinpath("data/vela3v_decision_cases.json")
        .read_text(encoding="utf-8")
    )
    text = cases["package"]["config"]["text_config"]
    native = vision_model.native_config(text)
    kinds = text["layer_types"]
    assert len(kinds) == 24
    assert native["attention_windows"] == [
        128 if kind == "sliding_attention" else None for kind in kinds
    ]
    assert native["rope_theta"] == [
        10_000.0 if kind == "sliding_attention" else 2_560_000.0 for kind in kinds
    ]
    assert "layer_types" not in native and "rope_parameters" not in native


def test_the_head_is_uvb_cores() -> None:
    head = vision_model.decision_head(32)
    assert [type(layer) for layer in head] == [
        nn.Linear,
        nn.GELU,
        nn.LayerNorm,
        nn.Linear,
    ]
    assert head[1].approximate == "none" and head[2].eps == 1e-5
