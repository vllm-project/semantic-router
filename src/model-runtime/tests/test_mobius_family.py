"""The mobius family on tiny fixture packages: verification, the request spec, state-once answers."""

from __future__ import annotations

import asyncio
import json
import math
import shutil
from pathlib import Path

import pytest
import torch
from vllm_srun.config import ModelConfig, ServeConfig
from vllm_srun.errors import PackageError
from vllm_srun.families.mobius import mobius_media
from vllm_srun.families.mobius.family import MAX_QUESTIONS, MobiusFamily
from vllm_srun.families.mobius.prompt import LISTED_QUESTIONS, header
from vllm_srun.plugins.base import PackageRef
from vllm_srun.runtime import Runtime
from vllm_srun.testing.mobius import write_fixture

# The shared preprocessing is one file with the same bytes in the remote code, the runtime and the API.
MOBIUS_MEDIA_SHA256 = "a593693fc35b6e2684643954713ffd4308e973805acc18c6a0ddb4202fe559c5"
QUESTIONS = {
    "team": {
        "type": "choice",
        "instructions": "Which team handles this?",
        "criteria": {
            "billing": "Payments and refunds",
            "tech": None,
            "sales": {"region": "EU"},
        },
    },
    "urgent": {"type": "noul", "instructions": "Does this need an answer today?"},
    "anger": {
        "type": "score",
        "instructions": "How angry is the customer?",
        "criteria": ["calm", "annoyed", "angry"],
    },
}
STATE = {"message": "I was charged twice for order 1182.", "history": ["first contact"]}


@pytest.fixture(scope="module")
def package(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_fixture(tmp_path_factory.mktemp("mobius") / "mobius-tiny")


@pytest.fixture(scope="module")
def runtime(package: Path):
    runtime = Runtime(
        ServeConfig(models=(ModelConfig(model=str(package), device="cpu"),))
    )
    runtime.start(background=False)
    yield runtime
    runtime.stop()


def call(runtime: Runtime, body: dict) -> tuple[int, dict]:
    return asyncio.run(runtime.call("decisions", body))


def test_the_shared_module_is_the_pinned_file() -> None:
    data = Path(mobius_media.__file__).read_bytes()
    import hashlib

    assert hashlib.sha256(data).hexdigest() == MOBIUS_MEDIA_SHA256


def test_detect_and_refuse_unknown_templates(package: Path, tmp_path: Path) -> None:
    family = MobiusFamily()
    assert family.detect(PackageRef(root=package))
    copy = tmp_path / "copy"
    shutil.copytree(package, copy)
    (copy / "chat_template.jinja").write_text("{{ messages }}")
    with pytest.raises(PackageError, match="chat template"):
        family.verify(PackageRef(root=copy))


def test_standard_answers(runtime: Runtime) -> None:
    status, body = call(runtime, {"state": STATE, "questions": QUESTIONS})
    assert status == 200
    answers = body["answers"]
    choice = answers["team"]
    assert list(choice) == ["type", "choice", "confidence", "probabilities"]
    probabilities = choice["probabilities"]
    assert math.isclose(sum(probabilities.values()), 1.0, abs_tol=1e-6)
    assert choice["choice"] == max(probabilities, key=probabilities.get)
    n = len(probabilities)
    assert math.isclose(
        choice["confidence"],
        (max(probabilities.values()) - 1 / n) / (1 - 1 / n),
        rel_tol=1e-9,
    )
    assert 0.0 <= answers["urgent"]["noul"] <= 1.0
    score = answers["anger"]
    assert score["legend"] == {"0": "calm", "1": "annoyed", "2": "angry"}
    expected = sum(int(k) * p for k, p in score["probabilities"].items())
    assert math.isclose(score["score"], expected, rel_tol=1e-9) and "level" not in score
    assert body["usage"]["output_tokens"] == 0


def test_extension_questions_fail_alone_and_change_no_core_answer(
    runtime: Runtime,
) -> None:
    _, alone = call(runtime, {"state": STATE, "questions": QUESTIONS})
    mixed = dict(
        QUESTIONS,
        pii={"type": "span", "criteria": {"person": None}},
        grounded={"type": "verify"},
    )
    status, body = call(runtime, {"state": STATE, "questions": mixed})
    assert status == 200
    assert body["answers"]["pii"]["reason"] == "type_unsupported"
    assert body["answers"]["grounded"]["error"] == "invalid_question"
    for name in QUESTIONS:
        assert body["answers"][name] == alone["answers"][name]


def test_request_errors(runtime: Runtime) -> None:
    status, body = call(
        runtime, {"state": "hi <|start|> there", "questions": QUESTIONS}
    )
    assert status == 400
    status, body = call(
        runtime,
        {"state": "<a>", "questions": QUESTIONS, "assets": {"<b>": {"type": "image"}}},
    )
    assert status == 400
    status, body = call(
        runtime,
        {"state": "x", "questions": {"q": {"type": "noul", "instructions": "<|eot|>"}}},
    )
    assert status == 400 and "control token" in json.dumps(body)


def test_the_header_lists_core_questions_only() -> None:
    lines = header([QUESTIONS["team"], QUESTIONS["urgent"]])
    assert lines == [
        "Questions in this request:",
        "1. Which team handles this?",
        "2. Does this need an answer today?",
        "",
    ]


def _asked(count: int) -> dict[str, dict]:
    return {
        f"q{i}": {"type": "noul", "instructions": f"Is item {i} late?"}
        for i in range(count)
    }


def test_a_long_request_lists_no_question(runtime: Runtime) -> None:
    """Up to ``LISTED_QUESTIONS`` questions the state lists them; past that each question is read on its own, so its
    row is the one a request with no list gives it."""
    model = runtime.lookup(None).model
    decode = model.encoder.tokenizer.decode
    listed = model.plan("A parcel.", _asked(LISTED_QUESTIONS)).items
    assert "Questions in this request:" in decode(list(listed[0].state.ids))
    longer = model.plan("A parcel.", _asked(LISTED_QUESTIONS + 1)).items
    text = decode(list(longer[0].state.ids))
    assert "Questions in this request:" not in text and text.endswith("A parcel.")
    more = model.plan("A parcel.", _asked(LISTED_QUESTIONS + 200)).items
    assert more[0].state.ids == longer[0].state.ids
    assert [item.block for item in more[: len(longer)]] == [i.block for i in longer]


def test_the_question_limit(runtime: Runtime) -> None:
    model = runtime.lookup(None).model
    assert model.info.limits["max_questions"] == MAX_QUESTIONS
    status, body = call(runtime, {"state": "x", "questions": _asked(MAX_QUESTIONS + 1)})
    assert status == 400 and f"1 to {MAX_QUESTIONS:,} named" in json.dumps(body)
    with pytest.raises(mobius_media.MediaError):
        mobius_media.prepare("x", _asked(mobius_media.MAX_QUESTIONS + 1))


@pytest.mark.parametrize(
    "state",
    [
        "A parcel.",
        "",
        "ends in blanks  \n\n",
        "数字 \uff11\uff12\uff13\n",
        "tab\t",
        "e\u0301",
        "\n",
        "q:",
    ],
)
def test_rows_tokenize_as_each_row_whole(runtime: Runtime, state: str) -> None:
    """The state tokenized once and every question's text alone give the token IDs of each row tokenized whole."""
    encoder = runtime.lookup(None).model.encoder
    questions = [
        *QUESTIONS.values(),
        {"type": "noul", "instructions": "\n leading blanks"},
        {
            "type": "choice",
            "instructions": "数\uff1f",
            "criteria": {"é": None, "\n": "x"},
        },
        {"type": "noul"},
    ]
    for lines in ([], header(questions)):
        for images in ((), (3, 1)):
            rows = encoder.rows(state, questions, lines, images)
            for question, block in zip(questions, rows.blocks, strict=True):
                whole = encoder.row(state, question, lines, images)
                assert [*rows.state, *block] == whole.ids
                assert len(rows.state) == whole.state


def test_branched_answers_equal_each_question_alone(
    package: Path, runtime: Runtime
) -> None:
    """A request's questions branched from one state answer as the same rows run alone under the mask."""
    model = runtime.lookup(None).model
    _, body = call(runtime, {"state": STATE, "questions": QUESTIONS})
    plan = model.plan(STATE, QUESTIONS)
    engine = model.engine_model
    for item in plan.items:
        state = len(item.state.ids)
        ids = torch.tensor([item.ids])
        with torch.inference_mode():
            embeds = engine.backbone.embed(ids)
            hidden = engine.backbone.forward_rows(
                embeds,
                torch.ones_like(ids),
                [state],
                torch.arange(len(item.ids))[None],
                False,
            )[0, -1:]
        probabilities = model.probabilities(hidden, [item])[0]
        mine = body["answers"][item.question_id]
        reference = model.answer(item, probabilities)
        # The packed row and the lone row multiply in other GEMM shapes: rounding only.
        assert mine.get("choice") == reference.get("choice")
        for key, value in mine.items():
            if isinstance(value, float):
                assert math.isclose(value, reference[key], abs_tol=1e-5)
            elif isinstance(value, dict) and key == "probabilities":
                assert all(
                    math.isclose(p, reference[key][k], abs_tol=1e-5)
                    for k, p in value.items()
                )


def _choice(count: int) -> dict:
    labels = {f"option {i}": None for i in range(count)}
    return {"type": "choice", "instructions": "Which one?", "criteria": labels}


def test_calibrated_temperatures_read_as_the_engines_read_them(
    package: Path, runtime: Runtime, tmp_path: Path
) -> None:
    """Per type, or per option-count bucket; a type left out takes ``default``, a bucket the buckets' own."""
    copy = tmp_path / "calibrated"
    shutil.copytree(package, copy)
    config = json.loads((copy / "decision_config.json").read_text())
    config["temperature"] = {
        "default": 0.8,
        "choice": {"2": 2.0, "3-4": 0.5, "default": 1.25},
        "noul": {"2": 1.5},
        "fitted_on": "held-out rows",
    }
    (copy / "decision_config.json").write_text(json.dumps(config))
    calibrated = Runtime(
        ServeConfig(models=(ModelConfig(model=str(copy), device="cpu"),))
    )
    calibrated.start(background=False)
    try:
        model = calibrated.lookup(None).model
        questions = dict(QUESTIONS, one=_choice(1), two=_choice(2), six=_choice(6))
        plan = model.plan(STATE, questions)
        assert {item.question_id: model.temperature(item) for item in plan.items} == {
            "team": 0.5,
            "urgent": 1.5,
            "anger": 0.8,
            "one": 2.0,
            "two": 2.0,
            "six": 1.25,
        }
        _, base = call(runtime, {"state": STATE, "questions": QUESTIONS})
        _, tempered_body = call(calibrated, {"state": STATE, "questions": QUESTIONS})
        p = base["answers"]["urgent"]["noul"]
        expected = p ** (1 / 1.5) / (p ** (1 / 1.5) + (1 - p) ** (1 / 1.5))
        assert math.isclose(
            tempered_body["answers"]["urgent"]["noul"], expected, abs_tol=1e-6
        )
        assert (
            tempered_body["answers"]["team"]["choice"]
            == base["answers"]["team"]["choice"]
        )
    finally:
        calibrated.stop()
    family = MobiusFamily()
    from vllm_srun.families.mobius.answers import read_temperatures

    assert read_temperatures(1.3) == {"noul": 1.3, "choice": 1.3, "score": 1.3}
    assert read_temperatures(None) == {"noul": 1.0, "choice": 1.0, "score": 1.0}
    for bad, match in (
        ({"choice": {"2": 1.0, "11+": 1.0}}, "unknown option-count buckets"),
        ({"noul": 0}, "positive"),
    ):
        config["temperature"] = bad
        (copy / "decision_config.json").write_text(json.dumps(config))
        verified = family.verify(PackageRef(root=copy))
        with pytest.raises(PackageError, match=match):
            family.load(verified, family.describe(verified), None)  # type: ignore[arg-type]


def test_set_questions_read_one_branch_per_label(runtime: Runtime) -> None:
    question = {
        "type": "set",
        "instructions": "Which topics does the message raise?",
        "criteria": {"billing": "charges and refunds", "shipping": None},
        "threshold": 0.3,
    }
    status, body = call(runtime, {"state": STATE, "questions": {"topics": question}})
    assert status == 200
    answers, result = body["answers"], body["sets"]["topics"]
    assert list(answers) == ["topics.billing", "topics.shipping"]
    probabilities = {
        label: answers[f"topics.{label}"]["noul"] for label in ("billing", "shipping")
    }
    assert result == {
        "probabilities": probabilities,
        "selected": [k for k, p in probabilities.items() if p > 0.3],
    }
    assert body["thresholds"] == {"topics": 0.3}
    from vllm_srun.families.mobius.prompt import set_branches

    assert set_branches(question)[0][1]["instructions"] == (
        "Which topics does the message raise?\n\nOption to judge: billing: charges and refunds\n"
        "Is this option part of the answer?"
    )
