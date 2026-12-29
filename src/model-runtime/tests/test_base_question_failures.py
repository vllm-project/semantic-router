"""A question the shared decision base fails fails alone, beside ones the family answers, on every decision family.

``DecisionModel.plan_surface`` fails a Box or track question a model does not
declare before the family plans the rest, and ``_surface`` adds those failures
to the family's plan. Every installed decisions family's fixture variants run
here, so a family whose plan or ``finish_surface`` loses them is caught.
"""

from __future__ import annotations

import importlib
import time
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient
from vllm_srun.api.app import create_app
from vllm_srun.plugins import registry
from vllm_srun.plugins.base import DEADLINE, SurfacePlan, SurfaceRequest
from vllm_srun.plugins.decisions import SURFACE, DecisionModel
from vllm_srun.testing.fixtures import write_fixture

from .conftest import start_runtime

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")
NOUL = {"type": "noul", "instructions": "Is it urgent?"}
# No criteria: the family's own reader fails it.
MALFORMED = {"type": "choice"}
# Fixtures whose card declares Box and track: the base never fails those questions on them.
ANSWERS_BOX_AND_TRACK = {
    ("decision3", "turbo"),
    ("decision3", "ultra"),
    ("vela3_d3", "turbo"),
}


def decision_fixtures() -> list:
    """Every installed decisions family's fixture variants; a family without a writer is a named skip."""
    params = []
    for name in registry.names("families"):
        family = registry.plugin("families", name).load()
        if SURFACE not in family.surfaces:
            continue
        if not family.fixture_writer:
            skip = pytest.mark.skip(reason=f"{name} names no fixture writer")
            params.append(pytest.param((name, None), id=name, marks=skip))
            continue
        variants = importlib.import_module(family.fixture_writer).VARIANTS
        params += [
            pytest.param((name, v), id=f"{name}-{v}")
            for v in variants
            if (name, v) not in ANSWERS_BOX_AND_TRACK
        ]
    return params


@pytest.fixture(scope="module", params=decision_fixtures())
def runtime(request, tmp_path_factory):
    family, variant = request.param
    root = tmp_path_factory.mktemp("fixture")
    package = write_fixture(
        root / f"{family}-{variant}", family=family, variant=variant
    )
    # An adapter package (vela3_d3) is written beside its base.
    base = package.parent / f"{package.name}-base"
    overrides = {"base_path": str(base)} if base.is_dir() else {}
    served = start_runtime(package, **overrides)
    yield served
    served.stop()


def unanswered(runtime) -> list[str]:
    """The Box and track question types the served model does not answer."""
    info = runtime.lookup(None).model.info
    kinds = [kind for kind in ("box", "track") if kind not in info.question_types]
    assert kinds, f"{info.id} answers box and track: add it to ANSWERS_BOX_AND_TRACK"
    return kinds


def unsupported(kind: str) -> dict:
    return {
        "type": kind,
        "error": "invalid_question",
        "reason": f"{kind}_unsupported",
        "message": None,
    }


def test_a_question_the_base_fails_fails_alone(runtime) -> None:
    """Each keeps its place in request order, beside answers and the family's own failures."""
    client = TestClient(create_app(runtime))
    model = runtime.lookup(None).served_id
    kinds = unanswered(runtime)
    questions: dict = {}
    for kind in kinds:
        questions[kind] = {"type": kind, "instructions": "Where is the total?"}
        questions[f"after_{kind}"] = NOUL
    questions["malformed"] = MALFORMED
    body = {"state": "Please pay invoice 42 by Friday.", "questions": questions}
    decisions = client.post("/v1/decisions", json=body)
    assert decisions.status_code == 200, decisions.text
    answers = decisions.json()["answers"]
    assert list(answers) == list(questions)
    for kind in kinds:
        assert answers[kind] | {"message": None} == unsupported(kind)
        assert "error" not in answers[f"after_{kind}"], answers
    assert answers["malformed"]["error"] == "invalid_question"
    systemone = client.post("/v1/systemone", json={"model": model, **body})
    assert systemone.status_code == 422, systemone.text
    refused = systemone.json()
    assert (refused["code"], refused["question"], refused["reason"]) == (
        "question_failed",
        kinds[0],
        f"{kinds[0]}_unsupported",
    )
    message = refused["detail"][0]["msg"]
    assert message.startswith(f"{len(kinds) + 1} question(s) cannot be answered")


def test_a_batch_entry_the_base_fails_fails_alone(runtime) -> None:
    """Entries whose every question fails are answered beside the others; a batch of only those is refused."""
    client = TestClient(create_app(runtime))
    model = runtime.lookup(None).served_id
    kind = unanswered(runtime)[0]
    question = {"type": kind, "instructions": "x"}
    entries = {
        "turn": {"state": "x", "questions": {"q": NOUL}},
        # None of its questions reaches the family.
        "history": {"state": "y", "questions": {"q": question}},
        # The family plans only a question it fails itself.
        "mixed": {"state": "z", "questions": {"q": question, "c": MALFORMED}},
    }
    decisions = client.post("/v1/decisions", json={"states": entries})
    assert decisions.status_code == 200, decisions.text
    states = decisions.json()["states"]
    assert "error" not in states["turn"]["answers"]["q"], states["turn"]
    assert states["history"]["answers"]["q"] | {"message": None} == unsupported(kind)
    mixed = states["mixed"]["answers"]
    assert list(mixed) == ["q", "c"]
    assert mixed["q"] | {"message": None} == unsupported(kind)
    assert mixed["c"]["error"] == "invalid_question"
    batch = client.post(
        "/v1/systemone/batch", json={"model": model, "requests": entries}
    )
    assert batch.status_code == 422, batch.text
    refused = batch.json()
    assert (refused["question"], refused["state"], refused["reason"]) == (
        "q",
        "history",
        f"{kind}_unsupported",
    )
    dead = {"a": entries["history"], "b": entries["history"]}
    whole = client.post("/v1/decisions", json={"states": dead})
    assert whole.status_code == 400, whole.text
    error = whole.json()["error"]
    assert (error["question"], error["state"]) == ("q", "a")


def test_an_expired_request_keeps_the_base_failures(runtime) -> None:
    model = runtime.lookup(None).model
    kind = unanswered(runtime)[0]
    body = {
        "state": "x",
        "questions": {"where": {"type": kind, "instructions": "x"}, "urgent": NOUL},
    }
    request = SurfaceRequest(SURFACE, body, None, False, time.monotonic())
    answers = model.finish_surface(model.plan_surface(SURFACE, request), DEADLINE)[
        "answers"
    ]
    assert list(answers) == ["where", "urgent"]
    assert answers["where"]["reason"] == f"{kind}_unsupported"
    assert answers["urgent"]["error"] == "deadline_exceeded"


def test_an_expired_item_fails_only_its_question() -> None:
    items = [SimpleNamespace(question_id=q, task_type="noul") for q in ("a", "b")]
    state = SimpleNamespace(
        items=items, question_ids=["a", "b"], errors={}, complete_inputs=set()
    )
    model = SimpleNamespace(answer=lambda item, logits: {"score": logits[0]})
    body = DecisionModel.finish_surface(
        model, SurfacePlan(SURFACE, items, 0, state), [[0.5], DEADLINE]
    )
    assert body["answers"]["a"] == {"score": 0.5}
    assert body["answers"]["b"]["error"] == "deadline_exceeded"
