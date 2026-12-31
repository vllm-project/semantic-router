"""Single-card replay keeps release drift separate from version-to-version changes."""

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import single_card as tool


def compare(a, b):
    args = argparse.Namespace(atol=1e-6, threshold=[0.3, 0.5])
    return tool.compare(a, b, args)


def test_capture_local_package(qwen3_package, tmp_path):
    panel = tmp_path / "panel.json"
    body = {
        "state": "Help me with a refund.",
        "questions": {"u": {"type": "noul", "instructions": "Is this urgent?"}},
    }
    panel.write_text(json.dumps([body]), encoding="utf-8")
    args = argparse.Namespace(
        model=qwen3_package,
        device="cpu",
        engine="native",
        output=tmp_path / "capture.json",
        requests=panel,
        max_num_batched_tokens=None,
        model_options={},
    )
    tool.capture(args)
    data = json.loads(args.output.read_text(encoding="utf-8"))
    assert data["identity"]["device"] == "cpu"
    assert data["cases"][0]["source"] == "golden-0"
    extra = data["cases"][-1]
    assert extra["source"] == "extra-0"
    assert set(extra["released"]) == set(extra["online"]["answers"]) == {"u"}
    assert extra["online"]["usage"]["input_tokens"] > 0
    assert compare(data, data)["compatible"]
    with pytest.raises(ValueError, match="already exists"):
        tool.capture(args)


@pytest.fixture
def snapshot():
    answers = {
        "q": {"type": "choice", "choice": "b", "probabilities": {"a": 0.28, "b": 0.72}},
        "u": {"type": "noul", "noul": 0.4999999},
    }
    released = deepcopy(answers)
    released["q"]["probabilities"] = {"a": 0.31, "b": 0.69}
    case = {
        "source": "golden-0",
        "request_sha256": "fixture",
        "questions": ["q", "u"],
        "released": released,
        "online": {
            "answers": answers,
            "usage": {"input_tokens": 10, "output_tokens": 0},
            "spans": {"u": [{"start": 2, "end": 4}]},
        },
        "reference": {
            "released": {"checked": 2, "matched": 2},
            "online": {"checked": 2, "matched": 1},
        },
    }
    return {
        "identity": dict.fromkeys(tool.IDENTITY, "fixture"),
        "readiness": {"status": "matched", "reference": "npu"},
        "tolerance": 0.02,
        "cases": [case],
    }


def test_existing_reference_gap_is_separate(snapshot):
    report = compare(snapshot, snapshot)
    assert report["compatible"]
    assert not report["online_reference_matched"]
    gap = report["cases"][0]["released_to_online_b"]
    assert gap["max_probability_delta"] == pytest.approx(0.03)
    assert gap["threshold_flips"] == [
        {"field": "$.q.probabilities.a", "threshold": 0.3}
    ]


def test_threshold_crossing_below_atol(snapshot):
    b = deepcopy(snapshot)
    b["cases"][0]["online"]["answers"]["u"]["noul"] = 0.5
    report = compare(snapshot, b)
    assert not report["compatible"]
    delta = report["cases"][0]["online"]
    assert not delta["changes"]
    assert delta["threshold_flips"] == [{"field": "$.answers.u.noul", "threshold": 0.5}]


def test_order_span_and_usage(snapshot):
    b = deepcopy(snapshot)
    live = b["cases"][0]["online"]
    live["answers"]["q"]["probabilities"] = {"b": 0.72, "a": 0.28}
    live["spans"]["u"][0]["end"] = 5
    live["usage"]["input_tokens"] += 1
    report = compare(snapshot, b)
    assert not report["compatible"]
    changes = report["cases"][0]["online"]["changes"]
    assert "$.answers.q.probabilities keys/order" in changes
    assert "$.spans.u[0].end" in changes
    assert "$.usage.input_tokens" in changes


def test_incomplete_or_incompatible_runs(snapshot):
    b = deepcopy(snapshot)
    b["identity"]["device"] = "cpu"
    with pytest.raises(ValueError, match="identity"):
        compare(snapshot, b)
    b = deepcopy(snapshot)
    b["cases"][0]["request_sha256"] = "different"
    with pytest.raises(ValueError, match="request_sha256"):
        compare(snapshot, b)
    b = deepcopy(snapshot)
    del b["cases"][0]["online"]["answers"]["q"]
    with pytest.raises(SystemExit, match="missing answer"):
        compare(snapshot, b)
    b = deepcopy(snapshot)
    b["cases"][0]["released"]["q"] = {"error": "invalid_question"}
    with pytest.raises(SystemExit, match="invalid_question"):
        compare(snapshot, b)


def test_missing_device_reference_is_never_a_match(snapshot):
    snapshot["readiness"] = {"status": "unverified", "reference": None}
    snapshot["cases"][0]["reference"] = None
    report = compare(snapshot, snapshot)
    assert report["compatible"]
    assert not report["online_reference_matched"]


def test_refuse_nonfinite_or_reordered_answers(snapshot):
    changed = deepcopy(snapshot)
    changed["cases"][0]["released"]["u"]["noul"] = float("nan")
    with pytest.raises(ValueError):
        compare(snapshot, changed)
    changed = deepcopy(snapshot)
    live = changed["cases"][0]["online"]
    live["answers"] = dict(reversed(list(live["answers"].items())))
    with pytest.raises(ValueError, match="question order"):
        compare(snapshot, changed)
