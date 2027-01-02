"""The offline TP comparison needs neither published weights nor NPU libraries."""

import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import tp_parity as tool


@pytest.fixture
def runs():
    identity = dict.fromkeys(tool.VERSIONS, "fixture")
    identity.update(
        family="mobius",
        engine="native",
        dtype="bf16/fp32-readout",
        model_sha256="fixture",
        chip="AscendTest",
    )
    case = {
        "source": "article-4096",
        "request_sha256": "input",
        "questions": ["domain", "difficulty"],
        "status": 200,
        "reply": {
            "answers": {
                "domain": {"type": "choice", "choice": "code"},
                "difficulty": {
                    "type": "score",
                    "probabilities": {"0": 0.7, "1": 0.1, "2": 0.2},
                    "score": 0.5,
                    "confidence": 0.25,
                },
            },
            "usage": {"input_tokens": 4096, "output_tokens": 0},
        },
    }
    golden = {
        "status": "matched",
        "reference": "npu:AscendTest",
        "checked": 6,
        "matched": 6,
    }
    single = {
        "identity": identity,
        "device": "npu:0",
        "golden": golden,
        "cases": [case],
    }
    return single, dict(deepcopy(single), device="npu:0,1,2,3")


def test_derived_fields_and_discrete_answers(runs):
    _, tp = runs
    answers = tp["cases"][0]["reply"]["answers"]
    answers["difficulty"]["confidence"] = 0.269
    assert tool.compare(*runs)[1] == 0
    answers["difficulty"].update(
        probabilities={"0": 0.709, "1": 0.1, "2": 0.191},
        score=0.482,
        confidence=0.277,
    )
    answers["domain"]["choice"] = "math"
    report, status = tool.compare(*runs)
    assert status == 1
    assert report["cases"][0]["changes"] == [
        "$.answers.domain.choice",
        "$.answers.difficulty.confidence",
    ]


def test_capacity_never_masks_a_failure(runs):
    single, tp = runs
    tp["device"] = "npu:0,1"
    extra = dict(single["cases"][0], source="extra-0", request_sha256="extra")
    single["cases"].append(extra)
    tp["cases"].append(dict(extra, status=413, reply={}))
    report, status = tool.compare(*runs)
    assert status == 2
    assert len(report["cases"]) == 1
    assert report["refusals"] == [("extra-0", 200, 413)]
    tp["cases"][0]["reply"]["usage"]["output_tokens"] = 1
    assert tool.compare(*runs)[1] == 1


def test_unverified_does_not_claim_an_independent_reference(runs):
    for run in runs:
        run["golden"] = {
            "status": "unverified",
            "reference": None,
            "checked": 0,
            "matched": 0,
        }
        run["cases"][0]["reply"]["thresholds"] = {"q": 0.5}
    report, status = tool.compare(*runs)
    assert status == 0 and report["golden"]["status"] == "unverified"
    runs[1]["cases"][0]["reply"]["thresholds"]["q"] = 0.501
    assert tool.compare(*runs)[1] == 1


@pytest.mark.parametrize("field", ["model_sha256", "torch_npu", "chip", "dtype"])
def test_incompatible_captures(runs, field):
    runs[1]["identity"][field] = "different"
    with pytest.raises(ValueError, match="identity"):
        tool.compare(*runs)


def test_wrong_request_or_incomplete_reply(runs):
    case = runs[1]["cases"][0]
    case["request_sha256"] = "other"
    with pytest.raises(ValueError, match="request_sha256"):
        tool.compare(*runs)
    case["request_sha256"] = "input"
    case["reply"]["answers"]["difficulty"]["score"] = float("nan")
    with pytest.raises(ValueError):
        tool.compare(*runs)
    del case["reply"]["answers"]["difficulty"]
    with pytest.raises(SystemExit, match="missing answer"):
        tool.compare(*runs)


def test_score_mode_change_amplifies_small_probability_deltas(runs):
    from vllm_srun.families.mobius.answers import answer

    # A measured 2,444-token case changes the most likely ordinal from 1 to 2.
    # The confidence calculation uses that ordinal as the center of deviation.
    for run, probs in zip(
        runs,
        ((0.113354, 0.455925, 0.430721), (0.107184, 0.446167, 0.446649)),
        strict=True,
    ):
        case = run["cases"][0]
        case["source"] = "extra-0"
        case["reply"]["usage"]["input_tokens"] = 2444
        answers = case["reply"]["answers"]
        answers["difficulty"] = answer("score", [], ["low", "mid", "high"], probs)
    report, status = tool.compare(*runs)
    row = report["cases"][0]
    assert status == 1
    assert row["max_probability_delta"] < 0.02
    assert row["max_abs"] == pytest.approx(0.17469, abs=1e-5)
    assert "$.answers.difficulty.confidence" in row["changes"]
