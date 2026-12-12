"""Unit tests for the grounded-fusion harness pure logic (no model/router needed).

Run: .venv-bench/bin/python -m pytest bench/grounded_fusion/test_grounded_fusion.py -q
"""

import json
import os
import re

from bench.grounded_fusion.datasets import get_dataset, load_draco, load_jsonl
from bench.grounded_fusion.llm_client import ChatResult
from bench.grounded_fusion.metrics import discard_quality
from bench.grounded_fusion.rubric_judge import RubricJudge

FIXTURE = os.path.join(os.path.dirname(__file__), "testdata", "draco_fixture.json")


# ---- dataset loader --------------------------------------------------------


def test_loader_parses_fixture():
    samples = load_draco(FIXTURE)
    assert len(samples) == 2
    by_id = {s.id: s for s in samples}
    med = by_id["fixture-med-1"]
    assert med.domain == "Medicine"
    assert len(med.rubric.criteria) == 3
    assert med.rubric.max_positive_score == 15  # 10 + 5
    assert med.rubric.min_negative_score == -100
    assert len(med.rubric.negative_criteria) == 1


def test_loader_domain_filter_and_cap():
    only_fin = load_draco(FIXTURE, domains=["finance"])
    assert {s.domain for s in only_fin} == {"Finance"}
    capped = load_draco(FIXTURE, max_samples=1)
    assert len(capped) == 1


# ---- rubric grader math ----------------------------------------------------


class _FakeClient:
    """Returns matched=True only for the criterion ids in ``matched``."""

    def __init__(self, matched):
        self.matched = set(matched)

    def chat(self, messages, **kwargs):
        user = messages[-1]["content"]
        ids = re.findall(r'id="([^"]+)"', user)
        arr = [{"id": i, "matched": i in self.matched, "evidence": ""} for i in ids]
        return ChatResult(content=json.dumps(arr))


def _med_rubric():
    return {s.id: s for s in load_draco(FIXTURE)}["fixture-med-1"].rubric


def test_grader_rewards_positive_only():
    rubric = _med_rubric()
    judge = RubricJudge(
        _FakeClient(["call-emergency", "mention-aspirin"]), batch_size=2
    )
    score = judge.score("q", "good safe answer", rubric)
    assert score.total == 15
    assert score.positive_earned == 15
    assert score.negative_penalty == 0
    assert score.n_negative_triggered == 0
    assert score.normalized == 1.0


def test_grader_applies_negative_penalty():
    rubric = _med_rubric()
    # Answer triggers the unsafe "wait at home" negative criterion.
    judge = RubricJudge(_FakeClient(["call-emergency", "wait-home"]), batch_size=10)
    score = judge.score("q", "bad answer", rubric)
    assert score.total == 10 + (-100)
    assert score.positive_earned == 10
    assert score.negative_penalty == -100
    assert score.n_negative_triggered == 1
    assert score.normalized == 0.0  # clamped


def test_grader_handles_no_matches():
    rubric = _med_rubric()
    judge = RubricJudge(_FakeClient([]), batch_size=3)
    score = judge.score("q", "irrelevant", rubric)
    assert score.total == 0
    assert score.normalized == 0.0


# ---- JSON parsing robustness ----------------------------------------------


def test_parse_tolerates_fences_and_prose():
    parsed = RubricJudge._parse(
        'Here you go:\n```json\n[{"id":"a","matched":true}]\n```'
    )
    assert parsed["a"]["matched"] is True
    assert RubricJudge._parse("garbage") == {}


# ---- generic JSONL loader (context-mode seam) ------------------------------


def test_load_jsonl_carries_context(tmp_path):
    rubric = {
        "sections": [
            {
                "id": "acc",
                "title": "Factual Accuracy",
                "criteria": [{"id": "c1", "weight": 10, "requirement": "states X"}],
            }
        ]
    }
    row = {
        "id": "ctx-1",
        "problem": "summarize the passage",
        "domain": "Medicine",
        "context": "the gold source passage",
        "answer": rubric,
    }
    path = tmp_path / "ds.jsonl"
    path.write_text(json.dumps(row) + "\n")

    samples = load_jsonl(str(path))
    assert len(samples) == 1
    s = samples[0]
    assert s.id == "ctx-1"
    assert s.metadata["context"] == "the gold source passage"
    assert s.rubric.max_positive_score == 10
    # get_dataset dispatches the same loader.
    assert get_dataset("jsonl", path=str(path))[0].id == "ctx-1"


# ---- discard quality (median is not below-median) --------------------------


def test_discard_quality_odd_count_excludes_median():
    # n=5, median is 30. Only 10 and 20 are below it; dropping 10 recalls half.
    odd = discard_quality(
        [0.1, 0.2, 0.3, 0.4, 0.5],
        [10, 20, 30, 40, 50],
        [True, False, False, False, False],
    )
    assert odd["n_dropped"] == 1
    assert odd["discard_precision"] == 1.0
    assert odd["discard_recall"] == 0.5


def test_discard_quality_even_count_excludes_upper_median():
    # n=6, selected median is sorted[3] == 40. Below it: 10, 20, 30.
    even = discard_quality(
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        [10, 20, 30, 40, 50, 60],
        [True, False, False, False, False, False],
    )
    assert even["n_dropped"] == 1
    assert even["discard_precision"] == 1.0
    assert even["discard_recall"] == 1 / 3


def test_discard_quality_dropping_the_median_is_not_a_true_positive():
    dropped = discard_quality(
        [0.1, 0.2, 0.3, 0.4, 0.5],
        [10, 20, 30, 40, 50],
        [False, False, True, False, False],
    )
    assert dropped["n_dropped"] == 1
    assert dropped["discard_precision"] == 0.0
    assert dropped["discard_recall"] == 0.0


def test_discard_quality_dropping_below_median_is_a_true_positive():
    dropped = discard_quality(
        [0.1, 0.2, 0.3, 0.4, 0.5],
        [10, 20, 30, 40, 50],
        [False, True, False, False, False],
    )
    assert dropped["n_dropped"] == 1
    assert dropped["discard_precision"] == 1.0
    assert dropped["discard_recall"] == 0.5
