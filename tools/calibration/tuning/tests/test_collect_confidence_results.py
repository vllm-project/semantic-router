"""Offline tests for the confidence result collector."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tuning import collect_confidence_results as collector
from tuning.collect_confidence_results import (
    _extract_answer,
    _extract_avg_logprob,
    _read_questions,
    _result_from_response,
)
from tuning.confidence_calibration import runtime_normalization


def test_extract_avg_logprob_accepts_dashscope_message_layout():
    choice = {
        "message": {
            "logprobs": {
                "content": [
                    {"token": "A", "logprob": -1.0},
                    {"token": "!", "logprob": -2.0},
                ]
            }
        }
    }

    average, count = _extract_avg_logprob(choice, choice["message"])

    assert average == pytest.approx(-1.5)
    assert count == 2


def test_extract_avg_logprob_accepts_openai_choice_layout():
    choice = {
        "logprobs": {
            "content": [
                {"token": "A", "logprob": -0.25},
            ]
        }
    }

    average, count = _extract_avg_logprob(choice, {})

    assert average == pytest.approx(-0.25)
    assert count == 1


def test_result_parser_extracts_answer_and_correctness():
    response = {
        "choices": [
            {
                "message": {
                    "content": "Answer: [B]",
                    "role": "assistant",
                    "logprobs": {"content": [{"token": "B", "logprob": -0.5}]},
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"total_tokens": 3},
    }
    item = {
        "question_id": "q1",
        "category": "math",
        "prompt": "Choose an answer.",
        "correct_answer": "B",
        "split": "calibration",
    }

    result = _result_from_response(response, item, "qwen3-8b", True)

    assert result["predicted"] == "B"
    assert result["correct"] is True
    assert result["avg_logprob"] == pytest.approx(-0.5)
    assert result["usage"]["total_tokens"] == 3


def test_answer_parser_uses_last_explicit_answer():
    assert _extract_answer("The options are A and B. Answer: C") == "C"


def test_dataset_requires_all_splits(tmp_path: Path):
    path = tmp_path / "questions.json"
    path.write_text(
        json.dumps(
            [
                {
                    "question_id": "q1",
                    "category": "math",
                    "prompt": "Choose A.",
                    "correct_answer": "A",
                    "split": "calibration",
                }
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing non-empty splits"):
        _read_questions(path)


def test_collection_stops_submitting_after_first_failure(monkeypatch):
    calls = []

    def fail_once(**kwargs):
        calls.append(kwargs["item"]["question_id"])
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(collector, "_call_model", fail_once)

    items = [
        {
            "question_id": question_id,
            "category": "math",
            "prompt": "Choose an answer.",
            "correct_answer": "A",
            "split": "calibration",
        }
        for question_id in ("q1", "q2", "q3")
    ]

    with pytest.raises(RuntimeError, match="synthetic failure"):
        collector._collect_model(
            items,
            stage="test",
            endpoint="https://example.test",
            api_key="test-key",
            model="test-model",
            include_logprobs=False,
            max_tokens=16,
            timeout=1,
            retries=0,
            max_concurrency=1,
        )

    assert calls == ["q1"]


def _token(logprob: float, *alternatives: float) -> dict:
    return {
        "token": "x",
        "logprob": logprob,
        "top_logprobs": [{"token": "x", "logprob": value} for value in alternatives],
    }


def test_extract_avg_margin_matches_runtime_top_two_difference():
    choice = {
        "logprobs": {"content": [_token(-0.1, -0.1, -2.1), _token(-0.5, -0.5, -0.6)]}
    }

    # calculateMargin: top_logprobs[0] - top_logprobs[1], averaged over tokens.
    assert collector._extract_avg_margin(choice, {}) == pytest.approx((2.0 + 0.1) / 2)


def test_extract_avg_margin_rejects_incomplete_alternatives():
    choice = {"logprobs": {"content": [_token(-0.1, -0.1, -2.1), _token(-0.5, -0.5)]}}

    with pytest.raises(ValueError, match="top-2 logprob alternatives"):
        collector._extract_avg_margin(choice, {})


def test_result_parser_records_avg_margin_for_margin_methods():
    response = {
        "choices": [
            {
                "message": {"content": "Answer: B", "role": "assistant"},
                "logprobs": {"content": [_token(-0.2, -0.2, -3.2)]},
                "finish_reason": "stop",
            }
        ]
    }
    item = {"question_id": "q1", "category": "math", "correct_answer": "B"}

    result = _result_from_response(response, item, "small", True, include_margin=True)
    without = _result_from_response(response, item, "small", True)

    assert result["avg_logprob"] == pytest.approx(-0.2)
    assert result["avg_margin"] == pytest.approx(3.0)
    assert "avg_margin" not in without


def _manifest_for(tmp_path: Path, *argv: str) -> dict:
    dataset = tmp_path / "questions.json"
    dataset.write_text("[]", encoding="utf-8")
    parser = collector._build_parser()
    args = parser.parse_args(
        ["--dataset", str(dataset), "--output-dir", str(tmp_path), *argv]
    )
    small_max_tokens, large_max_tokens = collector._validate_args(args, parser)
    return collector._build_manifest(args, small_max_tokens, large_max_tokens)


def test_manifest_defaults_to_avg_logprob(tmp_path: Path):
    manifest = _manifest_for(tmp_path)

    assert manifest["method"] == "avg_logprob"
    assert manifest["normalization"] == {
        "type": "linear_clamped",
        "min_logprob": -3.0,
        "max_logprob": 0.0,
    }
    assert "hybrid_weights" not in manifest
    assert manifest["collection"]["small_logprobs"] == {
        "enabled": True,
        "top_logprobs": 0,
    }


def test_manifest_for_hybrid_declares_weights_and_top_two(tmp_path: Path):
    manifest = _manifest_for(
        tmp_path,
        "--method",
        "hybrid",
        "--logprob-weight",
        "0.65",
        "--margin-weight",
        "0.35",
    )

    assert manifest["method"] == "hybrid"
    assert manifest["normalization"] == runtime_normalization("hybrid")
    assert manifest["hybrid_weights"] == {"logprob_weight": 0.65, "margin_weight": 0.35}
    assert manifest["collection"]["small_logprobs"] == {
        "enabled": True,
        "top_logprobs": 2,
    }


@pytest.mark.parametrize(
    "argv",
    [
        ("--logprob-weight", "0.5", "--margin-weight", "0.5"),
        ("--method", "hybrid", "--logprob-weight", "0.5"),
    ],
)
def test_hybrid_weight_flags_need_hybrid_and_both_values(tmp_path: Path, argv):
    with pytest.raises(SystemExit):
        _manifest_for(tmp_path, *argv)
