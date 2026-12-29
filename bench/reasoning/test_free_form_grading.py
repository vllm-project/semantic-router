"""Regression tests for free-form answer grading (issue #8784).

Normalization used to strip "/", so fractions such as "1/2" collapsed to "12"
and were graded as equal to the integer.
"""

from types import SimpleNamespace

import pytest

from bench.reasoning import reasoning_mode_eval
from bench.reasoning.router_reason_bench_multi_dataset import (
    compare_free_form_answers,
    extract_answer,
    normalize_answer,
)

# (model response, reference answer, expected correctness) from issue #8784.
ISSUE_CASES = [
    ("ANSWER: 1/2", "12", False),
    ("ANSWER: 12", "1/2", False),
    ("ANSWER: 3/4", "34", False),
    ("ANSWER: 11", "12", False),
    ("ANSWER: 1,200", "1200", True),
    ("ANSWER: 1/2", "1/2", True),
]


def free_form_question(reference: str) -> SimpleNamespace:
    return SimpleNamespace(
        question_id="q-1",
        category="free-form",
        question="What is the answer?",
        options=None,
        correct_answer=reference,
    )


@pytest.mark.parametrize(("response", "reference", "expected"), ISSUE_CASES)
def test_multi_dataset_grader_keeps_fractions(
    response: str, reference: str, expected: bool
) -> None:
    question = free_form_question(reference)
    predicted = extract_answer(response, question)
    assert predicted is not None
    assert compare_free_form_answers(predicted, reference) is expected


@pytest.mark.parametrize(("response", "reference", "expected"), ISSUE_CASES)
def test_reasoning_mode_evaluator_keeps_fractions(
    response: str, reference: str, expected: bool
) -> None:
    question = free_form_question(reference)
    predicted = extract_answer(response, question)
    assert predicted is not None
    assert reasoning_mode_eval._is_correct_answer(question, predicted) is expected


def test_normalize_answer_keeps_slash_and_drops_commas() -> None:
    assert normalize_answer("1/2") == "1/2"
    assert normalize_answer("1,200") == "1200"
    assert normalize_answer("The answer is 1/2") == "1/2"
