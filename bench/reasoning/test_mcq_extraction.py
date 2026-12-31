"""Regression tests for multiple-choice answer extraction (issue #10873).

Loose fallback patterns used to read letters inside ordinary words as the
chosen option.
"""

import pytest

from bench.reasoning.router_reason_bench_multi_dataset import (
    extract_multiple_choice_answer,
)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("My choice is D", "D"),
        ("Each choice has merit, but B is right.", "B"),
        ("Option A is wrong because it ignores friction. So I choose (C).", "C"),
        ("A is tempting, but the answer is B.", "B"),
    ],
)
def test_reads_the_stated_option(response, expected):
    assert extract_multiple_choice_answer(response) == expected


@pytest.mark.parametrize(
    "response",
    [
        "None of the options can be determined from the passage.",
        "I cannot tell which choice fits",
        "The answer is a combination of several factors.",
        "A careful reading of the passage does not settle it.",
        "I need more information to answer this question.",
        "We can only rule out (A) and (C)",
        "The answer is not B.",
        "Options (A) and (B) both seem plausible, so I cannot decide.",
        "",
    ],
)
def test_returns_none_when_no_option_is_stated(response):
    assert extract_multiple_choice_answer(response) is None


@pytest.mark.parametrize(
    "response",
    [
        "B",
        "b",
        "(B)",
        "**B**",
        "B.",
        "Option B",
        "B) Paris",
        "Answer: B",
        "answer: b",
        "The final answer is (B).",
        "The correct answer is **B** because it conserves energy.",
        "The answer is B because it conserves energy.",
        "Therefore, the best option is B.",
        "Option B is correct.",
        "I would go with B.",
        "Weighing both, I pick option B.",
        "Reasoning about each case.\n\nB",
        "I think it is (B)",
        "It is B.",
        "Answer - B",
        "Correct: B",
        "B. Paris",
        "B: Paris",
        "The answer would be B.",
        "The answer is clearly B.",
        "The best choice here is B.",
    ],
)
def test_reads_common_answer_formats(response):
    assert extract_multiple_choice_answer(response) == "B"
