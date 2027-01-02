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
        # An explicit final answer replaces an earlier choice
        ("My initial answer is A, but my final answer is B.", "B"),
        ("The answer is A. Actually, the final answer is (B).", "B"),
        ("The final answer is B. The answer is A only in a vacuum.", "B"),
        ("My initial answer is A, but my final choice is B.", "B"),
        ("My initial answer is A, but my final answer is option B.", "B"),
        ("My initial answer is A, but my final answer would be B.", "B"),
        ("My initial answer is A, but my final answer is b\nIt fits.", "B"),
        # "I" after "final answer" is the pronoun
        ("The answer is B. To reach this final answer I compared the forces.", "B"),
        # A rejected choice is not the selection
        ("I am not going to choose A. I choose B.", "B"),
        ("Therefore I do not think it is A. It is B.", "B"),
        ("The statement that is not correct is B.", "B"),
        ("The one that cannot be correct is B.", "B"),
        # "not" describing the question does not reject the answer
        ("The drug you would not choose is B.", "B"),
        # A hypothetical "final answer" does not replace the stated one
        (
            "The answer is B. The final answer would be A if friction were ignored.",
            "B",
        ),
        ("I would not choose A. I choose B.", "B"),
        ("I don't pick A, I pick B.", "B"),
        ("Not surprisingly the answer is B.", "B"),
        ("The option that is not a mammal is B.", "B"),
        # One option restated, even when others are discussed later
        ("B. Paris\n\nA. London is in England, so it is wrong.", "B"),
        # "option" may sit between "is" or ":" and the letter
        ("The answer is option B.", "B"),
        ("The answer is **Option B**.", "B"),
        ("**Answer:** option b", "B"),
        # The colon after "correct" still leads to "option"
        ("Correct: option B", "B"),
        ("**Correct:** option B", "B"),
        ("Correct: B", "B"),
        # Mid-sentence "correct:" does not select the option that follows
        ("C is correct.\n\nWhy the others are not correct:\n- Option A fails.", "C"),
        # Without "is" or ":" it only mentions an option
        ("The answer option A is incorrect. The answer is C.", "C"),
        # "I" after "option" can be the pronoun
        ("The best answer: option I would choose is B.", "B"),
        # A negation before "option:" does not reach the next statement
        ("A is not the best option: B is correct.", "B"),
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
        "I would not choose A.",
        "I don't think the answer is option B.",
        "I don't think the answer is **option** B.",
        "I cannot say the answer is **Option B**.",
        "I don't think the answer is option: B.",
        "I would not choose (A).",
        "I cannot select option A",
        "So I do not think the answer is A.",
        "A. Madrid\nB. Paris\nC. Berlin\nD. Rome",
        "A: Madrid\nB: Paris\nC: Berlin\nD: Rome",
        "B. Paris\nC. Berlin",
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
