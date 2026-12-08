import random

import numpy as np
import pytest

from bench.reasoning.dataset_implementations import sciq_dataset


@pytest.fixture
def dataset(monkeypatch: pytest.MonkeyPatch) -> sciq_dataset.SciQDataset:
    rows = [
        {
            "question": f"Question {index}",
            "correct_answer": f"Correct answer for Question {index}",
            "distractor1": f"First distractor for Question {index}",
            "distractor2": f"Second distractor for Question {index}",
            "distractor3": f"Third distractor for Question {index}",
        }
        for index in range(32)
    ]
    monkeypatch.setattr(sciq_dataset, "load_dataset", lambda *args, **kwargs: rows)
    return sciq_dataset.SciQDataset()


@pytest.mark.parametrize("sample_size", [None, 16])
def test_sciq_shuffles_correct_answers_reproducibly(
    dataset: sciq_dataset.SciQDataset, sample_size: int | None
) -> None:
    questions, _ = dataset.load_dataset(samples_per_category=sample_size, seed=7)
    repeated, _ = dataset.load_dataset(samples_per_category=sample_size, seed=7)

    assert len(questions) == (sample_size or 32)
    assert len({question.correct_answer for question in questions}) > 1
    assert questions == repeated
    for question in questions:
        answer_index = ord(question.correct_answer) - ord("A")
        expected_answer = f"Correct answer for {question.question}"
        assert question.options[answer_index] == expected_answer


def test_sciq_seed_changes_option_order(dataset: sciq_dataset.SciQDataset) -> None:
    first, _ = dataset.load_dataset(seed=7)
    second, _ = dataset.load_dataset(seed=42)

    assert [question.options for question in first] != [
        question.options for question in second
    ]


def test_sciq_preserves_global_random_state(dataset: sciq_dataset.SciQDataset) -> None:
    initial_python_state = random.getstate()
    initial_numpy_state = np.random.get_state()
    try:
        random.seed(123)
        np.random.seed(123)
        python_state = random.getstate()
        numpy_state = np.random.get_state()

        dataset.load_dataset(samples_per_category=16, seed=7)

        assert random.getstate() == python_state
        np.testing.assert_equal(np.random.get_state(), numpy_state)
    finally:
        random.setstate(initial_python_state)
        np.random.set_state(initial_numpy_state)
