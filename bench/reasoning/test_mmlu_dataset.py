import sys

import pytest

from bench.reasoning import cli
from bench.reasoning.dataset_factory import DatasetFactory
from bench.reasoning.dataset_implementations import mmlu_dataset
from bench.reasoning.dataset_implementations.mmlu_dataset import (
    MMLUDataset,
    MMLUProDataset,
)


def test_dataset_factory_registers_distinct_mmlu_variants() -> None:
    mmlu = DatasetFactory.create_dataset("mmlu")
    mmlu_pro = DatasetFactory.create_dataset("mmlu-pro")

    assert isinstance(mmlu, MMLUDataset)
    assert isinstance(mmlu_pro, MMLUProDataset)
    assert mmlu.dataset_name == "MMLU"
    assert mmlu_pro.dataset_name == "MMLU-Pro"
    assert mmlu.supports_cot is False
    assert mmlu_pro.supports_cot is True


def test_mmlu_loads_original_dataset_and_maps_choice_indices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    rows = [
        {
            "question": "Find the degree for the given field extension Q(sqrt(2)) over Q.",
            "subject": "abstract_algebra",
            "choices": ["0", "4", "2", "6"],
            "answer": 2,
        },
        {
            "question": "Which structure passes through the foramen magnum?",
            "subject": "anatomy",
            "choices": ["Spinal cord", "Optic nerve", "Vagus nerve", "Carotid artery"],
            "answer": 0,
        },
    ]

    def fake_load_dataset(*args: object, **kwargs: object) -> list[dict[str, object]]:
        calls.append((args, kwargs))
        return rows

    monkeypatch.setattr(mmlu_dataset, "load_dataset", fake_load_dataset)

    dataset = DatasetFactory.create_dataset("mmlu")
    questions, info = dataset.load_dataset(categories=["abstract_algebra"])

    assert calls == [(("cais/mmlu", "all"), {"split": "test"})]
    assert info.name == "MMLU"
    assert info.categories == ["abstract_algebra"]
    assert len(questions) == 1
    assert questions[0].category == "abstract_algebra"
    assert questions[0].options == ["0", "4", "2", "6"]
    assert questions[0].correct_answer == "C"
    assert questions[0].metadata == {"source": "MMLU", "subject": "abstract_algebra"}


def test_mmlu_pro_loads_tiger_lab_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    rows = [
        {
            "question_id": 7,
            "question": "Which statement about entropy in an isolated system is true?",
            "category": "physics",
            "options": ["Decreases", "Remains negative", "Never decreases", "Vanishes"],
            "answer": "C",
            "cot_content": "By the second law of thermodynamics, entropy never decreases.",
        }
    ]

    def fake_load_dataset(*args: object, **kwargs: object) -> list[dict[str, object]]:
        calls.append((args, kwargs))
        return rows

    monkeypatch.setattr(mmlu_dataset, "load_dataset", fake_load_dataset)

    dataset = DatasetFactory.create_dataset("mmlu-pro")
    questions, info = dataset.load_dataset()

    assert calls == [(("TIGER-Lab/MMLU-Pro",), {"split": "test"})]
    assert info.name == "MMLU-Pro"
    assert len(questions) == 1
    assert questions[0].correct_answer == "C"
    assert (
        questions[0].cot_content
        == "By the second law of thermodynamics, entropy never decreases."
    )
    assert questions[0].metadata is not None
    assert questions[0].metadata["source"] == "MMLU-Pro"


@pytest.mark.parametrize("command", ["test", "compare"])
def test_cli_accepts_mmlu_pro_dataset(
    monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    calls: list[list[str]] = []

    def fake_call(cmd: list[str], **kwargs: object) -> int:
        calls.append(cmd)
        return 0

    monkeypatch.setattr(cli.subprocess, "call", fake_call)
    monkeypatch.setattr(
        sys,
        "argv",
        ["semantic-router-bench", command, "--dataset", "mmlu-pro", "--samples", "2"],
    )

    assert cli.main() == 0
    assert len(calls) == 1
    assert "mmlu-pro" in calls[0]
