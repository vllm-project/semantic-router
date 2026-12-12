import pytest

from bench.reasoning import router_reason_bench_multi_dataset as bench
from bench.reasoning.dataset_implementations import (
    ARCChallengeDataset,
    ARCEasyDataset,
)
from bench.reasoning.dataset_interface import DatasetInfo, Question


@pytest.mark.parametrize(
    ("exec_modes", "cot_content", "expected_modes"),
    [
        (["NR"], None, ["VLLM_NR"]),
        (["NR_REASONING"], None, ["VLLM_NR_REASONING"]),
        (["XC"], "Let me think step by step.", ["VLLM_XC"]),
        (["XC"], None, []),
        (
            ["NR", "NR_REASONING"],
            None,
            ["VLLM_NR", "VLLM_NR_REASONING"],
        ),
    ],
)
def test_vllm_multimode_respects_requested_exec_modes(
    monkeypatch, exec_modes, cot_content, expected_modes
):
    executed_modes = []

    monkeypatch.setattr(bench, "OpenAI", lambda **kwargs: object())
    monkeypatch.setattr(bench, "build_extra_body_for_model", lambda model, flag: {})

    def fake_process_question(*args, mode_label=None, **kwargs):
        executed_modes.append(mode_label)
        return {"mode": mode_label, "success": True}

    monkeypatch.setattr(bench, "process_question_single", fake_process_question)

    question = Question(
        question_id="test-1",
        category="test",
        question="What is 1 + 1?",
        options=["1", "2"],
        correct_answer="B",
        cot_content=cot_content,
    )

    results = bench.evaluate_model_vllm_multimode(
        questions=[question],
        dataset=None,
        model="test-model",
        endpoint="http://localhost:8000/v1",
        api_key="",
        concurrent_requests=1,
        max_tokens=100,
        temperature=0,
        exec_modes=exec_modes,
    )

    assert executed_modes == expected_modes
    assert results["mode"].tolist() == expected_modes


def make_arc_dataset_info(dataset, difficulty):
    return DatasetInfo(
        name=dataset.dataset_name,
        description="ARC dataset",
        categories=["Science"],
        total_questions=0,
        format_type="multiple_choice",
        difficulty_level=difficulty,
    )


def test_arc_easy_gets_2000_optimal_tokens():
    dataset_info = make_arc_dataset_info(ARCEasyDataset(), "elementary")

    assert (
        bench.get_dataset_optimal_tokens(dataset_info, model_name="gpt-oss-20b") == 2000
    )


def test_arc_challenge_gets_3000_optimal_tokens():
    dataset_info = make_arc_dataset_info(ARCChallengeDataset(), "mixed")

    assert (
        bench.get_dataset_optimal_tokens(dataset_info, model_name="gpt-oss-20b") == 3000
    )


def test_vllm_multimode_empty_results_are_analyzable(monkeypatch):
    monkeypatch.setattr(bench, "OpenAI", lambda **kwargs: object())

    def unexpected_execution(*args, **kwargs):
        pytest.fail("XC must not execute when CoT content is unavailable")

    monkeypatch.setattr(bench, "process_question_single", unexpected_execution)

    question = Question(
        question_id="test-1",
        category="test",
        question="What is 1 + 1?",
        options=["1", "2"],
        correct_answer="B",
        cot_content=None,
    )

    results = bench.evaluate_model_vllm_multimode(
        questions=[question],
        dataset=None,
        model="test-model",
        endpoint="http://localhost:8000/v1",
        api_key="",
        concurrent_requests=1,
        max_tokens=100,
        temperature=0,
        exec_modes=["XC"],
    )

    assert results.empty
    assert "success" in results.columns
    assert "selected_model" in results.columns

    analysis = bench.analyze_results(results)

    assert analysis["total_questions"] == 0
    assert analysis["successful_queries"] == 0
    assert analysis["overall_accuracy"] == 0.0


def test_arc_challenge_qwen_gets_4500_optimal_tokens():
    dataset_info = make_arc_dataset_info(ARCChallengeDataset(), "mixed")

    assert (
        bench.get_dataset_optimal_tokens(dataset_info, model_name="qwen-model") == 4500
    )
