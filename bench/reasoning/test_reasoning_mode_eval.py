import json
from types import SimpleNamespace

from bench.reasoning.canonical_patch import generate_vsr_canonical_patch
from bench.reasoning.reasoning_mode_eval import save_results


def make_comparison() -> SimpleNamespace:
    return SimpleNamespace(
        dataset_name="MMLU-Pro",
        model_name="qwen3-14b",
        timestamp="2026-03-16T00:00:00Z",
        standard_mode=SimpleNamespace(
            mode_name="standard",
            accuracy=0.71,
            token_usage_ratio=1.2,
            time_per_output_token=16.0,
        ),
        reasoning_mode=SimpleNamespace(
            mode_name="reasoning",
            accuracy=0.79,
            token_usage_ratio=1.45,
            time_per_output_token=18.5,
        ),
    )


def test_generate_vsr_canonical_patch_emits_canonical_patch() -> None:
    recommendation = generate_vsr_canonical_patch(
        [make_comparison()],
        model_name="qwen3-14b",
        reasoning_family="qwen3",
    )

    assert recommendation["reasoning_family"] == "qwen3"
    assert "manual_follow_up" not in recommendation
    assert recommendation["suggested_vsr_patch"] == {
        "providers": {
            "models": [{"name": "qwen3-14b", "reasoning": {"family": "qwen3"}}],
        }
    }


def test_generate_vsr_canonical_patch_requires_follow_up_for_unknown_family() -> None:
    recommendation = generate_vsr_canonical_patch(
        [make_comparison()],
        model_name="custom-model",
        reasoning_family=None,
    )

    assert recommendation["reasoning_family"] == "auto"
    assert recommendation["suggested_vsr_patch"] == {
        "providers": {"models": [{"name": "custom-model"}]},
    }
    assert "manual_follow_up" in recommendation


def test_generate_vsr_canonical_patch_returns_no_data_for_empty_comparisons() -> None:
    result = generate_vsr_canonical_patch(
        [],
        model_name="qwen3-14b",
        reasoning_family="qwen3",
    )

    assert result == {
        "status": "no_data",
        "message": (
            "No comparisons were available. "
            "Recommendation and canonical patch generation were skipped."
        ),
    }


def test_save_results_skips_yaml_when_comparisons_are_empty(tmp_path) -> None:
    yaml_path = tmp_path / "vsr_canonical_patch.yaml"
    yaml_path.write_text("stale: true")

    save_results(
        comparisons=[],
        all_standard_dfs=[],
        all_reasoning_dfs=[],
        output_dir=tmp_path,
        model_name="qwen3-14b",
        reasoning_family="qwen3",
    )

    result_path = tmp_path / "vsr_canonical_patch_recommendation.json"
    result = json.loads(result_path.read_text())

    assert result["status"] == "no_data"
    assert "recommendation" not in result
    assert "suggested_vsr_patch" not in result
    assert not yaml_path.exists()
    assert (tmp_path / "reasoning_mode_eval_summary.json").exists()
