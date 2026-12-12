"""Exercise the example without a running router or model."""

import copy
import importlib
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "agent-signal-ablation"


@pytest.fixture
def example(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    return importlib.import_module("generate"), importlib.import_module(
        "assistant_pairs"
    )


def parent():
    def choice(name, keys):
        return {
            "name": name,
            "input": {"request": False, "history": True, "tool_results": True},
            "question": {
                "type": "choice",
                "instructions": "Original",
                "choices": [{"key": key} for key in keys],
            },
            "predicate": {"gte": 0.4},
        }

    questions = [
        choice("swe_difficulty", ["light", "moderate", "deep"]),
        choice("swe_turn_type", ["mechanical", "analysis", "implement"]),
    ]
    conditions = [
        {"type": "systemone", "name": "swe_difficulty", "label": "deep"},
        {"type": "systemone", "name": "swe_failure_present"},
    ]
    decision = {
        "name": "swe_hard_strong",
        "rules": {"operator": "OR", "conditions": conditions},
    }
    return {
        "recipes": [
            {
                "name": "default",
                "signals": {"systemone": questions},
                "decisions": [decision],
            }
        ],
        "global": {
            "model_catalog": {
                "system": {"decision_model": {"deployment": "primary"}},
                "deployments": {
                    "primary": {"provider": "model_runtime", "artifact": "original"}
                },
            }
        },
    }


def test_paired_edits(example):
    generator, _ = example
    source = parent()
    original = copy.deepcopy(source)
    arms = generator.variants(source, "default", 0.25, "vllm-sr/vela3-mini")
    assert source == arms["baseline"] == original
    recipes = {key: doc["recipes"][0] for key, doc in arms.items()}
    for name, unchanged in (
        ("phase", "swe_difficulty"),
        ("difficulty", "swe_turn_type"),
    ):
        assert generator.signal(recipes[name], unchanged) == generator.signal(
            recipes["baseline"], unchanged
        )
    for name in ("swe_difficulty", "swe_turn_type"):
        control = generator.signal(recipes["request_control"], name)["input"]
        assert control["request"]
        assert generator.signal(recipes["previous_turns"], name)["input"] == dict(
            control, previous_turns=2
        )
    projections = recipes["deep_band"]["projections"]
    assert projections["scores"][0]["inputs"][0]["name"] == "swe_difficulty:deep"
    assert projections["mappings"][0]["outputs"][1]["gte"] == 0.25
    assert arms["mini_choice"]["global"] == arms["mini_score"]["global"]
    score = generator.signal(recipes["mini_score"], "swe_difficulty")
    assert score["question"]["levels"] == list(generator.LEVELS.values())
    assert (
        "label" not in recipes["mini_score"]["decisions"][0]["rules"]["conditions"][0]
    )
    assert "mini_score" not in generator.variants(source, "default", 0.25)


def test_invalid_edits_fail(example):
    generator, _ = example
    with pytest.raises(ValueError):
        generator.variants(parent(), "default", float("nan"))
    source = parent()
    source["recipes"][0]["decisions"][0]["rules"]["conditions"][0]["label"] = "light"
    with pytest.raises(ValueError, match="plain"):
        generator.variants(source, "default", 0.25)


def test_external_score_and_choice_bands_keep_the_same_parent(example):
    generator, _ = example
    source = parent()
    deployment = source["global"]["model_catalog"]["deployments"]["primary"]
    deployment["endpoint"] = "http://localhost:8200"
    arms = generator.variants(
        source, "default", 0.24, score_cut=1.2, score_on_parent=True, stall=True
    )
    for name, raw, cutoff in [
        ("revised_deep_band", "swe_difficulty:deep", 0.24),
        ("score_band", "swe_difficulty", 1.2),
    ]:
        assert arms[name]["global"] == source["global"]
        recipe = arms[name]["recipes"][0]
        question = generator.signal(recipe, generator.DIFFICULTY)["question"]
        assert question["instructions"] == generator.EFFORT
        levels = question.get("levels") or [
            c["description"] for c in question["choices"]
        ]
        assert levels == list(generator.LEVELS.values())
        projection = recipe["projections"]
        assert projection["scores"][0]["inputs"] == [
            {"type": "systemone", "name": raw, "value_source": "raw", "weight": 1}
        ]
        below, above = projection["mappings"][0]["outputs"]
        assert below["lt"] == above["gte"] == cutoff
        assert recipe["decisions"][0]["rules"]["conditions"][0] == {
            "type": "projection",
            "name": above["name"],
        }
    stalled = arms["stall"]["recipes"][0]
    marker = stalled["signals"]["metadata"][0]
    assert stalled["decisions"][0]["rules"]["conditions"][-1] == {
        "type": "metadata",
        "name": marker["name"],
    }
    assert arms["baseline"] == source


def test_assistant_pair_uses_only_completed_actions(example):
    _, adapter = example

    def message(text):
        return {"content": [{"type": "text", "text": text}]}

    call = {
        "type": "tool-call",
        "name": "read",
        "arguments": {"description": "Inspect failing test"},
    }
    events = [
        {"type": "user/message", "data": message("Fix the regression")},
        {"type": "user/message", "data": message("Runtime snapshot")},
        {"type": "assistant/message", "data": {"message": {"content": [call]}}},
        {"type": "tool/result", "data": {"message": message("长" * 5000 + "failure")}},
        {"type": "assistant/message", "data": {"message": message("Future patch")}},
    ]
    first, second = adapter.pairs(events, {})
    assert first["assistant"] == first["control"]
    state = second["assistant"]["state"]
    assert state["previous_action"] == "read Inspect failing test"
    assert state["recent_results"].endswith("failure")
    assert len(state["recent_results"].encode()) <= 8192
    assert "Future patch" not in str(second)
    assert "Runtime snapshot" not in str(second)
    compare = importlib.import_module("compare")
    revised = {"difficulty": {"type": "choice"}}
    requests = {
        (context, wording): body
        for context, wording, body in compare.comparisons(second, revised)
    }
    assert len(requests) == 4
    readouts = {"mini_choice": {"type": "choice"}, "mini_score": {"type": "score"}}
    assert list(compare.comparisons(second, readouts, compare_score=True)) == [
        ("control", "paired_readouts", dict(second["control"], questions=readouts))
    ]
    for context in ("control", "assistant"):
        assert requests[context, "original"] == second[context]
        assert requests[context, "revised"] == dict(second[context], questions=revised)
    with pytest.raises(ValueError, match="later user"):
        list(adapter.pairs(events + events[:1], {}))
