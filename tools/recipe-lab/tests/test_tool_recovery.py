"""Recovery policy must expose both rescue and recovery to ordinary routing."""

import copy

import pytest
from recipe_lab.actions.tool_recovery import recovery_recipe
from recipe_lab.proposers.threshold_search import propose_thresholds
from recipe_lab.search.rule_replay import select


def parent():
    return {
        "recipes": [
            {
                "name": "default",
                "signals": {
                    "systemone": [
                        {
                            "name": "swe_failure_present",
                            "question": {"type": "noul"},
                            "input": {"tool_results": True},
                            "predicate": {"gte": 0.5},
                        }
                    ]
                },
                "decisions": [
                    {
                        "name": "early_fast",
                        "priority": 400,
                        "rules": {
                            "operator": "AND",
                            "conditions": [{"type": "metadata", "name": "early"}],
                        },
                        "modelRefs": [{"model": "fast"}],
                    },
                    {
                        "name": "swe_hard_strong",
                        "priority": 320,
                        "rules": {
                            "operator": "OR",
                            "conditions": [{"type": "systemone", "name": "difficulty"}],
                        },
                        "modelRefs": [{"model": "strong"}],
                    },
                    {"name": "fast", "priority": 1, "modelRefs": [{"model": "fast"}]},
                ],
            }
        ]
    }


def test_recovery_is_opt_in_and_replaces_the_old_or_gate():
    source = parent()
    frozen = copy.deepcopy(source)
    changed = recovery_recipe(source)
    assert source == frozen
    recipe = changed["recipes"][0]
    hard = next(d for d in recipe["decisions"] if d["name"] == "swe_hard_strong")
    assert "difficulty" not in str(hard["rules"])
    assert "tool_results" not in recipe["signals"]["systemone"][0]["input"]
    assert "learning" not in changed.get("global", {}).get("router", {})
    for matches, expected in (
        (["tool_recovery_stalled"], "swe_hard_strong"),
        (["tool_recovery_argument_stalled"], "swe_hard_strong"),
        (["tool_recovery_timeout"], "swe_hard_strong"),
        (["tool_recovery_probe"], "swe_hard_strong"),
        (["tool_recovery_test_open"], "fast"),
        (
            ["tool_recovery_stalled", "tool_recovery_exhausted"],
            "tool_recovery_budget_exhausted",
        ),
        ([], "fast"),
        (
            ["tool_recovery_argument_stalled", "tool_recovery_argument_exhausted"],
            "tool_recovery_budget_exhausted",
        ),
    ):
        row = {"signals": {"conversation": matches, "decision": [], "metadata": []}}
        assert select(recipe, row, require_decidable=True)["name"] == expected
    blocked = recipe["decisions"][0]["plugins"][0]["configuration"]
    assert blocked["block"] is True


def test_only_new_repair_events_can_use_the_local_semantic_answer():
    recipe = recovery_recipe(parent())["recipes"][0]
    for conversation, semantic, expected in (
        ([], ["swe_failure_present"], "fast"),
        (["tool_recovery_test_open"], ["swe_failure_present"], "fast"),
        (["tool_recovery_repair_failed"], [], "swe_hard_strong"),
        (
            ["tool_recovery_review"],
            ["swe_failure_present"],
            "swe_hard_strong",
        ),
        (
            ["tool_recovery_review"],
            [],
            "fast",
        ),
        (
            ["tool_recovery_argument_fix"],
            ["swe_failure_present"],
            "fast",
        ),
        (
            ["tool_recovery_stalled", "tool_recovery_argument_fix"],
            [],
            "swe_hard_strong",
        ),
    ):
        row = {"signals": {"conversation": conversation, "decision": semantic}}
        assert select(recipe, row, require_decidable=True)["name"] == expected


def test_local_question_preserves_deployment_timeout_and_probability_threshold():
    source = parent()
    failure = source["recipes"][0]["signals"]["systemone"][0]
    failure.update(deployment="external", timeout_ms=6000)
    failure["predicate"] = {"gte": 0.65}
    with pytest.warns(DeprecationWarning, match="local tool event"):
        changed = recovery_recipe(source, task_tool_calls=8)
    questions = changed["recipes"][0]["signals"]["systemone"]
    assert len(questions) == 1
    assert all(
        q["deployment"] == "external" and q["timeout_ms"] == 6000 for q in questions
    )
    assert questions[0]["input"] == {"request": False, "tool_failure_review": True}
    assert questions[0]["predicate"] == {"gte": 0.65}


def test_thresholds_are_recipe_parameters_not_hidden_adapter_constants():
    changed = recovery_recipe(
        parent(), repeat_limit=7, rescue_calls=4, argument_repeat_limit=3, probe_limit=5
    )
    signals = {s["name"]: s for s in changed["recipes"][0]["signals"]["conversation"]}
    assert signals["tool_recovery_stalled"]["predicate"] == {"gte": 7}
    assert signals["tool_recovery_exhausted"]["predicate"] == {"gte": 11}
    assert signals["tool_recovery_argument_stalled"]["predicate"] == {"gte": 3}
    assert signals["tool_recovery_argument_exhausted"]["predicate"] == {"gte": 7}
    assert signals["tool_recovery_probe"]["predicate"] == {"gte": 5, "lt": 9}
    assert signals["tool_recovery_probe"]["feature"]["source"]["type"] == (
        "pre_edit_repeated_output"
    )
    candidates = propose_thresholds(
        changed, "tool_recovery_stalled", [-1, 1], lo=2, hi=10
    )
    assert [c.new_value for c in candidates] == [6, 8]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"repeat_limit": 1},
        {"repeat_limit": True},
        {"rescue_calls": 0},
        {"task_tool_calls": True},
        {"task_tool_calls": 1},
        {"task_tool_calls": 33},
        {"argument_repeat_limit": 1},
        {"argument_repeat_limit": True},
        {"probe_limit": True},
        {"probe_limit": 1},
    ],
)
def test_invalid_budgets_are_rejected(kwargs):
    with pytest.raises(ValueError):
        recovery_recipe(parent(), **kwargs)


def test_protection_and_action_precedence_require_explicit_resolution():
    source = parent()
    source["global"] = {"router": {"learning": {"enabled": True}}}
    with pytest.raises(ValueError, match="protection"):
        recovery_recipe(source)
    source.pop("global")
    source["recipes"][0]["decisions"][0]["plugins"] = [{"type": "fast_response"}]
    with pytest.raises(ValueError, match="precedence"):
        recovery_recipe(source)
