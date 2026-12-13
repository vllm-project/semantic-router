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
    assert all(c["name"] != "difficulty" for c in hard["rules"]["conditions"])
    assert "tool_results" not in recipe["signals"]["systemone"][0]["input"]
    assert "learning" not in changed.get("global", {}).get("router", {})
    for matches, expected in (
        (["tool_recovery_stalled"], "swe_hard_strong"),
        (["tool_recovery_test_open"], "swe_hard_strong"),
        (
            ["tool_recovery_stalled", "tool_recovery_exhausted"],
            "tool_recovery_budget_exhausted",
        ),
        ([], "fast"),
    ):
        row = {"signals": {"conversation": matches, "decision": [], "metadata": []}}
        assert select(recipe, row, require_decidable=True)["name"] == expected
    blocked = recipe["decisions"][0]["plugins"][0]["configuration"]
    assert blocked["block"] is True


def test_thresholds_are_recipe_parameters_not_hidden_adapter_constants():
    changed = recovery_recipe(parent(), repeat_limit=7, rescue_calls=4)
    signals = {s["name"]: s for s in changed["recipes"][0]["signals"]["conversation"]}
    assert signals["tool_recovery_stalled"]["predicate"] == {"gte": 7}
    assert signals["tool_recovery_exhausted"]["predicate"] == {"gte": 11}
    candidates = propose_thresholds(
        changed, "tool_recovery_stalled", [-1, 1], lo=2, hi=10
    )
    assert [c.new_value for c in candidates] == [6, 8]


@pytest.mark.parametrize(
    "kwargs", [{"repeat_limit": 1}, {"repeat_limit": True}, {"rescue_calls": 0}]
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
