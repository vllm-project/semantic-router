"""Diagnostics are scoped, independently traceable counterfactuals on the parent."""

import json

from recipe_lab.evidence.signal_evidence import normalize, request_key
from recipe_lab.search import parent_diagnostics


def parent():
    return {
        "signals": {
            "systemone": [
                {
                    "name": "turn",
                    "question": {
                        "type": "choice",
                        "choices": [{"key": "build"}, {"key": "other"}],
                    },
                },
                {
                    "name": "failure",
                    "question": {"type": "noul"},
                    "predicate": {"gte": 0.5},
                },
            ]
        },
        "decisions": [
            {
                "name": "strong",
                "priority": 2,
                "modelRefs": [{"model": "s"}],
                "rules": {
                    "operator": "OR",
                    "conditions": [
                        {"type": "projection", "name": "hard"},
                        {"type": "systemone", "name": "turn", "label": "build"},
                        {"type": "systemone", "name": "failure"},
                    ],
                },
            },
            {
                "name": "tools",
                "priority": 3,
                "modelRefs": [{"model": "f"}],
                "rules": {"type": "keyword", "name": "tools"},
            },
            {"name": "default", "priority": 1, "modelRefs": [{"model": "f"}]},
        ],
    }


def raw(i, *, tools=False, hard=False):
    return {
        "id": f"replay-{i}",
        "request_id": f"request-{i}",
        "duration_ms": 10,
        "decision": "tools" if tools else "strong",
        "selected_model": "f" if tools else "s",
        "signals": {"keyword": ["tools"] if tools else [], "decision": ["turn:build"]},
        "signal_values": {"systemone:turn:build": 0.9, "systemone:turn:other": 0.1},
        "projections": ["hard"] if hard else [],
        "request_body": json.dumps(
            {"messages": [{"role": "user", "content": "private-text"}]}
        ),
    }


def diagnose(records, recipe=None, scope=None):
    rows = normalize(records)["requests"]
    if scope is None:
        scope = {request_key(row): "task" for row in rows}
    return parent_diagnostics.build(
        recipe or parent(), rows, scope=scope, strong="s", fast="f"
    )


def condition(report, name):
    return next(c for c in report["conditions"] if c["condition"]["name"] == name)


def test_first_parent_replays_priority_coverage_and_each_occurrence():
    records = [raw(0, tools=True), raw(1, hard=True), raw(2), raw(3)]
    records[1]["route_diagnostics"] = {"session_phase": "planning"}
    scope = {"replay-0": "a", "replay-1": "a", "replay-2": "b"}
    d = diagnose(records, scope=scope)
    assert d["status"] == "complete"
    assert d["branches"]["strong"]["selected"] == 2
    assert d["branches"]["default"]["selected"] == 0
    assert d["branches"]["strong"]["covered_by_priority"] == {"tools": 1}
    turn = condition(d, "turn")
    assert turn["matched"] == 3
    assert turn["covered_by_priority"] == {"tools": 1}
    assert turn["covered_in_same_rule"] == 1
    assert turn["co_matching_conditions"] == {"[0]": 1}
    assert turn["transitions"] == {"strong": {"default": 1}}
    assert turn["changed_by_task"] == {"b": {"strong_to_fast": 1}}
    assert turn["samples"]["strong_to_fast"][0]["replay_id"] == "replay-2"
    assert condition(d, "tools")["impact"]["fast_to_strong"] == 1
    assert condition(d, "hard")["impact"]["strong_to_fast"] == 0
    assert d["signals"]["all"]["turn"]["choice"]["options"]["build"]["wins"] == 3
    assert d["signals"]["by_task"]["a"]["turn"]["requests"] == 2
    assert d["signals"]["by_stage"]["session:planning"]["turn"]["requests"] == 1
    assert d["signals"]["by_stage"]["last_message:user"]["turn"]["requests"] == 2
    # The missing Noul score is never counted as a measured zero. Its original
    # predicate-free condition's match is independently known from the matched list.
    assert d["signals"]["all"]["failure"]["missing"] == 3
    assert "private-text" not in json.dumps(d)


def test_missing_timeout_and_parent_disagreement_never_certify_zero():
    records = [raw(i) for i in range(4)]
    records[0].pop("projections")
    records[1]["route_diagnostics"] = {
        "signal_errors": {"systemone:turn": "deadline exceeded"}
    }
    records[1]["signals"]["decision"] = []
    records[2]["selected_model"] = "other"
    records[3]["decision"] = "default"
    scope = {f"replay-{i}": "a" for i in range(5)}
    d = diagnose(records, scope=scope)
    assert d["status"] == "insufficient_evidence"
    assert d["missing_requests"] == 1
    assert d["parent_issues"] == {
        "undecidable_parent": 1,
        "parent_model_mismatch": 1,
        "parent_decision_mismatch": 1,
    }
    assert d["signals"]["all"]["turn"]["timeouts"] == 1
    assert condition(d, "hard")["missing"] == 1
    assert all(s["impact"] is None for s in d["conditions"])


def test_new_parent_recomputes_model_changes_policy_changes_and_decision_only():
    records = [raw(0)]
    recipe = parent()
    assert condition(diagnose(records, recipe), "turn")["impact"]["strong_to_fast"] == 1
    recipe["decisions"][-1]["modelRefs"] = [{"model": "s", "use_reasoning": True}]
    assert (
        condition(diagnose(records, recipe), "turn")["impact"][
            "same_model_policy_change"
        ]
        == 1
    )
    recipe["decisions"][-1]["modelRefs"] = [{"model": "s"}]
    assert condition(diagnose(records, recipe), "turn")["impact"]["decision_only"] == 1


def test_repeated_leaf_is_disabled_at_only_one_path():
    recipe = parent()
    leaves = recipe["decisions"][0]["rules"]["conditions"]
    leaves.append(leaves[1])
    result = diagnose([raw(1)], recipe)
    repeated = [s for s in result["conditions"] if s["condition"].get("name") == "turn"]
    assert [s["path"] for s in repeated] == [[1], [3]]
    assert all(s["impact"]["unchanged"] == 1 for s in repeated)
