"""Rule replay routes recorded evidence and never reads an unknown as false."""

import copy

import pytest
from recipe_lab.search import rule_replay

RECIPE = {
    "name": "balance",
    "strategy": "priority",
    "signals": {
        "systemone": [
            {
                "name": "task",
                "question": {
                    "type": "choice",
                    "choices": [{"key": "code"}, {"key": "facts"}],
                },
                "predicate": {"gte": 0.6},
            },
            {
                "name": "tool_use",
                "question": {"type": "noul"},
                "predicate": {"gte": 0.4},
            },
            {
                "name": "difficulty",
                "question": {"type": "score"},
                "predicate": {"gte": 3},
            },
        ],
        "conversation": [{"name": "tool_loop"}],
    },
    "decisions": [
        {
            "name": "agentic",
            "priority": 700,
            "modelRefs": [{"model": "glm"}],
            "rules": {
                "operator": "OR",
                "conditions": [
                    {"type": "conversation", "name": "tool_loop"},
                    {"type": "systemone", "name": "tool_use"},
                ],
            },
        },
        {
            "name": "facts",
            "priority": 600,
            "modelRefs": [{"model": "qwen"}],
            "rules": {
                "operator": "OR",
                "conditions": [{"type": "systemone", "name": "task", "label": "facts"}],
            },
        },
        {
            "name": "code",
            "priority": 450,
            "modelRefs": [{"model": "glm"}],
            "rules": {
                "operator": "AND",
                "conditions": [
                    {"type": "systemone", "name": "task", "label": "code"},
                    {
                        "operator": "OR",
                        "conditions": [
                            {"type": "projection", "name": "effort_high"},
                            {"type": "projection", "name": "effort_medium"},
                        ],
                    },
                ],
            },
        },
        {"name": "fast", "priority": 100, "modelRefs": [{"model": "qwen"}]},
    ],
}


def row(request_id="r1", **overrides):
    base = {
        "request_id": request_id,
        "duration_ms": 1000,
        "signals": {},
        "signal_values": {},
        "projections": [],
    }
    base.update(overrides)
    return base


def test_priority_order_and_choice_label():
    evidence = row(
        signal_values={"systemone:task:code": 0.8},
        projections=["effort_high"],
    )
    assert rule_replay.select(RECIPE, evidence)["name"] == "code"


def test_choice_label_needs_the_projection_guard():
    evidence = row(signal_values={"systemone:task:code": 0.8})
    assert rule_replay.select(RECIPE, evidence)["name"] == "fast"


def test_bare_noul_uses_the_declared_predicate():
    evidence = row(signal_values={"systemone:tool_use": 0.9})
    assert rule_replay.select(RECIPE, evidence)["name"] == "agentic"
    quiet = row(signal_values={"systemone:tool_use": 0.1})
    assert rule_replay.select(RECIPE, quiet)["name"] == "fast"


def test_unknown_leaf_does_not_match_but_is_counted():
    packet = rule_replay.replay(RECIPE, [row()])
    assert packet["rows"][0]["decision"] == "fast"
    # A missing conversation list is an observed non-match; a missing decision
    # model answer is undecidable and must be counted.
    assert packet["unknown_conditions"] == {
        "systemone:task": 2,
        "systemone:tool_use": 1,
    }


def test_unknown_leaf_does_not_block_a_true_sibling_in_or():
    evidence = row(signals={"conversation": ["tool_loop"]})
    assert rule_replay.select(RECIPE, evidence)["name"] == "agentic"


def _multi_choice(**signal):
    recipe = copy.deepcopy(RECIPE)
    recipe["signals"]["systemone"].append(
        {
            "name": "kind",
            "question": {
                "type": "choice",
                "choices": [{"key": key} for key in ("chat", "code", "stem", "facts")],
            },
            **signal,
        }
    )
    recipe["decisions"].append(
        {
            "name": "casual",
            "priority": 200,
            "modelRefs": [{"model": "qwen"}],
            "rules": {
                "operator": "AND",
                "conditions": [{"type": "systemone", "name": "kind", "label": "chat"}],
            },
        }
    )
    return recipe


def test_multi_choice_label_without_a_predicate_stays_unknown():
    recipe = _multi_choice()
    unknown = {}
    evidence = row(signal_values={"systemone:kind:chat": 0.99})
    assert rule_replay.select(recipe, evidence, unknown)["name"] == "fast"
    assert unknown["systemone:kind"] == 1


def test_a_signal_predicate_the_label_fails_proves_a_non_match():
    recipe = _multi_choice(predicate={"gte": 0.6})
    unknown = {}
    evidence = row(signal_values={"systemone:kind:chat": 0.2})
    assert rule_replay.select(recipe, evidence, unknown)["name"] == "fast"
    assert "systemone:kind" not in unknown


def test_a_condition_predicate_decides_a_multi_choice_label():
    recipe = _multi_choice()
    leaf = recipe["decisions"][-1]["rules"]["conditions"][0]
    leaf["predicate"] = {"gte": 0.7}
    assert (
        rule_replay.select(recipe, row(signal_values={"systemone:kind:chat": 0.8}))[
            "name"
        ]
        == "casual"
    )
    assert (
        rule_replay.select(recipe, row(signal_values={"systemone:kind:chat": 0.5}))[
            "name"
        ]
        == "fast"
    )


def test_signature_lists_only_changed_rows():
    changed = copy.deepcopy(RECIPE)
    changed["decisions"][2]["rules"]["conditions"][0]["label"] = "stem"
    rows = [
        row(
            "r1",
            signal_values={"systemone:task:code": 0.8},
            projections=["effort_high"],
        ),
        row("r2", signal_values={"systemone:task:facts": 0.7}),
    ]
    diff = rule_replay.signature(RECIPE, changed, rows)
    assert [item["request_id"] for item in diff] == ["r1"]
    assert diff[0]["before"] == "code"
    assert diff[0]["after"] == "fast"


def test_signature_counts_a_model_change_on_the_same_decision():
    changed = copy.deepcopy(RECIPE)
    changed["decisions"][2]["modelRefs"] = [{"model": "other"}]
    diff = rule_replay.signature(
        RECIPE,
        changed,
        [
            row(
                "r1",
                signal_values={"systemone:task:code": 0.8},
                projections=["effort_high"],
            )
        ],
    )
    assert diff == [
        {
            "request_id": "r1",
            "before": "code",
            "after": "code",
            "before_model": "glm",
            "after_model": "other",
            "duration_ms": 1000,
        }
    ]


def test_empty_and_is_a_match_all_fallback():
    recipe = {
        "name": "fallback",
        "signals": {"keyword": [{"name": "missing"}]},
        "decisions": [
            {
                "name": "primary",
                "priority": 10,
                "rules": {
                    "operator": "AND",
                    "conditions": [{"type": "keyword", "name": "missing"}],
                },
            },
            {
                "name": "default",
                "priority": 1,
                "rules": {"operator": "AND", "conditions": []},
            },
        ],
    }
    observed = {"signal_values": {}, "signals": {}}
    assert (
        rule_replay.node_state(
            recipe, observed, {"operator": "AND", "conditions": []}, {}
        )
        is True
    )
    assert rule_replay.select(recipe, observed)["name"] == "default"


def test_a_recorded_label_decides_a_choice_condition():
    condition = {"type": "systemone", "name": "task", "label": "code"}
    row = {
        "signal_values": {"systemone:task:code": 0.7},
        "signals": {"decision": ["task:code"]},
    }
    assert rule_replay.leaf_state(RECIPE, row, condition) is True
    row["signals"] = {"decision": ["task:facts"]}
    assert rule_replay.leaf_state(RECIPE, row, condition) is False


def test_bare_choice_routes_on_the_recorded_rule_match():
    recipe = _multi_choice(labels=["chat"])
    leaf = recipe["decisions"][-1]["rules"]["conditions"][0]
    del leaf["label"]
    evidence = row(
        signals={"decision": ["kind:chat", "kind"]},
        signal_values={"systemone:kind": 0.95},
    )
    assert rule_replay.select(recipe, evidence)["name"] == "casual"
    evidence["signals"]["decision"] = ["kind:code"]
    assert rule_replay.leaf_state(recipe, evidence, leaf) is False
    del evidence["signals"]["decision"]
    assert rule_replay.leaf_state(recipe, evidence, leaf) is None


def test_bare_set_and_span_read_matches_even_without_probabilities():
    leaf = {"type": "systemone", "name": "topics"}
    for kind in ("set", "span"):
        question = {"type": kind, "labels": [{"key": "code"}]}
        rule = {"name": "topics", "question": question}
        recipe = {"signals": {"systemone": [rule]}}
        evidence = row(signals={"decision": ["topics", "topics:code"]})
        assert rule_replay.leaf_state(recipe, evidence, leaf) is True
        evidence["signals"]["decision"] = []
        assert rule_replay.leaf_state(recipe, evidence, leaf) is False


def test_empty_or_matches_nothing():
    observed = {"signal_values": {}, "signals": {}}
    assert (
        rule_replay.node_state(
            {"signals": {}}, observed, {"operator": "OR", "conditions": []}, {}
        )
        is False
    )
    assert rule_replay.select({"decisions": []}, observed) is None


def test_edited_cutoff_respects_unknown_policy_during_strict_replay():
    recipe = copy.deepcopy(RECIPE)
    rules = {
        "operator": "AND",
        "conditions": [{"type": "systemone", "name": "tool_use"}],
    }
    high = {"name": "tool", "priority": 10, "rules": rules}
    fallback = {"name": "fallback"}
    recipe["decisions"] = [high, fallback]
    evidence = row(signals={"decision": ["tool_use"]})
    read = rule_replay.edited_leaf_reader({"tool_use"})

    assert rule_replay.select_status(recipe, evidence) == (high, False)
    assert rule_replay.select_status(recipe, evidence, evaluate_leaf=read) == (
        fallback,
        True,
    )
    with pytest.raises(rule_replay.UndecidableRouteError, match="tool"):
        rule_replay.select(recipe, evidence, require_decidable=True, evaluate_leaf=read)
    for policy, expected in (
        ("match", high),
        ("no_match", fallback),
        ("skip", fallback),
    ):
        rules["on_unknown"] = policy
        assert rule_replay.select_status(
            recipe, evidence, require_decidable=True, evaluate_leaf=read
        ) == (expected, False)


def test_recorded_noul_membership_survives_branch_removal_but_not_cutoff_changes():
    recipe = {
        "signals": {
            "systemone": [
                {
                    "name": "failure",
                    "question": {"type": "noul"},
                    "predicate": {"gte": 0.5},
                }
            ]
        }
    }
    leaf = {"type": "systemone", "name": "failure"}
    observed = {"signals": {"decision": ["turn:implement"]}}
    assert rule_replay.leaf_state(recipe, observed, leaf) is False
    assert (
        rule_replay.leaf_state(recipe, {"signals": {"decision": ["failure"]}}, leaf)
        is True
    )
    assert rule_replay.leaf_state(recipe, {}, leaf) is None
    assert (
        rule_replay.leaf_state(
            recipe,
            {**observed, "signal_errors": {"systemone:failure": "timeout"}},
            leaf,
        )
        is None
    )
    assert (
        rule_replay.leaf_state(recipe, observed, {**leaf, "predicate": {"gte": 0.8}})
        is None
    )
    read = rule_replay.edited_leaf_reader({"failure"})
    assert read(recipe, observed, leaf) is None
    assert (
        read(recipe, {**observed, "signal_values": {"systemone:failure": 0.9}}, leaf)
        is True
    )
    assert rule_replay.edited_leaf_reader({"other"})(recipe, observed, leaf) is False


def _window_recipe(upper=3):
    return {
        "name": "windows",
        "strategy": "priority",
        "signals": {
            "conversation": [
                {
                    "name": "started",
                    "feature": {
                        "type": "count",
                        "source": {"type": "assistant_tool_cycle"},
                    },
                    "predicate": {"gte": 1},
                },
                {
                    "name": "late",
                    "feature": {
                        "type": "count",
                        "source": {"type": "assistant_tool_cycle"},
                    },
                    "predicate": {"gte": upper + 1},
                },
            ]
        },
        "decisions": [
            {
                "name": "short",
                "priority": 900,
                "modelRefs": [{"model": "fast"}],
                "rules": {
                    "operator": "AND",
                    "conditions": [
                        {"type": "conversation", "name": "started"},
                        {
                            "operator": "NOT",
                            "conditions": [{"type": "conversation", "name": "late"}],
                        },
                    ],
                },
            },
            {
                "name": "catch",
                "priority": 100,
                "modelRefs": [{"model": "strong"}],
            },
        ],
    }


def test_an_edited_window_needs_the_raw_count():
    parent = _window_recipe()
    child = _window_recipe(upper=8)
    matched = row(signals={"conversation": ["started", "late"]})
    assert rule_replay.select(parent, matched)["name"] == "catch"
    unknown = {}
    decision, undecided = rule_replay.select_status(child, matched, unknown, {"late"})
    assert undecided is True
    assert decision["name"] == "catch"
    assert unknown["conversation:late"] == 1
    counted = row(
        signals={"conversation": ["started", "late"]},
        signal_values={"conversation:late": 6.0},
    )
    assert rule_replay.select(parent, counted)["name"] == "catch"
    assert rule_replay.select(child, counted)["name"] == "short"


def test_window_replay_preserves_other_leaf_readers():
    child = _window_recipe(upper=8)
    # No match bit is not proof that a changed threshold still fails.
    missing = row(signals={"conversation": ["started"]})
    counted = row(signal_values={"conversation:late": 6.0})

    def read(_recipe, _row, leaf):
        assert leaf["name"] == "started"
        return True

    _, undecided = rule_replay.select_status(
        child, missing, changed_signals={"late"}, evaluate_leaf=read
    )
    assert undecided
    assert (
        rule_replay.select(
            child,
            counted,
            changed_signals={"late"},
            evaluate_leaf=read,
            require_decidable=True,
        )["name"]
        == "short"
    )
