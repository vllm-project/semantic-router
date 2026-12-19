"""Recovery policy must expose both rescue and recovery to ordinary routing."""

import copy

import pytest
from recipe_lab.actions.tool_recovery import recovery_recipe
from recipe_lab.search.rule_replay import select


def parent():
    return {
        "recipes": [
            {
                "name": "default",
                "signals": {
                    "systemone": [
                        {
                            "name": "diagnostic",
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
                        "name": "expert",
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


def prepare(doc, **kwargs):
    return recovery_recipe(doc, strong_decision="expert", repeat_limit=2, **kwargs)


def test_progress_mode_reacts_to_recurrence_separately_from_retry():
    recipe = prepare(parent(), hold_steps=2, hold_exit="progress")["recipes"][0]
    decision = recipe["decisions"][1]
    assert decision["tool_turn_hold"] == {"steps": 2, "exit": "progress"}
    sources = {
        x["feature"]["source"]["type"]: "conversation:" + x["name"]
        for x in recipe["signals"]["conversation"]
    }
    for name in ("tool_repair_failure", "tool_failure_recurred", "tool_timeout"):
        assert sources[name] in [
            "conversation:" + leaf["name"]
            for leaf in decision["rules"]["conditions"]
            if leaf.get("type") == "conversation"
        ]
    assert "tool_wait_ms" not in sources


def test_recovery_preserves_parent_and_priority():
    doc = parent()
    saved = copy.deepcopy(doc)
    recipe = prepare(doc)["recipes"][0]
    assert doc == saved
    before = doc["recipes"][0]
    assert recipe["signals"]["systemone"] == before["signals"]["systemone"]
    strong = recipe["decisions"][1]
    assert "tool_turn_hold" not in strong
    assert strong["rules"]["conditions"][0] == before["decisions"][1]["rules"]
    assert strong["priority"] == 320
    assert recipe["decisions"][0] == before["decisions"][0]
    assert len(recipe["decisions"]) == len(before["decisions"])
    source = recipe["signals"]["conversation"][0]
    assert source["feature"]["source"]["type"] == "repeated_tool_result"
    assert source["predicate"]["gte"] == 2
    for repeats, want in [(0, "fast"), (1, "fast"), (2, "expert")]:
        row = {"signal_values": {"conversation:" + source["name"]: repeats}}
        assert select(recipe, row)["name"] == want


def test_local_review_clones_explicit_deployment():
    doc = parent()
    original = doc["recipes"][0]["signals"]["systemone"][0]
    original["deployment"] = "local"
    signals = prepare(doc, failure_signal="diagnostic")["recipes"][0]["signals"]
    first, second = signals["systemone"]
    assert first == original
    assert second["deployment"] == "local"
    assert second["predicate"] == original["predicate"]
    assert second["name"] != first["name"]


@pytest.mark.parametrize("policy", ["match", "no_match", "fail_request"])
def test_unknown_policy_remains_at_the_root(policy):
    doc = parent()
    original = doc["recipes"][0]["decisions"][1]["rules"]
    original["on_unknown"] = policy
    rules = prepare(doc)["recipes"][0]["decisions"][1]["rules"]
    assert original["on_unknown"] == rules["on_unknown"] == policy
    assert all("on_unknown" not in child for child in rules["conditions"])
    if policy != "no_match":
        with pytest.raises(ValueError, match="on_unknown"):
            prepare(doc, failure_signal="diagnostic")


def test_optional_review_only_sets_root_unknown_policy():
    doc = prepare(parent(), failure_signal="diagnostic")
    root = doc["recipes"][0]["decisions"][1]["rules"]
    assert root["on_unknown"] == "no_match"
    assert root["conditions"][-1] == {
        "type": "systemone",
        "name": "recovery_local_review",
    }


def test_window_replay_is_unknown_even_for_catch_all():
    from recipe_lab.search import rule_replay

    before = prepare(parent())["recipes"][0]
    recipe = prepare(parent(), hold_steps=2)["recipes"][0]
    row = {"request_id": "a", "signals": {}}
    assert rule_replay.select_status(recipe, row) == (None, True)
    with pytest.raises(rule_replay.UndecidableRouteError):
        rule_replay.signature(before, recipe, [row])
    report = rule_replay.replay(recipe, [row])
    assert report["unknown_conditions"] == {"stateful_tool_turn_hold": 1}
    assert report["rows"][0]["decision"] is None
    assert report["coverage"] == {"total": 1, "decidable": 0, "unknown": 1}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hold_steps": 0},
        {"hold_steps": 33},
        {"hold_exit": "repair"},
        {"hold_exit": "bad"},
        {"failure_signal": "missing"},
    ],
)
def test_reject_invalid_options(kwargs):
    with pytest.raises(ValueError):
        prepare(parent(), **kwargs)


def test_reject_ambiguous_or_destructive_extension():
    with pytest.raises(ValueError):
        prepare(prepare(parent()))
    with pytest.raises(ValueError):
        recovery_recipe(parent(), strong_decision="fast", repeat_limit=1)
    with pytest.raises(ValueError):
        recovery_recipe(parent(), strong_decision="expert", repeat_limit=0)
    doc = parent()
    doc["global"] = {"router": {"learning": {"enabled": True}}}
    with pytest.raises(ValueError, match="session protection"):
        prepare(doc, hold_steps=1)


def test_confirmation_reviews_the_first_result_without_routing_on_it_alone():
    doc = parent()
    saved = copy.deepcopy(doc)
    recipe = prepare(doc, confirm_failure_signal="diagnostic")["recipes"][0]
    assert doc == saved
    original, first, retry = recipe["signals"]["systemone"]
    assert original == saved["recipes"][0]["signals"]["systemone"][0]
    assert first["input"] == {"request": False, "tool_failure_probe": "initial"}
    assert retry["input"] == {"request": False, "tool_failure_probe": "retry"}
    root = recipe["decisions"][1]["rules"]
    assert root["on_unknown"] == "no_match"
    gate = root["conditions"][-1]
    assert gate["operator"] == "AND"
    assert [c["name"] for c in gate["conditions"]] == [first["name"], retry["name"]]
    for labels, want in (
        ([first["name"]], "fast"),
        ([retry["name"]], "fast"),
        ([first["name"], retry["name"]], "expert"),
    ):
        assert select(recipe, {"signals": {"decision": labels}})["name"] == want


def test_confirmation_rejects_conflicting_configuration():
    doc = parent()
    options = {"confirm_failure_signal": "diagnostic"}
    with pytest.raises(ValueError, match="either"):
        prepare(doc, failure_signal="diagnostic", **options)
    doc["recipes"][0]["decisions"][1]["rules"]["on_unknown"] = "match"
    with pytest.raises(ValueError, match="on_unknown"):
        prepare(doc, **options)
    doc = parent()
    doc["recipes"][0]["signals"]["systemone"][0]["stage"] = "response"
    with pytest.raises(ValueError, match="request-stage"):
        prepare(doc, **options)
    doc = parent()
    doc["recipes"][0]["signals"]["systemone"][0]["predicate"] = {"lt": 0.5}
    with pytest.raises(ValueError, match="positive"):
        prepare(doc, **options)
