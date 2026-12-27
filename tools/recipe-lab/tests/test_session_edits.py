"""Exercise native handoffs using only Router receipts and composed fixtures."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
from recipe_lab.actions import maintained, native_action
from recipe_lab.authoring import recipe_template, recipe_variations
from recipe_lab.core.routing_semantics import requires_router
from recipe_lab.core.workset import scope
from recipe_lab.search import (
    delivery_replay,
    delivery_search,
    parent_diagnostics,
    search_tree,
)
from tests.test_delivery_replay import inputs
from tests.test_maintained_recipes import bound
from tests.test_recipe_draft import FAST, PUBLIC, STRONG, providers


def fixture():
    _, t, b = bound()
    b["general"] = [FAST]
    p = providers()
    doc = recipe_template.into_provider_config(
        p,
        recipe_template.compose_bound(t, b, p["providers"]["models"], platform="cpu"),
        PUBLIC,
    )
    options = {
        "source": recipe_variations.source(t, b, "cpu"),
        "handoff": {"to": [FAST]},
    }
    return doc, options


def lane(doc, name="implement"):
    return next(x for x in doc["recipes"][0]["decisions"] if x["name"] == name)


def menu(doc, options, rows):
    return delivery_replay.inventory(
        doc,
        PUBLIC,
        STRONG,
        FAST,
        native_action.config_hash(doc),
        rows=rows,
        search={"max_candidates": 128, **options},
    )


def turns(name="implement", n=18):
    return [
        {
            "decision": name,
            "ladder_move": "hold",
            "selection_method": "hold_decision",
            "turn_kind": "tool",
            "session_sha256": "session",
        }
        for _ in range(n)
    ]


def test_bounded_handoff_and_start_use_configured_refs_only():
    doc, options = fixture()
    original = deepcopy(doc)
    rows = turns() + turns("implement-hard", 4)
    plans = [
        i for i in menu(doc, options, rows).values() if i["family"] == "tool_handoff"
    ]
    assert len(plans) == 2
    by_lane = {p["proposal"]["space"]["target"][0]: p["config"] for p in plans}
    promoted = by_lane["implement"]
    assert [r["model"] for r in lane(promoted)["modelRefs"]] == [STRONG, FAST]
    assert lane(promoted)["handoff"] == {"to": FAST}
    assert promoted["recipes"][0]["no_reading"]["start"]["model"] == STRONG
    assert lane(by_lane["implement-hard"], "implement-hard")["handoff"] == {"to": FAST}
    assert (
        promoted["providers"] == doc["providers"]
        and promoted["global"] == doc["global"]
    )
    assert doc == original
    seeded = {
        **options,
        "handoff": {
            "to": [FAST],
            "after_tool_turns": [4],
            "return_after_failures": [0],
        },
    }
    explicit = next(
        v["config"]
        for v in menu(doc, seeded, turns()).values()
        if v["family"] == "tool_handoff"
    )
    assert lane(explicit)["handoff"] == {
        "to": FAST,
        "after_tool_turns": 4,
        "return_after_failures": 0,
    }
    assert requires_router({"decisions": [lane(promoted)]})
    options["handoff"].update(decisions=["implement"], return_after_failures=[0, 6])
    children = menu(promoted, options, rows).values()
    values = {a["family"]: [] for a in children}
    for child in children:
        values[child["family"]].append(child["proposal"]["value"])
        if child["family"] == "tool_handoff":
            assert "handoff" not in lane(child["config"])
            assert lane(child["config"])["modelRefs"] == lane(promoted)["modelRefs"]
    assert values["handoff_delay"] == [18]
    assert values["handoff_failures"] == [0, 6]
    assert values["tool_handoff"] == ["off"]
    options["handoff"]["max_candidates"] = 1
    choices = menu(promoted, options, rows)
    assert sum("handoff" in x["family"] for x in choices.values()) == 1


def test_inactive_protection_no_tools_no_reading_and_forgery():
    doc, options = fixture()
    assert not any(
        v["family"] == "tool_handoff" for v in menu(doc, {}, turns()).values()
    )
    row = {
        "decision": "implement",
        "selection_method": "hold_decision",
        "ladder_move": "fresh",
    }
    items = list(menu(doc, options, [row]).values())
    assert not any(v["family"] == "tool_handoff" for v in items)
    start = next(v for v in items if v["family"] == "no_reading_start")
    assert start["config"]["recipes"][0]["no_reading"]["start"]["model"] == STRONG
    assert start["config"]["recipes"][0]["decisions"] == doc["recipes"][0]["decisions"]
    edit = next(
        v["proposal"]
        for v in menu(doc, options, turns()).values()
        if v["family"] == "tool_handoff"
    )
    edit["space"]["after"] = '{"to":"nonexistent"}'
    with pytest.raises(ValueError, match="handoff"):
        maintained.apply(
            doc,
            edit["space"],
            edit["space"]["after"],
            public_model=PUBLIC,
            config_sha256=native_action.config_hash(doc),
        )
    doc["global"]["router"]["learning"]["protection"]["enabled"] = False
    assert not any(
        v["family"] == "tool_handoff" for v in menu(doc, options, turns()).values()
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"after_tool_turns": [0]},
        {"return_after_failures": [-1]},
        {"max_candidates": True},
        {"to": ["absent"]},
    ],
)
def test_reject_unsafe_handoff_options(bad):
    doc, options = fixture()
    options["handoff"].update(bad)
    with pytest.raises(ValueError, match="handoff"):
        menu(doc, options, turns())


def test_decision_diagnostics_separate_no_reading_misses_and_kept_traffic():
    recipe = {
        "decisions": [
            {
                "name": "hard",
                "priority": 10,
                "rules": {"type": "systemone", "name": "x", "label": "hard"},
                "modelRefs": [{"model": "s"}],
            },
            {"name": "base", "priority": 1, "modelRefs": [{"model": "w"}]},
        ],
        "signals": {"systemone": [{"name": "x", "question": {"type": "choice"}}]},
    }
    active = {
        "decision": "base",
        "request_id": "a",
        "ladder_move": "fresh",
        "selected_model": "w",
        "signals": {"decision": ["x:easy"]},
    }
    rows = [
        active,
        dict(active, request_id="b", signals={}),
        dict(active, request_id="c", selection_method="hold_decision"),
        dict(
            active,
            request_id="d",
            decision="other",
            selected_model="s",
            decision_priority=20,
            signals={"decision": ["x:hard"]},
        ),
        *turns("base"),
    ]
    report = parent_diagnostics.decision_opportunities(
        recipe, rows, {"a": "task", "b": "task"}
    )
    assert report["events"] == {"hold": 18, "decision": 3, "no_reading": 1}
    assert report["decisions"]["base"]["units"] == 1
    hard = report["decisions"]["hard"]
    assert hard["higher_priority_match"] == hard["same_model_on_other_rule"] == 1
    assert (
        hard["fresh_conditions"][0]["missed"]
        == hard["fresh_conditions"][0]["unknown"]
        == 1
    )


@pytest.mark.parametrize("fires", [True, False])
def test_only_real_handoff_is_available_and_cache_preserves_it(
    tmp_path, monkeypatch, fires
):
    doc, opts = fixture()
    steps = [("implement", FAST, [{"role": "user", "content": "example"}])] * 24
    config, path, prefixes = inputs(tmp_path, doc, steps)
    packet = json.loads(path.read_bytes())
    for r in packet["requests"]:
        r.update(turns()[0])
    path.write_text(json.dumps(packet))
    opts["max_candidates"] = 1
    calls = []

    def probe(child, public, binary, cases, expected):
        calls.append(1)
        active = bool(lane(child).get("handoff"))
        return {
            key: {
                "decision": "implement",
                "turn_kind": "tool",
                "selected_model": STRONG if active and i < 12 else FAST,
                "ladder_move": "handoff" if active and fires and i == 12 else "hold",
            }
            for i, key in enumerate(expected)
        }

    monkeypatch.setattr(delivery_replay, "_probe", probe)
    with scope(cache_dir=tmp_path / "cache", runtime="a" * 64):
        for _ in range(2):
            result = delivery_replay.replay(
                config,
                path,
                prefixes,
                Path(__file__),
                PUBLIC,
                STRONG,
                FAST,
                search=opts,
            )
            proof = tmp_path / "proof.json"
            proof.write_text(json.dumps(result))
            preview = search_tree.delivery_preview(
                config, proof, public=PUBLIC, strong=STRONG, fast=FAST
            )
            edit = preview["candidates"][0]
            assert edit["changed_requests"] == 12

            def sign(edit=edit, proof=proof):
                proposal = edit["proposal"]
                return delivery_search.changed_requests(
                    doc,
                    proposal["space"]["action"],
                    json.dumps(proposal["space"]).encode(),
                    proposal["value"],
                    proof,
                    scope={r["request_id"]: "task" for r in packet["requests"]},
                    base_sha=packet["router_config_sha256"],
                    public=PUBLIC,
                    strong=STRONG,
                    fast=FAST,
                )

            if fires:
                assert sign()["changed_requests"] == 12
                assert edit["transitions"]["implement"]["handoff"] == 1
                assert "stage_exclusion" not in edit
            else:
                with pytest.raises(ValueError, match="handoff_not_observed"):
                    sign()
                assert edit["stage_exclusion"] == "handoff_not_observed"
                assert not preview["exploration_preview"]
    assert len(calls) == 2


def test_moving_no_reading_start_constrains_subsequent_binding_edits():
    doc, options = fixture()
    rows = [
        {
            "decision": "plan-hard",
            "selection_method": "hold_decision",
            "ladder_move": "fresh",
        }
    ]
    moved = next(
        v["config"]
        for v in menu(doc, options, rows).values()
        if v["family"] == "no_reading_start"
        and v["config"]["recipes"][0]["no_reading"]["start"]["model"] == STRONG
    )
    start = moved["recipes"][0]["no_reading"]["start"]
    assert start["decision"] == "plan-hard"
    children = menu(moved, options, rows)
    assert children
    for child in children.values():
        recipe = child["config"]["recipes"][0]
        ref = recipe["no_reading"]["start"]
        assert ref["model"] in {
            m["model"] for m in lane(child["config"], ref["decision"])["modelRefs"]
        }
