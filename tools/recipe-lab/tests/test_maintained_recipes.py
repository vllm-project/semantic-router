"""Exercise the shipped templates, never hand-trimmed copies."""

import copy
import json

import pytest
from recipe_lab.actions import native_action
from recipe_lab.authoring import recipe_draft, recipe_template, recipe_variations
from recipe_lab.core.loop_evidence import require_isolated
from recipe_lab.core.routing_semantics import single_static
from recipe_lab.planning.planning_space import build_space
from recipe_lab.search import exposure, rule_replay
from tests.test_recipe_draft import BINDS, FAST, PUBLIC, STRONG, providers

ARGS = {"public_model": PUBLIC, "strong": STRONG, "fast": FAST}
ROOT = recipe_template.recipes_root()
TEMPLATES = sorted(p.parent.name for p in (ROOT / "routing").glob("*/recipe.yaml"))


def bound(name="software-engineering", provider_doc=None):
    template = recipe_template.template_info(recipe=name)
    supplied = recipe_draft.parse_binds(BINDS)
    bindings = {group: supplied[group] for group in template["groups"]}
    p = provider_doc or providers()
    recipe_draft.validate_cards(p, template, bindings)
    composed = recipe_template.compose_bound(
        template, bindings, p["providers"]["models"]
    )
    return recipe_template.into_provider_config(p, composed, PUBLIC), template, bindings


@pytest.mark.parametrize("name", TEMPLATES)
def test_loaded_from_maintained_source_and_editable(name):
    doc, t, _ = bound(name)
    snapshot = copy.deepcopy(doc)
    recipe = require_isolated(doc, PUBLIC)
    inventory = build_space(doc, **ARGS)["inventory"]
    assert len(inventory["decisions"]) == len(t["lanes"])
    assert inventory["strategy"] == "priority"
    assert inventory["validation"]["replay"] == "native"
    assert set(inventory["entrypoint_aliases"]) >= {PUBLIC, "vllm-sr/auto"}
    assert rule_replay.stateful_reason(recipe, {})
    assert inventory["choice_labels"]
    assert doc == snapshot
    sha = native_action.config_hash(doc)
    _, action, raw, value = next(exposure._entries(inventory, name, sha, PUBLIC))
    assert action == "decision_priority"
    child, _ = native_action.apply(
        doc, raw, value, public_model=PUBLIC, config_sha256=sha
    )
    assert doc == snapshot and child != doc
    assert all(child[k] == doc[k] for k in doc if k != "recipes")
    assert require_isolated(child, "vllm-sr/auto") == require_isolated(child, PUBLIC)


def test_preserve_other_entrypoints_and_reject_ambiguous_aliases():
    p = providers()
    p["recipes"] = [{"name": "other", "decisions": []}]
    p["entrypoints"] = [{"recipe": "other", "model_names": ["other"], "default": True}]
    doc, _, _ = bound(provider_doc=p)
    assert doc["recipes"][1:] == p["recipes"]
    assert doc["entrypoints"][1:] == p["entrypoints"]
    assert not doc["entrypoints"][0].get("default")
    require_isolated(doc, PUBLIC)
    other = doc["entrypoints"][1]
    other["model_names"].append("vllm-sr/auto")
    with pytest.raises(ValueError, match="ambiguous"):
        require_isolated(doc, PUBLIC)
    other.update(recipe="software-engineering", model_names=["other"])
    with pytest.raises(ValueError, match="shared"):
        require_isolated(doc, PUBLIC)


def test_default_algorithm_does_not_certify_dynamic_routing():
    lane = {"modelRefs": [{"model": "a"}]}
    assert single_static(lane)
    for extra in (
        {"modelRefs": [{"model": "a"}, {"model": "b"}]},
        {"retention": {"move": "up"}},
        {"algorithm": {"type": "random"}},
        {"fallback": {"enabled": True}},
    ):
        assert not single_static({**lane, **extra})


def test_one_inventory_composes_bound_steps_and_observed_sites():
    from recipe_lab.authoring import recipe_variations
    from recipe_lab.search import delivery_replay

    doc, t, bindings = bound()
    base = native_action.config_hash(doc)
    values = [
        {
            "decision": "plan",
            "prompt_tokens": n,
            "signal_values": {"systemone:role:plan": n / 20000},
        }
        for n in (2000, 8000, 16000)
    ]
    opts = {
        "source": recipe_variations.source(t, bindings, "cpu"),
        "max_candidates": 16,
    }
    children = delivery_replay.inventory(
        doc, PUBLIC, STRONG, FAST, base, search=opts, rows=values
    )
    families = {c["family"] for c in children.values()}
    assert (
        len(children) == 16
        and {
            "choice",
            "priority",
            "rule_logic",
            "rule_probability",
            "recipe_binding",
            "context_limit",
        }
        <= families
    )
    assert "reasoning_effort" not in families and "fresh_score" not in families
    for sha, child in children.items():
        proposal = child["proposal"]
        actual, edit = native_action.apply(
            doc,
            json.dumps(proposal["space"]).encode(),
            proposal["value"],
            public_model=PUBLIC,
            config_sha256=base,
        )
        assert native_action.config_hash(actual) == sha and actual != doc
        assert actual["providers"] == doc["providers"]
        assert actual["global"] == doc["global"]
        if child["family"] == "recipe_binding":
            name = edit["target"][0]
            start = json.loads(edit["after"])
            expected = recipe_template.compose_bound(
                t, bindings, doc["providers"]["models"], starts={name: start}
            )
            assert expected["recipes"] == actual["recipes"]
    assert base == native_action.config_hash(doc)


def test_binding_neighbors_keep_protocol_specific_plugins_across_cached_drafts():
    from recipe_lab.actions import maintained
    from recipe_lab.authoring import recipe_variations

    _, t, bindings = bound()
    bindings["general"] = [FAST]
    source = recipe_variations.source(t, bindings, "cpu")
    for protocol in ("chat_completions", "messages", "responses", "messages"):
        p = providers()
        cards = p["providers"]["models"]
        cards[0]["api_format"] = protocol
        doc = recipe_template.into_provider_config(
            p, recipe_template.compose_bound(t, bindings, cards, platform="cpu"), PUBLIC
        )
        base = native_action.config_hash(doc)
        changes = set()
        for edit in maintained.proposals(doc, PUBLIC, base, {"source": source}, []):
            if edit["space"]["action"] != "recipe_binding":
                continue
            name = edit["space"]["target"][0]
            if name not in ("implement", "implement-hard"):
                continue
            expected = recipe_template.compose_bound(
                t,
                bindings,
                cards,
                platform="cpu",
                starts={name: json.loads(edit["value"])},
            )
            actual, _ = maintained.apply(
                doc, **edit, public_model=PUBLIC, config_sha256=base
            )
            assert actual["recipes"] == expected["recipes"]
            assert actual["providers"] == doc["providers"]
            changes.add(name)
        assert changes == {"implement", "implement-hard"}


def test_catalog_effort_matches_composer_and_no_unknown_caps():
    from recipe_lab.actions import maintained
    from recipe_lab.authoring import recipe_variations

    t = recipe_template.template_info(recipe="software-engineering")
    model = t["groups"]["strong"]["recommended"][0]
    p = providers()
    p["providers"]["models"][0]["name"] = model
    b = {
        k: [model if item == STRONG else item for item in ids]
        for k, ids in recipe_draft.parse_binds(BINDS).items()
    }
    doc = recipe_template.into_provider_config(
        p, recipe_template.compose_bound(t, b, p["providers"]["models"]), PUBLIC
    )
    options = {"source": recipe_variations.source(t, b, "cpu")}
    sha = native_action.config_hash(doc)
    edits = list(maintained.proposals(doc, PUBLIC, sha, options, []))
    effort = next(e for e in edits if e["space"]["action"] == "reasoning_effort")
    child, _ = maintained.apply(doc, **effort, public_model=PUBLIC, config_sha256=sha)
    assert child != doc
    bad = copy.deepcopy(effort)
    bad["space"]["source"]["template"]["sha256"] = "stale"
    with pytest.raises(ValueError, match="changed"):
        maintained.apply(doc, **bad, public_model=PUBLIC, config_sha256=sha)


def test_fresh_gate_requires_code_trace_and_scoped_calibration():
    from recipe_lab.actions import maintained

    doc, _, _ = bound()
    lane = doc["recipes"][0]["decisions"][-1]
    policy = doc["global"]["router"]["learning"]["protection"]["session_policy"]
    gate = {"mode": "observe", "model": FAST, "otherwise": STRONG}
    lane["session_policy"]["fresh_gate"] = gate
    rows = [
        {
            "decision": lane["name"],
            "fresh_gate": {
                "code": True,
                "score": s,
                "calibration_id": "cal",
                "mode": "observe",
            },
        }
        for s in (-0.9, -0.5, 1.2, 1.8)
    ]

    def candidates():
        return [
            p
            for p in maintained.proposals(
                doc, PUBLIC, native_action.config_hash(doc), {}, rows
            )
            if p["space"]["action"].startswith("fresh")
        ]

    assert not candidates()
    policy["fresh_gate"] = {"score_threshold": 0, "calibration_id": "cal"}
    assert [p["value"] for p in candidates()] == ["apply"]
    gate["mode"] = "apply"
    assert not candidates()
    for row in rows:
        row["fresh_gate"]["mode"] = "apply"
    assert [p["value"] for p in candidates()] == ["observe", -0.7, 0.35]
    doc["recipes"].append({"name": "other"})
    assert [p["value"] for p in candidates()] == ["observe"]


def test_shared_predicate_and_rule_cutoff_have_independent_targets():
    from recipe_lab.actions import maintained

    doc, _, _ = bound()
    r = doc["recipes"][0]
    question = next(q for q in r["signals"]["systemone"] if q["name"] == "same-kind")
    question["predicate"] = {"gte": 0.5}
    rows = [{"signal_values": {"systemone:same-kind": p}} for p in (0.1, 0.3, 0.6)]
    sha = native_action.config_hash(doc)
    alternatives = list(maintained.proposals(doc, PUBLIC, sha, {}, rows))
    assert {"rule_probability", "signal_probability"} <= {
        p["space"]["action"] for p in alternatives
    }
    for proposal in alternatives:
        if not proposal["space"]["action"].endswith("probability"):
            continue
        result, _ = maintained.apply(
            doc, **proposal, public_model=PUBLIC, config_sha256=sha
        )
        assert result != doc
        assert question["predicate"] == {"gte": 0.5}


def test_tight_binding_budget_reaches_a_late_observed_lane():
    from recipe_lab.authoring import recipe_variations
    from recipe_lab.search import delivery_replay

    doc, t, bindings = bound()
    sha = native_action.config_hash(doc)
    opts = {"source": recipe_variations.source(t, bindings, "cpu")}

    def targets(limit, rows):
        menu = delivery_replay.inventory(
            doc,
            PUBLIC,
            STRONG,
            FAST,
            sha,
            search={**opts, "max_candidates": limit},
            rows=rows,
        )
        return [
            item["proposal"]["space"]["target"][0]
            for item in menu.values()
            if item["family"] == "recipe_binding"
        ]

    all_lanes = list(dict.fromkeys(targets(128, [])))
    assert len(all_lanes) > 1
    rows = [{"decision": all_lanes[-1]}]
    assert targets(1, rows) == [all_lanes[-1]]
    held = {"decision": all_lanes[0], "ladder_move": "hold"}
    assert targets(1, [held] * 200 + rows) == [all_lanes[-1]]
    long = {"decision": all_lanes[0], "session_sha256": "long"}
    spread = [dict(rows[0], session_sha256=key) for key in ("a", "b")]
    assert targets(1, [long] * 10 + spread) == [all_lanes[-1]]
    assert set(targets(128, rows)) == set(all_lanes)


@pytest.mark.parametrize("other", ["research", "software-engineering"])
def test_composer_does_not_borrow_options_from_another_draft(other):
    doc, _, _ = bound()
    _, template, bindings = bound(other)
    if other == "software-engineering":
        bindings["strong"] = [FAST]
    source = recipe_variations.source(template, bindings, "cpu")
    assert not list(recipe_variations.choices(doc, doc["recipes"][0], source))
