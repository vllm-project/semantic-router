"""Generation edits use measured, per-decision bounds and leave routing intact."""

from pathlib import Path

import pytest
import yaml
from recipe_lab.actions import generation as gen
from recipe_lab.actions import native_action
from recipe_lab.evidence.signature import _declared_value
from recipe_lab.search import parameter_space

EXAMPLES = Path(__file__).parents[1] / "examples"
PUBLIC = "vllm-sr/auto"


@pytest.fixture
def parent():
    return {
        "version": "v0.5",
        "entrypoints": [{"model_names": [PUBLIC], "recipe": "code"}],
        "recipes": [
            {
                "name": "code",
                "decisions": [
                    {"name": name, "modelRefs": [{"model": "worker"}]}
                    for name in ("hard", "work")
                ],
            }
        ],
        "providers": {"models": [{"name": "worker"}]},
    }


def proposals(doc, **options):
    search = {"decisions": ["hard"], **options}
    return list(
        gen.proposals(doc, PUBLIC, native_action.config_hash(doc), search=search)
    )


def apply(doc, proposal):
    return gen.apply(
        doc,
        proposal["space"],
        proposal["value"],
        public_model=PUBLIC,
        config_sha256=native_action.config_hash(doc),
    )


def hard(doc):
    return next(d for d in doc["recipes"][0]["decisions"] if d["name"] == "hard")


def test_default_inherits_and_search_is_bounded_and_opt_in(parent):
    search = yaml.safe_load((EXAMPLES / "generation-search.yaml").read_bytes())
    base = native_action.config_hash(parent)
    assert not list(gen.proposals(parent, PUBLIC, base))
    assert all("reliability" not in model for model in parent["providers"]["models"])
    opts = search["generation"]
    items = proposals(parent, **opts)
    sites = {(p["space"]["decision"], p["space"]["field"]) for p in items}
    assert sites == {
        (name, field) for name in opts["decisions"] for field in gen.FIELDS
    }
    assert len(items) == opts["max_candidates"]
    assert len(
        {native_action.config_hash(apply(parent, item)[0]) for item in items}
    ) == len(items)
    assert proposals(parent, **{**opts, "max_candidates": 3}) == [
        {
            **p,
            "space": {**p["space"], "generation_search": {**opts, "max_candidates": 3}},
        }
        for p in items[:3]
    ]


@pytest.mark.parametrize("field", gen.FIELDS)
def test_add_tune_restore_and_reject_forgery(parent, field):
    opts = {field: [64, 128, 256, 512, "inherit"]}
    new = proposals(parent, **opts)[1]
    doc, edit = apply(parent, new)
    assert edit["before"] == "inherit" and gen.settings(hard(doc)) == {field: 128}
    remove, lower, higher = proposals(doc, **opts)
    assert [lower["value"], higher["value"]] == [64, 256]
    assert gen.settings(hard(apply(doc, higher)[0])) == {field: 256}
    assert _declared_value(remove["space"], "inherit") == "inherit"
    clean, edit = apply(doc, remove)
    assert clean == parent and "plugins" not in hard(clean)
    key = parameter_space.edit_class(gen.ACTION, edit)
    assert parameter_space.parameter_key(key) == key
    assert parameter_space.parameter_key(key.rsplit(":", 1)[0] + ":64") != key
    for wrong in (True, 64.0, 512, 0, "64", "auto"):
        with pytest.raises(ValueError, match="stale"):
            apply(doc, {**lower, "value": wrong})
    with pytest.raises(ValueError, match="stale"):
        apply(parent, remove)


@pytest.mark.parametrize(
    "value", [[True], [0], [1.5], [7, 7], [2**63], ["off"], [], list(range(1, 10))]
)
def test_reject_bad_domains(value):
    with pytest.raises(ValueError, match="generation"):
        gen.normalize({"decisions": ["main"], gen.TOTAL: value})


def test_budget_edit_preserves_other_plugins_refs_and_existing_order(parent):
    from copy import deepcopy

    lane = hard(parent)
    lane["modelRefs"][0]["reasoning_effort"] = "high"
    lane["modelRefs"].append({"model": "other"})
    lane["fallback"] = {"enabled": True}
    lane["plugins"] = [{"type": "prompt_cache", "configuration": {"enabled": True}}]
    original = deepcopy(parent)
    child, _ = apply(parent, proposals(parent, max_tokens_limit=[128])[0])
    assert parent == original
    assert hard(child)["plugins"][0] == lane["plugins"][0]
    assert hard(child)["modelRefs"] == lane["modelRefs"]
    assert hard(child)["fallback"] == lane["fallback"]
    clean, _ = apply(child, proposals(child, max_tokens_limit=["inherit"])[0])
    assert clean == parent
    hard(child)["plugins"].reverse()
    tuned, _ = apply(child, proposals(child, max_tokens_limit=[256])[0])
    assert hard(tuned)["plugins"][1] == lane["plugins"][0]
    hard(child)["plugins"].append(hard(child)["plugins"][0])
    with pytest.raises(ValueError, match="unambiguous"):
        proposals(child, max_tokens_limit=[256])


def test_router_does_not_offer_unsupported_reasoning_caps(parent):
    with pytest.raises(ValueError, match="generation"):
        proposals(parent, reasoning_budget_tokens=[128])


@pytest.mark.parametrize("limit", [-1, True, 1.0, 4])
def test_uncertain_cap_is_inside_the_candidate_limit(parent, limit):
    with pytest.raises(ValueError, match="max_uncertain_candidates"):
        proposals(
            parent,
            max_tokens_limit=[64],
            max_candidates=3,
            max_uncertain_candidates=limit,
        )


def test_incomplete_requests_only_qualify_for_effective_tightening(parent):
    total = proposals(parent, max_tokens_limit=[128])[0]
    default = proposals(parent, default_max_tokens=[128])[0]
    row = {"decision": "hard", "client_canceled": True}
    assert gen.exposure(row, total) is False
    row["generation"] = {"caller": gen.caller_limits({"max_tokens": 256})}
    assert gen.exposure(row, total) is None
    assert not gen.exposed(row, total)
    assert gen.exposure({**row, "decision": "other"}, total) is False
    row["generation"]["caller"] = gen.caller_limits({})
    assert gen.exposure(row, total) is False
    assert gen.exposure(row, default) is None
    doc, _ = apply(parent, total)
    row["generation"] = {
        "caller": gen.caller_limits({"max_tokens": 512}),
        "output_limit": 128,
    }
    for item in proposals(doc, max_tokens_limit=[64, 256, "inherit"]):
        assert gen.exposure(row, item) is (None if item["value"] == 64 else False)


def test_actual_use_and_caller_bounds_control_exposure(parent):
    def changed(p, request, **evidence):
        row = {
            "decision": "hard",
            "generation": {"caller": gen.caller_limits(request), **evidence},
        }
        return gen.exposed(row, p)

    total = proposals(parent, max_tokens_limit=[128])[0]
    used = {"completion_tokens": 180, "output_limit": 256}
    assert changed(total, {"max_completion_tokens": 256}, **used)
    assert not changed(total, {}, **used)
    assert not changed(total, {"max_tokens": 64}, **used)
    assert not changed(
        total, {"max_tokens": 256}, output_limit=256, completion_tokens=40
    )
    default = proposals(parent, default_max_tokens=[128])[0]
    assert changed(default, {}, completion_tokens=180)
    assert not changed(default, {"max_tokens": 256}, **used)
    assert not changed(default, {"max_tokens": True}, **used)
    assert not changed(default, {})
    doc, _ = apply(parent, total)
    inherit = proposals(doc, max_tokens_limit=["inherit"])[0]
    assert changed(inherit, {"max_tokens": 256}, output_limit=128, truncated=True)
    assert not changed(inherit, {"max_tokens": 128}, output_limit=128, truncated=True)
    assert not changed(inherit, {"max_tokens": 256}, output_limit=64, truncated=True)
    assert not changed(inherit, {"max_tokens": 256}, output_limit=128)
    doc, _ = apply(doc, proposals(doc, default_max_tokens=[128])[0])
    assert not changed(
        proposals(doc, max_tokens_limit=["inherit"])[0],
        {},
        output_limit=128,
        truncated=True,
    )


def test_edit_detaches_whole_anchored_decision_list(parent):
    parent["recipes"].append(
        {"name": "other", "decisions": parent["recipes"][0]["decisions"]}
    )
    parent = yaml.safe_load(yaml.safe_dump(parent))
    assert parent["recipes"][0]["decisions"] is parent["recipes"][1]["decisions"]
    result, _ = apply(parent, proposals(parent, max_tokens_limit=[128])[0])
    assert result["recipes"][1] == parent["recipes"][1]
    assert hard(result) != hard(parent)
