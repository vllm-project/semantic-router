"""Generation edits use measured, per-decision bounds and leave routing intact."""

from pathlib import Path

import pytest
import yaml
from recipe_lab.actions import generation as gen
from recipe_lab.actions import native_action, tool_search
from recipe_lab.evidence.signature import _declared_value
from recipe_lab.search import parameter_space, tool_policy_replay

EXAMPLES = Path(__file__).parents[1] / "examples"
PUBLIC = "vllm-sr/auto"


@pytest.fixture
def parent():
    return yaml.safe_load((EXAMPLES / "tool-takeover.yaml").read_bytes())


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
    for name in ("compact", "recover"):
        opts["decisions"] = [name]
        with pytest.raises(ValueError, match="fixed side"):
            tool_policy_replay.inventory(
                parent, PUBLIC, "premium", "worker", base, search=search
            )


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
        tool_search.normalize({"generation": {"decisions": ["main"], gen.TOTAL: value}})


def test_reasoning_requires_vllm_and_cannot_cross_total(parent):
    opts = {gen.REASONING: [64, 128, 256]}
    doc, _ = apply(parent, proposals(parent, max_tokens_limit=[128])[0])
    assert [p["value"] for p in proposals(doc, **opts)] == [64]
    doc, _ = apply(doc, proposals(doc, **opts)[0])
    only_total, _ = apply(doc, proposals(doc, reasoning_budget_tokens=["inherit"])[0])
    assert gen.settings(hard(only_total)) == {gen.TOTAL: 128}
    assert gen.settings(hard(doc)) == {gen.REASONING: 64, gen.TOTAL: 128}
    parent["providers"]["models"][1]["backend_refs"][0]["provider"] = "other"
    assert not proposals(parent, **opts)
    assert proposals(parent, max_tokens_limit=[128])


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
    reasoning = proposals(parent, reasoning_budget_tokens=[128])[0]
    default = proposals(parent, default_max_tokens=[128])[0]
    row = {"decision": "hard", "client_canceled": True}
    assert gen.exposure(row, total) is False
    row["generation"] = {"caller": gen.caller_limits({"max_tokens": 256})}
    for proposal in [total, reasoning]:
        assert gen.exposure(row, proposal) is None
        assert not gen.exposed(row, proposal)
        assert gen.exposure({**row, "decision": "other"}, proposal) is False
    assert gen.exposure(row, default) is False
    row["generation"]["caller"] = gen.caller_limits({"max_tokens": 64})
    assert gen.exposure(row, reasoning) is False
    assert gen.exposure(row, total) is False
    row["generation"]["caller"] = gen.caller_limits({"thinking_token_budget": 16})
    assert gen.exposure(row, reasoning) is False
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
    reasoning = proposals(parent, reasoning_budget_tokens=[128])[0]
    assert changed(reasoning, {}, reasoning_tokens=200, output_limit=256)
    assert not changed(reasoning, {}, completion_tokens=2048, output_limit=4096)
    assert not changed(reasoning, {"thinking_token_budget": 64}, reasoning_tokens=64)
    assert not changed(reasoning, {}, reasoning_tokens=64, output_limit=96)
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
