"""ConfigSpace discovery, capability negotiation, mutation validity."""

from __future__ import annotations

import random

from recipe_lab.rsi.configspace import ALL_CAPABILITIES, SpaceContext, default_space
from recipe_lab.rsi.docpath import get_path, set_path
from recipe_lab.rsi.validate import real_schema_errors

DOC = {
    "recipes": [
        {
            "name": "r",
            "signals": {"domains": [{"name": "math", "labels": ["math"]}]},
            "decisions": [
                {
                    "name": "dm",
                    "priority": 10,
                    "rules": {
                        "operator": "AND",
                        "conditions": [{"type": "domain", "name": "math"}],
                    },
                    "modelRefs": [{"model": "gpt-3.5-turbo-1106"}, {"model": "x"}],
                    "algorithm": {"type": "static"},
                },
                {
                    "name": "dflt",
                    "priority": 0,
                    "modelRefs": [{"model": "x"}],
                    "algorithm": {
                        "type": "multi_factor",
                        "multi_factor": {"weights": {"quality": 0.5, "cost": 0.5}},
                    },
                },
            ],
        }
    ]
}
CTX = SpaceContext(
    models=["x", "y", "gpt-3.5-turbo-1106"],
    cost_order=["x", "y", "gpt-3.5-turbo-1106"],
    domain_labels=["law", "math", "code"],
    allow_topology=True,
)


def test_docpath_key_selector_handles_dots_and_slashes():
    d: dict = {}
    set_path(d, "a.scores[key=gpt-3.5-turbo-1106]", 0.4)
    set_path(d, "a.scores[key=meta/llama-2-70b]", 0.2)
    assert get_path(d, "a.scores[key=gpt-3.5-turbo-1106]") == 0.4
    assert d["a"]["scores"]["meta/llama-2-70b"] == 0.2


def test_params_discovered_from_real_schema():
    paths = [p.path for p in default_space().params(DOC, CTX)]
    assert "recipes[name=r].signals.domains[name=math].predicate.gte" in paths
    assert (
        "recipes[name=r].signals.domains[name=math].model_scores[model=gpt-3.5-turbo-1106].score"
        in paths
    )
    assert (
        "recipes[name=r].decisions[name=dflt].algorithm.multi_factor.weights.quality"
        in paths
    )
    # escalate params only exist for escalate decisions
    assert not any("escalate" in p for p in paths)


def test_capability_negotiation_drops_unscorable_domains():
    names = default_space(capabilities=("single_turn",)).names()
    assert "protection" not in names and "learning" not in names
    full = default_space(capabilities=ALL_CAPABILITIES).names()
    assert "protection" in full and "learning" in full


def test_enabled_filter_restricts_domains():
    sp = default_space(enabled=["algorithm"])
    assert sp.names() == ["algorithm"]


def test_param_values_stay_in_bounds():
    rng = random.Random(0)
    for p in default_space().params(DOC, CTX):
        if p.kind in ("float", "int"):
            for _ in range(50):
                v = p.perturb(p.default, rng)
                assert p.lo <= v <= p.hi


def test_mutations_always_produce_valid_real_schema():
    sp = default_space()
    rng = random.Random(3)
    doc = DOC
    seen = set()
    for _ in range(300):
        out = sp.mutate(doc, CTX, rng)
        if out is None:
            continue
        new, origin = out
        seen.add(origin.split(":")[0] + ":" + origin.split(":")[1])
        assert not real_schema_errors(new), (origin, real_schema_errors(new))
        doc = new
    assert {
        "param:signal_thresholds",
        "mutate:rules",
        "mutate:algorithm",
        "mutate:modelsets",
    } <= seen


def test_topology_ops_disabled_without_permission():
    ctx = SpaceContext(
        models=CTX.models, domain_labels=CTX.domain_labels, allow_topology=False
    )
    sp = default_space(enabled=["rules"])
    rng = random.Random(0)
    assert all(sp.mutate(DOC, ctx, rng) is None for _ in range(30))


def test_real_schema_rejects_placeholder_and_undeclared_signals():
    bad = {
        "recipes": [
            {
                "name": "r",
                "decisions": [
                    {
                        "name": "a",
                        "modelRefs": [{"model": "m"}],
                        "rules": [{"name": "placeholder"}],
                    },
                    {
                        "name": "b",
                        "modelRefs": [{"model": "m"}],
                        "rules": {
                            "operator": "AND",
                            "conditions": [{"type": "domain", "name": "ghost"}],
                        },
                    },
                ],
            }
        ]
    }
    errs = real_schema_errors(bad)
    assert any("mapping" in e for e in errs)
    assert any("undeclared" in e for e in errs)


def test_rebuild_domain_builds_guided_valid_recipe():
    from recipe_lab.rsi.configspace.domains.rules import Rules

    stats = {
        "*": {"x": (0.5, 1.0), "y": (0.9, 5.0)},
        "law": {"x": (0.8, 1.0), "y": (0.9, 5.0)},
        "code": {"x": (0.2, 1.0), "y": (0.9, 5.0)},
    }
    ctx = SpaceContext(
        models=["x", "y"],
        domain_labels=["law", "code"],
        allow_topology=True,
        stats=stats,
    )
    base = {
        "recipes": [
            {
                "name": "r",
                "decisions": [
                    {
                        "name": "default",
                        "priority": 0,
                        "modelRefs": [{"model": "x"}],
                        "algorithm": {"type": "static"},
                    }
                ],
            }
        ]
    }
    import copy

    built = None
    for seed in range(80):
        doc = copy.deepcopy(base)
        if (
            Rules().mutate(doc, ctx, random.Random(seed))
            and len(doc["recipes"][0]["decisions"]) == 3
        ):
            built = doc
            break
    assert built is not None
    assert not real_schema_errors(built)
    by = {
        d["name"]: d["modelRefs"][0]["model"] for d in built["recipes"][0]["decisions"]
    }
    assert by["default__code"] == "y"  # cheap model is poor on code


def test_model_scores_use_real_list_schema():
    sp = default_space(enabled=["model_scores"])
    p = next(p for p in sp.params(DOC, CTX) if p.path.endswith("[model=x].score"))
    new = p.with_value(DOC, 0.3)
    ms = new["recipes"][0]["signals"]["domains"][0]["model_scores"]
    assert {"model": "x", "score": 0.3} in ms
    assert not real_schema_errors(new)
