import random

from recipe_lab.rsi.models import AutonomyMode, CaseResult, ResolvedGoal
from recipe_lab.rsi.prune import (
    BettingTest,
    Component,
    Protection,
    PruneConfig,
    Pruner,
    e_bh,
    extract,
    remove,
    size,
)


def goal(delta=0.02):
    return ResolvedGoal(
        intent_name="t",
        profile="cost_saver",
        autonomy=AutonomyMode.AUTO,
        constraints={},
        objectives={},
        inventory_digest="",
        non_inferior_delta=delta,
    )


def test_betting_test_controls_false_rejections_and_detects_true_effects():
    rng = random.Random(0)
    false = 0
    for _ in range(200):  # H0 boundary: mean exactly -delta
        t = BettingTest(0.05)
        for _ in range(40):
            t.update(-1.0 if rng.random() < 0.05 else 0.0 for _ in range(50))
            t.update([])  # peeking after every batch is allowed
            if t.rejects(0.05):
                false += 1
                break
    assert false / 200 <= 0.06
    t = BettingTest(0.05)
    t.update([0.0] * 400)  # truly no difference: strong evidence of non-inferiority
    assert t.rejects(0.05)
    h = BettingTest(0.02)
    h.update([-1.0 if i % 4 == 0 else 0.0 for i in range(400)])  # 25% worse
    assert not h.rejects(0.05) and h.clearly_harmful()


def test_e_bh_selects_the_strongest_evidence():
    import math

    assert e_bh([math.log(1000), math.log(2), math.log(500)], 0.05) == [0, 2]
    assert e_bh([math.log(2), math.log(3)], 0.05) == []


def doc():
    mk = lambda n, dom, model, prio=10, algo=None: {
        "name": n,
        "priority": prio,
        "rules": {"operator": "AND", "conditions": [{"type": "domain", "name": dom}]},
        "modelRefs": [
            {"model": m} for m in (model if isinstance(model, list) else [model])
        ],
        "algorithm": algo or {"type": "static"},
    }
    return {
        "recipes": [
            {
                "name": "r",
                "signals": {
                    "domains": [
                        {"name": d, "labels": [d]} for d in ("a", "b", "c", "z")
                    ]
                },
                "decisions": [
                    mk("a", "a", "strong"),
                    mk("b", "b", "cheap"),
                    mk("c", "c", ["cheap", "strong"]),
                    {
                        "name": "default",
                        "priority": 0,
                        "modelRefs": [{"model": "cheap"}],
                        "algorithm": {"type": "static"},
                    },
                ],
            }
        ]
    }


def test_components_extract_and_remove_with_signal_gc():
    d = doc()
    assert {str(c) for c in extract(d) if c.kind == "decision"} == {
        "decision:a",
        "decision:b",
        "decision:c",
        "decision:default",
    }
    out = remove(d, [Component("decision", "b")])
    names = {x["name"] for x in out["recipes"][0]["decisions"]}
    sigs = {s["name"] for s in out["recipes"][0]["signals"]["domains"]}
    assert names == {"a", "c", "default"} and sigs == {
        "a",
        "c",
        "z",
    }  # b's signal goes; unrelated dead z stays
    assert (
        size(remove(d, [Component("model_ref", "c|cheap")])) == size(d) - 2
    )  # ref gone, and the pair marker with it


class World:
    """4 domains; 'strong' is right on domain a (cheap is not); b and c are equal for cheap and strong."""

    P = {("cheap", "a"): 0.2, ("strong", "a"): 0.95}

    def run(self, document, split, *, epoch=0):
        rng = random.Random(hash((split, epoch)) % 10**9 if split == "live" else 12345)
        decs = sorted(
            document["recipes"][0]["decisions"], key=lambda d: -d.get("priority", 0)
        )
        out = []
        for i in range(1500):
            dom = rng.choice("abcd")
            u = {m: rng.random() for m in ("cheap", "strong")}
            model = "cheap"
            for d in decs:
                r = d.get("rules")
                if not r or r["conditions"][0]["name"] == dom:
                    model = d["modelRefs"][0]["model"]
                    break
            p = self.P.get((model, dom), 0.7)
            out.append(
                CaseResult(
                    f"{split}{epoch}-{i}",
                    float(u[model] < p),
                    1.0 if model == "cheap" else 4.0,
                )
            )
        return out


def test_pruner_removes_redundant_and_keeps_the_decision_that_matters():
    res = Pruner(World(), goal(), PruneConfig(max_epochs=6)).run(doc())
    gone = {str(c) for c in res.removed}
    assert "decision:b" in gone  # same model as the default: redundant
    assert "decision:a" not in gone  # routes domain a to strong: removing hurts
    kept = {x["name"] for x in res.document["recipes"][0]["decisions"]}
    assert "a" in kept and size(res.document) < size(doc())


def test_protected_components_are_never_removed():
    prot = Protection(names={"decision:b"})
    res = Pruner(World(), goal(), protected=prot).run(doc())
    assert "b" in {x["name"] for x in res.document["recipes"][0]["decisions"]}


def test_unmeasurable_plugin_goes_only_on_usage_evidence():
    d = doc()
    d["recipes"][0]["decisions"][0]["plugins"] = [{"type": "semantic_cache"}]
    none = Pruner(World(), goal()).run(d)
    assert any(c.kind == "plugin" for c in extract(none.document))  # no evidence: kept
    used = Pruner(World(), goal(), usage=lambda c: (0, 1000)).run(d)
    assert not any(c.kind == "plugin" for c in extract(used.document))
    busy = Pruner(World(), goal(), usage=lambda c: (40, 1000)).run(d)
    assert any(c.kind == "plugin" for c in extract(busy.document))
