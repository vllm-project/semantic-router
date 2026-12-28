import random

from recipe_lab.rsi.live.canary import ScopedCanary, hybrid, pick_canary_decisions
from recipe_lab.rsi.models import AutonomyMode, ResolvedGoal, VerdictResult, Version


def goal():
    return ResolvedGoal(
        intent_name="t",
        profile="cost_saver",
        autonomy=AutonomyMode.CANARY,
        constraints={},
        objectives={},
        inventory_digest="",
        non_inferior_delta=0.03,
    )


def doc(models):
    return {
        "recipes": [
            {
                "name": "r",
                "decisions": [
                    {"name": d, "modelRefs": [{"model": models.get(d, "strong")}]}
                    for d in ("a", "b", "c", "d")
                ],
            }
        ]
    }


class World:
    """Fake router: serves whatever the applied document says; quality/cost by model."""

    def __init__(self, cheap_quality):
        self.doc, self.n, self.rng = None, 0, random.Random(0)
        self.cheap_q, self.out = cheap_quality, []

    def apply(self, d):
        self.doc = d

    def serve(self, k=40):
        for _ in range(k):
            dec = self.rng.choices(["a", "b", "c", "d"], [1, 2, 5, 8])[0]
            m = {
                x["name"]: x["modelRefs"][0]["model"]
                for x in self.doc["recipes"][0]["decisions"]
            }[dec]
            q = self.rng.random() < (self.cheap_q if m == "cheap" else 0.9)
            self.n += 1
            self.out.append(
                {
                    "id": f"r{self.n}",
                    "decision": dec,
                    "selected_model": m,
                    "actual_cost": 1.0 if m == "cheap" else 4.0,
                    "outcomes": [
                        {
                            "target": "model",
                            "target_ref": m,
                            "verdict": "good_fit" if q else "underpowered",
                        }
                    ],
                }
            )


def run(cheap_quality, looks=1, hist=600):
    w = World(cheap_quality)
    w.apply(doc({}))
    w.serve(hist)  # history under the incumbent
    base = Version(
        id="v0",
        parent_id=None,
        candidate_id=None,
        verdict_ids=[],
        config_digest="",
        resolved_goal_digest="",
        document=doc({}),
    )

    class C:
        document = doc({"a": "cheap", "b": "cheap"})

    cn = ScopedCanary(
        apply=w.apply,
        records=lambda: w.out,
        tick=lambda: w.serve(40),
        min_n=60 if looks > 1 else 30,
        looks=looks,
        timeout_s=100,
        poll_s=1,
        sleep=lambda s: None,
    )
    res, m, detail = cn.run(C, base, goal())
    return res, m, detail, w


def test_canary_applies_only_to_small_domains_and_restores():
    res, m, detail, w = run(0.9)
    assert w.doc == doc({})  # incumbent restored afterwards
    assert res == VerdictResult.PASS and m["cost_gain"] > 0


def test_canary_fails_a_candidate_that_hurts_quality():
    res, m, detail, w = run(0.5)
    assert res in (VerdictResult.FAIL, VerdictResult.INCONCLUSIVE) and m["dq"] < -0.1


def test_pick_and_hybrid():
    recs = [{"decision": d} for d in "a" * 1 + "b" * 2 + "c" * 5 + "d" * 8]
    assert pick_canary_decisions(recs, ["a", "b", "c", "d"], 0.25) == ["a", "b"]
    h = hybrid(doc({}), doc({"a": "cheap", "c": "cheap"}), ["a"])
    assert {
        d["name"]: d["modelRefs"][0]["model"] for d in h["recipes"][0]["decisions"]
    } == {"a": "cheap", "b": "strong", "c": "strong", "d": "strong"}


def test_unscopable_change_gets_no_canary():
    w = World(0.9)
    w.apply(doc({}))
    base = Version(
        id="v0",
        parent_id=None,
        candidate_id=None,
        verdict_ids=[],
        config_digest="",
        resolved_goal_digest="",
        document=doc({}),
    )
    changed = doc({})
    changed["recipes"][0]["threshold"] = 0.3

    class C:
        document = changed

    res, _, _ = ScopedCanary(apply=w.apply, records=lambda: w.out).run(C, base, goal())
    assert res == VerdictResult.INCONCLUSIVE


def _sig_doc(gte_a):
    return {
        "recipes": [
            {
                "name": "r",
                "signals": {
                    "domains": [
                        {"name": "a", "labels": ["a"], "predicate": {"gte": gte_a}},
                        {"name": "b", "labels": ["b"], "predicate": {"gte": 0.5}},
                    ]
                },
                "decisions": [
                    {
                        "name": n,
                        "rules": {
                            "operator": "AND",
                            "conditions": [{"type": "domain", "name": n}],
                        },
                        "modelRefs": [{"model": "m"}],
                    }
                    for n in ("a", "b")
                ],
            }
        ]
    }


def test_threshold_change_is_scoped_to_decisions_reading_that_signal():
    from recipe_lab.rsi.live.canary import changed_decisions, scopable

    base, cand = _sig_doc(0.5), _sig_doc(0.8)
    assert scopable(base, cand) and changed_decisions(base, cand) == {"a"}
    h = hybrid(base, cand, ["a"])
    sigs = {
        s["name"]: s["predicate"]["gte"] for s in h["recipes"][0]["signals"]["domains"]
    }
    assert sigs == {
        "a": 0.5,
        "b": 0.5,
        "a~canary": 0.8,
    }  # other decisions keep the original threshold
    refs = {
        d["name"]: d["rules"]["conditions"][0]["name"]
        for d in h["recipes"][0]["decisions"]
    }
    assert refs == {"a": "a~canary", "b": "b"}


def test_recipe_level_change_is_not_scopable():
    from recipe_lab.rsi.live.canary import scopable

    cand = _sig_doc(0.5)
    cand["recipes"][0]["learning"] = {"x": 1}
    assert not scopable(_sig_doc(0.5), cand)


def test_single_changed_decision_can_be_canaried_when_others_exist():
    recs = [{"decision": d} for d in "a" * 30 + "b" * 70]
    assert pick_canary_decisions(recs, ["a"], 0.05, total=2) == ["a"]


def test_sequential_looks_keep_soaking_while_inconclusive_and_never_fail_a_safe_change():
    res, m, _, _ = run(0.9, looks=4, hist=6000)
    assert res != VerdictResult.FAIL and m["canary_n"] > 60


def test_pick_canary_decisions_does_not_shadow_total():
    # Regression: single record on the only changed decision with total=2 must not be cut to []
    recs = [{"decision": "a"}]
    assert pick_canary_decisions(recs, ["a"], 0.05, total=2) == ["a"]


def test_changed_decisions_detects_added_and_removed():
    from recipe_lab.rsi.live.canary import changed_decisions

    base = doc({})
    added = doc({})
    added["recipes"][0]["decisions"].append(
        {"name": "e", "modelRefs": [{"model": "strong"}]}
    )
    assert changed_decisions(base, added) == {"e"}

    removed = doc({})
    removed["recipes"][0]["decisions"] = removed["recipes"][0]["decisions"][:-1]
    assert changed_decisions(base, removed) == {"d"}


def test_legacy_canary_does_not_pass_when_decision_added():
    w = World(0.9)
    w.apply(doc({}))
    base = Version(
        id="v0",
        parent_id=None,
        candidate_id=None,
        verdict_ids=[],
        config_digest="",
        resolved_goal_digest="",
        document=doc({}),
    )
    added = doc({})
    added["recipes"][0]["decisions"].append(
        {"name": "e", "modelRefs": [{"model": "cheap"}]}
    )

    class C:
        document = added

    res, _, _ = ScopedCanary(apply=w.apply, records=lambda: w.out).run(C, base, goal())
    assert res == VerdictResult.INCONCLUSIVE


def test_scoped_canary_restores_on_sigterm():
    import os
    import signal

    import pytest

    w = World(0.9)
    w.apply(doc({}))
    w.serve(60)
    base = Version(
        id="v0",
        parent_id=None,
        candidate_id=None,
        verdict_ids=[],
        config_digest="",
        resolved_goal_digest="",
        document=doc({}),
    )

    class C:
        document = doc({"a": "cheap"})

    def send_sigterm() -> None:
        os.kill(os.getpid(), signal.SIGTERM)

    cn = ScopedCanary(
        apply=w.apply,
        records=lambda: w.out,
        tick=send_sigterm,
        min_n=30,
        timeout_s=100,
        poll_s=1,
        sleep=lambda _s: None,
    )
    with pytest.raises(SystemExit):
        cn.run(C, base, goal())
    assert w.doc == doc({})
