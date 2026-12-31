import random

import pytest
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


class RecipeSplitWorld:
    """Simulates a router serving weighted targets 'rsi' vs 'rsi~canary'."""

    def __init__(self, canary_quality: float, base_quality: float = 0.9) -> None:
        self.base_doc: dict | None = None
        self.cand_doc: dict | None = None
        self.pct: float = 0.0
        self.n = 0
        self.rng = random.Random(7)
        self.canary_q = canary_quality
        self.base_q = base_quality
        self.out: list[dict] = []
        self.apply_calls: list[tuple[str, float]] = []

    def apply_full(self, d: dict) -> None:
        self.base_doc = d
        self.cand_doc = None
        self.pct = 0.0
        self.apply_calls.append(("full", 100.0))

    def apply_canary(
        self, d: dict, pct: float, *, base_document: dict | None = None
    ) -> None:
        if base_document is not None:
            self.base_doc = base_document
        self.cand_doc = d
        self.pct = pct
        self.apply_calls.append(("canary", pct))

    def serve(self, k: int = 100) -> None:
        for _ in range(k):
            is_canary = self.cand_doc is not None and (
                self.rng.random() * 100.0 < self.pct
            )
            recipe = "rsi~canary" if is_canary else "rsi"
            q_rate = self.canary_q if is_canary else self.base_q
            model = "cheap" if is_canary else "strong"
            cost = 1.0 if is_canary else 4.0
            ok = self.rng.random() < q_rate
            self.n += 1
            self.out.append(
                {
                    "id": f"rs{self.n}",
                    "recipe": recipe,
                    "decision": "default",
                    "selected_model": model,
                    "actual_cost": cost,
                    "outcomes": [
                        {
                            "target": "model",
                            "target_ref": model,
                            "verdict": "good_fit" if ok else "underpowered",
                        }
                    ],
                }
            )


def test_recipe_canary_topology_and_strategy():
    base_doc = {
        "recipes": [
            {
                "name": "rsi",
                "strategy": "priority",
                "decisions": [{"name": "a", "modelRefs": [{"model": "strong"}]}],
            }
        ]
    }
    cand_doc = {
        "recipes": [
            {
                "name": "rsi",
                "strategy": "confidence",
                "fallback": {"strategy": "sequential"},
                "decisions": [
                    {"name": "a", "modelRefs": [{"model": "cheap"}]},
                    {"name": "b", "modelRefs": [{"model": "cheap"}]},
                ],
            }
        ]
    }
    base = Version(
        id="v0",
        parent_id=None,
        candidate_id=None,
        verdict_ids=[],
        config_digest="",
        resolved_goal_digest="",
        document=base_doc,
    )

    class Cand:
        document = cand_doc

    # Pass case: non-inferior quality & lower cost
    w_pass = RecipeSplitWorld(canary_quality=0.92, base_quality=0.90)
    w_pass.apply_full(base_doc)
    w_pass.serve(40)
    cn_pass = ScopedCanary(
        apply=w_pass.apply_full,
        apply_canary=w_pass.apply_canary,
        restore=w_pass.apply_full,
        records=lambda: w_pass.out,
        tick=lambda: w_pass.serve(200),
        min_n=30,
        looks=1,
        timeout_s=100,
        poll_s=1,
        sleep=lambda _s: None,
    )
    res, metrics, _ = cn_pass.run(Cand, base, goal())
    assert res == VerdictResult.PASS
    assert metrics["cost_gain"] > 0
    assert w_pass.cand_doc is None and w_pass.apply_calls[-1] == ("full", 100.0)

    # Fail case: canary hurts quality
    w_fail = RecipeSplitWorld(canary_quality=0.45, base_quality=0.90)
    w_fail.apply_full(base_doc)
    cn_fail = ScopedCanary(
        apply=w_fail.apply_full,
        apply_canary=w_fail.apply_canary,
        restore=w_fail.apply_full,
        records=lambda: w_fail.out,
        tick=lambda: w_fail.serve(200),
        min_n=30,
        looks=1,
        timeout_s=100,
        poll_s=1,
        sleep=lambda _s: None,
    )
    res_f, metrics_f, _ = cn_fail.run(Cand, base, goal())
    assert res_f == VerdictResult.FAIL
    assert metrics_f["dq"] < -0.1
    assert w_fail.cand_doc is None and w_fail.apply_calls[-1] == ("full", 100.0)

    # Global top-level diff returns INCONCLUSIVE without applying canary
    global_cand_doc = {
        **cand_doc,
        "global": {"router": {"learning": {"protection": {"scope": "session"}}}},
    }

    class GlobalCand:
        document = global_cand_doc

    w_glob = RecipeSplitWorld(canary_quality=0.92)
    cn_glob = ScopedCanary(
        apply=w_glob.apply_full,
        apply_canary=w_glob.apply_canary,
        restore=w_glob.apply_full,
        records=lambda: w_glob.out,
    )
    res_g, _, detail_g = cn_glob.run(GlobalCand, base, goal())
    assert res_g == VerdictResult.INCONCLUSIVE
    assert "global" in detail_g.lower()
    assert w_glob.apply_calls == []


def test_recipe_canary_passes_explicit_base_document_on_subsequent_rounds():
    v0_doc = {
        "recipes": [
            {
                "name": "rsi",
                "decisions": [{"name": "a", "modelRefs": [{"model": "m0"}]}],
            }
        ]
    }
    v1_doc = {
        "recipes": [
            {
                "name": "rsi",
                "decisions": [{"name": "a", "modelRefs": [{"model": "m1"}]}],
            }
        ]
    }
    v2_doc = {
        "recipes": [
            {
                "name": "rsi",
                "decisions": [{"name": "a", "modelRefs": [{"model": "m2"}]}],
            }
        ]
    }
    v1 = Version(
        id="v1",
        parent_id="v0",
        candidate_id="c1",
        verdict_ids=[],
        config_digest="d1",
        resolved_goal_digest="",
        document=v1_doc,
        traffic_mode="canary",
        traffic_percent=10.0,
    )

    class CandV2:
        document = v2_doc

    w = RecipeSplitWorld(canary_quality=0.92, base_quality=0.90)
    w.apply_full(v0_doc)  # simulates actuator._baseline frozen on v0
    seen_bases: list[dict | None] = []

    def apply_canary(d, pct, *, base_document=None):
        seen_bases.append(base_document)
        w.apply_canary(d, pct, base_document=base_document)

    cn = ScopedCanary(
        apply=w.apply_full,
        apply_canary=apply_canary,
        restore=w.apply_full,
        records=lambda: w.out,
        tick=lambda: w.serve(200),
        min_n=30,
        looks=1,
        timeout_s=100,
        poll_s=1,
        sleep=lambda _s: None,
    )
    res, _, _ = cn.run(CandV2, v1, goal())
    assert res == VerdictResult.PASS
    assert seen_bases == [v1_doc]


@pytest.mark.parametrize(
    ("ctrl_count", "want"),
    [
        (0, VerdictResult.INCONCLUSIVE),
        (19, VerdictResult.INCONCLUSIVE),
        (20, VerdictResult.FAIL),
    ],
)
def test_recipe_canary_requires_concurrent_controls(
    ctrl_count: int, want: VerdictResult
):
    base_doc = {
        "recipes": [
            {
                "name": "rsi",
                "decisions": [{"name": "a", "modelRefs": [{"model": "m0"}]}],
            }
        ]
    }
    cand_doc = {
        "recipes": [
            {
                "name": "rsi",
                "decisions": [{"name": "a", "modelRefs": [{"model": "m1"}]}],
            }
        ]
    }
    base = Version(
        id="v0",
        parent_id=None,
        candidate_id=None,
        verdict_ids=[],
        config_digest="",
        resolved_goal_digest="",
        document=base_doc,
    )

    class Cand:
        document = cand_doc

    def _rec(rec_id: str, recipe: str, cost: float) -> dict:
        return {
            "id": rec_id,
            "recipe": recipe,
            "decision": "a",
            "selected_model": "m",
            "actual_cost": cost,
            "outcomes": [{"target": "model", "target_ref": "m", "verdict": "good_fit"}],
        }

    records = [_rec(f"pre-{i}", "rsi", 4.0) for i in range(25)]
    served = False
    restored: list[dict] = []
    now = [0.0]

    def tick() -> None:
        nonlocal served
        if not served:
            served = True
            records.extend(_rec(f"can-{i}", "rsi~canary", 2.0) for i in range(60))
            records.extend(_rec(f"ctrl-{i}", "rsi", 1.0) for i in range(ctrl_count))

    def sleep(dt: float) -> None:
        now[0] += dt

    cn = ScopedCanary(
        apply=restored.append,
        apply_canary=lambda _d, _pct, *, base_document=None: None,
        restore=restored.append,
        records=lambda: records,
        tick=tick,
        min_n=60,
        looks=1,
        timeout_s=10.0,
        poll_s=6.0,
        sleep=sleep,
        clock=lambda: now[0],
    )
    res, metrics, _ = cn.run(Cand, base, goal())
    assert res == want
    assert restored == [base_doc]
    if ctrl_count == 20:
        assert metrics["control_n"] == pytest.approx(20.0)
        assert metrics["cost_gain"] < 0
