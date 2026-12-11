import random

from recipe_lab.rsi.live.canary import ScopedCanary, hybrid, pick_canary_decisions
from recipe_lab.rsi.models import AutonomyMode, ResolvedGoal, VerdictResult, Version


def goal():
    return ResolvedGoal(intent_name="t", profile="cost_saver", autonomy=AutonomyMode.CANARY,
                        constraints={}, objectives={}, inventory_digest="", non_inferior_delta=0.03)


def doc(models):
    return {"recipes": [{"name": "r", "decisions": [
        {"name": d, "modelRefs": [{"model": models.get(d, "strong")}]} for d in ("a", "b", "c", "d")]}]}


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
            m = {x["name"]: x["modelRefs"][0]["model"] for x in self.doc["recipes"][0]["decisions"]}[dec]
            q = self.rng.random() < (self.cheap_q if m == "cheap" else 0.9)
            self.n += 1
            self.out.append({"id": f"r{self.n}", "decision": dec, "selected_model": m,
                             "actual_cost": 1.0 if m == "cheap" else 4.0,
                             "outcomes": [{"target": "model", "target_ref": m,
                                           "verdict": "good_fit" if q else "underpowered"}]})


def run(cheap_quality):
    w = World(cheap_quality)
    w.apply(doc({}))
    w.serve(600)  # history under the incumbent
    base = Version(id="v0", parent_id=None, candidate_id=None, verdict_ids=[], config_digest="",
                   resolved_goal_digest="", document=doc({}))

    class C:
        document = doc({"a": "cheap", "b": "cheap"})

    cn = ScopedCanary(apply=w.apply, records=lambda: w.out, tick=lambda: w.serve(40), min_n=30,
                      timeout_s=100, poll_s=1, sleep=lambda s: None)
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
    assert {d["name"]: d["modelRefs"][0]["model"] for d in h["recipes"][0]["decisions"]} == {
        "a": "cheap", "b": "strong", "c": "strong", "d": "strong"}


def test_unscopable_change_gets_no_canary():
    w = World(0.9)
    w.apply(doc({}))
    base = Version(id="v0", parent_id=None, candidate_id=None, verdict_ids=[], config_digest="",
                   resolved_goal_digest="", document=doc({}))
    changed = doc({})
    changed["recipes"][0]["threshold"] = 0.3

    class C:
        document = changed

    res, _, _ = ScopedCanary(apply=w.apply, records=lambda: w.out).run(C, base, goal())
    assert res == VerdictResult.INCONCLUSIVE
