"""A real canary scoped by traffic class, using only what the router supports.

The router has no percentage traffic split, but it does route per decision, and
the decision a request lands on follows its domain. So a canary means: serve the
candidate's decisions for a few low-traffic domains, keep the incumbent for the
rest, wait for real outcomes on the canary traffic, and compare against the same
domains before the change and against the untouched domains over the same
period. Non-inferior on quality and no worse on cost promotes; anything else
restores the incumbent.
"""

from __future__ import annotations

import copy
import math
import signal
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from recipe_lab.rsi.evaluator_stat import StatisticalReplayEvaluator
from recipe_lab.rsi.models import (
    Candidate,
    ResolvedGoal,
    Verdict,
    VerdictResult,
    Version,
)

_RIGHT = {"good_fit", "overprovisioned"}
_WRONG = {"underpowered", "failed"}
Z = 1.645  # one-sided 95%
Z_SEQ = {
    1: 1.645,
    2: 1.95,
    3: 2.13,
    4: 2.24,
}  # one-sided, alpha split across planned looks


def served_quality(rec: dict[str, Any]) -> float | None:
    served = rec.get("selected_model")
    for o in rec.get("outcomes") or []:
        if not isinstance(o, dict) or o.get("target") != "model":
            continue
        if o.get("target_ref", served) != served:
            continue
        v = o.get("verdict")
        if v in _RIGHT:
            return 1.0
        if v in _WRONG:
            return 0.0
    return None


def _decision(rec: dict[str, Any]) -> str:
    return str(rec.get("decision") or "default")


@dataclass
class Arm:
    q: list[float]
    cost: list[float]

    @classmethod
    def of(cls, recs: Iterable[dict[str, Any]]) -> Arm:
        q, c = [], []
        for r in recs:
            y = served_quality(r)
            if y is not None and r.get("actual_cost") is not None:
                q.append(y)
                c.append(float(r["actual_cost"]))
        return cls(q, c)

    @property
    def n(self) -> int:
        return len(self.q)

    def mean(self, xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    def var(self, xs: list[float]) -> float:
        if len(xs) < 2:
            return 0.25 if xs is self.q else 0.0
        m = self.mean(xs)
        return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def pick_canary_decisions(
    records: list[dict[str, Any]],
    decisions: list[str],
    share: float,
    total: int | None = None,
) -> list[str]:
    """Smallest-traffic decisions first, until their combined share reaches ``share``."""
    count = dict.fromkeys(decisions, 0)
    for r in records:
        d = _decision(r)
        if d in count:
            count[d] += 1
    obs_total = sum(count.values()) or 1
    chosen, acc = [], 0.0
    for d, n in sorted(count.items(), key=lambda kv: kv[1]):
        if n == 0:
            continue
        if chosen and acc + n / obs_total > share:
            break
        chosen.append(d)
        acc += n / obs_total
    # never canary every decision: nothing would be left as control
    return chosen if len(chosen) < (total or len(decisions)) else chosen[:-1]


def _refs(rules: Any) -> list[dict[str, Any]]:
    """Every ``{type, name}`` signal reference inside a decision's rule tree."""
    if not isinstance(rules, dict):
        return []
    out = [rules] if rules.get("type") and rules.get("name") else []
    for c in rules.get("conditions") or []:
        out.extend(_refs(c))
    return out


def _group(signals: dict[str, Any], ref: dict[str, Any]) -> str | None:
    t, n = str(ref["type"]), ref["name"]
    for g in (t + "s", t, t.rstrip("s")):
        if any(
            isinstance(x, dict) and x.get("name") == n for x in signals.get(g) or []
        ):
            return g
    return None


def _signal(signals: dict[str, Any], group: str, name: str) -> dict[str, Any] | None:
    return next(
        (
            x
            for x in signals.get(group) or []
            if isinstance(x, dict) and x.get("name") == name
        ),
        None,
    )


CANARY_SUFFIX = "~canary"


def changed_decisions(base: dict[str, Any], cand: dict[str, Any]) -> set[str]:
    """Decisions whose behaviour differs: added/removed, edited, or reading an edited signal."""
    rb, rc = base["recipes"][0], cand["recipes"][0]
    bdec = {d.get("name"): d for d in rb.get("decisions", []) if d.get("name")}
    cdec = {d.get("name"): d for d in rc.get("decisions", []) if d.get("name")}
    out: set[str] = set(bdec) ^ set(cdec)
    for name, d in cdec.items():
        if name in out:
            continue
        if bdec.get(name) != d:
            out.add(name)
            continue
        for ref in _refs(d.get("rules")):
            g = _group(rc.get("signals") or {}, ref)
            if g and _signal(rc["signals"], g, ref["name"]) != _signal(
                rb.get("signals") or {}, g, ref["name"]
            ):
                out.add(name)
                break
    return out


def hybrid(
    base: dict[str, Any], cand: dict[str, Any], names: list[str]
) -> dict[str, Any]:
    """The incumbent with the candidate's behaviour for the decisions in ``names``.

    A signal the candidate edited is shared with other decisions, so the canary
    decisions get their own renamed copy of it and the rest keep the original.
    """
    out = copy.deepcopy(base)
    rb, rc = out["recipes"][0], cand["recipes"][0]
    sig_b, sig_c = rb.setdefault("signals", {}), rc.get("signals") or {}
    take = {d["name"]: d for d in rc.get("decisions", []) if d.get("name") in names}
    decisions = []
    for d in rb.get("decisions", []):
        new_dec = copy.deepcopy(take.get(d.get("name"), d))
        if d.get("name") in take:
            for ref in _refs(new_dec.get("rules")):
                g = _group(sig_c, ref)
                if not g or _signal(sig_c, g, ref["name"]) == _signal(
                    sig_b, g, ref["name"]
                ):
                    continue
                new = copy.deepcopy(_signal(sig_c, g, ref["name"]))
                new["name"] = ref["name"] + CANARY_SUFFIX
                if _signal(sig_b, g, new["name"]) is None:
                    sig_b.setdefault(g, []).append(new)
                ref["name"] = new["name"]
        decisions.append(new_dec)
    rb["decisions"] = decisions
    return out


def scopable(base: dict[str, Any], cand: dict[str, Any]) -> bool:
    """Only decisions and signals can be scoped; anything else touches all traffic."""
    strip = lambda d: {
        k: v
        for k, v in d["recipes"][0].items()
        if k not in ("decisions", "signals", "name")
    }
    top = lambda d: {k: v for k, v in d.items() if k != "recipes"}
    return strip(base) == strip(cand) and top(base) == top(cand)


class ScopedCanary:
    def __init__(
        self,
        *,
        apply: Callable[[dict[str, Any]], Any] | None = None,
        apply_canary: Callable[..., Any] | None = None,
        restore: Callable[[dict[str, Any]], Any] | None = None,
        base_recipe: str = "rsi",
        canary_recipe: str = "rsi~canary",
        records: Callable[[], list[dict[str, Any]]],
        tick: Callable[[], None] = lambda: None,
        min_n: int = 60,
        looks: int = 3,
        timeout_s: float = 1800.0,
        poll_s: float = 15.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.apply = apply
        self.apply_canary = apply_canary
        self.restore = restore
        self.base_recipe = base_recipe
        self.canary_recipe = canary_recipe
        self.records, self.tick = records, tick
        self.min_n, self.timeout_s, self.poll_s, self.looks = (
            min_n,
            timeout_s,
            poll_s,
            max(1, looks),
        )
        self.z = Z_SEQ.get(self.looks, 2.24)
        self.sleep, self.clock = sleep, clock

    def run(
        self, candidate: Candidate, baseline: Version, goal: ResolvedGoal
    ) -> tuple[VerdictResult, dict[str, float], str]:
        base_doc, cand_doc = baseline.document, candidate.document
        if self.apply_canary is not None:
            return self._run_recipe_split(base_doc, cand_doc, goal)
        if not scopable(base_doc, cand_doc):
            return (
                VerdictResult.INCONCLUSIVE,
                {},
                "change touches settings shared by all traffic; no safe canary",
            )
        names = [
            d["name"]
            for d in base_doc["recipes"][0].get("decisions", [])
            if d.get("name")
        ]
        cnames = {
            d["name"]
            for d in cand_doc["recipes"][0].get("decisions", [])
            if d.get("name")
        }
        raw_changed = changed_decisions(base_doc, cand_doc)
        if not raw_changed:
            return VerdictResult.PASS, {}, "no decision changed; nothing to canary"
        changed = raw_changed & set(names) & cnames
        if not changed or raw_changed - (set(names) & cnames):
            return (
                VerdictResult.INCONCLUSIVE,
                {},
                "decision topology changed; cannot scope per-decision canary",
            )
        before = self.records()
        pool = pick_canary_decisions(
            before,
            [n for n in names if n in changed],
            goal.canary_traffic_percent / 100.0,
            total=len(names),
        )
        if not pool:
            return VerdictResult.INCONCLUSIVE, {}, "no traffic on the changed decisions"
        control_names = [n for n in names if n not in pool]
        seen = {str(r.get("id")) for r in before}
        prev_sigterm = None
        installed_sigterm = False
        if threading.current_thread() is threading.main_thread():

            def _on_sigterm(_signum: int, _frame: Any) -> None:
                raise SystemExit("canary interrupted by SIGTERM")

            prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, _on_sigterm)
            installed_sigterm = True
        t0, new = self.clock(), []
        verdict: tuple[VerdictResult, dict[str, float], str] | None = None
        try:
            self.apply(hybrid(base_doc, cand_doc, pool))
            for look in range(1, self.looks + 1):
                target = self.min_n * look
                while True:
                    self.tick()
                    new = [r for r in self.records() if str(r.get("id")) not in seen]
                    if Arm.of(r for r in new if _decision(r) in pool).n >= target:
                        break
                    if self.clock() - t0 > self.timeout_s:
                        if verdict is not None:
                            return verdict
                        return (
                            VerdictResult.INCONCLUSIVE,
                            {},
                            "canary soak timed out before enough outcomes",
                        )
                    self.sleep(self.poll_s)
                verdict = self._judge(before, new, pool, control_names, goal)
                if verdict[0] != VerdictResult.INCONCLUSIVE:
                    break  # decisive either way: stop early (a harmful change should not soak longer)
        finally:
            try:
                self.apply(base_doc)
            finally:
                if installed_sigterm:
                    signal.signal(signal.SIGTERM, prev_sigterm)
        return verdict  # type: ignore[return-value]

    def _run_recipe_split(
        self,
        base_doc: dict[str, Any],
        cand_doc: dict[str, Any],
        goal: ResolvedGoal,
    ) -> tuple[VerdictResult, dict[str, float], str]:
        if base_doc == cand_doc:
            return VerdictResult.PASS, {}, "no config change; nothing to canary"
        top = lambda d: {k: v for k, v in d.items() if k != "recipes"}
        if top(base_doc) != top(cand_doc):
            return (
                VerdictResult.INCONCLUSIVE,
                {},
                "global config diff cannot be isolated per recipe",
            )
        pct = max(1.0, min(99.0, float(goal.canary_traffic_percent)))
        before = self.records()
        seen = {str(r.get("id")) for r in before}
        restore_fn = self.restore or self.apply
        prev_sigterm = None
        installed_sigterm = False
        if threading.current_thread() is threading.main_thread():

            def _on_sigterm(_signum: int, _frame: Any) -> None:
                raise SystemExit("canary interrupted by SIGTERM")

            prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, _on_sigterm)
            installed_sigterm = True
        t0, new = self.clock(), []
        verdict: tuple[VerdictResult, dict[str, float], str] | None = None
        try:
            assert self.apply_canary is not None
            self.apply_canary(cand_doc, pct, base_document=base_doc)
            for look in range(1, self.looks + 1):
                target = self.min_n * look
                while True:
                    self.tick()
                    new = [r for r in self.records() if str(r.get("id")) not in seen]
                    if (
                        Arm.of(
                            r for r in new if r.get("recipe") == self.canary_recipe
                        ).n
                        >= target
                    ):
                        break
                    if self.clock() - t0 > self.timeout_s:
                        if verdict is not None:
                            return verdict
                        return (
                            VerdictResult.INCONCLUSIVE,
                            {},
                            "canary soak timed out before enough outcomes",
                        )
                    self.sleep(self.poll_s)
                verdict = self._judge_recipe_split(before, new, goal)
                if verdict[0] != VerdictResult.INCONCLUSIVE:
                    break
        finally:
            try:
                if restore_fn is not None:
                    restore_fn(base_doc)
            finally:
                if installed_sigterm:
                    signal.signal(signal.SIGTERM, prev_sigterm)
        return verdict  # type: ignore[return-value]

    def _judge_recipe_split(
        self,
        before: list[dict[str, Any]],
        new: list[dict[str, Any]],
        goal: ResolvedGoal,
    ) -> tuple[VerdictResult, dict[str, float], str]:
        can = Arm.of(r for r in new if r.get("recipe") == self.canary_recipe)
        ctrl = Arm.of(r for r in new if r.get("recipe") == self.base_recipe)
        pre = Arm.of(
            r for r in before if r.get("recipe") in (None, "", self.base_recipe)
        )
        if ctrl.n >= 20:
            ref = ctrl
        elif pre.n >= 20:
            ref = pre
        else:
            return (
                VerdictResult.INCONCLUSIVE,
                {},
                f"only {ctrl.n} concurrent and {pre.n} prior control outcomes",
            )
        dq = can.mean(can.q) - ref.mean(ref.q)
        var = can.var(can.q) / can.n + ref.var(ref.q) / ref.n
        lo = dq - self.z * math.sqrt(var)
        dc = ref.mean(ref.cost) - can.mean(can.cost)
        metrics = {
            "canary_n": float(can.n),
            "control_n": float(ref.n),
            "dq": dq,
            "dq_lo": lo,
            "cost_gain": dc,
            "base_quality": ref.mean(ref.q),
            "base_cost": ref.mean(ref.cost),
            "quality": can.mean(can.q),
            "cost": can.mean(can.cost),
        }
        detail = (
            f"recipe-canary {self.canary_recipe} n={can.n} ctrl_n={ref.n} "
            f"dq={dq:+.4f} lo={lo:+.4f} cost_gain={dc:+.6f}"
        )
        if lo <= -goal.non_inferior_delta:
            return (
                (
                    VerdictResult.FAIL
                    if dq + self.z * math.sqrt(var) < -goal.non_inferior_delta
                    else VerdictResult.INCONCLUSIVE
                ),
                metrics,
                detail,
            )
        from recipe_lab.rsi.evolve.objective import in_recovery

        recovering = in_recovery(goal, float(metrics.get("base_quality") or 0.0))
        if (
            dc < 0
            and goal.profile not in {"quality_first", "agent_stable"}
            and not recovering
        ):
            return VerdictResult.FAIL, metrics, detail + " costlier"
        return VerdictResult.PASS, metrics, detail

    def _judge(
        self, before, new, pool, control, goal
    ) -> tuple[VerdictResult, dict[str, float], str]:
        pre = Arm.of(r for r in before if _decision(r) in pool)
        can = Arm.of(r for r in new if _decision(r) in pool)
        cpre = Arm.of(r for r in before if _decision(r) in control)
        cnew = Arm.of(r for r in new if _decision(r) in control)
        if pre.n < 20:
            return (
                VerdictResult.INCONCLUSIVE,
                {},
                f"only {pre.n} prior outcomes in canary domains",
            )
        dq = can.mean(can.q) - pre.mean(pre.q)
        var = can.var(can.q) / can.n + pre.var(pre.q) / pre.n
        drift = 0.0
        if (
            cpre.n >= 20 and cnew.n >= 20
        ):  # difference in differences removes drift in the world
            drift = cnew.mean(cnew.q) - cpre.mean(cpre.q)
            var += cnew.var(cnew.q) / cnew.n + cpre.var(cpre.q) / cpre.n
        adj = dq - drift
        lo = adj - self.z * math.sqrt(var)
        dc = pre.mean(pre.cost) - can.mean(can.cost)  # positive = cheaper
        metrics = {
            "canary_n": float(can.n),
            "dq": adj,
            "dq_lo": lo,
            "cost_gain": dc,
            "base_quality": pre.mean(pre.q),
            "base_cost": pre.mean(pre.cost),
            "quality": can.mean(can.q),
            "cost": can.mean(can.cost),
        }
        detail = (
            f"canary {pool} n={can.n} dq={adj:+.4f} lo={lo:+.4f} cost_gain={dc:+.6f}"
        )
        if lo <= -goal.non_inferior_delta:
            return (
                (
                    VerdictResult.FAIL
                    if adj + self.z * math.sqrt(var) < -goal.non_inferior_delta
                    else VerdictResult.INCONCLUSIVE
                ),
                metrics,
                detail,
            )
        # Below an absolute quality SLO, paying more to restore quality is allowed.
        from recipe_lab.rsi.evolve.objective import in_recovery

        recovering = in_recovery(goal, float(metrics.get("base_quality") or 0.0))
        if (
            dc < 0
            and goal.profile not in {"quality_first", "agent_stable"}
            and not recovering
        ):
            return VerdictResult.FAIL, metrics, detail + " costlier"
        return VerdictResult.PASS, metrics, detail


class LiveCanaryEvaluator:
    """Statistical replay tiers first; the ``canary`` tier is a real scoped canary."""

    def __init__(self, inner: StatisticalReplayEvaluator, canary: ScopedCanary) -> None:
        self.inner, self.canary = inner, canary

    def baseline_metrics(
        self, version: Version, goal: ResolvedGoal
    ) -> dict[str, float]:
        return self.inner.baseline_metrics(version, goal)

    def evaluate(
        self, candidate: Candidate, tiers, baseline: Version, goal: ResolvedGoal
    ) -> list[Verdict]:
        offline = [t for t in tiers if t not in ("canary", "live")]
        out = self.inner.evaluate(candidate, offline, baseline, goal)
        wants = "canary" in tiers
        if wants and all(v.result == VerdictResult.PASS for v in out):
            res, metrics, detail = self.canary.run(candidate, baseline, goal)
            out.append(
                self.inner._verdict(candidate, "canary", baseline, res, metrics, detail)
            )
        return out
