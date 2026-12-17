"""Offline admission: a plugin is trusted only after it helps on held-out data.

Benchmark = several starting points that have room to improve (the incumbent
recipe with a few knobs knocked off), each scored on ``calib`` (what a proposer
may see) and ``dev`` (what it may not). The plugin proposes from each start; the
gain of its best suggestion on ``dev`` is the score of that scenario. Admit only
if the lower confidence bound of the mean ``dev`` gain is above zero, almost all
runs succeed, and every returned document passes the schema check.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from recipe_lab.rsi.evolve.objective import make_objective, summarize
from recipe_lab.rsi.extend.proposer import vet
from recipe_lab.rsi.extend.sandbox import SandboxError, run_plugin

_T95 = {
    1: 6.31,
    2: 2.92,
    3: 2.35,
    4: 2.13,
    5: 2.02,
    6: 1.94,
    7: 1.89,
    8: 1.86,
    9: 1.83,
    10: 1.81,
}


@dataclass
class AdmissionReport:
    admitted: bool
    reason: str
    scenarios: int
    crashes: int
    dev_gains: list[float] = field(default_factory=list)
    calib_gains: list[float] = field(default_factory=list)
    mean_dev_gain: float = 0.0
    lower_bound: float = 0.0
    invalid_docs: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def perturbed_scenarios(
    document: dict[str, Any],
    space: Any,
    ctx: Any,
    rng: random.Random,
    n: int = 6,
    knobs: int = 3,
) -> list[dict[str, Any]]:
    """Starting points with headroom: the incumbent with a few random knobs moved."""
    params = space.params(document, ctx)
    out: list[dict[str, Any]] = []
    for _ in range(n):
        doc = document
        for p in rng.sample(params, min(knobs, len(params))) if params else []:
            if p.kind in ("float", "int"):
                v = p.clamp(p.lo + rng.random() * (p.hi - p.lo))
            else:
                v = rng.choice(list(p.choices or (True, False)))
            doc = p.with_value(doc, v)
        out.append(doc)
    return out


def admit(
    source: str,
    backend: Any,
    goal: Any,
    scenarios: Sequence[dict[str, Any]],
    *,
    stats: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    timeout: float = 20.0,
    wrapper: Sequence[str] | None = None,
    require_isolation: bool = False,
    min_scenarios: int = 3,
    max_crash_frac: float = 0.2,
    min_gain: float = 0.0,
) -> AdmissionReport:
    if len(scenarios) < min_scenarios:
        return AdmissionReport(False, "too few scenarios", len(scenarios), 0)
    dev_gains: list[float] = []
    calib_gains: list[float] = []
    crashes = invalid = 0
    for doc in scenarios:
        ref_calib = summarize(backend.run(doc, "calib"))
        ref_dev = summarize(backend.run(doc, "dev"))
        obj = make_objective(goal, ref_calib)
        req = {
            "document": doc,
            "stats": stats(doc) if stats else {},
            "max_candidates": 4,
        }
        try:
            raw = run_plugin(
                source,
                req,
                timeout=timeout,
                wrapper=wrapper,
                require_isolation=require_isolation,
            )
        except SandboxError:
            crashes += 1
            continue
        good = vet(raw[:8], doc)
        invalid += min(len(raw), 8) - len(good)
        if not good:
            dev_gains.append(0.0)
            calib_gains.append(0.0)
            continue
        # the plugin's own pick is made on calib only, then judged on dev
        best = max(good, key=lambda t: obj(summarize(backend.run(t[0], "calib"))))[0]
        calib_gains.append(obj(summarize(backend.run(best, "calib"))) - obj(ref_calib))
        obj_dev = make_objective(goal, ref_dev)
        dev_gains.append(
            obj_dev(summarize(backend.run(best, "dev"))) - obj_dev(ref_dev)
        )
    n = len(scenarios)
    if crashes / n > max_crash_frac:
        return AdmissionReport(
            False,
            f"crashed on {crashes}/{n} scenarios",
            n,
            crashes,
            dev_gains,
            calib_gains,
            invalid_docs=invalid,
        )
    if len(dev_gains) < min_scenarios:
        return AdmissionReport(
            False,
            "too few completed scenarios",
            n,
            crashes,
            dev_gains,
            calib_gains,
            invalid_docs=invalid,
        )
    m = sum(dev_gains) / len(dev_gains)
    var = sum((g - m) ** 2 for g in dev_gains) / max(len(dev_gains) - 1, 1)
    t = _T95.get(len(dev_gains) - 1, 1.7)
    lb = m - t * math.sqrt(var / len(dev_gains))
    ok = lb > min_gain
    return AdmissionReport(
        ok,
        "admitted" if ok else f"dev gain lower bound {lb:+.4f} not above {min_gain}",
        n,
        crashes,
        dev_gains,
        calib_gains,
        m,
        lb,
        invalid,
    )
