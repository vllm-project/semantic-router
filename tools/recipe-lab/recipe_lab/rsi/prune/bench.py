"""Benchmark: can a method shrink a bloated configuration without hurting it?

A good per-domain recipe (``domain_document``) is bloated with typed junk whose
effect we know by construction or can measure exactly on a held-out fold:
shadowed duplicate decisions, dead model refs, no-op cascades, unused signals,
unmeasurable plugins; genuinely useful decisions, cascades and multi-model
choices stay in. Every method gets the same bloated document and the same replay
backend and returns the components it would remove. Truth comes from the
frozen fold, which no method sees.

Reported per method: share of components removed, harmful removals (a component
whose removal alone costs more than the tolerance), joint harm (the final
document is worse than the bloated one beyond the tolerance), recall of the
harmless components, and the replay samples spent.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable

from recipe_lab.rsi.models import AutonomyMode, ResolvedGoal
from recipe_lab.rsi.prune import Component, PruneConfig, Pruner, extract, remove, size
from recipe_lab.rsi.prune.components import dead_signals

DELTA = 0.01
COST_TOL = 0.05


def _goal() -> ResolvedGoal:
    return ResolvedGoal(intent_name="bench", profile="cost_saver", autonomy=AutonomyMode.AUTO, constraints={},
                        objectives={}, inventory_digest="", non_inferior_delta=DELTA)


def bloat(doc: dict[str, Any], backend: Any, rng: random.Random) -> tuple[dict[str, Any], dict[str, tuple[int, int]]]:
    out = copy.deepcopy(doc)
    rec = out["recipes"][0]
    decs = rec["decisions"]
    real = [d for d in decs if d.get("rules")]
    models = list(backend.uni.models)
    usage: dict[str, tuple[int, int]] = {}
    for d in rng.sample(real, min(4, len(real))):  # shadowed: never reached
        legacy = copy.deepcopy(d)
        legacy.update(name=d["name"] + "_legacy", priority=5)
        legacy["modelRefs"] = [{"model": rng.choice(models)}]
        decs.append(legacy)
    for d in rng.sample(real, min(4, len(real))):  # dead refs behind the first one
        extra = rng.sample([m for m in models if m != d["modelRefs"][0]["model"]], 2)
        d["modelRefs"] += [{"model": m} for m in extra]
    pri = backend.priors
    for d in rng.sample(real, min(3, len(real))):  # real multi-model choice by prior
        dom = d["rules"]["conditions"][0]["name"]
        tab = sorted(pri[dom].items(), key=lambda kv: kv[1][1])
        pick = [tab[0][0], tab[len(tab) // 2][0], tab[-1][0]]
        d["modelRefs"] = [{"model": m} for m in dict.fromkeys(pick)]
        d["algorithm"] = {"type": "multi_factor", "multi_factor": {"weights": {"quality": 0.7, "cost": 0.3}}}
    rest = [d for d in real if d["algorithm"].get("type") == "static"]
    for k, d in enumerate(rng.sample(rest, min(4, len(rest)))):  # cascades: half no-ops, half real
        dom = d["rules"]["conditions"][0]["name"]
        tab = sorted(pri[dom].items(), key=lambda kv: kv[1][1])
        d["modelRefs"] = [{"model": tab[0][0]}, {"model": tab[-1][0]}]
        d["algorithm"] = {"type": "escalate", "escalate": {"order": "cost", "accept": {"systemone": {"gte": 0.0 if k % 2 == 0 else 0.7}}}}
    sig = rec["signals"]["domains"]
    for i in range(5):  # declared, never used
        sig.append({"name": f"unused_{i}", "labels": [rng.choice(sig)["name"]], "predicate": {"gte": 0.5}})
    for k, d in enumerate(rng.sample(real, min(4, len(real)))):  # plugins replay cannot measure
        d.setdefault("plugins", []).append({"type": "semantic_cache"})
        usage[f"{d['name']}|semantic_cache"] = (0, 1000) if k < 2 else (60, 1000)
    return out, usage


def truth_table(backend: Any, doc: dict[str, Any]) -> dict[str, Any]:
    base = backend.truth(doc)
    rows = {}
    for c in extract(doc):
        if not c.measurable:
            continue
        d = remove(doc, [c])
        if d == doc:
            continue
        t = backend.truth(d)
        dq, dc = t["quality"] - base["quality"], t["cost"] - base["cost"]
        rows[str(c)] = {"dq": dq, "dc": dc, "harmful": dq < -DELTA, "harmless": dq >= -DELTA / 2 and dc <= COST_TOL * base["cost"]}
    return {"base": base, "rows": rows}


# ---- methods --------------------------------------------------------------
def _pairs(backend, doc_a, doc_b, split="dev"):
    a, b = backend.run(doc_a, split), backend.run(doc_b, split)
    return [(x.correct - y.correct, y.cost - x.cost) for x, y in zip(b, a)]  # (dq, cost saved) of b vs a


def m_ours(fdr: bool):
    def run(backend, doc, prot, usage):
        p = Pruner(backend, _goal(), PruneConfig(alpha=0.05, delta=DELTA, cost_tol=COST_TOL, control="fdr" if fdr else "fwer"),
                   protected=prot, usage=lambda c: usage.get(c.key, (0, 0)))
        r = p.run(doc)
        used = {"epochs": r.epochs, "tests": r.tests}
        return r.document, [str(c) for c in r.removed], used
    return run


def m_naive(backend, doc, prot, usage):
    """Remove every component whose removal is not worse on one dev sample."""
    gone = []
    for c in extract(doc):
        if not c.measurable or prot(c):
            continue
        d = remove(doc, [c])
        if d == doc:
            continue
        pr = _pairs(backend, doc, d)
        if sum(p[0] for p in pr) >= 0 and sum(p[1] for p in pr) >= 0:
            gone.append(c)
    return remove(doc, gone), [str(c) for c in gone], {}


def m_fixed_holm(backend, doc, prot, usage):
    """One dev sample, per-component non-inferiority z-test, Holm across components."""
    from statistics import NormalDist

    nd = NormalDist()
    items = []
    for c in extract(doc):
        if not c.measurable or prot(c):
            continue
        d = remove(doc, [c])
        if d == doc:
            continue
        pr = _pairs(backend, doc, d)
        n = len(pr)
        dq = [p[0] for p in pr]
        mu = sum(dq) / n
        se = math.sqrt(max(sum((x - mu) ** 2 for x in dq) / (n - 1), 1e-12) / n)
        p = 1.0 - nd.cdf((mu + DELTA) / se)
        cs = sum(x[1] for x in pr) / n
        items.append((p, c, cs))
    items.sort(key=lambda t: t[0])
    gone = []
    m = len(items)
    for k, (p, c, cs) in enumerate(items):
        if p > 0.05 / (m - k):
            break
        gone.append(c)
    return remove(doc, gone), [str(c) for c in gone], {}


def m_greedy(backend, doc, prot, usage):
    """Backward elimination on a penalised dev objective, no statistics."""
    from recipe_lab.rsi.evolve.objective import make_objective, summarize

    goal = _goal()
    ref = summarize(backend.run(doc, "dev"))
    obj = make_objective(goal, ref)
    cur, score, gone = doc, obj(ref), []
    for c in extract(doc):
        if not c.measurable or prot(c):
            continue
        d = remove(cur, [c])
        if d == cur:
            continue
        s = obj(summarize(backend.run(d, "dev")))
        if s >= score - 1e-12:
            cur, score = d, s
            gone.append(c)
    return cur, [str(c) for c in gone], {}


def m_random(backend, doc, prot, usage, *, frac=0.3, seed=0):
    rng = random.Random(seed)
    cs = [c for c in extract(doc) if c.measurable and not prot(c) and remove(doc, [c]) != doc]
    gone = rng.sample(cs, int(frac * len(cs)))
    return remove(doc, gone), [str(c) for c in gone], {}


METHODS: dict[str, Callable] = {
    "ours_fwer": m_ours(False), "ours_fdr": m_ours(True),
    "naive": m_naive, "fixed_holm": m_fixed_holm, "greedy": m_greedy, "random30": m_random,
}


def trial(args: tuple) -> dict[str, Any]:
    from recipe_lab.rsi.prune import Protection
    from recipe_lab.rsi.realdata.backend import RouterBenchBackend
    from recipe_lab.rsi.realdata.experiment import domain_document, universe

    dataset, seed = args
    uni = universe(seed, dataset)
    backend = RouterBenchBackend(uni, seed=seed, n_calib=1500, n_dev=3000, n_live=2000)
    rng = random.Random(seed)
    doc, usage = bloat(domain_document(backend), backend, rng)
    truth = truth_table(backend, doc)
    prot = Protection()
    meas = {k for k in truth["rows"]}
    out: dict[str, Any] = {"dataset": dataset, "seed": seed, "size": size(doc), "measurable": len(meas),
                           "harmless": sum(v["harmless"] for v in truth["rows"].values()),
                           "harmful": sum(v["harmful"] for v in truth["rows"].values()), "methods": {}}
    for name, fn in METHODS.items():
        new, gone, used = fn(backend, doc, prot, usage)
        t = backend.truth(new)
        b = truth["base"]
        gone_m = [g for g in gone if g in truth["rows"]]
        out["methods"][name] = {
            "removed": len(gone_m), "size_after": size(new),
            "harmful_removed": sum(truth["rows"][g]["harmful"] for g in gone_m),
            "harmless_removed": sum(truth["rows"][g]["harmless"] for g in gone_m),
            "joint_dq": t["quality"] - b["quality"], "joint_dc": t["cost"] - b["cost"],
            "joint_harm": (t["quality"] - b["quality"]) < -DELTA,
            "unused_signals_left": len(dead_signals(new)), **used,
        }
    return out


def summarize_results(rs: list[dict[str, Any]]) -> dict[str, Any]:
    names = list(rs[0]["methods"])
    out = {}
    for n in names:
        ms = [r["methods"][n] for r in rs]
        hl = sum(r["harmless"] for r in rs)
        out[n] = {
            "size_after_mean": sum(m["size_after"] for m in ms) / len(ms),
            "size_before_mean": sum(r["size"] for r in rs) / len(rs),
            "harmful_removed_per_run": sum(m["harmful_removed"] for m in ms) / len(ms),
            "runs_with_harmful_removal": sum(m["harmful_removed"] > 0 for m in ms) / len(ms),
            "joint_harm_rate": sum(m["joint_harm"] for m in ms) / len(ms),
            "joint_dq_mean": sum(m["joint_dq"] for m in ms) / len(ms),
            "joint_dc_mean": sum(m["joint_dc"] for m in ms) / len(ms),
            "recall_harmless": sum(m["harmless_removed"] for m in ms) / max(hl, 1),
            "epochs_mean": sum(m.get("epochs", 0) for m in ms) / len(ms),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["routerbench", "llmrouterbench"])
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="prune_bench.json")
    a = ap.parse_args()
    jobs = [(d, s) for d in a.datasets for s in range(a.seed0, a.seed0 + a.seeds)]
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(trial, j) for j in jobs]
        rs = []
        for f in futs:
            rs.append(f.result())
            print(f"done {rs[-1]['dataset']} {rs[-1]['seed']} ({len(rs)}/{len(jobs)})", flush=True)
    summ = summarize_results(rs)
    Path(a.out).write_text(json.dumps({"summary": summ, "trials": rs}, indent=1))
    hdr = f"{'method':<12}{'size':>12}{'harmful/run':>13}{'runs w/harm':>13}{'joint harm':>12}{'dq':>9}{'dcost':>11}{'recall':>8}{'epochs':>8}"
    print(hdr)
    for n, v in summ.items():
        print(f"{n:<12}{v['size_before_mean']:>6.1f}->{v['size_after_mean']:<5.1f}{v['harmful_removed_per_run']:>13.2f}"
              f"{v['runs_with_harmful_removal']:>13.2f}{v['joint_harm_rate']:>12.2f}{v['joint_dq_mean']:>+9.4f}{v['joint_dc_mean']:>+11.5f}"
              f"{v['recall_harmless']:>8.2f}{v['epochs_mean']:>8.1f}")


if __name__ == "__main__":
    main()
