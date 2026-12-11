"""Can a judge trained on replay truth stand in for the hosted d3?

collect   run the hybrid proposer on training worlds, recording every question,
          the hosted answer and the option replay shows to be best
train     fit the local judge on training records
eval      on held-out worlds: label accuracy of hosted vs local, then downstream
          saving of hosted-only, local-only and student arms
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from recipe_lab.rsi.d3.learn import LocalJudge
from recipe_lab.rsi.evolve.stats import paired_diff_ci
from recipe_lab.rsi.realdata.experiment import SCENARIOS, run_trial


def _collect(job):
    return run_trial(job)["seed"]


def collect(a) -> None:
    jobs = []
    for ds in a.datasets:
        for sc in SCENARIOS:
            for seed in range(a.seed0, a.seed0 + a.seeds):
                jobs.append((sc, "X10_collect", seed, a.rounds, ds,
                             {"budget": a.budget, "d3_cache": a.d3_cache, "record_dir": a.dir, "d3_url": a.d3_url, "d3_version": a.d3_version}))
    with ProcessPoolExecutor(a.workers) as ex:
        for i, _ in enumerate(ex.map(_collect, jobs)):
            print("collected", i + 1, "/", len(jobs), file=sys.stderr, flush=True)


def load(pattern: str) -> list[dict]:
    rows = []
    for f in sorted(glob.glob(pattern)):
        rows += [json.loads(l) for l in open(f) if l.strip()]
    return rows


def top_of(ans) -> str:
    if ans.get("type") == "noul":
        return str(float(ans["noul"]) >= 0.5)
    return str(ans["choice"])


def label_accuracy(rows, judge: LocalJudge | None) -> dict:
    acc: dict[str, list[int]] = {}
    for r in rows:
        for name, lab in (r.get("labels") or {}).items():
            meta = r["meta"][name]
            k = meta["kind"]
            h = r["answers"].get(name)
            if h is not None:
                acc.setdefault(f"hosted/{k}", []).append(int(top_of(h) == lab))
            if judge is not None and judge.trained(k):
                p = judge.proba(meta)
                acc.setdefault(f"local/{k}", []).append(int(max(p, key=p.get) == lab))
    return {k: (sum(v) / len(v), len(v)) for k, v in sorted(acc.items())}


def _trial(job):
    r = run_trial(job)
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "train", "eval"])
    ap.add_argument("--dir", default="judge_rec")
    ap.add_argument("--datasets", nargs="+", default=["routerbench", "llmrouterbench"])
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--budget", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--d3-cache", default=None)
    ap.add_argument("--d3-url", default=None)
    ap.add_argument("--d3-version", default="base")
    ap.add_argument("--judge", default="judge.json")
    ap.add_argument("--teacher", type=float, default=0.0)
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--test-seed0", type=int, default=100)
    ap.add_argument("--downstream", action="store_true")
    ap.add_argument("--out", default="judge_eval.json")
    a = ap.parse_args()
    if a.cmd == "collect":
        collect(a)
    elif a.cmd == "train":
        rows = load(f"{a.dir}/*.jsonl")
        j = LocalJudge().fit(rows, l2=a.l2, teacher=a.teacher)
        j.save(a.judge)
        print("trained on", len(rows), "records;", j.n)
        print("train label accuracy", label_accuracy(rows, j))
    else:
        j = LocalJudge.load(a.judge)
        rows = load(f"{a.dir}/*.jsonl")
        out = {"label_accuracy": label_accuracy(rows, j)}
        print("held-out label accuracy", out["label_accuracy"])
        if a.downstream:
            res: dict[str, list[float]] = {}
            base = {"budget": a.budget, "d3_cache": a.d3_cache, "judge_path": a.judge, "tau": a.tau}
            jobs = []
            for ds in a.datasets:
                for sc in SCENARIOS:
                    for seed in range(a.test_seed0, a.test_seed0 + a.seeds):
                        for arm in ("S0_strongest", "X4_hybrid", "X8_local", "X9_student"):
                            jobs.append((sc, arm, seed, a.rounds, ds, base))
            with ProcessPoolExecutor(a.workers) as ex:
                rs = list(ex.map(_trial, jobs))
            strong = {(r["dataset"], r["scenario"], r["seed"]): r["cost"] for r in rs if r["arm"] == "S0_strongest"}
            sc: dict[str, dict] = {}
            for r in rs:
                if r["arm"] == "S0_strongest":
                    continue
                k = (r["dataset"], r["scenario"], r["seed"])
                s = (strong[k] - r["cost"]) / max(strong[k], 1e-12)
                sc.setdefault(r["arm"], {})[k] = (s, r["quality"], r["min_quality"], r.get("student"))
            out["saving"] = {}
            for arm, d in sc.items():
                sv = [v[0] for v in d.values()]
                slo = sum(1 for v in d.values() if v[1] >= v[2]) / len(d)
                out["saving"][arm] = {"mean_saving": sum(sv) / len(sv), "slo_met": slo, "n": len(sv)}
            for arm in ("X8_local", "X9_student"):
                ks = sorted(set(sc[arm]) & set(sc["X4_hybrid"]))
                ci = paired_diff_ci([sc[arm][k][0] - sc["X4_hybrid"][k][0] for k in ks], alpha=0.05)
                out["saving"][f"{arm}_minus_X4"] = {"mean": ci.mean, "lo": ci.lo, "hi": ci.hi, "n": ci.n}
            print(json.dumps(out["saving"], indent=1))
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
