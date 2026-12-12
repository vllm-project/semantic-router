"""Does a better d3 give a better router config? (real d3, fresh worlds)

Arms on unseen worlds (seeds not used for training), same budget:
  S0_strongest   always the strongest model (cost reference)
  X5_bo_evolve   BO then evolution, no d3
  X4_hybrid      d3 judges the items, then BO, then evolution; run once per d3 given
  X8_local       the sklearn judge (previous stand-in)
Reported: cost saving against S0 at the quality floor, SLO met, paired
differences (95% one-sided bounds) between the d3 variants.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from recipe_lab.rsi.evolve.stats import paired_diff_ci
from recipe_lab.rsi.realdata.experiment import SCENARIOS, run_trial


def job_set(datasets, seeds, rounds, budget, d3s: dict[str, dict], judge: str | None):
    jobs = []
    for ds in datasets:
        for sc in SCENARIOS:
            for seed in seeds:
                jobs.append(("S0", (sc, "S0_strongest", seed, rounds, ds, {"budget": budget})))
                jobs.append(("X5_noD3", (sc, "X5_bo_evolve", seed, rounds, ds, {"budget": budget})))
                if judge:
                    jobs.append(("X8_sklearn", (sc, "X8_local", seed, rounds, ds, {"budget": budget, "judge_path": judge})))
                for tag, o in d3s.items():
                    jobs.append((tag, (sc, "X4_hybrid", seed, rounds, ds, {"budget": budget, **o})))
    return jobs


def _run(j):
    import signal

    tag, args = j

    def boom(*_):
        raise TimeoutError("trial exceeded its time limit")

    signal.signal(signal.SIGALRM, boom)
    signal.alarm(1500)
    try:
        r = run_trial(args)
    except Exception as e:  # noqa: BLE001 - one bad trial must not stall the sweep
        return {"tag": tag, "error": f"{type(e).__name__}: {e}", "args": [str(x) for x in args[:5]]}
    finally:
        signal.alarm(0)
    r["tag"] = tag
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["routerbench", "llmrouterbench"])
    ap.add_argument("--seed0", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--budget", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--judge", default="/root/work-ben/rsi/results/judge/judge.json")
    ap.add_argument("--d3", nargs="+", required=True, help="tag=url=cache_dir")
    ap.add_argument("--out", default="downstream.json")
    a = ap.parse_args()
    d3s = {}
    for spec in a.d3:
        tag, url, cache = spec.split("=", 2)
        d3s[tag] = {"d3_url": url, "d3_version": tag, "d3_cache": cache}
    jobs = job_set(a.datasets, range(a.seed0, a.seed0 + a.seeds), a.rounds, a.budget, d3s, a.judge)
    import multiprocessing as mp
    from concurrent.futures import as_completed

    rs = []
    log = Path(a.out).with_suffix(".trials.jsonl")
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex, open(log, "a") as fh:
        futs = [ex.submit(_run, j) for j in jobs]
        for f in as_completed(futs):
            r = f.result()
            fh.write(json.dumps(r, default=str) + "\n")
            fh.flush()
            rs.append(r)
            print(f"{len(rs)}/{len(jobs)}", "ERR " + r["error"] if "error" in r else "", flush=True)
    rs = [r for r in rs if "error" not in r]
    strong = {(r["dataset"], r["scenario"], r["seed"]): r["cost"] for r in rs if r["tag"] == "S0"}
    per: dict[str, dict] = {}
    for r in rs:
        if r["tag"] == "S0":
            continue
        k = (r["dataset"], r["scenario"], r["seed"])
        per.setdefault(r["tag"], {})[k] = ((strong[k] - r["cost"]) / max(strong[k], 1e-12), r["quality"], r["min_quality"])
    out = {"saving": {}, "paired": {}}
    for tag, d in per.items():
        sv = [v[0] for v in d.values()]
        out["saving"][tag] = {"mean_saving": sum(sv) / len(sv), "slo_met": sum(v[1] >= v[2] for v in d.values()) / len(d), "n": len(d)}
    tags = list(per)
    for x in tags:
        for y in tags:
            if x >= y:
                continue
            ks = sorted(set(per[x]) & set(per[y]))
            ci = paired_diff_ci([per[x][k][0] - per[y][k][0] for k in ks], alpha=0.05)
            out["paired"][f"{x}_minus_{y}"] = {"mean": ci.mean, "lo": ci.lo, "hi": ci.hi, "n": ci.n}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
