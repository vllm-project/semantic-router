"""Does tuning the improver's own policy help? Train seeds tune, test seeds judge.

Usage: python -m recipe_lab.rsi.realdata.meta_bench --dataset routerbench
"""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor

from recipe_lab.rsi.evolve.stats import paired_diff_ci
from recipe_lab.rsi.meta import ImproverPolicy, MetaTuner
from recipe_lab.rsi.realdata.experiment import run_trial


def _trial(args: tuple) -> float:
    policy, seed, dataset, arm, rounds, opts = args
    r = run_trial(("stationary", arm, seed, rounds, dataset, {**opts, "policy": policy}))
    s = run_trial(("stationary", "S0_strongest", seed, rounds, dataset, opts))
    saving = (s["cost"] - r["cost"]) / max(s["cost"], 1e-12)
    return saving - 10.0 * max(0.0, r["min_quality"] - r["quality"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="routerbench")
    ap.add_argument("--arm", default="X4_hybrid")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--train-seeds", type=int, default=6)
    ap.add_argument("--test-seeds", type=int, default=10)
    ap.add_argument("--proposals", type=int, default=8)
    ap.add_argument("--meta-rounds", type=int, default=2)
    ap.add_argument("--budget", type=int, default=64)
    ap.add_argument("--d3-cache", default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="meta_bench.json")
    a = ap.parse_args()
    opts = {"budget": a.budget, "d3_cache": a.d3_cache}
    ex = ProcessPoolExecutor(a.workers)

    def par(policy, seeds):
        jobs = [(policy.to_dict(), s, a.dataset, a.arm, a.rounds, opts) for s in seeds]
        return list(ex.map(_trial, jobs))

    # tune on train seeds (offset so test seeds are never seen)
    cur = ImproverPolicy()
    history = []
    for m in range(a.meta_rounds):
        tuner = MetaTuner(
            batch=par, seeds=a.train_seeds, proposals=a.proposals,
            rng=random.Random(m),
        )
        res = tuner.tune(cur, round_id=m)
        history.append({"round": m, "adopted": res.adopted, "policy": res.policy.to_dict(), "log": res.log})
        print("META", m, res.adopted, res.policy.to_dict(), flush=True)
        cur = res.policy
    test = [9000 + i for i in range(a.test_seeds)]
    base = par(ImproverPolicy(), test)
    tuned = par(cur, test)
    ci = paired_diff_ci([t - b for t, b in zip(tuned, base)], alpha=0.05)
    out = {
        "policy": cur.to_dict(), "base_mean": sum(base) / len(base), "tuned_mean": sum(tuned) / len(tuned),
        "diff": ci.mean, "lo": ci.lo, "hi": ci.hi, "n": ci.n, "history": history,
        "base": base, "tuned": tuned,
    }
    json.dump(out, open(a.out, "w"), indent=1)
    print("TEST base %.4f tuned %.4f diff %+.4f [%+.4f, %+.4f]" % (out["base_mean"], out["tuned_mean"], ci.mean, ci.lo, ci.hi))


if __name__ == "__main__":
    main()
