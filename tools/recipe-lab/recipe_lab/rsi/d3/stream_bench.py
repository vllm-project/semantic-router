"""Does deciding when to retrain from data beat the simple schedules?

Labelled items arrive in batches (first one dataset, then another: a shift).
Three policies run on the same stream with the real d3 and real training:

dynamic   RetrainController decides (drift test + detectable-gain rule + back-off)
always    retrain after every batch (gate still decides promotion)
once      train after the first batch only

After every batch the serving package is scored on fixed held-out items of both
datasets that no policy ever trains on.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path

from recipe_lab.rsi.d3.dataset import ItemStore
from recipe_lab.rsi.d3.docker_d3 import DockerD3
from recipe_lab.rsi.d3.retrain import Registry, RetrainConfig, RetrainController

ROOT = Path("/mnt/scratch/ben")


class NoServe(DockerD3):
    def serve(self, pkg: str) -> None:  # the stream bench scores packages itself
        return


def ds_of(it: dict) -> str:
    return "llmrouterbench" if it["group"].startswith("llmrouterbench") else "routerbench"


def load_pool(seed: int, batch: int, nb_a: int, nb_b: int, n_test: int):
    items = [json.loads(l) for l in open(ROOT / "d3data/items.jsonl")] + [json.loads(l) for l in open(ROOT / "d3data/test_items.jsonl")]
    rng = random.Random(seed)
    by = {"routerbench": [], "llmrouterbench": []}
    for it in items:
        by[ds_of(it)].append(it)
    for v in by.values():
        rng.shuffle(v)
    test = by["routerbench"][:n_test] + by["llmrouterbench"][:n_test]
    a, b = by["routerbench"][n_test:], by["llmrouterbench"][n_test:]
    batches = [a[i * batch:(i + 1) * batch] for i in range(nb_a)] + [b[i * batch:(i + 1) * batch] for i in range(nb_b)]
    return batches, test


def score(d: DockerD3, pkg: str, test: list[dict]) -> dict:
    s = d.evaluate(pkg, test)
    out = {}
    for name in ("routerbench", "llmrouterbench"):
        ids = [i["id"] for i in test if ds_of(i) == name]
        out[name] = {"loss": sum(s[i][0] for i in ids) / len(ids), "acc": sum(s[i][1] for i in ids) / len(ids)}
    return out


def run_arm(arm: str, batches, test, out_dir: Path, epochs: int) -> dict:
    d = NoServe(pause_server=False)
    base = str(ROOT / "d3-flash")
    shutil.rmtree(out_dir, ignore_errors=True)
    store = ItemStore(out_dir / "items.jsonl")
    reg = Registry(out_dir / "registry.json")
    orig_train = d.train
    d.train = lambda b, items, out: orig_train(b, items, out, epochs=epochs)  # type: ignore[method-assign]
    ctl = RetrainController(store, reg, d, base_pkg=base, ckpt_dir=str(out_dir / "ck"), cfg=RetrainConfig(gpu_share=1.0))
    timeline = []
    t0 = time.time()
    for k, b in enumerate(batches):
        serving = reg.current().pkg if reg.current() else base
        fresh = d.evaluate(serving, b) if reg.current() else {}
        for i in b:
            if i["id"] in fresh:
                ctl.observe(fresh[i["id"]][0])
        store.add(b)
        if arm == "dynamic":
            res = ctl.cycle()
        elif arm == "always":
            res = ctl.cycle(force=True)
        else:
            res = ctl.cycle(force=True) if k == 0 else {"trained": False, "decision": {"reason": "once"}}
        serving = reg.current().pkg if reg.current() else base
        sc = score(d, serving, test)
        timeline.append({"batch": k, "dataset": ds_of(b[0]), "active": reg.active, "result": {x: res.get(x) for x in ("trained", "promoted", "n_train", "loss_old", "loss_new", "gain_lcb", "seconds")},
                         "reason": res["decision"]["reason"], "score": sc, "elapsed": time.time() - t0})
        print(arm, json.dumps(timeline[-1]), flush=True)
    for v in out_dir.glob("ck/*"):
        if v.name != reg.active:
            shutil.rmtree(v, ignore_errors=True)
    return {"arm": arm, "timeline": timeline, "trainings": sum(1 for t in timeline if t["result"]["trained"]),
            "promotions": sum(1 for t in timeline if t["result"]["promoted"]), "train_seconds": sum((t["result"]["seconds"] or 0) for t in timeline)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["dynamic", "always", "once"])
    ap.add_argument("--batch", type=int, default=300)
    ap.add_argument("--nb-a", type=int, default=3)
    ap.add_argument("--nb-b", type=int, default=3)
    ap.add_argument("--test", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "d3data/stream"))
    a = ap.parse_args()
    batches, test = load_pool(a.seed, a.batch, a.nb_a, a.nb_b, a.test)
    results = []
    for arm in a.arms:
        results.append(run_arm(arm, batches, test, Path(a.out) / arm, a.epochs))
        Path(a.out, "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
