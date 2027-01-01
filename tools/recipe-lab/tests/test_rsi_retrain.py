from __future__ import annotations

import math
import random
import zlib
from pathlib import Path

from recipe_lab.rsi.d3.dataset import ItemStore
from recipe_lab.rsi.d3.local import to_package_question
from recipe_lab.rsi.d3.retrain import (
    Registry,
    RetrainConfig,
    RetrainController,
    learning_curve,
)


class FakeTrainer:
    """Loss of a package is a fixed function of the training size it saw."""

    def __init__(self, noise=0.2, seed=0):
        self.sizes = {"base": 0}
        self.rng = random.Random(seed)
        self.noise = noise
        self.served = None
        self.trained = 0

    def loss(self, n):
        return 0.4 + 2.0 / math.sqrt(n + 4)

    def train(self, base, items, out):
        self.trained += 1
        self.sizes[out] = len(items)
        return {"ok": True, "seconds": 100.0}

    def evaluate(self, pkg, items):
        n = self.sizes.get(pkg, 0)
        # By name: the path holds pytest's run number, which would reseed every run.
        r = random.Random(zlib.crc32(Path(pkg).name.encode()))
        out = {}
        for i in items:
            l = max(0.0, self.loss(n) + r.gauss(0, self.noise))
            out[i["id"]] = (l, int(r.random() < math.exp(-l)))
        return out

    def serve(self, pkg):
        self.served = pkg


def make(tmp_path, n=0, **cfg):
    store = ItemStore(tmp_path / "items.jsonl")
    reg = Registry(tmp_path / "reg.json")
    t = FakeTrainer()
    clock = {"t": 0.0}
    c = RetrainController(
        store,
        reg,
        t,
        base_pkg="base",
        ckpt_dir=str(tmp_path / "ck"),
        cfg=RetrainConfig(**cfg),
        clock=lambda: clock["t"],
    )
    return store, reg, t, c, clock


def add(store, k, start=0):
    store.add(
        [
            {"id": f"i{start + j}", "state": "s", "question": {}, "label": "a"}
            for j in range(k)
        ]
    )


def test_to_package_question():
    q = {
        "type": "choice",
        "instructions": "x",
        "choices": [{"key": "a", "description": "A"}, {"key": "b", "description": "B"}],
    }
    assert to_package_question(q) == {
        "type": "choice",
        "instructions": "x",
        "criteria": {"a": "A", "b": "B"},
    }
    n = {"type": "noul", "instructions": "x"}
    assert to_package_question(n) == n


def test_learning_curve_recovers_parameters():
    pts = [(n, 0.4 + 2.0 / math.sqrt(n)) for n in (50, 200, 800)]
    a, b = learning_curve(pts)
    assert abs(a - 0.4) < 0.02 and abs(b - 2.0) < 0.1


def test_no_data_no_training(tmp_path):
    store, reg, t, c, _ = make(tmp_path)
    add(store, 10)
    d = c.decide()
    assert not d.go and d.reason == "too little data"


def test_first_version_then_promote(tmp_path):
    store, reg, t, c, clock = make(tmp_path)
    add(store, 400)
    assert c.decide().reason == "first version"
    r = c.cycle()
    assert r["trained"] and r["promoted"], r
    assert reg.active == "v1" and t.served.endswith("v1")
    assert r["loss_new"] < r["loss_old"]


def test_busy_blocks(tmp_path):
    store, reg, t, c, _ = make(tmp_path)
    add(store, 400)
    assert c.decide(busy=True).reason == "busy"
    assert not c.cycle(busy=True)["trained"]


def test_gain_trigger_scales_with_data(tmp_path):
    store, reg, t, c, clock = make(tmp_path)
    add(store, 400)
    c.cycle()
    clock["t"] += 10_000
    add(store, 5, start=1000)
    small = c.decide()
    assert not small.go, small
    add(store, 3000, start=2000)
    big = c.decide()
    assert big.go and big.reason == "gain", big
    assert big.predicted_gain > small.predicted_gain


def test_cooldown_follows_training_time(tmp_path):
    store, reg, t, c, clock = make(tmp_path, gpu_share=0.2)
    add(store, 400)
    c.cycle()  # 100 s of training, share 0.2 -> wait 500 s
    add(store, 4000, start=1000)
    assert c.decide().reason == "cooling down"
    clock["t"] += 600
    assert c.decide().go


def test_drift_fires_on_degradation_and_not_on_stable(tmp_path):
    store, reg, t, c, clock = make(tmp_path)
    add(store, 400)
    c.cycle()
    clock["t"] += 10_000
    add(store, 2, start=5000)
    ref = reg.current().holdout_loss
    rng = random.Random(1)
    for _ in range(300):  # same distribution as the held-out loss
        c.observe(max(0.0, ref + rng.gauss(0, 0.3)))
    assert not (c.drift.n >= 20 and c.drift.rejects(c.cfg.drift_alpha))
    for _ in range(100):  # the world moved: the model is much worse
        c.observe(ref + 1.5 + rng.gauss(0, 0.3))
    d = c.decide()
    assert d.go and d.reason == "drift", d


def test_rejection_backs_off(tmp_path):
    store, reg, t, c, clock = make(tmp_path)
    add(store, 400)
    c.cycle()
    # Both versions must have identical losses. Package-specific noise would
    # give one a random advantage that depends on the temporary directory.
    t.noise = 0.0
    t.loss = lambda n: 1.0
    clock["t"] += 10_000
    add(store, 2000, start=1000)
    r = c.cycle(force=True)
    assert r["gain_lcb"] == 0.0
    assert r["trained"] and not r["promoted"]
    assert reg.state["rejects"] == 1 and reg.active == "v1"
    clock["t"] += 10_000
    add(store, 1, start=9000)
    assert c.decide().detectable > 0


def _rec(k, label="a"):
    q = {
        "type": "choice",
        "instructions": f"q{k}",
        "choices": [{"key": "a", "description": "A"}, {"key": "b", "description": "B"}],
    }
    meta = {"kind": "pick", "dom": "x"}
    return {
        "state": f"s{k}",
        "questions": {"pick": q},
        "meta": {"pick": meta},
        "answers": {
            "pick": {
                "type": "choice",
                "choice": "b",
                "probabilities": {"a": 0.2, "b": 0.8},
            }
        },
        "labels": {"pick": label},
    }


def test_lifecycle_intake_and_retrain(tmp_path):
    from recipe_lab.rsi.d3.lifecycle import D3Lifecycle

    store, reg, t, c, clock = make(tmp_path)

    class P:
        recorder: list = []

    class Cl:
        v = None

        def set_version(self, v):
            self.v = v

    p, cl = P(), Cl()
    life = D3Lifecycle(c, store, p, cl, background=False)
    p.recorder = [_rec(k) for k in range(300)]
    life()
    assert len(store) == 300
    assert reg.active == "v1" and cl.v == "v1" and t.served.endswith("v1")
    p.recorder += [_rec(k) for k in range(300, 303)]
    life()
    assert (
        len(store) == 303 and reg.active == "v1"
    )  # three items: nothing worth training
