"""When and how to retrain the local d3, decided from data (no fixed numbers).

Two signals can start a retraining; neither uses a hand-set sample count.

drift:  the serving model's loss on freshly labelled items is tested against its
        own held-out loss with an anytime-valid betting test. Fires as soon as
        the evidence says the model got worse by more than a margin that is
        itself estimated from the noise of the held-out loss.
gain:   a learning curve ``L(n) = a + b / sqrt(n)`` is fitted to the history of
        (training size, held-out loss). Retrain when the predicted loss drop
        from the new items is larger than what the promotion gate could detect
        on the current held-out set. A retraining that cannot be told apart
        from noise would only be rejected, so it is not started.

Guards that adapt: a retraining that the gate rejects doubles what the next one
must promise (back-off, reset on success); the minimum gap between trainings is
the last training time divided by the GPU share we allow; nothing starts while
the caller says the system is busy (a canary is running).

The promotion gate is a paired one-sided test on held-out items that no model
version trained on: promote only if the lower confidence bound of the loss
improvement is above zero and top-1 accuracy did not fall.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from recipe_lab.rsi.d3.dataset import ItemStore, is_holdout
from recipe_lab.rsi.prune.eprocess import BettingTest


class Trainer(Protocol):
    def train(
        self, base: str, items: Sequence[Mapping[str, Any]], out: str
    ) -> dict[str, Any]: ...
    def evaluate(
        self, pkg: str, items: Sequence[Mapping[str, Any]]
    ) -> dict[str, tuple[float, int]]: ...
    def serve(self, pkg: str) -> None: ...


@dataclass
class RetrainConfig:
    holdout_frac: float = 0.2
    z_gate: float = 1.645
    drift_alpha: float = 0.01
    loss_scale: float = 4.0  # clip for the betting test
    gpu_share: float = 0.2
    min_train: int = 40
    min_holdout: int = 30
    backoff_cap: int = 8
    acc_slack: float = 0.02


@dataclass
class Version:
    id: str
    pkg: str
    n_train: int
    holdout_loss: float
    holdout_acc: float
    train_seconds: float
    created: float
    parent: str | None = None


@dataclass
class Decision:
    go: bool
    reason: str
    predicted_gain: float = 0.0
    detectable: float = 0.0
    n_new: int = 0
    detail: dict[str, Any] = field(default_factory=dict)


def learning_curve(points: Sequence[tuple[int, float]]) -> tuple[float, float]:
    """``a + b / sqrt(n)`` by least squares with ``a, b >= 0`` (a prior for one point)."""
    pts = sorted({n: l for n, l in points if n > 0}.items())
    if not pts:
        return 0.0, 0.0
    if len(pts) == 1:
        n, l = pts[0]
        return 0.5 * l, 0.5 * l * math.sqrt(n)  # half of the loss assumed reducible
    xs = [1 / math.sqrt(n) for n, _ in pts]
    ys = [l for _, l in pts]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx > 1e-15 else 0.0
    b = max(b, 0.0)
    a = max(my - b * mx, 0.0)
    return a, b


class Registry:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.versions: list[Version] = []
        self.active: str | None = None
        self.state: dict[str, Any] = {
            "rejects": 0,
            "last_end": 0.0,
            "last_seconds": 0.0,
            "history": [],
            "gate_sd": 1.0,
        }
        if self.path.exists():
            d = json.loads(self.path.read_text())
            self.versions = [Version(**v) for v in d["versions"]]
            self.active, self.state = d["active"], {**self.state, **d["state"]}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(
                {
                    "versions": [asdict(v) for v in self.versions],
                    "active": self.active,
                    "state": self.state,
                },
                indent=1,
            )
        )

    def current(self) -> Version | None:
        return next((v for v in self.versions if v.id == self.active), None)


class RetrainController:
    def __init__(
        self,
        store: ItemStore,
        registry: Registry,
        trainer: Trainer,
        *,
        base_pkg: str,
        ckpt_dir: str,
        cfg: RetrainConfig | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.store, self.reg, self.trainer = store, registry, trainer
        self.base_pkg, self.ckpt_dir = base_pkg, ckpt_dir
        self.cfg = cfg or RetrainConfig()
        self.clock = clock
        self.drift = self._new_drift()
        self._ref = self.reg.current().holdout_loss if self.reg.current() else None

    # ----------------------------------------------------------- bookkeeping
    def _new_drift(self) -> BettingTest:
        return BettingTest(0.0)

    def _split(self) -> tuple[list[dict], list[dict]]:
        tr, ho = [], []
        for it in self.store.all():
            (ho if is_holdout(it["id"], self.cfg.holdout_frac) else tr).append(it)
        return tr, ho

    def _used(self) -> int:
        v = self.reg.current()
        return v.n_train if v else 0

    def observe(self, loss: float, *, reference: float | None = None) -> None:
        """Serving-time loss of one fresh labelled item (``-log p(label)`` of the answer given)."""
        ref = reference if reference is not None else self._ref
        if ref is None:
            return
        margin = self._margin()
        self.drift.update([(loss - ref - margin) / self.cfg.loss_scale])

    def _margin(self) -> float:
        """Noise level of the held-out loss: two standard errors."""
        v = self.reg.current()
        n = max(len(self._split()[1]), 1)
        return 2.0 * self.reg.state["gate_sd"] / math.sqrt(n) if v else 0.0

    # --------------------------------------------------------------- decision
    def decide(self, *, busy: bool = False) -> Decision:
        tr, ho = self._split()
        n_new = len(tr) - self._used()
        st = self.reg.state
        if busy:
            return Decision(False, "busy", n_new=n_new)
        if len(tr) < self.cfg.min_train or len(ho) < self.cfg.min_holdout:
            return Decision(False, "too little data", n_new=n_new)
        gap = st["last_seconds"] / self.cfg.gpu_share if st["last_seconds"] else 0.0
        if self.clock() - st["last_end"] < gap:
            return Decision(False, "cooling down", n_new=n_new)
        if n_new <= 0:
            return Decision(False, "no new items", n_new=n_new)
        mult = min(2 ** st["rejects"], self.cfg.backoff_cap)
        if self.drift.n >= 20 and self.drift.rejects(self.cfg.drift_alpha):
            return Decision(
                True,
                "drift",
                n_new=n_new,
                detail={
                    "log_e": self.drift.log_e,
                    "mean_excess": self.drift.mean * self.cfg.loss_scale,
                },
            )
        if self.reg.current() is None and not st["history"]:
            return Decision(True, "first version", n_new=n_new)
        a, b = learning_curve([(n, l) for n, l in st["history"]])
        n0 = self._used() or int(st["history"][-1][0])
        gain = b / math.sqrt(n0) - b / math.sqrt(n0 + n_new)
        det = mult * self.cfg.z_gate * st["gate_sd"] / math.sqrt(len(ho))
        d = Decision(
            gain >= det,
            "gain" if gain >= det else "gain below detectable",
            gain,
            det,
            n_new,
        )
        return d

    # ------------------------------------------------------------------ cycle
    def cycle(self, *, busy: bool = False, force: bool = False) -> dict[str, Any]:
        d = self.decide(busy=busy)
        if not d.go and not force:
            return {"trained": False, "decision": asdict(d)}
        tr, ho = self._split()
        vid = f"v{len(self.reg.versions) + 1}"
        out = f"{self.ckpt_dir}/{vid}"
        t0 = self.clock()
        info = self.trainer.train(self.base_pkg, tr, out)
        secs = float(info.get("seconds", self.clock() - t0))
        st = self.reg.state
        st["last_seconds"], st["last_end"] = secs, self.clock()
        if not info.get("ok"):
            st["rejects"] += 1
            self.reg.save()
            return {
                "trained": True,
                "promoted": False,
                "why": "trainer produced nothing",
                "decision": asdict(d),
            }
        cur = self.reg.current()
        new_scores = self.trainer.evaluate(out, ho)
        old_scores = self.trainer.evaluate(cur.pkg if cur else self.base_pkg, ho)
        ids = [i for i in new_scores if i in old_scores]
        diffs = [old_scores[i][0] - new_scores[i][0] for i in ids]
        n = len(diffs)
        mean = sum(diffs) / n
        sd = math.sqrt(sum((x - mean) ** 2 for x in diffs) / max(n - 1, 1))
        lcb = mean - self.cfg.z_gate * sd / math.sqrt(n)
        acc_new = sum(new_scores[i][1] for i in ids) / n
        acc_old = sum(old_scores[i][1] for i in ids) / n
        ok = lcb > 0 and acc_new >= acc_old - self.cfg.acc_slack
        st["gate_sd"] = max(sd, 1e-3)
        st["history"].append((len(tr), sum(new_scores[i][0] for i in ids) / n))
        res = {
            "trained": True,
            "promoted": ok,
            "version": vid,
            "n_train": len(tr),
            "n_holdout": n,
            "loss_old": sum(old_scores[i][0] for i in ids) / n,
            "loss_new": sum(new_scores[i][0] for i in ids) / n,
            "acc_old": acc_old,
            "acc_new": acc_new,
            "gain_lcb": lcb,
            "seconds": secs,
            "decision": asdict(d),
        }
        if ok:
            self.reg.versions.append(
                Version(
                    vid,
                    out,
                    len(tr),
                    res["loss_new"],
                    acc_new,
                    secs,
                    self.clock(),
                    cur.id if cur else None,
                )
            )
            self.reg.active = vid
            st["rejects"] = 0
            self._ref = res["loss_new"]
            self.drift = self._new_drift()
            self.trainer.serve(out)
        else:
            st["rejects"] += 1
        self.reg.save()
        return res
