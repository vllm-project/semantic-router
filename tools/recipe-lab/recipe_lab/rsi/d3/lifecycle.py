"""Keeps the local d3 learning while the router runs.

Every round, the labelled questions the item proposer recorded (the option that
replay showed best) become training items, and the serving model's loss on them
feeds the drift test. When the controller says go, training runs in a background
thread (single flight); a promoted version is served and the client's cache key
moves with it. Nothing here blocks a round.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from typing import Any

from recipe_lab.rsi.d3.dataset import ItemStore, items_from_records
from recipe_lab.rsi.d3.retrain import RetrainController


def _loss_of(rec: dict[str, Any], item: dict[str, Any]) -> float | None:
    a = (rec.get("answers") or {}).get(item["name"])
    if not a:
        return None
    if a.get("type") == "noul":
        p = float(a["noul"]) if item["label"] == "true" else 1.0 - float(a["noul"])
    else:
        p = float((a.get("probabilities") or {}).get(item["label"], 0.0))
    return -math.log(max(p, 1e-6))


class D3Lifecycle:
    def __init__(
        self,
        controller: RetrainController,
        store: ItemStore,
        proposer: Any,
        client: Any,
        *,
        busy: Callable[[], bool] = lambda: False,
        background: bool = True,
    ) -> None:
        self.ctl, self.store, self.proposer, self.client = (
            controller,
            store,
            proposer,
            client,
        )
        self.busy, self.background = busy, background
        self._cursor = 0
        self._thread: threading.Thread | None = None
        self.log: list[dict[str, Any]] = []
        self.lock = threading.Lock()

    # ------------------------------------------------------------- intake
    def intake(self) -> int:
        rec = getattr(self.proposer, "recorder", None) or []
        fresh, self._cursor = rec[self._cursor :], len(rec)
        n = 0
        for r in fresh:
            for it in items_from_records([r]):
                loss = _loss_of(r, it)
                if loss is not None:
                    self.ctl.observe(loss)
                n += self.store.add([it])
        return n

    # --------------------------------------------------------------- hook
    def __call__(
        self, candidates: Any = None, verdicts: Any = None, picked: Any = None
    ) -> None:
        self.intake()
        self.step()

    def step(self) -> dict[str, Any] | None:
        with self.lock:
            if self._thread is not None and self._thread.is_alive():
                return None
            d = self.ctl.decide(busy=self.busy())
            if not d.go:
                return None
            if not self.background:
                return self._run()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
            return {"started": True, "reason": d.reason}

    def _run(self) -> dict[str, Any]:
        res = self.ctl.cycle(busy=self.busy())
        self.log.append(res)
        if res.get("promoted") and hasattr(self.client, "set_version"):
            self.client.set_version(res["version"])
        return res

    def join(self) -> None:
        if self._thread is not None:
            self._thread.join()
