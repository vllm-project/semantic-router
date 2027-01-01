"""ReplayBackendPort over live Router Replay: rebuilt when the records change."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from recipe_lab.rsi.live.records_universe import build_records_universe
from recipe_lab.rsi.models import CaseResult
from recipe_lab.rsi.realdata.backend import RouterBenchBackend


class NotEnoughReplay(RuntimeError):
    pass


class LiveReplayBackend:
    """Proxy: the same engine as the offline backend, fed by current replay items."""

    capabilities = frozenset({"single_turn"})
    window = 0  # the counting wrapper keys on these two
    n_cases = 0

    def __init__(
        self,
        items: Callable[[], Iterable[dict[str, Any]]],
        models: Callable[[], Sequence[str]],
        *,
        min_obs: int = 8,
        min_cases: int = 60,
        seed: int = 0,
        sample: int = 1500,
        refresh: float = 30.0,
        estimator: str = "legacy",
        propensity: float | None = None,
    ) -> None:
        self._items, self._models = items, models
        self.min_obs, self.min_cases, self.seed, self.sample = (
            min_obs,
            min_cases,
            seed,
            sample,
        )
        self.estimator, self.propensity = estimator, propensity
        self.refresh = refresh  # seconds a snapshot of the records stays in use
        self._read_at = 0.0
        self._inner: RouterBenchBackend | None = None
        self._sig: tuple | None = None
        self._version = 0

    def _sync(self) -> RouterBenchBackend:
        if self._inner is not None and time.monotonic() - self._read_at < self.refresh:
            return self._inner
        items = list(self._items())
        self._read_at = time.monotonic()
        models = tuple(self._models())
        ids = sorted({str(i["case_id"]) for i in items if "case_id" in i})
        sig = (len(items), len(ids), ids[:1], ids[-1:], models)
        if self._inner is not None and sig == self._sig:
            return self._inner
        if len(ids) < self.min_cases:
            raise NotEnoughReplay(
                f"{len(ids)} replayed cases, need at least {self.min_cases}"
            )
        uni = build_records_universe(
            items,
            models,
            min_obs=self.min_obs,
            seed=self.seed,
            estimator=self.estimator,
            propensity=self.propensity,
        )
        size = {
            s: max(10, min(self.sample, int((uni.fold == f).sum())))
            for s, f in (("calib", 1), ("dev", 2), ("live", 3))
        }
        self._inner = RouterBenchBackend(
            uni,
            seed=self.seed,
            n_calib=size["calib"],
            n_dev=size["dev"],
            n_live=size["live"],
        )
        self._sig, self._version, self.n_cases = sig, self._version + 1, len(ids)
        return self._inner

    def run(
        self, document: dict[str, Any], split: str, *, epoch: int = 0
    ) -> list[CaseResult]:
        return self._sync().run(document, split, epoch=epoch)

    def models(self) -> list[str]:
        return list(self._sync().uni.models)
