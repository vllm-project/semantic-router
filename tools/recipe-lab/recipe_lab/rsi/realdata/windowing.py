"""Mature adaptive windows for long-horizon RSI.

Design (standard streaming / concept-drift toolkit):

1. **Without-replacement stream**: each prompt is consumed at most once per
   split pool (no ``choice`` resampling).
2. **Page-Hinkley** (Page 1954; Hinkley 1971): sequential mean-shift detector
   on the live quality (as error ``1 - quality``). Drift => shrink window.
3. **ADWIN-style expansion** (Bifet & Gavaldà 2007 spirit): while the detector
   stays quiet, grow the window up to ``max_size`` so stable regimes amortize
   search cost; never grow past remaining stream capacity.

The controller only chooses the *next* live window length. Calib/dev sizes are
derived proportionally and clipped by remaining pool capacity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class WindowDecision:
    live: int
    calib: int
    dev: int
    reason: str
    ph_stat: float
    drifted: bool


class PageHinkley:
    """One-sided Page-Hinkley test on a scalar stream (higher = worse)."""

    def __init__(
        self,
        *,
        delta: float = 0.005,
        lambda_: float = 50.0,
        alpha: float = 0.9999,
    ) -> None:
        self.delta = float(delta)
        self.lambda_ = float(lambda_)
        self.alpha = float(alpha)
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.sum = 0.0
        self.min_sum = 0.0

    def update(self, value: float) -> bool:
        """Return True when a mean-increase (drift) is detected."""
        x = float(value)
        self.n += 1
        self.mean = self.mean + (x - self.mean) / self.n
        self.sum = self.alpha * self.sum + (x - self.mean - self.delta)
        self.min_sum = min(self.min_sum, self.sum)
        return (self.sum - self.min_sum) > self.lambda_

    @property
    def statistic(self) -> float:
        return float(self.sum - self.min_sum)


class AdaptiveWindowController:
    """Dynamic request window between RSI optimization rounds."""

    def __init__(
        self,
        *,
        min_size: int = 64,
        max_size: int = 512,
        start_size: int = 128,
        grow: float = 1.25,
        shrink: float = 0.5,
        stable_needed: int = 3,
        calib_ratio: float = 1.0,
        dev_ratio: float = 1.5,
        ph_delta: float = 0.005,
        ph_lambda: float = 50.0,
    ) -> None:
        self.min_size = int(min_size)
        self.max_size = int(max_size)
        self.size = int(max(min_size, min(max_size, start_size)))
        self.grow = float(grow)
        self.shrink = float(shrink)
        self.stable_needed = int(stable_needed)
        self.calib_ratio = float(calib_ratio)
        self.dev_ratio = float(dev_ratio)
        self.ph = PageHinkley(delta=ph_delta, lambda_=ph_lambda)
        self.stable = 0
        self.last_quality: float | None = None
        self.history: list[dict[str, Any]] = []

    def _clip(self, n: int) -> int:
        return int(max(self.min_size, min(self.max_size, n)))

    def peek(self, *, remaining_live: int) -> WindowDecision:
        live = min(self.size, max(0, int(remaining_live)))
        if live < self.min_size and remaining_live > 0:
            live = int(remaining_live)
        calib = max(self.min_size, round(live * self.calib_ratio))
        dev = max(self.min_size, round(live * self.dev_ratio))
        return WindowDecision(
            live=live,
            calib=calib,
            dev=dev,
            reason="peek",
            ph_stat=self.ph.statistic,
            drifted=False,
        )

    def observe(
        self,
        *,
        quality: float,
        cost: float,
        promoted: bool,
        recovering: bool,
        remaining_live: int,
    ) -> WindowDecision:
        """Update detectors after a round; return the *next* window sizes."""
        err = 1.0 - float(quality)
        drifted = self.ph.update(err)
        reason = "stable_grow"
        if recovering or drifted:
            self.size = self._clip(int(self.size * self.shrink))
            self.stable = 0
            if drifted:
                self.ph.reset()
                # Keep the just-observed point so detection is continuous.
                self.ph.update(err)
            reason = "recover_shrink" if recovering else "ph_drift_shrink"
        elif (
            self.last_quality is not None and quality + 1e-9 < self.last_quality - 0.02
        ):
            self.size = self._clip(int(self.size * self.shrink))
            self.stable = 0
            reason = "quality_drop_shrink"
        elif promoted:
            # Useful change: keep cadence, mild shrink to validate quickly.
            self.size = self._clip(int(self.size * 0.9))
            self.stable = 0
            reason = "promote_validate"
        else:
            self.stable += 1
            if self.stable >= self.stable_needed:
                self.size = self._clip(int(self.size * self.grow))
                reason = "stable_grow"
            else:
                reason = "hold"
        self.last_quality = float(quality)
        # Never plan a window larger than what remains.
        if remaining_live > 0:
            self.size = min(self.size, max(self.min_size, remaining_live))
        decision = self.peek(remaining_live=remaining_live)
        decision.reason = reason
        decision.drifted = drifted
        self.history.append(
            {
                "quality": float(quality),
                "cost": float(cost),
                "promoted": bool(promoted),
                "recovering": bool(recovering),
                "next_live": decision.live,
                "reason": reason,
                "ph_stat": decision.ph_stat,
            }
        )
        return decision


__all__ = ["AdaptiveWindowController", "PageHinkley", "WindowDecision"]
