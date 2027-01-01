"""Canary monitor formulas (issue 8428 §III.4)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass
class MonitorTrip:
    name: str
    detail: str

    def to_dict(self) -> dict:
        return {"name": self.name, "detail": self.detail}


def check_canary_monitors(
    baseline: Mapping[str, float],
    canary: Mapping[str, float],
    *,
    non_inferior_delta: float = 0.01,
    error_abs: float = 0.01,
    error_rel: float = 0.25,
    latency_blowup: float = 1.5,
    switch_blowup: float = 1.5,
    require_stability: bool = True,
) -> list[MonitorTrip]:
    trips: list[MonitorTrip] = []
    b_err = float(baseline.get("error_rate", 0.0))
    c_err = float(canary.get("error_rate", 0.0))
    if c_err > max(b_err + error_abs, b_err * (1.0 + error_rel)):
        trips.append(
            MonitorTrip(
                "error_rate_spike",
                f"canary error_rate {c_err} vs baseline {b_err}",
            )
        )

    b_q = float(baseline.get("quality", 0.0))
    c_q = float(canary.get("quality", 0.0))
    if b_q - c_q > non_inferior_delta:
        trips.append(
            MonitorTrip(
                "quality_drop",
                f"quality drop {b_q - c_q} > delta {non_inferior_delta}",
            )
        )

    b_p95 = float(baseline.get("p95_ms", 0.0))
    c_p95 = float(canary.get("p95_ms", 0.0))
    if b_p95 > 0 and c_p95 > b_p95 * latency_blowup:
        trips.append(
            MonitorTrip(
                "latency_blowup",
                f"p95 {c_p95} > {latency_blowup}x baseline {b_p95}",
            )
        )

    if require_stability:
        b_sw = float(baseline.get("switch_rate", 0.0))
        c_sw = float(canary.get("switch_rate", 0.0))
        if b_sw > 0 and c_sw > b_sw * switch_blowup:
            trips.append(
                MonitorTrip(
                    "switch_rate_blowup",
                    f"switch_rate {c_sw} > {switch_blowup}x baseline {b_sw}",
                )
            )
    return trips
