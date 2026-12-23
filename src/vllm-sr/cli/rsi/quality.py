"""Map an official sr-bench report onto the RSI quality receipt."""

from __future__ import annotations

from typing import Any


def score_benchmark_report(report: dict[str, Any]) -> dict[str, Any]:
    targets = (report.get("summary") or {}).get("targets") or []
    if targets:
        score = targets[0]
        accuracy = score.get("accuracy")
        samples = score.get("total")
        dataset = str(report.get("name") or report.get("version") or "sr-bench")
    else:
        accuracy = _plain_number(report.get("accuracy"))
        samples = report.get("samples") or report.get("total")
        dataset = str(report.get("benchmark") or report.get("dataset") or "sr-bench")
    if not isinstance(accuracy, (int, float)) or isinstance(accuracy, bool):
        raise ValueError("sr-bench report has no accuracy score")
    number = float(accuracy)
    if number > 1:
        number = number / 100
    if not isinstance(samples, int) or samples <= 0:
        samples = 1
    return {
        "dataset": dataset,
        "scorer": "sr-bench",
        "samples": samples,
        "unit": "ratio",
        "accuracy": number,
        "report": report,
    }


def _plain_number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None
