"""Validate a candidate adapter package and score optional predictions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cli.rsi.model.data import load_snapshot
from cli.rsi.model.package import load_adapter_package


def qualify_adapter(artifact: Path, snapshot: Path) -> dict[str, Any]:
    package = load_adapter_package(artifact)
    records = load_snapshot(snapshot)
    predictions = _load_predictions(Path(package["path"]) / "predictions.jsonl")
    if predictions is None:
        raise ValueError(
            "adapter package is valid, but qualify needs predictions.jsonl "
            "from the agent evaluation"
        )
    correct = 0
    for index, record in enumerate(records):
        predicted = predictions.get(index) or predictions.get(record["text"])
        if predicted == record["label"]:
            correct += 1
    samples = len(records)
    return {
        "dataset": str(snapshot),
        "scorer": "signal-adapter",
        "samples": samples,
        "unit": "ratio",
        "accuracy": correct / samples,
        "adapter_name": package["adapter_name"],
        "adapter_digest": package["package_digest"],
        "weights_file": package["weights_file"],
    }


def _load_predictions(path: Path) -> dict[Any, str] | None:
    if not path.is_file():
        return None
    scored: dict[Any, str] = {}
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError("predictions.jsonl rows must be JSON objects")
        label = str(item.get("prediction") or item.get("label") or "").strip()
        if not label:
            raise ValueError("each prediction row needs prediction or label")
        if item.get("text"):
            scored[str(item["text"])] = label
        scored[index] = label
    return scored
