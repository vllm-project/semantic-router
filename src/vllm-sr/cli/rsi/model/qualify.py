"""Validate a candidate adapter package and score optional predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cli.rsi.model.data import load_snapshot, read_jsonl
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
    for record in records:
        if record["text"] not in predictions:
            raise ValueError("predictions.jsonl does not cover every snapshot record")
        if predictions[record["text"]] == record["label"]:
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


def _load_predictions(path: Path) -> dict[str, str] | None:
    if not path.is_file():
        return None
    scored: dict[str, str] = {}
    for item in read_jsonl(path):
        if not isinstance(item, dict):
            raise ValueError("predictions.jsonl rows must be JSON objects")
        text = str(item.get("text") or "").strip()
        label = str(item.get("prediction") or "").strip()
        if not text or not label:
            raise ValueError("each prediction row needs text and prediction")
        scored[text] = label
    return scored
