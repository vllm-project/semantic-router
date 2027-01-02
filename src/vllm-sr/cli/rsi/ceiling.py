"""Detect a Routing RSI plateau from a recipe-lab ledger without importing it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cli.rsi.planes import describe_layer

_MODEL_HINTS = (
    "signal",
    "adapter",
    "classifier",
    "embedding",
    "decision-model",
    "quality",
    "accuracy",
)
_SYSTEM_HINTS = (
    "selector",
    "policy",
    "plugin",
    "kernel",
    "source",
    "cache",
    "latency",
    "scheduler",
)
_ROUTING_HINTS = ("threshold", "recipe", "cascade", "weight", "split")


def analyze_routing_ceiling(ledger_path: Path, *, window: int = 3) -> dict[str, Any]:
    path = ledger_path.expanduser().resolve()
    if window <= 0:
        raise ValueError("ceiling window must be a positive integer")
    if not path.is_file():
        raise FileNotFoundError(f"routing ledger not found: {path}")
    events = _read_events(path)
    findings = [row for row in events if row.get("kind") == "finding"]
    verdicts = [row for row in events if row.get("kind") == "verdict"]
    promotions = [row for row in events if row.get("kind") == "promotion.applied"]
    recent_findings = findings[-window:]
    recent_verdicts = verdicts[-window:]
    handoff_findings = [
        row for row in recent_findings if _payload(row).get("handoff") is True
    ]
    plateau = _plateau(recent_verdicts, promotions, window)
    stay = not plateau and not handoff_findings
    layer = (
        "recipe" if stay else _recommend_layer(recent_findings or findings[-window:])
    )
    described = describe_layer(layer)
    reasons = []
    if handoff_findings:
        reasons.append("routing findings requested a handoff")
    if plateau:
        reasons.append(
            f"no recipe promotion in the last {len(recent_verdicts)} verdicts"
        )
    if stay:
        reasons.append("routing search is still producing promotions or lacks evidence")
    return {
        "ledger": str(path),
        "window": window,
        "plateau": plateau,
        "handoff": not stay,
        "recommended_plane": described["plane"],
        "recommended_layer": described["layer"],
        "owner": described["owner"],
        "reasons": reasons,
        "recent_findings": [_payload(row) for row in recent_findings],
        "verdicts": len(verdicts),
        "promotions": len(promotions),
    }


def _plateau(
    recent_verdicts: list[dict[str, Any]],
    promotions: list[dict[str, Any]],
    window: int,
) -> bool:
    if len(recent_verdicts) < window:
        return False
    if not promotions:
        return True
    last_promotion = promotions[-1].get("ts")
    last_verdict = recent_verdicts[-1].get("ts")
    if last_promotion and last_verdict and str(last_promotion) >= str(last_verdict):
        return False
    promotion_ids = {str(row.get("id") or "") for row in promotions[-window:]}
    return not promotion_ids or str(promotions[-1].get("ts") or "") < str(
        recent_verdicts[0].get("ts") or ""
    )


def _recommend_layer(findings: list[dict[str, Any]]) -> str:
    scores = {"model": 0, "system": 0, "recipe": 0}
    for row in findings:
        payload = _payload(row)
        text = " ".join(
            str(payload.get(key) or "")
            for key in ("class", "class_name", "summary", "detail", "severity")
        ).lower()
        if any(hint in text for hint in _MODEL_HINTS):
            scores["model"] += 1
        if any(hint in text for hint in _SYSTEM_HINTS):
            scores["system"] += 1
        if any(hint in text for hint in _ROUTING_HINTS):
            scores["recipe"] += 1
    if scores["model"] > scores["system"] and scores["model"] >= scores["recipe"]:
        return "model"
    if scores["system"] > 0:
        return "system"
    return "system"


def _read_events(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def _payload(row: dict[str, Any]) -> dict[str, Any]:
    payload = row.get("payload")
    return payload if isinstance(payload, dict) else row
