"""EvidencePort over Router Replay records.

Replay already keeps what the proposers need: the route decision, the domain
signal, the model that answered, the cost, and typed outcomes. This adapter only
renames those fields into the evidence items the RSI loop reads, so the loop
runs on production replay (a file, or the replay list API) exactly as it runs on
the offline matrices.

An outcome on the answering model labels the served item (good_fit and
overprovisioned mean it was right, underpowered and failed that it was not).
A verdict on another model becomes a counterfactual item with its own
``estimated_cost``, or with the cost of that model's completed
``shadow_dispatch`` outcome, when the cost is in the record's currency.

Without a shadow cost budget (the live loop's ``explore_max_cost``), the
Router records a shadow cost at the full prompt rate while the served
``actual_cost`` includes the cached-read discount. Comparing the two costs is
therefore approximate until the Router accounts for cached reads on shadow
runs.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from recipe_lab.rsi.models import EvidenceBundle, ResolvedGoal

_RIGHT = {"good_fit", "overprovisioned"}
_WRONG = {"underpowered", "failed"}


def _domain(rec: dict[str, Any]) -> str:
    dom = (rec.get("signals") or {}).get("domain") or []
    return str(dom[0]) if dom else str(rec.get("category") or "")


def _decision(rec: dict[str, Any]) -> str:
    route = rec.get("route_diagnostics") or {}
    return str(route.get("decision") or rec.get("decision") or "")


def _matching_currency(record_currency: Any, cost_currency: Any) -> bool:
    record_code = str(record_currency or "").strip().upper()
    cost_code = str(cost_currency or "").strip().upper()
    return not record_code or not cost_code or record_code == cost_code


def record_items(rec: dict[str, Any]) -> list[dict[str, Any]]:
    served = str(rec.get("selected_model") or "")
    if not served:
        return []
    cid, dom, dec = str(rec.get("id")), _domain(rec), _decision(rec)
    status = int(rec.get("response_status") or 0)
    # a 5xx served no answer, and the Router prices none (no usage), so it is
    # a failed item whether or not it carries a cost or an outcome
    failed = status >= 500
    record_currency = rec.get("currency")
    shadow_costs: dict[str, Any] = {}
    for o in rec.get("outcomes") or []:
        if (
            isinstance(o, dict)
            and o.get("target") == "model"
            and o.get("source") == "shadow_dispatch"
            and o.get("verdict") == "completed"
        ):
            model = str(o.get("target_ref") or "")
            meta = o.get("metadata") or {}
            cost = meta.get("estimated_cost")
            if (
                model
                and cost is not None
                and _matching_currency(record_currency, meta.get("cost_currency"))
            ):
                shadow_costs[model] = cost
    items: list[dict[str, Any]] = []
    for o in rec.get("outcomes") or []:
        if not isinstance(o, dict) or o.get("target") != "model":
            continue
        verdict = str(o.get("verdict") or "")
        if verdict not in _RIGHT | _WRONG:
            continue
        model = str(o.get("target_ref") or served)
        is_served = model == served
        if is_served and failed:
            continue
        cost = rec.get("actual_cost") if is_served else None
        if cost is None:
            meta = o.get("metadata") or {}
            if _matching_currency(record_currency, meta.get("cost_currency")):
                cost = meta.get("estimated_cost")
        if cost is None and not is_served:
            cost = shadow_costs.get(model)
        if cost is None:
            continue
        item = {
            "case_id": cid,
            "decision": dec or "default",
            "domain": dom,
            "model": model,
            "correct": verdict in _RIGHT,
            "cost": float(cost),
            "served": is_served,
        }
        if is_served:
            item["outcome"] = verdict
            # what the answering model's record measured
            if rec.get("duration_ms"):
                item["latency_ms"] = float(rec["duration_ms"])
            if status:
                item["error"] = 0.0
        items.append(item)
    if failed:
        item = {
            "case_id": cid,
            "decision": dec or "default",
            "domain": dom,
            "model": served,
            "correct": False,
            "cost": float(rec.get("actual_cost") or 0.0),
            "served": True,
            "outcome": "failed",
            "error": 1.0,
        }
        if rec.get("duration_ms"):
            item["latency_ms"] = float(rec["duration_ms"])
        items.append(item)
    return items


def load_records(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    text = p.read_text(encoding="utf-8")
    if p.suffix == ".jsonl" or "\n{" in text.strip()[:2000]:
        return [
            r
            for r in (json.loads(x) for x in text.splitlines() if x.strip())
            if isinstance(r, dict)
        ]
    payload = json.loads(text)
    if isinstance(payload, dict):
        payload = payload.get("data") or payload.get("records") or [payload]
    return [r for r in payload if isinstance(r, dict)]


class ReplayEvidence:
    """``records`` returns the replay records of the window to learn from."""

    def __init__(self, records: Callable[[], Iterable[dict[str, Any]]]) -> None:
        self.records = records

    @classmethod
    def from_file(cls, path: str | Path) -> ReplayEvidence:
        return cls(lambda: load_records(path))

    def query(self, window: str, goal: ResolvedGoal) -> EvidenceBundle:
        items: list[dict[str, Any]] = []
        for rec in self.records():
            items.extend(record_items(rec))
        return EvidenceBundle(window=window, items=items)
