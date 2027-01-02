"""Keep the replay records the router rolls out of its own store.

The router's file store holds a bounded window (1000 records). Learning needs
longer memory, so each read first folds new records into an RSI-owned archive,
slimmed to the fields learning uses, and returns the archive.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any


def slim(rec: dict[str, Any]) -> dict[str, Any]:
    route = rec.get("route_diagnostics") or {}
    sig = rec.get("signals") or {}
    return {
        "id": rec.get("id"),
        "recipe": rec.get("recipe"),
        "timestamp": rec.get("timestamp"),
        "decision": route.get("decision") or rec.get("decision"),
        "category": rec.get("category"),
        "signals": (
            {"domain": sig.get("domain")} if sig.get("domain") is not None else {}
        ),
        "selected_model": rec.get("selected_model"),
        "original_model": rec.get("original_model"),
        "actual_cost": rec.get("actual_cost"),
        # what the answering model's request measured
        "duration_ms": rec.get("duration_ms"),
        "response_status": rec.get("response_status"),
        "currency": rec.get("currency"),
        "prompt_tokens": rec.get("prompt_tokens"),
        "completion_tokens": rec.get("completion_tokens"),
        "outcomes": rec.get("outcomes") or [],
    }


class ReplayArchive:
    def __init__(
        self, source: Callable[[], Iterable[dict[str, Any]]], path: str | Path
    ) -> None:
        self.source = source
        self.path = Path(path)
        self._known: dict[str, dict[str, Any]] | None = None

    def _load(self) -> dict[str, dict[str, Any]]:
        if self._known is None:
            self._known = {}
            if self.path.exists():
                for line in self.path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        r = json.loads(line)
                        self._known[str(r["id"])] = r
        return self._known

    def records(self) -> list[dict[str, Any]]:
        known = self._load()
        fresh = []
        for rec in self.source():
            rid = str(rec.get("id"))
            if not rid or rid == "None":
                continue
            current = slim(rec)
            if rid not in known or known[rid] != current:
                known[rid] = current
                fresh.append(current)
        if fresh:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                for r in fresh:
                    fh.write(json.dumps(r) + "\n")
        return list(known.values())
