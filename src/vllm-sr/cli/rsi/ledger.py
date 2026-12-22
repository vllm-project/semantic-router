"""Append-only RSI ledger."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

LEDGER_NAME = "ledger.jsonl"


class Ledger:
    def __init__(self, workdir: Path) -> None:
        self.path = workdir.expanduser().resolve() / LEDGER_NAME

    def append(self, event: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {"ts": time.time(), "event": event, **payload}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        return record

    def read(self, limit: int = 50) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        rows = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows[-limit:]
