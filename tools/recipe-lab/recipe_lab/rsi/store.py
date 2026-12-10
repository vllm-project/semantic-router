"""File-backed ledger and version store for RSI."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from recipe_lab.rsi.ids import content_id, utc_ts
from recipe_lab.rsi.models import Version


class FileLedger:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        if not self.path.exists():
            self.path.write_text("", encoding="utf-8")

    def append(self, kind: str, payload: dict[str, Any]) -> str:
        event_id = content_id("evt", {"kind": kind, "payload": payload})
        record = {"id": event_id, "kind": kind, "payload": payload, "ts": utc_ts()}
        line = json.dumps(record, sort_keys=True) + "\n"
        with self._lock:
            existing = self.path.read_text(encoding="utf-8")
            if event_id in existing:
                return event_id
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
        return event_id

    def list(self, kind: str | None = None, limit: int = 100) -> list[dict]:
        rows: list[dict] = []
        if not self.path.exists():
            return rows
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if kind is None or row.get("kind") == kind:
                rows.append(row)
        return rows[-limit:]

    def top(self, limit: int = 10) -> list[dict]:
        return list(reversed(self.list(limit=limit)))


class FileVersionStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        if not self.path.exists():
            self._write({"active": None, "versions": {}})

    def _read(self) -> dict:
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write(self, data: dict) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.path)

    def get_active(self) -> Version | None:
        data = self._read()
        active = data.get("active")
        if not active:
            return None
        return self.get(active)

    def put(self, version: Version, *, activate: bool = False) -> None:
        with self._lock:
            data = self._read()
            data.setdefault("versions", {})[version.id] = version.to_dict()
            data["versions"][version.id]["document"] = version.document
            if activate:
                data["active"] = version.id
            self._write(data)

    def activate(self, version_id: str) -> None:
        with self._lock:
            data = self._read()
            if version_id not in data.get("versions", {}):
                raise KeyError(version_id)
            data["active"] = version_id
            self._write(data)

    def get(self, version_id: str) -> Version | None:
        data = self._read()
        raw = data.get("versions", {}).get(version_id)
        if not raw:
            return None
        return Version(
            id=raw["id"],
            parent_id=raw.get("parent_id"),
            candidate_id=raw.get("candidate_id"),
            verdict_ids=list(raw.get("verdict_ids") or []),
            config_digest=raw.get("config_digest", ""),
            resolved_goal_digest=raw.get("resolved_goal_digest", ""),
            document=dict(raw.get("document") or {}),
            traffic_mode=(raw.get("traffic") or {}).get("mode", "full"),
            traffic_percent=float((raw.get("traffic") or {}).get("percent", 100)),
            rollback_target=raw.get("rollback_target"),
        )

    def list(self) -> list[Version]:
        data = self._read()
        out: list[Version] = []
        for vid in data.get("versions", {}):
            ver = self.get(vid)
            if ver is not None:
                out.append(ver)
        return out
