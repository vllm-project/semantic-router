"""Admitted plugins on disk, with their admission report and live track record."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class PluginStore:
    def __init__(
        self, root: str | Path, *, demote_after: int = 6, min_pass_rate: float = 0.05
    ) -> None:
        self.root = Path(root)
        self.demote_after, self.min_pass_rate = demote_after, min_pass_rate

    def _dir(self, name: str) -> Path:
        return self.root / name

    def save(self, name: str, source: str, report: dict[str, Any]) -> None:
        d = self._dir(name)
        d.mkdir(parents=True, exist_ok=True)
        (d / "plugin.py").write_text(source, encoding="utf-8")
        meta = {
            "name": name,
            "digest": hashlib.sha256(source.encode()).hexdigest()[:16],
            "admitted": bool(report.get("admitted")),
            "report": report,
            "proposed": 0,
            "passed": 0,
            "demoted": False,
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def meta(self, name: str) -> dict[str, Any] | None:
        p = self._dir(name) / "meta.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def active(self) -> list[tuple[str, str]]:
        out = []
        for d in sorted(self.root.glob("*/meta.json")) if self.root.exists() else []:
            m = json.loads(d.read_text(encoding="utf-8"))
            if m.get("admitted") and not m.get("demoted"):
                out.append(
                    (m["name"], (d.parent / "plugin.py").read_text(encoding="utf-8"))
                )
        return out

    def is_known(self, name: str, source: str) -> bool:
        m = self.meta(name)
        return (
            bool(m) and m["digest"] == hashlib.sha256(source.encode()).hexdigest()[:16]
        )

    def record(self, name: str, proposed: int, passed: int) -> None:
        """Track gate outcomes; a plugin that keeps proposing and never passes is demoted."""
        m = self.meta(name)
        if not m:
            return
        m["proposed"] += proposed
        m["passed"] += passed
        if (
            m["proposed"] >= self.demote_after
            and m["passed"] / m["proposed"] < self.min_pass_rate
        ):
            m["demoted"] = True
        (self._dir(name) / "meta.json").write_text(
            json.dumps(m, indent=2), encoding="utf-8"
        )
