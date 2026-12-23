"""Durable session state for one RSI evaluation attempt."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SESSION_NAME = "session.json"
STOP_NAME = "stop.requested"


class SessionStore:
    def __init__(self, workdir: Path) -> None:
        self.workdir = workdir.expanduser().resolve()
        self.session_path = self.workdir / SESSION_NAME
        self.stop_path = self.workdir / STOP_NAME

    def ensure(self) -> None:
        self.workdir.mkdir(parents=True, exist_ok=True)

    def load(self) -> dict[str, Any] | None:
        if not self.session_path.is_file():
            return None
        return json.loads(self.session_path.read_text(encoding="utf-8"))

    def save(self, session: dict[str, Any]) -> None:
        self.ensure()
        temporary = self.session_path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(session, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.session_path)

    def request_stop(self) -> None:
        self.ensure()
        self.stop_path.write_text("stop\n", encoding="utf-8")

    def stop_requested(self) -> bool:
        return self.stop_path.is_file()

    def clear_stop(self) -> None:
        if self.stop_path.exists():
            self.stop_path.unlink()
