"""The single entry for result signals: validated, de-duplicated, append-only.

Every source (a user's thumbs, a verifier, an answer key, a pairwise judge)
ends up as one line in the outcomes file, which ``join_outcomes`` attaches to
the router's replay records by id. A source that is ``trusted`` more than
another can be given a higher weight when verdicts disagree; here we only keep
the lines and never let a later line silently overwrite an earlier one.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

VERDICTS = ("good_fit", "overprovisioned", "underpowered", "failed")


class FeedbackIntake:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._seen: set[tuple[str, str, str]] | None = None

    def _load(self) -> set[tuple[str, str, str]]:
        if self._seen is None:
            self._seen = set()
            if self.path.exists():
                for line in self.path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        o = json.loads(line)
                        self._seen.add(
                            (
                                o["replay_id"],
                                o.get("target_ref", ""),
                                o.get("source", ""),
                            )
                        )
        return self._seen

    def submit(
        self,
        replay_id: str,
        target_ref: str,
        verdict: str,
        *,
        source: str,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Record one verdict. Returns False for a duplicate (same id, model, source)."""
        if verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {VERDICTS}, got {verdict!r}")
        if not replay_id or not target_ref or not source:
            raise ValueError("replay_id, target_ref and source are required")
        with self._lock:
            seen = self._load()
            key = (replay_id, target_ref, source)
            if key in seen:
                return False
            self.path.parent.mkdir(parents=True, exist_ok=True)
            line = {
                "replay_id": replay_id,
                "target_ref": target_ref,
                "verdict": verdict,
                "source": source,
                **({"metadata": metadata} if metadata else {}),
            }
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(line) + "\n")
            seen.add(key)
            return True

    def count(self) -> int:
        return len(self._load())
