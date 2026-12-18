"""Join graded outcomes to Router Replay records by replay id.

The router records what it served. Whether the answer was good comes from a
grader or from user feedback, and arrives later. Each line of the outcomes file
is ``{"replay_id", "target_ref", "verdict", "source"?, "metadata"?}``; it is
attached to the record's ``outcomes`` so the rest of RSI sees one record.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any


def join_outcomes(
    records: Callable[[], Iterable[dict[str, Any]]], outcomes_path: str | Path
) -> Callable[[], list[dict[str, Any]]]:
    path = Path(outcomes_path)

    def joined() -> list[dict[str, Any]]:
        by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    o = json.loads(line)
                    by_id[str(o.get("replay_id"))].append(
                        {k: v for k, v in o.items() if k != "replay_id"}
                        | {"target": o.get("target", "model")}
                    )
        out = []
        for rec in records():
            extra = by_id.get(str(rec.get("id")))
            if extra:
                rec = {**rec, "outcomes": list(rec.get("outcomes") or []) + extra}
            out.append(rec)
        return out

    return joined
