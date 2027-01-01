"""Approved async experience seed import (never on the request hot path)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_seed_pack(path: Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("seed pack must be a JSON object")
    return data


def approve_and_stage(
    seed_pack: dict[str, Any],
    staging_dir: Path,
    *,
    require_verdict: str = "live_pass",
    verdict: str | None = None,
) -> Path:
    """Stage a seed pack for async merge after an approved verdict."""
    if require_verdict and verdict != require_verdict:
        raise PermissionError(
            f"seed import refused: verdict {verdict!r} != {require_verdict!r}"
        )
    staging_dir = Path(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    out = staging_dir / "experience_seed_staged.json"
    out.write_text(json.dumps(seed_pack, indent=2, sort_keys=True), encoding="utf-8")
    return out
