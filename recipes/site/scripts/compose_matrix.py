"""Compose every selection the site offers with recipes/tools/compose.py, in one process.

    python3 compose_matrix.py <recipes-root> <out-dir> < matrix.json

matrix.json is a list of {recipe, style, decision_model, platform, path}; each config is written
to <out-dir>/<path> exactly as compose.py renders it, so it is the file `vllm-sr recipe export`
writes for the same link.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    root, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    sys.path.insert(0, str(root / "tools"))
    import compose  # noqa: PLC0415 (the recipes tree to load is an argument)

    tree = compose.Recipes(root=root)
    for item in json.load(sys.stdin):
        config = tree.compose(
            item["recipe"], item["style"], item["decision_model"], item["platform"]
        )
        path = out / item["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(compose.render(config), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
