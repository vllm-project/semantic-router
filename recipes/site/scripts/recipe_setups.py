"""What each routing recipe binds under each of its styles, from recipes/tools/compose.py's setup().

    python3 recipe_setups.py <recipes-root> > setups.json

The output maps recipe -> style -> setup(): each decision in order with its binding (a start step, a
pool or the whole ladder) and its steps, each with the style's recommended models. The recipe pages
draw their diagram from it, as the Dashboard's recipe setup binds the same document.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    root = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(root / "tools"))
    import compose  # noqa: PLC0415 (the recipes tree to load is an argument)

    tree = compose.Recipes(root=root)
    out = {
        rid: {
            style: tree.setup(rid, style)
            for style in recipe["packs"]["supported"]
            if style in tree.styles
        }
        for rid, recipe in tree.routing.items()
    }
    json.dump(out, sys.stdout, sort_keys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
