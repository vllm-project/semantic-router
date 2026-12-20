#!/usr/bin/env python3
"""Every routing recipe x recommendation style x harness, through connect's Router
configuration check: what "verified" means on recipes.vllm-sr.ai.

Each recipe is composed once for each of its validated styles, and that one
configuration has to give every harness of the harness layer what it needs,
with no finding, as `vllm-sr connect <harness> --dry-run` would report it for the
recipe's public entrypoint. Nothing runs and nothing is called.

    python3 recipes/tools/connect_matrix.py            # a table; exit 1 on a finding
    python3 recipes/tools/connect_matrix.py --json     # one result per cell
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RECIPES = Path(__file__).resolve().parents[1]
CLI_ROOT = RECIPES.parent / "src" / "vllm-sr"
if str(CLI_ROOT) not in sys.path:
    sys.path.insert(0, str(CLI_ROOT))

from cli import harness_requirements as hr  # noqa: E402
from cli import harness_router_check as rc  # noqa: E402
from cli import recipe_link as rl  # noqa: E402

ENTRYPOINT = "vllm-sr/auto"


def cells(catalog: rl.RecipeCatalog, harnesses: list[str]) -> list[dict]:
    """One result per recipe, style and harness, each with its findings."""
    found = []
    for recipe, header in sorted(catalog.recipes.items()):
        packs = header.get("packs") or {}
        styles = packs.get("validated") or [packs.get("default")]
        for style in styles:
            config = rl.resolve(recipe, catalog=catalog, style=style).config
            for harness in harnesses:
                findings = rc.check_router_config(config, harness, ENTRYPOINT)
                found.append(
                    {
                        "recipe": recipe,
                        "style": style,
                        "harness": harness,
                        "findings": [
                            {"need": f.need, "snippet": f.snippet} for f in findings
                        ],
                    }
                )
    return found


def table(found: list[dict], harnesses: list[str]) -> str:
    rows = {}
    for cell in found:
        rows.setdefault((cell["recipe"], cell["style"]), {})[cell["harness"]] = len(
            cell["findings"]
        )
    width = max(len(f"{r} / {s}") for r, s in rows) if rows else 10
    lines = [" ".join([f"{'recipe / style':<{width}}", *harnesses])]
    for (recipe, style), counts in rows.items():
        marks = [
            f"{'ok' if counts[h] == 0 else counts[h]:>{len(h)}}" for h in harnesses
        ]
        lines.append(" ".join([f"{recipe + ' / ' + style:<{width}}", *marks]))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--json", action="store_true", help="print one result per cell")
    parser.add_argument("--verbose", action="store_true", help="print each finding")
    args = parser.parse_args()
    catalog = rl.RecipeCatalog(RECIPES)
    harnesses = sorted(hr.snapshot(RECIPES / "harnesses")["harnesses"])
    found = cells(catalog, harnesses)
    failed = [cell for cell in found if cell["findings"]]
    if args.json:
        print(json.dumps({"entrypoint": ENTRYPOINT, "cells": found}, indent=2))
    else:
        print(table(found, harnesses))
        for cell in failed if args.verbose else []:
            for finding in cell["findings"]:
                print(f"\n{cell['recipe']} / {cell['style']} / {cell['harness']}:")
                print(f"  needs {finding['need']}")
                print("  " + finding["snippet"].replace("\n", "\n  "))
        print(
            f"\n{len(found) - len(failed)} of {len(found)} cells have no finding."
            + ("" if not failed else " Run with --verbose to see each.")
        )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
