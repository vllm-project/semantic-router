#!/usr/bin/env python3
"""Stage the routing recipes into the installable CLI package.

`vllm-sr serve --recipe` and `vllm-sr recipe export` resolve a recipe offline
with the recipes' own composer, recipes/tools/compose.py. A wheel or sdist
carries what the composer reads as cli/recipe_assets, in the layout it finds
them in: the recipes' YAML and compose.py under recipes/, and the model catalog
resources it reads beside them under config/catalog/resources. The staged files
are ignored by git and written only for packaging.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DESTINATION = REPO_ROOT / "src" / "vllm-sr" / "cli" / "recipe_assets"
SOURCES = (
    (
        "recipes",
        (
            "taxonomy.yaml",
            "routing/*/recipe.yaml",
            "packs/*.yaml",
            "decision-models/*/*.yaml",
            "harnesses/*.yaml",
            "tools/compose.py",
        ),
    ),
    ("config/catalog/resources", ("reasoning-families.yaml", "models/single/*.yaml")),
)
COMPOSER = "recipes/tools/compose.py"


def files(root: Path = REPO_ROOT) -> dict[str, Path]:
    """Each file to stage, by its path under the package, as under the repository."""
    found = {}
    for base, patterns in SOURCES:
        for pattern in patterns:
            for path in sorted((root / base).glob(pattern)):
                if path.is_file():
                    found[path.relative_to(root).as_posix()] = path
    return found


def _staged(destination: Path) -> dict[str, Path]:
    found = {}
    for top in {base.split("/", 1)[0] for base, _ in SOURCES}:
        for path in sorted((destination / top).rglob("*")):
            if path.is_file():
                found[path.relative_to(destination).as_posix()] = path
    return found


def stage(destination: Path = DESTINATION, check: bool = False) -> int:
    """Write (or, with check, compare) the staged copy; 0 when current."""
    wanted = files()
    if COMPOSER not in wanted:
        print(f"recipe assets: no {COMPOSER} in {REPO_ROOT}", file=sys.stderr)
        return 1
    present = _staged(destination)
    extra = sorted(set(present) - set(wanted))
    changed = sorted(
        rel
        for rel, source in wanted.items()
        if rel not in present or present[rel].read_bytes() != source.read_bytes()
    )
    if check:
        if extra or changed:
            print(
                f"{destination} is stale ({len(changed)} to write, {len(extra)} to"
                f" remove); run {Path(__file__).name}",
                file=sys.stderr,
            )
            return 1
        return 0
    for rel in extra:
        present[rel].unlink()
    for rel in changed:
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(wanted[rel], target)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail when stale")
    return stage(check=parser.parse_args().check)


if __name__ == "__main__":
    raise SystemExit(main())
