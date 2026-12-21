"""The routing recipes' bundles for conformance tests, composed as make
recipes-bundles composes them."""

from __future__ import annotations

import importlib
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
RECIPE_TOOLS = REPO_ROOT / "recipes" / "tools"
if str(RECIPE_TOOLS) not in sys.path:
    sys.path.insert(0, str(RECIPE_TOOLS))
build = importlib.import_module("build")
compose = importlib.import_module("compose")

RECIPE = "software-engineering"


def scratch_directory() -> tempfile.TemporaryDirectory:
    # Conformance reads a bundle's assets by repository path.
    root = REPO_ROOT / ".agent-harness"
    root.mkdir(exist_ok=True)
    return tempfile.TemporaryDirectory(dir=root)


def write_bundles(root: Path) -> Path:
    """Every routing recipe's default bundle, in root/bundles."""
    bundles = root / "bundles"
    build.bundles(
        compose.default(), bundles, build.SR_DSL, root / "work", None, None, False
    )
    return bundles


def bundle_name(recipe: str = RECIPE) -> str:
    """The name make recipes-bundles gives a routing recipe's default bundle."""
    return f"{recipe}-{compose.default().recipe(recipe)['packs']['default']}"


def write_bundle(
    root: Path, recipe: str = RECIPE, *, platform: str = "cpu", suffix: str = ""
) -> str:
    """One routing recipe's default bundle in root, composed for platform."""
    tree = compose.default()
    style = tree.recipe(recipe)["packs"]["default"]
    name = bundle_name(recipe) + suffix
    bundle = root / name
    build.write_bundle(
        tree,
        recipe,
        style,
        bundle,
        name=name,
        assets=bundle.relative_to(REPO_ROOT).as_posix(),
        platform=platform,
    )
    return name
