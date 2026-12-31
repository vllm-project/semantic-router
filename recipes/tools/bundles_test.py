"""What the recipe bundles read, which tools/agent/domains.yaml's recipe-bundles domain relies on.

python3 -m pytest recipes/tools
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import yaml

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import build  # noqa: E402
import compose  # noqa: E402

FILES_PER_BUNDLE = 5


def bundles(source: compose.Recipes, out: Path) -> dict[str, bytes]:
    """Every recipe's bundle as ``build.py bundles`` composes it, by path."""
    for rid, recipe in source.routing.items():
        probes = compose._load(source.root / "routing" / rid / "probes.yaml")
        build.write_bundle(
            source,
            rid,
            recipe["packs"]["default"],
            out / rid,
            name=rid,
            assets=f"bundles/{rid}",
            decision_model=probes["reader"]["decision_model"],
            platform=probes["reader"]["platform"],
        )
    return {
        path.relative_to(out).as_posix(): path.read_bytes()
        for path in out.rglob("*")
        if path.is_file()
    }


def test_the_bundles_read_only_the_id_of_a_decision_model(tmp_path: Path):
    """A change to anything removed here starts no live preview."""
    root = tmp_path / "recipes"
    for name in ("routing", "packs", "decision-models"):
        shutil.copytree(TOOLS.parent / name, root / name)
    shutil.copy(TOOLS.parent / "taxonomy.yaml", root)
    for path in (root / "decision-models").glob("*/*.yaml"):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        kept = {
            "meta": {"slug": doc["meta"]["slug"]},
            "model": {"model_id": doc["model"]["model_id"]},
        }
        path.write_text(compose.dump(kept), encoding="utf-8")
    whole = bundles(compose.default(), tmp_path / "whole")
    assert len(whole) == FILES_PER_BUNDLE * len(compose.default().routing)
    assert bundles(compose.Recipes(root=root), tmp_path / "bare") == whole
