"""What the recipe bundles read, which tools/agent/domains.yaml's recipe-bundles domain relies on.

A change to a file they do not read starts no live preview, so the static check has to catch what breaks them.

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
import check  # noqa: E402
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


def what_they_read(tmp_path: Path) -> Path:
    """A copy of recipes/ without what the bundles do not read."""
    root = tmp_path / "recipes"
    for name in ("routing", "packs", "decision-models"):
        shutil.copytree(TOOLS.parent / name, root / name)
    shutil.copy(TOOLS.parent / "taxonomy.yaml", root)
    return root


def test_the_bundles_read_only_the_id_of_a_decision_model(tmp_path: Path):
    root = what_they_read(tmp_path)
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


def test_the_static_check_catches_a_removed_reader(tmp_path: Path):
    root = what_they_read(tmp_path)
    (root / "decision-models" / "vllm-sr" / "d3-mini.yaml").unlink()
    problems = "\n".join(check._routing(compose.Recipes(root=root)))
    for rid in compose.default().routing:
        assert f"routing/{rid}/probes.yaml: reader: unknown decision model" in problems
