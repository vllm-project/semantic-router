"""Every routing recipe x recommendation style x harness passes connect's Router
configuration check with no finding: the CI check behind "verified" on
recipes.vllm-sr.ai. One configuration serves every harness, so each recipe and
style is composed once and checked for all of them."""

import importlib
import runpy
import sys
from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

hr = importlib.import_module("cli.harness_requirements")
rc = importlib.import_module("cli.harness_router_check")
rl = importlib.import_module("cli.recipe_link")
RECIPES = PROJECT_ROOT.parents[1] / "recipes"
MATRIX = runpy.run_path(str(RECIPES / "tools" / "connect_matrix.py"))


def _cases():
    if not (RECIPES / "routing").is_dir():
        return []
    catalog = rl.RecipeCatalog(RECIPES)
    return [
        (recipe, style)
        for recipe, header in sorted(catalog.recipes.items())
        for style in (header.get("packs") or {}).get("supported")
        or [(header.get("packs") or {}).get("default")]
    ]


@pytest.mark.skipif(not _cases(), reason="recipes/routing holds no recipe yet")
@pytest.mark.parametrize("recipe, style", _cases())
def test_every_harness_finds_what_it_needs(recipe, style):
    config = rl.resolve(recipe, catalog=rl.RecipeCatalog(RECIPES), style=style).config
    found = {
        harness: [
            f.need
            for f in rc.check_router_config(config, harness, MATRIX["ENTRYPOINT"])
        ]
        for harness in sorted(hr.harnesses())
    }
    assert {h: needs for h, needs in found.items() if needs} == {}


def test_the_matrix_reports_each_cell(tmp_path, monkeypatch):
    """The matrix on a small tree: a configuration without session protection
    gives a finding to each harness that keeps a session's model."""
    root = tmp_path / "recipes"
    header = {"id": "r", "version": "1.0.0", "packs": {"default": "p"}}
    header["decision_model"] = {"default": {"cpu": "vllm-sr/d", "gpu": "vllm-sr/d"}}
    for path, document in {
        "routing/r/recipe.yaml": header,
        "packs/p.yaml": {"id": "p"},
        "decision-models/f/d.yaml": {
            "meta": {"slug": "d"},
            "model": {"model_id": "vllm-sr/d"},
        },
        "taxonomy.yaml": {},
    }.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(yaml.safe_dump(document))
    config = {
        "providers": {"models": [{"name": "a"}, {"name": "b"}]},
        "recipes": [
            {
                "name": "r",
                "decisions": [
                    {"name": "d", "modelRefs": [{"model": "a"}, {"model": "b"}]}
                ],
            }
        ],
    }
    catalog = rl.RecipeCatalog(root)
    monkeypatch.setattr(catalog, "compose", lambda *_: config)
    monkeypatch.setattr(catalog, "default_decision_model", lambda *_: "vllm-sr/d")
    found = MATRIX["cells"](catalog, ["claude-code", "codex"])
    assert [(c["recipe"], c["style"], c["harness"]) for c in found] == [
        ("r", "p", "claude-code"),
        ("r", "p", "codex"),
    ]
    assert all(c["findings"] for c in found)
    shown = MATRIX["table"](found, ["claude-code", "codex"])
    assert shown.splitlines()[0].split()[-2:] == ["claude-code", "codex"]
    assert shown.splitlines()[1].startswith("r / p")
