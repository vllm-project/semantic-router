"""Tests of the recipes tools' rules on copies of the recipes/ tree.

python3 -m pytest recipes/tools
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest
import yaml

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import build  # noqa: E402
import check  # noqa: E402
import compose  # noqa: E402

ROOT = TOOLS.parent


@pytest.fixture
def tree(tmp_path: Path):
    """A copy of recipes/ to change, and a function that reads it afresh."""
    root = tmp_path / "recipes"
    shutil.copytree(ROOT, root, ignore=shutil.ignore_patterns("site", "__pycache__"))

    def read() -> compose.Recipes:
        return compose.Recipes(root=root)

    read.root = root
    return read


def edit(path: Path, change) -> None:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(doc)
    path.write_text(compose.dump(doc), encoding="utf-8")


def test_the_tree_keeps_its_own_rules():
    tree = compose.default()
    assert check._routing(tree) == []
    assert check._styles(tree) == []
    assert check._decision_models(tree) == []


def test_a_decision_model_resolves_by_its_slug_and_its_model_id():
    tree = compose.default()
    for slug, doc in tree.decision_models.items():
        assert tree.decision_model(slug) is doc
        assert tree.decision_model(doc["model"]["model_id"]) is doc
    with pytest.raises(compose.RecipeError, match="unknown decision model"):
        tree.decision_model("vllm-sr/no-such-model")


def test_a_renamed_recipe_names_its_new_id():
    tree = compose.default()
    assert tree.renamed("hybrid-ai") == "private-assistant"
    assert tree.renamed("private-assistant") is None
    with pytest.raises(
        compose.RecipeError, match="'hybrid-ai' is now 'private-assistant'"
    ):
        tree.recipe("hybrid-ai")


def test_a_renamed_style_names_its_new_id():
    tree = compose.default()
    assert tree.renamed_style("frontier-api") == "closed-models"
    with pytest.raises(
        compose.RecipeError, match="'frontier-api' is now 'closed-models'"
    ):
        tree.style("frontier-api")


def test_a_styles_previous_id_is_never_a_current_one_nor_twice_claimed(tree):
    edit(
        tree.root / "packs" / "hybrid-ai.yaml",
        lambda doc: doc.update(previous_ids=["open-weights", "frontier-api"]),
    )
    problems = check._styles(tree())
    assert (
        "packs/hybrid-ai: previous id 'open-weights' is a current style's id"
        in problems
    )
    assert any("previous id 'frontier-api' is also" in p for p in problems)


def test_a_previous_id_is_never_a_current_one_nor_twice_claimed(tree):
    edit(
        tree.root / "routing" / "research" / "recipe.yaml",
        lambda doc: doc.update(previous_ids=["business", "hybrid-ai"]),
    )
    problems = check._routing(tree())
    assert (
        "routing/research: previous id 'business' is a current recipe's id" in problems
    )
    assert any("previous id 'hybrid-ai' is also" in p for p in problems)


def test_a_probe_set_names_a_reader_that_serves_on_its_platform(tree):
    routing = tree.root / "routing"
    edit(routing / "research" / "probes.yaml", lambda doc: doc.pop("reader"))
    edit(
        routing / "business" / "probes.yaml",
        lambda doc: doc["reader"].update(decision_model="vllm-sr/no-such-model"),
    )
    edit(
        routing / "operations" / "probes.yaml",
        lambda doc: doc["reader"].update(platform="tpu"),
    )
    problems = check._routing(tree())
    assert (
        "routing/research/probes.yaml: reader must name a decision_model and a platform"
        in problems
    )
    assert any(p.startswith("routing/business/probes.yaml: reader: ") for p in problems)
    assert (
        "routing/operations/probes.yaml: its reader vllm-sr/d3-mini has no serving entry for tpu"
        in problems
    )


def test_bundles_compose_each_recipe_with_its_probes_reader(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "REPO", tmp_path)
    tree = compose.default()
    out = tmp_path / "bundles"
    assert (
        build.bundles(
            tree, out, tmp_path / "sr-dsl", tmp_path / "work", None, None, False
        )
        == 0
    )
    bundle = out / "business-open-weights"
    probes = yaml.safe_load((bundle / "probes.yaml").read_text(encoding="utf-8"))
    assert "reader" not in probes
    assert (
        probes["routing_assets"]["yaml"] == "bundles/business-open-weights/config.yaml"
    )
    config = (bundle / "config.yaml").read_text(encoding="utf-8")
    assert "vllm-sr/d3-mini" in config
    assert "vllm-sr/vela3.1-fast" not in config


def test_a_decision_model_sits_under_the_org_that_publishes_it(tree):
    models = tree.root / "decision-models"
    (models / "acme").mkdir()
    shutil.move(models / "vllm-sr" / "d3-lite.yaml", models / "acme" / "d3-lite.yaml")
    edit(
        models / "vllm-sr" / "d3-nano.yaml",
        lambda doc: doc["provider"].update(homepage="https://example.com"),
    )
    problems = check._decision_model_providers(tree())
    assert (
        "decision-models/acme/d3-lite: provider.id must be its directory, 'acme'"
        in problems
    )
    assert (
        "decision-models/acme/d3-lite: its model_id must be under its provider's org, acme/"
        in problems
    )
    assert (
        "decision-models/acme/d3-lite: family decision-3 belongs to vllm-sr" in problems
    )
    assert any(
        p.startswith("decision-models/vllm-sr/d3-nano: its provider block differs")
        for p in problems
    )


def test_a_verified_hardware_needs_a_record_of_a_run_on_it(tree):
    models = tree.root / "decision-models" / "vllm-sr"
    edit(
        models / "d3-flash.yaml",
        lambda doc: doc["serving"]["amd"]["validated_on"].append("mi355x"),
    )
    edit(
        models / "d3-edge.yaml",
        lambda doc: (
            doc["meta"]["hardware"].update(nvidia="verified"),
            doc["serving"]["nvidia"].pop("validated_on", None),
        ),
    )
    problems = check._decision_models(tree())
    assert (
        "decision-models/vllm-sr/d3-flash: amd claims mi355x verified, but no record of a run on it is listed"
        in problems
    )
    assert (
        "decision-models/vllm-sr/d3-edge: nvidia claims gb300 verified, but no record of a run on it is listed"
        in problems
    )


def test_a_record_names_its_model_and_the_hardware_it_lists(tree):
    records = "src/model-runtime/docs/records"
    edit(
        tree.root / "decision-models" / "vllm-sr" / "d3-lite.yaml",
        lambda doc: (
            doc["records"][0]["hardware"].append("mi300x"),
            doc["records"].append(
                {
                    "source": f"{records}/rocm-d3.1-nano.md",
                    "platforms": ["amd"],
                    "hardware": ["mi300x"],
                }
            ),
        ),
    )
    problems = check._decision_models(tree())
    assert (
        f"decision-models/vllm-sr/d3-lite: record {records}/decision3-parity.md lists mi300x, but its text doesn't name it"
        in problems
    )
    assert (
        f"decision-models/vllm-sr/d3-lite: record {records}/rocm-d3.1-nano.md doesn't name d3-lite"
        in problems
    )


def test_a_judgment_set_holds_no_answer(tree):
    edit(
        tree.root / "judgments" / "guardrails" / "judgment.yaml",
        lambda doc: doc.update(sample={"model": "vllm-sr/vela3.1-fast"}),
    )
    problems = check._schemas(tree())
    assert any(
        p.startswith("judgments/guardrails/judgment.yaml: <root>: ") and "'sample'" in p
        for p in problems
    )


def test_a_record_names_hardware_only_on_the_platforms_it_lists(tree):
    edit(
        tree.root / "decision-models" / "vllm-sr" / "d3-mini.yaml",
        lambda doc: doc["records"][0].update(platforms=["cpu"]),
    )
    problems = check._decision_models(tree())
    assert any(
        "decision3-parity.md names mi325x but not its platform" in p for p in problems
    )


def test_another_providers_model_is_its_own_file_with_its_own_block(tree):
    models = tree.root / "decision-models"
    (models / "acme").mkdir()
    doc = yaml.safe_load(
        (models / "vllm-sr" / "d3-mini.yaml").read_text(encoding="utf-8")
    )
    doc["provider"] = {
        "id": "acme",
        "name": "Acme",
        "logo": "website/static/img/missing-acme.svg",
        "homepage": "https://example.com",
    }
    doc["meta"].update(provider="Acme")
    doc["model"].update(model_id="acme/d3-mini")
    (models / "acme" / "d3-mini.yaml").write_text(compose.dump(doc), encoding="utf-8")
    problems = check._decision_model_providers(tree())
    assert any("slug 'd3-mini' is also" in p for p in problems)
    assert (
        "decision-models/acme/d3-mini: provider logo website/static/img/missing-acme.svg doesn't exist"
        in problems
    )
