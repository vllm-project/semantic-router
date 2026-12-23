"""Keep the built-in virtual models aligned with the routing recipes they're composed from."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml
from cli import model_catalog
from cli.model_catalog_export import packaged_model_catalog_document

RECIPE_TOOLS = Path(__file__).resolve().parents[3] / "recipes" / "tools"
sys.path.insert(0, str(RECIPE_TOOLS))
import build  # noqa: E402
import compose  # noqa: E402


def test_virtual_models_are_the_routing_recipes_with_a_role_per_bound_slot() -> None:
    document = packaged_model_catalog_document()
    models = {model["id"]: model for model in document["models"]}
    virtual = [model for model in models.values() if model["kind"] == "virtual"]
    tree = compose.default()
    asset_root = model_catalog._model_assets_root().joinpath("latest")
    assert sorted(model["recipe"] for model in virtual) == sorted(tree.routing)
    for model in virtual:
        recipe = tree.recipe(model["recipe"])
        assert model["id"] == model["entrypoint"] == recipe["entrypoint"]
        assert model["generation"] == 1
        assert model["policy_version"] == recipe["version"]
        metadata = yaml.safe_load(
            asset_root.joinpath(model["asset"], "metadata.yaml").read_text()
        )
        assert metadata["version"] == recipe["version"]
        pools = sorted(
            {
                binding["pool"]
                for binding in recipe["bindings"].values()
                if binding.get("pool")
            }
        )
        assert [role["name"] for role in model["roles"]] == [
            *build._slots(recipe),
            *pools,
        ]
        for role in model["roles"]:
            assert role["required"] is True
            assert role["minimum_candidates"] == 1
            assert role["recommended_pool"]
            for model_id in role["recommended_pool"]:
                assert models[model_id]["kind"] == "physical"
