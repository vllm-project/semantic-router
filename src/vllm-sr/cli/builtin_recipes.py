"""Offline discovery and export of the packaged routing recipe bundles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cli.model_bundle import MODEL_BUNDLE_FILES
from cli.model_catalog import (
    DEFAULT_CHANNEL,
    _load_asset_yaml,
    _model_assets_root,
    load_model_catalog,
)
from cli.retired_recipes import retired_name_message


def _bundle(name: str, version: str):
    catalog = load_model_catalog(version)
    asset = catalog.assets.get(name)
    if asset is None:
        raise ValueError(
            retired_name_message(name)
            or f"Unknown built-in bundle '{name}'; run recipe builtin list"
        )
    document = _load_asset_yaml(version, asset)
    return asset, document, _model_assets_root().joinpath(version, asset["bundle"])


def _requires_backend(decision: dict[str, Any]) -> bool:
    return not any(
        plugin.get("type") == "fast_response" for plugin in decision.get("plugins", [])
    )


def _decision_requirements(decision: dict[str, Any]) -> dict[str, Any]:
    requires_backend = _requires_backend(decision)
    algorithm = decision.get("algorithm", {})
    return {
        "name": decision["name"],
        "description": decision.get("description", ""),
        "algorithm": algorithm.get("type", "static") if requires_backend else None,
        "minimum_candidates": (
            algorithm.get("minimum_candidates", 1) if requires_backend else 0
        ),
    }


def list_builtin_recipes(version: str = DEFAULT_CHANNEL) -> dict[str, Any]:
    catalog = load_model_catalog(version)
    bundles = []
    for name in catalog.assets:
        asset, document, _ = _bundle(name, version)
        bundles.append(
            {
                "name": name,
                "sha256": asset["sha256"],
                "files": list(MODEL_BUNDLE_FILES),
                "recipes": [
                    {
                        "name": recipe["name"],
                        "description": recipe.get("description", ""),
                        "decisions": [
                            _decision_requirements(decision)
                            for decision in recipe.get("decisions", [])
                        ],
                    }
                    for recipe in document.get("recipes", [])
                ],
            }
        )
    return {"catalog_version": version, "bundles": bundles}


def export_builtin_bundle(
    name: str, output: Path, version: str = DEFAULT_CHANNEL
) -> dict[str, Any]:
    asset, _, resource = _bundle(name, version)
    # Export the verified five-file package verbatim, including sibling recipe
    # scopes.
    contents = {
        filename: resource.joinpath(filename).read_bytes()
        for filename in MODEL_BUNDLE_FILES
    }
    if output.exists():
        raise ValueError(f"Output directory already exists: {output}")
    output.mkdir(parents=True)
    for filename, content in contents.items():
        (output / filename).write_bytes(content)
    return {
        "bundle": name,
        "catalog_version": version,
        "sha256": asset["sha256"],
        "output_dir": str(output.resolve()),
        "files": list(MODEL_BUNDLE_FILES),
    }
