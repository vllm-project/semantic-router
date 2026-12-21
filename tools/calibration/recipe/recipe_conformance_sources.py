"""Recipe source discovery and deterministic live-matrix planning."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, Protocol, TypeVar

BUILT_IN_LATEST_SUBDIR = Path("built-in") / "latest"
# Where make recipes-bundles composes the recipes tree's routing recipes, under
# the repository root, and where their reports go.
RECIPE_BUNDLES_SUBDIR = Path(".agent-harness") / "recipes" / "bundles"
RECIPES_REPORT_SUBDIR = Path("recipes")
CI_SHARDS_PER_SOURCE = 3
MAX_PROBE_SHARDS = 16
# A routing question reads at most its model's first 16,384 tokens, so a longer
# text costs about as much as one of this size.
ROUTING_READ_BYTES = 65_536
PROBE_COST_BYTES = 4_096


class RecipeLike(Protocol):
    name: str
    variants: int
    entrypoints: tuple[str, ...]
    auto_entrypoints: tuple[str, ...]
    decisions: tuple[str, ...]
    signal_families: tuple[str, ...]
    algorithms: tuple[str, ...]
    plugins: tuple[str, ...]
    coverage: dict[str, Any]
    probe_shard_sizes: tuple[int, ...]


RecipeType = TypeVar("RecipeType", bound=RecipeLike)


@dataclass(frozen=True)
class RecipeSource:
    name: str
    recipes_root: Path
    report_subdir: Path
    validate_readme: bool


@dataclass(frozen=True)
class RecipeSourceInventory(Generic[RecipeType]):
    source: RecipeSource
    recipes: tuple[RecipeType, ...]


def discover_recipe_sources(
    root: Path, bundles: Path | None = None
) -> list[RecipeSource]:
    """Return live conformance sources without including release snapshots.

    bundles is the recipes tree's composed routing recipes (make recipes-bundles).
    """

    sources = [
        RecipeSource(
            name="standalone",
            recipes_root=root,
            report_subdir=Path("."),
            validate_readme=True,
        )
    ]
    built_in_latest = root / BUILT_IN_LATEST_SUBDIR
    if built_in_latest.is_dir():
        sources.append(
            RecipeSource(
                name="built-in-latest",
                recipes_root=built_in_latest,
                report_subdir=BUILT_IN_LATEST_SUBDIR,
                validate_readme=False,
            )
        )
    if bundles is not None:
        sources.append(
            RecipeSource(
                name="recipes",
                recipes_root=bundles,
                report_subdir=RECIPES_REPORT_SUBDIR,
                validate_readme=True,
            )
        )
    return sources


def discover_source_inventories(
    root: Path,
    discover_inventory: Callable[[Path], list[RecipeType]],
    bundles: Path | None = None,
) -> list[RecipeSourceInventory[RecipeType]]:
    return [
        RecipeSourceInventory(
            source=source,
            recipes=tuple(discover_inventory(source.recipes_root)),
        )
        for source in discover_recipe_sources(root, bundles)
    ]


def shard_inventory(
    inventory: list[RecipeType], shard_count: int
) -> list[list[RecipeType]]:
    if shard_count < 1:
        raise ValueError("shard count must be positive")
    shards: list[list[RecipeType]] = [[] for _ in range(shard_count)]
    weights = [0] * shard_count
    for recipe in sorted(inventory, key=lambda item: (-item.variants, item.name)):
        index = min(range(shard_count), key=lambda item: (weights[item], item))
        shards[index].append(recipe)
        weights[index] += recipe.variants
    return [shard for shard in shards if shard]


def probe_shard_count(manifest: dict[str, Any]) -> int:
    """Live CPU jobs that split one manifest's probes (evaluation.shards)."""
    evaluation = manifest.get("evaluation")
    raw = evaluation.get("shards", 1) if isinstance(evaluation, dict) else 1
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise TypeError("evaluation.shards must be an integer")
    if not 1 <= raw <= MAX_PROBE_SHARDS:
        raise ValueError(f"evaluation.shards must be between 1 and {MAX_PROBE_SHARDS}")
    return raw


def probe_cost(text_bytes: int) -> int:
    return 1 + min(text_bytes, ROUTING_READ_BYTES) // PROBE_COST_BYTES


def partition_probes(costs: list[tuple[str, int]], shard_count: int) -> list[list[str]]:
    """Split probe IDs into shards of similar serial cost, each in manifest order."""
    order = {probe_id: index for index, (probe_id, _cost) in enumerate(costs)}
    shards: list[list[str]] = [[] for _ in range(shard_count)]
    weights = [0] * shard_count
    for probe_id, cost in sorted(costs, key=lambda item: (-item[1], order[item[0]])):
        index = min(range(shard_count), key=lambda item: (weights[item], item))
        shards[index].append(probe_id)
        weights[index] += cost
    return [sorted(shard, key=order.__getitem__) for shard in shards]


def parse_probe_shard(value: str) -> tuple[int, int]:
    index, separator, count = value.strip().partition("/")
    if not separator or not index.isdigit() or not count.isdigit():
        raise ValueError(f"probe shard must look like INDEX/COUNT, got {value!r}")
    if not 0 <= int(index) < int(count):
        raise ValueError(f"probe shard index must be below its count, got {value!r}")
    return int(index), int(count)


def matrix_payload(inventory: list[RecipeType], shard_count: int) -> dict[str, Any]:
    return {
        "include": [
            {
                "shard": index,
                "recipes": ",".join(recipe.name for recipe in shard),
                "variants": sum(recipe.variants for recipe in shard),
            }
            for index, shard in enumerate(shard_inventory(inventory, shard_count))
        ]
    }


def source_matrix_payload(
    source_inventories: list[RecipeSourceInventory[RecipeType]],
    shard_count: int | None,
    repo_root: Path,
) -> dict[str, Any]:
    include: list[dict[str, Any]] = []
    for source_inventory in source_inventories:
        source = source_inventory.source
        location = {
            "recipes_root": repo_relative_path(source.recipes_root, repo_root),
            "report_dir": source.report_subdir.as_posix(),
        }
        whole = [
            recipe
            for recipe in source_inventory.recipes
            if len(recipe.probe_shard_sizes) <= 1
        ]
        if shard_count is None:
            shards = [[recipe] for recipe in sorted(whole, key=lambda item: item.name)]
        else:
            shards = shard_inventory(whole, shard_count)
        for index, shard in enumerate(shards):
            include.append(
                {
                    "source": source.name,
                    "shard": (
                        f"{source.name}-{shard[0].name}"
                        if shard_count is None
                        else f"{source.name}-{index}"
                    ),
                    "recipes": ",".join(recipe.name for recipe in shard),
                    "probe_shard": "",
                    "variants": sum(recipe.variants for recipe in shard),
                    **location,
                }
            )
        for recipe in sorted(source_inventory.recipes, key=lambda item: item.name):
            sizes = recipe.probe_shard_sizes
            if len(sizes) <= 1:
                continue
            for index, size in enumerate(sizes):
                include.append(
                    {
                        "source": source.name,
                        "shard": f"{source.name}-{recipe.name}-{index}",
                        "recipes": recipe.name,
                        "probe_shard": f"{index}/{len(sizes)}",
                        "variants": size,
                        **location,
                    }
                )
    return {"include": include}


def render_source_rows(
    source_inventories: list[RecipeSourceInventory[RecipeType]],
    repo_root: Path,
    output_format: str,
) -> str:
    rows = [
        {
            "source": source_inventory.source.name,
            "recipes_root": repo_relative_path(
                source_inventory.source.recipes_root, repo_root
            ),
            "report_dir": source_inventory.source.report_subdir.as_posix(),
            "recipes": ",".join(recipe.name for recipe in source_inventory.recipes),
        }
        for source_inventory in source_inventories
    ]
    if output_format == "json":
        return json.dumps(rows, indent=2)
    return "\n".join(
        "|".join(
            (
                row["source"],
                row["recipes_root"],
                row["report_dir"],
                row["recipes"],
            )
        )
        for row in rows
    )


def repo_relative_path(path: Path, repo_root: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(repo_root).as_posix()
    except ValueError:
        return resolved.as_posix()
