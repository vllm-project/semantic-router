"""Start a routing recipe before any of its models is connected.

`vllm-sr serve --recipe <id|link>` composes the recipe with its style's
recommended models as placeholders: each keeps its name and its catalog facts,
and has no transport and no key. The Router runs that config, so its routing
preview works, and it refuses every request until the Dashboard binds live
models and activates the recipe.

The Router refuses a setup block in its config, so the setup is a marker beside
the runtime config, as a pending activation is. The Dashboard's half is
dashboard/backend/recipesetup; this module also answers the Dashboard's
`describe` and `compose` requests through cli.recipe_setup_json.
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path
from typing import Any

import yaml

from cli import recipe_link

MARKER_SUFFIX = ".recipe-setup.json"
DOCUMENT_SCHEMA = "vllm-sr/recipe-setup/v1"
AUTO_MODEL = "vllm-sr/auto"
RECIPE_ASSETS = ("metadata.yaml", "recipe.dsl", "probes.yaml", "README.md")
# The style's protocol names, by the API format a connection serves a model in.
STYLE_PROTOCOLS = {
    "chat_completions": "chat",
    "responses": "responses",
    "messages": "messages",
}
FACT_FIELDS = (
    "display_name",
    "context_window_size",
    "max_output_tokens",
    "capabilities",
    "modalities",
)


@dataclass(frozen=True)
class RecipeSetup:
    """What `serve --recipe` resolved: the recipe and its link's choices, never
    an endpoint or a key. The marker holds it for the Dashboard; the resolver's
    notes, such as a renamed recipe's, are said once and not kept."""

    recipe: str
    title: str = ""
    version: str = ""
    style: str = ""
    decision_model: str = ""
    platform: str = ""
    hardware: str = ""
    harness: str = ""
    link: str = ""
    created_at: str = ""
    decisions: int = 0
    exempt: int = 0
    notes: tuple[str, ...] = field(default=(), compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            key: value
            for key, value in asdict(self).items()
            if key != "notes" and value not in ("", None)
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RecipeSetup:
        known = {
            field: data[field] for field in cls.__dataclass_fields__ if field in data
        }
        return cls(**known)


def marker_file(runtime_config: str | Path) -> Path:
    """runtime-config.yaml -> runtime-config.recipe-setup.json."""
    return Path(runtime_config).with_suffix(MARKER_SUFFIX)


def write_marker(runtime_config: str | Path, setup: RecipeSetup) -> None:
    target = marker_file(runtime_config)
    staged = target.with_name(f".{target.name}.tmp")
    staged.write_text(json.dumps(setup.to_dict(), indent=2), encoding="utf-8")
    os.chmod(staged, 0o644)
    os.replace(staged, target)


def read_marker(runtime_config: str | Path) -> RecipeSetup | None:
    try:
        data = json.loads(marker_file(runtime_config).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None
    if not isinstance(data, dict) or not data.get("recipe"):
        return None
    return RecipeSetup.from_dict(data)


def clear_marker(runtime_config: str | Path) -> None:
    marker_file(runtime_config).unlink(missing_ok=True)


def has_bound_model(config: dict[str, Any]) -> bool:
    """Whether a model of the config has a transport: what `vllm-sr connect`
    counts as bound. A recipe whose models are all placeholders awaits setup."""
    models = (config.get("providers") or {}).get("models") or []
    return any(
        isinstance(model, dict)
        and (model.get("backend_refs") or model.get("deployment"))
        for model in models
    )


def card_facts(card: dict[str, Any] | None) -> dict[str, Any]:
    """A catalog card's facts, as a config entry declares them."""
    if not card:
        return {}
    limits = card.get("limits") or {}
    facts = {
        "display_name": card.get("display_name"),
        "context_window_size": limits.get("context_window_size"),
        "max_output_tokens": limits.get("max_output_tokens"),
        "capabilities": list(card.get("capabilities") or []),
        "modalities": copy.deepcopy(card.get("modalities")) or None,
    }
    return {key: value for key, value in facts.items() if value}


def placeholder_config(
    config: dict[str, Any], cards: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """The config with every model that has a transport replaced by a placeholder
    of the same name: its card's facts, so the Router can route to it, and
    nothing that reaches a backend."""
    placeholders = copy.deepcopy(config)
    models = (placeholders.get("providers") or {}).get("models") or []
    for index, model in enumerate(models):
        if not isinstance(model, dict) or not model.get("backend_refs"):
            continue
        models[index] = {
            "name": model["name"],
            **card_facts(cards.get(model.get("catalog") or model["name"])),
        }
    return placeholders


class RecipeSource:
    """The recipes this vllm-sr carries, through connect's resolver (links,
    versions, platforms) and the recipes' own composer (setup and binding)."""

    def __init__(self, catalog: recipe_link.RecipeCatalog | None = None):
        self._catalog = catalog

    @cached_property
    def catalog(self) -> recipe_link.RecipeCatalog:
        return self._catalog or recipe_link.RecipeCatalog.find()

    @property
    def composer(self) -> Any:
        return self.catalog.composer

    @cached_property
    def tree(self) -> Any:
        return self.composer.default()

    def resolve(
        self,
        reference: str,
        *,
        platform: str | None = None,
        decision_model: str | None = None,
        style: str | None = None,
    ) -> RecipeSetup:
        """A reference made concrete; raises recipe_link.RecipeError for a terminal."""
        selection = recipe_link.parse(reference)
        decision_model = decision_model or selection.decision_model
        if not decision_model and selection.recipe in self.catalog.recipes:
            decision_model = self.tree.default_decision_model(
                selection.recipe,
                self._taxonomy_platform(platform or "")
                or self.catalog.hardware.get(selection.hardware or ""),
            )
        resolved = recipe_link.resolve(
            selection,
            catalog=self.catalog,
            platform=platform,
            decision_model=decision_model,
            style=style,
            compose=False,
        )
        recipe = self.tree.recipe(resolved.recipe)
        decisions = self.setup_decisions(resolved.recipe, resolved.style)
        exempt = sum(1 for decision in decisions if decision["answers_itself"])
        return RecipeSetup(
            recipe=resolved.recipe,
            title=recipe.get("title", resolved.recipe),
            version=resolved.version,
            style=resolved.style,
            decision_model=resolved.decision_model,
            platform=resolved.platform or "",
            hardware=selection.hardware or "",
            link=resolved.selection.url if selection.link else "",
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            decisions=len(decisions) - exempt,
            exempt=exempt,
            notes=tuple(resolved.notes),
        )

    def setup_decisions(self, recipe: str, style: str) -> list[dict[str, Any]]:
        return self.tree.setup(recipe, style)["decisions"]

    def _taxonomy_platform(self, platform: str) -> str | None:
        return recipe_link.TAXONOMY_PLATFORMS.get(platform) if platform else None

    def placeholders(self, setup: RecipeSetup) -> dict[str, Any]:
        """The recipe composed with its style's recommendations as placeholders."""
        config = self.tree.compose(
            setup.recipe,
            setup.style or None,
            setup.decision_model or None,
            self._taxonomy_platform(setup.platform),
        )
        return placeholder_config(config, self.tree.catalog.models)

    def assets(self, recipe: str) -> dict[str, bytes] | None:
        """The recipe's other managed files when it ships every one, so Probes
        has its probes; else None, and the config stands alone."""
        directory = self.catalog.root / "routing" / recipe
        if not all((directory / name).is_file() for name in RECIPE_ASSETS):
            return None
        return {name: (directory / name).read_bytes() for name in RECIPE_ASSETS}

    def document(self, setup: RecipeSetup, style: str | None = None) -> dict[str, Any]:
        """What the Dashboard's setup binds, for a style: each level and pool with
        the style's recommendation for each position, and each decision with
        the steps it takes its models from."""
        tree = self.tree
        recipe = tree.recipe(setup.recipe)
        style = style or setup.style or recipe["packs"]["default"]
        plan = tree.setup(setup.recipe, style)
        style_doc = tree.style(style)
        groups = _groups(tree, recipe, style_doc, plan)
        decisions = [
            _decision(recipe, decision, groups) for decision in plan["decisions"]
        ]
        return {
            "schema": DOCUMENT_SCHEMA,
            "recipe": {
                "id": recipe["id"],
                "title": recipe.get("title", recipe["id"]),
                "summary": recipe.get("summary", ""),
                "description": recipe.get("description", ""),
                "version": recipe.get("version", setup.version),
                "entrypoint": recipe["entrypoint"],
                "model_names": [recipe["entrypoint"], AUTO_MODEL],
            },
            "selection": replace(setup, style=style).to_dict(),
            "styles": _styles(tree, recipe),
            "groups": [group for group in groups.values() if group["positions"]],
            "decisions": decisions,
            "harnesses": _harnesses(tree),
        }

    def compose(
        self, setup: RecipeSetup, style: str, groups: dict[str, list[dict[str, Any]]]
    ) -> dict[str, Any]:
        """The recipe composed with each group's live models, in order; a level
        with none has its ladder steps skipped. Raises ValueError for a decision
        left with no model."""
        tree = self.tree
        recipe = copy.deepcopy(tree.recipe(setup.recipe))
        base = tree.style(style)
        level_ids = {level["id"] for level in tree.taxonomy.get("levels") or []}
        pool_ids = set((base.get("pools") or {}).keys())
        bound: dict[str, dict[str, Any]] = {}
        effective = copy.deepcopy(base)
        effective.update(
            id=f"{style}-bound",
            levels={},
            pools={},
            models={},
            recipes={},
            providers={},
        )
        for group, models in groups.items():
            names = [model["name"] for model in models]
            pool = _pool_of_group(group, pool_ids, level_ids)
            if pool:
                effective["pools"][pool] = names
            else:
                effective["levels"][group] = names
            for model in models:
                bound[model["name"]] = model
                effective["models"][model["name"]] = {
                    "provider": model["provider"],
                    "protocol": STYLE_PROTOCOLS.get(model["api_format"], "chat"),
                }
        recipe["ladder"] = [
            step
            for step in recipe["ladder"]
            if effective["levels"].get(self.composer.parse_slot(step["model"])[0])
        ]
        derived = copy.copy(tree)
        derived.__dict__["routing"] = {**tree.routing, recipe["id"]: recipe}
        derived.__dict__["styles"] = {**tree.styles, effective["id"]: effective}
        config = derived.compose(
            setup.recipe,
            effective["id"],
            setup.decision_model or None,
            self._taxonomy_platform(setup.platform),
        )
        providers = config.setdefault("providers", {})
        providers["models"] = [
            _bound_entry(model, bound[model["name"]])
            for model in providers.get("models") or []
        ]
        names = [model["name"] for model in providers["models"]]
        if (providers.get("defaults") or {}).get("model") not in names and names:
            providers.setdefault("defaults", {})["model"] = names[0]
        publish_without_model_names(config)
        keep_where_the_ladder_has_one_rung(config)
        for decision in (config.get("recipes") or [{}])[0].get("decisions") or []:
            answers_itself = any(
                plugin.get("type") == "fast_response"
                for plugin in decision.get("plugins") or []
            )
            if not answers_itself and not decision.get("modelRefs"):
                raise ValueError(
                    f"Decision '{decision['name']}' has no live model; bind one before activating"
                )
        return config

    def render(self, config: dict[str, Any]) -> str:
        return self.catalog.render(config)


def publish_without_model_names(config: dict[str, Any]) -> None:
    """Leave out of each entrypoint the names a model takes, as its name or as
    its id at its source. The Router refuses an entrypoint name that is already
    a model's, and a source may serve a model called vllm-sr/auto. Raises
    ValueError when an entrypoint would be left with no name."""
    taken = {
        name
        for model in (config.get("providers") or {}).get("models") or []
        for name in (model.get("name"), model.get("provider_model_id"))
        if name
    }
    for entrypoint in config.get("entrypoints") or []:
        names = entrypoint.get("model_names") or []
        kept = [name for name in names if name not in taken]
        if names and not kept:
            raise ValueError(
                f"Every name the recipe is published under ({', '.join(names)}) is also "
                "the name of a model at your sources; bind other models, or connect the "
                "source again under another name"
            )
        entrypoint["model_names"] = kept


MOVES_ALONG_THE_LADDER = ("up", "down", "next_model")
RUNGS_A_MOVE_NEEDS = 2


def keep_where_the_ladder_has_one_rung(config: dict[str, Any]) -> list[str]:
    """A decision that moves up, down or to the next model needs a ladder of two
    rungs or more, which the Router checks. Bound to one model at one reasoning
    setting, the ladder has one rung, so such a decision keeps that model
    instead. Returns the decisions changed."""
    kept = []
    for recipe in config.get("recipes") or []:
        for decision in recipe.get("decisions") or []:
            retention = decision.get("retention") or {}
            if retention.get("move") not in MOVES_ALONG_THE_LADDER:
                continue
            rungs = {ref.get("rung", 0) for ref in decision.get("modelRefs") or []}
            if len(rungs) < RUNGS_A_MOVE_NEEDS:
                retention["move"] = "keep"
                kept.append(decision["name"])
    return kept


def published_names(config: dict[str, Any], recipe: str) -> list[str]:
    """The names a config publishes a recipe under."""
    return [
        name
        for entrypoint in config.get("entrypoints") or []
        if isinstance(entrypoint, dict) and entrypoint.get("recipe") == recipe
        for name in entrypoint.get("model_names") or []
    ]


def _group_of_pool(pool: str, level_ids: set[str]) -> str:
    """A pool's group id: the pool's own, prefixed when a level has its name."""
    return f"pool-{pool}" if pool in level_ids else pool


def _pool_of_group(group: str, pool_ids: set[str], level_ids: set[str]) -> str | None:
    """The pool a group id names, or None for a level."""
    if group in pool_ids and group not in level_ids:
        return group
    name = group.removeprefix("pool-")
    return name if group.startswith("pool-") and name in pool_ids else None


def _recommendation(
    tree: Any, style_doc: dict[str, Any], model: str | None
) -> dict[str, Any]:
    if not model:
        return {}
    spec = (style_doc.get("models") or {}).get(model) or {}
    card = tree.catalog.models.get(model)
    recommendation: dict[str, Any] = {"model": model}
    facts = card_facts(card)
    if facts:
        recommendation["facts"] = facts
        recommendation["display_name"] = facts.get("display_name", model)
    for key in ("provider", "protocol"):
        if spec.get(key):
            recommendation[key] = spec[key]
    if spec.get("hf_id"):
        recommendation["serve"] = {
            key: value
            for key, value in {
                "hf_id": spec["hf_id"],
                "port": spec.get("port"),
                "command": spec.get("serve"),
                "link": f"https://recipes.vllm.ai/{spec['hf_id']}",
            }.items()
            if value
        }
    return recommendation


def _needs(raw: dict[str, Any]) -> dict[str, Any]:
    needs = {
        "tools": bool(raw.get("tools")),
        "image_input": bool(raw.get("vision") or raw.get("image_input")),
        "context_window": int(raw.get("context_window") or 0),
    }
    return {key: value for key, value in needs.items() if value}


def _union(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    merged = dict(left)
    for key, value in right.items():
        merged[key] = (
            max(merged.get(key, 0), value)
            if key == "context_window"
            else (merged.get(key) or value)
        )
    return merged


def _groups(
    tree: Any, recipe: dict[str, Any], style_doc: dict[str, Any], plan: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """The levels in the taxonomy's order, then the pools, each with as many
    positions as the style recommends or the recipe's steps name."""
    titles = {
        level["id"]: level.get("title", level["id"])
        for level in tree.taxonomy.get("levels") or []
    }
    levels: dict[str, list[str]] = plan.get("levels") or {}
    pools: dict[str, list[str]] = plan.get("pools") or {}
    referenced: dict[str, int] = {}
    needs: dict[str, dict[str, Any]] = {}
    for decision in plan["decisions"]:
        for step in decision["steps"]:
            if step.get("pool"):
                group = _group_of_pool(step["pool"], set(titles))
                referenced[group] = max(
                    referenced.get(group, 0), len(pools.get(step["pool"]) or [])
                )
            else:
                group = step["level"]
                top = max(_slot_index(slot) for slot in step["slots"])
                referenced[group] = max(referenced.get(group, 0), top + 1)
            needs[group] = _union(needs.get(group, {}), _needs(step.get("needs") or {}))
    groups: dict[str, dict[str, Any]] = {}
    ordered = [level for level in titles if level in referenced] + [
        level for level in levels if level in referenced and level not in titles
    ]
    for level in ordered:
        recommended = levels.get(level) or []
        count = max(len(recommended), referenced[level])
        groups[level] = {
            "id": level,
            "kind": "level",
            "title": titles.get(level, level.title()),
            "positions": [
                _recommendation(
                    tree,
                    style_doc,
                    recommended[index] if index < len(recommended) else None,
                )
                for index in range(count)
            ],
            "needs": needs.get(level, {}),
        }
    for pool, recommended in pools.items():
        group = _group_of_pool(pool, set(titles))
        if group not in referenced:
            continue
        groups[group] = {
            "id": group,
            "kind": "pool",
            "title": pool.replace("-", " ").title(),
            "positions": [
                _recommendation(tree, style_doc, model) for model in recommended
            ],
            "needs": needs.get(group, {}),
        }
    return groups


def _slot_index(slot: str) -> int:
    _, _, index = slot.partition(".")
    return int(index) if index else 0


def _decision(
    recipe: dict[str, Any], decision: dict[str, Any], groups: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    binding = decision.get("binding") or {}
    authored = next(
        (
            item
            for item in recipe["recipe"]["decisions"]
            if item["name"] == decision["name"]
        ),
        {},
    )
    minimum = ((authored.get("algorithm") or {}).get("minimum_candidates")) or 1
    if decision.get("answers_itself"):
        kind = "blocks"
    elif binding.get("ladder"):
        kind = "moves"
    elif binding.get("pool"):
        kind = "pool"
    else:
        kind = "fresh"
    steps = []
    level_ids = {
        group_id for group_id, group in groups.items() if group["kind"] == "level"
    }
    for step in decision["steps"]:
        if step.get("pool"):
            group = _group_of_pool(step["pool"], level_ids)
            count = len(groups.get(group, {}).get("positions") or [])
            steps.append(
                {
                    "group": group,
                    "slots": [f"{group}.{index}" for index in range(count)],
                    "needs": _needs(step.get("needs") or {}),
                }
            )
        else:
            entry = {
                "group": step["level"],
                "slots": list(step["slots"]),
                "needs": _needs(step.get("needs") or {}),
            }
            if step.get("effort"):
                entry["effort"] = step["effort"]
            steps.append(entry)
    result = {
        "name": decision["name"],
        "description": decision.get("description", ""),
        "kind": kind,
        "steps": steps,
    }
    if minimum > 1:
        result["minimum"] = minimum
    return result


def _styles(tree: Any, recipe: dict[str, Any]) -> list[dict[str, Any]]:
    """The recipe's styles, its default first and the rest in the data's order."""
    packs = recipe.get("packs") or {}
    supported = packs.get("supported") or packs.get("validated") or list(tree.styles)
    supported = sorted(supported, key=lambda style_id: style_id != packs.get("default"))
    styles = []
    for style_id in supported:
        style = tree.styles.get(style_id)
        if style:
            styles.append(
                {
                    key: style[key]
                    for key in ("id", "title", "summary", "deployment")
                    if key in style
                }
            )
    return styles


def _harnesses(tree: Any) -> list[dict[str, Any]]:
    """The harness layer's `vllm-sr connect` commands, one per harness the
    support contract lists (Supported or Preview), in the taxonomy's order of
    the Router's harnesses, with the note on what connect writes."""
    order = list(tree.taxonomy.get("router_harnesses") or [])

    def rank(item: tuple[str, dict[str, Any]]) -> tuple[int, str]:
        router_id = item[1].get("router_id")
        return (order.index(router_id) if router_id in order else len(order), item[0])

    harnesses = []
    for harness_id, harness in sorted(tree.harnesses.items(), key=rank):
        connect = harness.get("connect") or {}
        level = tree.support_level(harness_id)
        if not connect.get("command") or level is None:
            continue
        entry: dict[str, Any] = {
            "id": harness_id,
            "title": harness.get("title", harness_id),
            "level": level,
        }
        if harness.get("router_id"):
            entry["router_id"] = harness["router_id"]
        for key in ("command", "undo", "launch"):
            if connect.get(key):
                entry[key] = connect[key]
        checks = (harness.get("support") or {}).get("checks") or {}
        if (checks.get("connect") or {}).get("note"):
            entry["note"] = checks["connect"]["note"]
        if harness.get("docs"):
            entry["docs"] = harness["docs"]
        harnesses.append(entry)
    return harnesses


def harness_list(source: RecipeSource) -> list[dict[str, Any]]:
    """Every harness `vllm-sr connect` sets up, as the setup document lists them,
    for pages that connect an agent outside a recipe's setup."""
    return _harnesses(source.tree)


TRANSPORT_FIELDS = (
    "catalog",
    "backend_refs",
    "api_format",
    "provider_model_id",
    "prompt_cache",
)


def _bound_entry(composed: dict[str, Any], model: dict[str, Any]) -> dict[str, Any]:
    """A live model as the config names and reaches it: the composer's entry,
    with its transport through the connection and its key read from the
    instance's key store."""
    entry: dict[str, Any] = {
        key: copy.deepcopy(value)
        for key, value in composed.items()
        if key not in TRANSPORT_FIELDS
    }
    entry["name"] = model["name"]
    if model.get("catalog"):
        entry["catalog"] = model["catalog"]
    entry["provider_model_id"] = model["provider_model_id"]
    if model.get("api_format") in ("responses", "messages"):
        entry["api_format"] = model["api_format"]
    facts = {
        key: value
        for key, value in (model.get("facts") or {}).items()
        if key in FACT_FIELDS and value
    }
    if not model.get("catalog"):
        entry.update(facts)
    elif facts.get("capabilities"):
        entry["capabilities"] = facts["capabilities"]
    backend: dict[str, Any] = {
        "name": "primary",
        "provider": model["provider"],
        "endpoint": model["base_url"],
    }
    if model.get("api_key_file"):
        backend["auth"] = {"api_key_file": model["api_key_file"]}
    entry["backend_refs"] = [backend]
    if model.get("api_format") == "messages":
        entry["prompt_cache"] = {"automatic": True}
    return entry


BOUND_SECTIONS = ("providers", "recipes", "entrypoints")


def bind_running_config(
    running: dict[str, Any], composed: dict[str, Any]
) -> dict[str, Any]:
    """The running config with the composed models and routes: binding changes
    only providers, recipes and entrypoints, so the listeners and the decision
    model `serve` placed stay, and the Router can hot-reload it."""
    if not running:
        return composed
    bound = copy.deepcopy(running)
    for section in BOUND_SECTIONS:
        if section in composed:
            bound[section] = copy.deepcopy(composed[section])
    return bound


def write_workspace(
    directory: Path, config: dict[str, Any], render, assets: dict[str, bytes] | None
) -> Path:
    """Write the recipe's config, and its other managed files when it has them,
    into its workspace; return the config's path."""
    directory.mkdir(parents=True, exist_ok=True)
    for name in RECIPE_ASSETS:
        path = directory / name
        if assets is None:
            path.unlink(missing_ok=True)
        else:
            _write_atomic(path, assets[name])
    config_path = directory / "config.yaml"
    _write_atomic(config_path, render(config).encode("utf-8"))
    return config_path


def _write_atomic(path: Path, data: bytes) -> None:
    staged = path.with_name(f".{path.name}.tmp")
    staged.write_bytes(data)
    os.replace(staged, path)


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as stream:
        data = yaml.safe_load(stream) or {}
    return data if isinstance(data, dict) else {}
