"""A routing recipe as the cold start's template (sub-issue-8 §2.1 `template`).

The template is one of vLLM-SR's routing recipes (recipes/routing/<id>) under
a recommendation style. Its decisions are the lanes recipe-lab observes and
profiles. Its models come from groups: the levels its decisions start at or
climb (fast, strong, max, ...) and its pools (vision). A binding fills each
group with an ordered list of models, and the recipes' own composer,
recipes/tools/compose.py, writes the config, the path the Dashboard's recipe
setup takes (cli/recipe_setup.py RecipeSource.compose).
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

from recipe_lab.core.contract import ContractError

RECIPES_ROOT_ENV = "RECIPE_LAB_RECIPES_ROOT"
# tools/recipe-lab/recipe_lab/authoring/ -> the repository's recipes/.
CHECKOUT_RECIPES_ROOT = Path(__file__).resolve().parents[4] / "recipes"
COMPOSER = Path("tools") / "compose.py"
# Fields the composer writes for a catalog model's transport; a bound model's
# own provider entry supplies them.
TRANSPORT_FIELDS = (
    "catalog",
    "backend_refs",
    "api_format",
    "provider_model_id",
    "prompt_cache",
)
PROTOCOLS = {
    "chat_completions": "chat",
    "responses": "responses",
    "messages": "messages",
}
_COMPOSERS: dict[Path, Any] = {}


def recipes_root(explicit: str | Path | None = None) -> Path:
    """The recipes tree: --recipes-root, else RECIPE_LAB_RECIPES_ROOT, else the checkout's."""
    root = Path(explicit or os.environ.get(RECIPES_ROOT_ENV) or CHECKOUT_RECIPES_ROOT)
    if not (root / COMPOSER).is_file():
        raise ContractError(
            f"no recipes composer at {root / COMPOSER}; pass --recipes-root (the "
            "repository's recipes/ or the vllm-sr package's cli/recipe_assets/recipes)"
        )
    return root.resolve()


def composer(root: Path) -> Any:
    """recipes/tools/compose.py of root, loaded once."""
    if root not in _COMPOSERS:
        name = (
            f"recipe_lab_compose_{hashlib.sha256(str(root).encode()).hexdigest()[:12]}"
        )
        spec = importlib.util.spec_from_file_location(name, root / COMPOSER)
        module = importlib.util.module_from_spec(spec)
        # Its dataclasses look their module up while it loads, as an import would.
        sys.modules[name] = module
        spec.loader.exec_module(module)
        _COMPOSERS[root] = module
    return _COMPOSERS[root]


def tree(root: Path) -> Any:
    module = composer(root)
    return module.Recipes(root=root)


def _requirement(needs: dict[str, Any]) -> dict[str, Any]:
    """A composer step's needs as a capability requirement (capability_satisfied)."""
    return {
        "capabilities": tuple(name for name in ("tools", "vision") if needs.get(name)),
        "min_context_window": needs.get("context_window"),
    }


def _union(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    window = [
        w
        for w in (left.get("min_context_window"), right.get("min_context_window"))
        if w
    ]
    return {
        "capabilities": tuple(
            sorted(
                set(left.get("capabilities") or ())
                | set(right.get("capabilities") or ())
            )
        ),
        "min_context_window": max(window) if window else None,
    }


def _digest(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return "sha256:" + digest.hexdigest()


def template_info(
    *, recipe: str, style: str | None = None, root: str | Path | None = None
) -> dict[str, Any]:
    """The template's lanes and groups.

    Returns ``{"recipe", "style", "version", "sha256", "recipes_root", "lanes":
    {decision: {"immediate", "minimum_candidates", "groups", "requirement"}},
    "groups": {group: {"kind", "positions", "recommended", "requirement",
    "lanes"}}}``. An ``immediate`` lane answers without a model. A group's
    ``positions`` are the slots the recipe reads from it (strong and strong.1
    are two); binding fewer models reuses the last.
    """
    root = recipes_root(root)
    recipes = tree(root)
    try:
        header = recipes.recipe(recipe)
        style = style or header["packs"]["default"]
        plan = recipes.setup(recipe, style)
    except ValueError as exc:
        raise ContractError(f"template {recipe!r}: {exc}") from exc
    parse_slot = composer(root).parse_slot
    lanes: dict[str, dict[str, Any]] = {}
    groups: dict[str, dict[str, Any]] = {}

    def group(name: str, kind: str, recommended: list[str]) -> dict[str, Any]:
        return groups.setdefault(
            name,
            {
                "kind": kind,
                "positions": 0,
                "recommended": recommended,
                "requirement": {"capabilities": (), "min_context_window": None},
                "lanes": [],
            },
        )

    for decision in plan["decisions"]:
        requirement = {"capabilities": (), "min_context_window": None}
        names: list[str] = []
        for step in decision["steps"]:
            need = _requirement(step.get("needs") or {})
            requirement = _union(requirement, need)
            if step.get("pool"):
                entry = group(
                    step["pool"], "pool", list(plan["pools"].get(step["pool"], []))
                )
                entry["positions"] = max(entry["positions"], 1)
                touched = [(step["pool"], entry)]
            else:
                touched = []
                for slot in step["slots"]:
                    level, index = parse_slot(slot)
                    entry = group(level, "level", list(plan["levels"].get(level, [])))
                    entry["positions"] = max(entry["positions"], index + 1)
                    touched.append((level, entry))
            for name, entry in touched:
                entry["requirement"] = _union(entry["requirement"], need)
                if decision["name"] not in entry["lanes"]:
                    entry["lanes"].append(decision["name"])
                if name not in names:
                    names.append(name)
        lanes[decision["name"]] = {
            "immediate": decision["answers_itself"],
            "minimum_candidates": 0 if decision["answers_itself"] else 1,
            "groups": names,
            "requirement": requirement,
        }
    if not lanes:
        raise ContractError(f"template {recipe!r} declares no decisions")
    return {
        "recipe": recipe,
        "style": style,
        "version": plan["version"],
        "sha256": _digest(
            [
                root / "routing" / recipe / "recipe.yaml",
                root / "packs" / f"{style}.yaml",
            ]
        ),
        "recipes_root": str(root),
        "lanes": lanes,
        "groups": groups,
    }


def transport_card(card):
    """Only the inputs that determine how the composer binds a model."""
    refs = card.get("backend_refs")
    first = refs[0] if isinstance(refs, list) and refs else None
    return {
        "name": card.get("name"),
        "api_format": card.get("api_format"),
        "backend_refs": [
            {"provider": first.get("provider") if isinstance(first, dict) else None}
        ],
    }


def compose_bound(
    template: dict[str, Any],
    bindings: dict[str, list[str]],
    providers: list[dict[str, Any]],
    *,
    decision_model: str | None = None,
    platform: str | None = "cpu",
    starts: dict[str, dict[str, str]] | None = None,
    source=None,
) -> dict[str, Any]:
    """The template composed with each group bound to its models, in order.

    ``providers`` are the bound models' own ``providers.models`` entries: they
    give every endpoint and credential; the composer gives the routing. A
    group left out has its ladder steps skipped, as in the recipe setup.
    Raises ContractError for an unknown group, an unbound model or a decision
    left with no model.
    """
    root = Path(template["recipes_root"])
    recipes = source or tree(root)
    entries = {entry["name"]: entry for entry in providers}
    unknown = sorted(set(bindings) - set(template["groups"]))
    if unknown:
        raise ContractError(f"the template has no group {', '.join(unknown)}")
    missing = sorted({m for names in bindings.values() for m in names} - set(entries))
    if missing:
        raise ContractError(
            "bound models are not in the provider config: " + ", ".join(missing)
        )
    recipe = copy.deepcopy(recipes.recipe(template["recipe"]))
    for name, start in (starts or {}).items():
        before = recipe["bindings"].get(name) or {}
        if (
            not before.get("start")
            or set(start) - {"start", "effort"}
            or start.get("start") not in bindings
        ):
            raise ContractError("invalid starting step for a bound decision")
        recipe["bindings"][name] = {
            **{k: v for k, v in before.items() if k != "effort"},
            **start,
        }
    style = copy.deepcopy(recipes.style(template["style"]))
    style.update(
        id=f"{template['style']}-bound",
        levels={},
        pools={},
        models={},
        recipes={},
        providers={},
    )
    for name, models in bindings.items():
        if not models:
            continue
        kind = template["groups"][name]["kind"]
        style["pools" if kind == "pool" else "levels"][name] = list(models)
        for model in models:
            entry = transport_card(entries[model])
            backend = entry["backend_refs"][0]
            style["models"][model] = {
                "provider": backend.get("provider") or "vllm",
                "protocol": PROTOCOLS.get(entry.get("api_format"), "chat"),
            }
    parse_slot = composer(root).parse_slot
    recipe["ladder"] = [
        step
        for step in recipe.get("ladder") or []
        if style["levels"].get(parse_slot(step["model"])[0])
    ]
    derived = copy.copy(recipes)
    # The composer's cached recipes and styles, with the bound copies.
    vars(derived).update(
        routing={**recipes.routing, recipe["id"]: recipe},
        styles={**recipes.styles, style["id"]: style},
    )
    try:
        config = derived.compose(
            template["recipe"], style["id"], decision_model, platform
        )
    except ValueError as exc:
        raise ContractError(f"composing {template['recipe']}: {exc}") from exc
    section = config.setdefault("providers", {})
    section["models"] = [
        {
            **{k: v for k, v in composed.items() if k not in TRANSPORT_FIELDS},
            **copy.deepcopy(entries[composed["name"]]),
        }
        for composed in section.get("models") or []
    ]
    names = [model["name"] for model in section["models"]]
    if (section.get("defaults") or {}).get("model") not in names and names:
        section.setdefault("defaults", {})["model"] = names[0]
    for decision in (config.get("recipes") or [{}])[0].get("decisions") or []:
        if template["lanes"].get(decision["name"], {}).get("immediate"):
            continue
        if not decision.get("modelRefs"):
            raise ContractError(f"decision {decision['name']!r} is left with no model")
    return config


def into_provider_config(
    providers: dict[str, Any], composed: dict[str, Any], model_name: str
) -> dict[str, Any]:
    """The provider config serving the composed recipe.

    Its listeners, global settings and models stay as authored; a bound model
    gains the composer's routing fields it does not set. The recipe, its
    entrypoints (``model_name`` added to the recipe's) and the global settings
    the provider config omits, such as the decision model, come from the
    composer.
    """
    candidate = copy.deepcopy(providers)
    candidate.setdefault("version", composed.get("version"))
    routed = {model["name"]: model for model in composed["providers"]["models"]}
    section = candidate.setdefault("providers", {})
    section["models"] = [
        {**routed[model["name"]], **model} if model.get("name") in routed else model
        for model in section.get("models") or []
    ]
    # Updating a draft must not discard independent recipes or entrypoints.
    other_recipes = [
        r
        for r in candidate.get("recipes", [])
        if r["name"] != composed["recipes"][0]["name"]
    ]
    candidate["recipes"] = [*copy.deepcopy(composed["recipes"]), *other_recipes]
    entrypoints = copy.deepcopy(composed.get("entrypoints") or [])
    recipe = composed["recipes"][0]["name"]
    for entrypoint in entrypoints:
        if (
            entrypoint.get("recipe") == recipe
            and model_name not in entrypoint["model_names"]
        ):
            entrypoint["model_names"] = [*entrypoint["model_names"], model_name]
            break
    others = [e for e in candidate.get("entrypoints", []) if e["recipe"] != recipe]
    aliases = {n for e in entrypoints for n in e["model_names"]}
    if any(aliases.intersection(e["model_names"]) for e in others):
        raise ContractError("composed recipe would replace an existing public alias")
    if any(e.get("default") for e in others):
        for e in entrypoints:
            e.pop("default", None)
    candidate["entrypoints"] = [*entrypoints, *others]

    def fill_missing(
        target: dict[str, Any], defaults: dict[str, Any], path: tuple[str, ...] = ()
    ) -> None:
        for key, value in defaults.items():
            if key not in target:
                target[key] = copy.deepcopy(value)
            elif (
                path != ("model_catalog", "deployments")
                and isinstance(target[key], dict)
                and isinstance(value, dict)
            ):
                # Match the Router's whole-entry deployment overrides. A remote
                # endpoint cannot inherit a local runtime's device or artifact.
                fill_missing(target[key], value, (*path, key))

    fill_missing(candidate.setdefault("global", {}), composed.get("global") or {})
    if not candidate.get("listeners") and composed.get("listeners"):
        candidate["listeners"] = copy.deepcopy(composed["listeners"])
    return candidate


def render(template: dict[str, Any], config: dict[str, Any]) -> str:
    """The config as the recipes' composer writes it."""
    return composer(Path(template["recipes_root"])).render(config)
