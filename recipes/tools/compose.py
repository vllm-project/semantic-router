#!/usr/bin/env python3
"""Compose a routing recipe and a recommendation style into a Router config.

The site's build, the CLI and CI all run this module, so a config, a page and
a check can't disagree. It needs only PyYAML.

    python3 recipes/tools/compose.py software-engineering > config.yaml
    python3 recipes/tools/compose.py business --style open-weights --decision-model d3-mini --platform amd
    python3 recipes/tools/compose.py --all --out configs/

A recipe's models are slots on its levels (``strong`` is the strong level's
first model, ``strong.1`` its second); a style names the models for each level.
Credentials appear only as secret references (``api_key_env``): which models
answer, with which keys, is the user's to set in the Dashboard or the file.
"""

from __future__ import annotations

import argparse
import copy
import sys
from dataclasses import dataclass, field
from functools import cache, cached_property
from pathlib import Path
from typing import Any

import yaml

RECIPES_ROOT = Path(__file__).resolve().parents[1]
CATALOG_ROOT = RECIPES_ROOT.parent / "config" / "catalog" / "resources"

CONFIG_VERSION = "v0.5"
LISTENER = {"name": "http-8899", "address": "0.0.0.0", "port": 8899, "timeout": "1200s"}
DECISION_DEPLOYMENT = "primary"
GPU_PLATFORMS = ("amd", "nvidia")
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
API_FORMATS = {
    "chat": "chat_completions",
    "responses": "responses",
    "messages": "messages",
}
# Agent calls run for minutes and stream; the listener's timeout would cut them off, so no model call has a total
# timeout (the idle timeout still ends a stream that stalls).
MODEL_RELIABILITY = {"total_timeout": "0s"}

# What a step's models need, for the Dashboard's checks: agents call tools and
# send long sessions; the free level only takes requests of at most 12K tokens.
STEP_NEEDS = {"tools": True, "context_window": 131072}
FREE_NEEDS = {"context_window": 16384}
POOL_NEEDS = {"vision": {"vision": True}}


def variant_ids(doc: dict[str, Any]) -> dict[str, str]:
    """A decision model's formats by variant, each with the model id that serves it; the default is the model's own."""
    return {
        name: variant.get("model_id") or doc["model"]["model_id"]
        for name, variant in doc["variants"].items()
    }


def question_types(recipe: dict[str, Any]) -> list[str]:
    """The question types a routing recipe asks its decision model, from its signals: its System One questions, and the
    turn relation and user feedback readings, which are choices. A decision model that answers them can run the recipe.
    """
    signals = recipe["recipe"].get("signals") or {}
    asked = {s["question"]["type"] for s in signals.get("systemone") or []}
    if signals.get("turn_relation") or signals.get("user_feedbacks"):
        asked.add("choice")
    return sorted(asked)


class RecipeError(ValueError):
    """A recipe, style, decision model, platform or harness that doesn't exist or doesn't fit."""


def _load(path: Path) -> Any:
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def _unknown(kind: str, value: str, known: list[str]) -> RecipeError:
    return RecipeError(f"unknown {kind} {value!r}; known: {', '.join(sorted(known))}")


def parse_slot(slot: str) -> tuple[str, int]:
    level, _, n = slot.partition(".")
    return level, int(n) if n else 0


@dataclass
class Catalog:
    """The facts the composer reads from the model catalog: each model's
    reasoning levels and modes, output limit and capabilities."""

    root: Path = CATALOG_ROOT

    @cached_property
    def models(self) -> dict[str, dict[str, Any]]:
        cards: dict[str, dict[str, Any]] = {}
        for path in sorted((self.root / "models" / "single").glob("*.yaml")):
            for card in _load(path) or []:
                cards[card["id"]] = card
        return cards

    @cached_property
    def families(self) -> dict[str, dict[str, Any]]:
        return {f["id"]: f for f in _load(self.root / "reasoning-families.yaml") or []}

    def reasoning(self, model: str) -> dict[str, Any] | None:
        family = (self.models.get(model) or {}).get("reasoning_family")
        return self.families.get(family) if family else None

    def max_output(self, model: str) -> int | None:
        return ((self.models.get(model) or {}).get("limits") or {}).get(
            "max_output_tokens"
        )

    def capabilities(self, model: str) -> list[str]:
        return list((self.models.get(model) or {}).get("capabilities") or [])

    def context_window(self, model: str) -> int | None:
        return ((self.models.get(model) or {}).get("limits") or {}).get(
            "context_window_size"
        )


@dataclass
class Recipes:
    """The recipes/ tree: its taxonomy, routing recipes, styles, decision models and harnesses."""

    root: Path = RECIPES_ROOT
    catalog: Catalog = field(default_factory=Catalog)

    @cached_property
    def taxonomy(self) -> dict[str, Any]:
        return _load(self.root / "taxonomy.yaml")

    @cached_property
    def routing(self) -> dict[str, dict[str, Any]]:
        out = {}
        for path in sorted((self.root / "routing").glob("*/recipe.yaml")):
            doc = _load(path)
            out[doc["id"]] = doc
        return out

    @cached_property
    def styles(self) -> dict[str, dict[str, Any]]:
        return {
            doc["id"]: doc
            for doc in (_load(p) for p in sorted((self.root / "packs").glob("*.yaml")))
        }

    @cached_property
    def decision_models(self) -> dict[str, dict[str, Any]]:
        out = {}
        for path in sorted((self.root / "decision-models").glob("*/*.yaml")):
            doc = _load(path)
            out[doc["meta"]["slug"]] = doc
        return out

    @cached_property
    def harnesses(self) -> dict[str, dict[str, Any]]:
        return {
            doc["id"]: doc
            for doc in (
                _load(p) for p in sorted((self.root / "harnesses").glob("*.yaml"))
            )
        }

    # Lookups, each naming the known ids when it fails.

    def recipe(self, recipe_id: str) -> dict[str, Any]:
        if recipe_id not in self.routing:
            current = self.renamed(recipe_id)
            if current:
                raise RecipeError(f"recipe {recipe_id!r} is now {current!r}")
            raise _unknown("recipe", recipe_id, list(self.routing))
        return self.routing[recipe_id]

    def renamed(self, recipe_id: str) -> str | None:
        """The current id of a recipe that recipe_id named before a rename (its previous_ids), else None."""
        return next(
            (
                rid
                for rid, recipe in self.routing.items()
                if recipe_id in (recipe.get("previous_ids") or [])
            ),
            None,
        )

    def style(self, style_id: str) -> dict[str, Any]:
        if style_id not in self.styles:
            current = self.renamed_style(style_id)
            if current:
                raise RecipeError(f"style {style_id!r} is now {current!r}")
            raise _unknown("style", style_id, list(self.styles))
        return self.styles[style_id]

    def renamed_style(self, style_id: str) -> str | None:
        """The current id of a style that style_id named before a rename (its previous_ids), else None."""
        return next(
            (
                sid
                for sid, style in self.styles.items()
                if style_id in (style.get("previous_ids") or [])
            ),
            None,
        )

    def decision_model(self, name: str) -> dict[str, Any]:
        """A decision model by its slug, or by its model id, whose name may differ from the slug in case."""
        if "/" in name:
            doc = next(
                (
                    d
                    for d in self.decision_models.values()
                    if d["model"]["model_id"] == name
                ),
                None,
            )
        else:
            doc = self.decision_models.get(name)
        if doc is None:
            raise _unknown("decision model", name, list(self.decision_models))
        return doc

    def platform(self, platform_id: str) -> dict[str, Any]:
        platforms = {p["id"]: p for p in self.taxonomy["platforms"]}
        if platform_id not in platforms:
            raise _unknown("platform", platform_id, list(platforms))
        return platforms[platform_id]

    def hardware(self, hardware_id: str) -> dict[str, Any]:
        hardware = self.taxonomy["hardware"]
        if hardware_id not in hardware:
            raise _unknown("hardware", hardware_id, list(hardware))
        return {"id": hardware_id, **hardware[hardware_id]}

    def harness(self, harness_id: str) -> dict[str, Any]:
        if harness_id not in self.harnesses:
            raise _unknown("harness", harness_id, list(self.harnesses))
        return self.harnesses[harness_id]

    def support_level(self, harness_id: str) -> str | None:
        """A harness's level under the support contract: Supported when every check is done or not applicable,
        Preview when connect and identity are done, else None (not listed)."""
        checks = self.harness(harness_id)["support"]["checks"]
        status = {
            check["id"]: (checks.get(check["id"]) or {}).get("status")
            for check in self.taxonomy["support_checks"]
        }
        if all(value in ("done", "not-applicable") for value in status.values()):
            return "supported"
        if status.get("connect") == "done" and status.get("identity") == "done":
            return "preview"
        return None

    # Binding.

    def bindings(
        self, recipe: dict[str, Any], style: dict[str, Any]
    ) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
        """A recipe's levels and pools under a style: the style's, then its adjustments for the recipe."""
        levels = copy.deepcopy(style.get("levels") or {})
        pools = copy.deepcopy(style.get("pools") or {})
        adjust = (style.get("recipes") or {}).get(recipe["id"]) or {}
        levels.update(copy.deepcopy(adjust.get("levels") or {}))
        pools.update(copy.deepcopy(adjust.get("pools") or {}))
        return levels, pools

    def default_decision_model(
        self, recipe_id: str, platform: str | None = None
    ) -> str:
        """The recipe's decision model for a platform: its GPU default on amd or nvidia, else its CPU default."""
        default = self.recipe(recipe_id)["decision_model"]["default"]
        return default["gpu" if platform in GPU_PLATFORMS else "cpu"]

    def compose(
        self,
        recipe_id: str,
        style_id: str | None = None,
        decision_model: str | None = None,
        platform: str | None = None,
    ) -> dict[str, Any]:
        """The Router config for a recipe under a style, with a decision model on a platform.

        platform None leaves the decision model's device to the Router (auto).
        """
        recipe = self.recipe(recipe_id)
        style = self.style(style_id or recipe["packs"]["default"])
        dm = self.decision_model(
            decision_model or self.default_decision_model(recipe_id, platform)
        )
        device = self.platform(platform)["device"] if platform else None
        binder = _Binder(recipe, style, self, *self.bindings(recipe, style))

        policy = copy.deepcopy(recipe["recipe"])
        for decision in policy["decisions"]:
            binder.bind(decision)
        if "no_reading" in policy and (policy["no_reading"].get("start") or {}).get(
            "decision"
        ):
            start = policy["no_reading"]["start"]
            ref = next(
                d for d in policy["decisions"] if d["name"] == start["decision"]
            )["modelRefs"][0]
            start["model"] = ref["model"]
            if ref.get("reasoning_effort"):
                start["reasoning_effort"] = ref["reasoning_effort"]

        deployment: dict[str, Any] = {
            "provider": "model_runtime",
            "artifact": dm["model"]["model_id"],
        }
        if device:
            deployment["device"] = device
        models = [binder.provider_model(m) for m in binder.used]
        fast = binder.levels.get("fast") or next(iter(binder.levels.values()))
        return {
            "version": CONFIG_VERSION,
            "listeners": [dict(LISTENER)],
            "providers": {
                "defaults": {"model": fast[0], "reasoning_effort_policy": "never"},
                "models": models,
            },
            "entrypoints": [
                {
                    "model_names": [recipe["entrypoint"], "vllm-sr/auto"],
                    "recipe": recipe["id"],
                    "default": True,
                    "reasoning_effort_policy": "always",
                }
            ],
            "recipes": [policy],
            "global": {
                "router": copy.deepcopy(recipe.get("router") or {}),
                "model_catalog": {
                    "deployments": {DECISION_DEPLOYMENT: deployment},
                    "system": {"decision_model": {"deployment": DECISION_DEPLOYMENT}},
                },
            },
        }

    def setup(self, recipe_id: str, style_id: str | None = None) -> dict[str, Any]:
        """What the Dashboard's setup binds: each decision in order with where it takes its models, each step's
        slot, effort and needs, and the style's recommended models for every slot."""
        recipe = self.recipe(recipe_id)
        style = self.style(style_id or recipe["packs"]["default"])
        binder = _Binder(recipe, style, self, *self.bindings(recipe, style))
        decisions = []
        for decision in recipe["recipe"]["decisions"]:
            name = decision["name"]
            binding = recipe["bindings"][name]
            steps = binder.binding_steps(binding)
            decisions.append(
                {
                    "name": name,
                    "description": decision.get("description", ""),
                    "binding": binding,
                    "answers_itself": not steps,
                    "steps": steps,
                }
            )
        return {
            "recipe": recipe["id"],
            "version": recipe["version"],
            "style": style["id"],
            "levels": binder.levels,
            "pools": binder.pools,
            "decisions": decisions,
        }


@dataclass
class _Binder:
    recipe: dict[str, Any]
    style: dict[str, Any]
    tree: Recipes
    levels: dict[str, list[str]]
    pools: dict[str, list[str]]
    used: list[str] = field(default_factory=list)

    @property
    def catalog(self) -> Catalog:
        return self.tree.catalog

    def model(self, slot: str) -> str:
        level, n = parse_slot(slot)
        ids = self.levels.get(level)
        if not ids:
            raise RecipeError(
                f"style {self.style['id']!r} names no model for level {level!r} ({slot})"
            )
        return ids[min(n, len(ids) - 1)]

    def effort(self, model: str, effort: str | None) -> str | None:
        """The effort model takes for effort: that effort, else the highest it lists below it, else its lowest."""
        family = self.catalog.reasoning(model)
        levels = (family or {}).get("levels") or []
        if not effort or not levels:
            return None
        if effort in levels:
            return effort
        want = EFFORTS.index(effort)
        below = [lvl for lvl in levels if lvl in EFFORTS and EFFORTS.index(lvl) <= want]
        return below[-1] if below else levels[0]

    def ref(
        self, model: str, effort: str | None, rung: int | None = None
    ) -> dict[str, Any]:
        if model not in self.used:
            self.used.append(model)
        ref: dict[str, Any] = {"model": model}
        if rung:
            ref["rung"] = rung
        if self.catalog.reasoning(model):
            # A model with a reasoning family thinks at the step's effort, or its
            # own default; without use_reasoning the Router would turn it off,
            # which a model that always reasons refuses.
            ref["use_reasoning"] = True
            clamped = self.effort(model, effort)
            if clamped:
                ref["reasoning_effort"] = clamped
        return ref

    def step_refs(
        self, step: dict[str, Any], rung: int | None = None
    ) -> list[dict[str, Any]]:
        refs: list[dict[str, Any]] = []
        for slot in [step["model"], *(step.get("failover") or [])]:
            model = self.model(slot)
            if not any(r["model"] == model for r in refs):
                refs.append(self.ref(model, step.get("effort"), rung))
        return refs

    def fresh(self, level: str, effort: str | None) -> dict[str, Any]:
        """The step a task starts at on level at effort: the level's step at that effort, else its first; a level
        without steps starts on the nearest level below that has one, else above."""
        order = [lvl["id"] for lvl in self.tree.taxonomy["levels"]]
        at = order.index(level)
        for lvl in [order[at], *reversed(order[:at]), *order[at + 1 :]]:
            steps = [
                s for s in self.recipe["ladder"] if parse_slot(s["model"])[0] == lvl
            ]
            for step in steps:
                if effort and step.get("effort") == effort:
                    return step
            if steps:
                return steps[0]
        raise RecipeError(
            f"recipe {self.recipe['id']!r} has no step to start on at {level!r}"
        )

    def refs(self, binding: dict[str, Any]) -> list[dict[str, Any]]:
        if binding.get("ladder"):
            refs: list[dict[str, Any]] = []
            placed: set[tuple[str, str | None]] = set()
            rung = 0
            for step in self.recipe["ladder"]:
                added = 0
                for ref in self.step_refs(step, rung):
                    key = (ref["model"], ref.get("reasoning_effort"))
                    if key not in placed:
                        placed.add(key)
                        refs.append(ref)
                        added += 1
                if added:
                    rung += 1
            return refs
        if binding.get("start"):
            step = self.fresh(binding["start"], binding.get("effort"))
            return self.step_refs(
                {
                    **step,
                    "failover": [
                        *(step.get("failover") or []),
                        *(binding.get("failover") or []),
                    ],
                }
            )
        if binding.get("pool"):
            pool = self.pools.get(binding["pool"])
            if not pool:
                raise RecipeError(
                    f"style {self.style['id']!r} has no pool {binding['pool']!r}"
                )
            return [self.ref(m, None) for m in pool]
        return []

    def bind(self, decision: dict[str, Any]) -> None:
        refs = self.refs(self.recipe["bindings"][decision["name"]])
        if not refs:
            return
        decision["modelRefs"] = refs
        plugins = list(decision.get("plugins") or [])
        limits = [n for n in (self.catalog.max_output(r["model"]) for r in refs) if n]
        if limits:
            plugins.append(
                {
                    "type": "request_params",
                    "configuration": {"default_max_tokens": min(limits)},
                }
            )
        if any(self.protocol(r["model"]) == "messages" for r in refs):
            plugins.append({"type": "prompt_cache", "configuration": {"enabled": True}})
        if plugins:
            decision["plugins"] = plugins
        if len(refs) > 1 and self.recipe.get("failover"):
            decision["fallback"] = {
                **copy.deepcopy(self.recipe["failover"]),
                "max_attempts": len(refs),
            }

    def protocol(self, model: str) -> str:
        return ((self.style.get("models") or {}).get(model) or {}).get(
            "protocol", "chat"
        )

    def provider_model(self, model: str) -> dict[str, Any]:
        spec = (self.style.get("models") or {}).get(model)
        if spec is None:
            raise RecipeError(
                f"style {self.style['id']!r} binds {model!r} but doesn't say how it is reached"
            )
        entry: dict[str, Any] = {
            "name": model,
            "catalog": model,
            "api_format": API_FORMATS[spec.get("protocol", "chat")],
        }
        provider = spec["provider"]
        if spec.get("port"):
            backend: dict[str, Any] = {
                "name": "local",
                "provider": provider,
                "endpoint": f"host.docker.internal:{spec['port']}",
                "protocol": "http",
            }
        else:
            backend = {"name": provider, "provider": provider}
            key = ((self.style.get("providers") or {}).get(provider) or {}).get(
                "api_key_env"
            )
            if key:
                backend["auth"] = {"api_key_env": key}
        entry["backend_refs"] = [backend]
        entry["reliability"] = dict(MODEL_RELIABILITY)
        if spec.get("protocol") == "messages":
            entry["prompt_cache"] = {"automatic": True}
        return entry

    def binding_steps(self, binding: dict[str, Any]) -> list[dict[str, Any]]:
        """A binding's steps for the Dashboard, each with its recommended models."""
        if binding.get("pool"):
            name = binding["pool"]
            return [
                {
                    "pool": name,
                    "needs": POOL_NEEDS.get(name, dict(STEP_NEEDS)),
                    "recommended": list(self.pools.get(name, [])),
                }
            ]
        if binding.get("ladder"):
            steps = self.recipe["ladder"]
        elif binding.get("start"):
            step = self.fresh(binding["start"], binding.get("effort"))
            steps = [
                {
                    **step,
                    "failover": [
                        *(step.get("failover") or []),
                        *(binding.get("failover") or []),
                    ],
                }
            ]
        else:
            return []
        out = []
        for step in steps:
            level, _ = parse_slot(step["model"])
            slots = [step["model"], *(step.get("failover") or [])]
            out.append(
                {
                    "level": level,
                    "slots": slots,
                    "effort": step.get("effort"),
                    "needs": dict(FREE_NEEDS if level == "free" else STEP_NEEDS),
                    "recommended": [self.model(s) for s in slots],
                }
            )
        return out


@cache
def default() -> Recipes:
    return Recipes()


def compose(
    recipe: str,
    style: str | None = None,
    decision_model: str | None = None,
    platform: str | None = None,
) -> dict[str, Any]:
    return default().compose(recipe, style, decision_model, platform)


def setup(recipe: str, style: str | None = None) -> dict[str, Any]:
    return default().setup(recipe, style)


def recipes() -> list[dict[str, Any]]:
    keys = (
        "id",
        "title",
        "summary",
        "category",
        "scenario",
        "version",
        "levels",
        "packs",
        "decision_model",
    )
    return [{k: r[k] for k in keys if k in r} for r in default().routing.values()]


def styles() -> list[dict[str, Any]]:
    return [
        {k: s[k] for k in ("id", "title", "summary", "deployment") if k in s}
        for s in default().styles.values()
    ]


def decision_models() -> dict[str, str]:
    return {
        slug: doc["model"]["model_id"]
        for slug, doc in default().decision_models.items()
    }


def hardware(hardware_id: str) -> dict[str, Any]:
    return default().hardware(hardware_id)


def harness(harness_id: str) -> dict[str, Any]:
    return default().harness(harness_id)


class _Dumper(yaml.SafeDumper):
    """Writes shared values out in full: the Router and recipe conformance read configs without anchors."""

    def ignore_aliases(self, data: Any) -> bool:
        return True


def dump(data: Any) -> str:
    """YAML as every recipes tool writes it."""
    return yaml.dump(
        data, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=120
    )


def render(config: dict[str, Any]) -> str:
    return dump(config)


def combinations(tree: Recipes) -> list[tuple[str, str]]:
    """Every recipe with every style it supports."""
    return [
        (rid, sid) for rid, r in tree.routing.items() for sid in r["packs"]["supported"]
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("recipe", nargs="?", help="a routing recipe id")
    parser.add_argument(
        "--style", help="a recommendation style (packs/<id>); default: the recipe's"
    )
    parser.add_argument(
        "--decision-model", help="a decision model slug or id; default: the recipe's"
    )
    parser.add_argument(
        "--platform", help="cpu, amd or nvidia; default: the Router picks (auto)"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="write every recipe with every style it supports",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="with --all, the directory to write <recipe>/<style>.yaml into",
    )
    args = parser.parse_args(argv)
    tree = default()
    try:
        if args.all:
            if not args.out:
                parser.error("--all needs --out")
            for rid, sid in combinations(tree):
                path = args.out / rid / f"{sid}.yaml"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    render(tree.compose(rid, sid, args.decision_model, args.platform)),
                    encoding="utf-8",
                )
            return 0
        if not args.recipe:
            parser.error("name a recipe, or use --all")
        sys.stdout.write(
            render(
                tree.compose(
                    args.recipe, args.style, args.decision_model, args.platform
                )
            )
        )
        return 0
    except RecipeError as error:
        print(f"compose: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
