"""Discover deployable starting steps via the same composer as draft."""

import json
from functools import lru_cache

from recipe_lab.authoring import recipe_draft, recipe_template
from recipe_lab.core.loop_evidence import check

FIELDS = ("modelRefs", "plugins", "fallback")
TEMPLATE_KEYS = ("recipe", "style", "version", "sha256")


def source(template, bindings, platform):
    return {
        "template": {k: template[k] for k in TEMPLATE_KEYS},
        "bindings": bindings,
        "platform": platform,
    }


def _effect(lane):
    return {k: lane[k] for k in FIELDS if k in lane}


def _identity(token):
    return json.dumps(token, sort_keys=True, separators=(",", ":"))


def _reference(root, info):
    return recipe_template._digest(
        [
            root / "routing" / info["recipe"] / "recipe.yaml",
            root / "packs" / (info["style"] + ".yaml"),
        ]
    )


def variants(doc, reference):
    info = reference["template"]
    root = recipe_template.recipes_root()
    for k in ("style", "recipe"):
        part = info[k]
        check(
            isinstance(part, str)
            and part
            and all(c.isalnum() or c in "-_" for c in part),
            "invalid template id",
        )
    check(
        info["sha256"] == _reference(root, info), "maintained recipe or style changed"
    )
    # Match compose_bound's transport inputs without caching any backend
    # endpoints, credentials, or the rest of the provider document.
    bound = {m for group in reference["bindings"].values() for m in group}
    cards = [
        recipe_template.transport_card(card)
        for card in doc["providers"]["models"]
        if card.get("name") in bound
    ]
    template, menu, origin = _compile(str(root), _identity(reference), _identity(cards))
    recipe_draft.validate_cards(doc, template, reference["bindings"])
    return menu, origin


@lru_cache(maxsize=16)
def _compile(root, serialized, transports):
    ref = json.loads(serialized)
    info = ref["template"]
    template = recipe_template.template_info(
        recipe=info["recipe"], style=info["style"], root=root
    )
    bindings = ref["bindings"]
    check(source(template, bindings, ref["platform"]) == ref, "stale recipe source")
    tree = recipe_template.tree(recipe_template.recipes_root(root))
    original = tree.recipe(template["recipe"])
    levels = template["groups"]
    cards = json.loads(transports)
    starts = {name: b for name, b in original["bindings"].items() if b.get("start")}
    menu = {name: [] for name in starts}
    parse = recipe_template.composer(recipe_template.recipes_root(root)).parse_slot
    for step in original["ladder"]:
        level, _ = parse(step["model"])
        if level not in levels or levels[level]["kind"] != "level":
            continue
        choice = {
            "start": level,
            **({"effort": step["effort"]} if step.get("effort") else {}),
        }
        composed = recipe_template.compose_bound(
            template,
            bindings,
            cards,
            platform=ref["platform"],
            starts=dict.fromkeys(starts, choice),
            source=tree,
        )
        recipe = composed["recipes"][0]
        unread = (recipe.get("no_reading") or {}).get("start")
        for lane in recipe["decisions"]:
            name = lane["name"]
            if name not in starts:
                continue
            linked = unread if unread and unread.get("decision") == name else None
            item = {"start": choice, "effect": _effect(lane), "no_reading": linked}
            if item not in menu[name]:
                menu[name].append(item)
    # Several levels may collapse to the same effect with fewer backends.
    # The declared starting step wins when describing an unchanged draft.
    for name, items in menu.items():
        binding = starts[name]
        preferred = next(
            (
                item
                for item in items
                if item["start"]["start"] == binding["start"]
                and item["start"].get("effort") == binding.get("effort")
            ),
            None,
        )
        preferred = preferred or next(
            (item for item in items if item["start"]["start"] == binding["start"]), None
        )
        for item in items:
            item["preferred"] = item is preferred
    draft = recipe_template.compose_bound(
        template, bindings, cards, platform=ref["platform"], source=tree
    )["recipes"][0]
    return template, menu, draft


def choices(doc, recipe, reference):
    """At most one distinct neighbor per direction and dimension."""
    menu, origin = variants(doc, reference)
    # A previous binding or handoff can invalidate this source. Keep unrelated
    # edit families available, but never infer a new provider from a lane name.
    if origin["name"] != recipe["name"] or {
        lane["name"]: lane.get("modelRefs") for lane in origin["decisions"]
    } != {lane["name"]: lane.get("modelRefs") for lane in recipe["decisions"]}:
        return
    active = (recipe.get("no_reading") or {}).get("start") or {}
    for lane in recipe["decisions"]:
        name = lane["name"]
        if (
            name not in menu
            or lane.get("algorithm")
            or lane.get("retention")
            or lane.get("action")
        ):
            continue
        items = menu[name]
        indices = [i for i, item in enumerate(items) if item["effect"] == _effect(lane)]
        current = next(
            (i for i in indices if items[i]["preferred"]),
            indices[0] if indices else None,
        )
        if current is None:
            continue
        ref = items[current]
        if ref["no_reading"] and ref["no_reading"] != (
            recipe.get("no_reading") or {}
        ).get("start"):
            continue
        seen = [ref["effect"]]
        for direction in (reversed(items[:current]), iter(items[current + 1 :])):
            found = set()
            for item in direction:
                if item["effect"] in seen:
                    continue
                same_step = item["start"]["start"] == ref["start"]["start"]
                family = "reasoning_effort" if same_step else "recipe_binding"
                if family in found:
                    continue
                old, new = ref["effect"]["modelRefs"], item["effect"]["modelRefs"]
                if same_step and [m["model"] for m in new] != [m["model"] for m in old]:
                    continue
                if (
                    not same_step
                    and old[0]["model"] == new[0]["model"]
                    and old[0].get("reasoning_effort") != new[0].get("reasoning_effort")
                ):
                    family = "reasoning_effort"
                    if family in found:
                        continue
                # An earlier edit may have moved the no-reading start to this lane.
                if (
                    active.get("decision") == name
                    and active.get("model")
                    and not item["no_reading"]
                    and not any(
                        m["model"] == active["model"]
                        and (
                            not active.get("reasoning_effort")
                            or m.get("reasoning_effort") == active["reasoning_effort"]
                        )
                        for m in new
                    )
                ):
                    continue
                required = (lane.get("session_policy") or {}).get("fresh_gate") or {}
                handoff = lane.get("handoff") or {}
                if handoff and handoff["to"] not in {m["model"] for m in new[1:]}:
                    continue
                if any(
                    required[k] not in {m["model"] for m in new}
                    for k in ("model", "otherwise")
                    if k in required
                ):
                    continue
                seen.append(item["effect"])
                found.add(family)
                yield family, name, ref["start"], item
