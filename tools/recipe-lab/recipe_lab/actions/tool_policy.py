"""Parent-bound edits to simple, positive tool takeover rules."""

from copy import deepcopy
from itertools import islice
from urllib.parse import quote

from recipe_lab.actions import generation, tool_search
from recipe_lab.core.loop_evidence import check, require_isolated

LIMIT = "tool_limit"
POLICY = "tool_policy"
CLASS_FIELDS = ("action", "decision", "field", "signal", "after")
EXITS = ("failure_clear", "repair", "progress")
MAX_STEPS = 32
REPEATS = tool_search.REPEATS
TRIGGERS = tool_search.TRIGGERS


def is_tool_edit(space):
    if space.get("action") != "joint_edit":
        return space.get("action") in (LIMIT, POLICY)
    return any(
        step.get("space", {}).get("action") in (LIMIT, POLICY)
        for step in space["steps"]
    )


def class_id(edit):
    return ":".join(quote(str(edit[field]), safe="") for field in CLASS_FIELDS)


def _leaves(decision):
    rule = decision["rules"]
    if set(rule) == {"type", "name"} and rule["type"] == "conversation":
        return [rule]
    leaves = rule.get("conditions", [])
    check(
        set(rule) == {"operator", "conditions"}
        and rule["operator"] in ("OR", "AND")
        and isinstance(leaves, list)
        and all(
            isinstance(leaf, dict)
            and set(leaf) == {"type", "name"}
            and leaf["type"] == "conversation"
            for leaf in leaves
        ),
        "expected flat positive tool triggers or an explicit fallback",
    )
    return leaves


def _model(decision):
    refs = decision["modelRefs"]
    check(
        len(refs) == 1 and set(refs[0]) == {"model"}, "expected a static model binding"
    )
    return refs[0]["model"]


def _hold(decision):
    hold = decision.get("tool_turn_hold", {})
    steps = hold.get("steps", 0)
    retry = hold.get("retry_steps", 0)
    mode = hold.get("exit", "failure_clear")
    check(
        "tool_turn_hold" not in decision
        or (
            set(hold) <= {"steps", "exit", "retry_steps"}
            and type(steps) is int
            and 1 <= steps <= MAX_STEPS
            and type(retry) is int
            and 0 <= retry <= MAX_STEPS - steps
            and mode in EXITS
        ),
        "invalid tool turn hold",
    )
    return steps, mode


def _side_signals(signals):
    names = set()
    for rule in signals:
        classes = rule.get("request_classes")
        check(
            set(rule) <= {"name", "description", "request_classes"}
            and isinstance(classes, list)
            and classes
            and set(classes) <= {"compaction", "auxiliary", "recovery", "finalization"}
            and rule["name"] not in names,
            "expected an unambiguous side request class",
        )
        names.add(rule["name"])
    return names


def _fixed_side_rule(decision, names):
    """A disjoint, static side call may drop definitions, never tool history."""
    rule = decision["rules"]
    if set(rule) == {"operator", "conditions"} and rule["operator"] in ("OR", "AND"):
        if len(rule["conditions"]) != 1:
            return False
        rule = rule["conditions"][0]
    if rule.get("type") != "agent":
        return False
    check(
        set(rule) == {"type", "name"}
        and rule["name"] in names
        and "tool_turn_hold" not in decision,
        "unsupported side request decision",
    )
    if "plugins" in decision:
        plugins = decision["plugins"]
        check(
            isinstance(plugins, list) and len(plugins) == 1, "unsupported side plugins"
        )
        plugin = plugins[0]
        cfg = plugin.get("configuration", {})
        policy = cfg.get("policy", {})
        check(
            set(plugin) == {"type", "configuration"}
            and plugin["type"] == "tools"
            and set(cfg) == {"enabled", "policy"}
            and cfg["enabled"] is True
            and set(policy) <= {"mode", "strip_tool_history"}
            and policy.get("mode") == "none"
            and policy.get("strip_tool_history", False) is False,
            "unsupported side tool policy",
        )
    return True


def validate(recipe, strong, fast):
    """Return editable tool decisions. Retain fixed branches in every replay."""
    check(
        strong != fast
        and set(recipe) <= {"name", "description", "signals", "decisions"}
        and {"conversation"}
        <= set(recipe.get("signals", {}))
        <= {"conversation", "agent"},
        "unsupported native tool replay signals",
    )
    side = _side_signals(recipe["signals"].get("agent", []))
    signals = recipe["signals"]["conversation"]
    names = {s["name"] for s in signals}
    check(len(names) == len(signals), "ambiguous tool signal")
    for signal in signals:
        feature = signal["feature"]
        check(
            feature["type"] in ("count", "exists")
            and feature["source"]["type"] in TRIGGERS,
            "unsupported tool signal",
        )
    rules = recipe["decisions"]
    check(
        rules
        and len({d["name"] for d in rules}) == len(rules)
        and len({d["priority"] for d in rules}) == len(rules),
        "expected distinct decisions and priorities",
    )
    defaults, editable, fixed = [], [], []
    for decision in rules:
        check(
            set(decision)
            <= {
                "name",
                "description",
                "priority",
                "rules",
                "modelRefs",
                "tool_turn_hold",
                "algorithm",
                "plugins",
            }
            and decision.get("algorithm", {"type": "static"}) == {"type": "static"}
            and _model(decision) in (strong, fast)
            and type(decision["priority"]) is int,
            "unsupported tool decision",
        )
        if _fixed_side_rule(decision, side):
            fixed.append(decision["priority"])
            continue
        check(
            "plugins" not in decision or generation.settings(decision) is not None,
            "unsupported tool decision plugin",
        )
        editable.append(decision)
        steps, _ = _hold(decision)
        leaves = _leaves(decision)
        if not leaves:
            check(
                decision["rules"]["operator"] == "AND" and not steps, "invalid fallback"
            )
            defaults.append(decision)
        else:
            keys = {leaf["name"] for leaf in leaves}
            check(keys <= names and len(keys) == len(leaves), "ambiguous tool trigger")
    check(
        len(defaults) == 1
        and _model(defaults[0]) == fast
        and defaults[0]["priority"] == min(d["priority"] for d in rules),
        "expected one lower-priority fast fallback",
    )
    check(
        not fixed or min(fixed) > max(d["priority"] for d in editable),
        "fixed side decisions must precede tool decisions",
    )
    return editable


def _neighbors(value, upper=None):
    return [
        n for n in (value - 1, value + 1) if n > 0 and (upper is None or n <= upper)
    ]


def _targets(recipe, strong, fast):
    editable = validate(recipe, strong, fast)
    lanes = [d for d in editable if _model(d) == strong]
    uses = [leaf["name"] for d in editable for leaf in _leaves(d)]
    return editable, lanes, uses


def search_profile(recipe, strong, fast, search):
    """Explain the replay inventory before any task or objective is consulted."""
    editable, lanes, uses = _targets(recipe, strong, fast)
    signals = {
        s["name"]: s["feature"]["source"]["type"]
        for s in recipe["signals"]["conversation"]
    }
    options = tool_search.normalize(search)
    limit = options["max_extra"] if options else 0
    extra = (
        list(islice(tool_search.additions(recipe, lanes, uses, options), limit + 1))
        if options
        else []
    )
    return {
        "options": options,
        "fixed_decisions": sorted(
            {d["name"] for d in recipe["decisions"]} - {d["name"] for d in editable}
        ),
        "strong_triggers": sorted({leaf["name"] for d in lanes for leaf in _leaves(d)}),
        "declared_sources": signals,
        "unused_signals": sorted(set(signals) - set(uses)),
        "undeclared_sources": sorted(set(TRIGGERS) - set(signals.values())),
        "branch_slot_free": tool_search.branch_slot_free(recipe),
        "shared_branch_budget": tool_search.shared_budget(lanes),
        "extra_edits": min(limit, len(extra)),
        "limit_reached": len(extra) > limit,
    }


def proposals(doc, public, strong, fast, base_sha, *, search=None):
    """Discover distinct fields. Also cross positive step edits with each exit."""
    recipe = require_isolated(doc, public)
    for model in (strong, fast):
        check(
            sum(m["name"] == model for m in doc["providers"]["models"]) == 1,
            "expected distinct named provider models",
        )
    _, lanes, uses = _targets(recipe, strong, fast)
    bound = {
        "base_config_sha256": base_sha,
        "public_model": public,
        "recipe": recipe["name"],
    }
    signals = {s["name"]: s for s in recipe["signals"]["conversation"]}
    options = tool_search.normalize(search)

    def single(target, field, before, value, signal=""):
        return {
            "space": {
                "schema": "recipe-lab-tool-space-v1",
                **bound,
                "action": LIMIT if field in ("steps", "retry_steps", "gte") else POLICY,
                "strong": strong,
                "fast": fast,
                "decision": target,
                "field": field,
                "signal": signal,
                "before": before,
            },
            "value": value,
        }

    if options:
        extra = tool_search.additions(recipe, lanes, uses, options)
        for name, field, key, before, after in islice(extra, options["max_extra"]):
            proposal = single(name, field, before, after, key)
            proposal["space"]["tool_search"] = options
            yield proposal

    for decision in lanes:
        name = decision["name"]
        for leaf in _leaves(decision):
            key = leaf["name"]
            yield single(name, "trigger", "on", "off", key)
            signal = signals[key]
            pred = signal.get("predicate") or {}
            current = pred.get("gte")
            if (
                uses.count(key) == 1
                and signal["feature"]["source"]["type"] in tool_search.COUNT_TRIGGERS
                and signal["feature"]["type"] == "count"
                and type(current) is int
                and current >= 1
                and (
                    set(pred) == {"gte"}
                    or (
                        set(pred) == {"gte", "lte"}
                        and type(pred["lte"]) is int
                        and pred["lte"] == current
                    )
                )
            ):
                for value in _neighbors(current):
                    yield single(name, "gte", current, value, key)
        for key in sorted(set(signals) - set(uses)):
            yield single(name, "trigger", "off", "on", key)
        steps, mode = _hold(decision)
        retry = decision.get("tool_turn_hold", {}).get("retry_steps", 0)
        edits = [
            single(name, "steps", steps, value)
            for value in _neighbors(steps, MAX_STEPS - retry)
        ]
        yield from edits
        if steps:
            yield single(name, "steps", steps, 0)
            for value in _neighbors(retry, MAX_STEPS - steps):
                yield single(name, "retry_steps", retry, value)
            if retry:
                yield single(name, "retry_steps", retry, 0)
        for value in EXITS:
            if mode == value:
                continue
            change = single(name, "exit", mode, value)
            if steps:
                yield change
            for step in edits:
                if not steps:
                    continue
                yield {
                    "space": {
                        "schema": "recipe-lab-joint-space-v1",
                        **bound,
                        "action": "joint_edit",
                        "steps": [step, change],
                    },
                    "value": "apply",
                }


def apply(doc, space, value, *, public_model, config_sha256):
    """Re-discover the addressed field, including its domain, on this parent."""
    check(
        type(value) in (int, str)
        and type(space.get("before")) in (int, str)
        and any(
            item["space"] == space and item["value"] == value
            for item in proposals(
                doc,
                public_model,
                space.get("strong"),
                space.get("fast"),
                config_sha256,
                search=space.get("tool_search"),
            )
        ),
        "invalid or stale parent-bound tool edit",
    )
    draft = deepcopy(doc)
    recipe = require_isolated(draft, public_model)
    decisions = recipe["decisions"]
    field, key = space["field"], space["signal"]
    if field in ("branch", "pair"):
        _, lanes, _ = _targets(recipe, space["strong"], space["fast"])
        tool_search.insert_branch(recipe, space, lanes)
    else:
        decision = next(d for d in decisions if d["name"] == space["decision"])
        _apply_field(recipe, decision, field, key, value)
    return draft, {
        **{k: space[k] for k in ("action", "decision", "field", "signal", "before")},
        "after": value,
    }


def _apply_field(recipe, decision, field, key, value):
    if field == "operator":
        decision["rules"]["operator"] = value
    elif field == "gte":
        signal = next(s for s in recipe["signals"]["conversation"] if s["name"] == key)
        # Equal bounds represent a single count, not two independent knobs.
        predicate = signal["predicate"]
        predicate["gte"] = value
        if "lte" in predicate:
            predicate["lte"] = value
    elif field == "replace":
        leaf = next(leaf for leaf in _leaves(decision) if leaf["name"] == key)
        leaf["name"] = tool_search.declare(recipe, value)
    elif field in ("trigger", "activate"):
        leaves = _leaves(decision)
        if value == "on":
            if field == "activate":
                key = tool_search.declare(recipe, key)
            decision["rules"] = {
                "operator": decision["rules"]["operator"] if len(leaves) > 1 else "OR",
                "conditions": [*leaves, {"type": "conversation", "name": key}],
            }
        elif len(leaves) == 1:
            recipe["decisions"].remove(decision)
        else:
            leaves.remove({"type": "conversation", "name": key})
    elif field == "steps" and not value:
        decision.pop("tool_turn_hold")
    elif field == "retry_steps" and not value:
        decision["tool_turn_hold"].pop("retry_steps")
    else:
        decision.setdefault("tool_turn_hold", {})[field] = value
