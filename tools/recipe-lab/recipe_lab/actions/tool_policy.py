"""Parent-bound edits to simple, positive tool takeover rules."""

from copy import deepcopy
from urllib.parse import quote

from recipe_lab.core.loop_evidence import check, require_isolated

LIMIT = "tool_limit"
POLICY = "tool_policy"
CLASS_FIELDS = ("action", "decision", "field", "signal", "after")
EXITS = ("failure_clear", "repair", "progress")
MAX_STEPS = 32
REPEATS = ("repeated_tool_result", "repeated_assistant_reply")
TRIGGERS = (
    *REPEATS,
    "tool_timeout",
    "tool_repair_failure",
    "tool_failure_recurred",
    "failed_tool_result",
    "failed_test_result",
    "tool_failure_event",
    "recent_tool_error",
    "unresolved_test_failure",
)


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
        and (rule["operator"] == "OR" or len(leaves) <= 1)
        and all(
            set(leaf) == {"type", "name"} and leaf["type"] == "conversation"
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
    mode = hold.get("exit", "failure_clear")
    check(
        "tool_turn_hold" not in decision
        or (
            set(hold) <= {"steps", "exit"}
            and type(steps) is int
            and 1 <= steps <= MAX_STEPS
            and mode in EXITS
        ),
        "invalid tool turn hold",
    )
    return steps, mode


def validate(recipe, strong, fast):
    """Do not approximate plugin, model-backed, ranked or guarded routing."""
    check(
        strong != fast
        and set(recipe) <= {"name", "description", "signals", "decisions"}
        and set(recipe.get("signals", {})) == {"conversation"},
        "native tool replay requires a conversation-only static recipe",
    )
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
    defaults = []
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
            }
            and decision.get("algorithm", {"type": "static"}) == {"type": "static"}
            and _model(decision) in (strong, fast)
            and type(decision["priority"]) is int,
            "unsupported tool decision",
        )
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


def _neighbors(value, upper=None):
    return [
        n for n in (value - 1, value + 1) if n > 0 and (upper is None or n <= upper)
    ]


def proposals(doc, public, strong, fast, base_sha):
    """Discover distinct fields. Also cross positive step edits with each exit."""
    recipe = require_isolated(doc, public)
    for model in (strong, fast):
        check(
            sum(m["name"] == model for m in doc["providers"]["models"]) == 1,
            "expected distinct named provider models",
        )
    validate(recipe, strong, fast)
    bound = {
        "base_config_sha256": base_sha,
        "public_model": public,
        "recipe": recipe["name"],
    }
    signals = {s["name"]: s for s in recipe["signals"]["conversation"]}
    uses = [leaf["name"] for d in recipe["decisions"] for leaf in _leaves(d)]
    for decision in recipe["decisions"]:
        if _model(decision) != strong:
            continue
        name = decision["name"]

        def single(field, before, value, signal="", *, target=name):
            return {
                "space": {
                    "schema": "recipe-lab-tool-space-v1",
                    **bound,
                    "action": LIMIT if field in ("steps", "gte") else POLICY,
                    "strong": strong,
                    "fast": fast,
                    "decision": target,
                    "field": field,
                    "signal": signal,
                    "before": before,
                },
                "value": value,
            }

        for leaf in _leaves(decision):
            key = leaf["name"]
            yield single("trigger", "on", "off", key)
            signal = signals[key]
            pred = signal.get("predicate") or {}
            current = pred.get("gte")
            if (
                uses.count(key) == 1
                and signal["feature"]["source"]["type"] in REPEATS
                and signal["feature"]["type"] == "count"
                and set(pred) == {"gte"}
                and type(current) is int
                and current >= 1
            ):
                for value in _neighbors(current):
                    yield single("gte", current, value, key)
        for key in sorted(set(signals) - set(uses)):
            yield single("trigger", "off", "on", key)
        steps, mode = _hold(decision)
        edits = [
            single("steps", steps, value) for value in _neighbors(steps, MAX_STEPS)
        ]
        yield from edits
        if steps:
            yield single("steps", steps, 0)
        for value in EXITS:
            if mode == value:
                continue
            change = single("exit", mode, value)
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
                doc, public_model, space.get("strong"), space.get("fast"), config_sha256
            )
        ),
        "invalid or stale parent-bound tool edit",
    )
    draft = deepcopy(doc)
    recipe = require_isolated(draft, public_model)
    decisions = recipe["decisions"]
    decision = next(d for d in decisions if d["name"] == space["decision"])
    field, key = space["field"], space["signal"]
    if field == "gte":
        signal = next(s for s in recipe["signals"]["conversation"] if s["name"] == key)
        signal["predicate"]["gte"] = value
    elif field == "trigger":
        leaves = _leaves(decision)
        if value == "on":
            decision["rules"] = {
                "operator": "OR",
                "conditions": [*leaves, {"type": "conversation", "name": key}],
            }
        elif len(leaves) == 1:
            decisions.remove(decision)
        else:
            leaves.remove({"type": "conversation", "name": key})
    elif field == "steps" and not value:
        decision.pop("tool_turn_hold")
    else:
        decision.setdefault("tool_turn_hold", {})[field] = value
    return draft, {
        **{k: space[k] for k in ("action", "decision", "field", "signal", "before")},
        "after": value,
    }
