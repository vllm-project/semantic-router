"""Bounded search options for native tool replay, outside the served recipe."""

from collections import deque
from copy import deepcopy
from itertools import combinations

from recipe_lab.actions import generation
from recipe_lab.core.loop_evidence import check

PATTERNS = (
    "tool_argument_sweep",
    "tool_feedback_plateau",
    "tool_result_cycle",
    "tool_revisit_run",
    "tool_operation_cycle",
)
REPEATS = (
    "repeated_tool_result",
    "resumed_tool_repeat",
    "repeated_assistant_reply",
    *PATTERNS,
)
COUNT_TRIGGERS = (
    *REPEATS,
    "invalid_tool_call",
    "unresolved_test_failure",
)
TRIGGERS = (
    *COUNT_TRIGGERS,
    "tool_timeout",
    "tool_repair_failure",
    "tool_failure_recurred",
    "failed_tool_result",
    "failed_test_result",
    "tool_failure_event",
    "tool_failure_candidate",
    "recent_tool_error",
)
MAX_EXTRA = 32
STRUCTURES = ("operator", "branch", "pair")


def normalize(options):
    if options is None:
        return None
    check(
        isinstance(options, dict)
        and set(options) <= {"standby", "structures", "max_extra", "generation"},
        "unexpected tool search option",
    )
    sources = options.get("standby", [])
    check(
        isinstance(sources, list)
        and all(isinstance(s, str) and s in TRIGGERS for s in sources)
        and len(sources) == len(set(sources)),
        "standby must list distinct supported tool sources",
    )
    structures = options.get("structures", [])
    check(
        isinstance(structures, list)
        and all(s in STRUCTURES for s in structures)
        and len(structures) == len(set(structures))
        and (
            sources
            or structures == ["operator"]
            or (not structures and "generation" in options)
        ),
        "expected distinct tool structures and standby sources for new branches",
    )
    limit = options.get("max_extra", 16)
    check(
        type(limit) is int and 1 <= limit <= MAX_EXTRA,
        f"max_extra must be between 1 and {MAX_EXTRA}",
    )
    result = {
        "standby": sources,
        "max_extra": limit,
        **({"structures": structures} if structures else {}),
    }
    if "generation" in options:
        result["generation"] = generation.normalize(options["generation"])
    return result


def _available(recipe, uses, sources):
    """Never replace an existing predicate or guess among duplicate bindings."""
    signals = recipe["signals"]["conversation"]
    names = {s["name"] for s in signals}
    available = {}
    for source in sources:
        declared = [
            s["name"] for s in signals if s["feature"]["source"]["type"] == source
        ]
        if declared:
            if len(declared) == 1 and declared[0] not in uses:
                available[source] = declared[0]
            continue
        check(f"lab_{source}" not in names, "standby signal name collision")
        available[source] = None
    return available


def _operators(lanes):
    for lane in lanes:
        rule = lane["rules"]
        if len(rule.get("conditions", ())) > 1:
            before = rule["operator"]
            yield lane["name"], "operator", "", before, (
                "AND" if before == "OR" else "OR"
            )


def branch_slot_free(recipe):
    priorities = {d["priority"] for d in recipe["decisions"]}
    return min(priorities) + 1 not in priorities


def shared_budget(lanes):
    """A new branch must not silently bypass or guess the strong lanes' caps."""
    return bool(lanes) and all(
        d.get("plugins") == lanes[0].get("plugins") for d in lanes
    )


def _branches(recipe, pool, field, lanes):
    # Insert only in a free slot immediately above the fallback. Never
    # renumber decisions, preempt a guard or inherit an unrelated hold.
    decisions = recipe["decisions"]
    if not branch_slot_free(recipe) or not shared_budget(lanes):
        return
    names = {d["name"] for d in decisions}
    for keys in combinations(pool, 1 if field == "branch" else 2):
        name = "lab_branch_" + "__".join(keys)
        if name not in names:
            yield name, field, "+".join(keys), "absent", "on"


def _attachments(recipe, lanes, pool):
    # OR-ing a narrower event into a lane that already accepts every
    # failure cannot reduce takeovers. Swap only a positive existence
    # test and leave the parent declaration and any other consumers alone.
    events = {
        s["name"]
        for s in recipe["signals"]["conversation"]
        if s["feature"]["source"]["type"] == "tool_failure_event"
        and s["feature"]["type"] == "exists"
        and not s.get("predicate")
    }
    for source, name in pool.items():
        if name is not None:
            continue
        for lane in lanes:
            rule = lane["rules"]
            matching = [
                leaf["name"]
                for leaf in rule.get("conditions", [rule])
                if leaf["name"] in events
            ]
            if source == "tool_failure_candidate" and len(matching) == 1:
                yield lane["name"], "replace", matching[0], "tool_failure_event", source
            else:
                yield lane["name"], "activate", source, "off", "on"


def additions(recipe, lanes, uses, options):
    """Round-robin the enabled generators. The caller consumes at most max_extra."""
    pool = _available(recipe, uses, options["standby"])
    streams = deque()
    for kind in options.get("structures", []):
        streams.append(
            _operators(lanes)
            if kind == "operator"
            else _branches(recipe, pool, kind, lanes)
        )
    # The normal editor already proposes every declared, unused trigger.
    streams.append(_attachments(recipe, lanes, pool))
    while streams:
        stream = streams.popleft()
        item = next(stream, None)
        if item:
            yield item
            streams.append(stream)


def declare(recipe, source):
    """Materialize a single allowlisted source only in the selected child."""
    for signal in recipe["signals"]["conversation"]:
        if signal["feature"]["source"]["type"] == source:
            return signal["name"]
    key = f"lab_{source}"
    signal = {"name": key, "feature": {"type": "exists", "source": {"type": source}}}
    if source in PATTERNS:
        # Seed a single crossing even for a branch with no hold. A declared
        # signal keeps the user's own starting point instead.
        signal["feature"]["type"] = "count"
        signal["predicate"] = {"gte": 3, "lte": 3}
    elif source in COUNT_TRIGGERS and source not in REPEATS:
        signal["feature"]["type"] = "count"
        signal["predicate"] = {"gte": 1}
    recipe["signals"]["conversation"].append(signal)
    return key


def insert_branch(recipe, space, lanes):
    decisions = recipe["decisions"]
    fallback = min(decisions, key=lambda d: d["priority"])
    leaves = [
        {"type": "conversation", "name": declare(recipe, source)}
        for source in space["signal"].split("+")
    ]
    rules = {"operator": "AND", "conditions": leaves}
    decision = {
        "name": space["decision"],
        "priority": fallback["priority"] + 1,
        "modelRefs": [{"model": space["strong"]}],
        "rules": rules,
    }
    if lanes and lanes[0].get("plugins"):
        decision["plugins"] = deepcopy(lanes[0]["plugins"])
    decisions.insert(decisions.index(fallback), decision)
