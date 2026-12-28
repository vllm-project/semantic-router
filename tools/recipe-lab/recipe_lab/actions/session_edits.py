"""Bounded, opt-in edits to Router-owned instruction and tool-loop policies."""

import json
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import islice, zip_longest

from recipe_lab.authoring import recipe_variations as variants
from recipe_lab.core.loop_evidence import check
from recipe_lab.evidence.signal_evidence import route_event

PLAN = "tool_handoff"
START = "no_reading_start"
# Router defaults in pkg/config/handoff_config.go. Omit undeclared fields
# when enabling a plan. Zero disables the return, not the delay.
PARAMS = {
    "handoff_delay": ("after_tool_turns", 10, 1),
    "handoff_failures": ("return_after_failures", 3, 0),
}
ACTIONS = (PLAN, START, *PARAMS)
MAX_EDITS = 16


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _active(doc):
    learning = doc.get("global", {}).get("router", {}).get("learning") or {}
    protection = learning.get("protection") or {}
    return (
        learning.get("enabled") is True
        and protection.get("enabled", True) is True
        and protection.get("hold_decision_on_tool_turns") is True
    )


def _eligible(lane):
    return bool(lane.get("modelRefs")) and not any(
        lane.get(k) for k in ("action", "algorithm", "retention")
    )


def _starts(recipe):
    policy = recipe.get("no_reading") or {}
    current = policy.get("start") or {}
    if policy.get("action") != "hold" or not current:
        return
    seen = set()
    for lane in recipe["decisions"]:
        if not _eligible(lane) or lane.get("handoff"):
            continue
        for ref in lane["modelRefs"]:
            step = {k: ref[k] for k in ("model", "reasoning_effort") if k in ref}
            key = _encode(step)
            if key in seen or all(
                current.get(k) == step.get(k) for k in ("model", "reasoning_effort")
            ):
                continue
            seen.add(key)
            yield {**step, "decision": lane["name"]}


def _plans(doc, recipe, lane, source, dest):
    """Use a listed ref or one from the same composer's neighboring step."""
    refs = lane["modelRefs"]
    primary = refs[0]["model"]
    listed = {ref["model"] for ref in refs}
    if dest in listed and dest != primary:
        yield {"to": dest}, None, None
        return
    if not source or len(refs) != 1 or lane.get("fallback") or lane.get("handoff"):
        return
    # Only extend a single, unambiguous binding. No unrelated provider,
    # protocol conversion, plugin change or invented fallback chain.
    cards = {c["name"]: c for c in doc["providers"]["models"]}
    for family, name, _, item in variants.choices(doc, recipe, source):
        if family != "recipe_binding" or name != lane["name"]:
            continue
        effect = item["effect"]
        other = effect["modelRefs"]
        if len(other) != 1 or effect.get("plugins") != lane.get("plugins"):
            continue
        alternate = other[0]["model"]
        if primary == alternate or dest not in (primary, alternate):
            continue
        if cards[primary].get("api_format") != cards[alternate].get("api_format"):
            continue
        if dest == primary:
            # One bounded joint edit: a different opening and the existing
            # model as the cheaper destination. No product of thresholds.
            yield (
                {"to": dest, "start": item["start"]},
                [other[0], refs[0]],
                item["no_reading"],
            )
        else:
            yield {"to": dest}, [refs[0], other[0]], None
        return


def _opportunities(rows):
    # Packets need not be chronological. Per-session tool counts are hints.
    # Native replay determines whether the work was ready for transfer.
    depth = Counter()
    lengths = defaultdict(list)
    for row in rows:
        session = row.get("session_sha256")
        key = (session, row["decision"])
        if session and row.get("turn_kind") == "tool":
            depth[key] += 1
    for (_, name), count in depth.items():
        lengths[name].append(count)
    return lengths


def _values(options, field, minimum):
    values = options.get(field, [])
    check(
        isinstance(values, list)
        and len(values) <= MAX_EDITS
        and all(type(v) is int and minimum <= v < 2**31 for v in values),
        f"invalid handoff {field}",
    )
    return values


def _options(value):
    check(
        isinstance(value, dict)
        and set(value)
        <= {
            "to",
            "decisions",
            "max_candidates",
            "after_tool_turns",
            "return_after_failures",
        },
        "invalid handoff options",
    )
    limit = value.get("max_candidates", 6)
    check(type(limit) is int and 1 <= limit <= MAX_EDITS, "invalid handoff budget")
    for key in ("to", "decisions"):
        if key == "decisions" and key not in value:
            continue
        names = value.get(key)
        check(
            isinstance(names, list)
            and names
            and all(isinstance(x, str) and x for x in names)
            and len(set(names)) == len(names),
            f"invalid handoff {key}",
        )
    for field, _, minimum in PARAMS.values():
        _values(value, field, minimum)
    return limit


def proposals(doc, recipe, rows, options, make, adjacent):
    if options.get("opportunity_basis") != "requests" and any(
        route_event(row) == "no_reading" for row in rows
    ):
        for start in islice(_starts(recipe), 2):
            yield make(
                START,
                [start["decision"]],
                _encode(recipe["no_reading"]["start"]),
                _encode(start),
            )
    if "handoff" not in options:
        return
    spec = options["handoff"]
    limit = _options(spec)
    if not _active(doc):
        return
    source = options.get("source")
    destinations = spec["to"]
    check(
        set(destinations) <= {c["name"] for c in doc["providers"]["models"]},
        "handoff target not in deployment",
    )
    lengths = _opportunities(rows)

    def edits(lane):
        name = lane["name"]
        plan = lane.get("handoff") or {}
        if plan:
            yield make(PLAN, [name], _encode(plan), "off", source=source)
            for action, (field, default, minimum) in PARAMS.items():
                before = plan.get(field, default)
                values = _values(spec, field, minimum)
                if not values:
                    if action == "handoff_delay":
                        values = lengths[name]
                    else:
                        values = [max(minimum, before - 1), before + 1]
                for v in adjacent(values, before):
                    yield make(action, [name, field], before, v)
        for dest in destinations:
            if plan.get("to") == dest:
                continue
            for choice, _, _ in _plans(doc, recipe, lane, source, dest):
                if not plan:
                    for field, default, _ in PARAMS.values():
                        if values := spec.get(field):
                            choice[field] = min(values, key=lambda v: abs(v - default))
                yield make(PLAN, [name], _encode(plan), _encode(choice), source=source)

    lanes = [
        d
        for d in recipe["decisions"]
        if _eligible(d)
        and d["name"] in lengths
        and d["name"] in spec.get("decisions", lengths)
    ]
    lanes.sort(key=lambda d: -len(lengths[d["name"]]))
    groups = zip_longest(*(edits(d) for d in lanes))
    yield from islice((item for group in groups for item in group if item), limit)


def apply(doc, recipe, lane, space, value):
    action, before = space["action"], space["before"]
    target = space["target"]
    check(_eligible(lane), "unsupported session policy owner")
    if action == START:
        policy = recipe.get("no_reading") or {}
        match = next((s for s in _starts(recipe) if _encode(s) == value), None)
        check(
            match
            and target == [match["decision"]]
            and before == _encode(policy.get("start")),
            "invalid no-reading start",
        )
        policy["start"] = match
        return
    check(_active(doc), "tool handoff needs active protection")
    plan = lane.get("handoff") or {}
    if action in PARAMS:
        field, default, minimum = PARAMS[action]
        check(
            plan
            and target == [lane["name"], field]
            and plan.get(field, default) == before
            and type(value) is int
            and minimum <= value < 2**31,
            "invalid handoff threshold",
        )
        plan[field] = value
        return
    check(len(target) == 1 and before == _encode(plan), "stale handoff")
    if value == "off":
        check(plan, "missing handoff")
        del lane["handoff"]
        return
    choice = json.loads(value)
    check(
        isinstance(choice, dict) and isinstance(choice.get("to"), str),
        "invalid handoff target",
    )
    initial = {}
    for field, _, minimum in PARAMS.values():
        if field in choice:
            v = choice.pop(field)
            check(
                not plan and type(v) is int and minimum <= v < 2**31,
                "invalid initial handoff threshold",
            )
            initial[field] = v
    for candidate, refs, start in _plans(
        doc, recipe, lane, space["source"], choice["to"]
    ):
        if _encode({**candidate, **initial}) != value:
            continue
        if refs:
            lane["modelRefs"] = deepcopy(refs)
        if start:
            recipe["no_reading"]["start"] = deepcopy(start)
        lane["handoff"] = {**plan, "to": choice["to"], **initial}
        return
    raise ValueError("handoff target is not a compatible step")
