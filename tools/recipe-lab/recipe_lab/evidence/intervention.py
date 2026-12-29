"""Attribute actual development dispatches to an edited routing decision."""

from recipe_lab.actions import generation
from recipe_lab.core.loop_evidence import check, target
from recipe_lab.evidence import signal_evidence
from recipe_lab.evidence.decision_summary import (
    pinned_episode_file,
    requests_and_terminal,
    unchanged_body,
)
from recipe_lab.evidence.schedule import parse
from recipe_lab.search import rule_replay


def _routes(row, task):
    # Only pair a unique, unmodified request within the same task.
    calls = (row["cases"][task].get("usage") or {}).get("calls") or []
    if not calls or not all(c.get("replay_id") for c in calls):
        return []
    raw = pinned_episode_file(row, task, "router-replay.jsonl", optional=True)
    if raw is None:
        return []
    packet = signal_evidence.normalize(
        [parse(line) for line in raw.splitlines()],
        client_canceled={c["replay_id"] for c in calls if c.get("client_canceled")},
    )
    records = {r["replay_id"]: r for r in packet["requests"]}
    if packet["coverage"]["excluded"] or len(records) != len(calls):
        return []
    dispatch, _, _ = requests_and_terminal(row, task)
    result = []
    for call, request in zip(calls, dispatch.values(), strict=True):
        record = records.get(call["replay_id"])
        check(
            record and request["request_id"] == call["request_id"],
            "unpaired dispatch in route evidence",
        )
        if call.get("model") != record["selected_model"]:
            return []
        result.append((unchanged_body(request), record))
    return result


def _unique(rows):
    seen = {}
    for body, row in rows:
        if body:
            seen[body] = row if body not in seen else None
    return seen


def _policy_changed(a, b, previous, row):
    """Require effective values on both receipts, not only a YAML delta."""
    model = row["selected_model"]
    old, new = previous.get("reasoning_effort"), row.get("reasoning_effort")
    if (
        old
        and new
        and old != new
        and a.get("modelRefs") != b.get("modelRefs")
        and all(
            any(
                ref["model"] == model and ref.get("reasoning_effort") == effort
                for ref in lane.get("modelRefs", [])
            )
            for lane, effort in ((a, old), (b, new))
        )
    ):
        return True
    limits = [(r.get("generation") or {}).get("output_limit") for r in (previous, row)]
    return (
        all(type(v) is int and v > 0 for v in limits)
        and limits[0] != limits[1]
        and generation.settings(a) != generation.settings(b)
    )


def _transition(a, b, previous, row):
    # A change to a rule on the same lane cannot take credit for an
    # existing handoff. Conversely, turning a handoff off can restore a hold.
    plan = b.get("handoff") or {}
    prior = a.get("handoff") or {}
    if prior == plan:
        return False
    event = signal_evidence.route_event(row)
    if event == "handoff" and plan.get("to") != row["selected_model"]:
        return False
    if event == "handoff" and prior.get("to") != plan["to"]:
        return True
    if previous and previous["decision"] == row["decision"]:
        earlier = signal_evidence.route_event(previous)
        if {earlier, event} & {"handoff", "return"}:
            return previous["selected_model"] != row["selected_model"]
    return False


def activated(before, after, original, observed):
    """Return witnessed changes, excluding ordinary holds and losing rules."""
    old = {d["name"]: d for d in before["decisions"]}
    new = {d["name"]: d for d in after["decisions"]}
    changed = {k for k in old.keys() | new.keys() if old.get(k) != new.get(k)}
    left, right = _unique(original), _unique(observed)
    count = 0
    for body, row in observed:
        previous = left.get(body) if right.get(body) is row else None
        name = row["decision"]
        event = signal_evidence.route_event(row)
        a, b = old.get(name, {}), new.get(name, {})
        if event in ("handoff", "return", "hold"):
            count += _transition(a, b, previous, row)
            continue
        if a.get("handoff") != b.get("handoff"):
            # Expanding the list of modelRefs alone can change the opener
            # or protection's keep. It cannot establish a tool-loop handoff.
            continue
        if event == "no_reading":
            start = (after.get("no_reading") or {}).get("start") or {}
            if (
                before.get("no_reading") != after.get("no_reading")
                and previous
                and start.get("decision") == name
                and start.get("model") == row["selected_model"]
                and (
                    previous["selected_model"] != row["selected_model"]
                    or (
                        previous.get("reasoning_effort")
                        and row.get("reasoning_effort")
                        and previous["reasoning_effort"] != row["reasoning_effort"]
                        and start.get("reasoning_effort") == row["reasoning_effort"]
                    )
                )
            ):
                count += 1
                continue
        if (
            previous
            and previous["selected_model"] != row["selected_model"]
            and (previous["decision"] in changed or name in changed)
        ):
            count += 1
            continue
        if name not in changed or name not in new:
            continue
        if name not in old:
            count += 1
            continue
        if (
            previous
            and previous["decision"] == name
            and _policy_changed(a, b, previous, row)
        ):
            count += 1
            continue
        model = row["selected_model"]
        if (
            any(ref["model"] == model for ref in b.get("modelRefs", []))
            and all(ref["model"] != model for ref in a.get("modelRefs", []))
        ) or (
            event != "no_reading"
            and a.get("rules") != b.get("rules")
            and (
                rule_replay.node_state(before, row, a.get("rules"), {}) is False
                and rule_replay.node_state(after, row, b.get("rules"), {}) is True
            )
        ):
            count += 1
    return count


def observe(ledger, parent, candidate):
    """Use only measurements already verified by the development schedule."""
    from recipe_lab.loop import baseline_config  # noqa: PLC0415

    before = target(baseline_config(parent), parent["public_model"])
    after = None
    hits = {}
    missing = []
    for item in candidate:
        if not item.get("valid"):
            continue
        task = item["task"]
        row = ledger.measure(item["evidence"]["measurement"])
        if after is None:
            after = target(baseline_config(row), row["public_model"])
        observed = _routes(row, task)
        if not observed:
            missing.append(task)
            continue
        count = activated(before, after, _routes(parent, task), observed)
        if count:
            hits[task] = count
    return {
        "status": "observed" if hits else "unknown" if missing else "unobserved",
        "by_task": hits,
        "missing": sorted(missing),
    }
