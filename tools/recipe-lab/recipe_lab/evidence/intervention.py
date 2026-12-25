"""Attribute actual development dispatches to an edited routing decision."""

from recipe_lab.core.loop_evidence import check, target
from recipe_lab.evidence import signal_evidence
from recipe_lab.evidence.decision_summary import (
    pinned_episode_file,
    requests_and_terminal,
)
from recipe_lab.evidence.schedule import parse
from recipe_lab.search import rule_replay


def _routes(row, task):
    # Only pair a unique, unmodified request within the same task.
    calls = (row["cases"][task].get("usage") or {}).get("calls") or []
    if not calls or not all(c.get("replay_id") for c in calls):
        return []
    raw = pinned_episode_file(row, task, "router-replay.jsonl")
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
        body = request.get("body_sha256_in")
        if body != request.get("body_sha256_sent"):
            body = None
        result.append((body, record))
    return result


def _unique(rows):
    seen = {}
    for body, row in rows:
        if body:
            seen[body] = row if body not in seen else None
    return seen


def activated(before, after, original, observed):
    """Return witnessed changes, excluding held turns and losing rules."""
    old = {d["name"]: d for d in before["decisions"]}
    new = {d["name"]: d for d in after["decisions"]}
    changed = {k for k in old.keys() | new.keys() if old.get(k) != new.get(k)}
    left, right = _unique(original), _unique(observed)
    count = 0
    for body, row in observed:
        if row.get("selection_method") == "hold_decision":
            continue
        previous = left.get(body) if right.get(body) is row else None
        name = row["decision"]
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
        a, b = old[name], new[name]
        model = row["selected_model"]
        if (
            any(ref["model"] == model for ref in b.get("modelRefs", []))
            and all(ref["model"] != model for ref in a.get("modelRefs", []))
            or a.get("rules") != b.get("rules")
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
