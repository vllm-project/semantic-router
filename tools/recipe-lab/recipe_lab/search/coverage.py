"""Describe which development deliveries the current stage can change."""

import json
import math
from collections import Counter, defaultdict

from recipe_lab.core.loop_evidence import check, digest
from recipe_lab.evidence.signal_evidence import load_packet, request_key
from recipe_lab.search import exposure, interventions, parameter_space


def _deliveries(node, rows, ids):
    """Return confirmed delivery changes. A renamed decision alone does not count."""
    delivery = node.get("delivery")
    partial = bool(
        node.get("partial")
        or node.get("unknown_routes")
        or node.get("unknown_conditions")
    )
    if not delivery or node.get("signature") is None:
        return set(), True
    count = delivery["model_changes"] + delivery["same_model_policy_changes"]
    if not count:
        return set(), partial
    # The general rule replay uses request IDs. Joint and native replay
    # signatures already use the key that joins packets to measured tasks.
    keys = set(node["signature"])
    if node["family"] != "joint" and node.get("source") != "native_tool_replay":
        keys = {ids.get(key) for key in keys}
    if len(keys) != count or not keys <= rows.keys():
        # A mixed signature containing decision-only changes cannot attribute
        # those individual requests safely. Never report a false blind spot.
        return set(), True
    return keys, partial


def _requests(parent, packet, packet_sha, scope):
    check(parent["split"] == "dev", "coverage requires development evidence")
    raw, records = load_packet(packet, expected_config=parent["config_sha256"])
    check(
        json.loads(raw).get("split", "dev") == "dev",
        "coverage requires development requests",
    )
    check(digest(raw) == packet_sha, "coverage packet or parent changed")
    rows = {request_key(r): r for r in records if request_key(r) in scope}
    ids = {}
    for key, row in rows.items():
        name = row["request_id"]
        ids[name] = key if name not in ids else None
    return rows, ids


def annotate_margins(classes, parent, packet, packet_sha, scope, *, profiles=None):
    """Count additional delivery and task coverage relative to scored behaviors."""
    cases = parent["cases"]
    if not scope or set(scope.values()) != cases.keys():
        return
    rows, ids = _requests(parent, packet, packet_sha, scope)
    if rows.keys() != scope.keys():
        return
    seen = set()
    pending = []
    studied, untried = [], []
    comparable = True
    for node in classes:
        if node.get("parent") or node.get("consumed") is False:
            continue
        keys, partial = _deliveries(node, rows, ids)
        observed = node.get("n") or node.get("prior_behavior")
        if keys and not partial:
            profile = (profiles or {}).get(node.get("route_digest"))
            if profile:
                node["intervention"] = profile
                if observed:
                    studied.append(profile)
                else:
                    untried.append((node, profile))
            elif observed:
                comparable = False
        if observed:
            if partial:
                # Unknown past coverage cannot certify that an edit is new.
                return
            seen.update(keys)
        elif keys and not partial:
            pending.append((node, keys))

    reached = {scope[key] for key in seen}
    for node, keys in pending:
        tasks = {scope[key] for key in keys}
        new = tasks - reached
        node["exploration_coverage"] = {
            "affected_tasks": len(tasks),
            "new_tasks": len(new),
            "new_failed_tasks": sum(cases[t].get("correct") is False for t in new),
            "new_requests": len(keys - seen),
            "overlap_requests": len(keys & seen),
        }
    if comparable:
        interventions.annotate(untried, studied)


def _trigger_state(profile, task, complete):
    observed = profile["by_task"].get(task, {})
    if not complete or not observed:
        return "unknown"
    if observed.get("trigger_hit"):
        return "matched"
    if observed.get("unknown"):
        return "unknown"
    if not observed.get("no_trigger_hit"):
        return "fixed_side_only"
    return "no_match" if profile["strong_triggers"] else "no_strong_rule"


def _tool_impact(profile, tasks, affected, existing, counts, uncertain):
    previous = counts(existing)
    new = []
    for task, info in tasks.items():
        state = _trigger_state(
            profile, task, info["observed_requests"] == info["expected_requests"]
        )
        info["parent_trigger"] = state
        info["existing_changed_requests"] = previous[task]
        if info["status"] == "affected" and not previous[task] and not uncertain:
            new.append(task)
    return {
        **{k: v for k, v in profile.items() if k != "by_task"},
        "existing_affected_tasks": len(previous),
        "extra_requests": None if uncertain else len(affected - existing),
        "newly_reached_tasks": sorted(new),
        "newly_reached_failures": sorted(t for t in new if tasks[t]["passed"] is False),
    }


def summarize(tree, parent, packet, candidates, *, allowed=None):
    """Aggregate the existing replay signatures without rerunning the router."""
    evidence = tree["evidence"]
    check(tree["parent"]["record_id"] == parent["record_id"], "coverage parent changed")
    scope = exposure.request_scope(parent)
    rows, ids = _requests(parent, packet, evidence["signal_evidence_sha256"], scope)

    def counts(keys):
        return Counter(scope[k] for k in keys)

    expected, observed = counts(scope), counts(rows)
    affected = set()
    existing = set()
    profile = evidence.get("parent_diagnostics", {}).get("tool_search")
    by_task = defaultdict(list)
    classes = []
    replay = evidence.get("exposure") or {}
    uncertain = replay.get("evaluated_requests", len(rows)) < len(rows)
    for family in tree["root"]["families"]:
        for node in family["classes"]:
            coordinates = [
                c
                for c in parameter_space.coordinates(node)
                if c["class_id"] in candidates
            ]
            edits = [c["class_id"] for c in coordinates]
            if not edits:
                continue
            keys, partial = _deliveries(node, rows, ids)
            uncertain |= partial
            affected.update(keys)
            changes = counts(keys)
            impact = {}
            if profile:
                # One baseline edit can be an alias of a structural proposal.
                # Compare only coordinates that the current stage can dispatch.
                extra = [
                    c["class_id"]
                    for c in coordinates
                    if c["proposal"]["space"].get("tool_search")
                ]
                if len(extra) < len(edits):
                    existing.update(keys)
                direction = node["directions"]
                impact = {
                    "extra_edits": extra,
                    "passed_tasks": sum(
                        parent["cases"][t]["correct"] is True for t in changes
                    ),
                    "strong_call_delta": direction["toward_strong"]
                    - direction["toward_fast"],
                }
            for task in changes:
                by_task[task].append(node["class_id"])
            classes.append(
                {
                    "class_id": node["class_id"],
                    "edits": edits,
                    "partial": partial,
                    "changed_requests": len(keys),
                    "by_task": dict(sorted(changes.items())),
                    "failed_tasks": sum(
                        parent["cases"][t]["correct"] is False for t in changes
                    ),
                    "directions": node.get("directions"),
                    **(
                        {"intervention": node["intervention"]}
                        if "intervention" in node
                        else {}
                    ),
                    **impact,
                }
            )

    changed = counts(affected)
    milliseconds = Counter()
    untimed = set()
    for key in sorted(affected):
        task = scope[key]
        duration = rows[key].get("duration_ms")
        if (
            type(duration) not in (int, float)
            or not math.isfinite(duration)
            or duration < 0
        ):
            untimed.add(task)
        else:
            milliseconds[task] += duration
    tasks = {}
    for task, case in sorted(parent["cases"].items()):
        complete = observed[task] > 0 and observed[task] == expected[task]
        if changed[task]:
            status = "affected"
        elif not complete or uncertain:
            status = "unknown"
        elif not classes:
            status = "no_eligible_edit"
        else:
            status = "unchanged"
        tasks[task] = {
            "status": status,
            "passed": case["correct"],
            "seconds": case["seconds"],
            "observed_requests": observed[task],
            "expected_requests": expected[task],
            "changed_requests": changed[task],
            "exposure_seconds": (
                None if task in untimed else round(milliseconds[task] / 1000, 3)
            ),
            "classes": sorted(by_task[task]),
        }
    untouched = sorted(
        (t for t, v in tasks.items() if v["status"] == "unchanged"),
        key=lambda t: (-tasks[t]["seconds"], t),
    )
    diagnostics = {}
    if profile and "by_task" in profile:
        diagnostics["tool_search"] = _tool_impact(
            profile,
            tasks,
            affected,
            existing,
            counts,
            uncertain or expected != observed,
        )
    return {
        "scope": "fixed_development_prefixes",
        **diagnostics,
        "eligible_edits": len(candidates),
        "zero_behavior_edits": sorted(
            c["class_id"]
            for node in tree["root"]["excluded_classes"]
            if node.get("pruned") and node.get("editable") and not node.get("parent")
            for c in parameter_space.coordinates(node)
            if c.get("config_sha256")
            and (allowed is None or c["config_sha256"] in allowed)
        ),
        "behavior_classes": len(classes),
        "first_intervention_groups": (
            len({c["intervention"]["group"] for c in classes})
            if all("intervention" in c for c in classes)
            else None
        ),
        "expected_requests": len(scope),
        "observed_requests": len(rows),
        "changed_requests": len(affected),
        "exposure_seconds": (
            None if untimed else round(sum(milliseconds.values()) / 1000, 3)
        ),
        "affected_tasks": len(changed),
        "failed_tasks": sum(v["passed"] is False for v in tasks.values()),
        "affected_failures": sum(tasks[t]["passed"] is False for t in changed),
        "unchanged_by_seconds": untouched,
        "uncovered_failures": [t for t in untouched if tasks[t]["passed"] is False],
        "partial": uncertain
        or expected != observed
        or not all(observed[t] for t in tasks),
        "by_task": tasks,
        "classes": classes,
    }
