"""Nominate two interacting native edits using four routes on the same dev requests."""

import json
from collections import Counter, defaultdict
from itertools import combinations

from recipe_lab.actions import native_action, projection_action
from recipe_lab.core.loop_evidence import check, digest, target
from recipe_lab.evidence.signal_evidence import request_key
from recipe_lab.search import (
    parent_diagnostics,
    prefix_prior,
    projection_candidates,
    rule_replay,
)


def _lanes(recipe, proposal):
    """Find the rule consumers or the lanes crossed by a rank move."""
    space = proposal["space"]
    action = space["action"]
    decision = space.get("decision")
    if action == "decision_priority":
        lanes = {d["name"]: d["priority"] for d in recipe["decisions"]}
        if decision not in lanes:
            return set()
        low, high = sorted((lanes[decision], proposal["value"]))
        return {name for name, rank in lanes.items() if low <= rank <= high}
    if decision:
        return {decision}
    if action == "projection_boundary":
        signals = {
            name
            for name, (mapping, _) in parent_diagnostics.projection_sources(
                recipe
            ).items()
            if mapping["name"] == space["mapping"]
        }
        kind = "projection"
    elif action == "semantic_cutoff":
        signals, kind = {space["signal"]}, "systemone"
    else:
        return set()
    return {
        lane["name"]
        for lane in recipe["decisions"]
        if any(
            leaf.get("type") == kind and leaf.get("name") in signals
            for _, leaf in parent_diagnostics.rule_leaves(lane.get("rules") or {})
        )
    }


def _recorded_policy(ref, row):
    """Use the backend and only reasoning dimensions observable on this prefix.

    The Router reports the dispatched on/off state, not the provider's symbolic
    enabled/adaptive mode or the final values of arbitrary recipe plugins.
    An omitted target effort cannot prove a change from the recorded effort.
    """
    model = ref["model"]
    mode = effort = None
    if model == row.get("selected_model") and row.get("reasoning_mode") in (
        "on",
        "off",
    ):
        mode = "on" if ref.get("use_reasoning", False) else "off"
        if mode == "on" and row.get("reasoning_effort"):
            effort = ref.get("reasoning_effort") or row["reasoning_effort"]
    return json.dumps([model, mode, effort])


def _matches_reasoning(lane, row):
    ref = lane["modelRefs"][0]
    mode = row.get("reasoning_mode")
    if mode and mode != ("on" if ref.get("use_reasoning", False) else "off"):
        return False
    observed = row.get("reasoning_effort")
    return not (
        ref.get("use_reasoning")
        and ref.get("reasoning_effort")
        and observed
        and ref["reasoning_effort"] != observed
    )


def routes(recipe, rows, steps=()):
    """Return actual decision, backend and settings. Unknown inputs stay unknown."""
    sources = parent_diagnostics.projection_sources(recipe)
    moved = {
        step["space"]["mapping"]
        for step in steps
        if step["space"]["action"] == "projection_boundary"
    }
    count_signals = {
        step["space"]["upper_signal"]
        for step in steps
        if step["space"]["action"] == "tool_result_window_upper"
    }
    cutoffs = {
        step["space"]["signal"]
        for step in steps
        if step["space"]["action"] == "semantic_cutoff"
    }

    read_cutoff = rule_replay.edited_leaf_reader(cutoffs)

    def read(recipe, row, leaf):
        kind, name = leaf.get("type"), leaf.get("name")
        if kind == "systemone" and name in cutoffs:
            return read_cutoff(recipe, row, leaf)
        if (
            kind == "conversation"
            and name in count_signals
            and (
                type((row.get("signal_values") or {}).get(f"conversation:{name}"))
                not in (int, float)
            )
        ):
            return None
        if (
            kind == "projection"
            and name in sources
            and sources[name][0]["name"] in moved
        ):
            mapping = sources[name][0]
            projected = projection_candidates.projection_row(
                recipe, {"mapping": mapping["name"]}, row
            )
            return None if projected is None else name in projected["projections"]
        return parent_diagnostics.leaf_value(recipe, row, leaf, sources)

    result = []
    for row in rows:
        try:
            lane = rule_replay.select(
                recipe, row, require_decidable=True, evaluate_leaf=read
            )
        except rule_replay.UndecidableRouteError:
            lane = None
        model = parent_diagnostics.single_model(lane)
        result.append(
            (lane["name"], model, _recorded_policy(lane["modelRefs"][0], row))
            if model
            else None
        )
    return result


def _signature(vector):
    return tuple(route[2] for route in vector) if all(vector) else None


def _four_way(rows, scope, vectors, strong, fast, limits, parent_sha, candidate_sha):
    parent, left, right, child = vectors
    by_task = defaultdict(Counter)
    directions, evidence, changes, behavior = Counter(), [], [], []
    milliseconds = 0
    delivered = []
    for row, c, a, b, ab in zip(rows, parent, left, right, child, strict=True):
        key = request_key(row)
        task = scope[key]
        stats = by_task[task]
        stats["dispatches"] += 1
        stats["observed"] += 1
        # A second edit can restore the parent on some prefixes while leaving
        # others rerouted. A restored prefix proves interaction but saves no time.
        if (c[2] == a[2] and b[2] != ab[2]) or (c[2] == b[2] and a[2] != ab[2]):
            evidence.append(
                {
                    "request": key,
                    "task": task,
                    **{
                        arm: {
                            "decision": result[0],
                            "model": result[1],
                            "delivery_sha256": digest(result[2].encode()),
                        }
                        for arm, result in (("C", c), ("A", a), ("B", b), ("AB", ab))
                    },
                }
            )
        if c[2] == ab[2]:
            continue
        behavior.append((key, ab[2]))
        delivered.append((row, c, ab))
        duration = row.get("duration_ms") or 0
        milliseconds += duration
        stats["changed"] += 1
        stats["exposure_seconds"] += duration / 1000
        direction = (
            "toward_fast"
            if ab[1] == fast and c[1] != fast
            else "toward_strong" if ab[1] == strong and c[1] != strong else "other"
        )
        directions[direction] += 1
        changes.append(
            {
                "request_id": row["request_id"],
                "task": task,
                "before_decision": c[0],
                "after_decision": ab[0],
                "before_model": c[1],
                "after_model": ab[1],
                "duration_ms": duration,
            }
        )
    model_changes = sum(
        change["before_model"] != change["after_model"] for change in changes
    )
    seconds = round(milliseconds / 1000, 3)
    return {
        "changed_requests": len(changes),
        "changed_rows": changes,
        "signature": [key for key, _ in behavior],
        "route_digest": digest(json.dumps(behavior, sort_keys=True).encode()),
        "exposure_seconds": seconds,
        "delivery": {
            "model_changes": model_changes,
            "same_model_policy_changes": len(changes) - model_changes,
            "decision_only": 0,
            "exposure_seconds": seconds,
            "prefix_prior": prefix_prior.summarize(
                delivered, limits, parent_sha, candidate_sha
            ),
        },
        "directions": dict(directions),
        "by_task": {task: dict(stats) for task, stats in sorted(by_task.items())},
        "witness_count": len(evidence),
        "witnesses": evidence[:3],
        "dispatches": len(rows),
        "observed": len(rows),
        "unknown": 0,
        "parent_mismatches": 0,
    }


def _parent_routes(recipe, rows, scope):
    check(
        scope and set(scope) == {request_key(row) for row in rows},
        "incomplete development prefix coverage",
    )
    vector = routes(recipe, rows)
    check(
        all(
            outcome
            and row.get("decision_strategy", "priority") == "priority"
            and not row.get("tiered_ranking")
            and (row.get("decision"), row.get("selected_model")) == outcome[:2]
            for row, outcome in zip(rows, vector, strict=True)
        ),
        "parent decision or model could not be verified",
    )
    decisions = {lane["name"]: lane for lane in recipe["decisions"]}
    check(
        all(
            _matches_reasoning(decisions[outcome[0]], row)
            for row, outcome in zip(rows, vector, strict=True)
        ),
        "parent reasoning settings disagree with dispatch evidence",
    )
    return vector


def replay(
    doc,
    plan,
    rows,
    scope,
    *,
    public,
    strong,
    fast,
    base_sha,
    parent=None,
    singles=None,
    interventions=None,
):
    steps = plan["steps"]
    recipe = target(doc, public)
    check(
        len(steps) == 2  # noqa: PLR2004
        and _lanes(recipe, steps[0]) & _lanes(recipe, steps[1]),
        "no shared rule consumer or priority crossing",
    )
    rows = sorted((row for row in rows if request_key(row) in scope), key=request_key)
    parent = _parent_routes(recipe, rows, scope) if parent is None else parent
    args = {"public_model": public, "config_sha256": base_sha}
    if singles is None:
        singles = []
        for step in steps:
            changed, _ = native_action.apply(
                doc, json.dumps(step["space"]).encode(), step["value"], **args
            )
            singles.append(routes(target(changed, public), rows, [step]))
    check(
        all(_signature(vector) is not None for vector in singles),
        "undecidable single edit",
    )
    child, action = native_action.apply(doc, json.dumps(plan).encode(), "apply", **args)
    vector = routes(target(child, public), rows, steps)
    signature = _signature(vector)
    check(signature is not None, "undecidable joint edit")
    check(
        signature not in [_signature(parent), *map(_signature, singles)],
        "joint repeats parent or single edit behavior",
    )
    stats = _four_way(
        rows,
        scope,
        [parent, *singles, vector],
        strong,
        fast,
        prefix_prior.model_limits(doc),
        base_sha,
        action["config_sha256"],
    )
    check(stats["witness_count"], "no observed unmasking on development requests")
    if interventions is not None:
        changes = [
            (row, before, after)
            for row, before, after in zip(rows, parent, vector, strict=True)
            if before[2] != after[2]
        ]
        interventions.record(
            stats["route_digest"], rows, changes, target(child, public)
        )
    return action["config_sha256"], signature, stats


def _conditional_boundaries(recipe, step, rows, vector, base_sha, public):
    """Sample cuts on traffic exposed by this rule edit in its own consumer."""
    if step["space"]["action"] not in (
        "remove_rule_branch",
        "choice_label",
        "toggle_conversation_condition",
    ) or not all(vector):
        return
    boundaries = projection_action.targets(recipe)
    relevant = [
        boundary
        for boundary in boundaries
        if step["space"]["decision"]
        in _lanes(
            recipe,
            {
                "space": {
                    "action": "projection_boundary",
                    "mapping": boundary["mapping"],
                }
            },
        )
    ]
    projection_candidates.refine(
        recipe,
        relevant,
        [(row, route[:2]) for row, route in zip(rows, vector, strict=True)],
    )
    for boundary in relevant:
        if boundary.get("candidate_source") == "observed_routes":
            space = projection_action.edit_space(
                boundary, recipe["name"], base_sha, public
            )
            for value in boundary["classes"]:
                yield projection_action.class_id(boundary, value, boundaries), {
                    "space": space,
                    "value": value,
                }


def discover(
    doc,
    proposals,
    rows,
    scope,
    *,
    public,
    strong,
    fast,
    base_sha,
    declared=(),
    pinned=False,
    interventions=None,
):
    recipe = target(doc, public)
    rows = sorted((row for row in rows if request_key(row) in scope), key=request_key)
    reasons = Counter()
    examples = {}

    def reject(reason, paths=None):
        reasons[reason] += 1
        if paths:
            examples.setdefault(reason, paths)

    try:
        parent = _parent_routes(recipe, rows, scope)
    except ValueError as exc:
        reject(str(exc))
        return {}, {"status": "insufficient_evidence", "reasons": dict(reasons)}

    steps = {key: step for key, (_, step) in proposals.items()}
    singles, lanes, parameter = {}, {}, {}

    def register(key, step):
        if key not in singles:
            changed, _ = native_action.apply(
                doc,
                json.dumps(step["space"]).encode(),
                step["value"],
                public_model=public,
                config_sha256=base_sha,
            )
            child = target(changed, public)
            singles[key] = routes(child, rows, [step])
            lanes[key] = _lanes(recipe, step)
            parameter[key] = native_action.parameter(step["space"])
            return child
        return None

    conditional = {}
    for key, step in steps.items():
        child = register(key, step)
        if not pinned:
            conditional[key] = dict(
                _conditional_boundaries(
                    child, step, rows, singles[key], base_sha, public
                )
            )
    single_behaviors = {_signature(vector) for vector in singles.values()}
    plans = []
    if not pinned:
        by_lane = defaultdict(list)
        for key, consumers in lanes.items():
            for consumer in consumers:
                by_lane[consumer].append(key)
        linked = {
            pair for keys in by_lane.values() for pair in combinations(sorted(keys), 2)
        }
        for key, boundaries in conditional.items():
            for cut, proposal in boundaries.items():
                if cut not in steps:
                    steps[cut] = proposal
                    register(cut, proposal)
                linked.add(tuple(sorted((key, cut))))
        for a, b in sorted(linked):
            if parameter[a] != parameter[b] and lanes[a] & lanes[b]:
                for first, second in ((a, b), (b, a)):
                    plans.append(
                        (
                            [first, second],
                            {
                                "schema": "recipe-lab-joint-space-v1",
                                "action": "joint_edit",
                                "recipe": recipe["name"],
                                "public_model": public,
                                "base_config_sha256": base_sha,
                                "steps": [steps[first], steps[second]],
                            },
                        )
                    )
    for plan in declared:
        native_action.apply(
            doc,
            json.dumps(plan).encode(),
            "apply",
            public_model=public,
            config_sha256=base_sha,
        )
        keys = []
        for step in plan["steps"]:
            key = next((k for k, v in steps.items() if v == step), None)
            if key is None:
                key = (
                    step["space"]["action"]
                    + ":"
                    + digest(json.dumps(step, sort_keys=True).encode())
                )
                register(key, step)
            single_behaviors.add(_signature(singles[key]))
            keys.append(key)
        plans.append((keys, plan))
    found = {}
    for path, plan in plans:
        a, b = path
        if parameter[a] == parameter[b] or not lanes[a] & lanes[b]:
            reject("no shared rule consumer or priority crossing", path)
            continue
        try:
            config, behavior, stats = replay(
                doc,
                plan,
                rows,
                scope,
                public=public,
                strong=strong,
                fast=fast,
                base_sha=base_sha,
                parent=parent,
                singles=[singles[a], singles[b]],
                interventions=interventions,
            )
        except ValueError as exc:
            reject(str(exc), path)
            continue
        if behavior in single_behaviors:
            reject("an available single edit already has this behavior", path)
            continue
        if config not in found:
            found[config] = {
                "proposal": {"space": plan, "value": "apply"},
                "paths": [],
                "consumers": sorted(lanes[a] & lanes[b]),
                **stats,
            }
        if path not in found[config]["paths"]:
            found[config]["paths"].append(path)
    return found, {
        "status": "complete",
        "insufficient_paths": sum(
            reasons[key]
            for key in ("undecidable single edit", "undecidable joint edit")
        ),
        "attempted_paths": len(plans),
        "eligible_configs": len(found),
        "reasons": dict(reasons),
        "examples": examples,
    }
