"""Project independently replayed tool-policy deliveries onto the dev tree."""

import json
from collections import Counter
from pathlib import Path

from recipe_lab.actions import generation, tool_policy
from recipe_lab.core.loop_evidence import (
    check,
    digest,
    require_isolated,
)
from recipe_lab.core.loop_evidence import sha as checked_sha
from recipe_lab.evidence.signal_evidence import load_packet, request_key
from recipe_lab.search import (
    control_map,
    parameter_space,
    prefix_prior,
    rule_replay,
    tool_policy_replay,
    window_replay,
)


def present(path):
    return path is not None and "tool_policy_replay" in json.loads(
        Path(path).read_bytes()
    )


def _verify(packet, candidates, rows, base, public, strong, fast):
    check(
        isinstance(packet.get("tool_policy_replay"), dict),
        "native tool-policy replay required",
    )
    proof = dict(packet["tool_policy_replay"])
    sha = proof.pop("sha256", None)
    check(
        sha == tool_policy_replay.fingerprint(proof)
        and proof["schema"] == tool_policy_replay.SCHEMA
        and packet["router_config_sha256"] == proof["parent"] == base
        and proof["split"] == packet.get("split", "dev") == "dev"
        and (proof["public"], proof["strong"], proof["fast"]) == (public, strong, fast)
        and proof["requests_sha256"] == tool_policy_replay.fingerprint(rows)
        and set(proof["routes"]) == {base, *candidates},
        "invalid or stale tool-policy replay",
    )
    checked_sha(proof.get("helper_sha256"))
    checked_sha(proof.get("prefixes_sha256"))
    check(
        not (packet.get("coverage") or {}).get("excluded"),
        "tool-policy replay needs unfiltered development requests",
    )
    routes = proof["routes"]
    for sha, state in routes.items():
        if sha != base and candidates[sha]["family"] == generation.ACTION:
            check(
                state["strong_mask"] == routes[base]["strong_mask"],
                "a generation limit cannot change model selection",
            )
        if "policy_mask" in state:
            check(
                isinstance(state["policy_mask"], str)
                and len(state["policy_mask"]) == len(rows)
                and not set(state["policy_mask"]) - {"0", "1"},
                "invalid delivery policy vector",
            )
            checked_sha(state["policy_digest"])
        mask = state["strong_mask"]
        check(
            isinstance(mask, str)
            and len(mask) == len(rows)
            and not set(mask) - {"0", "1"}
            and mask.count("1") == state["strong_calls"],
            "incomplete tool-policy delivery vector",
        )
    for bit, row in zip(routes[base]["strong_mask"], rows, strict=True):
        check(
            row["selected_model"] == (strong if bit == "1" else fast),
            "parent delivery changed",
        )
    return routes


def _summary(state):
    return {k: v for k, v in state.items() if k not in ("strong_mask", "policy_mask")}


def _verified(doc, raw, rows, base, public, strong, fast, scope):
    if scope is not None:
        check(
            {request_key(row) for row in rows} == set(scope),
            "tool-policy replay must cover exactly the measured development scope",
        )
    packet = json.loads(raw)
    proof = packet.get("tool_policy_replay")
    check(isinstance(proof, dict), "native tool-policy replay required")
    candidates = tool_policy_replay.inventory(
        doc, public, strong, fast, base, search=proof.get("tool_search")
    )
    routes = _verify(packet, candidates, rows, base, public, strong, fast)
    return candidates, routes, packet["tool_policy_replay"]


def _deliveries(rows, state, candidate, strong, fast):
    policy = state.get("policy_mask", "0" * len(rows))
    for bit, change, row in zip(state["strong_mask"], policy, rows, strict=True):
        before = row["selected_model"]
        after = strong if bit == "1" else fast
        if candidate["family"] == generation.ACTION:
            changed = generation.exposure(row, candidate["proposal"])
        else:
            changed = change == "1" and before == after
        yield row, before, after, changed


def changed_requests(
    doc, space, value, raw, rows, *, scope, base, public, strong, fast
):
    """Recheck the same native delivery vectors used by the allocator."""
    check(scope, "tool-policy signature needs measured development requests")
    candidates, routes, proof = _verified(
        doc, raw, rows, base, public, strong, fast, scope
    )
    proposal = {"space": space, "value": value}
    selected = next(
        (key for key, c in candidates.items() if c["proposal"] == proposal), None
    )
    check(selected in candidates, "edit outside verified tool-policy inventory")
    state = routes[selected]
    by_task = {}
    changes = []
    for row, before, after, policy in _deliveries(
        rows, state, candidates[selected], strong, fast
    ):
        key = request_key(row)
        task = scope[key]
        stats = by_task.setdefault(task, Counter(added=0, removed=0))
        stats["dispatches"] += 1
        stats["observed"] += 1
        stats["before_hits"] += int(before == strong)
        stats["after_hits"] += int(after == strong)
        if policy is None:
            stats["uncertain_generation"] += 1
            continue
        if before == after and not policy:
            continue
        stats["changed"] += 1
        if before != after:
            stats["added" if after == strong else "removed"] += 1
        stats["exposure_seconds"] += (row.get("duration_ms") or 0) / 1000
        changes.append(
            {
                "request_id": key,
                "task": task,
                "before_model": before,
                "after_model": after,
                **({"policy_changed": True} if policy else {}),
                "duration_ms": row.get("duration_ms"),
            }
        )
    return {
        "signal_evidence_sha256": digest(raw),
        "native_replay": {
            "candidate_sha256": selected,
            **{
                key: proof[key]
                for key in ("helper_sha256", "prefixes_sha256", "sha256")
            },
        },
        "dispatches": len(rows),
        "observed": len(rows),
        "unknown": 0,
        "parent_mismatches": 0,
        "changed_requests": len(changes),
        "by_task": by_task,
        "changed_rows": changes,
    }


def _node(candidate, sha, routes, rows, limits, base, strong, fast, interventions=None):
    mask = routes[sha]["strong_mask"]
    changes = []
    suppressed = Counter()
    uncertain = Counter()
    counts = {"toward_fast": 0, "toward_strong": 0, "other": 0}
    for row, before, after, policy in _deliveries(
        rows, routes[sha], candidate, strong, fast
    ):
        if policy is None:
            progress = row.get("generation_progress")
            if progress not in (
                "answer_started",
                "reasoning_without_answer",
                "held_stream",
            ):
                progress = (
                    "canceled" if row.get("client_canceled") is True else "unknown"
                )
            uncertain[progress] += 1
        elif policy:
            counts["other"] += 1
            changes.append((row, (row["decision"], before), (row["decision"], after)))
        elif before != after:
            if after == strong:
                suppressed.update(
                    set((row.get("tool_window") or {}).get("suppressed", {}).values())
                )
            counts["toward_strong" if after == strong else "toward_fast"] += 1
            changes.append((row, (row["decision"], before), (None, after)))
    directions = [k for k, v in counts.items() if v]
    seconds = round(sum(row.get("duration_ms") or 0 for row, _, _ in changes) / 1000, 3)
    proposal = candidate["proposal"]
    # Identical model vectors can still carry different generation policies.
    policy_key = routes[sha].get("policy_digest", "")
    if candidate["family"] == generation.ACTION:
        policy_key = candidate["class_id"]
    route_digest = digest((mask + policy_key).encode())
    if interventions is not None and not uncertain:
        interventions.record(route_digest, rows, changes)
    return {
        "family": candidate["family"],
        "class_id": candidate["class_id"],
        "parameter_key": parameter_space.parameter_key(candidate["class_id"]),
        "representative": proposal["value"],
        "config_sha256": sha,
        "source": "native_tool_replay",
        "proposal": proposal,
        "editable": True,
        "direction": (
            directions[0]
            if len(directions) == 1 and not counts["other"]
            else "ambiguous"
        ),
        "signature": sorted(request_key(row) for row, _, _ in changes),
        "route_digest": route_digest,
        "partial": bool(uncertain),
        **(
            {"unknown_conditions": {"generation_usage": uncertain.total()}}
            if uncertain
            else {}
        ),
        "changed_requests": len(changes),
        "directions": counts,
        "magnitude": seconds,
        "exposure_seconds": seconds,
        "delivery": {
            "model_changes": len(changes) - counts["other"],
            "same_model_policy_changes": counts["other"],
            "decision_only": 0,
            "exposure_seconds": seconds,
            "prefix_prior": prefix_prior.summarize(changes, limits, base, sha),
        },
        "window_summary": {
            **_summary(routes[sha]),
            "parent_suppressions_on_added_strong": dict(suppressed),
            **({"uncertain_generation": dict(uncertain)} if uncertain else {}),
        },
    }


def _bound_generation_probes(classes, options):
    """Reserve no evaluations. Limit the edits admitted on incomplete usage alone."""
    limit = options.get("max_uncertain_candidates", 1)
    ranked = []
    for node in classes:
        if (
            node["family"] != generation.ACTION
            or not node["partial"]
            or node["changed_requests"]
        ):
            continue
        summary = node["window_summary"]
        counts = summary["uncertain_generation"]
        # Stable ties preserve the declared value order and round-robin across sites.
        rank = tuple(
            counts.get(key, 0)
            for key in ("reasoning_without_answer", "held_stream", "canceled")
        )
        if any(rank):
            ranked.append((rank, node))
        else:
            node.update(editable=False, stage_exclusion="no_pre_answer_stall_evidence")
            summary["generation_probe"] = "no_stall_evidence"
    ranked.sort(key=lambda item: item[0], reverse=True)
    for i, (_, node) in enumerate(ranked):
        if i >= limit:
            # The stage index and the allocator must admit the same probes.
            node.update(editable=False, stage_exclusion="generation_probe_limit")
        node["window_summary"]["generation_probe"] = (
            "eligible" if i < limit else "limit"
        )


def _observations(recipe, rows, profile, scope):
    """Count observed parent leaves, without inferring missing values on held calls."""
    counts = {}
    for row in rows:
        task = scope[request_key(row)] if scope else None
        seen = counts.setdefault(task, Counter())
        if row["decision"] in profile["fixed_decisions"]:
            seen["fixed_side"] += 1
            continue
        unknown = False
        matched = False
        for name in profile["strong_triggers"]:
            key = f"conversation:{name}"
            if key not in (row.get("signal_values") or {}) and name not in (
                (row.get("signals") or {}).get("conversation") or []
            ):
                unknown = True
                continue
            value = rule_replay.leaf_state(
                recipe, row, {"type": "conversation", "name": name}
            )
            unknown |= value is None
            matched |= value is True
        if matched:
            seen["trigger_hit"] += 1
        elif unknown:
            seen["unknown"] += 1
        else:
            seen["no_trigger_hit"] += 1
    return counts


def project(
    doc,
    path,
    *,
    public,
    strong,
    fast,
    base,
    controls,
    make_class,
    scope=None,
    parent_scope=None,
    allowed_spaces=None,
    interventions=None,
):
    raw, rows = load_packet(path, expected_config=base)
    candidates, routes, proof = _verified(
        doc, raw, rows, base, public, strong, fast, scope
    )
    if scope is not None:
        check(
            parent_scope and set(parent_scope) <= set(scope),
            "tool-policy replay is missing the parent scope",
        )
    if allowed_spaces is not None:
        allowed = {tool_policy_replay.fingerprint(space) for space in allowed_spaces}
        spaces = {
            key: tool_policy_replay.fingerprint(c["proposal"]["space"])
            for key, c in candidates.items()
        }
        check(
            allowed and allowed <= set(spaces.values()),
            "declaration outside the parent tool-policy inventory",
        )
        candidates = {key: c for key, c in candidates.items() if spaces[key] in allowed}
    limits = prefix_prior.model_limits(doc)
    classes, families = [], []
    for name in (tool_policy.LIMIT, tool_policy.POLICY, generation.ACTION, "joint"):
        if name == generation.ACTION and not any(
            c["family"] == name for c in candidates.values()
        ):
            continue
        ordered = control_map.row(controls, name)["ordered"]
        ids = []
        for sha, candidate in candidates.items():
            if candidate["family"] != name:
                continue
            payload = _node(
                candidate, sha, routes, rows, limits, base, strong, fast, interventions
            )
            ids.append(payload["class_id"])
            numeric = (
                name != generation.ACTION
                or payload["representative"] != generation.INHERIT
            )
            classes.append(
                {
                    **make_class({**payload, "ordered": ordered and numeric}),
                    **payload,
                    "untried": True,
                }
            )
        families.append(
            {
                "family": name,
                "classes": ids,
                "ordered": ordered,
                "editable": bool(ids),
                "reason": None,
            }
        )
    options = (proof.get("tool_search") or {}).get("generation")
    if options:
        _bound_generation_probes(classes, options)
    recipe = require_isolated(doc, public)
    parent_rows = [
        r for r in rows if parent_scope is None or request_key(r) in parent_scope
    ]
    profile = tool_policy.search_profile(recipe, strong, fast, proof.get("tool_search"))
    observations = _observations(recipe, parent_rows, profile, parent_scope)
    profile["inventory_edits"] = len(routes) - 1
    profile["excluded_by_declaration"] = len(routes) - 1 - len(candidates)
    profile["parent_requests"] = dict(sum(observations.values(), Counter()))
    if parent_scope:
        profile["by_task"] = observations
    result = {
        "packet_sha256": digest(raw),
        "rows": len(rows),
        "evaluated_requests": len(rows),
        "entries": [],
        "parent_rows": len(parent_rows),
        "parent_mismatches": 0,
        "stateful_unknown_requests": 0,
        "unknown_conditions": {},
        "scope": {"requests": len(rows), "tasks": sorted(set((scope or {}).values()))},
        "parent_diagnostics": {
            "native_tool_replay": _summary(routes[base]),
            "tool_search": profile,
        },
    }
    if any(d.get("tool_turn_hold") for d in recipe["decisions"]):
        result["parent_diagnostics"]["window_audit"] = window_replay.parent_summary(
            recipe, parent_rows
        )
    return result, classes, families
