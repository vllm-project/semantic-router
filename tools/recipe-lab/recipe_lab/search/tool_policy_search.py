"""Project independently replayed tool-policy deliveries onto the dev tree."""

import json
from collections import Counter
from pathlib import Path

from recipe_lab.actions import tool_policy
from recipe_lab.core.loop_evidence import check, digest, require_isolated
from recipe_lab.evidence.signal_evidence import request_key
from recipe_lab.search import (
    control_map,
    exposure,
    parameter_space,
    prefix_prior,
    tool_policy_replay,
    window_replay,
)


def present(path):
    return path is not None and "tool_policy_replay" in json.loads(
        Path(path).read_bytes()
    )


def _verify(packet, candidates, rows, base, public, strong, fast):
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
    routes = proof["routes"]
    for state in routes.values():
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
    return {k: v for k, v in state.items() if k != "strong_mask"}


def _node(candidate, sha, routes, rows, limits, base, strong, fast):
    mask = routes[sha]["strong_mask"]
    changes = []
    suppressed = Counter()
    counts = {"toward_fast": 0, "toward_strong": 0, "other": 0}
    for bit, row in zip(mask, rows, strict=True):
        after = strong if bit == "1" else fast
        before = row["selected_model"]
        if before != after:
            if after == strong:
                suppressed.update(
                    set((row.get("tool_window") or {}).get("suppressed", {}).values())
                )
            counts["toward_strong" if bit == "1" else "toward_fast"] += 1
            changes.append((row, (row["decision"], before), (None, after)))
    directions = [k for k, v in counts.items() if v]
    seconds = round(sum(row.get("duration_ms") or 0 for row, _, _ in changes) / 1000, 3)
    proposal = candidate["proposal"]
    return {
        "family": candidate["family"],
        "class_id": candidate["class_id"],
        "parameter_key": parameter_space.parameter_key(candidate["class_id"]),
        "representative": proposal["value"],
        "config_sha256": sha,
        "source": "native_tool_replay",
        "proposal": proposal,
        "editable": True,
        "direction": directions[0] if len(directions) == 1 else "ambiguous",
        "signature": sorted(request_key(row) for row, _, _ in changes),
        "route_digest": digest(mask.encode()),
        "partial": False,
        "changed_requests": len(changes),
        "directions": counts,
        "magnitude": seconds,
        "exposure_seconds": seconds,
        "delivery": {
            "model_changes": len(changes),
            "same_model_policy_changes": 0,
            "decision_only": 0,
            "exposure_seconds": seconds,
            "prefix_prior": prefix_prior.summarize(changes, limits, base, sha),
        },
        "window_summary": {
            **_summary(routes[sha]),
            "parent_suppressions_on_added_strong": dict(suppressed),
        },
    }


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
    parent_scope=None
):
    raw, rows = exposure.load(path, expected_config=base)
    keys = {request_key(row) for row in rows}
    if scope is not None:
        check(
            keys == set(scope) and parent_scope and set(parent_scope) <= keys,
            "tool-policy replay must cover exactly the measured development scope",
        )
    candidates = tool_policy_replay.inventory(doc, public, strong, fast, base)
    routes = _verify(json.loads(raw), candidates, rows, base, public, strong, fast)
    limits = prefix_prior.model_limits(doc)
    classes, families = [], []
    for name in (tool_policy.LIMIT, tool_policy.POLICY, "joint"):
        ordered = control_map.row(controls, name)["ordered"]
        ids = []
        for sha, candidate in candidates.items():
            if candidate["family"] != name:
                continue
            payload = _node(candidate, sha, routes, rows, limits, base, strong, fast)
            ids.append(payload["class_id"])
            classes.append(
                {
                    **make_class({**payload, "ordered": ordered}),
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
    recipe = require_isolated(doc, public)
    parent_rows = [
        r for r in rows if parent_scope is None or request_key(r) in parent_scope
    ]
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
        },
    }
    if any(d.get("tool_turn_hold") for d in recipe["decisions"]):
        result["parent_diagnostics"]["window_audit"] = window_replay.parent_summary(
            recipe, parent_rows
        )
    return result, classes, families
