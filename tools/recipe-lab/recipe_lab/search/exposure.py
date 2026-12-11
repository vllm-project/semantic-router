"""Count the recorded requests each declared edit class would re-route.

A signal-evidence packet keeps the observed decision and the decision model's
signal values for every request. Choice, rank and first-tool edits leave those
facts unchanged: they only alter the recipe, so the same recorded values can
be replayed against the edited rules. A row whose parent replay disagrees with
its recorded decision is reported as a mismatch and excluded from the counts.

Projection-boundary edits are listed without a count: the packet records the
projection names the parent emitted, not the scores needed to re-derive them
under a moved boundary.
"""

from __future__ import annotations

import json
from pathlib import Path

from recipe_lab.actions.choice_action import apply_choice
from recipe_lab.actions.first_tool_action import first_tool_edit
from recipe_lab.actions.priority_action import apply_priority
from recipe_lab.core.loop_evidence import check, digest
from recipe_lab.core.loop_evidence import target as route_target
from recipe_lab.search import rule_replay

SCHEMA = "recipe-lab-exposure-v1"
PACKET_SCHEMA = "recipe-lab-signal-evidence-v1"


def load(path):
    """Read one signal-evidence packet and its per-request rows."""
    raw = Path(path).read_bytes()
    packet = json.loads(raw)
    check(
        packet.get("schema") == PACKET_SCHEMA,
        "expected a signal-evidence packet",
    )
    rows = packet.get("requests")
    check(isinstance(rows, list), "signal-evidence packet lacks requests")
    for row in rows:
        check(
            isinstance(row, dict)
            and isinstance(row.get("request_id"), str)
            and row["request_id"]
            and isinstance(row.get("decision"), str)
            and row["decision"],
            "signal-evidence rows need a request_id and a recorded decision",
        )
    return raw, rows


def _space(action, schema, base_sha, public, recipe_name, **fields):
    return json.dumps(
        {
            "schema": schema,
            "action": action,
            "base_config_sha256": base_sha,
            "public_model": public,
            "recipe": recipe_name,
            **fields,
        }
    ).encode()


def _materialize(doc, action, raw, value, *, base_sha, public):
    kwargs = {"public_model": public, "config_sha256": base_sha}
    if action == "decision_priority":
        changed, _ = apply_priority(doc, raw, priority=value, **kwargs)
    elif action == "choice_label":
        changed, _ = apply_choice(doc, raw, label=value, **kwargs)
    else:
        changed, _ = first_tool_edit(doc, raw, model=value, **kwargs)
    return changed


def _entries(inventory, recipe_name, base_sha, public):
    """Every editable class of the families the recorded facts can replay."""
    for target in inventory.get("decision_priorities") or []:
        if not target.get("editable"):
            continue
        for item in target.get("classes") or []:
            value = item["priority"]
            raw = _space(
                "decision_priority",
                "recipe-lab-priority-space-v1",
                base_sha,
                public,
                recipe_name,
                decision=target["decision"],
                allowed_priorities=[value],
            )
            yield (
                {
                    "family": "decision_priority",
                    "decision": target["decision"],
                    "class": value,
                    "crosses": item.get("crosses"),
                },
                "decision_priority",
                raw,
                value,
            )
    for target in inventory.get("choice_labels") or []:
        if not target.get("editable"):
            continue
        for label in target.get("classes") or []:
            raw = _space(
                "choice_label",
                "recipe-lab-choice-space-v1",
                base_sha,
                public,
                recipe_name,
                decision=target["decision"],
                signal=target["signal"],
                before_label=target["current_label"],
                allowed_labels=[label],
            )
            yield (
                {
                    "family": "choice_label",
                    "decision": target["decision"],
                    "signal": target["signal"],
                    "before_label": target["current_label"],
                    "class": label,
                },
                "choice_label",
                raw,
                label,
            )
    for target in inventory.get("projection_boundaries") or []:
        if not target.get("editable"):
            continue
        for value in target.get("classes") or []:
            yield (
                {
                    "family": "projection_boundary",
                    "mapping": target["mapping"],
                    "upper_band": target["upper_band"],
                    "lower_band": target["lower_band"],
                    "class": value,
                    "changed_requests": None,
                    "reason": "recorded projections are names, not rescorable values",
                },
                None,
                None,
                None,
            )
    binding = ((inventory.get("families") or {}).get("binding") or {}).get(
        "first_tool_model"
    ) or {}
    for target in binding.get("targets") or []:
        if not target.get("editable"):
            continue
        for model in target.get("allowed_models") or []:
            if model == target.get("current_model"):
                continue
            fields = {
                "decision": target["decision"],
                "tools_signal": target["tools_signal"],
                "disabled_signal": target["disabled_signal"],
                "allowed_models": target["allowed_models"],
            }
            if target.get("assistant_signal") is not None:
                fields["assistant_signal"] = target["assistant_signal"]
            raw = _space(
                "first_tool_model",
                "recipe-lab-first-tool-space-v1",
                base_sha,
                public,
                recipe_name,
                **fields,
            )
            yield (
                {
                    "family": "first_tool_model",
                    "decision": target["decision"],
                    "class": model,
                    "before_model": target["current_model"],
                },
                "first_tool_model",
                raw,
                model,
            )


def annotate(doc, space, path, *, public, strong, fast, base_sha):
    """Count changed routes for every re-playable edit class on this parent."""
    check(strong != fast, "distinct planning models are required")
    raw_packet, rows = load(path)
    inventory = space["inventory"]
    parent = route_target(doc, public)
    unknown = {}
    parent_routes = []
    mismatches = 0
    for row in rows:
        decision = rule_replay.select(parent, row, unknown)
        if (decision or {}).get("name") != row["decision"]:
            mismatches += 1
            continue
        parent_routes.append((row, rule_replay.route(decision)))
    entries = []
    for entry, action, raw, value in _entries(
        inventory, inventory["recipe"], base_sha, public
    ):
        if action is None:
            entries.append(entry)
            continue
        try:
            changed = _materialize(
                doc, action, raw, value, base_sha=base_sha, public=public
            )
        except ValueError as error:
            entries.append({**entry, "materialization_blocker": str(error)})
            continue
        child = route_target(changed, public)
        child_unknown = {}
        replayed = unknown_routes = 0
        for row, before in parent_routes:
            after, undecided = rule_replay.select_status(child, row, child_unknown)
            if undecided:
                # A missing higher-priority score can fall through to a lower
                # lane; that is not a confirmed route change.
                unknown_routes += 1
            elif rule_replay.route(after) != before:
                replayed += 1
        entries.append(
            {
                **entry,
                "changed_requests": replayed,
                "unknown_routes": unknown_routes,
                "unknown_conditions": dict(sorted(child_unknown.items())),
            }
        )
    return {
        "schema": SCHEMA,
        "packet_sha256": digest(raw_packet),
        "rows": len(rows),
        "evaluated_requests": len(parent_routes),
        "parent_mismatches": mismatches,
        "unknown_conditions": dict(sorted(unknown.items())),
        "entries": entries,
    }
