"""Count the recorded requests each declared edit class would re-route.

A signal-evidence packet keeps the observed decision and the decision model's
signal values for every request. Choice, rank and first-tool edits leave those
facts unchanged: they only alter the recipe, so the same recorded values can
be replayed against the edited rules. A row whose parent replay disagrees with
its recorded decision is reported as a mismatch and excluded from the counts.

Projection-boundary edits are replayed when the packet records the mapping
source score. Rows without that score are reported as unscored and never
justify a zero-behavior prune, because their route under the edited boundary is
unknown rather than unchanged.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

from recipe_lab.actions import condition_action
from recipe_lab.actions.choice_action import apply_choice
from recipe_lab.actions.first_tool_action import first_tool_edit
from recipe_lab.actions.priority_action import apply_priority
from recipe_lab.actions.projection_action import apply_projection
from recipe_lab.actions.semantic_space import apply_semantic
from recipe_lab.actions.window_action import apply_window, load_space, window_bounds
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
    elif action == "projection_boundary":
        changed, _ = apply_projection(doc, raw, value=value, **kwargs)
    elif action == "semantic_cutoff":
        changed, _ = apply_semantic(doc, raw, cutoff=value, **kwargs)
    elif action == "tool_result_window_upper":
        changed, _ = apply_window(doc, load_space(raw), upper=value, **kwargs)
    elif action == "toggle_conversation_condition":
        changed, _ = condition_action.apply_condition(doc, raw, present=value, **kwargs)
    elif action == "first_tool_model":
        changed, _ = first_tool_edit(doc, raw, model=value, **kwargs)
    else:
        raise ValueError(f"unsupported exposure edit action: {action}")
    return changed


def _window_entries(doc, recipe_name, base_sha, public, spaces):
    """Declared window uppers that are not the parent's current bound."""
    for raw in spaces:
        try:
            space = load_space(raw)
        except ValueError:
            continue
        if (
            space["base_config_sha256"] != base_sha
            or space["public_model"] != public
            or space["recipe"] != recipe_name
        ):
            continue
        try:
            lower, before = window_bounds(doc, space)
        except ValueError:
            continue
        for upper in space["allowed_upper"]:
            if upper == before:
                continue
            yield (
                {
                    "family": "tool_result_window_upper",
                    "decision": space["decision"],
                    "class": upper,
                    "lower": lower,
                    "before": before,
                },
                "tool_result_window_upper",
                raw,
                upper,
            )


def _condition_entries(doc, recipe_name, base_sha, public, spaces):
    """Declared conversation conditions whose opposite state is a candidate."""
    recipe = route_target(doc, public)
    for raw in spaces:
        try:
            space = condition_action.load_space(raw)
        except ValueError:
            continue
        if (
            space["base_config_sha256"] != base_sha
            or space["public_model"] != public
            or space["recipe"] != recipe_name
        ):
            continue
        try:
            current = condition_action.condition_state(recipe, space)
        except ValueError:
            continue
        for state in space["allowed_states"]:
            if state == current:
                continue
            yield (
                {
                    "family": "conversation_condition",
                    "decision": space["decision"],
                    "signal": space["condition"]["signal"],
                    "class": state,
                },
                "toggle_conversation_condition",
                raw,
                state,
            )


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
            raw = _space(
                "projection_boundary",
                "recipe-lab-projection-space-v1",
                base_sha,
                public,
                recipe_name,
                mapping=target["mapping"],
                upper_band=target["upper_band"],
                lower_band=target["lower_band"],
                before=target["current"],
                allowed_values=[value],
            )
            yield (
                {
                    "family": "projection_boundary",
                    "mapping": target["mapping"],
                    "upper_band": target["upper_band"],
                    "lower_band": target["lower_band"],
                    "class": value,
                },
                "projection_boundary",
                raw,
                value,
            )
    for target in inventory.get("semantic_thresholds") or []:
        if target.get("shape") != "direct_predicate" or not target.get("editable"):
            continue
        for cutoff in target.get("classes") or []:
            raw = _space(
                "semantic_cutoff",
                "recipe-lab-semantic-space-v1",
                base_sha,
                public,
                recipe_name,
                signal=target["signal"],
                decision=target["decision"],
                before=target["before"],
                allowed_cutoffs=[cutoff],
            )
            yield (
                {
                    "family": "semantic_cutoff",
                    "signal": target["signal"],
                    "decision": target["decision"],
                    "class": cutoff,
                },
                "semantic_cutoff",
                raw,
                cutoff,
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


def _band_matches(output, score):
    bounds = (
        ("gt", lambda a, b: a > b),
        ("gte", lambda a, b: a >= b),
        ("lt", lambda a, b: a < b),
        ("lte", lambda a, b: a <= b),
    )
    return all(
        check(score, output[name])
        for name, check in bounds
        if isinstance(output.get(name), (int, float))
        and not isinstance(output.get(name), bool)
    )


def _mapping(recipe, name):
    projections = recipe.get("projections")
    mappings = projections.get("mappings") if isinstance(projections, dict) else None
    for mapping in mappings or []:
        if isinstance(mapping, dict) and mapping.get("name") == name:
            return mapping
    return None


def _projection_row(recipe, entry, row):
    """Re-derive one row's projection names under the edited boundary."""
    mapping = _mapping(recipe, entry["mapping"])
    if mapping is None:
        return None
    score = (row.get("projection_scores") or {}).get(mapping.get("source"))
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return None
    outputs = [item for item in mapping.get("outputs") or [] if isinstance(item, dict)]
    names = {item.get("name") for item in outputs}
    kept = [name for name in row.get("projections") or [] if name not in names]
    matched = next(
        (item.get("name") for item in outputs if _band_matches(item, score)), None
    )
    if matched is not None:
        kept.append(matched)
    return {**row, "projections": sorted(set(kept))}


def _directions(changed, strong, fast):
    counts = {"toward_fast": 0, "toward_strong": 0, "other": 0}
    for _, before, after in changed:
        before_model, after_model = before[1], after[1]
        if after_model == fast and before_model != fast:
            counts["toward_fast"] += 1
        elif after_model == strong and before_model != strong:
            counts["toward_strong"] += 1
        else:
            counts["other"] += 1
    return counts


def annotate(doc, space, path, *, public, strong, fast, base_sha, edit_spaces=()):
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
    recorded = {str(key) for row in rows for key in (row.get("signal_values") or {})}
    spaces = [
        raw if isinstance(raw, bytes) else Path(raw).read_bytes() for raw in edit_spaces
    ]
    candidates = itertools.chain(
        _entries(inventory, inventory["recipe"], base_sha, public),
        _window_entries(doc, inventory["recipe"], base_sha, public, spaces),
        _condition_entries(doc, inventory["recipe"], base_sha, public, spaces),
    )
    for entry, action, raw, value in candidates:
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
        changed_rows, scored, unknown_routes = [], 0, 0
        for row, before in parent_routes:
            probe = row
            if action == "projection_boundary":
                probe = _projection_row(child, entry, row)
                if probe is None:
                    continue
                scored += 1
            after, undecided = rule_replay.select_status(child, probe, child_unknown)
            if undecided:
                # A missing higher-priority score can fall through to a lower
                # lane; that is not a confirmed route change.
                unknown_routes += 1
            elif rule_replay.route(after) != before:
                changed_rows.append((row, before, rule_replay.route(after)))
        summary = {
            **entry,
            "changed_requests": len(changed_rows),
            "unknown_routes": unknown_routes,
            "signature": sorted(row["request_id"] for row, _, _ in changed_rows),
            "exposure_seconds": round(
                sum(row.get("duration_ms") or 0 for row, _, _ in changed_rows) / 1000,
                3,
            ),
            "directions": _directions(changed_rows, strong, fast),
            "unknown_conditions": dict(sorted(child_unknown.items())),
        }
        if action == "projection_boundary":
            unscored = len(parent_routes) - scored
            summary["rows_with_score"] = scored
            summary["unscored_requests"] = unscored
            summary["partial"] = unscored > 0
            if not scored:
                summary.update(
                    changed_requests=None,
                    signature=None,
                    exposure_seconds=None,
                    directions=None,
                    reason="mapping source score not recorded",
                )
            elif unscored and not changed_rows:
                summary.update(
                    changed_requests=None,
                    signature=None,
                    exposure_seconds=None,
                    directions=None,
                    reason="mapping source score missing on some requests",
                )
        if action == "toggle_conversation_condition":
            if f"conversation:{entry['signal']}" not in recorded:
                summary.update(
                    changed_requests=None,
                    signature=None,
                    exposure_seconds=None,
                    directions=None,
                    reason="condition signal not recorded",
                    unreplayable=True,
                )
            elif child_unknown:
                summary["partial"] = True
        entries.append(summary)
    return {
        "schema": SCHEMA,
        "packet_sha256": digest(raw_packet),
        "rows": len(rows),
        "evaluated_requests": len(parent_routes),
        "parent_mismatches": mismatches,
        "unknown_conditions": dict(sorted(unknown.items())),
        "entries": entries,
    }
