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
from collections import Counter
from pathlib import Path

from recipe_lab.actions import (
    condition_action,
    generation,
    native_action,
    rule_branch_action,
)
from recipe_lab.actions.projection_action import edit_space as projection_space
from recipe_lab.actions.projection_action import targets as projection_targets
from recipe_lab.actions.window_action import (
    load_space,
    space_mapping,
    window_bounds,
)
from recipe_lab.core.loop_evidence import check, digest
from recipe_lab.core.loop_evidence import target as route_target
from recipe_lab.evidence import signal_evidence
from recipe_lab.evidence.signal_evidence import request_key as _row_key
from recipe_lab.planning.planning_space import native_edits
from recipe_lab.search import (
    parent_diagnostics,
    prefix_prior,
    projection_candidates,
    rule_replay,
)
from recipe_lab.search.projection_candidates import (
    projection_row as _projection_row,
)

SCHEMA = "recipe-lab-exposure-v1"
PACKET_SCHEMA = signal_evidence.SCHEMA
load = signal_evidence.load_packet


def _harness_ids(path, task):
    """Map one harness request log's join key to its task.

    The harness log carries both the request ID the runner saw and the router
    replay ID. The replay ID is preferred because a packet row is keyed by it;
    the request ID is the fallback for records captured before replay IDs were
    normalized. The DSH evidence receipt is not a harness log, so it yields
    nothing.
    """
    scope = {}
    if not path.is_file():
        return scope
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        headers = row.get("response_headers")
        if not isinstance(headers, dict):
            continue
        replay_id = headers.get("x-vsr-replay-id")
        key = (
            replay_id
            if isinstance(replay_id, str) and replay_id
            else row.get("request_id")
        )
        if isinstance(key, str) and key:
            scope[key] = task
    return scope


def _request_ids(path, task):
    """Read one evidence request file and its adjacent harness request logs."""
    scope = _harness_ids(path, task)
    seen = {path.resolve()}
    for depth in (6, 5, 4, 7):
        if len(path.parents) <= depth:
            continue
        log = path.parents[depth] / "requests.jsonl"
        if not log.is_file() or log.resolve() in seen:
            continue
        seen.add(log.resolve())
        scope.update(_harness_ids(log, task))
    if scope:
        return scope
    check(path.is_file(), f"measurement request file is missing: {path}")
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        request_id = row.get("request_id")
        if isinstance(request_id, str) and request_id:
            scope[request_id] = task
    return scope


def _evidence_task(path, cases):
    """Attribute one evidence path to a task without guessing.

    Episode-root logs sit under their task directory (`<task>/requests.jsonl`)
    or under a run directory named by the task (`runs/<task>/<part>/...`). A
    single-task measurement needs no path hint; a merged pair must carry one.
    """
    for depth in (2, 1, 0):
        if len(path.parents) > depth and path.parents[depth].name in cases:
            return path.parents[depth].name
    if len(cases) == 1:
        return next(iter(cases))
    return None


def request_scope(measurement):
    """Map the observed request IDs of one development measurement to its tasks.

    The DSH evidence receipt does not carry the router replay ID. The harness
    request log next to the episode root, or a per-task log kept beside a
    merged record, does; it is read from the pinned evidence path when
    available.
    """
    scope = {}
    cases = measurement.get("cases") or {}
    if measurement.get("format") == "routed":
        return {
            call["replay_id"]: task
            for task, case in cases.items()
            for call in case["usage"]["calls"]
        }
    for name in measurement.get("evidence") or {}:
        path = Path(name)
        if path.name != "requests.jsonl" or len(path.parents) < 1:
            continue
        task = _evidence_task(path, cases)
        if task is None:
            continue
        for request_id, task_name in _request_ids(path, task).items():
            scope.setdefault(request_id, task_name)
    return scope


def request_scope_many(measurements):
    """Merge the request scopes of several measurements without guessing."""
    scope = {}
    for measurement in measurements:
        for request_id, task in request_scope(measurement).items():
            scope.setdefault(request_id, task)
    return scope


MIN_EVALUATED_REQUESTS = 20
MIN_SCOPE_COVERAGE = 0.8


def require_scope_evidence(
    scope, *, dispatches, mismatches, observed, label="signal evidence"
):
    """Refuse to read a packet that does not cover the measured traffic.

    A zero exposure count is only evidence of inert behavior when the packet
    actually holds the measurement's requests and its recorded routing agrees
    with the parent configuration. Otherwise the honest answer is "no
    evidence", not "no effect".
    """
    check(scope, f"{label} scope is empty")
    coverage = dispatches / len(scope)
    check(
        coverage >= MIN_SCOPE_COVERAGE,
        f"{label} covers {dispatches} of {len(scope)} scoped requests "
        f"({coverage:.0%} < {MIN_SCOPE_COVERAGE:.0%})",
    )
    check(
        mismatches == 0,
        f"{label} has {mismatches} scoped requests whose recorded routing "
        "disagrees with the parent",
    )
    check(
        observed >= MIN_EVALUATED_REQUESTS,
        f"{label} evaluated only {observed} scoped requests "
        f"(< {MIN_EVALUATED_REQUESTS})",
    )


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
    check(
        space_mapping(raw)["action"] == action,
        "edit action differs from its declaration",
    )
    changed, _ = native_action.apply(
        doc, raw, value, public_model=public, config_sha256=base_sha
    )
    return changed


def _generation_entries(doc, public, base_sha, spaces, frozen):
    allowed = [space_mapping(raw) for raw in spaces] if frozen else None
    searches = [None] if allowed is None else []
    for space in allowed or []:
        search = space.get("generation_search")
        if space.get("action") == generation.ACTION and search not in searches:
            searches.append(search)
    for item in (
        p
        for options in searches
        for p in generation.proposals(doc, public, base_sha, search=options)
    ):
        space, value = item["space"], item["value"]
        if allowed is None or space in allowed:
            yield (
                {
                    "family": generation.ACTION,
                    "decision": space["decision"],
                    "field": space["field"],
                    "class": value,
                },
                generation.ACTION,
                json.dumps(space).encode(),
                value,
            )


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
                    "lower_signal": space["lower_signal"],
                    "upper_signal": space["upper_signal"],
                    "signal": space["upper_signal"],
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


def _branch_entries(doc, recipe_name, base_sha, public, spaces):
    """Declared disjuncts whose removal is a replayable class."""
    recipe = route_target(doc, public)
    for raw in spaces:
        try:
            space = rule_branch_action.load_space(raw)
        except ValueError:
            continue
        if (
            space["base_config_sha256"] != base_sha
            or space["public_model"] != public
            or space["recipe"] != recipe_name
        ):
            continue
        try:
            rule_branch_action.branch_state(recipe, space)
        except ValueError:
            continue
        ref = rule_branch_action.branch_ref(space)
        yield (
            {
                "family": "rule_branch",
                "decision": space["decision"],
                "type": ref["type"],
                "name": ref["name"],
                "label": ref["label"],
                "class": rule_branch_action.branch_key(ref),
            },
            rule_branch_action.ACTION,
            raw,
            rule_branch_action.branch_key(ref),
        )


def include_declared(doc, inventory, spaces, *, base_sha, public, strong, fast):
    """Add validated numeric edits outside the automatically sampled classes."""
    for raw in spaces:
        action = space_mapping(raw).get("action")
        if action not in {
            "decision_priority",
            "projection_boundary",
            "semantic_cutoff",
        }:
            continue
        edits = native_edits(
            doc, raw, base_sha=base_sha, public_model=public, strong=strong, fast=fast
        )
        for candidate, _ in edits:
            edit = candidate["edit"]
            if action == "decision_priority":
                targets = inventory.setdefault("decision_priorities", [])
                name = edit["decision"]
                target = next((t for t in targets if t["decision"] == name), None)
                if target is None:
                    target = {
                        "decision": name,
                        "current": edit["before_priority"],
                        "classes": [],
                    }
                    targets.append(target)
                value = edit["after_priority"]
                if all(item["priority"] != value for item in target["classes"]):
                    target["classes"].append({"priority": value})
            elif action == "projection_boundary":
                keys = ("mapping", "upper_band", "lower_band")
                target = next(
                    item
                    for item in inventory["projection_boundaries"]
                    if all(edit[key] == item[key] for key in keys)
                )
                target["classes"] = sorted(
                    set(target["classes"]) | {edit["after_boundary"]}
                )
            else:
                sites = inventory.setdefault("semantic_thresholds", [])
                target = next(
                    (
                        site
                        for site in sites
                        if site.get("signal") == edit["signal"]
                        and site.get("shape") == "direct_predicate"
                    ),
                    None,
                )
                if target is None:
                    target = {
                        "shape": "direct_predicate",
                        "signal": edit["signal"],
                        "decision": edit["decision"],
                        "before": edit["before_cutoff"],
                        "classes": [],
                    }
                    sites.append(target)
                target["classes"] = sorted(
                    set(target["classes"]) | {edit["after_cutoff"]}
                )
            target.update(editable=True, reason=None)


def _projection_inventory(parent, space, base_sha, public):
    inventory = space["inventory"]
    targets = inventory["projection_boundaries"]
    for target in targets:
        if target.get("candidate_source") == "observed_routes":
            target["edit_space"] = projection_space(
                target, parent["name"], base_sha, public
            )
    inventory["projection_boundaries"] = targets
    semantic = inventory["families"]["semantic"]
    semantic["projection_boundary"]["targets"] = targets
    if any(target["editable"] for target in targets):
        semantic["status"] = "editable"
        space["supported"] = inventory["supported"] = True
        reasons = [
            item
            for item in inventory["unsupported_reasons"]
            if item["target"] != "projection_boundary"
        ]
        space["unsupported_reasons"] = inventory["unsupported_reasons"] = reasons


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
        raw = json.dumps(
            projection_space(target, recipe_name, base_sha, public)
        ).encode()
        for value in target.get("classes") or []:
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


def structural_spaces(inventory, base_sha, public):
    recipe = inventory["recipe"]
    for site in inventory.get("rule_branches") or []:
        if site["editable"]:
            yield _space(
                rule_branch_action.ACTION,
                rule_branch_action.SCHEMA,
                base_sha,
                public,
                recipe,
                decision=site["decision"],
                branch=site["branch"],
            )
    targets = (
        inventory.get("families", {})
        .get("trigger", {})
        .get("tool_result_window_upper", {})
        .get("targets", [])
    )
    for site in targets:
        upper = site.get("current_upper")
        if not site["editable"] or type(upper) is not int:
            continue
        values = [
            v for v in (upper - 1, upper + 1) if site["current_lower"] <= v < 2**53
        ]
        if values:
            yield _space(
                "tool_result_window_upper",
                "recipe-lab-window-space-v1",
                base_sha,
                public,
                recipe,
                decision=site["decision"],
                lower_signal=site["lower_signal"],
                upper_signal=site["upper_signal"],
                allowed_upper=values,
            )


def automatic_spaces(inventory, base_sha, public):
    raws = [
        raw
        for _, action, raw, _ in _entries(
            inventory, inventory["recipe"], base_sha, public
        )
        if action
    ]
    raws.extend(
        json.dumps(item).encode() for item in inventory.get("generation_spaces", [])
    )
    return list(dict.fromkeys([*raws, *structural_spaces(inventory, base_sha, public)]))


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


def _delivery(parent, child, changes, limits, parent_sha, candidate_sha):
    """Separate a decision rename from a model or delivery-policy change."""

    def policies(recipe):
        return {
            lane["name"]: rule_replay.delivery_policy(lane)
            for lane in recipe["decisions"]
        }

    old, new = policies(parent), policies(child)
    model = policy = decision_only = milliseconds = 0
    delivered = []
    for row, before, after in changes:
        if before[1] != after[1]:
            model += 1
        elif old.get(before[0]) != new.get(after[0]):
            policy += 1
        else:
            decision_only += 1
            continue
        milliseconds += row.get("duration_ms") or 0
        delivered.append((row, before, after))
    return {
        "model_changes": model,
        "same_model_policy_changes": policy,
        "decision_only": decision_only,
        "exposure_seconds": round(milliseconds / 1000, 3),
        "prefix_prior": prefix_prior.summarize(
            delivered, limits, parent_sha, candidate_sha
        ),
    }


def _mark_partial(summary, reason, *, keep_observed_count=False):
    """Keep observed changes, but never certify an empty partial signature."""
    summary["partial"] = True
    if summary["changed_requests"] == 0:
        summary.update(
            changed_requests=0 if keep_observed_count else None,
            signature=None,
            delivery=None,
            route_digest=None,
            exposure_seconds=None,
            directions=None,
            reason=reason,
        )


def _matches_recorded_route(route, row):
    decision, model = route
    recorded = row.get("selected_model")
    return decision == row["decision"] and (
        not isinstance(recorded, str)
        or not recorded
        or model is None
        or model == recorded
    )


def annotate(
    doc,
    space,
    path,
    *,
    public,
    strong,
    fast,
    base_sha,
    edit_spaces=(),
    scope=None,
    parent_scope=None,
    frozen=False,
    interventions=None,
):
    """Refine projection targets in space and count changed routes for each class.

    ``scope`` maps observed request IDs to development tasks. When supplied,
    only requests belonging to those tasks are replayed, so a class whose
    behaviour exists only in unrelated smoke traffic is reported as zero.
    """
    check(strong != fast, "distinct planning models are required")
    inventory = space["inventory"]
    has_boundaries = bool(inventory.get("projection_boundaries"))
    raw_packet, rows = load(path, expected_config=base_sha)
    if scope is not None:
        check(
            all(
                isinstance(key, str) and key and isinstance(value, str) and value
                for key, value in scope.items()
            ),
            "request scope must map request IDs to task names",
        )
        rows = [row for row in rows if _row_key(row) in scope]
    parent = route_target(doc, public)
    from recipe_lab.core.routing_semantics import requires_router  # noqa: PLC0415

    native_reason = requires_router(parent, doc)
    if "validation" in inventory:
        observed = Counter(row["decision"] for row in rows)
        for rule in inventory["validation"]["decisions"]:
            hits = observed[rule["decision"]]
            rule.update(coverage="observed" if hits else "no_hits", hits=hits)
    limits = prefix_prior.model_limits(doc)
    has_timings = any(row.get("paired_prefix_timings") for row in rows)
    unknown = {}
    parent_routes = []
    stateful = 0
    mismatches = 0
    for row in rows:
        decision, uncertain = rule_replay.select_status(parent, row, unknown)
        if (
            native_reason
            or rule_replay.stateful_reason(parent, row)
            or (uncertain and decision is None)
        ):
            stateful += 1
            continue
        before = rule_replay.route(decision)
        if not _matches_recorded_route(before, row):
            mismatches += 1
            continue
        parent_routes.append((row, before))
    entries = []
    recorded = {str(key) for row in rows for key in (row.get("signal_values") or {})}
    spaces = [
        raw if isinstance(raw, bytes) else Path(raw).read_bytes() for raw in edit_spaces
    ]
    if has_boundaries:
        # A second replay may have a different scope.
        targets = projection_targets(parent)
        projection_candidates.refine(
            parent, targets, parent_routes, mismatches=mismatches + stateful
        )
        inventory["projection_boundaries"] = targets
    include_declared(
        doc,
        inventory,
        spaces,
        base_sha=base_sha,
        public=public,
        strong=strong,
        fast=fast,
    )
    if has_boundaries:
        _projection_inventory(parent, space, base_sha, public)
    if not frozen:
        spaces = [*spaces, *structural_spaces(inventory, base_sha, public)]
    candidates = itertools.chain(
        _entries(inventory, inventory["recipe"], base_sha, public),
        _generation_entries(doc, public, base_sha, spaces, frozen),
        _window_entries(doc, inventory["recipe"], base_sha, public, spaces),
        _condition_entries(doc, inventory["recipe"], base_sha, public, spaces),
        _branch_entries(doc, inventory["recipe"], base_sha, public, spaces),
    )
    seen = set()
    for entry, action, raw, value in candidates:
        identity = json.dumps(entry, sort_keys=True)
        if identity in seen:
            continue
        seen.add(identity)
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
        read = rule_replay.edited_leaf_reader(
            {entry["signal"]} if action == "semantic_cutoff" else ()
        )
        changed_signals = (
            {entry["upper_signal"]} if action == "tool_result_window_upper" else ()
        )
        changed_rows, scored, undecidable = [], 0, stateful
        budget = None
        if action == generation.ACTION:
            space_config = space_mapping(raw)
            if space_config not in inventory.setdefault("generation_spaces", []):
                inventory["generation_spaces"].append(space_config)
            budget = {"space": space_config, "value": value}
        for row, before in parent_routes:
            probe = row
            if action == "projection_boundary":
                probe = _projection_row(child, entry, row)
                if probe is None:
                    continue
                scored += 1
            try:
                after = rule_replay.select(
                    child,
                    probe,
                    child_unknown,
                    changed_signals,
                    require_decidable=True,
                    evaluate_leaf=read,
                )
            except rule_replay.UndecidableRouteError:
                undecidable += 1
                continue
            if rule_replay.route(after) != before or (
                budget and generation.exposed(row, budget)
            ):
                changed_rows.append((row, before, rule_replay.route(after)))
        summary = {
            **entry,
            "changed_requests": len(changed_rows),
            "unknown_routes": undecidable,
            "signature": sorted(row["request_id"] for row, _, _ in changed_rows),
            "exposure_seconds": round(
                sum(row.get("duration_ms") or 0 for row, _, _ in changed_rows) / 1000,
                3,
            ),
            "directions": _directions(changed_rows, strong, fast),
            "delivery": _delivery(
                parent,
                child,
                changed_rows,
                limits,
                base_sha,
                native_action.config_hash(changed) if has_timings else None,
            ),
            "route_digest": digest(
                json.dumps(
                    [budget, sorted(_row_key(row) for row, _, _ in changed_rows)]
                    if budget
                    else sorted(
                        (_row_key(row), after) for row, _, after in changed_rows
                    )
                ).encode()
            ),
            "unknown_conditions": dict(sorted(child_unknown.items())),
        }
        if scope is not None:
            by_task = {}
            for row, _, _ in changed_rows:
                task = scope[_row_key(row)]
                stats = by_task.setdefault(
                    task, {"changed_requests": 0, "exposure_seconds": 0.0}
                )
                stats["changed_requests"] += 1
                stats["exposure_seconds"] += (row.get("duration_ms") or 0) / 1000
            summary["by_task"] = {
                task: {
                    "changed_requests": stats["changed_requests"],
                    "exposure_seconds": round(stats["exposure_seconds"], 3),
                }
                for task, stats in sorted(by_task.items())
            }
        if action == "projection_boundary":
            unscored = len(parent_routes) - scored
            summary["rows_with_score"] = scored
            summary["unscored_requests"] = unscored
            summary["partial"] = unscored > 0
            if unscored or not scored:
                reason = (
                    "mapping source score missing on some requests"
                    if scored
                    else "mapping source score not recorded"
                )
                _mark_partial(summary, reason)
        if (
            action == "toggle_conversation_condition"
            and f"conversation:{entry['signal']}" not in recorded
        ):
            summary.update(
                changed_requests=None,
                signature=None,
                delivery=None,
                route_digest=None,
                exposure_seconds=None,
                directions=None,
                reason="condition signal not recorded",
                unreplayable=True,
            )
        if undecidable:
            summary["undecidable_requests"] = undecidable
            # Removing a branch exposes its siblings. Missing evidence there
            # leaves the effect of the removal unknown, even with no confirmed changes.
            _mark_partial(
                summary,
                "edited route cannot be decided on some requests",
                keep_observed_count=action != rule_branch_action.ACTION,
            )
        if stateful or rule_replay.stateful_reason(child, {}):
            summary["reason"] = native_reason or "stateful_tool_turn_hold"
            summary["unreplayable"] = True
            summary["partial"] = True
            # A partial signature cannot establish equivalent or zero exposure.
            summary.update(
                changed_requests=None,
                signature=None,
                route_digest=None,
                exposure_seconds=None,
                directions=None,
                delivery=None,
            )
            summary.pop("by_task", None)
        if interventions is not None and not summary.get("partial"):
            interventions.record(summary["route_digest"], rows, changed_rows, child)
        entries.append(summary)
    result = {
        "schema": SCHEMA,
        "packet_sha256": digest(raw_packet),
        "rows": len(rows),
        "evaluated_requests": len(parent_routes),
        "stateful_unknown_requests": stateful,
        "parent_mismatches": mismatches,
        "unknown_conditions": dict(sorted(unknown.items())),
        "entries": entries,
    }
    if parent_scope is not None:
        parent_rows = [row for row in rows if _row_key(row) in parent_scope]
        result["parent_rows"] = len(parent_rows)
        result["parent_choice_profile"] = signal_evidence.choice_profile(
            parent, parent_rows
        )
        result["parent_diagnostics"] = parent_diagnostics.build(
            parent, parent_rows, scope=parent_scope, strong=strong, fast=fast
        )
    if scope is not None:
        result["scope"] = {
            "requests": len(scope),
            "tasks": sorted(set(scope.values())),
        }
    return result


def changed_requests(
    doc,
    action,
    raw_space,
    value,
    path,
    *,
    public,
    strong,
    fast,
    base_sha,
    scope=None,
):
    """Replay one declared edit and report its changed development requests.

    This is the single-class form used by a structural edit signature. The
    per-task split comes from ``scope`` so a class that only changes smoke
    traffic cannot justify a development card.
    """
    check(strong != fast, "distinct planning models are required")
    raw_packet, rows = load(path, expected_config=base_sha)
    declaration = (
        space_mapping(raw_space) if isinstance(raw_space, (str, bytes)) else raw_space
    )
    if action == "joint_edit":
        from recipe_lab.search import interactions  # noqa: PLC0415

        plan = declaration
        check(scope, "a joint signature needs scoped development request receipts")
        _, _, result = interactions.replay(
            doc,
            plan,
            rows,
            scope,
            public=public,
            strong=strong,
            fast=fast,
            base_sha=base_sha,
        )
        return {**result, "signal_evidence_sha256": digest(raw_packet)}
    if scope is not None:
        check(
            all(
                isinstance(key, str) and key and isinstance(value, str) and value
                for key, value in scope.items()
            ),
            "request scope must map request IDs to task names",
        )
        rows = [row for row in rows if _row_key(row) in scope]
    space = declaration
    decision_name = space.get("decision")
    parent = route_target(doc, public)
    from recipe_lab.core.routing_semantics import requires_router  # noqa: PLC0415

    native_reason = requires_router(parent, doc)
    unknown = {}
    parent_routes = []
    stateful = 0
    mismatches = 0
    by_task = {}
    if scope is not None:
        for task in sorted(set(scope.values())):
            by_task[task] = {
                "dispatches": 0,
                "observed": 0,
                "unknown": 0,
                "changed": 0,
                "before_hits": 0,
                "after_hits": 0,
                "exposure_seconds": 0.0,
            }
    for row in rows:
        task = scope[_row_key(row)] if scope is not None else None
        if task is not None:
            by_task[task]["dispatches"] += 1
        decision, uncertain = rule_replay.select_status(parent, row, unknown)
        if (
            native_reason
            or rule_replay.stateful_reason(parent, row)
            or (uncertain and decision is None)
        ):
            stateful += 1
            if task is not None:
                by_task[task]["unknown"] += 1
            continue
        before = rule_replay.route(decision)
        if not _matches_recorded_route(before, row):
            mismatches += 1
            if task is not None:
                by_task[task]["unknown"] += 1
            continue
        parent_routes.append((row, before, task))
    changed_doc = _materialize(
        doc, action, raw_space, value, base_sha=base_sha, public=public
    )
    child = route_target(changed_doc, public)
    read = rule_replay.edited_leaf_reader(
        {space["signal"]} if action == "semantic_cutoff" else ()
    )
    changed_signals = (
        {space["upper_signal"]} if action == "tool_result_window_upper" else ()
    )
    changed_rows = []
    observed = 0
    before_hits = after_hits = 0
    for row, before, task in parent_routes:
        probe = row
        if action == "projection_boundary":
            probe = _projection_row(child, {"mapping": space["mapping"]}, row)
        try:
            if probe is None:
                raise rule_replay.UndecidableRouteError("missing projection score")
            after = rule_replay.route(
                rule_replay.select(
                    child,
                    probe,
                    changed_signals=changed_signals,
                    require_decidable=True,
                    evaluate_leaf=read,
                )
            )
        except rule_replay.UndecidableRouteError:
            if task is not None:
                by_task[task]["unknown"] += 1
            continue
        observed += 1
        if task is not None:
            by_task[task]["observed"] += 1
        if decision_name and before[0] == decision_name:
            before_hits += 1
            if task is not None:
                by_task[task]["before_hits"] += 1
        if decision_name and after[0] == decision_name:
            after_hits += 1
            if task is not None:
                by_task[task]["after_hits"] += 1
        if after != before or (
            action == generation.ACTION
            and generation.exposed(row, {"space": space, "value": value})
        ):
            changed_rows.append((row, before, after))
            if task is not None and action == generation.ACTION:
                by_task[task].update(added=0, removed=0)
            if task is not None:
                by_task[task]["changed"] += 1
                by_task[task]["exposure_seconds"] += (
                    row.get("duration_ms") or 0
                ) / 1000
    summary = {
        "schema": "recipe-lab-edit-changes-v1",
        "changed_requests": len(changed_rows),
        "signature": sorted(row["request_id"] for row, _, _ in changed_rows),
        "exposure_seconds": round(
            sum(row.get("duration_ms") or 0 for row, _, _ in changed_rows) / 1000,
            3,
        ),
        "directions": _directions(changed_rows, strong, fast),
        "delivery": _delivery(
            parent,
            child,
            changed_rows,
            prefix_prior.model_limits(doc),
            base_sha,
            (
                native_action.config_hash(changed_doc)
                if any(row.get("paired_prefix_timings") for row in rows)
                else None
            ),
        ),
        "dispatches": len(rows),
        "observed": observed,
        "unknown": len(rows) - observed,
        "parent_mismatches": mismatches,
        "before_hits": before_hits,
        "after_hits": after_hits,
        "changed_rows": [
            {
                "request_id": row["request_id"],
                "task": scope[_row_key(row)] if scope is not None else None,
                "before_decision": before[0],
                "before_model": before[1],
                "after_decision": after[0],
                "after_model": after[1],
                "duration_ms": row.get("duration_ms"),
            }
            for row, before, after in changed_rows
        ],
        "signal_evidence_sha256": digest(raw_packet),
    }
    if summary["unknown"]:
        _mark_partial(summary, "some requests could not be replayed")
    if stateful or rule_replay.stateful_reason(child, {}):
        summary.update(
            reason=native_reason or "stateful_tool_turn_hold",
            unreplayable=True,
            partial=True,
            signature=None,
            changed_requests=None,
            delivery=None,
            exposure_seconds=None,
            directions=None,
        )
    if scope is not None:
        summary["by_task"] = {
            task: {
                **stats,
                "changed": (
                    None
                    if stats["unknown"] and not stats["changed"]
                    else stats["changed"]
                ),
                "exposure_seconds": round(stats["exposure_seconds"], 3),
            }
            for task, stats in sorted(by_task.items())
        }
    return summary
