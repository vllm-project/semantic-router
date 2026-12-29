"""Normalize historical comparison rows into read-only studies.

Older ledgers recorded ``kind=comparison`` rows with only ``wins``, ``losses``
and ``jointly_correct``. The measurements still carry each task's strict result
and seconds, so a study can be rebuilt without rewriting the ledger or the
record fingerprint. Conflicts are reported and excluded, never guessed.
"""

from __future__ import annotations

import copy
import json
from itertools import pairwise
from pathlib import Path

import yaml

from recipe_lab.actions import native_action, projection_action, rule_branch_action
from recipe_lab.core.loop_evidence import check, digest, is_number, target
from recipe_lab.planning.planning_space import window_targets
from recipe_lab.search import objectives
from recipe_lab.search.parameter_space import window_class


def _strict(case):
    correct = case.get("correct")
    if isinstance(correct, bool):
        return correct
    total = case.get("total")
    return bool(total) and case.get("passed") == total


def _seconds(case):
    value = case.get("seconds")
    return float(value) if is_number(value) and value >= 0 else None


def _signals(recipe, source):
    return {
        item["name"]: item
        for item in ((recipe.get("signals") or {}).get(source) or [])
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    }


def _predicate(rule):
    return {
        key: value
        for key, value in (rule.get("predicate") or {}).items()
        if key in ("gt", "gte", "lt", "lte") and type(value) in (int, float)
    }


def _window_edit(parent_recipe, child_recipe, sites):
    """One count-window upper change, if that is the only signal change."""
    parent_signals = _signals(parent_recipe, "conversation")
    child_signals = _signals(child_recipe, "conversation")
    changed = [
        name
        for name in sorted(set(parent_signals) | set(child_signals))
        if parent_signals.get(name) != child_signals.get(name)
    ]
    if len(changed) != 1:
        return None
    upper_name = changed[0]
    before, after = parent_signals.get(upper_name), child_signals.get(upper_name)
    if not before or not after:
        return None
    if (before.get("feature") or {}) != (after.get("feature") or {}):
        return None
    if (after.get("feature") or {}).get("type") != "count":
        return None
    if (after.get("feature") or {}).get("source") != {"type": "assistant_tool_cycle"}:
        return None
    before_predicate, after_predicate = _predicate(before), _predicate(after)
    if set(before_predicate) != {"gte"} or set(after_predicate) != {"gte"}:
        return None
    if before_predicate["gte"] == after_predicate["gte"]:
        return None
    if _only_change(parent_recipe, child_recipe) != (before_predicate, after_predicate):
        return None
    cycle_counts = {
        name
        for name, item in child_signals.items()
        if (item.get("feature") or {}).get("type") == "count"
        and (item.get("feature") or {}).get("source")
        == {"type": "assistant_tool_cycle"}
    }
    for decision in child_recipe.get("decisions") or []:
        conditions = (decision.get("rules") or {}).get("conditions") or []
        positive = {
            item.get("name")
            for item in conditions
            if isinstance(item, dict)
            and item.get("type") == "conversation"
            and item.get("name") in cycle_counts
        }
        guarded = {
            leaf.get("name")
            for item in conditions
            if isinstance(item, dict) and item.get("operator") == "NOT"
            for leaf in item.get("conditions") or []
            if isinstance(leaf, dict)
            and leaf.get("type") == "conversation"
            and leaf.get("name") in cycle_counts
        }
        if upper_name not in guarded:
            continue
        lower_names = sorted(positive - {upper_name})
        if len(lower_names) != 1:
            continue
        predicate = _predicate(child_signals[lower_names[0]])
        if set(predicate) != {"gte"}:
            continue
        lower = int(predicate["gte"])
        upper = int(after_predicate["gte"]) - 1
        if lower > upper:
            return None
        site = {
            "decision": decision["name"],
            "lower_signal": lower_names[0],
            "upper_signal": upper_name,
        }
        return "trigger", window_class(site, lower, upper, sites), decision["name"]
    return None


def _added_guard(plain, guarded):
    """Verify one new negated message guard, with an optional new declaration."""
    signals = _signals(guarded, "conversation")
    for index, lane in enumerate(guarded.get("decisions") or []):
        rules = lane.get("rules") or {}
        for offset, guard in enumerate(rules.get("conditions") or []):
            if not isinstance(guard, dict) or guard.get("operator") != "NOT":
                continue
            leaves = guard.get("conditions") or []
            if len(leaves) != 1 or leaves[0].get("type") != "conversation":
                continue
            name = leaves[0].get("name")
            feature = (signals.get(name) or {}).get("feature") or {}
            source = feature.get("source") or {}
            if (
                feature.get("type") != "count"
                or source.get("type") != "message"
                or not source.get("role")
            ):
                continue
            # Revert just this guard. A predeclared signal must remain intact.
            reverted = copy.deepcopy(guarded)
            del reverted["decisions"][index]["rules"]["conditions"][offset]
            if name not in _signals(plain, "conversation"):
                reverted["signals"]["conversation"].remove(signals[name])
            if reverted == plain:
                decision = lane["name"]
                return "condition", f"condition:{decision}:{name}:negated", decision
    return None


def _condition_edit(parent_recipe, child_recipe):
    return _added_guard(parent_recipe, child_recipe) or _added_guard(
        child_recipe, parent_recipe
    )


def _only_change(before, after):
    """Descend through a single changed child to the edited container."""
    if (
        isinstance(before, dict)
        and isinstance(after, dict)
        and before.keys() == after.keys()
    ):
        pairs = [
            (before[key], after[key]) for key in before if before[key] != after[key]
        ]
    elif (
        isinstance(before, list)
        and isinstance(after, list)
        and len(before) == len(after)
    ):
        pairs = [(a, b) for a, b in zip(before, after, strict=True) if a != b]
    else:
        return before, after
    if len(pairs) == 1 and isinstance(pairs[0][0], (dict, list)):
        return _only_change(*pairs[0])
    return before, after


def _systemone_edit(parent_recipe, child_recipe):
    """Recognize a single branch insertion/removal or a declared Choice relabel."""
    before = parent_recipe.get("decisions") or []
    after = child_recipe.get("decisions") or []
    if (
        len(before) != len(after)
        or {**parent_recipe, "decisions": after} != child_recipe
    ):
        return None
    changes = [(a, b) for a, b in zip(before, after, strict=True) if a != b]
    if len(changes) != 1:
        return None
    old, new = changes[0]
    if {**old, "rules": new.get("rules")} != new:
        return None
    decision = old["name"]
    left, right = _only_change(old.get("rules"), new.get("rules"))
    if isinstance(left, list) and isinstance(right, list):
        longer, shorter = sorted((left, right), key=len, reverse=True)
        for index, leaf in enumerate(longer):
            if (
                isinstance(leaf, dict)
                and leaf.get("type") == "systemone"
                and leaf.get("name")
                and longer[:index] + longer[index + 1 :] == shorter
            ):
                key = rule_branch_action.branch_key(leaf)
                return "branch", f"branch:{decision}:{key}", decision
        return None
    if not isinstance(left, dict) or not isinstance(right, dict):
        return None
    label = right.get("label")
    if left.get("type") != "systemone" or {**left, "label": label} != right:
        return None
    name = left.get("name")
    question = _signals(parent_recipe, "systemone").get(name, {}).get("question") or {}
    if question.get("type") != "choice":
        return None
    keys = {item.get("key") for item in question.get("choices") or []}
    if not label or left.get("label") not in keys or label not in keys:
        return None
    return "choice", f"choice:{decision}:{name}:{label}", decision


def _projection_edit(parent_recipe, child_recipe):
    """Accept exactly one paired lt/gte change between adjacent named bands."""
    left, right = _only_change(parent_recipe, child_recipe)
    if (
        not isinstance(left, list)
        or not isinstance(right, list)
        or len(left) != len(right)
    ):
        return None
    mappings = (parent_recipe.get("projections") or {}).get("mappings") or []
    mapping = next((m for m in mappings if m.get("outputs") is left), None)
    if mapping is None or not all(isinstance(item, dict) for item in left + right):
        return None
    boundaries = projection_action.targets(parent_recipe)
    for index, (upper, lower) in enumerate(pairwise(left)):
        value = right[index].get("lt")
        if not is_number(value) or value == upper.get("lt"):
            continue
        if is_number(upper.get("gte")) and value <= upper["gte"]:
            continue
        if is_number(lower.get("lt")) and value >= lower["lt"]:
            continue
        expected = list(left)
        expected[index] = {**upper, "lt": value}
        expected[index + 1] = {**lower, "gte": value}
        if expected != right:
            return None
        for boundary in boundaries:
            if (
                boundary["mapping"] == mapping["name"]
                and boundary["upper_band"] == upper.get("name")
                and boundary["lower_band"] == lower.get("name")
            ):
                return "projection", projection_action.class_id(
                    boundary, value, boundaries
                )
    return None


def _priority_edit(parent_recipe, child_recipe):
    parent_lanes = {item["name"]: item for item in parent_recipe.get("decisions") or []}
    child_lanes = {item["name"]: item for item in child_recipe.get("decisions") or []}
    if set(parent_lanes) != set(child_lanes):
        return None
    changed = [
        name
        for name in sorted(parent_lanes)
        if parent_lanes[name].get("priority") != child_lanes[name].get("priority")
    ]
    if len(changed) != 1:
        return None
    name = changed[0]
    before = parent_lanes[name].get("priority")
    after = child_lanes[name].get("priority")
    if type(before) is not int or type(after) is not int:
        return None
    if _only_change(parent_recipe, child_recipe) != (
        parent_lanes[name],
        child_lanes[name],
    ):
        return None
    if {**parent_lanes[name], "priority": after} != child_lanes[name]:
        return None
    return "priority", f"priority:{name}:{after}", name


def _first_tool_edit(parent_recipe, child_recipe):
    parent_lanes = {item["name"]: item for item in parent_recipe.get("decisions") or []}
    child_lanes = {item["name"]: item for item in child_recipe.get("decisions") or []}
    if set(parent_lanes) != set(child_lanes):
        return None
    changed = []
    for name in sorted(parent_lanes):
        before = (parent_lanes[name].get("modelRefs") or [{}])[0].get("model")
        after = (child_lanes[name].get("modelRefs") or [{}])[0].get("model")
        if before != after:
            changed.append((name, after))
    if len(changed) != 1:
        return None
    decision, model = changed[0]
    if not model or not parent_lanes[decision].get("modelRefs"):
        return None
    old_ref = parent_lanes[decision]["modelRefs"][0]
    if _only_change(parent_recipe, child_recipe) != (
        old_ref,
        {**old_ref, "model": model},
    ):
        return None
    return "binding", f"first_tool:{decision}:{model}", decision


def _semantic_edit(parent_recipe, child_recipe):
    parent_signals = _signals(parent_recipe, "systemone")
    child_signals = _signals(child_recipe, "systemone")
    changed = [
        name
        for name in sorted(set(parent_signals) | set(child_signals))
        if parent_signals.get(name) != child_signals.get(name)
    ]
    if len(changed) != 1:
        return None
    name = changed[0]
    before, after = parent_signals.get(name), child_signals.get(name)
    if not before or not after:
        return None
    before_predicate, after_predicate = _predicate(before), _predicate(after)
    if set(before_predicate) != {"gte"} or set(after_predicate) != {"gte"}:
        return None
    if before_predicate["gte"] == after_predicate["gte"]:
        return None
    if _only_change(parent_recipe, child_recipe) != (before_predicate, after_predicate):
        return None
    return (
        "semantic",
        f"semantic:{name}:direct_predicate:{after_predicate['gte']}",
        None,
    )


def _infer_edit(parent_doc, child_doc, public):
    parent_recipe, child_recipe = target(parent_doc, public), target(child_doc, public)
    if {
        **parent_doc,
        "recipes": [
            child_recipe if item is parent_recipe else item
            for item in parent_doc["recipes"]
        ],
    } != child_doc:
        return None, "deployment differs outside the target recipe"
    if parent_recipe.get("projections") != child_recipe.get("projections"):
        edit = _projection_edit(parent_recipe, child_recipe)
        return (edit, None) if edit else (None, "not a single projection boundary edit")
    edits = [
        edit
        for edit in (
            _window_edit(
                parent_recipe,
                child_recipe,
                window_targets(parent_doc, parent_recipe, public),
            ),
            _condition_edit(parent_recipe, child_recipe),
            _systemone_edit(parent_recipe, child_recipe),
            _priority_edit(parent_recipe, child_recipe),
            _first_tool_edit(parent_recipe, child_recipe),
            _semantic_edit(parent_recipe, child_recipe),
        )
        if edit is not None
    ]
    if len(edits) != 1:
        return None, "not a single recognized edit"
    return edits[0][:2], None


def _executed_joint(base, candidate, base_doc, candidate_doc, proposal):
    check(
        isinstance(proposal, dict)
        and set(proposal) == {"space", "value"}
        and proposal["space"].get("action") == "joint_edit",
        "missing joint edit from receipt",
    )
    changed, edit = native_action.apply(
        base_doc,
        json.dumps(proposal["space"]).encode(),
        proposal["value"],
        public_model=base["public_model"],
        config_sha256=base["config_sha256"],
    )
    check(
        changed == candidate_doc
        and edit["config_sha256"] == candidate["config_sha256"],
        "joint proposal differs from measured candidate",
    )
    return "joint", f"joint:{edit['config_sha256']}"


def bind_receipt(path, base, candidate, base_doc, candidate_doc):
    """Bind the decide output to the development comparison it actually ran."""
    raw = path.read_bytes()
    report = json.loads(raw)
    receipt = report.get("receipt") or {}
    check(
        base["split"] == "dev"
        and report.get("schema") == "recipe-lab-decide-v1"
        and receipt.get("schema") == "recipe-lab-allocator-receipt-v1"
        and receipt.get("parent") == base["record_id"]
        and receipt.get("mode") == (report.get("mode") or {}).get("mode"),
        "decision receipt does not describe this development parent",
    )
    diagnosed = receipt["mode"]
    mode = receipt.get("effective_mode", diagnosed)
    target = receipt.get("selected")
    cases = None
    if diagnosed == "MEASURE" and mode == "MEASURE":
        target = (receipt.get("measurement") or {}).get("target")
        check(
            isinstance(target, dict)
            and target.get("parent") == base["record_id"]
            and target.get("candidate_sha256") == candidate["config_sha256"]
            and target.get("cases")
            and set(target["cases"]) <= candidate["cases"].keys(),
            "MEASURE requires the requested candidate and cases",
        )
        cases = target["cases"]
    else:
        check(
            diagnosed in ("EXPLORE", "EXPLOIT") and mode in ("EXPLORE", "EXPLOIT"),
            "the decision receipt does not dispatch a candidate",
        )
    joint = None
    if isinstance(target, dict) and target.get("family") == "joint":
        joint = target.get("proposal")
        location = _executed_joint(base, candidate, base_doc, candidate_doc, joint)
    else:
        location, _ = _infer_edit(base_doc, candidate_doc, base["public_model"])
    check(
        isinstance(target, dict)
        and location == (target.get("family"), target.get("class_id")),
        "candidate edit differs from the decision receipt",
    )
    return {
        "mode": mode,
        "cases": cases,
        "receipt_sha256": digest(raw),
        **({"joint_proposal": joint} if joint else {}),
    }


def _decision(base, candidate, comparison):
    if base["cases"].keys() != candidate["cases"].keys():
        return None, "task set differs", {}
    tasks = sorted(base["cases"])
    if not tasks:
        return None, "no shared tasks", {}
    by_task, conflicts = {}, []
    wins = set(comparison.get("wins") or [])
    losses = set(comparison.get("losses") or [])
    if (wins | losses) - set(tasks):
        return None, "comparison names tasks outside the measurements", {}
    if wins & losses:
        return None, "a task is both a win and a loss", {}
    for task in tasks:
        if base["cases"][task].get("controls") != candidate["cases"][task].get(
            "controls"
        ):
            return None, "task controls differ", {}
        base_strict, cand_strict = (
            _strict(base["cases"][task]),
            _strict(candidate["cases"][task]),
        )
        base_seconds = _seconds(base["cases"][task])
        cand_seconds = _seconds(candidate["cases"][task])
        attempts = [
            {"role": "baseline", "strict": base_strict, "seconds": base_seconds},
            {"role": "candidate", "strict": cand_strict, "seconds": cand_seconds},
        ]
        paired = {}
        if (
            base_strict
            and cand_strict
            and base_seconds is not None
            and cand_seconds is not None
        ):
            paired["joint_seconds_saved"] = round(base_seconds - cand_seconds, 6)
        by_task[task] = {"attempts": attempts, "paired": paired}
        observed = (
            "win"
            if cand_strict and not base_strict
            else "loss" if base_strict and not cand_strict else None
        )
        recorded = "win" if task in wins else "loss" if task in losses else None
        if observed != recorded:
            conflicts.append(task)
    if conflicts:
        return None, "recorded wins/losses conflict with measurements", {}
    saved = sum(
        (stats.get("paired") or {}).get("joint_seconds_saved") or 0.0
        for stats in by_task.values()
    )
    disposition = comparison.get("disposition")
    scored = {}
    if comparison.get("ranking") and disposition in (None, "advance-to-holdout"):
        decision, _, credit = objectives.development_result(
            comparison["baseline_feedback"],
            staged="local_feedback" in comparison,
            local=comparison.get("local_feedback"),
            policy=comparison["ranking"],
        )
        if disposition and (
            decision != "advance" or comparison["baseline_acceptance"] != "met"
        ):
            return None, "advance disposition contradicts declared objectives", {}
        scored["objective_reward"] = credit
    elif disposition == "advance-to-holdout":
        missing_time = any(
            not stats["paired"] and all(a["strict"] for a in stats["attempts"])
            for stats in by_task.values()
        )
        if losses or (not wins and (missing_time or saved <= 0)):
            return None, "advance disposition lacks a development gain", {}
        decision = "advance"
    elif disposition == "keep-baseline":
        decision = "revise"
    elif disposition:
        return None, "unknown comparison disposition", {}
    elif wins and not losses:
        decision = "advance"
    elif losses and not wins:
        decision = "drop"
    else:
        decision = "revise"
    # Legacy comparisons have no designated guard. Surface any strict regression.
    guard = min(losses) if losses else None
    target = (
        min(wins) if wins else next((task for task in tasks if task != guard), tasks[0])
    )
    if guard is None:
        guard = next((task for task in tasks if task != target), target)
    return (
        decision,
        None,
        {
            "by_task": by_task,
            "guard_task": guard,
            "target_task": target,
            "guard_regressed": bool(losses) and not scored,
            **scored,
        },
    )


def _advance_reward(detail, base):
    """Scale elapsed gains against the same jointly correct tasks."""
    gains = 0
    for stats in detail["by_task"].values():
        for attempt in stats["attempts"]:
            if attempt["role"] == "candidate":
                gains += int(attempt["strict"])
            else:
                gains -= int(attempt["strict"])
    if gains > 0:
        return 1.0
    saved = sum(
        (stats.get("paired") or {}).get("joint_seconds_saved") or 0.0
        for stats in detail["by_task"].values()
    )
    total = sum(
        float(base["cases"][task]["seconds"])
        for task, stats in detail["by_task"].items()
        if "joint_seconds_saved" in stats["paired"]
    )
    if saved > 0 and total > 0:
        return round(min(1.0, saved / (0.1 * total)), 6)
    return 0.0


def normalize(ledger, parent_id, *, scheduled_baselines=None):
    """Return (studies, report) for the comparisons in one ledger."""
    public = ledger.measure(parent_id)["public_model"]
    rows = ledger.rows()
    scheduled_baselines = scheduled_baselines or {}
    measurements = {
        row["record_id"]: row for row in rows if row["kind"] == "measurement"
    }
    report = {
        "rows": 0,
        "included": 0,
        "unmatched": {},
        "conflicts": {},
        "superseded": {},
    }
    pairs = {}
    for order, row in enumerate(rows):
        if row["kind"] != "comparison":
            continue
        report["rows"] += 1
        if row.get("baseline") in scheduled_baselines.get(row.get("candidate"), ()):
            report["unmatched"][
                row["record_id"]
            ] = "measured pair already belongs to a schedule card"
            continue
        base = measurements.get(row.get("baseline"))
        candidate = measurements.get(row.get("candidate"))
        if base is None or candidate is None:
            report["unmatched"][row["record_id"]] = "unknown measurement"
            continue
        if (
            base.get("split") != "dev"
            or candidate.get("split") != "dev"
            or row.get("split", "dev") != "dev"
        ):
            report["unmatched"][row["record_id"]] = "not a development comparison"
            continue
        if (
            base.get("public_model") != public
            or candidate.get("public_model") != public
        ):
            report["unmatched"][row["record_id"]] = "different public model"
            continue
        try:
            base_raw = Path(base["config"]).read_bytes()
            child_raw = Path(candidate["config"]).read_bytes()
            if digest(base_raw) != base.get("config_sha256"):
                report["unmatched"][
                    row["record_id"]
                ] = "baseline config bytes differ from the ledger hash"
                continue
            if digest(child_raw) != candidate.get("config_sha256"):
                report["unmatched"][
                    row["record_id"]
                ] = "candidate config bytes differ from the ledger hash"
                continue
            base_doc, candidate_doc = (
                yaml.safe_load(base_raw),
                yaml.safe_load(child_raw),
            )
            joint = (row.get("search_event") or {}).get("joint_proposal")
            if joint:
                location = _executed_joint(
                    base, candidate, base_doc, candidate_doc, joint
                )
                reason = None
            else:
                location, reason = _infer_edit(base_doc, candidate_doc, public)
        except (OSError, yaml.YAMLError, ValueError, KeyError):
            report["unmatched"][row["record_id"]] = "comparison config unreadable"
            continue
        if location is None:
            report["unmatched"][row["record_id"]] = reason
            continue
        decision, reason, detail = _decision(base, candidate, row)
        if decision is None:
            report["conflicts"][row["record_id"]] = reason
            continue
        pair = (base["record_id"], candidate["record_id"])
        pairs.setdefault(pair, []).append((order, row, location, decision, detail))

    studies = []
    for (base_id, candidate_id), comparisons in pairs.items():
        # A disposition annotates a measured pair. Replaying the comparison
        # without one must not erase the last explicit decision or add a trial.
        explicit = [item for item in comparisons if item[1].get("disposition")]
        _, row, location, decision, detail = (explicit or comparisons)[-1]
        events = [
            item[1]["search_event"]
            for item in comparisons
            if item[1].get("search_event")
        ]
        if events and any(item != events[0] for item in events):
            report["conflicts"][
                row["record_id"]
            ] = "conflicting decision receipts for one measured pair"
            continue
        event = events[0] if events else {}
        for _, other, *_rest in comparisons:
            if other["record_id"] != row["record_id"]:
                report["superseded"][other["record_id"]] = row["record_id"]
        order = comparisons[0][0]
        base, candidate = measurements[base_id], measurements[candidate_id]
        family, class_id = location
        study = {
            "study": f"legacy:{row['record_id']}",
            **(
                {
                    "search_study": row["search_study"],
                    "baseline_feedback": row["baseline_feedback"],
                    **(
                        {"baseline_acceptance": row["baseline_acceptance"]}
                        if "baseline_acceptance" in row
                        else {}
                    ),
                }
                if "baseline_feedback" in row
                else {}
            ),
            "card_sha256": None,
            "complete": True,
            "decision": decision,
            "reason": row.get("reason"),
            "guard_task": detail["guard_task"],
            "target_task": detail["target_task"],
            "guard_regressed": detail["guard_regressed"],
            "mechanism": None,
            "by_task": detail["by_task"],
            "candidate_sha256": candidate["config_sha256"],
            "prediction": "legacy comparison",
            "hypotheses": ["the baseline is better", "the candidate is better"],
            "reflection": {
                "predicted_change": "legacy comparison",
                "observed_change": {"spent_episodes": 0, "invalid_attempts": 0},
                "outcome": {"decision": decision, "reason": row.get("reason")},
                "explanation_class": "other",
                "rules_out": [],
                "reopen_if": [],
            },
            "family": family,
            "class_id": class_id,
            "parent": base["record_id"],
            "execution_mode": event.get("mode"),
            "measurement_cases": event.get("cases"),
            **(
                {"joint_proposal": event["joint_proposal"]}
                if event.get("joint_proposal")
                else {}
            ),
            "source": f"legacy-comparison:{row['record_id']}",
            "inferred": True,
            "order": order,
            "order_source": "ledger_comparison",
            "counted": decision in ("advance", "revise", "drop"),
        }
        study["reward"] = (
            -1.0 if decision == "drop" else 0.0 if decision == "revise" else None
        )
        if "objective_reward" in detail:
            study["reward"] = detail["objective_reward"]
        elif decision == "advance":
            study["reward"] = {"not_met": 0.0, "insufficient_evidence": None}.get(
                row.get("baseline_acceptance"), _advance_reward(detail, base)
            )
        studies.append(study)
        report["included"] += 1
    return studies, report
