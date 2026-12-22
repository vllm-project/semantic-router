"""Normalize historical comparison rows into read-only studies.

Older ledgers recorded ``kind=comparison`` rows with only ``wins``, ``losses``
and ``jointly_correct``. The measurements still carry each task's strict result
and seconds, so a study can be rebuilt without rewriting the ledger or the
record fingerprint. Conflicts are reported and excluded, never guessed.
"""

from __future__ import annotations

import copy
from pathlib import Path
from urllib.parse import quote

import yaml

from recipe_lab.actions.window_action import guard_leaves
from recipe_lab.core.loop_evidence import digest, target


def _strict(case):
    correct = case.get("correct")
    if isinstance(correct, bool):
        return correct
    total = case.get("total")
    return bool(total) and case.get("passed") == total


def _seconds(case):
    value = case.get("seconds")
    return (
        float(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else None
    )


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


def _shared_lower(recipe, lower):
    """Whether another count window in this recipe has the same lower bound."""
    signals = _signals(recipe, "conversation")
    sites = set()
    for decision in recipe.get("decisions") or []:
        for positives, _negatives in guard_leaves(decision.get("rules") or {}):
            for lo in positives:
                signal = signals.get(lo) or {}
                feature = signal.get("feature") or {}
                if feature.get("type") != "count" or feature.get("source") != {
                    "type": "assistant_tool_cycle"
                }:
                    continue
                if _predicate(signal).get("gte") != lower:
                    continue
                sites.add((decision["name"], lo))
    return len(sites) > 1


def _window_edit(parent_recipe, child_recipe):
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
        if _shared_lower(child_recipe, lower):
            fields = (
                decision["name"],
                lower_names[0],
                upper_name,
            )
            class_id = (
                "window:"
                + ":".join(quote(field, safe="") for field in fields)
                + f":{lower}:{upper}"
            )
            return "trigger", class_id, decision["name"]
        return "trigger", f"window:{lower}:{upper}", decision["name"]
    return None


def _condition_edit(parent_recipe, child_recipe):
    """One added or removed negated message condition."""
    parent_signals = _signals(parent_recipe, "conversation")
    child_signals = _signals(child_recipe, "conversation")
    added = sorted(set(child_signals) - set(parent_signals))
    removed = sorted(set(parent_signals) - set(child_signals))
    if len(added) + len(removed) != 1 or (added and removed):
        return None
    state = bool(added)
    name = (added or removed)[0]
    signal = child_signals.get(name) or parent_signals.get(name) or {}
    source = (signal.get("feature") or {}).get("source") or {}
    if (signal.get("feature") or {}).get("type") != "count":
        return None
    if source.get("type") != "message" or not source.get("role"):
        return None
    recipe = child_recipe if state else parent_recipe
    carriers = []
    for decision in recipe.get("decisions") or []:
        conditions = (decision.get("rules") or {}).get("conditions") or []
        guards = [
            item
            for item in conditions
            if isinstance(item, dict)
            and item.get("operator") == "NOT"
            and len(item.get("conditions") or []) == 1
            and item["conditions"][0].get("type") == "conversation"
            and item["conditions"][0].get("name") == name
        ]
        if guards:
            carriers.append((decision["name"], len(guards)))
    if len(carriers) != 1 or carriers[0][1] != 1:
        return None
    decision = carriers[0][0]
    return "condition", f"condition:{decision}:{name}:negated", decision


def _rule_guard_edit(parent_recipe, child_recipe):
    """One added or removed negated conversation guard, signal left intact."""
    parent_signals = _signals(parent_recipe, "conversation")
    parent_lanes = {item["name"]: item for item in parent_recipe.get("decisions") or []}
    child_lanes = {item["name"]: item for item in child_recipe.get("decisions") or []}
    if set(parent_lanes) != set(child_lanes):
        return None
    changed = [
        name
        for name in sorted(parent_lanes)
        if parent_lanes[name].get("rules") != child_lanes[name].get("rules")
    ]
    if len(changed) != 1:
        return None
    name = changed[0]
    parent_rules = parent_lanes[name].get("rules") or {}
    child_rules = child_lanes[name].get("rules") or {}
    if {key: value for key, value in parent_rules.items() if key != "conditions"} != {
        key: value for key, value in child_rules.items() if key != "conditions"
    }:
        return None
    parent_conditions = list(parent_rules.get("conditions") or [])
    child_conditions = list(child_rules.get("conditions") or [])
    added = [item for item in child_conditions if item not in parent_conditions]
    removed = [item for item in parent_conditions if item not in child_conditions]
    if len(added) + len(removed) != 1 or (added and removed):
        return None
    guard = (added or removed)[0]
    if not (
        isinstance(guard, dict)
        and guard.get("operator") == "NOT"
        and len(guard.get("conditions") or []) == 1
    ):
        return None
    leaf = guard["conditions"][0]
    if leaf.get("type") != "conversation":
        return None
    signal_name = leaf.get("name")
    signal = parent_signals.get(signal_name)
    if signal is None:
        return None
    feature = signal.get("feature") or {}
    source = feature.get("source") or {}
    if feature.get("type") != "count" or source.get("type") != "message":
        return None
    if not source.get("role"):
        return None
    return "condition", f"condition:{name}:{signal_name}:negated", name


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
    return "binding", f"first_tool:{changed[0][0]}:{changed[0][1]}", changed[0][0]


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
    return (
        "semantic",
        f"semantic:{name}:direct_predicate:{after_predicate['gte']}",
        None,
    )


def _outside_target(doc, public):
    """The document with the edited recipe removed."""
    recipe = target(doc, public)
    return {
        **{key: value for key, value in doc.items() if key != "recipes"},
        "recipes": [
            item
            for item in doc.get("recipes") or []
            if item.get("name") != recipe["name"]
        ],
    }


def _with_source(recipe, source, items):
    result = copy.deepcopy(recipe)
    result["signals"] = {**(result.get("signals") or {}), source: items}
    return result


def _same_after_signal_revert(parent_recipe, child_recipe, source):
    """Whether the child differs only in one signal declaration of this source."""
    parent_signals = (parent_recipe.get("signals") or {}).get(source) or []
    child_signals = (child_recipe.get("signals") or {}).get(source) or []
    names = [item.get("name") for item in parent_signals if isinstance(item, dict)]
    if names != [item.get("name") for item in child_signals if isinstance(item, dict)]:
        return False
    return _with_source(
        parent_recipe, source, copy.deepcopy(parent_signals)
    ) == _with_source(child_recipe, source, copy.deepcopy(parent_signals))


def _same_after_lane_revert(parent_recipe, child_recipe, name, field):
    parent_lanes = {item["name"]: item for item in parent_recipe.get("decisions") or []}
    if name not in parent_lanes:
        return False
    lanes = []
    for lane in child_recipe.get("decisions") or []:
        if lane.get("name") == name:
            lanes.append({**lane, field: parent_lanes[name].get(field)})
        else:
            lanes.append(lane)
    return {**parent_recipe, "decisions": lanes} == parent_recipe


def _without_guard(recipe, signal):
    """The recipe with one negated conversation guard and signal removed."""
    result = copy.deepcopy(recipe)
    result["signals"] = {
        source: [
            item
            for item in (result.get("signals") or {}).get(source) or []
            if not (isinstance(item, dict) and item.get("name") == signal)
        ]
        for source in (result.get("signals") or {})
    }
    decisions = []
    for lane in result.get("decisions") or []:
        updated = lane
        rules = lane.get("rules")
        if isinstance(rules, dict):
            conditions = [
                item
                for item in rules.get("conditions") or []
                if not (
                    isinstance(item, dict)
                    and item.get("operator") == "NOT"
                    and any(
                        isinstance(leaf, dict)
                        and leaf.get("type") == "conversation"
                        and leaf.get("name") == signal
                        for leaf in item.get("conditions") or []
                    )
                )
            ]
            updated = {**lane, "rules": {**rules, "conditions": conditions}}
        decisions.append(updated)
    result["decisions"] = decisions
    return result


def _only_inferred_edit(parent_recipe, child_recipe, family, class_id):
    """Whether the whole recipe diff is exactly the inferred edit."""
    if family == "trigger":
        return _same_after_signal_revert(parent_recipe, child_recipe, "conversation")
    if family == "semantic":
        return _same_after_signal_revert(parent_recipe, child_recipe, "systemone")
    if family == "priority":
        return _same_after_lane_revert(
            parent_recipe, child_recipe, class_id.split(":")[1], "priority"
        )
    if family == "binding":
        return _same_after_lane_revert(
            parent_recipe, child_recipe, class_id.split(":")[1], "modelRefs"
        )
    if family == "condition":
        signal = class_id.split(":")[2]
        return _without_guard(parent_recipe, signal) == _without_guard(
            child_recipe, signal
        )
    return False


def _infer_edit(parent_doc, child_doc, public):
    parent_recipe, child_recipe = target(parent_doc, public), target(child_doc, public)
    condition = _condition_edit(parent_recipe, child_recipe)
    rule_guard = (
        None if condition is not None else _rule_guard_edit(parent_recipe, child_recipe)
    )
    edits = [
        edit
        for edit in (
            _window_edit(parent_recipe, child_recipe),
            condition,
            rule_guard,
            _priority_edit(parent_recipe, child_recipe),
            _first_tool_edit(parent_recipe, child_recipe),
            _semantic_edit(parent_recipe, child_recipe),
        )
        if edit is not None
    ]
    if len(edits) != 1:
        return None, "not a single recognized edit"
    family, class_id, _decision = edits[0]
    if _outside_target(parent_doc, public) != _outside_target(child_doc, public):
        return None, "changes outside the edited recipe"
    if not _only_inferred_edit(parent_recipe, child_recipe, family, class_id):
        return None, "changes outside the inferred edit"
    return (family, class_id), None


def _decision(base, candidate, comparison):
    tasks = sorted(set(base["cases"]) & set(candidate["cases"]))
    if not tasks:
        return None, "no shared tasks", {}
    by_task, conflicts = {}, []
    wins = set(comparison.get("wins") or [])
    losses = set(comparison.get("losses") or [])
    if wins & losses:
        return None, "a task is both a win and a loss", {}
    for task in tasks:
        base_strict, cand_strict = _strict(base["cases"][task]), _strict(
            candidate["cases"][task]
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
    gained = sum(
        1
        for task in tasks
        if _strict(candidate["cases"][task]) and not _strict(base["cases"][task])
    )
    lost = sum(
        1
        for task in tasks
        if _strict(base["cases"][task]) and not _strict(candidate["cases"][task])
    )
    if gained and not lost:
        decision = "advance"
    elif lost and not gained:
        decision = "drop"
    else:
        saved = sum(
            (stats.get("paired") or {}).get("joint_seconds_saved") or 0.0
            for stats in by_task.values()
        )
        if comparison.get("disposition") == "advance-to-holdout" and saved > 0:
            # The operator advanced the candidate on a verified paired gain.
            decision = "advance"
        else:
            decision = "revise"
    differing = [
        task
        for task in tasks
        if _strict(base["cases"][task]) != _strict(candidate["cases"][task])
    ]
    target = differing[0] if differing else tasks[0]
    guard = next((task for task in tasks if task != target), target)
    guard_attempts = by_task[guard]["attempts"]
    baseline_strict = next(
        (item["strict"] for item in guard_attempts if item["role"] == "baseline"),
        False,
    )
    candidate_strict = next(
        (item["strict"] for item in guard_attempts if item["role"] == "candidate"),
        False,
    )
    return (
        decision,
        None,
        {
            "by_task": by_task,
            "guard_task": guard,
            "target_task": target,
            "guard_regressed": bool(baseline_strict) and not candidate_strict,
        },
    )


def _advance_reward(detail, base):
    """Mirror the tree's A1 reward without importing search_tree."""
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
        for task in (detail["guard_task"], detail["target_task"])
        if task in base["cases"]
    )
    if saved > 0 and total > 0:
        return round(min(1.0, saved / (0.1 * total)), 6)
    return 0.0


def normalize(ledger, parent_id):
    """Return (studies, report) for the comparisons in one ledger."""
    parent = ledger.measure(parent_id)
    public = parent["public_model"]
    measurements = {
        row["record_id"]: row for row in ledger.rows() if row["kind"] == "measurement"
    }
    studies, report = [], {"rows": 0, "included": 0, "unmatched": {}, "conflicts": {}}
    comparisons = {}
    for order, row in enumerate(ledger.rows()):
        if row["kind"] != "comparison":
            continue
        report["rows"] += 1
        # A later disposition row supersedes the earlier record of the pair.
        comparisons[(row.get("baseline"), row.get("candidate"))] = (order, row)
    for order, row in sorted(comparisons.values(), key=lambda item: item[0]):
        base = measurements.get(row.get("baseline"))
        candidate = measurements.get(row.get("candidate"))
        if base is None or candidate is None:
            report["unmatched"][row["record_id"]] = "unknown measurement"
            continue
        if base.get("split") != "dev" or candidate.get("split") != "dev":
            report["unmatched"][row["record_id"]] = "not a development comparison"
            continue
        configs = {}
        for label, measurement in (("baseline", base), ("candidate", candidate)):
            try:
                raw = Path(measurement["config"]).read_bytes()
            except (OSError, KeyError):
                report["unmatched"][row["record_id"]] = f"{label} config unreadable"
                configs = None
                break
            if digest(raw) != measurement.get("config_sha256"):
                report["unmatched"][
                    row["record_id"]
                ] = f"{label} config bytes differ from the ledger hash"
                configs = None
                break
            configs[label] = raw
        if configs is None:
            continue
        try:
            base_doc = yaml.safe_load(configs["baseline"])
            child_doc = yaml.safe_load(configs["candidate"])
        except yaml.YAMLError:
            report["unmatched"][row["record_id"]] = "comparison config unreadable"
            continue
        location, reason = _infer_edit(base_doc, child_doc, public)
        if location is None:
            report["unmatched"][row["record_id"]] = reason
            continue
        decision, reason, detail = _decision(base, candidate, row)
        if decision is None:
            report["conflicts"][row["record_id"]] = reason
            continue
        family, class_id = location
        study = {
            "study": f"legacy:{row['record_id']}",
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
                "outcome": decision,
                "explanation_class": "other",
                "rules_out": [],
                "reopen_if": [],
            },
            "family": family,
            "class_id": class_id,
            "parent": base["record_id"],
            "source": f"legacy-comparison:{row['record_id']}",
            "inferred": True,
            "order": order,
            "counted": decision in ("advance", "revise", "drop"),
        }
        study["reward"] = (
            -1.0 if decision == "drop" else 0.0 if decision == "revise" else None
        )
        if decision == "advance":
            study["reward"] = _advance_reward(detail, base)
        studies.append(study)
        report["included"] += 1
    return studies, report
