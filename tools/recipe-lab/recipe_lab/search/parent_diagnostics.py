"""Describe signal concentration and priority-rule counterfactuals on one parent."""

from __future__ import annotations

from collections import Counter, defaultdict

from recipe_lab.evidence import signal_evidence
from recipe_lab.search import projection_candidates, rule_replay

_SAMPLE_LIMIT = 3
_IMPACTS = (
    "strong_to_fast",
    "fast_to_strong",
    "other_model_change",
    "same_model_policy_change",
    "decision_only",
    "unchanged",
)


def _sample(row):
    keys = (
        "request_id",
        "replay_id",
        "stage",
        "request_body_truncated",
        "prompt_truncated",
        "prompt_original_bytes",
        "scan_coverage",
    )
    return {key: row[key] for key in keys if key in row and row[key] is not None}


def _remember(samples, key, row):
    group = samples.setdefault(key, [])
    if len(group) < _SAMPLE_LIMIT:
        group.append(_sample(row))


def _quantiles(values):
    if not values:
        return None
    ordered = sorted(values)
    return {
        name: ordered[round((len(ordered) - 1) * fraction)]
        for name, fraction in (
            ("min", 0),
            ("p25", 0.25),
            ("p50", 0.5),
            ("p75", 0.75),
            ("max", 1),
        )
    }


def _profiles(recipe, rows):
    profiles = {}
    for rule in (recipe.get("signals") or {}).get("systemone") or []:
        name, question = rule["name"], rule.get("question") or {}
        prefix = f"systemone:{name}"
        choices = (
            [choice["key"] for choice in question.get("choices") or []]
            if question.get("type") == "choice"
            else []
        )
        keys = [f"{prefix}:{choice}" for choice in choices] or [prefix]
        scores = {key: [] for key in keys}
        missing = timeouts = errors = 0
        samples, observed = {}, []
        for row in rows:
            error = (row.get("signal_errors") or {}).get(prefix)
            if error:
                timeouts += error == "timeout"
                errors += error != "timeout"
                _remember(samples, error, row)
                continue
            observed.append(row)
            values = row.get("signal_values") or {}
            for key in keys:
                value = values.get(key)
                if type(value) in (float, int) and (not choices or 0 <= value <= 1):
                    scores[key].append(value)
            if any(
                type(values.get(k)) not in (int, float)
                or (choices and not 0 <= values[k] <= 1)
                for k in keys
            ):
                missing += 1
                _remember(samples, "missing", row)
            for label in (row.get("signals") or {}).get("decision") or []:
                if label == name or label.startswith(f"{name}:"):
                    _remember(samples, label, row)
        report = {
            "requests": len(rows),
            "missing": missing,
            "timeouts": timeouts,
            "errors": errors,
            "samples": samples,
            "values": {
                key: {"observed": len(vals), "quantiles": _quantiles(vals)}
                for key, vals in scores.items()
            },
        }
        if choices:
            report["choice"] = signal_evidence.choice_profile(
                {"signals": {"systemone": [rule]}}, observed
            ).get(name)
        profiles[name] = report
    return profiles


def rule_leaves(node, path=()):
    if "operator" not in node:
        if "type" in node:
            yield path, node
        return
    for i, child in enumerate(node.get("conditions") or []):
        yield from rule_leaves(child, (*path, i))


def projection_sources(recipe):
    sources = {}
    for mapping in (recipe.get("projections") or {}).get("mappings") or []:
        outputs = {item["name"] for item in mapping.get("outputs") or []}
        for name in outputs:
            sources[name] = (mapping, outputs)
    return sources


def leaf_value(recipe, row, leaf, sources):
    kind, name = leaf.get("type"), leaf.get("name")
    key = f"{kind}:{name}"
    if key in (row.get("signal_errors") or {}):
        return None
    if kind == "systemone" and leaf.get("predicate") is None:
        # The Router reads membership for every unmodified SystemOne rule,
        # including Noul questions that had no applicable tool result to score.
        matches = (row.get("signals") or {}).get("decision")
        if isinstance(matches, list):
            ref = name if leaf.get("label") is None else f"{name}:{leaf['label']}"
            return ref in matches
    if kind == "projection":
        mapping, siblings = sources.get(name, ({}, {name}))
        matches = row.get("projections") or []
        if not row.get("projection_matches_recorded") and not siblings.intersection(
            matches
        ):
            if mapping.get("method") != "threshold_bands":
                return None
            projected = projection_candidates.projection_row(
                recipe, {"mapping": mapping["name"]}, row
            )
            return None if projected is None else name in projected["projections"]
    elif kind != "systemone" and (
        rule_replay.SIGNAL_LIST_KINDS.get(kind) not in (row.get("signals") or {})
        and key not in (row.get("signal_values") or {})
    ):
        return None
    return rule_replay.leaf_state(recipe, row, leaf)


def decision_opportunities(recipe, rows, scope=None):
    """Describe recorded decisions without simulating session state or claiming causality."""
    events = Counter(signal_evidence.route_event(r) for r in rows)
    observed = [
        r for r in rows if signal_evidence.route_event(r) in ("decision", "retention")
    ]
    fresh = [r for r in observed if r.get("ladder_move") == "fresh"]
    sources = projection_sources(recipe)
    lanes = {}

    def unit(row):
        return (scope or {}).get(signal_evidence.request_key(row)) or row.get(
            "session_sha256"
        )

    for lane in recipe["decisions"]:
        name = lane["name"]
        selected = [r for r in observed if r["decision"] == name]
        stats = {
            "decisions": len(selected),
            "fresh": sum(r["decision"] == name for r in fresh),
            "requests": sum(r["decision"] == name for r in rows),
            "units": len({unit(r) for r in selected if unit(r)}),
        }
        lanes[name] = stats
        rules = lane.get("rules") or {}
        leaves = list(rule_leaves(rules))
        conditions = [
            (path, node) for path, node in leaves if node.get("type") == "systemone"
        ]
        if not conditions:
            continue
        misses = [r for r in fresh if r["decision"] != name]
        stats["fresh_conditions"] = []
        for path, leaf in conditions:
            key = "systemone:" + leaf["name"]
            counts = Counter()
            for r in misses:
                values = r.get("signal_values") or {}
                labels = (r.get("signals") or {}).get("decision") or []
                if not any(
                    k == key or k.startswith(key + ":") for k in values
                ) and not any(
                    k == leaf["name"] or k.startswith(leaf["name"] + ":")
                    for k in labels
                ):
                    counts["unknown"] += 1
                    continue
                state = leaf_value(recipe, r, leaf, sources)
                counts[{True: "matched", False: "missed", None: "unknown"}[state]] += 1
            stats["fresh_conditions"].append(
                {
                    "path": list(path),
                    "signal": key,
                    "label": leaf.get("label"),
                    **counts,
                }
            )
        stats["higher_priority_match"] = sum(
            isinstance(r.get("decision_priority"), (int, float))
            and r["decision_priority"] > lane.get("priority", 0)
            and rule_replay.node_state(recipe, r, rules, {}) is True
            for r in misses
        )
        model = single_model(lane)
        if model:
            stats["same_model_on_other_rule"] = sum(
                r.get("selected_model") == model for r in misses
            )
    return {
        "events": events,
        "fresh": len(fresh),
        "unit": "task" if scope else "session",
        "decisions": lanes,
    }


def _stage(row, recipe):
    if row.get("stage"):
        return row["stage"]
    # Some harnesses omit the request body and session phase. A recorded tool
    # cycle count still distinguishes the pre-tool and post-tool trajectories.
    signals = (recipe.get("signals") or {}).get("conversation") or []
    for signal in signals:
        if signal.get("feature") == {
            "type": "count",
            "source": {"type": "assistant_tool_cycle"},
        }:
            count = (row.get("signal_values") or {}).get(
                f"conversation:{signal['name']}"
            )
            if type(count) in (float, int) and count >= 0:
                return "before_tool_cycle" if count == 0 else "after_tool_cycle"
    return "unknown"


def single_model(lane):
    refs = (lane or {}).get("modelRefs") or []
    if len(refs) == 1:
        return refs[0].get("model")
    return None


def _impact(before, after, strong, fast):
    old, new = single_model(before), single_model(after)
    if not old or not new:
        return None
    if old != new:
        if (old, new) == (strong, fast):
            return "strong_to_fast"
        if (old, new) == (fast, strong):
            return "fast_to_strong"
        return "other_model_change"
    if before is after:
        return "unchanged"
    if rule_replay.delivery_policy(before) != rule_replay.delivery_policy(after):
        return "same_model_policy_change"
    return "decision_only"


def _force_false(node, path):
    if not path:
        return {"operator": "OR", "conditions": []}
    index, *rest = path
    children = list(node["conditions"])
    children[index] = _force_false(children[index], rest)
    return {**node, "conditions": children}


def _disabled(recipe, lane, path):
    # Replace one occurrence by path. YAML aliases may reuse the same leaf object.
    edit = {**lane, "rules": _force_false(lane["rules"], path)}
    return {
        **recipe,
        "decisions": [
            edit if other is lane else other for other in recipe["decisions"]
        ],
    }


def _covering_siblings(recipe, row, rules, path, read):
    for depth, index in enumerate(path):
        children = rules["conditions"]
        if rules["operator"] == "OR":
            for i, sibling in enumerate(children):
                if (
                    i != index
                    and rule_replay.node_state(
                        recipe, row, sibling, {}, evaluate_leaf=read
                    )
                    is True
                ):
                    yield str([*path[:depth], i])
        rules = children[index]


def _condition(lane, path, leaf):
    return {
        "decision": lane["name"],
        "path": list(path),
        "condition": leaf,
        "matched": 0,
        "missing": 0,
        "covered_by_priority": Counter(),
        "covered_in_same_rule": 0,
        "co_matching_conditions": Counter(),
        "observed_impact": dict.fromkeys(_IMPACTS, 0),
        "changed_by_task": {},
        "transitions": {},
        "samples": {},
    }


def build(recipe, rows, *, scope, strong, fast):
    """Replay one verified parent scope, forcing each leaf occurrence false in turn."""
    rows = sorted(
        (r for r in rows if signal_evidence.request_key(r) in scope),
        key=signal_evidence.request_key,
    )
    by_task, by_stage, task_stages = (
        defaultdict(list),
        defaultdict(list),
        defaultdict(list),
    )
    branches, conditions, leaves = {}, [], []
    ordered = sorted(
        recipe.get("decisions") or [], key=lambda lane: -lane.get("priority", 0)
    )
    for lane in ordered:
        branches[lane["name"]] = {
            "priority": lane.get("priority", 0),
            "selected": 0,
            "matched": 0,
            "unknown": 0,
            "covered_by_priority": Counter(),
        }
        for path, leaf in rule_leaves(lane.get("rules") or {}):
            leaves.append((lane, leaf, _disabled(recipe, lane, path)))
            conditions.append(_condition(lane, path, leaf))
    sources = projection_sources(recipe)
    problems, samples = Counter(), {}
    for row in rows:
        task, stage = scope[signal_evidence.request_key(row)], _stage(row, recipe)
        by_task[task].append(row)
        by_stage[stage].append(row)
        task_stages[task, stage].append(row)
        if row.get("decision") in branches:
            branches[row["decision"]]["selected"] += 1
        values = {
            id(leaf): leaf_value(recipe, row, leaf, sources) for _, leaf, _ in leaves
        }

        def read(_recipe, _row, node, values=values):
            return values[id(node)]

        try:
            before = rule_replay.select(
                recipe, row, require_decidable=True, evaluate_leaf=read
            )
        except rule_replay.UndecidableRouteError:
            before = None
            issue = "undecidable_parent"
        else:
            issue = None
            if row.get("decision_strategy", "priority") != "priority" or row.get(
                "tiered_ranking"
            ):
                issue = "unsupported_parent_ranking"
            elif not before or before["name"] != row.get("decision"):
                issue = "parent_decision_mismatch"
            elif not single_model(before) or not row.get("selected_model"):
                issue = "unverified_parent_model"
            elif single_model(before) != row["selected_model"]:
                issue = "parent_model_mismatch"
        if issue:
            problems[issue] += 1
            _remember(samples, issue, row)
        matches = set()
        for lane in ordered:
            branch = branches[lane["name"]]
            rules = lane.get("rules")
            state = (
                rule_replay.node_state(recipe, row, rules, {}, evaluate_leaf=read)
                if rules
                else True
            )
            branch["unknown"] += state is None
            branch["matched"] += state is True
            if state is True:
                matches.add(lane["name"])
            if not issue and state and lane is not before:
                branch["covered_by_priority"][before["name"]] += 1
        for (lane, leaf, disabled), stats in zip(leaves, conditions, strict=True):
            state = values[id(leaf)]
            stats["missing"] += state is None
            stats["matched"] += state is True
            if issue or state is None:
                continue
            try:
                after = (
                    rule_replay.select(
                        disabled, row, require_decidable=True, evaluate_leaf=read
                    )
                    if state
                    else before
                )
            except rule_replay.UndecidableRouteError:
                continue
            if after and after["name"] == lane["name"]:
                after = lane
            effect = _impact(before, after, strong, fast)
            if effect is None:
                continue
            stats["observed_impact"][effect] += 1
            if state and before is not lane and lane["name"] in matches:
                stats["covered_by_priority"][before["name"]] += 1
            elif state and before is after is lane:
                stats["covered_in_same_rule"] += 1
                stats["co_matching_conditions"].update(
                    _covering_siblings(recipe, row, lane["rules"], stats["path"], read)
                )
            if effect != "unchanged":
                stats["changed_by_task"].setdefault(task, Counter())[effect] += 1
                stats["transitions"].setdefault(before["name"], Counter())[
                    after["name"]
                ] += 1
                _remember(stats["samples"], effect, row)
    missing = sorted(set(scope) - {signal_evidence.request_key(r) for r in rows})
    complete = bool(scope) and not missing and not problems
    for stats in conditions:
        observed = stats["observed_impact"]
        stats["evaluated"] = sum(observed.values())
        stats["impact"] = (
            observed if complete and stats["evaluated"] == len(scope) else None
        )
    return {
        "status": (
            "complete"
            if complete and all(s["impact"] is not None for s in conditions)
            else "insufficient_evidence"
        ),
        "requests": len(rows),
        "expected": len(scope),
        "missing_requests": len(missing),
        "missing_request_examples": missing[:_SAMPLE_LIMIT],
        "parent_issues": problems,
        "parent_issue_samples": samples,
        "branches": branches,
        "conditions": conditions,
        "signals": {
            "all": _profiles(recipe, rows),
            "by_task": {k: _profiles(recipe, v) for k, v in sorted(by_task.items())},
            "by_stage": {k: _profiles(recipe, v) for k, v in sorted(by_stage.items())},
            "by_task_stage": [
                {"task": task, "stage": stage, "profile": _profiles(recipe, group)}
                for (task, stage), group in sorted(task_stages.items())
            ],
        },
    }
