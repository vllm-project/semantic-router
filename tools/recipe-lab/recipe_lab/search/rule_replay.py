"""Replay a recipe's decision rules over recorded request evidence.

A signature is the set of requests an edit routes differently. The window
signature can read that from the wire shape alone because its edit only moves
a tool-result count. Choice, score, projection and priority edits cannot: they
need the decision model's answers per request.

This module evaluates a recipe's priority-ordered rules against one evidence
packet row. Conditions the packet cannot answer are counted, never read as
false, so a caller can tell "did not match" from "could not be decided".

A choice label is decided only when the published values can decide it: a
condition-level predicate reads that option's probability directly, a
two-option question with a signal predicate is an operating point, and a signal
predicate the option fails proves a non-match. The record's matched-label list
(`signals.decision`) names the option the router chose, so a multi-choice label
is decided from that list; without it the condition stays unknown. The same
list records the bare rule name when a counted choice, set or span label matches.
"""

from __future__ import annotations

# The P(yes) a Noul answer needs when the rule declares no predicate
# (config.DefaultSystemOneNoulThreshold).
DEFAULT_NOUL_THRESHOLD = 0.5

SIGNAL_LIST_KINDS = {
    "keyword": "keyword",
    "keywords": "keyword",
    "domain": "domain",
    "context": "context",
    "conversation": "conversation",
    "metadata": "metadata",
    "input_modality": "input_modality",
    "language": "language",
    "complexity": "complexity",
    "modality": "modality",
    "agent": "agent",
    "user_feedback": "user_feedback",
    "turn_relation": "turn_relation",
    "decision": "decision",
}


def signal_definition(recipe, kind, name):
    """Return the declared signal with this name, or None."""
    for signal in (recipe.get("signals") or {}).get(kind, []) or []:
        if signal.get("name") == name:
            return signal
    return None


def _systemone_score(row, name, label=None):
    values = row.get("signal_values") or {}
    key = f"systemone:{name}" if label is None else f"systemone:{name}:{label}"
    score = values.get(key)
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return None
    return score


def _matches(value, predicate):
    """Evaluate the numeric bounds a declared predicate may carry."""
    if not isinstance(predicate, dict) or not predicate:
        return None
    if set(predicate) - {"gt", "gte", "lt", "lte"}:
        return None
    if any(type(bound) not in (int, float) for bound in predicate.values()):
        return None
    bounds = (
        ("gt", lambda a, b: a > b),
        ("gte", lambda a, b: a >= b),
        ("lt", lambda a, b: a < b),
        ("lte", lambda a, b: a <= b),
    )
    return all(
        check(value, predicate[name]) for name, check in bounds if name in predicate
    )


def leaf_state(recipe, row, condition, changed_signals=()):
    """Return True/False, or None when the packet cannot answer the condition."""
    kind = condition.get("type")
    name = condition.get("name")
    if not isinstance(kind, str) or not isinstance(name, str):
        return None
    if f"{kind}:{name}" in (row.get("signal_errors") or {}):
        return None
    if kind == "projection":
        return name in (row.get("projections") or [])
    if kind != "systemone":
        key = SIGNAL_LIST_KINDS.get(kind)
        if key is None:
            return None
        if kind in ("turn_relation", "user_feedback"):
            matches = (row.get("signals") or {}).get(key)
            return name in matches if isinstance(matches, list) else None
        declared = signal_definition(recipe, kind, name) or {}
        feature = declared.get("feature") or {}
        value = (row.get("signal_values") or {}).get(f"{kind}:{name}")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if feature.get("type") == "exists":
                return value > 0
            if feature.get("type") == "count":
                predicate = declared.get("predicate")
                return None if predicate is None else _matches(value, predicate)
        if kind == "conversation" and name in changed_signals:
            # A parent match bit cannot answer an edited count threshold.
            return None
        if name in ((row.get("signals") or {}).get(key) or []):
            return True
        # A packet that carries numeric signal values for this kind can tell
        # "the condition did not match" from "the capture never published it".
        if any(
            str(signal_key).startswith(f"{kind}:")
            for signal_key in (row.get("signal_values") or {})
        ):
            return None
        return False
    declared = signal_definition(recipe, "systemone", name)
    if declared is None:
        # An undeclared signal cannot match; it is not an unanswered score.
        return False
    question = declared.get("question") or {}
    question_type = question.get("type")
    label = condition.get("label")
    value = _systemone_score(row, name, label)
    leaf_predicate = condition.get("predicate")
    if leaf_predicate is not None:
        return None if value is None else _matches(value, leaf_predicate)
    chosen = (row.get("signals") or {}).get("decision")
    if isinstance(chosen, list):
        # Bare leaves consume the Router's match set. A Noul question can be
        # inapplicable to this turn and legitimately have no numeric score.
        reference = name if label is None else f"{name}:{label}"
        return reference in chosen
    if question_type in ("choice", "set", "span") and label is None:
        return None
    if value is None:
        return None
    counted = declared.get("labels")
    counted = counted if isinstance(counted, list) and counted else None
    signal_predicate = declared.get("predicate")
    if label is not None:
        if counted is not None and label not in counted:
            return False
        if question_type == "choice":
            if signal_predicate is None:
                return None
            decision = _matches(value, signal_predicate)
            if decision is False:
                return False
            choices = question.get("choices") or []
            return (
                decision
                if isinstance(choices, list) and len(choices) == 2  # noqa: PLR2004
                else None
            )
        if question_type in ("set", "span"):
            return (
                None if signal_predicate is None else _matches(value, signal_predicate)
            )
        return None
    if question_type == "noul":
        return _matches(value, signal_predicate or {"gte": DEFAULT_NOUL_THRESHOLD})
    if signal_predicate is not None:
        return _matches(value, signal_predicate)
    return value > 0


def edited_leaf_reader(changed_cutoffs=()):
    """Replay a changed cutoff from scores while retaining all other match facts."""
    if not changed_cutoffs:
        return leaf_state

    def read(recipe, row, leaf):
        if leaf.get("type") == "systemone" and leaf.get("name") in changed_cutoffs:
            signals = (row.get("signals") or {}).copy()
            signals.pop("decision", None)
            row = {**row, "signals": signals}
        return leaf_state(recipe, row, leaf)

    return read


def _decided(node, state):
    if state is not None:
        return state
    policy = node.get("on_unknown")
    if policy == "match":
        return True
    if policy in ("no_match", "skip"):
        return False
    return None


def node_state(
    recipe, row, node, unknown, changed_signals=(), *, evaluate_leaf=leaf_state
):
    """Evaluate one rule node; None means an unknown leaf made it undecidable."""
    if not isinstance(node, dict):
        return None
    operator = node.get("operator")
    if operator == "NOT":
        children = node.get("conditions") or []
        if len(children) != 1:
            return None
        inner = node_state(
            recipe,
            row,
            children[0],
            unknown,
            changed_signals,
            evaluate_leaf=evaluate_leaf,
        )
        return _decided(node, None if inner is None else not inner)
    if operator in ("AND", "OR"):
        children = node.get("conditions") or []
        if not children:
            # The router reads an empty AND as a match-all fallback rule, so a
            # default decision must match here too; an empty OR matches nothing.
            return operator == "AND"
        states = [
            node_state(
                recipe,
                row,
                child,
                unknown,
                changed_signals,
                evaluate_leaf=evaluate_leaf,
            )
            for child in children
        ]
        if operator == "AND":
            if any(state is False for state in states):
                return False
            return _decided(
                node, None if any(state is None for state in states) else True
            )
        if any(state is True for state in states):
            return True
        return _decided(node, None if any(state is None for state in states) else False)
    if operator is not None:
        return None
    # Only edited windows require raw counts. Keep custom readers for other leaves.
    if node.get("type") == "conversation" and node.get("name") in changed_signals:
        value = leaf_state(recipe, row, node, changed_signals)
    else:
        value = evaluate_leaf(recipe, row, node)
    state = _decided(node, value)
    if state is None:
        unknown[f"{node.get('type')}:{node.get('name')}"] = (
            unknown.get(f"{node.get('type')}:{node.get('name')}", 0) + 1
        )
    return state


class UndecidableRouteError(ValueError):
    """A higher-priority rule could match before the recorded fallback."""


def stateful_reason(recipe, row):
    """A wire row cannot reconstruct prior dispatches or consumed events."""
    from recipe_lab.core.routing_semantics import requires_router  # noqa: PLC0415

    reason = requires_router(recipe)
    if reason:
        return reason
    if any(
        decision.get("tool_turn_hold") is not None
        for decision in recipe.get("decisions") or []
    ):
        return "stateful_tool_turn_hold"
    if row.get("selection_method") in (
        "hold_decision",
        "tool_turn_hold",
        "tool_turn_hold_window",
    ):
        return "stateful_tool_turn_hold"
    return None


def _selection(decision, undecided, strict, unknown):
    from recipe_lab.core.routing_semantics import single_static  # noqa: PLC0415

    if (
        "modelRefs" in decision or decision.get("action") or decision.get("algorithm")
    ) and not single_static(decision):
        unknown["native_selection"] = unknown.get("native_selection", 0) + 1
        if strict:
            raise UndecidableRouteError("native model selection required")
        return None, True
    return decision, undecided


def select_status(
    recipe,
    row,
    unknown=None,
    changed_signals=(),
    *,
    require_decidable=False,
    evaluate_leaf=leaf_state,
):
    """Return the chosen decision and whether a higher-priority rule was undecided."""
    decisions = recipe.get("decisions") or []
    unknown = {} if unknown is None else unknown
    reason = stateful_reason(recipe, row)
    if reason:
        unknown[reason] = unknown.get(reason, 0) + 1
        if require_decidable:
            raise UndecidableRouteError(reason)
        return None, True
    ordered = sorted(
        enumerate(decisions), key=lambda item: (-item[1].get("priority", 0), item[0])
    )
    undecided = False
    for _, decision in ordered:
        rules = decision.get("rules")
        if not rules:
            return _selection(decision, undecided, require_decidable, unknown)
        state = node_state(
            recipe, row, rules, unknown, changed_signals, evaluate_leaf=evaluate_leaf
        )
        if state is True:
            return _selection(decision, undecided, require_decidable, unknown)
        if state is None:
            if require_decidable:
                raise UndecidableRouteError(
                    f"cannot replay decision {decision.get('name')}"
                )
            undecided = True
    return None, undecided


def select(
    recipe,
    row,
    unknown=None,
    changed_signals=(),
    *,
    require_decidable=False,
    evaluate_leaf=leaf_state,
):
    """Return the first matching decision in priority order, or None."""
    return select_status(
        recipe,
        row,
        unknown,
        changed_signals,
        require_decidable=require_decidable,
        evaluate_leaf=evaluate_leaf,
    )[0]


def _model(decision):
    refs = (decision or {}).get("modelRefs") or []
    first = refs[0] if refs else {}
    return first.get("model") if isinstance(first, dict) else None


def route(decision):
    """The decision name and first bound model a row would take."""
    return ((decision or {}).get("name"), _model(decision))


def delivery_policy(decision):
    """Static backend and execution settings that survive rule selection."""
    policy = {
        key: value
        for key, value in decision.items()
        if key not in {"name", "description", "rules", "priority"}
    }
    if (policy.get("algorithm") or {}).get("type", "static") == "static":
        policy.setdefault("algorithm", {"type": "static"})
        refs = []
        for raw in policy.get("modelRefs") or []:
            ref = dict(raw)
            ref.pop("reasoning_description", None)
            ref.setdefault("use_reasoning", False)
            if not ref["use_reasoning"] and ref.get("reasoning_mode") == "disabled":
                ref.pop("reasoning_mode")
            refs.append(ref)
        policy["modelRefs"] = refs
    return policy


def replay(recipe, rows):
    """Route every evidence row; report rows no decision and no catch-all cover."""
    unknown = {}
    routed = []
    undecidable = 0
    for row in rows:
        decision, uncertain = select_status(recipe, row, unknown)
        undecidable += int(uncertain)
        routed.append(
            {
                "request_id": row.get("request_id"),
                "decision": (decision or {}).get("name"),
                "decidable": not uncertain,
                "reason": stateful_reason(recipe, row)
                or ("unknown_condition" if uncertain else None),
                "model": _model(decision),
                "duration_ms": row.get("duration_ms"),
            }
        )
    return {
        "rows": routed,
        "unknown_conditions": dict(sorted(unknown.items())),
        "coverage": {
            "total": len(routed),
            "decidable": len(routed) - undecidable,
            "unknown": undecidable,
        },
    }


def signature(before, after, rows):
    """Return the rows two recipes route differently, with decisions and models."""
    changed = []
    for row in rows:
        reason = stateful_reason(before, row) or stateful_reason(after, row)
        if reason:
            raise UndecidableRouteError(reason)
        old = select(before, row)
        new = select(after, row)
        if route(old) == route(new):
            continue
        changed.append(
            {
                "request_id": row.get("request_id"),
                "before": (old or {}).get("name"),
                "after": (new or {}).get("name"),
                "before_model": _model(old),
                "after_model": _model(new),
                "duration_ms": row.get("duration_ms"),
            }
        )
    return changed
