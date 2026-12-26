"""Describe the knobs on one deployed recipe and derive a guarded count handoff."""

import re

import yaml

from recipe_lab.actions import (
    condition_action,
    generation,
    rule_branch_action,
    semantic_space,
)
from recipe_lab.actions.choice_action import apply_choice
from recipe_lab.actions.choice_action import targets as choice_targets
from recipe_lab.actions.first_tool_action import first_tool_edit, verify_guards
from recipe_lab.actions.maintained import gate_config
from recipe_lab.actions.priority_action import (
    apply_priority,
)
from recipe_lab.actions.priority_action import (
    targets as priority_targets,
)
from recipe_lab.actions.projection_action import (
    apply_projection,
)
from recipe_lab.actions.projection_action import (
    targets as projection_targets,
)
from recipe_lab.actions.semantic_depth import threshold_sites
from recipe_lab.actions.window_action import (
    apply_window,
    guard_leaves,
    load_space,
    named,
    reference_count,
    space_mapping,
    threshold,
    window_bounds,
)
from recipe_lab.core.loop_evidence import check, digest, require_isolated, target
from recipe_lab.core.routing_semantics import algorithm as effective_algorithm
from recipe_lab.core.routing_semantics import requires_router, strategy
from recipe_lab.core.routing_semantics import single_static as _static
from recipe_lab.search.casebook import load_cases

REQUIREMENTS = {"context": "known_limits", "capabilities": "declared"}
SOURCE_TYPES = {"message": "all_messages", "assistant_tool_cycle": "tool_results"}


def _model_cards(doc, strong, fast):
    check(strong != fast, "strong and fast require distinct model bindings")
    cards = doc["providers"]["models"]
    return {
        role: named(cards, name, "provider model")
        for role, name in (("strong", strong), ("fast", fast))
    }


def _refs(lane):
    return [r.get("model") for r in lane.get("modelRefs", [])]


def _guarded(recipe):
    return recipe.get("candidate_requirements") == REQUIREMENTS


def _plain_models(lane):
    refs = lane.get("modelRefs")
    if not isinstance(refs, list) or not refs:
        return None
    if any(
        not isinstance(r, dict)
        or set(r) != {"model"}
        or not isinstance(r["model"], str)
        for r in refs
    ):
        return None
    return [r["model"] for r in refs]


def _is_catch_all(lane):
    rules = lane.get("rules")
    return not rules or not rules.get("conditions")


def _count_predicate(recipe, lane):
    """Recognize exactly a conjunction of simple count bounds, including NOT gte."""
    rules = lane.get("rules") or {}
    if (
        rules.get("operator") != "AND"
        or set(rules) - {"operator", "conditions", "on_unknown"}
        or rules.get("on_unknown", "no_match") != "no_match"
        or not rules.get("conditions")
    ):
        return None
    signals = recipe.get("signals", {}).get("conversation", [])
    feature, lower, upper = None, 0, None
    for leaf in rules["conditions"]:
        negated = leaf.get("operator") == "NOT"
        if negated:
            if set(leaf) != {"operator", "conditions"} or len(leaf["conditions"]) != 1:
                return None
            condition = leaf["conditions"][0]
        else:
            condition = leaf
        if set(condition) != {"type", "name"} or condition["type"] != "conversation":
            return None
        matches = [s for s in signals if s.get("name") == condition["name"]]
        if len(matches) != 1:
            return None
        signal = matches[0]
        f = signal.get("feature", {})
        source = f.get("source", {})
        kind = SOURCE_TYPES.get(source.get("type"))
        if (
            set(f) != {"type", "source"}
            or f["type"] != "count"
            or set(source) != {"type"}
            or not kind
            or feature not in (None, kind)
        ):
            return None
        feature = kind
        bounds = signal.get("predicate") or {}
        if not bounds or (negated and len(bounds) != 1):
            return None
        for op, n in bounds.items():
            if (
                op not in ("gt", "gte", "lt", "lte")
                or type(n) is not int
                or not 0 <= n < 2**53
            ):
                return None
            if negated:
                flipped = {"gt": "lte", "gte": "lt", "lt": "gte", "lte": "gt"}[op]
            else:
                flipped = op
            if flipped in ("gt", "gte"):
                lower = max(lower, n + (flipped == "gt"))
            else:
                limit = n - (flipped == "lt")
                upper = limit if upper is None else min(upper, limit)
    if upper is not None and upper < lower:
        return None
    return {"feature": feature, "lower": lower, "upper": upper}


def _descriptor(kind, reason, predicate=None):
    return {
        "id": "parent",
        "source": "config",
        "kind": kind,
        "predicate": predicate,
        "reason": reason,
    }


def _routing_shape(recipe, strong, fast, *, historical):
    lanes = recipe.get("decisions", [])
    static = {"type": "static"}
    if (
        strategy(recipe) != "priority"
        or not lanes
        or any(d.get("algorithm", static) != static or d.get("action") for d in lanes)
    ):
        return _descriptor(
            "requires_probe", "requires priority routing and static model bindings"
        )
    catchall = [d for d in lanes if _is_catch_all(d)]
    if len(catchall) != 1 or _refs(catchall[0]) != [strong]:
        return _descriptor(
            "requires_probe", "strong singleton catch-all not established"
        )
    if len(lanes) == 1:
        return _descriptor("fixed_strong", "the only decision binds the strong model")
    targets = [d for d in lanes if _refs(d) in ([fast], [fast, strong])]
    if len(targets) != 1 or any(
        d is not targets[0] and _refs(d) != [strong] for d in lanes
    ):
        return _descriptor(
            "requires_probe", "multiple route mechanisms need gateway probes"
        )
    lane = targets[0]
    if any(type(d.get("priority", 0)) is not int for d in lanes) or any(
        d is not lane and d.get("priority", 0) >= lane.get("priority", 0) for d in lanes
    ):
        return _descriptor(
            "requires_probe", "a higher or tied decision may override the count"
        )
    predicate = _count_predicate(recipe, lane)
    if predicate is None or (
        not historical and (len(lanes) != 2 or not _guarded(recipe))  # noqa: PLR2004
    ):
        return _descriptor(
            "requires_probe", "requires complete rules and target eligibility checks"
        )
    result = _descriptor(
        "count_handoff",
        "visible count predicate; confirm effective routing on the gateway",
        predicate,
    )
    result.update(decision=lane["name"], priority=lane.get("priority", 0))
    return result


def extract_candidate(doc, *, public_model, strong, fast):
    """Describe an observed predicate. A predicate does not attest to candidate delivery."""
    return _routing_shape(target(doc, public_model), strong, fast, historical=False)


def extract_reference(doc, *, public_model, strong, fast):
    """Read the dominant count branch of a reference, independent of its old provider settings."""
    recipe = target(doc, public_model)
    result = _routing_shape(recipe, strong, fast, historical=True)
    result.update(
        source="reference",
        reference_recipe=recipe["name"],
        reference_requirements_declared=_guarded(recipe),
    )
    return result


HANDOFF_DECISION = "lab_late_fast"
HANDOFF_SIGNAL = "lab_late_tool_results"
HANDOFF_ADAPTATIONS = {"adaptation": {"candidate_set": "decision"}}
HANDOFF_PLUGINS = {"request_params"}
LANE_FIELDS = {
    "name",
    "description",
    "priority",
    "algorithm",
    "modelRefs",
    "rules",
    "adaptations",
    "reliability",
    "plugins",
}


def _signal_names(recipe):
    signals = recipe.get("signals")
    if not isinstance(signals, dict):
        return set()
    return {
        row.get("name")
        for rows in signals.values()
        if isinstance(rows, list)
        for row in rows
        if isinstance(row, dict)
    }


def _handoff_priority(recipe):
    """The first free integer directly above the unique catch-all decision."""
    lanes = recipe.get("decisions", [])
    catch_all = [lane for lane in lanes if _is_catch_all(lane)]
    if len(catch_all) != 1:
        return None
    base = catch_all[0]
    priority = base.get("priority")
    if type(priority) is not int or not 0 <= priority < 2**31 - 1:
        return None
    if any(
        type(lane.get("priority")) is not int or lane["priority"] < priority
        for lane in lanes
    ):
        return None
    used = {lane["priority"] for lane in lanes}
    higher = min((p for p in used if p > priority), default=2**31 - 1)
    slot = priority + 1
    while slot < higher and slot in used:
        slot += 1
    return slot if slot < higher else None


def _render_blocker(recipe, cards):
    if not _guarded(recipe):
        return "requires declared capabilities and known context limits"
    if set(recipe) - {
        "name",
        "description",
        "strategy",
        "candidate_requirements",
        "signals",
        "projections",
        "decisions",
    }:
        return "the parent recipe carries controls outside signals, projections and decisions"
    signals = recipe.get("signals")
    if signals is not None and (
        not isinstance(signals, dict)
        or not isinstance(signals.get("conversation", []), list)
    ):
        return "the parent signals must be a mapping of signal families"
    lanes = recipe.get("decisions", [])
    names = [lane.get("name") for lane in lanes]
    priorities = [lane.get("priority") for lane in lanes]
    if (
        strategy(recipe) != "priority"
        or not lanes
        or len(set(names)) != len(lanes)
        or any(type(p) is not int for p in priorities)
        or len(set(priorities)) != len(lanes)
    ):
        return "requires unique decision names and integer priorities under priority routing"
    catch_all = [lane for lane in lanes if _is_catch_all(lane)]
    if len(catch_all) != 1:
        return "expected exactly one rule-less catch-all decision"
    base = catch_all[0]
    models = _plain_models(base)
    if models is None or not set(models) <= {
        cards["strong"]["name"],
        cards["fast"]["name"],
    }:
        return "the catch-all must bind non-empty plain references to the planning pair"
    algorithm = base.get("algorithm") or {}
    minimum = algorithm.get("minimum_candidates", 1)
    if (
        algorithm.get("type") != "static"
        or set(algorithm) - {"type", "minimum_candidates"}
        or type(minimum) is not int
        or not 1 <= minimum <= len(models)
    ):
        return "the catch-all must use a guarded static algorithm"
    if set(base) - LANE_FIELDS:
        return "existing decision has behavior outside the guarded static handoff edit"
    if base.get("adaptations") not in (None, HANDOFF_ADAPTATIONS):
        return "the catch-all carries adaptations outside the guarded handoff edit"
    if any(
        not isinstance(p, dict) or p.get("type") not in HANDOFF_PLUGINS
        for p in base.get("plugins") or []
    ):
        return "the catch-all carries plugins outside request parameters"
    if HANDOFF_DECISION in set(names):
        return "generated decision name already exists"
    if HANDOFF_SIGNAL in _signal_names(recipe):
        return "generated signal name already exists"
    if _handoff_priority(recipe) is None:
        return "no free priority slot directly above the catch-all"
    return _tool_capability_blocker(cards)


def _tool_capability_blocker(cards):
    for card in cards.values():
        caps = {
            c.strip().lower()
            for c in card.get("capabilities", [])
            if isinstance(c, str)
        }
        if not ({"text", "chat"} & caps and {"tool_use", "tools"} & caps):
            return "both selected models require declared text and tool capability"
        if any(
            type(card.get(k)) is not int or card[k] <= 0
            for k in ("context_window_size", "max_output_tokens")
        ):
            return (
                "both selected models require known positive context and output limits"
            )
    return None


def render_handoff(doc, *, public_model, strong, fast, threshold):
    """Insert one >= tool-results action above the existing catch-all decision."""
    check(
        type(threshold) is int and 0 < threshold < 2**53,
        "invalid tool-result threshold",
    )
    recipe = require_isolated(doc, public_model)
    blocker = _render_blocker(recipe, _model_cards(doc, strong, fast))
    check(blocker is None, blocker or "")
    signals = recipe.get("signals") or {}
    lanes = list(recipe["decisions"])
    base = next(lane for lane in lanes if _is_catch_all(lane))
    signal = {
        "name": HANDOFF_SIGNAL,
        "feature": {"type": "count", "source": {"type": "assistant_tool_cycle"}},
        "predicate": {"gte": threshold},
    }
    branch = {
        **base,
        "name": HANDOFF_DECISION,
        "description": "Prefer the fast model after the declared tool-result count.",
        "priority": _handoff_priority(recipe),
        "rules": {
            "operator": "AND",
            "on_unknown": "no_match",
            "conditions": [{"type": "conversation", "name": HANDOFF_SIGNAL}],
        },
        "modelRefs": [{"model": fast}, {"model": strong}],
    }
    index = lanes.index(base)
    changed = {
        **recipe,
        "signals": {
            **signals,
            "conversation": [*(signals.get("conversation") or []), signal],
        },
        "decisions": [*lanes[:index], branch, *lanes[index:]],
    }
    return {**doc, "recipes": [changed if r is recipe else r for r in doc["recipes"]]}


def _dependencies(rule):
    if "type" in rule and "name" in rule:
        return [{"type": rule["type"], "name": rule["name"]}]
    return [
        leaf for child in rule.get("conditions", []) for leaf in _dependencies(child)
    ]


def _conversation_sources(recipe):
    declared = recipe.get("signals")
    signals = (
        declared.get("conversation") if isinstance(declared, dict) else None
    ) or []
    return {
        s["name"]: s.get("feature", {}).get("source", {})
        for s in signals
        if isinstance(s, dict) and "name" in s
    }


def window_targets(doc, recipe, public):
    """Recognize distinct count windows, including report-only nested guards."""
    seen = set()
    sources = _conversation_sources(recipe)
    signals = (recipe.get("signals") or {}).get("conversation") or []
    for lane in recipe.get("decisions", []):
        rules = lane.get("rules") or {}
        where = {
            "public_model": public,
            "recipe": recipe["name"],
            "decision": lane["name"],
        }
        for positives, negatives in guard_leaves(rules):
            for lo in positives:
                for hi in negatives:
                    if not all(
                        sources.get(k) == {"type": "assistant_tool_cycle"}
                        for k in (lo, hi)
                    ):
                        continue
                    key = (lane["name"], lo, hi)
                    if key in seen:
                        continue
                    seen.add(key)
                    fields = {**where, "lower_signal": lo, "upper_signal": hi}
                    try:
                        lower, upper = window_bounds(doc, fields)
                        yield {
                            **fields,
                            "current_lower": lower,
                            "current_upper": upper,
                            "editable": True,
                        }
                        continue
                    except ValueError:
                        pass
                    try:
                        lower = threshold(named(signals, lo, "conversation signal"))
                        upper = threshold(named(signals, hi, "conversation signal")) - 1
                    except ValueError:
                        continue
                    if lower > upper or reference_count(recipe, hi) != 1:
                        continue
                    yield {
                        **fields,
                        "current_lower": lower,
                        "current_upper": upper,
                        "editable": False,
                        "reason": "the window is nested; the editor requires it to be the decision's top-level conjunction",
                    }


def _existing_edits(doc, recipe, cards, public):
    first = []
    sources = _conversation_sources(recipe)
    counters = sorted(
        name
        for name, source in sources.items()
        if source == {"type": "assistant_tool_cycle"}
    )
    bindings = [c["name"] for c in cards.values()]
    pair = set(bindings)
    for lane in recipe.get("decisions", []):
        rules = lane.get("rules") or {}
        where = {
            "public_model": public,
            "recipe": recipe["name"],
            "decision": lane["name"],
        }
        models = _plain_models(lane)
        if (
            not _guarded(recipe)
            or _tool_capability_blocker(cards)
            or not _static(lane)
            or models is None
            or len(models) != 1
            or models[0] not in pair
        ):
            continue
        for positives, negatives in guard_leaves(rules):
            offered = [
                n for n in positives if sources.get(n) == {"type": "tool_definition"}
            ]
            disabled = [
                n for n in negatives if sources.get(n) == {"type": "tool_choice_none"}
            ]
            assistant = [
                n
                for n in negatives
                if sources.get(n) == {"type": "message", "role": "assistant"}
            ]
            if len(offered) != 1 or len(disabled) != 1 or len(assistant) > 1:
                continue
            fields = {
                **where,
                "tools_signal": offered[0],
                "disabled_signal": disabled[0],
                "assistant_signal": assistant[0] if assistant else None,
            }
            try:
                verify_guards(recipe, lane, fields)
            except ValueError:
                continue
            first.append(
                {
                    **fields,
                    "current_model": models[0],
                    "allowed_models": bindings,
                    "editable": True,
                    "scope": "all requests matching this decision",
                }
            )
            break
    return {
        "windows": list(window_targets(doc, recipe, public)),
        "first": first,
        "counters": counters,
    }


def _inventory(doc, recipe, cards, public, semantic_scores=None):
    decisions = []
    signals = recipe.get("signals", {})
    for lane in recipe.get("decisions", []):
        plugins = lane.get("plugins", [])
        reliability = lane.get("reliability") or {}
        durations = {
            k: v
            for k, v in reliability.items()
            if k
            in (
                "total_timeout",
                "per_try_timeout",
                "idle_timeout",
                "first_byte_timeout",
            )
            and isinstance(v, str)
            and re.fullmatch(r"(?:[0-9.]+(?:h|m|s|ms|us|µs|ns))+", v)
        }
        decisions.append(
            {
                "name": lane["name"],
                "priority": lane.get("priority", 0),
                "algorithm": effective_algorithm(lane),
                "models": _refs(lane),
                "dependencies": _dependencies(lane.get("rules") or {}),
                "plugin_types": [p.get("type") for p in plugins],
                "generation": [
                    {
                        k: v
                        for k, v in p.get("configuration", {}).items()
                        if k in generation.FIELDS and type(v) is int
                    }
                    for p in plugins
                    if p.get("type") == "request_params"
                ],
                "reliability_fields": sorted(lane.get("reliability") or {}),
                "timeouts": durations,
                "retention_fields": sorted(lane.get("retention") or {}),
                "retention": {
                    k: v
                    for k, v in (lane.get("retention") or {}).items()
                    if k
                    in {
                        "drop",
                        "ttl_turns",
                        "keep_current_model",
                        "prefer_prefix_retention",
                    }
                    and type(v) in (int, bool)
                },
            }
        )
    numbers = []
    for sig in signals.get("conversation", []):
        f = sig.get("feature", {})
        numbers.append(
            {
                "name": sig["name"],
                "feature": f.get("type"),
                "source": {
                    k: v
                    for k, v in f.get("source", {}).items()
                    if k in ("type", "role")
                },
                "bounds": {
                    k: v
                    for k, v in (sig.get("predicate") or {}).items()
                    if k in ("gt", "gte", "lt", "lte") and type(v) in (int, float)
                },
            }
        )
    edits = _existing_edits(doc, recipe, cards, public)
    windows, first, counters = edits["windows"], edits["first"], edits["counters"]
    blocker = _render_blocker(recipe, cards)
    semantic = threshold_sites(recipe, cards["strong"]["name"], cards["fast"]["name"])
    semantic_space.enrich(semantic, semantic_scores or {})
    priority = priority_targets(recipe)
    choices = choice_targets(recipe)
    bands = projection_targets(recipe)
    branches = list(rule_branch_action.discover(recipe))
    editable_windows = [target for target in windows if target["editable"]]
    editable_priority = [target for target in priority if target["editable"]]
    editable_choices = [target for target in choices if target["editable"]]
    editable_bands = [target for target in bands if target["editable"]]
    editable_semantic = [site for site in semantic if site.get("editable")]
    if windows:
        window_reason = None
    elif counters:
        window_reason = (
            "assistant_tool_cycle count signals exist but no decision conjoins a "
            "lower bound with its negated upper bound"
        )
    else:
        window_reason = "this recipe declares no assistant_tool_cycle count signal"
    first_reason = (
        None
        if first
        else "no static single-model decision conjoins an offered-tool guard with an enabled tool-choice guard"
    )
    semantic_reason = (
        None
        if editable_semantic
        else (
            "no systemone signal is directly consumed by exactly one static decision"
            if not semantic
            else "direct SystemOne predicates need signal-evidence scores (at least two distinct values) before a cutoff class can be declared"
        )
    )
    priority_reason = (
        None
        if editable_priority
        else "no rule-bearing decision has a free integer rank that crosses a neighbour"
    )
    choice_reason = (
        None
        if editable_choices
        else "no static decision reads one declared choice label exactly once"
    )
    band_reason = (
        None
        if editable_bands
        else "no shared threshold-band boundary has an interior alternative"
    )
    unsupported = [
        {"family": family, "target": name, "reason": reason}
        for family, name, reason in (
            ("trigger", "late_tool_results", blocker),
            ("trigger", "tool_result_window_upper", window_reason),
            ("binding", "first_tool_model", first_reason),
            ("priority", "decision_priority", priority_reason),
            ("semantic", "semantic_threshold", semantic_reason),
            ("semantic", "choice_label", choice_reason),
            ("semantic", "projection_boundary", band_reason),
        )
        if reason
    ]
    if counters and windows and not editable_windows:
        unsupported.append(
            {
                "family": "trigger",
                "target": "tool_result_window_upper",
                "reason": "count windows are nested inside another rule; the editor requires a decision-level conjunction",
            }
        )
    return {
        "public_model": public,
        "recipe": recipe["name"],
        "strategy": strategy(recipe, doc),
        "supported": bool(
            editable_windows
            or first
            or editable_semantic
            or editable_priority
            or editable_choices
            or editable_bands
            or any(site["editable"] for site in branches)
            or blocker is None
        ),
        "unsupported_reasons": unsupported,
        "signal_families": sorted(signals),
        "conversation_signals": numbers,
        **({"semantic_thresholds": semantic} if semantic else {}),
        "choice_labels": choices,
        "rule_branches": branches,
        "projection_boundaries": bands,
        "decision_priorities": priority,
        "decisions": decisions,
        "candidate_requirements": {
            k: v
            for k, v in recipe.get("candidate_requirements", {}).items()
            if k in REQUIREMENTS
        },
        "providers": {
            role: {
                k: card.get(k)
                for k in (
                    "name",
                    "provider_model_id",
                    "capabilities",
                    "context_window_size",
                    "max_output_tokens",
                )
            }
            for role, card in cards.items()
        },
        "families": {
            "trigger": {
                "review_when": "the target trace contains discriminating count boundaries",
                "source": "recipe.signals.conversation and decision.rules",
                "status": (
                    "editable"
                    if blocker is None or editable_windows
                    else "no_supported_parent_shape"
                ),
                "late_tool_results": {
                    "parent_compatible": blocker is None,
                    "reason": blocker,
                    "requires": "a source threshold and a guarded static catch-all decision",
                },
                "tool_result_window_upper": {
                    "targets": windows,
                    "count_signals": counters,
                    "requires": "a decision conjunction with a lower and a negated upper assistant_tool_cycle count signal",
                    **({"reason": window_reason} if window_reason else {}),
                },
            },
            "binding": {
                "review_when": "an eligible alternative can serve the guarded branch",
                "source": "decision.modelRefs, decision.rules and providers.models",
                "status": "editable" if first else "no_supported_parent_shape",
                "first_tool_model": {
                    "targets": first,
                    "requires": "a static single-model decision whose conjunction requires an offered tool and an enabled tool choice",
                    **({"reason": first_reason} if first_reason else {}),
                },
            },
            "priority": {
                "review_when": "gateway selection shows another matching rule won",
                "source": "decision.priority and decision.rules",
                "status": (
                    "editable" if editable_priority else "no_supported_parent_shape"
                ),
                "decision_priority": {
                    "targets": priority,
                    "requires": "a rule-bearing decision and a free integer rank that crosses a neighbour; confirm overlap on the gateway",
                },
            },
            "semantic": {
                "review_when": "a semantic class or a projected effort band disagrees with the measured route",
                "source": "recipe.signals.systemone and recipe.projections.mappings",
                "status": (
                    "editable"
                    if editable_semantic or editable_choices or editable_bands
                    else "no_supported_parent_shape"
                ),
                "semantic_threshold": {
                    "targets": semantic,
                    "requires": "a SystemOne signal directly consumed by exactly one static decision",
                },
                "choice_label": {
                    "targets": choices,
                    "requires": "a static decision that reads one declared choice label exactly once",
                },
                "projection_boundary": {
                    "targets": bands,
                    "requires": "adjacent threshold bands that share one gte/lt boundary",
                },
            },
            "generation": {
                "review_when": "effective generation settings explain a measured difference",
                "source": "decision.plugins.request_params and the recorded dispatch body",
                "editable_fields": list(generation.FIELDS),
                "search_evidence": "cost_accounting.generation on served development requests",
                "status": "attributed_from_receipts",
                "requires": "a recorded receipt whose dispatch body carries max_tokens, max_completion_tokens, max_output_tokens or reasoning_effort",
                "evidence": [
                    "effective_max_tokens",
                    "reasoning_effort",
                    "explicit_override",
                ],
                "read_by": "measurements[].cases.<task>.generation",
            },
            "reliability": {
                "review_when": "a transport failure affects completed task grades",
                "source": "decision.reliability and the recorded response receipt",
                "status": "attributed_from_receipts",
                "requires": "a recorded receipt whose response carries done and finish, plus ttfb_ms for first-byte timing",
                "evidence": ["completed", "ttfb_ms"],
                "read_by": "measurements[].cases.<task>.reliability",
            },
            "session": {
                "review_when": "routing disagrees with the rule across turns of a session",
                "source": "decision.retention and session routing settings",
                "status": "probe_only",
                "requires": "an identified session and observed handoff across turns",
            },
        },
        "fixed_controls": [
            "provider_capabilities",
            "context_window_size",
            "max_output_tokens",
            "caller_generation_parameters",
            "DSH",
            "grader",
        ],
    }


def _validation(doc, recipe, inventory):
    reason = requires_router(recipe, doc)
    output = []
    for info, lane in zip(inventory["decisions"], recipe["decisions"], strict=True):
        name = info["name"]
        local = [
            key
            for key in ("decision_priorities", "choice_labels", "rule_branches")
            if any(
                t.get("decision") == name and t.get("editable") for t in inventory[key]
            )
        ]
        lane_reason = reason or (None if _static(lane) else "native_selection")
        output.append(
            {
                "decision": name,
                "edits": local,
                "status": (
                    ("native_required" if lane_reason else "replayable")
                    if local
                    else "frozen"
                ),
                "reason": lane_reason if local else "no_supported_local_edit",
                "coverage": "unmeasured",
                "preserved_fields": sorted(
                    set(lane) - {"rules", "priority", "name", "description"}
                ),
            }
        )
    return {
        "replay": "native" if reason else "static",
        "reason": reason,
        "decisions": output,
    }


def build_space(
    doc, *, public_model, strong, fast, semantic_scores=None, rendered=None
):
    """Enumerate the active configuration, recorded handoffs and observed cutoffs.

    `semantic_scores` maps each SystemOne signal to the scores observed in a
    signal-evidence packet. It only decides which direct-predicate cutoff
    classes are declared; it never changes the recipe. ``rendered`` optionally
    receives the exact candidate YAML for casebook references that the current
    planner can materialize but not classify as a count handoff.
    """
    recipe = require_isolated(doc, public_model)
    cards = _model_cards(doc, strong, fast)
    args = {"public_model": public_model, "strong": strong, "fast": fast}
    candidates = [extract_candidate(doc, **args)]
    historical = []
    references = (
        (case["id"], ref)
        for case in load_cases()
        for ref in case.get("routing_references", [])
    )
    for case_id, ref in references:
        pair_match = all(
            (card.get("provider_model_id") or card["name"]).casefold()
            in {s.casefold() for s in ref[role + "_ids"]}
            for role, card in cards.items()
        )
        blocker = _render_blocker(recipe, cards)
        if not pair_match:
            blocker = "model identity not matched; use as a transfer lead"
        elif ref["feature"] != "tool_results":
            blocker = "feature requires a dedicated materializer and gateway probe"
        elif ref["required_overrides"]:
            blocker = "requires additional protection: " + ", ".join(
                ref["required_overrides"]
            )
        historical.append(
            {
                **ref,
                "case": case_id,
                "model_pair_match": pair_match,
                "renderable": blocker is None,
                "reason": blocker,
            }
        )
        if blocker is None:
            child = render_handoff(doc, **args, threshold=ref["lower"])
            candidate = extract_candidate(child, **args)
            candidate.update(id=ref["id"], source=case_id)
            # Carry the rendered bytes so a non-count shape still has a
            # materialized candidate for a paired gateway probe.
            if rendered is not None:
                rendered[ref["id"]] = yaml.safe_dump(
                    child, sort_keys=False, allow_unicode=True
                )
            candidates.append(candidate)
    inventory = _inventory(
        doc, recipe, cards, public_model, semantic_scores=semantic_scores
    )
    inventory["entrypoint_aliases"] = next(
        list(e["model_names"])
        for e in doc["entrypoints"]
        if public_model in e["model_names"]
    )
    inventory["validation"] = _validation(doc, recipe, inventory)
    gate = gate_config(doc)
    inventory["validation"]["fresh_gate"] = (
        "requires_fresh_observations"
        if gate.get("calibration_id") and gate.get("score_threshold") is not None
        else "frozen_missing_calibration"
    )
    return {
        "supported": inventory["supported"],
        "unsupported_reasons": inventory["unsupported_reasons"],
        "inventory": inventory,
        "candidates": candidates,
        "historical_references": historical,
    }


def _window_change(recipe, lane, edit, strong, fast):
    before, after = edit["before_upper"], edit["after_upper"]
    interval = {
        "feature": "tool_results",
        "lower": min(before, after) + 1,
        "upper": max(before, after),
    }
    result = _descriptor(
        "requires_probe",
        "window narrowing may alter quality or transfer work to another branch",
    )
    result.update(
        affected_interval=interval,
        change_direction="narrow" if after < before else "expand",
        predicate_scope="changed_window_only",
    )
    if after < before:
        return result
    # More AND conditions or a higher-priority branch may leave the same
    # backend active across the entire interval. Do not score those calls as
    # an observable fast-lane opportunity.
    actual = _count_predicate(recipe, lane)
    if (
        strategy(recipe) != "priority"
        or len(lane["rules"]["conditions"]) != 2  # noqa: PLR2004
        or actual
        != {"feature": "tool_results", "lower": edit["lower"], "upper": before}
    ):
        result["reason"] = (
            "evaluate the other rule conditions or strategy on the public route"
        )
        return result
    if (
        lane.get("algorithm", {"type": "static"}) != {"type": "static"}
        or _refs(lane) not in ([fast], [fast, strong])
        or lane.get("action")
    ):
        result["reason"] = (
            "the edited window does not statically prefer the nominated fast backend"
        )
        return result
    priority = lane.get("priority", 0)
    if any(
        other is not lane and other.get("priority", 0) >= priority
        for other in recipe["decisions"]
    ):
        result["reason"] = (
            "test whether a competing decision takes precedence over the enlarged window"
        )
        return result
    result.update(
        kind="count_handoff",
        predicate=interval,
        reason="newly included count interval; actual backend eligibility and delivery require a probe",
    )
    return result


def native_edits(doc, raw_space, *, base_sha, public_model, strong, fast):
    """Enumerate the declared action domain using the same editors as propose --space."""
    space = space_mapping(raw_space)
    check(
        space.get("base_config_sha256") == base_sha
        and space.get("public_model") == public_model,
        "edit space does not bind this parent configuration and public model",
    )
    recipe = require_isolated(doc, public_model)
    check(space.get("recipe") == recipe["name"], "edit space addresses another recipe")
    source = digest(raw_space)
    args = {"public_model": public_model, "config_sha256": base_sha}
    candidates = []
    decision = None
    from recipe_lab.actions import maintained  # noqa: PLC0415

    if space.get("action") in maintained.ACTIONS:
        changed, edit = maintained.apply(doc, space, space["after"], **args)
        candidate = _descriptor(
            "requires_probe", "verify the edited policy with native session replay"
        )
        candidate["predicate_scope"] = "native_delivery"
        candidates.append((space["after"], changed, edit, candidate))
    elif space.get("action") == "tool_result_window_upper":
        decision = named(recipe["decisions"], space.get("decision"), "decision")
        space = load_space(raw_space)
        _, before = window_bounds(doc, space)
        for upper in space["allowed_upper"]:
            if upper == before:
                continue
            changed, edit = apply_window(doc, space, upper=upper, **args)
            candidate = _window_change(recipe, decision, edit, strong, fast)
            candidates.append((upper, changed, edit, candidate))
    elif space.get("action") == "first_tool_model":
        decision = named(recipe["decisions"], space.get("decision"), "decision")
        # This planner compares two declared roles. Refuse a third backend
        # rather than mislabelling it as a fast/strong change in the report.
        allowed = space.get("allowed_models")
        check(
            isinstance(allowed, list)
            and len(allowed) == 2  # noqa: PLR2004
            and set(allowed) == {strong, fast},
            "the first-tool edit must declare the two planning models",
        )
        for backend in allowed:
            if _refs(decision) == [backend]:
                continue
            changed, edit = first_tool_edit(doc, raw_space, model=backend, **args)
            candidate = _descriptor(
                "requires_probe",
                "verify offered tools, enabled tool choice and zero "
                "visible assistant messages, then check the actual destination",
            )
            candidate["predicate_scope"] = "first_tool_guard"
            candidates.append((backend, changed, edit, candidate))
    elif space.get("action") == "decision_priority":
        decision = named(recipe["decisions"], space.get("decision"), "decision")
        for priority in space.get("allowed_priorities") or []:
            if priority == decision.get("priority"):
                continue
            changed, edit = apply_priority(doc, raw_space, priority=priority, **args)
            candidate = _descriptor(
                "requires_probe",
                "a rank crossing can change which matching decision wins; "
                "compare both decisions on the gateway",
            )
            candidate["predicate_scope"] = "decision_priority"
            candidates.append((priority, changed, edit, candidate))
    elif space.get("action") == "choice_label":
        decision = named(recipe["decisions"], space.get("decision"), "decision")
        for label in space.get("allowed_labels") or []:
            if label == space.get("before_label"):
                continue
            changed, edit = apply_choice(doc, raw_space, label=label, **args)
            candidate = _descriptor(
                "requires_probe",
                "the new label reallocates one semantic class; replay "
                "signal values or probe the gateway for exposure",
            )
            candidate["predicate_scope"] = "choice_label"
            candidates.append((label, changed, edit, candidate))
    elif space.get("action") == "projection_boundary":
        for value in space.get("allowed_values") or []:
            if value == space.get("before"):
                continue
            changed, edit = apply_projection(doc, raw_space, value=value, **args)
            candidate = _descriptor(
                "requires_probe",
                "the moved boundary reallocates every crossing score; "
                "replay projection scores or probe the gateway",
            )
            candidate["predicate_scope"] = "projection_boundary"
            candidates.append((value, changed, edit, candidate))
    elif space.get("action") == "semantic_cutoff":
        for cutoff in space.get("allowed_cutoffs") or []:
            if cutoff == space.get("before"):
                continue
            changed, edit = semantic_space.apply_semantic(
                doc, raw_space, cutoff=cutoff, **args
            )
            candidate = _descriptor(
                "requires_probe",
                "the moved confidence cutoff changes which requests match this "
                "decision; replay SystemOne values or probe the gateway",
                predicate={
                    "feature": "semantic_depth",
                    "shape": "direct_predicate",
                    "signal": space.get("signal"),
                    "before": space.get("before"),
                    "after": cutoff,
                },
            )
            candidate["predicate_scope"] = "semantic_cutoff"
            candidates.append((cutoff, changed, edit, candidate))
    elif space.get("action") == "toggle_conversation_condition":
        space = condition_action.load_space(raw_space)
        decision = named(recipe["decisions"], space.get("decision"), "decision")
        current = condition_action.condition_state(recipe, space)
        for state in space["allowed_states"]:
            if state == current:
                continue
            changed, edit = condition_action.apply_condition(
                doc, raw_space, present=state, **args
            )
            candidate = _descriptor(
                "requires_probe",
                "the guard changes which requests match this decision; "
                "replay signal values or probe the gateway",
                predicate={
                    "feature": "conversation_condition",
                    "decision": decision["name"],
                    "signal": space["condition"]["signal"],
                    "present": state,
                },
            )
            candidate["predicate_scope"] = "conversation_condition"
            candidates.append((state, changed, edit, candidate))
    elif space.get("action") == generation.ACTION:
        for proposal in generation.proposals(
            doc, public_model, base_sha, search=space.get("generation_search")
        ):
            if proposal["space"] == space:
                value = proposal["value"]
                changed, edit = generation.apply(doc, space, value, **args)
                candidate = _descriptor(
                    "requires_probe",
                    "verify effective limits on measured development deliveries",
                )
                candidate["predicate_scope"] = generation.ACTION
                candidates.append((value, changed, edit, candidate))
        check(candidates, "invalid or stale parent-bound generation edit")
    elif space.get("action") == "joint_edit":
        from recipe_lab.actions import native_action  # noqa: PLC0415

        changed, edit = native_action.apply(doc, raw_space, "apply", **args)
        candidate = _descriptor(
            "requires_probe",
            "verify the interacting edits on the same development requests",
        )
        candidate["predicate_scope"] = "joint_edit"
        candidates.append(("apply", changed, edit, candidate))
    elif space.get("action") == "remove_rule_branch":
        space = rule_branch_action.load_space(raw_space)
        decision = named(recipe["decisions"], space.get("decision"), "decision")
        ref = rule_branch_action.branch_ref(space)
        changed, edit = rule_branch_action.apply_branch(
            doc, raw_space, value=rule_branch_action.branch_key(ref), **args
        )
        candidate = _descriptor(
            "requires_probe",
            "the removed disjunct narrows which requests match this decision; "
            "replay signal values or probe the gateway",
            predicate={
                "feature": "rule_branch",
                "decision": decision["name"],
                "type": ref["type"],
                "name": ref["name"],
                "label": ref["label"],
            },
        )
        candidate["predicate_scope"] = "rule_branch"
        candidates.append(
            (rule_branch_action.branch_key(ref), changed, edit, candidate)
        )
    else:
        raise ValueError("unsupported native edit space")
    result = []
    for value, changed, edit, candidate in candidates:
        candidate.update(
            id=f"edit-{source[:12]}-{value}",
            source="declared_edit_space",
            space_sha256=source,
            edit=edit,
            value=value,
        )
        if decision is not None:
            candidate["target_decision"] = decision["name"]
        result.append((candidate, changed))
    return result
