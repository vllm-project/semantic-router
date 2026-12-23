"""Parent-bound, single-field edits to an isolated decision's request_params."""

import json
from copy import deepcopy
from itertools import islice, zip_longest

from recipe_lab.core.loop_evidence import check, require_isolated

ACTION = "generation_limit"
CLASS_FIELDS = ("action", "decision", "field", "after")
REASONING = "reasoning_budget_tokens"
TOTAL = "max_tokens_limit"
DEFAULT = "default_max_tokens"
FIELDS = (REASONING, TOTAL, DEFAULT)
INHERIT = "inherit"
MAX_CANDIDATES = 32
MAX_VALUES = 8


def _positive(value):
    return type(value) is int and 0 < value < 2**63


def normalize(options):
    """Only an explicit allowlist can introduce or remove a limit."""
    check(
        isinstance(options, dict)
        and set(options)
        <= {"decisions", "max_candidates", "max_uncertain_candidates", *FIELDS}
        and set(options).intersection(FIELDS),
        "expected a generation search with at least one supported field",
    )
    decisions = options.get("decisions")
    check(
        isinstance(decisions, list)
        and decisions
        and all(isinstance(d, str) and d.strip() for d in decisions)
        and len(set(decisions)) == len(decisions),
        "generation.decisions must name distinct decisions",
    )
    for field in FIELDS:
        if field not in options:
            continue
        values = options[field]
        check(
            isinstance(values, list)
            and 0 < len(values) <= MAX_VALUES
            and all(v == INHERIT or _positive(v) for v in values)
            and len(set(values)) == len(values),
            f"generation.{field} needs 1..{MAX_VALUES} distinct positive integers or inherit",
        )
    limit = options.get("max_candidates", 16)
    check(
        type(limit) is int and 1 <= limit <= MAX_CANDIDATES,
        f"generation.max_candidates must be between 1 and {MAX_CANDIDATES}",
    )
    probes = options.get("max_uncertain_candidates", 1)
    check(
        type(probes) is int and 0 <= probes <= limit,
        "generation.max_uncertain_candidates must be between 0 and max_candidates",
    )
    return {**options, "max_candidates": limit}


def _valid(cfg):
    return (
        bool(cfg)
        and not set(cfg).difference(FIELDS)
        and all(_positive(v) for v in cfg.values())
        and (TOTAL not in cfg or cfg.get(REASONING, 0) < cfg[TOTAL])
    )


def settings(decision):
    """Leave mixed plugins, automatic output sizing and unknown fields alone."""
    plugins = decision.get("plugins")
    if not isinstance(plugins, list) or len(plugins) != 1:
        return None
    plugin = plugins[0]
    if not isinstance(plugin, dict) or set(plugin) != {"type", "configuration"}:
        return None
    cfg = plugin["configuration"]
    if plugin["type"] == "request_params" and isinstance(cfg, dict) and _valid(cfg):
        return cfg
    return None


def _neighbors(cfg, field):
    # Keep the original search on explicitly configured caps reproducible.
    value = cfg[field]
    lower, upper = value // 2, value * 2
    if field == REASONING and TOTAL in cfg and upper >= cfg[TOTAL]:
        upper = (value + cfg[TOTAL]) // 2
    if field == TOTAL and lower <= cfg.get(REASONING, 0):
        lower = (cfg.get(REASONING, 0) + value + 1) // 2
    for candidate in (lower, upper):
        if _positive(candidate) and candidate != value:
            yield candidate


def _updated(cfg, field, value):
    result = dict(cfg)
    if value == INHERIT:
        result.pop(field, None)
    else:
        result[field] = value
    return result


def _declared(cfg, field, values):
    """A categorical reset and the closest valid step on either side."""
    before = cfg.get(field)
    if before is not None and INHERIT in values:
        yield INHERIT
    numeric = [
        v
        for v in values
        if v not in (INHERIT, before) and _valid(_updated(cfg, field, v))
    ]
    if before is None:
        yield from numeric
    else:
        lower = [v for v in numeric if v < before]
        upper = [v for v in numeric if v > before]
        if lower:
            yield max(lower)
        if upper:
            yield min(upper)


def _vllm(doc, model):
    matches = [m for m in doc["providers"]["models"] if m["name"] == model]
    if len(matches) != 1:
        return False
    refs = matches[0].get("backend_refs") or []
    return bool(refs) and all(ref.get("provider") == "vllm" for ref in refs)


def _site(recipe, name, cfg, field, public, base, search):
    space = {
        "schema": (
            "recipe-lab-generation-space-v2"
            if search
            else "recipe-lab-generation-space-v1"
        ),
        "base_config_sha256": base,
        "public_model": public,
        "recipe": recipe["name"],
        "action": ACTION,
        "decision": name,
        "field": field,
        "before": cfg.get(field, INHERIT),
    }
    if search:
        space.update(generation_search=search, limits=cfg)
        values = _declared(cfg, field, search[field])
    else:
        values = _neighbors(cfg, field)
    for value in values:
        yield {"space": space, "value": value}


def proposals(doc, public, base, *, search=None):
    recipe = require_isolated(doc, public)
    options = normalize(search) if search is not None else None
    sites = []
    for lane in recipe.get("decisions", []):
        if (lane.get("algorithm") or {}).get("type", "static") != "static":
            continue
        name = lane["name"]
        cfg = settings(lane)
        if options is None:
            for field in (REASONING, TOTAL):
                if cfg and field in cfg:
                    yield from _site(recipe, name, cfg, field, public, base, None)
            continue
        # A trigger edit in a previous stage may have removed a decision.
        if name not in options["decisions"]:
            continue
        refs = lane.get("modelRefs") or []
        check(
            len(refs) == 1
            and set(refs[0]) == {"model"}
            and ("plugins" not in lane or cfg is not None)
            and (lane.get("rules") or {}).get("type") != "agent",
            "generation search needs an editable static decision",
        )
        cfg = cfg or {}
        for field in FIELDS:
            if field not in options:
                continue
            if (
                field == REASONING
                and field not in cfg
                and not _vllm(doc, refs[0]["model"])
            ):
                continue
            sites.append(_site(recipe, name, cfg, field, public, base, options))
    if options:
        # Visit every site once before taking its second alternative.
        stream = (p for group in zip_longest(*sites) for p in group if p is not None)
        yield from islice(stream, options["max_candidates"])


def apply(doc, space, value, *, public_model, config_sha256):
    options = space.get("generation_search")
    target = json.dumps({"space": space, "value": value}, sort_keys=True)
    check(
        any(
            json.dumps(p, sort_keys=True) == target
            for p in proposals(doc, public_model, config_sha256, search=options)
        ),
        "invalid or stale parent-bound generation edit",
    )
    draft = deepcopy(doc)
    matches = [
        d
        for d in require_isolated(draft, public_model)["decisions"]
        if d["name"] == space["decision"]
    ]
    check(len(matches) == 1, "ambiguous generation decision")
    lane = matches[0]
    # Replace the list to detach shared YAML anchors, even for a single edit.
    cfg = _updated(settings(lane) or {}, space["field"], value)
    if cfg:
        lane["plugins"] = [{"type": "request_params", "configuration": cfg}]
    else:
        lane.pop("plugins")
    return draft, {
        **{k: space[k] for k in ("action", "decision", "field", "before")},
        "after": value,
    }


def caller_limits(request):
    """Keep only numeric bounds from a complete OpenAI Chat prefix. Null means omitted."""
    output = [
        request[key]
        for key in ("max_tokens", "max_completion_tokens")
        if request.get(key) is not None
    ]
    reasoning = [
        request[key]
        for key in (REASONING, "thinking_token_budget")
        if request.get(key) is not None
    ]
    if (
        len(output) > 1
        or not all(map(_positive, output))
        or any(type(v) is not int or v < 0 for v in reasoning)
        or request.get("n", 1) != 1
    ):
        return {}
    return {
        "output_limit": next(iter(output), None),
        REASONING: min(reasoning, default=None),
    }


def _output(cfg, caller):
    limit = caller.get("output_limit")
    if limit is None:
        limit = cfg.get(DEFAULT)
    # SR only clamps an explicit or defaulted limit. A cap alone never
    # supplies a missing caller value.
    if limit is not None:
        return min(limit, cfg.get(TOTAL, limit))
    return None


def _bounds(space, value, observed):
    """Return comparable parent and candidate ceilings, or no evidence."""
    field = space["field"]
    before = space["before"]
    if "generation_search" not in space:
        return before, value
    caller = observed.get("caller")
    if not isinstance(caller, dict) or "output_limit" not in caller:
        return None
    cfg = space["limits"]
    if field != REASONING:
        return _output(cfg, caller), _output(_updated(cfg, field, value), caller)
    bounds = []
    if caller.get(REASONING) is not None:
        bounds.append(caller[REASONING])
    for limit in (observed.get("output_limit"), _output(cfg, caller)):
        if _positive(limit):
            bounds.append(limit - 1)

    def ceiling(v):
        return min(bounds, default=None) if v == INHERIT else min([v, *bounds])

    return ceiling(before), ceiling(value)


def exposure(row, proposal):
    """Return None for a tighter bound with incomplete generation evidence."""
    space, value = proposal["space"], proposal["value"]
    observed = row.get("generation") or {}
    if row["decision"] != space["decision"] or not isinstance(observed, dict):
        return False
    reasoning = space["field"] == REASONING
    actual = observed.get(REASONING if reasoning else "output_limit")
    bounds = _bounds(space, value, observed)
    if not bounds or bounds[0] == bounds[1]:
        return False
    before, after = bounds
    used = observed.get("reasoning_tokens" if reasoning else "completion_tokens")
    if actual is not None and (
        not _positive(actual) or (before is not None and actual > before)
    ):
        return False
    if after is not None and (before is None or after < before):
        # An inherited request can have no recorded reasoning or output cap.
        # In that case only observed token consumption can show exposure.
        if actual is not None and actual <= after:
            return False
        if used is None:
            if "generation_search" in space and (
                row.get("client_canceled") is True or "generation_progress" in row
            ):
                return None
            return actual is not None and "generation_search" not in space
        if actual is None and space["before"] != INHERIT:
            return False
        return type(used) is int and used >= after
    total = observed.get("output_limit")
    if not actual or actual != before:
        return False
    if reasoning and _positive(total) and total <= actual + 1:
        return False
    return (
        observed.get("reasoning_budget_reached" if reasoning else "truncated") is True
    )


def exposed(row, proposal):
    """Count potentially binding changes only, never a predicted quality gain."""
    return exposure(row, proposal) is True
