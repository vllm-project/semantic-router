"""Single-field generation caps on explicitly budgeted static decisions."""

from copy import deepcopy

from recipe_lab.core.loop_evidence import check, require_isolated

ACTION = "generation_limit"
CLASS_FIELDS = ("action", "decision", "field", "after")
REASONING = "reasoning_budget_tokens"
TOTAL = "max_tokens_limit"
FIELDS = (REASONING, TOTAL)


def settings(decision):
    """Only one explicit request_params block can authorize these edits."""
    plugins = decision.get("plugins") or []
    if len(plugins) != 1 or not isinstance(plugins[0], dict):
        return None
    plugin = plugins[0]
    cfg = plugin.get("configuration")
    if (
        set(plugin) != {"type", "configuration"}
        or plugin["type"] != "request_params"
        or not isinstance(cfg, dict)
        or set(cfg) - {*FIELDS, "default_max_tokens"}
        or not set(cfg).intersection(FIELDS)
        or any(type(v) is not int or v < 1 for v in cfg.values())
        or (TOTAL in cfg and cfg.get(REASONING, 0) >= cfg[TOTAL])
    ):
        return None
    return cfg


def _neighbors(cfg, field):
    # One neighbor in each direction. Bisect a constrained interval instead
    # of putting a one-token answer allowance at the edge of the domain.
    value = cfg[field]
    lower, upper = value // 2, value * 2
    if field == REASONING and TOTAL in cfg and upper >= cfg[TOTAL]:
        upper = (value + cfg[TOTAL]) // 2
    if field == TOTAL and lower <= cfg.get(REASONING, 0):
        lower = (cfg.get(REASONING, 0) + value + 1) // 2
    for candidate in (lower, upper):
        if 0 < candidate != value and candidate < 2**63:
            yield candidate


def proposals(doc, public, base):
    recipe = require_isolated(doc, public)
    for lane in recipe.get("decisions", []):
        cfg = settings(lane)
        if not cfg or (lane.get("algorithm") or {}).get("type", "static") != "static":
            continue
        for field in FIELDS:
            if field not in cfg:
                continue
            space = {
                "schema": "recipe-lab-generation-space-v1",
                "base_config_sha256": base,
                "public_model": public,
                "recipe": recipe["name"],
                "action": ACTION,
                "decision": lane["name"],
                "field": field,
                "before": cfg[field],
            }
            for value in _neighbors(cfg, field):
                yield {"space": space, "value": value}


def apply(doc, space, value, *, public_model, config_sha256):
    check(
        type(value) is int
        and type(space.get("before")) is int
        and {"space": space, "value": value}
        in proposals(doc, public_model, config_sha256),
        "invalid or stale parent-bound generation edit",
    )
    draft = deepcopy(doc)
    matches = [
        d
        for d in require_isolated(draft, public_model)["decisions"]
        if d["name"] == space["decision"]
    ]
    check(len(matches) == 1, "ambiguous generation decision")
    settings(matches[0])[space["field"]] = value
    return draft, {
        **{k: space[k] for k in ("action", "decision", "field", "before")},
        "after": value,
    }


def exposed(row, proposal):
    """Potentially binding changes only. Never model a change in answer quality."""
    space, value = proposal["space"], proposal["value"]
    if row["decision"] != space["decision"]:
        return False
    observed = row.get("generation") or {}
    if not isinstance(observed, dict):
        return False
    reasoning = space["field"] == REASONING
    actual = observed.get(REASONING if reasoning else "output_limit")
    if type(actual) is not int or not 0 < actual <= space["before"]:
        return False
    if value < space["before"]:
        # A smaller caller/window constraint still wins. If the response
        # finished below the new cap it would not have been cut short.
        used = observed.get("reasoning_tokens" if reasoning else "completion_tokens")
        return actual > value and (
            used is None or (type(used) is int and used >= value)
        )
    total = observed.get("output_limit")
    if reasoning and type(total) is int and total <= actual + 1:
        return False
    hit = observed.get("reasoning_budget_reached" if reasoning else "truncated")
    return actual == space["before"] and hit is True
