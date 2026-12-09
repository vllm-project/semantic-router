"""Move one direct SystemOne confidence predicate on a static decision.

Direct predicates have no ordered fallback: the same signal is consumed by one
static decision and its observed scores partition the traffic. Candidate
cutoffs are the midpoints between adjacent observed scores, so each class
separates at least one adjacent pair of recorded scores. Exposure replay, not
the enumeration, decides whether that separation changes any route.
"""

import json
from itertools import pairwise
from pathlib import Path

from recipe_lab.actions.semantic_depth import _static, references
from recipe_lab.actions.window_action import space_mapping
from recipe_lab.core.loop_evidence import check, is_number, require_isolated, sha
from recipe_lab.evidence.signal_evidence import request_key

SCHEMA = "recipe-lab-semantic-space-v1"
ACTION = "semantic_cutoff"
SIGNAL_PREFIX = "systemone:"


def read_scores(path, *, scope=None):
    """Return signal name -> sorted unique observed scores in [0, 1]."""
    packet = json.loads(Path(path).read_bytes())
    check(
        packet.get("schema") == "recipe-lab-signal-evidence-v1",
        "expected a signal-evidence packet",
    )
    scores = {}
    for row in packet.get("requests") or []:
        if not isinstance(row, dict) or (
            scope is not None and request_key(row) not in scope
        ):
            continue
        values = row.get("signal_values") or {}
        if not isinstance(values, dict):
            continue
        for key, value in values.items():
            if not isinstance(key, str) or not key.startswith(SIGNAL_PREFIX):
                continue
            name = key[len(SIGNAL_PREFIX) :].split(":", 1)[0]
            if is_number(value) and 0 <= value <= 1:
                scores.setdefault(name, set()).add(float(value))
    return {name: sorted(values) for name, values in sorted(scores.items())}


def classes(site, scores):
    """Midpoints between adjacent observed scores, excluding the current cutoff."""
    values = sorted(
        {float(item) for item in scores if is_number(item) and 0 <= item <= 1}
    )
    result = []
    for lower, higher in pairwise(values):
        cutoff = round((lower + higher) / 2, 6)
        if cutoff in (lower, higher) or cutoff == site["before"]:
            continue
        result.append(cutoff)
    return sorted(set(result))


def enrich(sites, scores):
    """Make direct sites editable when the packet observed score boundaries."""
    for site in sites:
        if site.get("shape") != "direct_predicate":
            continue
        values = classes(site, (scores or {}).get(site["signal"]) or [])
        site["classes"] = values
        if values:
            site["editable"] = True
            site["reason"] = None
            site["requires"] = (
                "choose a declared cutoff between observed confidence scores"
            )
        else:
            site["editable"] = False
            site["reason"] = (
                "need at least two observed confidence scores for this signal"
            )
            site["requires"] = (
                "record at least two distinct SystemOne scores for this signal"
            )


def apply_semantic(doc, raw, *, public_model, config_sha256, cutoff):
    space = space_mapping(raw)
    text = ("public_model", "recipe", "signal", "decision")
    check(
        set(space)
        == {
            "schema",
            "action",
            "base_config_sha256",
            *text,
            "before",
            "allowed_cutoffs",
        }
        and space["schema"] == SCHEMA
        and space["action"] == ACTION,
        "expected a semantic-cutoff action declaration",
    )
    check(
        sha(space["base_config_sha256"]) == config_sha256
        and space["public_model"] == public_model,
        "semantic space differs from the parent",
    )
    check(
        all(isinstance(space[key], str) and space[key].strip() for key in text),
        "expected a named semantic target",
    )
    allowed = space.get("allowed_cutoffs")
    check(
        isinstance(allowed, list)
        and allowed
        and all(is_number(value) and 0 <= value <= 1 for value in allowed)
        and len(set(allowed)) == len(allowed),
        "allowed_cutoffs must contain unique normalized scores",
    )
    before = space["before"]
    check(
        is_number(before)
        and 0 <= before <= 1
        and is_number(cutoff)
        and cutoff in allowed
        and cutoff != before,
        "choose another declared cutoff",
    )
    recipe = require_isolated(doc, public_model)
    check(recipe["name"] == space["recipe"], "semantic space points to another recipe")
    signals = [
        item
        for item in (recipe.get("signals") or {}).get("systemone") or []
        if item.get("name") == space["signal"]
    ]
    check(len(signals) == 1, "the semantic target must be one declared signal")
    signal = signals[0]
    check(
        signal.get("predicate") == {"gte": before},
        "the semantic target predicate moved since the space was declared",
    )
    decision = next(
        (
            lane
            for lane in recipe.get("decisions") or []
            if lane.get("name") == space["decision"]
        ),
        None,
    )
    check(decision is not None and _static(decision), "expected a static decision")
    check(
        references(decision.get("rules") or {}, signal["name"]),
        "the decision does not consume the declared signal",
    )
    check(
        sum(
            1
            for lane in recipe.get("decisions") or []
            if references(lane.get("rules") or {}, signal["name"])
        )
        == 1,
        "only one decision may consume a direct semantic signal",
    )
    changed_signal = {**signal, "predicate": {"gte": cutoff}}
    replacement = {
        **recipe,
        "signals": {
            **recipe["signals"],
            "systemone": [
                changed_signal if item is signal else item
                for item in recipe["signals"]["systemone"]
            ],
        },
    }
    return {
        **doc,
        "recipes": [replacement if item is recipe else item for item in doc["recipes"]],
    }, {
        "action": ACTION,
        "signal": space["signal"],
        "decision": space["decision"],
        "before_cutoff": before,
        "after_cutoff": cutoff,
        "request_scope": "requests whose observed confidence crosses the moved cutoff",
    }
