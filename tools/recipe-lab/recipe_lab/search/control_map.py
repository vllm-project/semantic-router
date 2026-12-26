"""Declare each edit family's qualitative control and verify it from evidence.

The map is the single source for a family's ordered flag and for how a class
direction is read. Verification replays the design's `verify_control_map`:
ordered families must show nested signatures along the representative order,
and rows whose direction is read from a target must agree with the direction
observed when the edit is replayed on recorded request evidence.
"""

from __future__ import annotations

import hashlib
from itertools import pairwise
from pathlib import Path

import yaml

from recipe_lab.actions import maintained
from recipe_lab.search.parameter_space import coordinates

SCHEMA = "recipe-lab-control-map-v1"
PATH = Path(__file__).with_name("control_map.yaml")
FAMILIES = (
    "trigger",
    "binding",
    "priority",
    "semantic",
    "choice",
    "projection",
    "condition",
    "branch",
    "generation_limit",
    *maintained.ACTIONS,
    "joint",
)
DIRECTIONS = (
    "window",
    "semantic",
    "fixed:toward_fast",
    "fixed:toward_strong",
    "fixed:ambiguous",
    "target_lane",
    "target_model",
)
CHECKS = ("signature_nesting", "target_binding", "none")


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def load(path=None):
    """Read and validate one control map; return (document, raw sha256)."""
    target = PATH if path is None else Path(path)
    raw = target.read_bytes()
    document = yaml.safe_load(raw)
    _check(isinstance(document, dict), "expected a control map document")
    _check(document.get("schema") == SCHEMA, "unknown control map schema")
    rows = document.get("families")
    _check(isinstance(rows, list) and rows, "control map needs families")
    names = []
    for row in rows:
        _check(
            isinstance(row, dict)
            and row.get("name") in FAMILIES
            and isinstance(row.get("ordered"), bool)
            and row.get("direction") in DIRECTIONS
            and row.get("check") in CHECKS,
            "each control row needs a known name, ordered, direction and check",
        )
        names.append(row["name"])
    _check(len(names) == len(set(names)), "duplicate control family")
    _check(set(names) == set(FAMILIES), "control map must declare every family")
    return document, _digest(raw)


def row(document, family):
    """Return the declared row for one family."""
    for item in document["families"]:
        if item["name"] == family:
            return item
    raise ValueError(f"unknown control family: {family}")


def _key(item):
    value = item.get("representative")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (0, float(value), "")
    return (1, 0.0, "" if value is None else str(value))


def _nested(left, right):
    left, right = set(left), set(right)
    return left <= right or right <= left


def _nesting(classes):
    evidence = [item for item in classes if item.get("signature") is not None]
    if len(evidence) < 2:  # noqa: PLR2004
        return None, "fewer than two classes carry signature evidence"
    groups = {}
    for item in evidence:
        for coord in coordinates(item):
            if coord["parameter_key"]:
                key = (coord["parameter_key"], coord["direction"] or "ambiguous")
                groups.setdefault(key, []).append(
                    {**item, "representative": coord["value"]}
                )
    checked = False
    for (_, direction), group in sorted(groups.items()):
        if len(group) < 2:  # noqa: PLR2004
            continue
        checked = True
        ordered = sorted(group, key=_key)
        for before, after in pairwise(ordered):
            if not _nested(before["signature"], after["signature"]):
                return (
                    False,
                    "class signatures are not nested along the "
                    f"{direction} representative order",
                )
    if not checked:
        return None, "fewer than two classes share one direction"
    return True, None


def _direction_agreement(classes):
    compared = 0
    for item in classes:
        declared = item.get("direction")
        counts = item.get("directions") or {}
        if declared not in ("toward_fast", "toward_strong") or not counts:
            continue
        toward = counts.get(declared, 0)
        away = counts.get(
            "toward_strong" if declared == "toward_fast" else "toward_fast", 0
        )
        if not toward and not away:
            continue
        if toward == away:
            continue
        if toward < away:
            return False, f"observed route direction disagrees for {item['class_id']}"
        compared += 1
    if compared == 0:
        return None, "no replayed direction evidence"
    return True, None


def verify(document, classes):
    """Check each row against the classes derived from one evidence packet."""
    report, disabled = [], []
    for item in document["families"]:
        family = item["name"]
        group = [entry for entry in classes if entry.get("family") == family]
        verified, reason = None, "this family has no signature check yet"
        if item["check"] in ("signature_nesting", "target_binding"):
            nesting, nesting_reason = None, None
            if item["check"] == "signature_nesting":
                nesting, nesting_reason = _nesting(group)
            agreement, agreement_reason = _direction_agreement(group)
            if nesting is False:
                verified, reason = False, nesting_reason
            elif agreement is False:
                verified, reason = False, agreement_reason
            elif nesting is True or (
                agreement is True and item["check"] == "target_binding"
            ):
                verified, reason = True, None
            else:
                verified, reason = None, nesting_reason or agreement_reason
        report.append(
            {
                "family": family,
                "ordered": item["ordered"],
                "direction": item["direction"],
                "check": item["check"],
                "verified": verified,
                "reason": reason,
                "classes": len(group),
            }
        )
        if verified is False:
            disabled.append(family)
    return {
        "schema": SCHEMA,
        "families": report,
        "disabled": disabled,
    }
