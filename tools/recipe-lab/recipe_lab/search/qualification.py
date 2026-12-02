"""Validate the PR14 action-space qualification before a search can enroll it."""

from __future__ import annotations

import re

from recipe_lab.core.loop_evidence import check, is_number

SCHEMA = "recipe-lab-action-space-qualification-v1"
HEADROOM_STATUS = {"positive", "zero", "no_headroom", "unknown"}
CAPABILITY_STATUS = {"pass", "fail"}


def meaningful(value):
    return isinstance(value, str) and bool(value.strip())


def validate(record):
    check(
        isinstance(record, dict)
        and set(record)
        == {
            "schema",
            "space_sha256",
            "parent_config_sha256",
            "family",
            "exposure_requests",
            "classes",
            "headroom",
            "capability",
        },
        "invalid action-space qualification fields",
    )
    check(record["schema"] == SCHEMA, "unknown action-space qualification schema")
    check(
        isinstance(record["space_sha256"], str)
        and re.fullmatch("[0-9a-f]{64}", record["space_sha256"]) is not None,
        "qualification needs the pinned space digest",
    )
    check(
        isinstance(record["parent_config_sha256"], str)
        and re.fullmatch("[0-9a-f]{64}", record["parent_config_sha256"]) is not None,
        "qualification needs the pinned parent config digest",
    )
    check(meaningful(record["family"]), "qualification needs a family")
    check(
        type(record["exposure_requests"]) is int and record["exposure_requests"] >= 0,
        "exposure_requests must be a nonnegative whole number",
    )
    check(
        type(record["classes"]) is int and record["classes"] >= 0,
        "classes must be a nonnegative whole number",
    )
    headroom = record["headroom"]
    check(
        isinstance(headroom, dict)
        and set(headroom) == {"status", "outcome_delta", "method", "tasks", "episodes"},
        "invalid headroom evidence",
    )
    check(headroom["status"] in HEADROOM_STATUS, "unknown headroom status")
    if headroom["status"] == "positive":
        check(
            is_number(headroom["outcome_delta"]) and headroom["outcome_delta"] > 0,
            "positive headroom needs a positive outcome delta",
        )
    check(meaningful(headroom["method"]), "headroom needs a measurement method")
    check(
        isinstance(headroom["tasks"], list)
        and all(map(meaningful, headroom["tasks"])),
        "headroom tasks must be strings",
    )
    check(
        type(headroom["episodes"]) is int and headroom["episodes"] >= 0,
        "headroom episodes must be a nonnegative whole number",
    )
    capability = record["capability"]
    check(
        isinstance(capability, dict)
        and set(capability) == {"status", "reasons"}
        and capability["status"] in CAPABILITY_STATUS
        and isinstance(capability["reasons"], list)
        and all(map(meaningful, capability["reasons"])),
        "invalid capability evidence",
    )


def status(record, expected_parent=None):
    """Return whether one space may enter the tree and PUCT, with reasons."""
    validate(record)
    reasons = []
    if expected_parent is not None and record["parent_config_sha256"] != (
        expected_parent
    ):
        reasons.append("parent_changed")
    if record["exposure_requests"] == 0:
        reasons.append("no_exposure")
    if record["classes"] < 2:  # noqa: PLR2004
        reasons.append("fewer_than_two_classes")
    headroom = record["headroom"]["status"]
    if headroom != "positive":
        reasons.append("headroom_" + headroom)
    if record["capability"]["status"] != "pass":
        reasons.append("capability_failed")
    return {"qualified": not reasons, "reasons": reasons}


def partition(records, expected_parent=None):
    """Split qualification records into enrolled and excluded lists."""
    qualified, excluded = [], []
    for record in records:
        result = status(record, expected_parent=expected_parent)
        row = {**record, "reasons": result["reasons"]}
        (qualified if result["qualified"] else excluded).append(row)
    return qualified, excluded
