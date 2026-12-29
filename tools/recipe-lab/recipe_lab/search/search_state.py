"""Quantify the search posture from one derived tree."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from recipe_lab.search import search_tree

SCHEMA = "recipe-lab-search-state-v1"
WINDOW = 6
# Design F4 counts measurement failures, not every deferred study.
MEASUREMENT_DEFERRALS = (
    "opposite paired quality outcomes",
    "the fresh guard baseline did not reproduce",
)


def defer_ratio(recent):
    """Share of recent studies deferred for a measurement reason."""
    if not recent:
        return _feature(
            None, "high -> measure", [], "no completed studies in the window"
        )
    hits = [
        study
        for study in recent
        if study["decision"] == "defer"
        and ((study["reflection"].get("outcome") or {}).get("reason") or "").startswith(
            MEASUREMENT_DEFERRALS
        )
    ]
    return _feature(
        round(len(hits) / len(recent), 6),
        "high -> measure",
        [study["study"] for study in hits],
    )


def _sha(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _classes(tree):
    return [item for family in tree["root"]["families"] for item in family["classes"]]


def _studies(tree):
    rows = search_tree.local_studies(tree)
    return sorted(
        rows, key=lambda item: (item["order"], item.get("completed_at_ns", 0))
    )


def _feature(value, direction, basis, null_reason=None):
    return {
        "value": value,
        "direction": direction,
        "basis": sorted(set(basis)),
        "null_reason": null_reason if value is None else None,
    }


def _f1(tree, headroom):
    if headroom is None:
        return _feature(None, "high -> continue", [], "no headroom report supplied")
    report = json.loads(Path(headroom).read_bytes())
    l0 = report.get("l0") or {}
    mde = report.get("mde") or {}
    independent = mde.get("independent_tasks")
    if not isinstance(independent, int) or isinstance(independent, bool):
        return _feature(
            None,
            "high -> continue",
            [],
            "headroom report lacks mde.independent_tasks",
        )
    if independent < 8:  # noqa: PLR2004
        return _feature(
            None,
            "high -> continue",
            [],
            f"headroom MDE has {independent} independent tasks; at least 8 are required",
        )
    oracle = (l0.get("versus_best_fixed") or {}).get("joint_seconds_saved")
    estimate = mde.get("estimate_seconds")
    if not isinstance(oracle, (int, float)) or not isinstance(estimate, (int, float)):
        return _feature(
            None,
            "high -> continue",
            [],
            "headroom report lacks oracle seconds or an MDE estimate",
        )
    if estimate <= 0:
        return _feature(None, "high -> continue", [], "MDE estimate is not positive")
    realized = sum(
        max(
            0.0,
            (
                (study["reflection"].get("observed_change") or {}).get("seconds_saved")
                or 0.0
            ),
        )
        for study in _studies(tree)
    )
    remaining = max(0.0, float(oracle) - realized)
    return _feature(
        round(remaining / float(estimate), 6),
        "high -> continue",
        [
            "activity_start",
            "headroom.l0",
            "headroom.mde",
            f"headroom.mde.independent_tasks={independent}",
            *[study["study"] for study in _studies(tree)],
        ],
    )


def build(tree, *, window=WINDOW, headroom=None, respect_exclusions=True):
    """Compute F1-F7 from the tree; every missing input stays null, never zero."""
    rows = _studies(tree)
    scored = [
        study for study in rows if study["counted"] and study["reward"] is not None
    ]
    recent = rows[-window:]
    recent_scored = scored[-window:]
    classes = _classes(tree)

    exposed = [
        item
        for item in classes
        if item.get("consumed") is not False and (item.get("changed_requests") or 0) > 0
    ]
    if exposed:
        untried = [
            item
            for item in exposed
            if item["n"] == 0
            and (
                not respect_exclusions
                or item.get("stage_exclusion") != "previously_measured_behavior"
            )
        ]
        f2 = _feature(
            round(len(untried) / len(exposed), 6),
            "high -> explore",
            [item["class_id"] for item in exposed],
        )
    else:
        f2 = _feature(
            None,
            "high -> explore",
            [],
            "no class has non-zero signal-evidence exposure",
        )

    if len(recent_scored) < 2:  # noqa: PLR2004
        f3 = _feature(
            None,
            "high -> exploit",
            [study["study"] for study in recent_scored],
            "fewer than two scored studies in the window",
        )
    else:
        rewards = [study["reward"] for study in recent_scored]
        gap = len(recent_scored)
        for index, reward in enumerate(reversed(rewards)):
            if reward > 0:
                gap = index
                break
        f3 = _feature(
            {
                "mean_reward": round(sum(rewards) / len(rewards), 6),
                "studies_since_positive": gap,
            },
            "high -> exploit",
            [study["study"] for study in recent_scored],
        )

    def ratio(status, label):
        if not recent:
            return _feature(None, label, [], "no completed studies in the window")
        hits = [study for study in recent if study["decision"] == status]
        return _feature(
            round(len(hits) / len(recent), 6),
            label,
            [study["study"] for study in hits],
        )

    f4 = defer_ratio(recent)
    f5 = ratio("drop", "high -> explore")
    episodes = sum(
        ((study["reflection"].get("observed_change") or {}).get("spent_episodes") or 0)
        for study in recent
    )
    invalid = sum(
        (
            (study["reflection"].get("observed_change") or {}).get("invalid_attempts")
            or 0
        )
        for study in recent
    )
    f7 = (
        _feature(
            round(invalid / episodes, 6),
            "high -> stop and repair the environment",
            [study["study"] for study in recent],
        )
        if episodes
        else _feature(
            None, "high -> stop and repair the environment", [], "no spent episodes"
        )
    )
    return {
        "schema": SCHEMA,
        "parent": tree["root"]["record_id"],
        "window": window,
        "studies": len(rows),
        "tree_sha256": _sha(tree),
        "edit_spaces": tree.get("evidence", {}).get("edit_spaces"),
        "features": {
            "F1": _f1(tree, headroom),
            "F2": f2,
            "F3": f3,
            "F4": f4,
            "F5": f5,
            "F6": _feature(
                None,
                "high -> add development tasks",
                [],
                "exposure concentration is a pre-activity check, "
                "not derivable from the tree bundle",
            ),
            "F7": f7,
        },
    }
