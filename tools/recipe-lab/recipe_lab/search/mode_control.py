"""Diagnose the search mode from the state features (rules first)."""

from __future__ import annotations

SCHEMA = "recipe-lab-mode-v1"

# AutoEP-style mapping of the existing next_probe actions. Kept as data so the
# later optional LLM diagnosis can be compared against the same table.
ACTION_MODES = {
    "reproduce_passing_parent": "MEASURE",
    "repeat_conflicting_comparisons": "MEASURE",
    "verify_guard_repeatability": "MEASURE",
    "collect_depth_observations": "MEASURE",
    "collect_discriminating_prefix": "MEASURE",
    "find_distinct_reproducible_guard": "MEASURE",
    "review_paired_development_result": "MEASURE",
    "inspect_backend_limits": "STOP",
    "inspect_reference_on_gateway": "STOP",
    "diagnose_reference": "STOP",
    "diagnose_gateway_probe": "STOP",
    "complete_gateway_probe": "STOP",
    "probe_real_backends": "STOP",
    "probe_public_route": "EXPLOIT",
    "adapt_reference": "EXPLOIT",
    "compare_gateway_decisions": "EXPLOIT",
    "plan_paired_development": "EXPLOIT",
    "protect_regressed_task": "EXPLOIT",
    "retain_parent": "EXPLOIT",
    "confirm_frozen_candidate": "EXPLOIT",
}


def previous_from_tree(tree, limit=3):
    """Approximate the recent mode history from scored studies.

    The ledger does not persist the old mode, so a non-positive study is read
    as exploration/exploitation without a gain. Unscored studies are excluded
    from the streak: a missing reward is unknown, not a zero-reward round.
    This is only used to feed the conservative brake; it never changes the
    current feature values.
    """
    studies = [
        study
        for family in tree["root"]["families"]
        for item in family["classes"]
        for study in item["trials"]
    ]
    studies.extend(tree["root"]["unmatched_studies"])
    for entry in tree["root"].get("ancestry") or []:
        studies.extend(entry.get("studies") or [])
    counted = sorted(
        (
            study
            for study in studies
            if study["counted"] and type(study.get("reward")) in (int, float)
        ),
        key=lambda item: item["order"],
    )[-limit:]
    return [
        {
            "mode": "EXPLOIT" if study["reward"] > 0 else "EXPLORE",
            "reward": study["reward"],
        }
        for study in counted
    ]


def _value(state, key):
    return (state["features"].get(key) or {}).get("value")


def diagnose(state, previous=()):
    """Return STOP > MEASURE > EXPLORE > EXPLOIT with its basis and brakes."""
    f2, f3, f4, f5, f7 = (
        _value(state, name) for name in ("F2", "F3", "F4", "F5", "F7")
    )
    basis, overrides = [], []
    if f7 is not None and f7 > 0.2:  # noqa: PLR2004
        mode = "STOP"
        basis.append(f"F7={f7} (invalid attempts)")
    elif f4 is not None and f4 > 0.3:  # noqa: PLR2004
        mode = "MEASURE"
        basis.append(f"F4={f4} (deferred studies)")
    elif (
        (
            f3 is not None
            and (
                f3["mean_reward"] <= 0
                or f3["studies_since_positive"] >= 2  # noqa: PLR2004
            )
        )
        or (f5 is not None and f5 > 0.34)  # noqa: PLR2004
        or (f2 is not None and f2 > 0.5)  # noqa: PLR2004
    ):
        mode = "EXPLORE"
        if f3 is not None:
            basis.append(
                "F3="
                f"mean {f3['mean_reward']}, since positive {f3['studies_since_positive']}"
            )
        if f5 is not None:
            basis.append(f"F5={f5} (regressions)")
        if f2 is not None:
            basis.append(f"F2={f2} (untried classes)")
    elif (
        f3 is not None
        and f3["mean_reward"] > 0
        and (f5 is None or f5 <= 0.34)  # noqa: PLR2004
    ):
        mode = "EXPLOIT"
        basis.append(f"F3={f3['mean_reward']} (recent reward)")
    else:
        mode = "EXPLORE"
        basis.append("insufficient evidence for a trend; start with exploration")
    tail = list(previous)[-3:]
    losses = [
        item.get("mode") in ("EXPLORE", "EXPLOIT")
        and type(item.get("reward")) in (int, float)
        and item["reward"] <= 0
        for item in tail
    ]
    if mode != "STOP" and len(tail) == 3 and all(losses):  # noqa: PLR2004
        mode = "STOP"
        overrides.append("three consecutive non-positive rounds")
    elif mode != "STOP" and len(tail) >= 2 and all(losses[-2:]):  # noqa: PLR2004
        mode = "MEASURE"
        overrides.append("two consecutive non-positive exploration/exploitation rounds")
    return {
        "schema": SCHEMA,
        "mode": mode,
        "basis": basis,
        "overrides": overrides,
        "action_modes": ACTION_MODES,
    }
