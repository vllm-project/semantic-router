"""Bounded Dashboard projections for comparison review and results."""


def target_summary(target):
    return {key: target.get(key) for key in ("id", "kind", "model", "config_hash")} | {
        "priced": bool(target.get("prices"))
    }


def plan_summary(plan):
    return {
        key: plan[key]
        for key in (
            "name",
            "dataset_id",
            "dataset_sha256",
            "sha256",
            "scorer",
            "split",
            "limits",
        )
    } | {
        "thresholds": plan.get("thresholds"),
        "critical_slices": plan.get("critical_slices", []),
        "targets": {role: target_summary(t) for role, t in plan["targets"].items()},
    }
