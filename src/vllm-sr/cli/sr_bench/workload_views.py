"""Bounded Dashboard projections for comparison review and results."""

from .workload_contracts import MAX_DATASET_CASES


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


def arm_summary(arm):
    return {
        key: arm.get(key)
        for key in (
            "status",
            "final",
            "model",
            "selected_model",
            "decision",
            "latency_s",
            "ttft_s",
            "cost_usd",
            "usage",
            "error",
            "config_hash",
        )
    }


def comparison_page(store, owner, project, identity, offset):
    if not 0 <= offset < MAX_DATASET_CASES:
        raise ValueError("Invalid comparison offset")
    with store.connection() as db:
        store._project(db, project, owner)
        row = db.execute(
            """SELECT r.id,r.status,r.stop_reason,p.payload AS plan
            FROM workload_runs r JOIN workload_plans p ON p.id=r.plan_id
            WHERE r.id=%s AND r.project_id=%s""",
            (identity, project),
        ).fetchone()
        if not row:
            raise KeyError(identity)
        jobs = db.execute(
            """SELECT ordinal,status,result FROM workload_jobs
            WHERE run_id=%s AND ordinal >= %s ORDER BY ordinal LIMIT 10""",
            (identity, offset),
        ).fetchall()
        progress = db.execute(
            """SELECT count(*) AS total, count(*) FILTER
            (WHERE status IN ('completed','failed','cancelled')) AS finished
            FROM workload_jobs WHERE run_id=%s""",
            (identity,),
        ).fetchone()
        spend = db.execute(
            """SELECT coalesce(sum(a.cost_usd),0) AS known_cost_usd,
            count(*) FILTER (WHERE a.cost_usd IS NULL) AS unknown_calls, count(*) AS calls
            FROM workload_attempts a JOIN workload_jobs j ON j.id=a.job_id WHERE j.run_id=%s""",
            (identity,),
        ).fetchone()
    plan = row["plan"]
    cases = []
    for job in jobs:
        case = plan["cases"][job["ordinal"]]
        result = job["result"] or {}
        cases.append(
            {
                "event_id": case["event_id"],
                "messages": case["request"]["messages"],
                "status": job["status"],
                "error": result.get("error"),
                "quality": result.get("quality"),
                "arms": {
                    role: arm_summary(arm)
                    for role, arm in result.get("arms", {}).items()
                },
            }
        )
    return {
        "id": identity,
        "status": row["status"],
        "stop_reason": row["stop_reason"],
        "plan": plan_summary(plan),
        **progress,
        "spend": spend,
        "cases": cases,
        "next_offset": offset + 10 if offset + 10 < progress["total"] else None,
    }
