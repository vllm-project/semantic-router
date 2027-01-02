"""Terminal workload evidence, blinded reviews and matched config comparisons."""

from collections import defaultdict

from .workload_contracts import digest
from .workload_report import _summary
from .workload_views import plan_summary

MIN_HUMAN_REVIEWS = 20
MIN_JUDGE_AGREEMENT = 0.8
TERMINAL = {"completed", "partial", "failed", "cancelled"}


def _load_evidence(db, project, identity):
    row = db.execute(
        """SELECT r.id,r.status,p.payload - 'cases' AS plan
        FROM workload_runs r JOIN workload_plans p ON p.id=r.plan_id
        WHERE r.project_id=%s AND r.id=%s""",
        (project, identity),
    ).fetchone()
    if not row:
        raise KeyError(identity)
    jobs = db.execute(
        """SELECT j.ordinal,j.status,
            p.payload->'cases'->j.ordinal->>'event_id' AS event_id,
            p.payload->'cases'->j.ordinal->'tags' AS tags,
            j.result->>'group' AS cohort_group,
            j.result->'quality' AS quality,
            (j.result->'arms'->'baseline') - ARRAY['final','reasoning','raw_usage','model_usage'] AS baseline,
            (j.result->'arms'->'router') - ARRAY['final','reasoning','raw_usage','model_usage'] AS router
        FROM workload_jobs j JOIN workload_runs r ON r.id=j.run_id
        JOIN workload_plans p ON p.id=r.plan_id WHERE j.run_id=%s ORDER BY j.ordinal""",
        (identity,),
    ).fetchall()
    if row["status"] not in TERMINAL or any(
        j["status"] in ("queued", "running") for j in jobs
    ):
        raise ValueError("Wait for all cases to finish before opening the report")
    rows = [
        {
            "ordinal": job["ordinal"],
            "event_id": job["event_id"],
            "group": job["cohort_group"] or job["event_id"],
            "tags": job["tags"] or {},
            "arms": {role: job[role] for role in ("baseline", "router") if job[role]},
            "quality": job["quality"],
        }
        for job in jobs
    ]
    return row, rows


def review_order(plan_hash, event_id):
    return (
        ("baseline", "router")
        if int(digest([plan_hash, event_id, "human-review"])[:8], 16) % 2 == 0
        else ("router", "baseline")
    )


def _sample(rows, dataset_hash):
    eligible = [
        r for r in rows if (r["quality"] or {}).get("method") == "pairwise_judge"
    ]
    groups = {}
    for row in sorted(
        eligible, key=lambda r: digest([dataset_hash, r["event_id"], "calibration"])
    ):
        groups.setdefault(row["group"], row)
        if len(groups) == MIN_HUMAN_REVIEWS:
            break
    return list(groups.values())


def _agreement(db, run, rows):
    if run["plan"]["scorer"] != "pairwise_judge":
        return None
    existing = db.execute(
        "SELECT ordinal,preference FROM workload_human_reviews WHERE run_id=%s",
        (run["id"],),
    ).fetchall()
    sample = _sample(rows, run["plan"]["dataset_sha256"])
    choices = {r["ordinal"]: r["preference"] for r in existing}
    matches = 0
    for row in sample:
        vote = choices.get(row["ordinal"])
        if vote is None:
            continue
        order = review_order(run["plan"]["sha256"], row["event_id"])
        preference = vote if vote == "tie" else order[0 if vote == "A" else 1]
        matches += preference == row["quality"]["winner"]
    reviewed = sum(row["ordinal"] in choices for row in sample)
    agreement = matches / reviewed if reviewed else None
    return {
        "reviewed": reviewed,
        "sample_size": len(sample),
        "required": MIN_HUMAN_REVIEWS,
        "agreement": agreement,
        "supported": reviewed == MIN_HUMAN_REVIEWS and agreement >= MIN_JUDGE_AGREEMENT,
        "next_ordinal": next(
            (r["ordinal"] for r in sample if r["ordinal"] not in choices), None
        ),
    }


def human_review(store, owner, project, identity, ordinal, preference=None):
    with store.connection() as db:
        store._project(db, project, owner)
        run, rows = _load_evidence(db, project, identity)
        sample = _sample(rows, run["plan"]["dataset_sha256"])
        row = next((r for r in sample if r["ordinal"] == ordinal), None)
        if not row:
            raise KeyError(ordinal)
        if preference is not None:
            if preference not in ("A", "B", "tie"):
                raise ValueError("Choose Answer A, Answer B, or Tie")
            db.execute(
                """INSERT INTO workload_human_reviews(run_id,ordinal,preference)
                VALUES(%s,%s,%s) ON CONFLICT DO NOTHING""",
                (identity, ordinal, preference),
            )
            return {"saved": True}
        evidence = db.execute(
            """SELECT p.payload->'cases'->%s->'request'->'messages' AS messages,
               j.result->'arms'->'baseline'->>'final' AS baseline,
               j.result->'arms'->'router'->>'final' AS router
            FROM workload_jobs j JOIN workload_runs r ON r.id=j.run_id
            JOIN workload_plans p ON p.id=r.plan_id WHERE j.run_id=%s AND j.ordinal=%s""",
            (ordinal, identity, ordinal),
        ).fetchone()
        order = review_order(run["plan"]["sha256"], row["event_id"])
        return {
            "messages": evidence["messages"],
            "answer_a": evidence[order[0]],
            "answer_b": evidence[order[1]],
        }


def _regressions(rows, margin):
    items = []
    for row in rows:
        arms = row["arms"]
        fixed, router = arms.get("baseline"), arms.get("router")
        if not fixed or fixed.get("status") != "completed":
            continue
        quality = row["quality"]
        reasons = []
        if not router or router.get("status") != "completed":
            reasons.append("Router answer failed or was unavailable")
        else:
            if quality and quality["delta"] < -margin:
                reasons.append("Router scored below fixed model")
            if (
                all(arm.get("cost_usd") is not None for arm in (fixed, router))
                and router["cost_usd"] > fixed["cost_usd"]
            ):
                reasons.append("Router cost more")
            if (
                all(arm.get("latency_s") is not None for arm in (fixed, router))
                and router["latency_s"] > fixed["latency_s"]
            ):
                reasons.append("Router was slower")
        if reasons:
            items.append(
                {
                    "event_id": row["event_id"],
                    "reasons": reasons,
                    "offset": row["ordinal"] // 10 * 10,
                }
            )
    return items


def overview(store, owner, project, identity):
    with store.connection() as db:
        store._project(db, project, owner)
        run, rows = _load_evidence(db, project, identity)
        reviews = _agreement(db, run, rows)
        spend = db.execute(
            """SELECT coalesce(sum(a.cost_usd),0) AS known_cost_usd,
               count(*) FILTER(WHERE a.cost_usd IS NULL) AS unknown_calls,
               coalesce(sum(a.cost_usd) FILTER(WHERE a.role='judge'),0) AS judge_cost_usd
            FROM workload_attempts a JOIN workload_jobs j ON j.id=a.job_id WHERE j.run_id=%s""",
            (identity,),
        ).fetchone()
    plan = run["plan"]
    criteria = plan["thresholds"]
    summary = _summary(rows)
    tags = defaultdict(list)
    for row in rows:
        for key, value in row["tags"].items():
            tags[f"{key}={value}"].append(row)
    critical = set(plan.get("critical_slices", []))
    selected = sorted(
        tags.keys() | critical,
        key=lambda label: (label not in critical, -len(tags.get(label, [])), label),
    )[:50]
    slices = []
    for label in selected:
        stats = _summary(tags.get(label, []))
        lo_hi = stats["quality"]["delta_ci95"]
        slices.append(
            {
                "label": label,
                "critical": label in critical,
                "summary": stats,
                "quality_regression": bool(
                    lo_hi and lo_hi[1] < -criteria["quality_margin"]
                ),
            }
        )

    def quality_gate(stats):
        quality = stats["quality"]
        bounds = quality["delta_ci95"]
        if (
            not bounds
            or quality["scored_pairs"] < criteria["min_cases"]
            or quality["unscored_pairs"]
        ):
            return None
        if bounds[0] >= -criteria["quality_margin"]:
            return True
        return False if bounds[1] < -criteria["quality_margin"] else None

    savings = summary["savings_fraction"]
    latency = summary["router"]["p95_s"]
    gates = {
        "quality": quality_gate(summary),
        "cost": None if savings is None else savings >= criteria["min_savings"],
        "latency": None if latency is None else latency <= criteria["max_p95_s"],
        "critical_slices": [
            {"label": item["label"], "met": quality_gate(item["summary"])}
            for item in slices
            if item["critical"]
        ],
    }
    limitations = []
    if plan["split"] != "holdout":
        limitations.append("The run uses exploratory or development data.")
    if run["status"] != "completed":
        limitations.append("The run ended with incomplete results.")
    if plan["scorer"] == "diagnostic":
        limitations.append("Diagnostics provide no answer quality score.")
    if reviews and not reviews["supported"]:
        limitations.append(
            "The judge has not met the blinded review agreement requirement for this run."
        )
    if spend["unknown_calls"]:
        limitations.append("Some evaluation calls have unknown cost.")
    checks = [gates[key] for key in ("quality", "cost", "latency")]
    checks.extend(item["met"] for item in gates["critical_slices"])
    verdict = (
        "insufficient_evidence"
        if limitations
        else (
            "fail"
            if False in checks
            else "insufficient_evidence" if None in checks else "pass"
        )
    )
    return {
        "run_id": identity,
        "plan": plan_summary(plan),
        "summary": summary,
        "criteria": criteria,
        "gates": gates,
        "slices": slices,
        "additional_slices": max(0, len(tags.keys() | critical) - len(slices)),
        "regressions": _regressions(rows, criteria["quality_margin"]),
        "verdict": verdict,
        "limitations": limitations,
        "human_review": reviews,
        "spend": spend,
        "method": "95% cluster bootstrap interval across scored pairs. Latency uses successful requests. Cost per request requires full coverage.",
    }


def iterations(store, owner, project, previous_id, current_id):
    if previous_id == current_id:
        raise ValueError("Choose two different runs")
    with store.connection() as db:
        store._project(db, project, owner)
        previous, old_rows = _load_evidence(db, project, previous_id)
        current, new_rows = _load_evidence(db, project, current_id)
    old_plan, new_plan = previous["plan"], current["plan"]
    if (
        any(
            old_plan.get(k) != new_plan.get(k)
            for k in (
                "dataset_id",
                "dataset_sha256",
                "split",
                "scorer",
                "grader_version",
                "references",
                "limits",
            )
        )
        or old_plan["targets"]["baseline"] != new_plan["targets"]["baseline"]
        or (old_plan["targets"].get("judge") != new_plan["targets"].get("judge"))
        or [r["event_id"] for r in old_rows] != [r["event_id"] for r in new_rows]
    ):
        raise ValueError(
            "Use the same dataset version, split, scorer, fixed model, and run limits"
        )
    old_target, new_target = (p["targets"]["router"] for p in (old_plan, new_plan))
    if old_target.get("request_params", {}) != new_target.get("request_params", {}):
        raise ValueError("Use the same Router generation settings for both runs")
    old_prices, new_prices = (t.get("prices", {}) for t in (old_target, new_target))
    price_changed = any(
        old_prices[k] != new_prices[k] for k in old_prices.keys() & new_prices.keys()
    )
    quality_shifts = []
    regressions = []
    router_match_losses = []
    for old, new in zip(old_rows, new_rows, strict=True):
        before, after = old["quality"], new["quality"]
        if before and after:
            if (
                old_plan["scorer"] == "exact_match"
                and before["router"] == 1
                and after["router"] == 0
            ):
                router_match_losses.append(new["event_id"])
            change = after["delta"] - before["delta"]
            quality_shifts.append({"group": new["group"], "quality": {"delta": change}})
            if change < 0:
                regressions.append(
                    {"event_id": new["event_id"], "quality_delta": change}
                )
    matched_quality = _summary(quality_shifts)["quality"]
    return {
        "previous": {
            "id": previous_id,
            "plan": plan_summary(old_plan),
            "summary": _summary(old_rows),
        },
        "current": {
            "id": current_id,
            "plan": plan_summary(new_plan),
            "summary": _summary(new_rows),
        },
        "matched_scored_pairs": len(quality_shifts),
        "total_pairs": len(new_rows),
        "quality_delta": matched_quality["delta"],
        "quality_delta_ci95": matched_quality["delta_ci95"],
        "price_changed": price_changed,
        "quality_regressions": regressions,
        "router_match_losses": router_match_losses,
        "notes": [
            "The two saved runs use the same workload and fixed model. Cache, serving load and model randomness can affect repeated measurements.",
            *(
                [
                    "The router target prices changed. A cross-run cost delta is unavailable."
                ]
                if price_changed
                else []
            ),
            *(
                [
                    "Judge scores are preference evidence. Check human agreement on each run before using it for adoption."
                ]
                if old_plan["scorer"] == "pairwise_judge"
                else []
            ),
        ],
    }
