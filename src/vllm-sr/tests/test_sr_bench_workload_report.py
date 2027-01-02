"""Coverage of declared critical slices in paired workload reports."""

from cli.sr_bench.workload_report import report


def test_missing_critical_slice_prevents_pass_with_other_gates_green():
    cases = [{"event_id": f"case-{i}", "tags": {"region": "us"}} for i in range(2)]
    plan = {
        "version": "sr-workload-plan-v1",
        "sha256": "a" * 64,
        "dataset_id": "data-1",
        "dataset_sha256": "b" * 64,
        "scorer": "exact_match",
        "grader_version": "workload-grader-v1",
        "split": "holdout",
        "limits": {},
        "targets": {},
        "cases": cases,
        "critical_slices": ["region=eu"],
        "thresholds": {
            "min_cases": 2,
            "quality_margin": 0,
            "min_savings": 0.1,
            "max_p95_s": 2,
        },
    }
    jobs = [
        {
            "ordinal": i,
            "status": "completed",
            "attempt": 1,
            "result": {
                "group": f"group-{i}",
                "arms": {
                    "baseline": {
                        "status": "completed",
                        "cost_usd": 1,
                        "latency_s": 0.5,
                    },
                    "router": {
                        "status": "completed",
                        "cost_usd": 0.5,
                        "latency_s": 0.5,
                    },
                },
                "quality": {"baseline": 0.5, "router": 1, "delta": 0.5},
            },
        }
        for i in range(2)
    ]
    result = report(
        {
            "id": "run-1",
            "status": "completed",
            "plan": plan,
            "jobs": jobs,
            "attempts": [],
        }
    )
    assert all(result["gates"][name] for name in ("quality", "cost", "latency"))
    assert result["gates"]["slices"] is None
    assert result["slices"]["region=eu"]["cases"] == 0
    assert result["missing_slices"] == ["region=eu"]
    assert result["limitations"] == ["insufficient_slice_evidence"]
    assert result["verdict"] == "insufficient_evidence"
