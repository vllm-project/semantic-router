"""Iteration comparisons require identical Router generation settings."""

from contextlib import nullcontext

import pytest
from cli.sr_bench import workload_analysis


def test_router_temperature_change_is_not_comparable(monkeypatch):
    class Store:
        def connection(self):
            return nullcontext(object())

        def _project(self, db, project, owner):
            pass

    common = {
        "dataset_id": "data-1",
        "dataset_sha256": "a" * 64,
        "split": "holdout",
        "scorer": "exact_match",
        "grader_version": "workload-grader-v1",
        "references": {},
        "limits": {},
    }
    runs = iter(
        (
            (
                {
                    "plan": {
                        **common,
                        "targets": {
                            "baseline": {},
                            "router": {"request_params": {"temperature": 0}},
                        },
                    }
                },
                [{"event_id": "case-1"}],
            ),
            (
                {
                    "plan": {
                        **common,
                        "targets": {
                            "baseline": {},
                            "router": {"request_params": {"temperature": 1}},
                        },
                    }
                },
                [{"event_id": "case-1"}],
            ),
        )
    )
    monkeypatch.setattr(workload_analysis, "_load_evidence", lambda *args: next(runs))
    with pytest.raises(ValueError, match="Router generation settings"):
        workload_analysis.iterations(Store(), "owner", "project", "old", "new")


@pytest.mark.parametrize(
    ("previous", "current", "lost", "gap_regressions"),
    [
        ([(1, 1), (0, 0)], [(0, 0), (1, 1)], ["case-0"], []),
        ([(0, 1), (1, 1)], [(1, 1), (1, 1)], [], ["case-0"]),
        ([(1, 1), (1, 1)], [(1, 0), (1, 1)], ["case-0"], ["case-0"]),
    ],
)
def test_router_match_losses_are_separate_from_gap_regressions(
    monkeypatch, previous, current, lost, gap_regressions
):
    class Store:
        def connection(self):
            return nullcontext(object())

        def _project(self, db, project, owner):
            pass

    plan = {
        "name": "comparison",
        "dataset_id": "data-1",
        "dataset_sha256": "a" * 64,
        "sha256": "b" * 64,
        "split": "holdout",
        "scorer": "exact_match",
        "grader_version": "workload-grader-v1",
        "references": {},
        "limits": {},
        "thresholds": {},
        "targets": {"baseline": {}, "router": {}},
    }

    def rows(scores, cost):
        return [
            {
                "event_id": f"case-{i}",
                "group": f"case-{i}",
                "tags": {},
                "arms": {
                    "baseline": {"status": "completed", "cost_usd": 0.03},
                    "router": {"status": "completed", "cost_usd": cost},
                },
                "quality": {
                    "baseline": fixed,
                    "router": router,
                    "delta": router - fixed,
                },
            }
            for i, (fixed, router) in enumerate(scores)
        ]

    evidence = iter(
        (({"plan": plan}, rows(previous, 0.02)), ({"plan": plan}, rows(current, 0.01)))
    )
    monkeypatch.setattr(
        workload_analysis, "_load_evidence", lambda *args: next(evidence)
    )
    result = workload_analysis.iterations(Store(), "owner", "project", "old", "new")
    assert result["router_match_losses"] == lost
    assert [row["event_id"] for row in result["quality_regressions"]] == gap_regressions
