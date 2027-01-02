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
