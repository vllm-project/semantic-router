"""Browsing a split dataset must not expose holdout prompts or answers."""

import json
from contextlib import contextmanager

from cli.sr_bench.workload_store import WorkloadStore


def test_default_dataset_get_shows_counts_without_holdout_content(monkeypatch):
    row = {
        "id": "data-example",
        "case_count": 2,
        "curation": {
            "split": "session-or-messages-hash-v1",
            "sources": {"captured_count": 2, "uploaded_count": 0},
            "membership": {"dev-case": "dev", "hidden-case": "holdout"},
            "references": {
                "dev-case": "visible answer",
                "hidden-case": "secret answer",
            },
        },
    }
    cases = [
        {"payload": {"event_id": "dev-case", "request": {"messages": ["dev prompt"]}}},
        {
            "payload": {
                "event_id": "hidden-case",
                "request": {"messages": ["secret prompt"]},
            }
        },
    ]

    class DB:
        def execute(self, query, _params):
            self.query = query
            return self

        def fetchone(self):
            return row

        def fetchall(self):
            return cases

    @contextmanager
    def connection():
        yield DB()

    store = WorkloadStore.__new__(WorkloadStore)
    monkeypatch.setattr(store, "connection", connection)
    monkeypatch.setattr(store, "_project", lambda *_args: None)
    result = store.dataset_preview("owner", "project", row["id"], 0)
    encoded = json.dumps(result)
    assert result["split_counts"] == {"dev": 1, "holdout": 1}
    assert len(result["cases"]) == 1
    assert "dev prompt" in encoded
    assert "secret prompt" not in encoded
    assert "secret answer" not in encoded
    assert "hidden-case" not in encoded
