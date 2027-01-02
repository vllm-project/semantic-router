"""The ingest service must not replay requests with omitted options."""

from datetime import datetime, timezone

import pytest
from cli.sr_bench.workload_contracts import validate_event


def event(unsupported):
    return {
        "schema_version": "sr-workload-v1",
        "event_id": "event-1",
        "trace_id": "trace-1",
        "span_id": "span-1",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": "example",
        "capture_content": True,
        "status": "completed",
        "request": {"messages": [{"role": "user", "content": "Hi"}]},
        "request_has_unsupported_options": unsupported,
    }


def test_omitted_generation_option_is_not_replayable():
    assert validate_event(event(False))["replayable"]
    result = validate_event(event(True))
    assert not result["replayable"]
    assert "unsupported_request_options" in result["reasons"]


def test_omitted_option_flag_must_be_boolean():
    with pytest.raises(ValueError, match="must be a boolean"):
        validate_event(event("false"))
