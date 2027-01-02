"""Validate a JSONL upload without storing its contents."""

import hashlib
import json
from collections import Counter

from . import workload_contracts as contract

MAX_UPLOAD_BYTES = 1024 * 1024
MAX_UPLOAD_ROWS = 500


def parse_upload(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Choose a nonempty JSONL file")
    raw = text.encode("utf-8")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("JSONL uploads are limited to 1 MiB")
    lines = [(i, line) for i, line in enumerate(text.split("\n"), 1) if line.strip()]
    if len(lines) > MAX_UPLOAD_ROWS:
        raise ValueError("JSONL uploads are limited to 500 records")
    rows, events, seen = [], {}, {}
    for line, value in lines:
        try:
            item = contract.validate_event(json.loads(value))
        except json.JSONDecodeError:
            rows.append(
                {"line": line, "status": "rejected", "reasons": ["Invalid JSON"]}
            )
            continue
        except (
            ValueError,
            TypeError,
            RecursionError,
            OverflowError,
            UnicodeError,
        ) as exc:
            # Do not return parser diagnostics that might contain uploaded values.
            reason = str(exc) if type(exc) is ValueError else "Invalid capture fields"
            rows.append({"line": line, "status": "rejected", "reasons": [reason]})
            continue
        event = item["event"]
        identity = event["event_id"]
        row = {
            "line": line,
            "event_id": identity,
            "model": event["model"],
            "status": "replayable",
            "reasons": item["reasons"],
        }
        if identity in seen:
            if seen[identity] == item["sha256"]:
                row.update(
                    status="duplicate", reasons=["Repeated event ID in this file"]
                )
            else:
                row.update(
                    status="rejected",
                    reasons=["Event ID has conflicting content in this file"],
                )
                for previous in rows:
                    if previous.get("event_id") == identity:
                        previous.update(status="rejected", reasons=row["reasons"])
                events.pop(identity, None)
        elif not item["replayable"]:
            row["status"] = "not_replayable"
        else:
            events[identity] = item
        seen.setdefault(identity, item["sha256"])
        rows.append(row)
    return hashlib.sha256(raw).hexdigest(), rows, events


def review_upload(db, project, text):
    file_sha, rows, events = parse_upload(text)
    if events:
        captured = db.execute(
            "SELECT event_id,sha256 FROM workload_traces WHERE project_id=%s AND event_id=ANY(%s)",
            (project, list(events)),
        ).fetchall()
        existing = {row["event_id"]: row["sha256"] for row in captured}
        for row in rows:
            identity = row.get("event_id")
            if row["status"] != "replayable" or identity not in existing:
                continue
            if events.pop(identity)["sha256"] == existing[identity]:
                row.update(status="duplicate", reasons=["Already in the trace inbox"])
            else:
                row.update(
                    status="rejected",
                    reasons=["Event ID conflicts with a captured trace"],
                )
    counts = Counter(row["status"] for row in rows)
    preview = {
        "file_sha256": file_sha,
        "rows": rows,
        "counts": {
            status: counts[status]
            for status in ("replayable", "duplicate", "rejected", "not_replayable")
        },
    }
    preview["preview_sha256"] = contract.digest(preview)
    return preview, events
