"""Join successful, same-input development probes to their recorded parent prefix."""

import json
from http import HTTPStatus

from recipe_lab.core.loop_evidence import check, digest, sha
from recipe_lab.evidence.signal_evidence import request_key


def _body(record):
    check(
        record.get("lifecycle_state") == "completed"
        and record.get("response_status") == HTTPStatus.OK
        and not record.get("from_cache")
        and not record.get("request_body_truncated")
        and record.get("selected_model")
        and record.get("decision")
        and type(record.get("duration_ms")) is int
        and record["duration_ms"] >= 0,
        "paired prefix timing requires a successful, complete replay",
    )
    body = record.get("request_body")
    if isinstance(body, str):
        body = json.loads(body)
    check(isinstance(body, dict) and body, "paired prefix timing lacks request body")
    return json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _verify_call(call, record, source_sha, snapshot):
    """Cross-check the replay against the client's config-bound call detail."""
    runtime = source_sha
    if snapshot is not None:
        check(isinstance(snapshot, dict), "expected paired timing deployment snapshot")
        runtime = sha(snapshot.get("active_runtime_hash"))
        check(
            snapshot.get("source_config_hash") == source_sha
            and snapshot.get("generated_runtime_hash") == runtime,
            "paired timing deployment snapshot differs from source or active config",
        )
    check(
        isinstance(call, dict)
        and call.get("status") == "completed"
        and call.get("config_hash") == runtime
        and call.get("selected_model") == record.get("selected_model")
        and call.get("replay_id") == record.get("id")
        and call.get("finish_reason")
        in ("stop", "tool_calls", "function_call", "end_turn", "tool_use")
        and not call.get("error"),
        "paired timing needs a successful config-bound call for this replay",
    )


def attach(packet, records, receipt_bytes):
    """The packet retains digests and timings, never the probe request bodies."""
    receipt = json.loads(receipt_bytes)
    check(
        isinstance(receipt, dict)
        and receipt.get("schema") == "recipe-lab-paired-prefix-timings-v1"
        and receipt.get("split") == "dev"
        and isinstance(receipt.get("pairs"), list)
        and receipt["pairs"],
        "expected paired development prefix timings",
    )
    parent_sha = sha(receipt.get("parent_config_sha256"))
    raw_by_id = {record["request_id"]: record for record in records}
    by_key = {request_key(row): row for row in packet["requests"]}
    check(len(by_key) == len(packet["requests"]), "duplicate parent prefix identity")
    used = {record.get("id") for record in records}
    for pair in receipt["pairs"]:
        check(
            isinstance(pair, dict) and isinstance(pair.get("parent_request_key"), str),
            "paired timing needs a parent request key",
        )
        row = by_key.get(pair["parent_request_key"])
        check(row is not None, "paired timing refers to an unknown parent prefix")
        parent = raw_by_id[row["request_id"]]
        child = pair.get("candidate_replay")
        check(
            parent.get("id")
            and isinstance(child, dict)
            and isinstance(child.get("id"), str)
            and child["id"]
            and child["id"] not in used,
            "paired timing reused or lacks a replay ID",
        )
        used.add(child["id"])
        candidate_sha = sha(pair.get("candidate_config_sha256"))
        check(candidate_sha != parent_sha, "paired timing reused the parent config")
        body = _body(parent)
        check(_body(child) == body, "paired timing request bodies differ")
        _verify_call(
            pair.get("parent_call"), parent, parent_sha, pair.get("parent_snapshot")
        )
        _verify_call(
            pair.get("candidate_call"),
            child,
            candidate_sha,
            pair.get("candidate_snapshot"),
        )
        timings = row.setdefault("paired_prefix_timings", {})
        check(candidate_sha not in timings, "duplicate paired prefix timing")
        timings[candidate_sha] = {
            "parent_config_sha256": parent_sha,
            "request_sha256": digest(body.encode()),
            "model": child["selected_model"],
            "decision": child["decision"],
            "duration_ms": child["duration_ms"],
        }
    packet["paired_prefix_timings_sha256"] = digest(receipt_bytes)
