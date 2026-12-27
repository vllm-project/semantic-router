"""Export content only on explicit request, outside the measurement and signal packet."""

import json
import tempfile
from collections import Counter
from pathlib import Path

from recipe_lab.actions import generation
from recipe_lab.core import durable, workset
from recipe_lab.core.loop_evidence import check, digest, sha
from recipe_lab.evidence import signal_evidence
from recipe_lab.evidence.decision_summary import pinned_episode_file
from recipe_lab.evidence.schedule import canonical

MAX_USER_AGENT_BYTES = 512


def _body(dispatch, replay, public):
    check(
        not replay.get("request_body_truncated")
        and not dispatch.get("request_body_truncated"),
        "truncated development request",
    )
    body = replay.get("request_body")
    if not body:
        body = dispatch.get("request_body")
        check(
            dispatch.get("body_sha256_sent"), "need an observed request body and digest"
        )
    check(isinstance(body, str) and body, "missing raw development request body")
    if dispatch.get("body_sha256_sent"):
        check(
            digest(body.encode()) == dispatch["body_sha256_sent"],
            "development request body changed",
        )
    request = json.loads(body)
    check(
        isinstance(request, dict)
        and request.get("model") == public
        and isinstance(request.get("messages"), list)
        and request["messages"],
        "expected an intact development chat request",
    )
    return request


def replay_user_agent(value):
    """One bounded client identifier only. Never accept a generic header map."""
    check(
        isinstance(value, str)
        and value.strip()
        and value.isascii()
        and value.isprintable()
        and len(value) <= MAX_USER_AGENT_BYTES,
        "invalid replay User-Agent",
    )
    return value


def _write_task(row, task, stream, sequence, user_agent):
    raw = pinned_episode_file(row, task, "router-replay.jsonl")
    records = [json.loads(line) for line in raw.splitlines()]
    calls = row["cases"][task]["usage"]["calls"]
    canceled = {c["replay_id"] for c in calls if c.get("client_canceled")}
    packet = signal_evidence.normalize(records, client_canceled=canceled)
    check(
        not packet["coverage"]["excluded"] and len(records) == len(calls),
        "incomplete development signal evidence",
    )
    observed = {r["id"]: r for r in records}
    signals = {signal_evidence.request_key(r): r for r in packet["requests"]}
    log = pinned_episode_file(row, task, "requests.jsonl")
    dispatch = [
        r for r in map(json.loads, log.splitlines()) if r["event"] == "dispatch"
    ]
    for event, call in zip(dispatch, calls, strict=True):
        key = call["replay_id"]
        check(event["request_id"] == call["request_id"], "mismatched request identity")
        session_hash = signals[key].get("session_sha256")
        check(session_hash, "missing development session identity")
        session = digest(canonical([task, session_hash]).encode())
        conversation = observed[key].get("conversation_id")
        check(
            conversation is None or isinstance(conversation, str),
            "invalid conversation identity",
        )
        sequence[session] += 1
        prefix = {
            "split": "dev",
            "request_id": key,
            "session": session,
            "sequence": sequence[session],
            "protocol": event.get("protocol", "openai"),
            "request": _body(event, observed[key], row["public_model"]),
        }
        signals[key].setdefault("generation", {})["caller"] = generation.caller_limits(
            prefix["request"]
        )
        # Preserve interleaved conversations in session order. An absent
        # header lets the Router derive the conversation from its start.
        prefix["conversation"] = (
            digest(canonical([task, digest(conversation.encode())]).encode())
            if conversation
            else None
        )
        observed_agent = event.get("user_agent")
        if observed_agent is not None:
            check(
                user_agent is None or observed_agent == user_agent,
                "User-Agent override contradicts dispatch evidence",
            )
        agent = observed_agent if observed_agent is not None else user_agent
        if agent is not None:
            prefix["user_agent"] = replay_user_agent(agent)
            prefix["user_agent_source"] = (
                "dispatch" if observed_agent is not None else "declared"
            )
        stream.write(canonical(prefix) + "\n")
    return packet["requests"]


def client_path(workspace, prefixes_sha256):
    return Path(workspace) / "replay-clients" / sha(prefixes_sha256)


@workset.operation("export")
def export(row, destination, *, user_agent=None, workspace=None):
    """Publish a private, complete pair or nothing. Caller verifies the ledger release."""
    check(
        row["split"] == "dev" and row.get("format") == "routed",
        "expected a routed development measurement",
    )
    path = Path(destination)
    check(not path.exists(), "use a fresh replay output directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    sequence = Counter()
    rows = []
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        out = Path(work) / "export"
        out.mkdir(mode=0o700)
        with (out / "prefixes.jsonl").open(
            "x", encoding="utf-8", newline="\n"
        ) as stream:
            for task in sorted(row["cases"]):
                rows.extend(_write_task(row, task, stream, sequence, user_agent))
        ids = {r["request_id"] for r in rows}
        check(len(ids) == len(rows), "duplicate development request")
        rows.sort(key=lambda r: r["request_id"])
        packet = {
            "schema": signal_evidence.SCHEMA,
            "router_config_sha256": row["config_sha256"],
            "split": "dev",
            "requests": rows,
            "prefixes_sha256": digest((out / "prefixes.jsonl").read_bytes()),
            "coverage": {"records": len(rows), "included": len(rows), "excluded": {}},
        }
        signal_evidence.write(packet, out / "signals.json")
        durable.sync_files([out / "prefixes.jsonl", out / "signals.json"])
        # Keep the declared fallback private, even when sharing the signal packet.
        if workspace is not None and user_agent is not None:
            client = client_path(workspace, packet["prefixes_sha256"])
            client.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            durable.publish(
                client, replay_user_agent(user_agent).encode(), replace=True
            )
        out.rename(path)
        durable.sync_directory(path.parent)
    return {
        "measurement": row["record_id"],
        "requests": len(rows),
        "sessions": len(sequence),
        "client_canceled": sum(bool(r.get("client_canceled")) for r in rows),
        "output": str(path),
    }
