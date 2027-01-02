"""Versioned application capture contract, shared by ingestion and JSONL imports."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime

VERSION = "sr-workload-v1"
MAX_BATCH = 100
MAX_EVENT_BYTES = 256 * 1024
MAX_DATASET_CASES = 2000
MAX_NAME_LENGTH = 120
MAX_EVENT_DEPTH = 24
MAX_MODEL_LENGTH = 256
MAX_TAGS = 20
MAX_TAG_KEY_LENGTH = 64
MAX_TAG_VALUE_LENGTH = 256
IDENTITY = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}$")
EVENT_FIELDS = {
    "schema_version",
    "event_id",
    "trace_id",
    "span_id",
    "timestamp",
    "model",
    "request",
    "response",
    "usage",
    "duration_ms",
    "ttft_ms",
    "status",
    "session_id",
    "tags",
    "capture_content",
    "error_type",
    "request_has_unsupported_options",
}
REQUEST_FIELDS = {
    "messages",
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "seed",
    "stop",
    "response_format",
    "tools",
    "tool_choice",
}
SECRET_KEYS = {
    "authorization",
    "api_key",
    "apikey",
    "access_token",
    "password",
    "secret",
}


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def identifier(value, label="identifier"):
    if not isinstance(value, str) or not IDENTITY.fullmatch(value):
        raise ValueError(
            f"{label} must contain 1-128 letters, numbers, '.', '_', ':' or '-'"
        )
    return value


def name(value):
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_NAME_LENGTH:
        raise ValueError("name must be 1-120 characters")
    return value.strip()


def _no_secrets(value, depth=0):
    if depth > MAX_EVENT_DEPTH:
        raise ValueError("event exceeds maximum nesting depth")
    if isinstance(value, str) and "\x00" in value:
        raise ValueError("Capture content cannot contain null characters")
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str) and "\x00" in key:
                raise ValueError("Capture field names cannot contain null characters")
            if not isinstance(key, str) or key.lower().replace("-", "_") in SECRET_KEYS:
                raise ValueError("credential fields are not accepted in capture events")
            _no_secrets(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            _no_secrets(item, depth + 1)


def validate_event(value):
    if not isinstance(value, dict) or set(value) - EVENT_FIELDS:
        raise ValueError("unsupported capture event fields")
    if value.get("schema_version") != VERSION:
        raise ValueError(f"schema_version must be {VERSION}")
    if len(canonical(value).encode()) > MAX_EVENT_BYTES:
        raise ValueError("capture event exceeds 256 KiB")
    _no_secrets(value)
    for key in ("event_id", "trace_id", "span_id"):
        identifier(value.get(key), key)
    if value.get("session_id") is not None:
        identifier(value["session_id"], "session_id")
    try:
        stamp = datetime.fromisoformat(value["timestamp"].replace("Z", "+00:00"))
        if stamp.utcoffset() is None:
            raise ValueError()
    except (KeyError, TypeError, AttributeError, ValueError):
        raise ValueError("timestamp must be an ISO timestamp with timezone") from None
    if (
        not isinstance(value.get("model"), str)
        or not 1 <= len(value["model"]) <= MAX_MODEL_LENGTH
    ):
        raise ValueError("model must be a nonempty string of at most 256 characters")
    if value.get("status") not in ("completed", "error", "partial"):
        raise ValueError("status must be completed, error or partial")
    if type(value.get("capture_content")) is not bool:
        raise ValueError("capture_content must explicitly be true or false")
    if (
        "request_has_unsupported_options" in value
        and type(value["request_has_unsupported_options"]) is not bool
    ):
        raise ValueError("request_has_unsupported_options must be a boolean")
    for key in ("duration_ms", "ttft_ms"):
        number = value.get(key)
        if number is not None and (
            type(number) not in (int, float) or not math.isfinite(number) or number < 0
        ):
            raise ValueError(f"{key} must be a nonnegative finite number")
    tags = value.get("tags", {})
    if (
        not isinstance(tags, dict)
        or len(tags) > MAX_TAGS
        or any(
            not isinstance(k, str)
            or not isinstance(v, str)
            or len(k) > MAX_TAG_KEY_LENGTH
            or len(v) > MAX_TAG_VALUE_LENGTH
            for k, v in tags.items()
        )
    ):
        raise ValueError("tags must contain at most 20 short string pairs")
    if not value["capture_content"] and any(
        value.get(k) is not None for k in ("request", "response")
    ):
        raise ValueError("metadata-only events must omit request and response")
    request = value.get("request")
    if request is not None and (
        not isinstance(request, dict) or set(request) - REQUEST_FIELDS
    ):
        raise ValueError("unsupported captured request fields")
    # Eligibility is server-owned, never trusted from the sender.
    reasons = []
    messages = (request or {}).get("messages")
    if not value["capture_content"]:
        reasons.append("content_not_captured")
    elif not isinstance(messages, list) or not messages:
        reasons.append("missing_messages")
    elif (
        any(
            not isinstance(m, dict)
            or m.get("role") not in ("system", "developer", "user", "assistant")
            or not isinstance(m.get("content"), str)
            or set(m) - {"role", "content", "name"}
            for m in messages
        )
        or request.get("tools")
        or request.get("tool_choice")
    ):
        reasons.append("unsupported_message_or_tools")
    if value["status"] != "completed":
        reasons.append("incomplete_capture")
    if value.get("request_has_unsupported_options"):
        reasons.append("unsupported_request_options")
    return {
        "event": json.loads(canonical(value)),
        "sha256": digest(value),
        "replayable": not reasons,
        "reasons": reasons,
    }


def validate_batch(body):
    if not isinstance(body, dict) or set(body) != {"events"}:
        raise ValueError("body must contain only events")
    values = body["events"]
    if not isinstance(values, list) or not 1 <= len(values) <= MAX_BATCH:
        raise ValueError(f"events must contain 1-{MAX_BATCH} entries")
    events = [validate_event(value) for value in values]
    identities = [v["event"]["event_id"] for v in events]
    if len(set(identities)) != len(identities):
        raise ValueError("event IDs must be unique within a batch")
    return events
