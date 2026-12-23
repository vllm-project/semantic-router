"""Inspect stream progress and reconcile one backend's batch without pricing missing usage."""

import argparse
import json
import math
from collections import Counter

from recipe_lab.core.loop_evidence import check
from recipe_lab.evidence.signal_evidence import _generation, _replay_id, load_records


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def offsets(record):
    timing = ((record.get("route_diagnostics") or {}).get("stage_timings") or {}).get(
        "upstream"
    ) or {}
    start = timing.get("start_ms")
    duration = timing.get("duration_ms")
    if not (_number(start) and _number(duration) and duration >= 0):
        return {}
    result = {"duration_ms": duration}
    for field in (
        "first_byte_ms",
        "first_event_ms",
        "first_token_ms",
        "first_reasoning_ms",
        "first_answer_ms",
        "first_tool_item_ms",
        "first_live_release_ms",
    ):
        value = timing.get(field)
        if _number(value) and start <= value <= start + duration + 0.001:
            result[field] = round(value - start, 3)
    comments = timing.get("hold_keepalives")
    if type(comments) is int and comments > 0:
        result["hold_keepalives"] = comments
    return result


def _wait(timing, limit):
    # Older exports have no event offsets. Don't infer that an answer was absent.
    if "first_event_ms" not in timing:
        return "unknown"
    first = timing.get("first_reasoning_ms")
    answer = timing.get("first_answer_ms")
    if first is None or (answer is not None and answer <= first):
        return "no_pre_answer_reasoning"
    elapsed = timing.get("first_answer_ms", timing["duration_ms"]) - first
    if elapsed >= limit:
        return "late_answer" if answer is not None else "no_answer_by_limit"
    return "within_limit" if answer is not None else "ended_before_limit"


def report(records, model, limit, generated=None):
    check(_number(limit) and limit > 0, "expected positive first-answer wait")
    check(
        generated is None or (type(generated) is int and generated >= 0),
        "invalid batch token count",
    )
    seen = set()
    requests = []
    known = 0
    usage, waits, terminal = Counter(), Counter(), Counter()
    for record in records:
        if record.get("selected_model") != model or record.get("from_cache"):
            continue
        identity = _replay_id(record) or record.get("request_id")
        check(
            isinstance(identity, str) and identity and identity not in seen,
            "missing or duplicate replay ID",
        )
        seen.add(identity)
        state = record.get("lifecycle_state") or "unknown"
        cost = record.get("cost_accounting") or {}
        tokens = record.get("completion_tokens")
        if type(tokens) is int and tokens >= 0:
            known += tokens
            kind = (
                "partial"
                if cost.get("partial_usage") or state != "completed"
                else "complete"
            )
        else:
            kind = "unknown"
            tokens = None
        usage[kind] += 1
        reason = record.get("terminal_reason") or state
        terminal[reason] += 1
        timing = offsets(record)
        wait = _wait(timing, limit) if record.get("streaming") else "not_streaming"
        waits[wait] += 1
        requests.append(
            {
                "id": identity,
                "decision": record.get("decision"),
                "state": state,
                "terminal": reason,
                "usage": kind,
                "reported_completion_tokens": tokens,
                "upstream": timing,
                "wait": wait,
                **_generation(record),
            }
        )
    check(requests, "no matching non-cache records")
    return {
        "model": model,
        "first_answer_wait_ms": limit,
        "terminal": dict(terminal),
        "waits": dict(waits),
        "usage": dict(usage),
        "reported_completion_tokens": (
            known if usage["partial"] + usage["complete"] else None
        ),
        "batch_generated_tokens": generated,
        "unreconciled_tokens": None if generated is None else generated - known,
        "requests": requests,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records")
    parser.add_argument("--model", required=True)
    parser.add_argument("--first-answer-ms", type=float, required=True)
    parser.add_argument("--generated-tokens", type=int)
    args = parser.parse_args()
    print(
        json.dumps(
            report(
                load_records(args.records),
                args.model,
                args.first_answer_ms,
                args.generated_tokens,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
