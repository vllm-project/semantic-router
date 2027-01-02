"""Run one frozen LLMRouterBench policy against local Router Preview, serially."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from http import HTTPStatus
from http.client import HTTPConnection, HTTPException
from itertools import islice
from pathlib import Path

from bench.router_flow import llmrouterbench as lrb

ENTRYPOINT = "vllm-sr/auto"
ROUTES = lrb.PAIR_ROUTES
MODELS = lrb.PRIMARY_MODELS
PREVIEW_PATH = "/api/v1/routing/preview"
DEFAULT_LIMIT = 5
# Allow the Router's default 120-second Preview deadline to return an error.
PREVIEW_TIMEOUT_SECONDS = 125
MAX_RESPONSE_BYTES = 4 * 1024 * 1024


def _query(line: str, number: int, *, coverage_aware: bool = False) -> lrb.Query:
    row = json.loads(line)
    key = lrb.read_key(row, number)
    if row.get("policy") != (lrb.COVERAGE_RECIPE if coverage_aware else None):
        raise ValueError(f"Plan policy mismatch at {key}")
    request = row.get("request")
    if not isinstance(request, dict):
        raise ValueError(f"Missing request at {key}")
    prompt, models = request.get("prompt"), request.get("models")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"Invalid prompt at {key}")
    allowed = lrb.SINGLE_ROUTES if coverage_aware else MODELS
    if (
        not isinstance(models, list)
        or not models
        or not all(isinstance(m, str) and m in allowed for m in models)
        or len(set(models)) != len(models)
    ):
        raise ValueError(f"Invalid candidate set at {key}")
    return lrb.Query(key, prompt, tuple(models))


def _post(
    port: int, headers: dict[str, str], prompt: str, tag: str | None = None
) -> dict:
    # Never forward source IDs, caller-supplied metadata or candidate outputs.
    payload: dict = {
        "model": ENTRYPOINT,
        "messages": [{"role": "user", "content": prompt}],
    }
    if tag is not None:
        payload["metadata"] = {"lrb_candidates": tag}
    # Connect directly to loopback, without environment proxies or redirects.
    client = HTTPConnection("127.0.0.1", port, timeout=PREVIEW_TIMEOUT_SECONDS)
    try:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        client.request("POST", PREVIEW_PATH, body, headers)
        with client.getresponse() as response:
            if response.status != HTTPStatus.OK:
                raise ValueError(f"Preview HTTP {response.status}")
            ack = response.getheader("X-VSR-Config-Hash")
            if ack is not None and ack != headers["X-VSR-Bench-Expected-Config-Hash"]:
                raise ValueError("Preview config hash header mismatch")
            raw = response.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ValueError("Preview response too large")
            return json.loads(raw)
    except (OSError, HTTPException) as exc:
        raise ValueError("Preview transport failed") from exc
    finally:
        client.close()


def _selection(
    query: lrb.Query, result: dict, config_hash: str, *, coverage_aware: bool = False
) -> dict:
    if not isinstance(result, dict) or result.get("config_hash") != config_hash:
        raise ValueError("Preview config hash mismatch")
    recipe = lrb.COVERAGE_RECIPE if coverage_aware else lrb.BINARY_RECIPE
    if result.get("requested_model") != ENTRYPOINT or result.get("recipe") != recipe:
        raise ValueError("Unexpected Preview entrypoint or recipe")
    if (
        result.get("signal_errors")
        or result.get("decision_error")
        or result.get("applied_unknown_policies")
    ):
        raise ValueError("Preview signal or decision failed")
    # A catch-all can match even when no decision model answered. Require
    # the actual System One noul value, including a legitimate zero.
    values = result.get("signal_values")
    depth = values.get("systemone:depth") if isinstance(values, dict) else None
    status = result.get("selection_status")
    model = result.get("selected_model")
    if status == "unavailable":
        raise ValueError("Preview reports no available model")
    if status not in ("selected", "fallback"):
        raise ValueError("Preview did not return a final selection")
    row = {
        **query.key._asdict(),
        "request_sha256": query.request_sha256(),
        "policy": recipe,
        "selected_model": model,
        "selection_status": status,
        "selection_method": result.get("selection_method"),
        "config_hash": result["config_hash"],
        "routing_decision": result.get("routing_decision", ""),
        "depth": depth,
    }
    if coverage_aware:
        evidence = result.get("decision_result")
        signals = (
            evidence.get("matched_signals") if isinstance(evidence, dict) else None
        )
        matches = signals.get("metadata") if isinstance(signals, dict) else None
        if matches != [lrb.eligibility(query.candidates)]:
            raise ValueError("Missing or conflicting Preview eligibility signal")
        row["eligibility"] = matches[0]
    lrb.frozen_choice(row, coverage_aware=coverage_aware)
    if model not in query.candidates:
        raise ValueError(f"Unavailable model {model}")
    return row


def preview(
    queries: Path,
    output: Path,
    *,
    config_hash: str,
    port: int = 8080,
    limit: int = DEFAULT_LIMIT,
    token_env: str | None = None,
    coverage_aware: bool = False,
) -> Counter:
    """Write a result for each requested key, or fail without a partial file."""
    lrb.validate_config_hash(config_hash)
    if not 0 < port < 2**16 or limit < 1:
        raise ValueError("Invalid port or limit")
    headers = {
        "Content-Type": "application/json",
        "X-VSR-Bench-Expected-Config-Hash": config_hash,
    }
    if token_env is not None:
        token = os.environ.get(token_env, "").strip()
        if not token or not token.isascii() or not token.isprintable():
            raise ValueError("Missing or invalid management token")
        headers["Authorization"] = f"Bearer {token}"
    seen = set()
    counts = Counter()
    with queries.open(encoding="utf-8") as source, lrb.output_file(output) as stream:
        for number, line in enumerate(islice(source, limit), 1):
            query = _query(line, number, coverage_aware=coverage_aware)
            decision = query.key.decision_key(query.candidates)
            if decision in seen:
                raise ValueError(f"Duplicate query at {query.key}")
            seen.add(decision)
            try:
                if coverage_aware:
                    tag = lrb.eligibility(query.candidates)
                    result = _post(port, headers, query.prompt, tag)
                else:
                    result = _post(port, headers, query.prompt)
                row = _selection(
                    query, result, config_hash, coverage_aware=coverage_aware
                )
            except ValueError as exc:
                raise ValueError(f"{exc} at {query.key}") from exc
            stream.write(json.dumps(row) + "\n")
            bucket = (row["selected_model"], row["selection_status"])
            if coverage_aware:
                bucket += (row["eligibility"],)
            counts[bucket] += 1
        if not seen:
            raise ValueError("No routing requests")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--coverage-aware",
        action="store_true",
        help="Require the coverage plan and the d3-lite-coverage recipe",
    )
    parser.add_argument(
        "--config-hash", required=True, help="Frozen active_runtime_hash"
    )
    parser.add_argument("--port", type=int, default=8080, help="Local management port")
    parser.add_argument(
        "--token-env", help="Management bearer token environment variable"
    )
    parser.add_argument(
        "--limit",
        type=lrb.positive_count,
        default=DEFAULT_LIMIT,
        help="Maximum requests (default %(default)s)",
    )
    args = parser.parse_args()
    try:
        counts = preview(**vars(args))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(
        "model selection_status",
        "eligibility count" if args.coverage_aware else "count",
    )
    for bucket, count in sorted(counts.items()):
        print(*bucket, count)


if __name__ == "__main__":
    main()
