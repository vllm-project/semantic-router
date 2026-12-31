"""Account for observed execution requests, separately from proposal-model usage."""

import hashlib
import json
import math
from collections import Counter, defaultdict
from http import HTTPStatus

TOKEN_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
)


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _amount(value):
    return (
        value
        if type(value) in (int, float) and math.isfinite(value) and value >= 0
        else None
    )


def _rows(raw):
    try:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    except (ValueError, UnicodeError):
        return None
    return rows if all(isinstance(r, dict) for r in rows) else None


def _pin(raw):
    return hashlib.sha256(raw).hexdigest()


def _call(model, identity):
    return {
        "model": model,
        "id": identity,
        **dict.fromkeys(TOKEN_FIELDS),
        "input_basis": "unknown",
        "charge": None,
        "router_calls": None,
    }


def _dispatches(rows):
    """A dispatch spent a request even if the stream or the whole attempt failed."""
    calls = {}
    events = set()
    for row in rows:
        if row.get("event") not in {"dispatch", "response"}:
            continue
        key = row.get("call")
        if type(key) not in (str, int) or (key, row["event"]) in events:
            return None
        events.add((key, row["event"]))
        call = calls.setdefault(key, _call(None, key))
        for name in ("request_id", "replay_id"):
            if row.get(name):
                if name in call and call[name] != row[name]:
                    return None
                call[name] = row[name]
        if row["event"] == "response":
            call["model"] = row.get("selected_model")
            if row.get("client_canceled") is True:
                call["cancel_requested"] = True
            call["returned_model"] = row.get("returned_model")
            call["partial_usage"] = row.get("done") is False
            call["status_code"] = row.get("http")
            call["latency_seconds"] = row.get("elapsed_s")
            usage = row.get("usage")
            usage = usage if isinstance(usage, dict) else {}
            call["output_tokens"] = _count(
                usage.get("completion_tokens", usage.get("output_tokens"))
            )
            if "prompt_tokens" in usage:
                details = usage.get("prompt_tokens_details")
                details = details if isinstance(details, dict) else {}
                call.update(
                    input_tokens=_count(usage["prompt_tokens"]),
                    input_basis="includes_cache",
                    cache_read_tokens=_count(details.get("cached_tokens")),
                    cache_write_tokens=_count(details.get("cache_creation_tokens")),
                )
            elif "input_tokens" in usage:
                basis = (
                    "excludes_cache"
                    if any(
                        key in usage
                        for key in (
                            "cache_read_input_tokens",
                            "cache_creation_input_tokens",
                        )
                    )
                    else "unknown"
                )
                call.update(
                    input_tokens=_count(usage["input_tokens"]),
                    input_basis=basis,
                    output_tokens=_count(usage.get("output_tokens")),
                    cache_read_tokens=_count(usage.get("cache_read_input_tokens")),
                    cache_write_tokens=_count(usage.get("cache_creation_input_tokens")),
                )
    return _unique_calls(list(calls.values()))


def _unique_calls(calls):
    """Each supplied request or replay ID can identify only one call per attempt."""
    for name in ("request_id", "replay_id"):
        ids = [c[name] for c in calls if c.get(name) not in (None, "")]
        if not all(isinstance(k, str) and k.strip() for k in ids):
            return None
        if len(set(ids)) != len(ids):
            return None
    return calls


def _native_requests(rows):
    calls = []
    for row in rows:
        identity = row.get("request_id")
        if not isinstance(identity, str) or not identity or "event" in row:
            return None
        headers = row.get("response_headers") or {}
        if not isinstance(headers, dict):
            return None
        call = _call(headers.get("x-vsr-selected-model"), identity)
        call.update(
            replay_id=headers.get("x-vsr-replay-id"),
            request_id=identity,
            run_id=row.get("run_id"),
            status_code=row.get("status_code"),
            latency_seconds=row.get("latency_seconds"),
            status=row.get("status"),
            input_tokens=_count(row.get("input_tokens")),
            output_tokens=_count(row.get("output_tokens")),
            cache_read_tokens=_count(row.get("cached_tokens")),
            cache_write_tokens=_count(row.get("cache_creation_tokens")),
        )
        calls.append(call)
    return _unique_calls(calls)


def _provider_calls(calls, native, provider, config):
    """Bind observations at the provider boundary to the independent client log."""
    rows = _rows(provider)
    if not rows or not calls or len(rows) != len(calls):
        return None
    by_id = {r["request_id"]: r for r in rows if isinstance(r.get("request_id"), str)}
    if len(by_id) != len(rows):
        return None
    for call, client in zip(calls, native, strict=True):
        observed = by_id.get(call["request_id"])
        upstream = client.get("upstream")
        if (
            not observed
            or not all(
                isinstance(observed.get(k), str) and observed[k].strip()
                for k in ("model", "returned_model", "reasoning_mode")
            )
            or call["model"] is not None
            or call["replay_id"] is not None
            or not isinstance(upstream, str)
            or not upstream
            or observed.get("endpoint_sha256") != _pin(upstream.rstrip("/").encode())
            or observed.get("policy_sha256") != config
            or call["status_code"] != HTTPStatus.OK
        ):
            return None
        if call["status"] == "client_canceled":
            if (
                observed.get("done") is not False
                or observed.get("terminal_reason") != "client_canceled"
            ):
                return None
            call.update(client_canceled=True, partial_usage=True)
        elif (
            call["status"] != "success"
            or observed.get("done") is not True
            or observed.get("terminal_reason") == "client_canceled"
        ):
            return None
        call["model"] = observed.get("model")
        call["provider"] = {
            k: observed.get(k)
            for k in (
                "model",
                "returned_model",
                "endpoint_sha256",
                "reasoning_mode",
                "reasoning_effort",
            )
        }
    return calls


def _timing_key(call):
    elapsed = _amount(call.get("latency_seconds"))
    if elapsed is not None and type(call.get("status_code")) is int and call["model"]:
        return call["model"], call["status_code"], elapsed
    return None


def _merge_native(dispatch, native):
    """Match each native request once; older bridges copied exact proxy timings."""
    if dispatch is None:
        return native
    if len(dispatch) != len(native):
        return None
    indexes = {k: defaultdict(list) for k in ("request_id", "replay_id", "timing")}
    for index, call in enumerate(native):
        for k in indexes:
            key = _timing_key(call) if k == "timing" else call.get(k)
            if key is not None:
                indexes[k][key].append(index)
    merged, used = [], set()
    for call in dispatch:
        keys = {k: call[k] for k in ("request_id", "replay_id") if call.get(k)}
        matches = [
            indexes[k].get(key, [])
            for k, key in (keys or {"timing": _timing_key(call)}).items()
        ]
        if any(len(group) != 1 for group in matches):
            return None
        index = matches[0][0]
        other = native[index]
        if any(group[0] != index for group in matches) or index in used:
            return None
        if call["model"] and other["model"] and call["model"] != other["model"]:
            return None
        if any(
            call[k] is not None and other[k] is not None and call[k] != other[k]
            for k in TOKEN_FIELDS
        ):
            return None
        used.add(index)
        merged.append(
            {
                **call,
                **{k: v for k, v in other.items() if v is not None},
                "input_basis": call["input_basis"],
                "dispatch_call": call["id"],
            }
        )
    return merged


def _charge(row, version):
    accounting = row.get("cost_accounting") or {}
    amount, currency = _amount(row.get("actual_cost")), row.get("currency")
    if (
        amount is None
        or not currency
        or accounting.get("partial_usage")
        or accounting.get("unpriced_reason")
    ):
        return None
    kind = accounting.get("cost_source")
    if kind not in {"billed", "priced"}:
        return None
    source = accounting.get("pricing_source")
    return {
        "amount": amount,
        "currency": currency,
        "source": kind,
        "pricing_source": source,
        "price_version": (
            version if source == "configured" else accounting.get("price_version")
        ),
    }


def _join_replay(calls, rows, version):
    """Use the response's replay ID, never position or a second independent token sum."""
    index = {}
    for row in rows:
        key = row.get("id")
        if isinstance(key, str) and key:
            index[key] = row if key not in index else None
    verified = True
    for call in calls:
        key = call.get("replay_id")
        row = index.get(key)
        if not row or row.get("selected_model") != call["model"]:
            verified = False
            continue
        cache = row.get("provider_cache") or {}
        for field, component in (
            ("cache_read_tokens", "cache_read"),
            ("cache_write_tokens", "cache_write"),
        ):
            value = cache.get(component) or {}
            if (
                value.get("provenance") == "authoritative"
                and _count(value.get("tokens")) is not None
            ):
                call[field] = value["tokens"]
        if _count(row.get("prompt_tokens")) is not None:
            call.update(input_tokens=row["prompt_tokens"], input_basis="includes_cache")
        if _count(row.get("completion_tokens")) is not None:
            call["output_tokens"] = row["completion_tokens"]
        call["charge"] = _charge(row, version)
        call["unpriced_reason"] = (row.get("cost_accounting") or {}).get(
            "unpriced_reason"
        )
        call["partial_usage"] = (
            call.get("partial_usage")
            or (row.get("cost_accounting") or {}).get("partial_usage") is True
        )
        if call["partial_usage"]:
            call["charge"] = None
        # The Router already prices its disjoint cache buckets. This amount is for
        # the selected model only. Router model calls have their own receipt.
        call["router_calls"] = (row.get("cost_accounting") or {}).get("router_calls")
    return verified


def estimate_charge(call, rates, version):
    """Price only disjoint, evidenced token buckets at a frozen rate schedule."""
    if (
        rates is None
        or not version
        or call["input_basis"] not in {"includes_cache", "excludes_cache"}
    ):
        return None
    prompt, output, read, write = (call[k] for k in TOKEN_FIELDS)
    if prompt is None or output is None:
        return None
    base = _amount(rates.get("prompt_per_1m", 0))
    out = _amount(rates.get("completion_per_1m", 0))
    cached = _amount(rates.get("cached_input_per_1m", 0))
    written = _amount(rates.get("cache_write_per_1m", base))
    if None in (base, out, cached, written):
        return None
    if rates.get("cache_write_1h_per_1m", written) != written and write != 0:
        return None
    if call["input_basis"] == "includes_cache":
        if (read is None and cached != base) or (write is None and written != base):
            return None
        uncached = prompt - (read or 0) - (write or 0)
        if uncached < 0:
            return None
    else:
        if read is None or write is None:
            return None
        uncached = prompt
    amount = (
        uncached * base + (read or 0) * cached + (write or 0) * written + output * out
    ) / 1_000_000
    return {
        "amount": amount,
        "currency": rates.get("currency") or "USD",
        "source": "priced",
        "pricing_source": "configured",
        "price_version": version,
    }


def native_sources(run_root, task, single, read):
    """Use only task-owned native logs; parent-directory logs can belong to another arm."""
    candidates = [run_root / task / "requests.jsonl"]
    if single:
        candidates.append(run_root / "requests.jsonl")
    for path in candidates:
        if path.is_file():
            replay = path.with_name("router-replay.jsonl")
            return {
                "native": read(path),
                "replay": read(replay) if replay.is_file() else None,
            }
    return {}


def _routed_calls(events, replay, version):
    """A stopped stream still has a routing decision. Never infer intent from an error string."""
    pairs = set()
    for event in events:
        key = event.get("event"), event.get("call")
        if (
            key[0] not in ("dispatch", "response")
            or type(key[1]) not in (int, str)
            or key in pairs
        ):
            return None
        if key[0] == "dispatch" and (
            not isinstance(event.get("request_id"), str) or not event["request_id"]
        ):
            return None
        if key[0] == "response" and (
            ("dispatch", key[1]) not in pairs
            or type(event.get("done")) is not bool
            or not isinstance(event.get("replay_id"), str)
            or not event.get("replay_id")
        ):
            return None
        pairs.add(key)
    calls = _dispatches(events)
    rows = _rows(replay) if replay else None
    if (
        not calls
        or not rows
        or len(calls) != len(rows)
        or len(pairs) != len(calls) * 2
        or len({c.get("request_id") for c in calls}) != len(calls)
    ):
        return None
    remaining = {r["id"]: r for r in rows if isinstance(r.get("id"), str) and r["id"]}
    for call in calls:
        row = remaining.pop(call.get("replay_id"), None)
        if (
            not row
            or not call.get("model")
            or row.get("selected_model") != call["model"]
            or row.get("response_status") != HTTPStatus.OK
            or call["status_code"] != HTTPStatus.OK
        ):
            return None
        if call.get("cancel_requested"):
            if (
                not call.get("partial_usage")
                or row.get("lifecycle_state") != "aborted"
                or row.get("terminal_reason") != "client_canceled"
            ):
                return None
            call["client_canceled"] = True
        elif (
            call.get("partial_usage")
            or row.get("lifecycle_state") != "completed"
            or row.get("terminal_reason") == "client_canceled"
        ):
            return None
    _join_replay(calls, rows, version)
    return calls


def _delta(start, end, field):
    a, b = _count(start[field]), _count(end[field])
    if a is None or b is None or b < a:
        raise ValueError("invalid or reset provider counters")
    return b - a


def _counter_totals(raw, requests_hash, calls):
    """Use isolated monotonic deltas for totals only. Do not allocate missing usage to calls."""
    proof = json.loads(raw)
    if (
        not calls
        or proof.get("isolated") is not True
        or proof.get("requests_sha256") != requests_hash
    ):
        raise ValueError("unbound or shared provider counters")
    groups = defaultdict(list)
    for call in calls:
        groups[call["model"]].append(call)
    if set(proof["models"]) != set(groups):
        raise ValueError("counter model coverage mismatch")
    totals = {}
    for model, group in groups.items():
        pair = proof["models"][model]
        start, end = pair["start"], pair["end"]
        if (
            not start.get("runtime")
            or start["runtime"] != end["runtime"]
            or any(_count(p["pending"]) != 0 for p in (start, end))
        ):
            raise ValueError("provider changed or not idle at counter boundary")

        if _delta(start, end, "completed") != sum(
            not c.get("client_canceled") for c in group
        ):
            raise ValueError("provider completion count differs from requests")
        totals[model] = {}
        for field in ("input_tokens", "output_tokens"):
            total = _delta(start, end, field)
            known = sum(c[field] or 0 for c in group)
            missing = any(c[field] is None or c.get("partial_usage") for c in group)
            if total < known or (not missing and total != known):
                raise ValueError("provider totals contradict request usage")
            totals[model][field] = total
    return totals


def receipt(
    *,
    dsh=None,
    events=None,
    native=None,
    replay=None,
    provider=None,
    counters=None,
    roles=None,
    config=None,
    pricing=None,
):
    sources = {
        k: _pin(v)
        for k, v in (
            ("dsh", dsh),
            ("events", events),
            ("native", native),
            ("replay", replay),
            ("provider", provider),
            ("counters", counters),
        )
        if v is not None
    }
    dispatch_rows = _rows(dsh) if dsh is not None else None
    partial = dsh is not None and dispatch_rows is None
    if partial:
        # A runner crash can leave a torn final line after real dispatches.
        dispatch_rows = []
        for line in dsh.splitlines():
            row = _rows(line)
            if row is None:
                break
            dispatch_rows.extend(row)
    calls = _dispatches(dispatch_rows) if dispatch_rows else None
    if not calls:
        calls = None
    status = "dispatch_receipts" if calls is not None else "missing"
    if dsh is not None and calls is None:
        status = "unreadable_dispatch_receipts"
    if events is not None:
        if any(v is not None for v in (native, provider, dsh)):
            raise ValueError("ambiguous event and request logs")
        calls = _routed_calls(_rows(events) or [], replay, config)
        status = "routed_receipts" if calls else "unverified_routed_receipts"
    if native is not None:
        native_rows = _rows(native)
        observed = _native_requests(native_rows) if native_rows else None
        if provider is not None:
            observed = (
                _provider_calls(observed, native_rows, provider, config)
                if replay is None and dsh is None and config
                else None
            )
        if dsh is not None and calls is None:
            status = "unreadable_dispatch_receipts"
        elif observed is None:
            status = "unrecognized_native_receipts"
        else:
            merged = _merge_native(calls, observed)
            if merged is None:
                status = "native_dispatch_mismatch"
            else:
                calls, status = merged, "native_receipts"
    # A pinned replay must agree with the final calls, even without a native log.
    if replay is not None and status in ("dispatch_receipts", "native_receipts"):
        replay_rows = _rows(replay)
        if replay_rows is None:
            status = "unreadable_router_replay"
        elif not _join_replay(calls, replay_rows, config):
            status = "unverified_router_replay"
    for call in calls or []:
        call["role"] = (roles or {}).get(call["model"])
        if (
            call["charge"] is None
            and not call.get("partial_usage")
            and not call.get("unpriced_reason")
        ):
            call["charge"] = estimate_charge(
                call, (pricing or {}).get(call["model"]), config
            )
    observed = {}
    if counters is not None:
        if status != "routed_receipts" and not (
            provider is not None and status == "native_receipts"
        ):
            raise ValueError("counters require verified transport receipts")
        observed["counter_totals"] = _counter_totals(
            counters, sources.get("events", sources.get("native")), calls
        )
    return {
        **observed,
        "source_sha256": sources,
        "status": "partial_dispatch_receipts" if partial else status,
        "requests_complete": bool(calls)
        and not partial
        and status in ("native_receipts", "dispatch_receipts", "routed_receipts"),
        "calls": calls,
    }


def _covered(values, complete):
    observed = [v for v in values if v is not None]
    return {
        "known": len(observed),
        "observed_sum": sum(observed) if observed else None,
        "total": sum(observed) if complete and len(observed) == len(values) else None,
    }


def _router_totals(calls, complete):
    by_model = defaultdict(list)
    for call in calls:
        for overhead in call["router_calls"] or []:
            by_model[(overhead.get("kind"), overhead.get("model"))].append(overhead)
    covered = sum(c["router_calls"] is not None for c in calls)
    complete = complete and covered == len(calls)

    def cost(group):
        currencies = {r.get("currency") for r in group}
        currency = next(iter(currencies)) if len(currencies) == 1 else None
        amounts = [_amount(r.get("cost")) for r in group]
        accounted = (
            complete
            and currency is not None
            and not any(r.get("unpriced_calls") for r in group)
        )
        return {
            "currency": currency,
            "amount": _covered(amounts, accounted) if currency else None,
        }

    return {
        "covered_requests": covered,
        "by_model": [
            {
                "kind": kind,
                "model": model,
                **cost(group),
                "calls": sum(r["calls"] for r in group),
                "prompt_tokens": _covered(
                    [_count(r.get("prompt_tokens")) for r in group], complete
                ),
                "completion_tokens": _covered(
                    [_count(r.get("completion_tokens")) for r in group], complete
                ),
            }
            for (kind, model), group in by_model.items()
        ],
    }


def summarize(attempts):
    """Cost per solved task-repeat includes failed attempts and retries in its numerator."""
    attempts = list(attempts)
    by_model = defaultdict(list)
    reconciled = defaultdict(list)
    complete = True
    for a in attempts:
        receipt = a.get("usage") or {}
        calls = receipt.get("calls")
        for model, totals in receipt.get("counter_totals", {}).items():
            reconciled[model].append((sum(c["model"] == model for c in calls), totals))
        if calls is None or not receipt.get("requests_complete", True):
            complete = False
        for call in calls or []:
            by_model[call["model"] or "(unknown)"].append(call)
    calls = [call for group in by_model.values() for call in group]
    models = {}
    for model, group in sorted(by_model.items()):
        models[model] = {
            "observed_requests": len(group),
            "roles": sorted({c["role"] for c in group if c.get("role")}),
            "input_bases": dict(Counter(c["input_basis"] for c in group)),
            **{k: _covered([c[k] for c in group], complete) for k in TOKEN_FIELDS},
        }
        if len(models[model]["input_bases"]) > 1:
            models[model]["input_tokens"]["total"] = None
        if any(c.get("client_canceled") for c in group):
            models[model]["input_tokens"]["total"] = None
        if any(c.get("partial_usage") for c in group):
            models[model]["output_tokens"]["total"] = None
        if (
            complete
            and model in reconciled
            and sum(n for n, _ in reconciled[model]) == len(group)
        ):
            for field in ("input_tokens", "output_tokens"):
                models[model][field]["total"] = sum(
                    t[field] for _, t in reconciled[model]
                )
            models[model]["total_source"] = "isolated_provider_counters"
    charges = [c["charge"] for c in calls if c["charge"] is not None]
    currency = {v["currency"] for v in charges}
    priced = complete and len(charges) == len(calls) and len(currency) == 1
    amount = math.fsum(c["amount"] for c in charges) if priced else None
    solved = sum(a.get("strict") is True for a in attempts)
    return {
        "attempts": len(attempts),
        "resolved": solved,
        "seconds_all_attempts": math.fsum(a["seconds"] for a in attempts),
        "attempts_with_requests": sum(
            (a.get("usage") or {}).get("calls") is not None for a in attempts
        ),
        "requests": len(calls) if complete else None,
        "observed_requests": len(calls),
        "by_model": models,
        "priced_requests": len(charges),
        "currency": next(iter(currency)) if len(currency) == 1 else None,
        "amount": amount,
        "amount_per_resolved": (
            amount / solved if amount is not None and solved else None
        ),
        "router_overhead": _router_totals(calls, complete),
    }
