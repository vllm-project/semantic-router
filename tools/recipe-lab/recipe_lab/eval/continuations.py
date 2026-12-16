"""Compare matched development continuations without assigning whole-task scores."""

from collections import Counter

from recipe_lab.core.loop_evidence import check, component, sha

SCHEMA = "recipe-lab-continuations-v1"
ARMS = ("parent", "candidate")
BINDINGS = ("snapshot_sha256", "request_sha256", "checks_sha256")


def _outcomes(values):
    check(isinstance(values, dict) and values, "expected independent checks")
    check(
        all(
            isinstance(key, str)
            and key.strip()
            and value in ("pass", "fail", "unknown")
            for key, value in values.items()
        ),
        "invalid check result",
    )
    return {
        status: {key for key, value in values.items() if value == status}
        for status in ("pass", "fail", "unknown")
    }


def _counts(results):
    return {key: len(names) for key, names in results.items()}


def _improved(after, before):
    # A new timeout cannot hide a loss. An old timeout resolving is new
    # information, but on its own does not demonstrate a repaired failure.
    return (
        before["pass"] <= after["pass"]
        and after["unknown"] == before["unknown"]
        and bool(after["pass"] & before["fail"])
    )


def _observe(run, packet, initial):
    steps, stop = run["steps"], run["stop"]
    limit, deadline = packet["max_calls"], packet.get("max_us")
    check(isinstance(steps, list) and 0 < len(steps) <= limit, "invalid call count")
    check(
        stop in ("natural_stop", "call_limit", "time_limit", "interrupted"),
        "unknown stop reason",
    )
    elapsed = 0
    cost = Counter()
    first = None
    for index, step in enumerate(steps, 1):
        check(isinstance(step, dict), "invalid step")
        now = step["elapsed_us"]
        check(type(now) is int and now > elapsed, "non-increasing elapsed time")
        check(deadline is None or elapsed < deadline, "call after time limit")
        elapsed = now
        check(type(step["strong"]) is bool, "expected observed strong flag")
        cost["strong_calls"] += step["strong"]
        for name in ("input_tokens", "output_tokens"):
            n = step[name]
            check(type(n) is int and n >= 0, "invalid token count")
            cost[name] += n
            cost["strong_" + name] += n if step["strong"] else 0
        result = _outcomes(step["checks"])
        check(step["checks"].keys() == run["initial"].keys(), "check set changed")
        if (
            first is None
            and _improved(result, initial)
            and (deadline is None or elapsed <= deadline)
        ):
            first = {"call": index, "elapsed_us": elapsed}

    if stop == "call_limit":
        check(len(steps) == limit, "short call-limit receipt")
    if stop == "time_limit":
        check(deadline is not None and elapsed >= deadline, "unreached time limit")
    if stop in ("natural_stop", "call_limit"):
        check(deadline is None or elapsed <= deadline, "result beyond the budget")
    delivered = stop == "natural_stop" and not (result["fail"] or result["unknown"])
    return result, {
        "stop": stop,
        "calls": len(steps),
        "observed_us": elapsed,
        **cost,
        "final": _counts(result),
        "first_improvement": first,
        "gained": len(result["pass"] & initial["fail"]),
        "lost": len(initial["pass"] & result["fail"]),
        "delivery_us": elapsed if delivered else None,
    }


def _compare(arms, results, initial):
    """Only equal, complete delivery endpoints identify a time difference."""
    if any(a["stop"] in ("time_limit", "interrupted") for a in arms.values()):
        return "INCONCLUSIVE", "incomplete_observation", None, None
    if all(a["delivery_us"] is not None for a in arms.values()):
        saved = arms["parent"]["delivery_us"] - arms["candidate"]["delivery_us"]
        if not saved:
            return "TIE", "equal_delivery_time", None, 0
        faster = "candidate" if saved > 0 else "parent"
        return "DELIVERY_TIME", "both_delivered", faster, saved

    for side, other in (ARMS, ARMS[::-1]):
        end = results[side]
        if _improved(end, initial) and _improved(end, results[other]):
            return "LOCAL_PROGRESS", "retained_check_gain", side, None
    if results["parent"] != results["candidate"]:
        return "INCONCLUSIVE", "no_dominating_improvement", None, None
    return "INCONCLUSIVE", "no_distinguishing_endpoint", None, None


def _pair(pair, packet):
    check(
        isinstance(pair, dict) and all(isinstance(pair.get(k), dict) for k in ARMS),
        "expected both continuation receipts",
    )
    parent, candidate = (pair[key] for key in ARMS)
    for key in BINDINGS:
        check(sha(parent[key]) == sha(candidate[key]), f"mismatched {key}")
    initial = _outcomes(parent["initial"])
    check(parent["initial"] == candidate["initial"], "initial grades differ")
    arms, results = {}, {}
    for side in ARMS:
        run = pair[side]
        check(run["protocol_sha256"] == packet["protocol_sha256"], "protocol mismatch")
        check(run["config_sha256"] == packet[side + "_config_sha256"], "wrong arm")
        results[side], arms[side] = _observe(run, packet, initial)
    status, reason, preferred, saved = _compare(arms, results, initial)
    return {
        "id": component(pair["id"]),
        **{key: parent[key] for key in BINDINGS},
        "initial": _counts(initial),
        **arms,
        "status": status,
        "reason": reason,
        "preferred": preferred,
        "delivery_savings_us": saved,
    }


def compare(packet):
    """Report each development pair separately. Never infer a search reward."""
    check(
        isinstance(packet, dict)
        and packet.get("schema") == SCHEMA
        and packet.get("split") == "dev",
        "expected development continuation evidence",
    )
    check(
        sha(packet["parent_config_sha256"]) != sha(packet["candidate_config_sha256"]),
        "expected distinct configurations",
    )
    sha(packet["protocol_sha256"])
    for key in ("max_calls", "max_us"):
        if key in packet or key == "max_calls":
            check(type(packet[key]) is int and packet[key] > 0, f"invalid {key}")
    pairs = packet["pairs"]
    check(isinstance(pairs, list) and pairs, "no matched pairs")
    rows = [_pair(pair, packet) for pair in pairs]
    check(len({row["id"] for row in rows}) == len(rows), "duplicate pair")
    return {
        "schema": "recipe-lab-continuation-report-v1",
        "split": "dev",
        "protocol_sha256": packet["protocol_sha256"],
        "parent_config_sha256": packet["parent_config_sha256"],
        "candidate_config_sha256": packet["candidate_config_sha256"],
        "max_calls": packet["max_calls"],
        "max_us": packet.get("max_us"),
        "statuses": dict(Counter(row["status"] for row in rows)),
        "pairs": rows,
    }
