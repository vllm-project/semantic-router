"""Record target-budget risk and paired single-call timing on changed dev prefixes."""


def model_limits(doc):
    return {
        entry["name"]: entry
        for entry in (doc.get("providers") or {}).get("models") or []
        if isinstance(entry, dict) and entry.get("name")
    }


def _budget(row, card):
    """Compare provider-neutral demand with the destination's declared limits."""
    demand = row.get("provider_bound_demand_tokens")
    output = row.get("provider_bound_reserved_output_tokens")
    context_limit = card.get("context_window_size")
    output_limit = card.get("max_output_tokens")
    checked = []
    for value, limit in ((demand, context_limit), (output, output_limit)):
        if type(value) is int and value >= 0 and type(limit) is int and limit > 0:
            checked.append(value > limit)
    if any(checked):
        return "exceeds"
    return "within_checked_limits" if checked else "unknown"


def summarize(delivered, limits, parent_sha, candidate_sha):
    """Unpaired rows have unknown time deltas even when their old latency is large."""
    budget = {"exceeds": 0, "within_checked_limits": 0, "unknown": 0}
    paired = delta = count = 0
    for row, before, after in delivered:
        count += 1
        source_observed = row.get("selected_model") == before[1]
        status = "unknown"
        if before[1] != after[1] and source_observed:
            status = _budget(row, limits.get(after[1], {}))
        budget[status] += 1
        trial = (row.get("paired_prefix_timings") or {}).get(candidate_sha) or {}
        if (
            source_observed
            and trial.get("parent_config_sha256") == parent_sha
            and trial.get("model") == after[1]
            and trial.get("decision") == after[0]
            and type(trial.get("duration_ms")) is int
            and trial["duration_ms"] >= 0
            and type(row.get("duration_ms")) is int
            and row["duration_ms"] >= 0
        ):
            paired += 1
            delta += row["duration_ms"] - trial["duration_ms"]
    return {
        "changed_deliveries": count,
        "target_budget": budget,
        "paired_deliveries": paired,
        "paired_delta_seconds": delta / 1000 if paired else None,
        "net_prefix_seconds": delta / 1000 if count and count == paired else None,
    }
