"""Shared cost reservation for sr-bench model calls."""

import json

from .transport import CallFailure


def reserve_call(target, body, limits, *, output_tokens):
    """Bound observed spend using the frozen prices and declared child-call cap."""
    prices = list(target.get("prices", {}).values())
    if not prices:
        raise CallFailure("Call has no frozen prices")
    count = target.get("max_inference_calls", 1) if target["kind"] == "mom" else 1
    input_bound = len(json.dumps(body, ensure_ascii=False).encode())
    input_bound += 64 * len(body["messages"]) + 256
    input_bound += (count - 1) * limits["max_output_chars"] * 4
    input_rate = max(
        max(p["input"], p["cached_input"], p["cache_write"]) for p in prices
    )
    output_rate = max(p["output"] for p in prices)
    return count * (input_bound * input_rate + output_tokens * output_rate) / 1_000_000
