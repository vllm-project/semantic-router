"""Observe-only export. Downstream routers may read the estimate later."""

from __future__ import annotations


def _int(value):
    return None if value is None else round(float(value))


def _float(value):
    return None if value is None else round(float(value), 3)


def export_observe(estimate: dict) -> dict:
    """Return the observe payload. Live expected_output_length stays unset."""
    tokens = _int(estimate.get("output_length"))
    p90 = _int(estimate.get("output_length_p90"))
    return {
        "mode": "observe",
        "source": estimate.get("source") or "vllm-sr",
        "output_length": tokens,
        "output_length_p90": p90,
        "output_length_bucket": estimate.get("output_length_bucket"),
        "output_length_bucket_lo": estimate.get("output_length_bucket_lo"),
        "output_length_bucket_hi": estimate.get("output_length_bucket_hi"),
        "capacity_hint_tokens": p90,
        "expected_output_length": None,
        "predicted_llm_ms": _float(estimate.get("llm_ms")),
        "predicted_tool_ms": _float(estimate.get("tool_ms")),
        "predicted_return_gap_ms": _float(estimate.get("return_gap_ms")),
        "p_tool": (
            None
            if estimate.get("p_tool") is None
            else round(float(estimate["p_tool"]), 4)
        ),
        "confidence": estimate.get("confidence"),
        "remaining_turns": _float(estimate.get("remaining_turns")),
        "remaining_steps": _float(estimate.get("remaining_steps")),
        "remaining_tokens": _float(estimate.get("remaining_tokens")),
    }
