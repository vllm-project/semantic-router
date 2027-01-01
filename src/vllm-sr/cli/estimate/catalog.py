"""Published prediction catalog: what to predict, how, and who may use it."""

from __future__ import annotations

CATALOG = [
    {
        "name": "input_tokens",
        "horizon": "next_call",
        "predicts": "Tokens already present in this request.",
        "algorithm": (
            "Request-visible token or script-aware byte count. This is a fact, "
            "not a forecast."
        ),
        "apply": "always",
        "use": "Route by context length, compress, and admit against the model window.",
        "consumer": "routing",
    },
    {
        "name": "next_output_tokens",
        "horizon": "next_call",
        "predicts": "Output tokens of the current model call.",
        "algorithm": (
            "Use the decision-model output_length bands when candidate estimates "
            "are present. Otherwise use the session median of output tokens per "
            "request. Otherwise use the configured expected_output_tokens cost "
            "forecast. The CLI HistGBM estimator stays observe-only."
        ),
        "apply": "when_configured_or_estimates_apply",
        "use": (
            "Price the current call for multi_factor cost and estimated-cost "
            "ceilings. Do not treat it as max_tokens."
        ),
        "consumer": "selection_cost",
    },
    {
        "name": "next_llm_ms",
        "horizon": "next_call",
        "predicts": (
            "Latency of the current model call, and of the following tool when "
            "one is already known."
        ),
        "algorithm": (
            "CLI ObserveEstimator: harness/model medians, or HistGradientBoosting "
            "when at least 30 labeled rows exist."
        ),
        "apply": "never",
        "use": "Record in Replay and CLI eval. Live routing does not wait on this estimate.",
        "consumer": "observe",
    },
    {
        "name": "next_tool",
        "horizon": "next_call",
        "predicts": (
            "Whether the current call will emit a tool call, and which tool is "
            "most likely."
        ),
        "algorithm": (
            "Observe-only. p_tool is 1 when a tool row or had_tool_call is already "
            "known, else 0. A known tool row may time that tool. This is not a "
            "predicted probability."
        ),
        "apply": "never",
        "use": "Record for later evaluation. Do not switch models from this quantity.",
        "consumer": "observe",
    },
    {
        "name": "remaining_steps",
        "horizon": "instruction",
        "predicts": (
            "How many model requests remain in the current instruction, including "
            "its tool loop."
        ),
        "algorithm": (
            "Among the session's last eight completed instructions that already "
            "reached the requests spent in this instruction, take the median "
            "remaining requests and shrink toward the default remaining, default "
            "5 with weight 4. If every observed instruction ended by now, "
            "remaining is 1."
        ),
        "apply": "when_session_policy_apply",
        "use": (
            "Session policy prices an instruction as remaining_steps times the "
            "step's token prices. Observe mode records the same number without "
            "changing the route."
        ),
        "consumer": "session_policy",
    },
    {
        "name": "remaining_turns",
        "horizon": "task",
        "predicts": "How many user turns remain in the current task.",
        "algorithm": (
            "Replay prior groups by session and agent scope and counts user turns "
            "rather than tool-loop requests. It stores the expected total user "
            "turns and, for each turn index, the mean remaining turns among "
            "sessions that reached that turn. Live remaining uses the "
            "turn-conditioned prior when it has enough samples; otherwise it "
            "subtracts the current user-turn number from the expected total. If "
            "no accepted prior exists, use default_remaining_turns (3)."
        ),
        "apply": "always_for_cache_economics",
        "use": (
            "Protection cache economics multiplies per-turn savings by remaining_turns "
            "and compares that with the prefix rewrite cost."
        ),
        "consumer": "protection_cache_economics",
    },
    {
        "name": "remaining_tokens",
        "horizon": "task",
        "predicts": (
            "Output tokens still expected after this call, for the current "
            "instruction or task."
        ),
        "algorithm": "remaining_steps times next_output_tokens when both are present.",
        "apply": "never",
        "use": (
            "Record for budget analysis. Live spend limits keep using measured "
            "usage and configured reserves."
        ),
        "consumer": "observe",
    },
    {
        "name": "program_forecast",
        "horizon": "next_call",
        "predicts": "Backend forecasts for Programs that already exist.",
        "algorithm": (
            "Read from the serving backend. These values describe running "
            "Programs, not the new request."
        ),
        "apply": "never",
        "use": (
            "Keep as analysis evidence. Do not rank a new request or set its "
            "token budget from them."
        ),
        "consumer": "analysis",
    },
]


def catalog() -> list[dict]:
    """Return a copy of the published prediction contract."""
    return [dict(item) for item in CATALOG]


def spec_by_name(name: str) -> dict | None:
    for item in CATALOG:
        if item["name"] == name:
            return dict(item)
    return None
