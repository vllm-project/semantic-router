"""Prepare workload calls consistently in review and dispatch."""

from .call_budget import reserve_call
from .contracts import validate_request_params
from .transport import effective_request


def prepare_call(target, request, limits):
    sampling = {
        k: request[k]
        for k in ("temperature", "top_p", "seed", "stop")
        if request.get(k) is not None
    }
    cap = request.get(
        "max_completion_tokens", request.get("max_tokens", limits["max_output_tokens"])
    )
    if cap is None:
        cap = request.get("max_tokens") or limits["max_output_tokens"]
    if type(cap) is not int or cap <= 0:
        raise ValueError("Invalid captured output limit")
    sampling["max_tokens"] = min(cap, limits["max_output_tokens"])
    overrides = target.get("request_params", {})
    validate_request_params(overrides, limits, "Target generation settings")
    validate_request_params(
        {**sampling, **overrides}, limits, "Effective generation settings"
    )
    extras = (
        {"response_format": request["response_format"]}
        if request.get("response_format")
        else None
    )
    body = effective_request(target, request["messages"], sampling, extras)
    reservation = (
        reserve_call(target, body, limits, output_tokens=body["max_tokens"])
        if limits["max_cost_usd"] is not None
        else None
    )
    return sampling, extras, body, reservation
