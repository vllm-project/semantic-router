"""Turn on the router's own shadow dispatch so replay holds other models' outcomes.

The router can run a bounded, sampled copy of a request on other models and
store the result in the replay record (``router_replay.shadow``). That is the
exploration the learner needs: without it only the served model is ever
observed. This module only declares it in the recipe; the router does the work,
within its own concurrency, token and cost budgets.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from typing import Any


def ensure_exploration(
    doc: dict[str, Any],
    models: Iterable[str],
    *,
    rate: float = 0.1,
    max_cost: float | None = None,
    capture: bool = False,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Add (or refresh) a shadow block on every decision of the first recipe.

    ``capture`` keeps the shadow answers' text so a grader can read them; it
    also keeps the primary request and response, so it is opt-in.
    """
    out = copy.deepcopy(doc)
    models = sorted(set(models))
    recs = out.get("recipes") or []
    if not recs or rate <= 0 or len(models) < 2:
        return out
    shadow: dict[str, Any] = {"models": models, "sample_rate": float(rate)}
    budget: dict[str, Any] = {}
    if max_cost is not None:
        budget["max_estimated_cost"] = float(max_cost)
    if max_tokens is not None:
        budget["max_estimated_tokens"] = int(max_tokens)
    if budget:
        shadow["budget"] = budget
    if capture:
        shadow["capture"] = {"enabled": True}
    # Management API: router_replay shadow only on single-model provider dispatch.
    # Executor algorithms (escalate, remom, ...) reject the plugin at validate time.
    _SHADOW_OK = {"", "static"}
    for dec in recs[0].get("decisions") or []:
        algo = dec.get("algorithm") or {}
        atype = str(algo.get("type") or "")
        if atype and atype not in _SHADOW_OK:
            # Drop any prior incompatible shadow so management validation passes.
            dec["plugins"] = [
                p for p in dec.get("plugins") or [] if p.get("type") != "router_replay"
            ]
            continue
        plugins = [
            p for p in dec.get("plugins") or [] if p.get("type") != "router_replay"
        ]
        cfg: dict[str, Any] = {"enabled": True, "shadow": shadow}
        if capture:
            cfg.update(
                {
                    "prompt_capture": "raw",
                    "capture_request_body": True,
                    "capture_response_body": True,
                }
            )
        plugins.append({"type": "router_replay", "configuration": cfg})
        dec["plugins"] = plugins
    return out
