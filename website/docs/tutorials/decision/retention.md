# Retention

## Overview

A decision's `retention` attribute adds bounded state-handling instructions to
the decision. It can skip a response-cache write, shorten that write's lifetime,
keep the current model of a conversation or session, move the conversation up
or down a ladder of models from that model, or emit a prefix-retention hint.

Retention is a decision attribute, not a signal, algorithm, or plugin. It
replaces the `emits` list, whose only kind was retention; a configuration that
still writes `emits` fails to load, and `vllm-sr config migrate` rewrites it.

## Key Advantages

- Keeps state-handling intent next to the route that produces it.
- Uses typed, bounded fields instead of ad hoc headers.
- Makes cache and session side effects visible in routing diagnostics.

## What Problem Does It Solve?

Some responses are private, short-lived, or valuable to a continuing session.
Keeping that policy beside the decision makes it reviewable and prevents broad
cache or affinity defaults from applying blindly.

## When to Use

Use retention when a matched route needs one of these side effects:

- do not write this response to the response cache
- apply a shorter cache lifetime for this response
- keep the current model when the turn continues the previous one
- move one rung up or down from the current model, for example after the user
  says the last answer was wrong
- tell the inference pool that prompt-prefix retention is preferred

Do not use retention to match traffic, authorize a caller, redact content, or
configure a storage backend.

## Configuration

```yaml
recipes:
  - name: default
    decisions:
      - name: sensitive-turn
        description: Drop retained state for sensitive turns.
        priority: 200
        rules:
          operator: AND
          conditions:
            - type: pii
              name: restricted_pii
        modelRefs:
          - model: private-model
        retention:
          drop: true
```

The equivalent DSL is:

```dsl
ROUTE sensitive-turn {
  PRIORITY 200
  WHEN pii("restricted_pii")
  MODEL "private-model"
  RETENTION {
    drop: true
  }
}
```

## Fields and Runtime Effect

| Field | Effect | Important limit |
|---|---|---|
| `drop: true` | Skips the response-cache write for the matched decision | It does not prevent a cache read earlier in the same request |
| `ttl_turns` | Shortens the response-cache entry lifetime to at most `ttl_turns` turns, using the Router's turn-to-time mapping; a shorter `ttl_seconds` (the plugin's, else the store's) or caller `ttl` still applies, and a `0` from either still stores nothing | It is a cache TTL hint, not durable conversation retention |
| `keep_current_model: true` | [Protection](../learning/protection) keeps the model its key holds for the conversation or session, under either scope, even when the decision lists another candidate first, and after the idle timeout or a release | It needs protection identity in `apply` mode and a held model that is one of the decision's candidates; a qualified rescue can still move it |
| `prefer_prefix_retention: true` | Reported as `prefer_prefix` in the `retention` member of `x-vsr-trace` | The Router does not itself manage a provider's KV-cache eviction |
| `move: up`, `down` or `keep` | Routes to the rung of the decision's ladder above, below or at the model protection holds; see [Move along a ladder](#move-along-a-ladder) | It needs a held model on the ladder; otherwise the decision does not apply |

`drop: true` and a positive `ttl_turns` cannot be set together, nor `move`
and `keep_current_model: true`. A decision can emit only one retention
directive. Explicit values are reported in the `retention` member of
`x-vsr-trace` and in routing diagnostics.

## Move Along a Ladder

`modelRefs[].rung` places each model of a decision on a ladder, lowest first.
The models of one rung are one step: the first is its primary and the others,
in order, its failover. A model alone on its rung fails over to the nearest
rungs instead: the one above first, then the one below. A second vendor's top
model can sit on its own rung above the top one. A request a move takes up the
ladder fails over on a server error, or an error reply with an empty body, even
when the decision's `fallback.retryable_status_codes` does not list the status:
an escalation that fails would otherwise hand the stronger model's error to the
client. A refusal of the caller's credential (401, 403) or rate (429) still
follows the policy. A kept or moved request that fails over holds the model
that answered for the rest of its instruction, and the next instruction starts
again from the step its decision routes to.

```yaml
      - name: escalate
        description: The last answer failed, so move one rung up.
        priority: 230
        rules:
          operator: AND
          conditions:
            - type: user_feedback
              name: wrong_answer
        modelRefs:
          - {model: fast-a, rung: 0}
          - {model: fast-b, rung: 0}
          - {model: strong-a, rung: 1}
          - {model: strong-b, rung: 1}
          - {model: frontier, rung: 2}
        retention:
          move: up
```

The equivalent DSL is:

```dsl
ROUTE escalate {
  PRIORITY 230
  WHEN user_feedback("wrong_answer")
  MODEL "fast-a" (rung = 0), "fast-b" (rung = 0), "strong-a" (rung = 1), "strong-b" (rung = 1), "frontier" (rung = 2)
  RETENTION {
    move: up
  }
}
```

A move starts from the model [protection](../learning/protection) holds for
the conversation or session:

- `up` routes to the next rung above the held model's rung, `down` to the next
  rung below, and `keep` to its own rung with the held model first. At the
  ladder's ends `up` and `down` stay on the held model.
- When protection holds no model, or the held model is not on the ladder, the
  decision does not apply: the next decision the same signals match routes
  the request, with no further decision-model call.
- `up` and `down` do not apply inside an active tool loop, or to a request
  that continues provider state (`previous_response_id`) only the held model
  can read; `keep` does.
- A move whose target rung has no model that can serve the request (its
  context window, capabilities or candidate requirements) does not apply.

The move is protection's action: `move_up` or `move_down`, or `hold_current`
when the rung does not change, with reason `retention_move`, in Replay and the
`learning` member of `x-vsr-trace`. The `retention` member reports
`move=up|down|keep`.

A decision that moves lists its models with their rungs and has no
`algorithm`, route action or fast response; `up` and `down` need two rungs or
more, and a model is on a ladder once. A `rung` on a decision without `move`
fails to load.

## Backend Acknowledgement

The Router records a versioned, provider-neutral retention receipt in Replay
diagnostics and telemetry. The receipt keeps the requested directive separate
from the adapter lifecycle: `translated`, `acknowledged`, and `observed` mean
that the corresponding adapter step returned that result. A backend without a
versioned retention adapter is recorded as `unsupported`; the Router does not
infer enforcement from a successful request or response.

The first contract is intentionally adapter-only. It provides deterministic
fake-adapter coverage and an explicit no-op result while provider-specific
integrations are evaluated separately.

## Data and Security

The directive carries policy metadata, not prompt or response content. The
cache, session, replay, and provider surfaces it influences still need their
own authentication, encryption, tenant isolation, and retention settings.

Validate the complete recipe before deployment so incompatible retention
settings fail before traffic reaches the Router.
