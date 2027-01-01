---
title: Retention
description: A decision's retention attribute adds bounded state-handling instructions to the decision.
---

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
| `keep_current_model: true` | [Protection](../learning/protection) keeps the model its key holds for the conversation or session, at the reasoning effort it holds, under either scope, even when the decision lists another candidate first or lists the model at another effort, and after the idle timeout or a release | It needs protection identity in `apply` mode and a held model that is one of the decision's candidates; a qualified rescue can still move it |
| `prefer_prefix_retention: true` | Reported as `prefer_prefix` in the `retention` member of `x-vsr-trace` | The Router does not itself manage a provider's KV-cache eviction |
| `move: up`, `down`, `keep` or `next_model` | Routes to the step of the decision's ladder above, below or at the step protection holds, or to the next model; see [Move along a ladder](#move-along-a-ladder) | It needs a held model on the ladder; otherwise the decision does not apply |

`drop: true` and a positive `ttl_turns` cannot be set together, nor `move`
and `keep_current_model: true`. A decision can emit only one retention
directive. Explicit values are reported in the `retention` member of
`x-vsr-trace` and in routing diagnostics.

## Move Along a Ladder

`modelRefs[].rung` places each step of a decision on a ladder, lowest first.
A step is a model at a reasoning setting: a ladder can list one model on
several rungs at different `reasoning_effort` values, so a step up raises the
effort on the model the session holds before a later step changes the model.
The steps of one rung are one step: the first is its primary and the other
models, in order, its failover. A step alone on its rung fails over to the
nearest rungs that hold another model instead: the one above first, then the
one below. The same model at another effort is never a failover. A second
vendor's top model can sit on its own rung above the top one. A request a move
takes up the ladder fails over on a server error, or an error reply with an
empty body, even when the decision's `fallback.retryable_status_codes` does not
list the status: an escalation that fails would otherwise hand the stronger
model's error to the client. A refusal of the caller's credential (401, 403)
or rate (429) still follows the policy. A kept or moved request that fails
over holds the model that answered for the rest of its instruction, and the
next instruction starts again from the step its decision routes to.

```yaml
      - name: escalate
        description: The last answer failed, so move one step up.
        priority: 230
        rules:
          operator: AND
          conditions:
            - type: user_feedback
              name: wrong_answer
        modelRefs:
          - {model: fast, use_reasoning: true, reasoning_effort: medium, rung: 0}
          - {model: strong-a, use_reasoning: true, reasoning_effort: medium, rung: 1}
          - {model: strong-b, use_reasoning: true, reasoning_effort: medium, rung: 1}
          - {model: strong-a, use_reasoning: true, reasoning_effort: high, rung: 2}
          - {model: frontier, use_reasoning: true, reasoning_effort: high, rung: 3}
          - {model: frontier-b, use_reasoning: true, reasoning_effort: high, rung: 4}
        retention:
          move: up
```

The equivalent DSL is:

```dsl
ROUTE escalate {
  PRIORITY 230
  WHEN user_feedback("wrong_answer")
  MODEL "fast" (reasoning = true, effort = "medium", rung = 0),
        "strong-a" (reasoning = true, effort = "medium", rung = 1),
        "strong-b" (reasoning = true, effort = "medium", rung = 1),
        "strong-a" (reasoning = true, effort = "high", rung = 2),
        "frontier" (reasoning = true, effort = "high", rung = 3),
        "frontier-b" (reasoning = true, effort = "high", rung = 4)
  RETENTION {
    move: up
  }
}
```

A move starts from the step [protection](../learning/protection) holds for
the conversation or session, the model and the effort its request was sent
with:

| Move | Routes to | At the ladder's end |
| --- | --- | --- |
| `up` | The next rung above: the same model at its next listed effort, then the next model | Past the top rung, the top model at the next effort its reasoning family accepts, up to its highest; then it stays |
| `down` | The next rung below: the same model at its next lower listed effort, then the model below | Past the bottom rung, the bottom model at the next lower effort it accepts; reasoning is never turned off |
| `keep` | The held step: the held model at the held effort, with its rung's other models as its failover | |
| `next_model` | The nearest rung above that holds another model, at the first step the ladder lists for it | At the top, the nearest rung below that holds another model, such as the other vendor's top model; with none, it stays |

- **A step the ladder does not list.** A held effort the ladder does not list
  for the held model, such as the `low` a fresh decision chose, sits just above
  the model's nearest listed effort below it or, with none below, just below
  its nearest listed effort above it. `up` and `down` go to the nearest rung
  above or below that place: from `low` under the model's lowest listed
  effort, `medium`, `up` goes to the model at `medium` and `down` to the rung
  below `medium`. `keep` and a held tool turn keep the step as it is.
- **A model without effort control is one step.** A model without a reasoning
  family is one step wherever the ladder lists it: `up` goes past its highest
  rung, `down` past its lowest.
- **Efforts a model accepts.** A move past the ladder's ends takes only the
  levels the model's reasoning family lists and every provider binding of the
  model takes: a family of `low`, `medium` and `xhigh` goes from `medium` to
  `xhigh`.
- When protection holds no model, or the held model is not on the ladder, the
  decision does not apply: the next decision the same signals match routes
  the request, with no further decision-model call.
- **An agent's calls on its own conversation.** Claude Code asks for a line on
  what a subagent is doing, or what the user may say next, on a copy of the
  agent's own request. Such an `auxiliary` request, with the agent's tools on
  the agent's conversation, moves from the step protection holds for the
  agent: with `move: keep` it reads the prompt the provider has cached for the
  agent, which another model or effort would write again. It sets nothing for
  the agent. An auxiliary request without tools, such as a session title, moves
  from what its own class holds.
- `up`, `down` and `next_model` do not apply inside an active tool loop, nor
  one that changes the model to a request that continues provider state
  (`previous_response_id`) only the held model can read; `keep` does.
- A move whose target rung has no model that can serve the request (its
  context window, capabilities or candidate requirements) does not apply.
- `keep_current_model: true` on a decision without a ladder also keeps the
  held effort: the held model's refs on the decision stand for the held step.

The move is protection's action: `move_up` or `move_down`, or `hold_current`
when the step does not change, with reason `retention_move`, in Replay and the
`learning` member of `x-vsr-trace`. The session-scope hold of protection does
not keep a move from its step. The `retention` member reports
`move=up|down|keep|next_model`. Every response under protection names what the
request did in `x-vsr-ladder-move`: `effort_up`, `effort_down`, `model_up`,
`model_down`, `keep`, `end` (a move that could go no further), `hold` (a held
tool turn, or a held turn the agent's harness wrote), `handoff` and `return` (a
[planned handoff](../learning/protection.md#hand-the-rest-of-a-tool-loop-over) and its way back)
or `fresh`;
`x-vsr-selected-reasoning-effort` names the effort it was sent with, and Router
Replay records both as `ladder_move` and `reasoning_effort`.

A decision that moves lists its models with their rungs and has no
`algorithm`, route action or fast response; `up` and `down` need two rungs or
more, and a model is on a ladder once at each reasoning setting. A `rung` on a
decision without `move` fails to load. `next_model` on a ladder of one model
loads with a warning and never moves.

## Backend Acknowledgement

The Router records a versioned, provider-neutral retention receipt in Replay
diagnostics and telemetry. The receipt keeps the requested directive separate
from the adapter lifecycle: `translated`, `acknowledged`, and `observed` mean
that the corresponding adapter step returned that result. A backend without a
versioned retention adapter is recorded as `unsupported`; the Router does not
infer enforcement from a successful request or response.

An embedding can install `OpenAIRouter.RetentionAdapters` before serving.
Leave the table empty to keep backend retention disabled. Each entry binds
the resolved endpoint name, address and backend model to a
`retention.Binding`. The deployment supplies the expected backend and exact
version independently of the adapter. Pin only homogeneous targets. On a
rollout, remove a binding until all replicas at the address match.

The Router checks the advertised capability on each admitted OpenAI Chat
attempt, including retries and fallbacks. A missing binding or a version
mismatch leaves the request unchanged. Translation and acknowledgement must
agree on the capability and actions. Only the translated subset of a
directive is eligible for acknowledgement. An unavailable observation
leaves the receipt at `acknowledged`. A request-only adapter stops at
`translated`, even on HTTP 200. See `RouteDiagnostics.retention` in Replay.

Request hints need an authenticated principal, an explicit trusted session
and `USER_SCOPE_NAMESPACE_SECRET`. The Router scopes the opaque session to
the principal, recipe, endpoint, model and original session. Session keys
stay out of the receipt. Looper and multi-pass structured output calls are
excluded. These bindings are a Go integration point, with no new recipe keys.

## Data and Security

The directive carries policy metadata, not prompt or response content. The
cache, session, replay, and provider surfaces it influences still need their
own authentication, encryption, tenant isolation, and retention settings.

Validate the complete recipe before deployment so incompatible retention
settings fail before traffic reaches the Router.
