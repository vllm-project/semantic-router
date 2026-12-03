# Retention

## Overview

A decision's `retention` attribute adds bounded state-handling instructions to
the decision. It can skip a response-cache write, shorten that write's lifetime,
keep the current model of a conversation or session, or emit a prefix-retention
hint.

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

`drop: true` and a positive `ttl_turns` cannot be set together. A decision can
emit only one retention directive. Explicit values are reported in the
`retention` member of `x-vsr-trace` and in routing diagnostics.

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
