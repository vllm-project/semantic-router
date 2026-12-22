# Request Parameters

## Overview

`request_params` is a route-local plugin that validates and trims OpenAI Chat Completions request bodies before they are forwarded to backends.

## Key Advantages

- Caps expensive parameters (`max_tokens`, `n`) per route.
- Blocks sensitive parameters such as `logprobs` / `top_logprobs` for tiers that should not expose token distributions.
- Can remove a client `prompt_cache_key` with `blocked_params: [prompt_cache_key]` before backend dispatch.
- Can remove `min_p` and `logit_bias` with `blocked_params: [min_p, logit_bias]` when every backend of a route rejects them, as vLLM does with speculative decoding. To remove them for one model only, list them in [its `unsupported_capabilities`](../../installation/protocol-compatibility#sampling-controls-a-backend-rejects). An optional sampling control a backend's API cannot carry, such as `seed` toward Messages, needs neither: the Router [leaves it out for that backend](../../installation/protocol-compatibility#optional-sampling-controls).

## What Problem Does It Solve?

Model routing can restrict which backend serves a request, but clients can still amplify cost or extract logits via request parameters. This plugin enforces per-decision limits on the request body after a decision matches.

## When to Use

- a tier or route must not request logprobs or multiple completions
- you need a hard ceiling on `max_tokens` or `n` independent of client input

## Configuration

Add the plugin under `recipes[].decisions[].plugins`:

```yaml
plugins:
  - type: request_params
    configuration:
      blocked_params:
        - logprobs
        - top_logprobs
      max_tokens_limit: 500
      reasoning_budget_tokens: 256
      max_n: 1
```

In DSL, the same plugin can appear as:

```dsl
PLUGIN request_params {
  blocked_params: ["logprobs", "top_logprobs"]
  max_tokens_limit: 500
  reasoning_budget_tokens: 256
  max_n: 1
}
```

`max_tokens_limit` bounds the whole output, thinking included. When it lowers
`max_tokens` to or below an Anthropic `thinking.budget_tokens`, the budget drops
to one token below the cap. Anthropic needs a budget of at least 1024, so an
Anthropic route capped at 1024 or less still refuses a thinking budget.

On a vLLM Chat backend that supports thinking budgets, set
`reasoning_budget_tokens` to limit reasoning separately. The Router forwards
the smaller of this budget and the caller's as `thinking_token_budget`.
Use a positive integer below `max_tokens_limit` and omit it from
`blocked_params`. A smaller effective output limit leaves at least one token
for an answer. The budget does not guarantee that the answer will finish.

Omit this field to keep the existing request behavior. The Router adds no
budget to other providers or wire formats, or when thinking is disabled.
Caller-supplied budgets still follow the usual protocol translation policy.
To bound requests that omit an output limit, also set `default_max_tokens`.
Use separate decisions for workloads with different output needs.

`blocked_params` cannot include `stream`. The Router streams the answer exactly
when the client asks for a stream, so a configuration that lists it fails at
load.

This plugin enforces a bounded set of OpenAI Chat Completions fields. It is not
a general JSON-schema firewall and does not authorize a caller. The Router
already refuses a request field the client's wire format does not declare, so
the plugin has no `strip_unknown`: a configuration that still sets it fails at
load with a one-line hint, and `vllm-sr config migrate` deletes it. See a
complete example:
[`config/fragments/plugin/request-params/budget-tier.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/plugin/request-params/budget-tier.yaml).
