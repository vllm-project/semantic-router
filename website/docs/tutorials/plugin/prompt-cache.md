---
title: Prompt Cache
description: prompt_cache is a route-local plugin that inserts Anthropic prompt-cache breakpoints on a matched route.
---

# Prompt Cache

## Overview

`prompt_cache` is a route-local plugin that inserts Anthropic prompt-cache
breakpoints on a matched route. It never claims a cache hit or reports
savings; it only asks the provider to consider caching the marked content.

## Key Advantages

- Keeps cache-breakpoint policy attached to the route that benefits from it,
  instead of requiring every caller to manage markers itself.
- Never overrides a caller that already manages its own markers.
- Disabled by default, so enabling it on one route cannot change behavior on
  any other route.

## What Problem Does It Solve?

Anthropic supports explicit cache breakpoints on reusable prompt blocks.
Clients using a neutral request format cannot place those Anthropic-specific
markers themselves. `prompt_cache` lets a route mark repeated instructions and
tool definitions without requiring each client to understand the Anthropic
wire format. It does not enable Anthropic's separate top-level automatic
caching mode.

## When to Use

- an Anthropic-backed route sends the same system instructions or tool
  definitions on most turns
- callers on the route do not already send their own `cache_control` markers
- the route can tolerate a fixed 5-minute or 1-hour cache lifetime

Skip it when the route's traffic already sets its own markers, or when the
selected model does not speak the Anthropic Messages wire format.

## Configuration

Add the plugin under `recipes[].decisions[].plugins`:

```yaml
plugins:
  - type: prompt_cache
    configuration:
      enabled: true
      ttl: 1h
      targets: [instructions, tools]
      on_unsupported: skip
```

`ttl` accepts `5m` (default) or `1h`, matching the two lifetimes Anthropic
supports. `targets` accepts `instructions`, `tools`, or both (default both).
`on_unsupported` controls what happens when the selected backend does not
speak the Anthropic Messages wire format: `skip` (default) leaves the request
unchanged, `reject` returns the typed error code
`prompt_cache_target_unsupported`.

## Marker placement

When enabled and the neutral request carries no caller-supplied cache marker
anywhere, the router deterministically adds at most one marker to the last
eligible text instruction block and at most one marker to the last eligible
tool, so a route can add at most two router-inserted markers per request. If
any caller-supplied marker already exists anywhere in the request, caller
intent wins: every existing marker is preserved and the router inserts none.
User messages, assistant messages, tool calls, and tool results are not
marked by this plugin.

Anthropic supports up to four explicit cache breakpoints per request. This
plugin deliberately stays well under that ceiling: it only targets the two
blocks most likely to be stable across turns, and it never adds a marker once
the caller has taken ownership of cache placement. See Anthropic's
[prompt caching documentation](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
for the full provider-side contract.

## A model's automatic breakpoints

Marking the instructions and tools caches what every turn repeats, but not
the conversation, which is most of an agent's prompt. A client that sends no
`cache_control`, as every Chat Completions and Responses client does, then
pays full input price for its whole history on every turn. For that, a model
can have the Router place breakpoints the way Claude Code places its own:

```yaml
providers:
  models:
    - name: claude-sonnet
      api_format: messages
      prompt_cache:
        automatic: true
        ttl: 5m   # optional: 5m (the default) or 1h
```

On a request for that model over Anthropic Messages that carries no
`cache_control`, the Router marks at most three blocks:

- **The end of the tools and system prompt:** the last system text, which the
  provider caches with the tools before it, or the last tool when there is no
  system prompt.
- **The end of the conversation:** the last block of the newest message that
  can carry a breakpoint: text, an image, a document, a tool call or a tool
  result, but not thinking.
- **The end of the previous user turn,** past the first turn: where the
  request before ended, so that request's cache is read however many blocks
  the newest turn added.

The switch belongs to the model, not a route: it applies to every request the
Router sends the model, whichever route chose it, fallbacks included. A model
with the switch takes over from a route's `prompt_cache` plugin: its
placement and `ttl` apply and the plugin adds nothing. A request whose client
placed any breakpoint keeps its own and gets none. The trace reports the
outcome as `prompt_cache` with `reason=automatic`. A model the Router reaches
over another API gets no breakpoints, and the Router warns with
`prompt_cache_not_messages` when it loads that configuration.

## Runtime order

Marker insertion runs after routing and after request, context, and tool
transformations, immediately before the request is encoded onto the Anthropic
wire format. It only ever touches the outgoing Anthropic-shaped request; it
never changes the neutral request that routing and other plugins evaluate. A
fallback attempt runs the same step for its candidate's wire format.

## Observability

Each evaluation records `llm_plugin_execution_total` with
`plugin_type=prompt_cache` and a `status` of `inserted`, `preserved`,
`skipped`, or `rejected`. With `x-vsr-debug: true` on the request, the same
outcome appears in the `prompt_cache` member of `x-vsr-trace`, with its
`reason` and its `inserted` and `preserved` marker counts; see
[VSR routing headers](../../api/headers).
No Router Replay persistence is part of this plugin.

See a complete example:
[`config/fragments/plugin/prompt-cache/anthropic-agent.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/plugin/prompt-cache/anthropic-agent.yaml).
