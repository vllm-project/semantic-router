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

## Keep a prompt cached while tools run

Anthropic keeps a cached prompt for five minutes from the last time it read it.
An agent sends its next request when its tools end, so after a build, a test
suite or a subagent that ran for longer, the provider holds nothing of the
conversation any more. That request then writes all of it again, at more than
ten times the price of a read, and waits for it. For a model with `keep_warm`,
the Router reads the prompt again itself shortly before the five minutes end:

```yaml
providers:
  models:
    - name: claude-sonnet
      api_format: messages
      prompt_cache:
        automatic: true
        keep_warm:
          enabled: true
          max_reads: 4               # optional: 4 is the default, 12 the most
          min_prompt_tokens: 20000   # optional: 20000 is the default
```

- **When it reads:** 4 minutes 30 seconds after the provider last read the
  prompt, only when the answer ended by asking for tools, and up to
  `max_reads` times after one answer. Four reads cover a tool that runs for 23
  minutes.
- **What it sends:** the request as the provider was last sent it, with
  `max_tokens: 0` and no stream, so the provider reads the prompt and generates
  nothing. It costs a cache read of the prompt. A request that must produce
  output, for a required tool or an output format, generates one token.
- **When it stops:** at the agent's next request, whichever Router serves it when
  the Routers share a
  [session state store](../learning/protection.md); after `max_reads` reads; and
  when a read fails or finds that the provider had dropped the prompt. A
  subagent's requests do not stop the reads of the agent that waits for it.
- **What it leaves alone:** a prompt with fewer than `min_prompt_tokens` cached,
  one with a one-hour breakpoint, a request with an extended-thinking budget
  (`thinking.type: enabled`), which cannot leave out its output, and an answer
  that ended its turn, since the user may never come back to it.
- **What it tells routing:** the session's prompt counts as read at that time,
  so [cache economics and the session policy](../learning/protection.md) price a
  move away from the model as leaving a warm cache.

It works with the client's own breakpoints as well as the Router's, with or
without `automatic`. To send the prompt again, the Router holds the request and
the credential it was sent with in memory until the reads end, and presents that
credential again, so the reads are billed to whoever the request was. They count
toward no rate limit or spend budget of the Router.

A break-even is easy to work out from a model's prices. Where a read costs a
tenth of the input price and a write 1.25 times it, one read is worth making
when more than 9 in 100 of them save a write.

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

The reads of `keep_warm` count in `llm_prompt_cache_warm_reads_total{model,result}`
with `result` `kept` when the provider still held the prompt, `rewritten` when it
had dropped it and wrote it again, or `failed`. Their cost adds to
`llm_model_cost_total`. In Router Replay, the record of the request whose prompt
was read again gets one outcome for each read, with `source:
prompt_cache_keep_warm`, the same `verdict`, and the read's tokens and cost in its
metadata; the record's own cost stays the request's.

See a complete example:
[`config/fragments/plugin/prompt-cache/anthropic-agent.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/plugin/prompt-cache/anthropic-agent.yaml).
