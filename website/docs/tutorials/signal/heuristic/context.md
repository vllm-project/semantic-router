---
title: Context Signal
description: context detects requests that need a larger effective context window. Define context rules under recipes[].signals.context.
---

# Context Signal

## Overview

`context` detects requests that need a larger effective context window. Define
context rules under `recipes[].signals.context`.

This family is heuristic: it routes from token-window requirements rather than classifier inference.

## Key Advantages

- Keeps long-context routing explicit instead of burying it in model defaults.
- Prevents short prompts from paying the cost of oversized context models.
- Reuses one context threshold across multiple decisions.
- Works well alongside domain or complexity signals.

## What Problem Does It Solve?

Two prompts can ask about the same topic but require very different context windows. If routing only looks at domain, long documents can land on models that truncate or fail.

`context` solves that by making context-window needs a first-class routing input.

## When to Use

Use `context` when:

- some routes need 32K, 128K, or larger context support
- long-document traffic should use a different model family
- you want short requests to stay on cheaper or faster models
- routing depends on context size rather than topic alone

## Configuration

```yaml
recipes:
  - name: default
    signals:
      context:
        - name: long_context
          min_tokens: 32K
          max_tokens: 256K
          description: Requests that need a larger effective context window.
```

Use `context` when the router should switch candidates based on prompt length or expected context demand.

## Range Semantics

Each rule is an inclusive token band: it matches when
`min_tokens <= token_count <= max_tokens`.

- Both limits are optional, but at least one must be set. A missing
  `min_tokens` means 0.
- Omit `max_tokens` to make the band open-ended. Every request at or above
  `min_tokens` matches, with no upper limit. Use this on the last band so
  overflow above your largest bounded band still carries a context signal.
- Setting `min_tokens` equal to `max_tokens` is an exact-match band for that
  one token count.
- Every matching rule is reported, in configuration order. Overlapping bands
  are allowed and both appear in the `signals` member of `x-vsr-trace` as `context:<name>`.
- Gaps and overlaps between bands are logged as warnings when the config
  loads. Requests inside a gap match no context rule.
- Validation rejects a rule with neither limit, unparsable, negative, or
  oversized values, and `min_tokens` above `max_tokens`. The Router, the `vllm-sr`
  CLI, and the Dashboard apply the same rules, so a band that passes
  `vllm-sr config validate` also loads in the Router.

Values accept `K` and `M` suffixes (`1.5K`, `0.5M`).

An unquoted limit is typed by the Router's YAML decoder before it is parsed,
following YAML 1.1 rules: `0123` is octal 83, `0x10` is 16, `1_000` is 1000,
and `1:30` is not a number. Quote a value to keep it literal, so `'0123'` is
123. The `vllm-sr` CLI applies the same typing, so its validation matches what
the Router loads from the forwarded file.

A limit may reference an environment variable, such as `${CTX_MIN}`. The
Router expands it when the config loads, so the CLI accepts that band with a
warning instead of checking it.

```yaml
recipes:
  - name: default
    signals:
      context:
        - name: short_context
          min_tokens: 0
          max_tokens: 8K
        - name: medium_context
          min_tokens: 8001
          max_tokens: 64K
        - name: long_context
          min_tokens: 64001
          description: Open-ended band; matches everything above 64K tokens.
```

Context bands are routing signals only. They do not change model
context-window limits, which the Router still enforces separately when it
filters candidates.

## Dependencies and Limitations

Token estimates depend on the request representation and are not a guarantee
that a backend accepts the resulting prompt. Prose starts at about four bytes
per token. An image sent inline as base64 PNG, JPEG, GIF or WebP counts about
one token per 28 by 28 pixels of its size, at least 4 and at most 16,384,
which is close to what the vision encoders of open models read; an image the
Router cannot size (a link, a file ID, another format) counts 8,192. A PDF sent
inline counts 3,000 tokens a page, for the page's text and its picture, and a
text file about one per four bytes; any other file, and a PDF whose pages the
Router cannot count, one per 16 bytes, at most 300,000. Encrypted reasoning,
which Codex sends back with every request, counts one per 12 bytes. A Claude's
signed thinking, which Claude Code sends back, counts one per 2.4 bytes of its
signature above 800: Anthropic counts the whole thought, however little of it
is shown. Both count whichever model gets the request, though only the one that
thought it can read them. The
Router then learns the ratio from provider-reported prompt
usage, but only from plain text: requests that reach the backend with at least
4 KiB of it, and without tools, tool results, media, such reasoning or an output
schema. An agent's compaction, which writes its session out as text, teaches
nothing either. On shorter requests
the chat-template overhead dominates the reported count. Keep model-card context windows
accurate and allow room for generated output. Before selection, the Router
removes decision candidates whose configured, positive context window is
smaller than the estimated request. Missing context metadata remains eligible
for backward compatibility; if every candidate has a known insufficient
window, the Router counts the request again without the estimate's reserves
for structured data and media, keeps the candidates that count fits, and
rejects the request only when it fits none of them instead of forwarding it to
an ineligible backend. The backend still checks the real length. See a complete example:
[`config/fragments/signal/context/long-context.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/context/long-context.yaml).
