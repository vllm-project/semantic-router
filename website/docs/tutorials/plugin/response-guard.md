---
title: Response Guard
description: response_guard is a route-local plugin that blocks or annotates the model's answer on the signals it is checked with.
---

# Response Guard

## Overview

`response_guard` is a route-local plugin that blocks or annotates the model's
answer on the signals it is checked with. Each rule names signals, as a
decision's rules do, and applies its action when its condition holds.

## Key Advantages

- One plugin for every check of an answer: jailbreak content in the output,
  claims the grounding context does not support, and any response-stage
  `systemone` question.
- Signals own their detectors and thresholds; a rule only names them, so one
  detection serves every rule that reads it.
- A condition on the request, such as a fact-check verdict, gates the costly
  checks of the answer: `AND` stops at its first false condition.

## What Problem Does It Solve?

Routing picks a model before it answers, so a decision cannot act on what the
model said. `response_guard` is the step after the answer: it reads the
response-stage signals over the answer and the request-stage ones over the
request, and refuses, flags or passes the answer accordingly. From each choice
of the answer it reads assistant text, refusals, and the name and arguments of
each function or custom tool call sent to the client. Reasoning and user-facing
reasoning summaries stay outside that projection.

Other client-visible output in a choice, such as generated images, audio,
files, and provider server-tool blocks, counts as unread. A response-stage rule with
`coverage: full` follows its `on_unscanned` policy when the readable text
leaves the rule undecided. A detected jailbreak or unsupported claim in
that text still matches. Jailbreak and safety rules with `best_effort`
decide on the available text. A hallucination rule with unread output and
no decisive match stays unknown, so the guard applies `on_unknown`.
An answer made entirely of unread output takes the policy path without a
detector call.

## When to Use

- an answer that carries jailbreak content must not reach the client
- a grounded or tool-backed route should flag answers its context does not
  support
- a route needs a recorded verdict on its answers without changing them

## Configuration

Declare the signals under `recipes[].signals` and add the plugin under
`recipes[].decisions[].plugins`:

```yaml
recipes:
  - name: default
    signals:
      jailbreak:
        - name: unsafe_completion
          stage: response
          predicate: {gte: 0.9}
      fact_check:
        - name: needs_fact_check
          description: Prompts whose answers are worth checking against their context.
      hallucination:
        - name: ungrounded_claims
          description: Answers with claims their grounding context does not support.
    decisions:
      - name: grounded_support
        # ...rules, modelRefs...
        plugins:
          - type: response_guard
            configuration:
              rules:
                - when: {type: jailbreak, name: unsafe_completion}
                  action: block
                - when:
                    operator: AND
                    conditions:
                      - {type: fact_check, name: needs_fact_check}
                      - {type: hallucination, name: ungrounded_claims}
                  action: annotate
                  details: true
              on_unknown: annotate
```

| Field | Meaning |
|---|---|
| `rules[].when` | A condition tree over named signals, as in `decisions[].rules`. Jailbreak, safety and `systemone` rules with `stage: response`, and every hallucination and refusal rule, read the answer; every other signal reads the request. `on_error` and `on_unknown` are not accepted on its nodes: the guard's `on_unknown` decides. |
| `rules[].action` | `block` refuses the answer: with HTTP 400, an `invalid_request_error` with code `response_blocked` in the client's protocol, or, for a streamed answer, with the block's message as the answer the stream ends with; `annotate` delivers it with the rule's warning codes in `x-vsr-warnings`; `none` only records the outcome. |
| `rules[].details` | With `annotate`, also writes a note at the head of the answer. The hallucination note names the unsupported spans. |
| `on_unknown` | What a rule does when a response-stage signal it reads could not be read: the detector failed or timed out, the answer had no text, it carried output that is not text and the rule must read the whole answer, or there was no grounding context to check it against. `block`, `annotate` (the default) or `none`. |
| `hold_stream` | Hold a streamed answer until the guard has read all of it, so an annotate-only guard's codes reach `x-vsr-warnings`. Costs time to first token; default `false` keeps true streaming. See [Streamed Answers](#streamed-answers). |
| `enabled` | `false` turns off the guard a decision inherits from `global.plugins` or its recipe's plugins; `rules` is then not required. |

Rules are read in order, and the first rule that blocks ends the read. A
response-stage signal is evaluated only when a rule reaches it, and once per
answer however many rules read it. An answer with several choices (Chat `n`
above 1, or a `ratings` decision) is read choice by choice, so the signals are
evaluated once per choice: the first choice a rule blocks refuses them all,
and every choice's warnings and notes apply to the whole answer. Router Replay
marks an outcome on a later choice with its `choice` index. A request for a
concrete model bypasses the recipe's signals, so it runs no guard, not even one
in `global.plugins`.

The warning codes a rule adds are `hallucination` (`unverified_factual` when
the answer could not be checked), `response_jailbreak`, and `response_guard`
for any other rule, one for each response-stage signal among the conditions
that matched, or among all of them when the rule could not be decided. A
blocked answer is replaced with a message that names what was found, never
that a check failed. An answer that was not streamed is refused with a `400`,
as a provider's content filter answers and as a
[blocking `fast_response`](./fast-response#block-a-request) refuses a request:
Claude Code re-runs its `apiKeyHelper` and retries a `401` or `403` up to ten
times, and shows a `403` as a failed login.

The grounding context is the documents and memories the
[context plugin](./context.md) injected, in either injection mode, and the
text from the tool results projected for the backend that answered the
request. A rule that reads `input.context` with `coverage: full` applies
`on_unscanned` when the grounding projection omits tool-result content, even
if the model read all the supplied text. If the omission leaves no readable
grounding, the Router applies the policy without a model call.

`POST /api/v1/plugins/response_guard/preview` reads an active binding's guard
over a supplied question, context and answer; `mode: probe` asks the
configured models, without generation or persistence.

A configuration that still uses the `response_jailbreak` or `hallucination`
plugin fails at load with a one-line hint, and `vllm-sr config migrate`
rewrites it as `response_guard` rules over the signals those plugins checked.

See complete examples:
[`config/fragments/plugin/response-guard/strict.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/plugin/response-guard/strict.yaml)
and
[`config/fragments/plugin/response-guard/grounded-answers.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/plugin/response-guard/grounded-answers.yaml).

## Streamed Answers

A guard that can refuse or rewrite an answer (a `block` rule, an `annotate`
rule with `details`, or `on_unknown: block`), or any guard that opts in with
`hold_stream: true`, applies to streamed answers too.
When the client of such a decision asks for a stream (`stream: true` on Chat
Completions, Responses or Messages), the Router holds the model's stream
until it ends and the guard has read the whole answer. The client then
receives one of:

- the events as the model streamed them, usage chunk and terminal event
  included, with the guard's codes in `x-vsr-warnings`;
- the answer's events with the guard's note at its head, for a rule with
  `details`;
- for a blocked answer, the block's message as the answer, in a stream that
  ends the way a finished answer does (`end_turn` on Messages, `stop` on
  Chat, `response.completed` on Responses) and the ids a model's answer has
  there, as a [blocking `fast_response`](./fast-response#block-a-request)
  answers, with `x-vsr-response-path: blocked`, standalone and behind Envoy. A stream that fails does not end an
  agent harness's turn: given the protocol's stream error, Claude Code
  2.1.325 sends the request eight times in all, falling back to requests that
  do not stream, and Codex 0.166.0 reconnects five times, and each try calls
  the model again. Given the answer, Claude Code, Codex 0.166.0 and Pi 1.5.2
  call the model once, show the message as the reply, and send the next prompt
  as a turn of its own. The answer reports the usage of the model call it
  replaces: that call ran and is paid for, and a harness counts the usage it
  is told in its cost and context. The usage is the model's whole answer,
  though the client receives only the message. Router Replay records the
  call's cost either way. With `store` on, the Responses object a
  `previous_response_id` continues from holds the message, not the blocked
  answer;
- the protocol's stream error (a Chat `error` chunk, a Responses
  `response.failed` event or a Messages `error` event) when a deployment the
  guard asks takes the delegated credential and the request carries none: a
  buffered answer is refused with `401`, and the stream error carries that
  refusal.

The refused answer never reaches the client, so the history a harness sends
with its next prompt holds the prompt and the block's message, not the
answer. The next request is routed by its own newest turn; see
[Later Requests Carry the Blocked Prompt](./fast-response#later-requests-carry-the-blocked-prompt).

Behind Envoy the Router asks for the response body buffered for these
requests only, and Envoy holds the response headers with the body, so the
headers the guard sets, such as `x-vsr-warnings` and `x-vsr-response-path`,
reach the client; standalone, it buffers the body itself. The cost is time to
first token: nothing reaches the client before the model has finished, so a
long answer must fit the idle timeouts of the client and of any proxy. A held
answer is bounded at 64 MiB, the size the Router accepts for any model
response, and Envoy's own buffer limit applies before it. A larger answer is
blocked unread, with a message that says so as the answer, and a stream that
ends without a complete answer sends only its failure: nothing the guard has
not read reaches the client. This applies to every held stream, including one
held only because of `hold_stream: true`: even an annotate-only guard gets the
blocked answer when the answer exceeds the hold bound, because the Router
cannot deliver a code it has not finished reading. A guard that opts into the
hold therefore trades a time-to-first-token cost and this all-or-nothing bound
for its codes in `x-vsr-warnings`.

A guard whose rules only `annotate` without `details` or record (`none`)
keeps true streaming by default. The client receives the answer as it is
generated; the guard reads it once the stream ends and records the outcome in
[Router Replay](./router-replay), but its codes cannot reach
`x-vsr-warnings`, which left with the first token. Set `hold_stream: true` on
such a guard to hold its streamed answers as described above: the client then
gets the model's events with the guard's codes in `x-vsr-warnings`, at the
cost of time to first token and the same bounds (64 MiB, idle timeouts,
Envoy's buffer limit), including the refusal of an answer over the bound. The
opt-in changes no other guard and leaves the default unchanged.

Router Replay records the outcomes of a streamed answer with `stream:
buffered` or `stream: unbuffered`. `x-vsr-trace` carries the guard's outcome
as `response_guard`, with `buffered` for a held stream, and
`llm_response_guard_buffered_total` counts held streams by decision and
outcome: `passed`, `annotated`, `blocked`, `over_limit` or `incomplete`.

## Cached Answers

A [`response_cache`](./response-cache.md) on the same decision stores only the
answers the guard released: never a blocked answer, or one flagged only in
`x-vsr-warnings`. A cache hit is answered without calling the model, so the
guard does not run on it. An exact hit is the same request, so the guard's
verdict on it still holds. A semantic hit serves the answer the guard released
for a similar earlier request, without evaluating the guard's conditions on the
new request, such as a `keyword` or `fact_check` condition. Where that matters,
use `mode: exact` for that decision's cache.

A tool-call-only reply has no text block for an inline note. With `annotate`
and `details: true`, the router delivers the warning in `x-vsr-warnings` and
skips the cache write.

Changing the guard or upgrading its evaluation starts the decision's cache fresh.
This applies to changes in tool-call argument inspection, reading every
choice, and coverage of assistant output and grounding. After changing a signal the guard reads, such
as a jailbreak rule's `predicate`, set a new `revision.policy_revision` in the
decision's `response_cache` configuration.
See [With a response guard](./response-cache.md#with-a-response-guard).
