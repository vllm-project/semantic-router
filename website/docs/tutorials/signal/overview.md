---
title: Signal
description: Signals turn facts about a request, such as its length, language, subject or risk, into names that routing decisions reuse.
---

# Signal

## Overview

Signals turn request facts into names that routing decisions can reuse. A
signal can identify a long prompt, a tool-heavy conversation, a language, a
subject area or a likely prompt-injection attempt; a decision then chooses
what to do when it matches.

Signals come in three layers:

- **The `systemone` primitive** asks the decision model a question you write
  in plain language.
- **Application signals** are eleven ready-made questions, each compiled
  into one `systemone` question of the Router's own
  ([presets](../../system-one/get-started/concepts#presets)).
- **Heuristic signals** are deterministic code: keywords, language, request
  shape, identity and metadata.

Use [Projections](../projection/overview) when you need to combine several
signals into a score, partition or routing band before a decision runs.

## Key Advantages

- Reuses one detector across many decisions.
- Keeps detection separate from route outcomes.
- Lets one route combine lexical, structural, policy and model-judged inputs.
- Makes configuration reviews easier: signal names are stable policy
  building blocks.

## What Problem Does It Solve?

Without a signal layer, every decision inlines its own detection. That
duplicates logic, makes route policies harder to audit, and mixes "what did we
detect?" with "what should we do?". Signals turn request understanding into a
named catalog that the rest of the routing graph composes.

## When to Use

Use signals when:

- more than one route needs the same detector;
- you want to mix detection methods in one decision tree;
- you need a clean boundary between detection, decisions, algorithms and
  plugins;
- you want to tune detection without rewriting route outcomes.

## Configuration

Signals live under `recipes[].signals`, one list per signal type:

```yaml
recipes:
  - name: default
    signals:
      keywords:
        - name: urgent_keywords
          operator: OR
          keywords: ["urgent", "asap"]
      domains:
        - name: math
          labels: [math]
      jailbreak:
        - name: prompt_attack
      systemone:
        - name: support_intent
          question:
            type: choice
            instructions: What does the user need?
            choices:
              - key: technical_support
                description: Installation, errors or troubleshooting
              - key: account_management
                description: Billing information or subscription changes
              - key: other
                description: Anything else
          labels: [technical_support]
    decisions:
      - name: urgent-support
        priority: 200
        rules:
          operator: AND
          conditions:
            - {type: systemone, name: support_intent}
            - {type: keyword, name: urgent_keywords}
        modelRefs:
          - model: support-model
```

A decision's condition names the rule by its condition type and name:
`{type: domain, name: math}`. Choose a signal by the kind of fact you need.

### The System One Primitive

| Signal | Condition type | Use it to |
| ------ | -------------- | --------- |
| [System One](./systemone) | `systemone` | ask the decision model your own `choice`, `noul`, `score`, `set` or `span` question |

### Application Signals

Each application signal asks one preset of the decision model, unless a
binding or the rule names another deployment. Rules take the preset's
canonical question and override only what their type allows.

| Signal | Condition type | Use it to |
| ------ | -------------- | --------- |
| [Domain](./application/domain) | `domain` | route on the request's subject area, one of 14 |
| [Fact Check](./application/fact-check) | `fact_check` | detect requests whose answer relies on facts that should be checked |
| [User Feedback](./application/user-feedback) | `user_feedback` | read what a turn says about the previous answer |
| [Jailbreak](./application/jailbreak) | `jailbreak` | detect prompt-injection and jailbreak attempts, in the request or the answer |
| [Safety](./application/safety) | `safety` | detect harmful content, optionally in named harm categories |
| [PII](./application/pii) | `pii` | locate personal data in the request |
| [Hallucination](./application/hallucination) | `hallucination` | find claims in the answer that its context does not support |
| [Refusal](./application/refusal) | `refusal` | detect answers that decline the request |
| [Turn Relation](./application/turn-relation) | `turn_relation` | tell a follow-up from a re-ask, a topic shift or a return |
| [Complexity](./application/complexity) | `complexity` | rate a request easy, medium or hard |
| [Modality](./application/modality) | `modality` | read which output the request asks for: text, an image, speech, video, ... |

### Heuristic Signals

These signals use explicit rules, request shape, identity or bounded
metadata. They ask no model.

| Signal | Condition type | Use it to |
| ------ | -------------- | --------- |
| [Agent](./heuristic/agent) | `agent` | route by the agent a request belongs to: main agent or subagent, harness and subagent type |
| [Authz](./heuristic/authz) | `authz` | route from trusted identity, role or tenant policy |
| [Context](./heuristic/context) | `context` | route by the request's estimated token count |
| [Conversation](./heuristic/conversation) | `conversation` | detect multi-turn, tool-heavy or agentic request structure |
| [Input Modality](./heuristic/input-modality) | `input_modality` | detect which input media (text, image, audio, video) are present |
| [Keyword](./heuristic/keyword) | `keyword` | match words, phrases, BM25 terms or n-grams, or count how often they occur |
| [Language](./heuristic/language) | `language` | route by detected request language |
| [Metadata](./heuristic/metadata) | `metadata` | use bounded, caller-provided application hints |

Keep these rules in mind:

- keep signals named and reusable;
- keep signals detection-only; routing outcomes belong in decisions;
- keep partitions and derived routing bands in `recipes[].projections`, not
  inside `recipes[].signals`;
- keep model choice in the decision's algorithm, and route-side behavior in
  its plugins.

## Choose the User Text Signals Read

Signals read the user's newest instruction: the last user message that has text
and that the agent's harness did not write itself. Harnesses send messages of
their own as user messages, often behind the instruction, such as DeepSeek
Harness's session reminder, OpenClaw's runtime context, a subagent's report or
Antigravity's notice of a background task. The Router
[knows them by their form](../learning/protection#hold-the-decision-on-tool-turns)
and reads past them. In a subagent's conversation the task its main agent sends
it is the instruction, also when it comes in the form of such a message. The
summary that a compacted conversation starts from is no instruction, but it
stays among the earlier turns that the next one goes on from. When the harness
wrote every user message, signals read the last one.

Other clients put text there that is not the user's question either, and
`global.router.routing_input` tells the Router to leave it out:

```yaml
global:
  router:
    routing_input:
      # A user message whose text matches one of these RE2 patterns is never
      # routing text.
      skip_user_messages_matching:
        - '^\[build status\]'
      # Spans between these literal markers are cut from the routing text.
      strip_blocks:
        - start: '<relevant-memories>'
          end: '</relevant-memories>'
        - start: '<recalled-memories>'
          end: '</recalled-memories>'
      # Matches of these RE2 patterns are cut from the routing text after the
      # blocks.
      strip_matching:
        - '^\[(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) \d{4}-\d{2}-\d{2} \d{2}:\d{2}[^\]]*\]\s*'
```

- **Messages of a client of your own.** A client that sends a status or its
  own metadata as a separate user message routes on it without a skip pattern,
  as the Router doesn't know its form.
- **Recalled memories.** OpenClaw memory plugins prepend recalled memories to
  the prompt on every turn: memory-lancedb-pro in `<relevant-memories>`, and
  mem0's plugin in `<relevant-memories>` or `<recalled-memories>`. Stripping
  them keeps the question in focus and spares the decision model from reading
  them.
- **Timestamps.** OpenClaw puts the time before every user message, such as
  `[Mon 2026-11-30 09:15 GMT+1]`. Cutting it leaves the user's words for the
  turn-relation and user-feedback questions, which compare one turn with the
  turns before it.

What a harness writes beside the user's words, in the same message, stays in
the routing text, such as Claude Code's `<system-reminder>` blocks before an
instruction. A strip block cuts it.

The routing text is the last user message that is not skipped, because its
harness wrote it or a pattern matches it, and still has text after stripping.
When no user message is left, every one skipped or stripped to nothing, the
routing text is the last one of the harness's that `routing_input` leaves text
of, or else the last user message with text: such a request is routed, never
refused. The Router logs `routing_input_fallback` when it was
`routing_input` that left none. The routing text takes the place of the last
user message for:

- every routing signal, and the conversation facts they read;
- the semantic-cache lookup query;
- tool selection;
- the RAG query;
- memory: the retrieval query, the history its query rewriting reads, and the
  user message it stores;
- the query that model-selection algorithms read;
- the request the hallucination check reads;
- Replay's prompt;
- the routing preview, classify and eval APIs.

A skipped message is not counted as a user turn. A runtime-context turn after
a tool result therefore leaves the request a tool-loop turn, and user-feedback
and turn-relation signals do not fire on it. An interrupt marker in it still
counts for the [`interrupted_turn`](./heuristic/conversation) fact. The request
sent to the model is unchanged, and context-length estimates still count all of
it.

:::warning Safety signals still read everything
Jailbreak, PII and safety signals keep reading skipped messages and stripped
blocks, and tool-result checks are unaffected. A client cannot hide content
from them in a fake memory block or runtime-context turn. A `keyword` rule that
reads the tool results beside the request also reads what the harness wrote
after the instruction, so it still finds a credential in a subagent's report.
Every other signal, keyword rules included, reads only the routing text.
:::

- Patterns use Go RE2 syntax and match anywhere in the text unless anchored with
  `^` and `$`. A pattern that matches empty text is rejected when the config
  loads.
- Only a message whose content is all text can be skipped. A message that also
  carries images, audio or tool results always routes.
- Markers are literal and case-sensitive. Blocks are cut left to right and do
  not nest: a block ends at the first end marker after its start marker. A start
  marker with no end marker after it stays in the routing text.
- `strip_matching` patterns are cut after the blocks, in their order, every
  match of each. Anchor a pattern with `^` to cut only what starts the message.
  A pattern that matches empty text is rejected when the config loads.
- The semantic cache compares the routing text, but skipped messages and
  stripped blocks must still match before a cached answer is reused.
- `llm_routing_input_removed_total` counts skipped messages and stripped blocks,
  and Replay's route diagnostics record both counts per request. The removed
  text is never logged.

## See What Matched

`POST /api/v1/routing/preview` evaluates every signal of the active recipe for
a request and reports the matched rules and the decision, without calling a
model. On a routed response, the `signals` member of `x-vsr-trace` lists the
matched rules as `type:name`, such as `domain:math` or `pii:contact`, for a
caller `global.router.headers.debug` allows; a `response_guard` adds its codes,
such as `hallucination`, to `x-vsr-warnings`. See
[VSR routing headers](../../api/headers).

:::note What a signal reads
Depending on its type, a signal reads request text, conversation history,
images, caller metadata or trusted identity. A model-judged signal sends what
it reads to the deployment that answers it;
[what leaves the host](../../system-one/deploy/deployments#what-leaves-the-host)
lists the parts each one sends.
:::

## Next Steps

- Read [System One](../../system-one/overview) for how the decision model
  answers every model-judged signal, and which deployment answers each one.
- Read [Projections](../projection/overview) when you need a partition,
  weighted score aggregation or named routing bands.
- Start from [`config/config.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/config.yaml)
  for the exhaustive public contract.
