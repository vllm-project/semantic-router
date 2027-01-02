---
title: Session Routing Memory
description: "Protection's session policy keeps a routing memory of each agent session: the tasks the session has worked on, a record of each instruction and how its answer went, and the models whose prompt cache is still warm."
---

# Session Routing Memory

## Overview

Protection's session policy keeps a routing memory of each agent session: the
tasks the session has worked on, a record of each instruction and how its
answer went, and the models whose prompt cache is still warm. The decision
model reads a summary of it through a `systemone` rule's
`input.session_memory`, so a question such as `continuity` can see the tasks
before the previous instruction and how the last one went.

In `mode: observe`, the default, the policy changes no routing. It records
what each instruction's questions answered, scores what it could do from the
step the session holds, and records that choice in Replay, for the rules that
read the memory and for later analysis. In `mode: apply` it also routes each
instruction to the step it chooses; see [Apply Mode](#apply-mode).

The memory holds labels, counts and hashes. It never holds what a user wrote.

## What Problem Does It Solve?

An instruction is routed on what its request shows: the instruction, and at
most the instruction and answer before it. The decision model cannot see the
task a session worked on three instructions ago, so "Back to the cache
module" reads as a new task. It also cannot see that the last tool loop's
tests failed unless the user says so. The memory carries those facts from one
instruction to the next, within fixed bounds, without storing what the user
wrote.

## When to Use

- Agent sessions, such as Claude Code, Codex or OpenCode, that move between
  tasks and come back to them.
- Before anything routes on it: observe mode lets you check what the questions
  answer with the memory, and what the memory records, against how the
  sessions went.
- Not for single requests. Without a session the client repeats there is
  nothing to remember, and the questions add a decision-model call to every
  instruction of a recipe whose rules ask none.

## Configuration

```yaml
recipes:
  - name: default
    signals:
      systemone:
        - name: continuity
          question:
            type: choice
            instructions: How does the current instruction relate to the task the previous instruction asked for?
            choices: [{key: continues}, {key: related}, {key: "returns:1"}, {key: "returns:2"}, {key: "returns:3"}, {key: new}]
          input: {history_turns: 1, render: text, max_state_bytes: 8000, session_memory: segment}
        - name: feedback
          question:
            type: choice
            instructions: What does the current instruction say about the assistant's previous answer?
            choices: [{key: negative-explicit}, {key: negative-implicit}, {key: neutral}, {key: positive}]
          input: {history_turns: 1, render: text, max_state_bytes: 8000, session_memory: segment}
    decisions:
      - name: work
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: worker}]
global:
  router:
    learning:
      enabled: true
      protection:
        enabled: true
        hold_decision_on_tool_turns: true
        session_policy:
          enabled: true
          mode: observe
          memory: {ttl_seconds: 7200, max_bytes: 4096, opener_excerpt_bytes: 120}
          questions: {continuity: continuity, feedback: feedback}
```

The whole questions are in
[`config/fragments/signal/systemone/continuity.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/systemone/continuity.yaml)
and
[`feedback.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/systemone/feedback.yaml).

| Field | Default | Meaning |
| --- | --- | --- |
| `enabled` | `false` | Keep the memory. |
| `mode` | `observe` | `observe` records the policy's choice and changes no routing; `apply` also routes each instruction to the step the policy chooses; see [Apply Mode](#apply-mode). |
| `memory.ttl_seconds` | `7200` | How long an idle session's memory lives, refreshed on every read. |
| `memory.max_bytes` | `4096` | The encoded memory's size limit; the oldest records go first. |
| `memory.opener_excerpt_bytes` | `120` | How much of a task's opening instruction a summary quotes for one call. |
| `memory.max_instructions` | `16` | How many of the session's latest instructions the memory keeps a record of (4–64). |
| `memory.max_segments` | `8` | How many tasks it keeps (2–32). |
| `memory.max_warm_models` | `8` | How many models it remembers a warm prompt cache on (1–16). |
| `questions.continuity`, `feedback`, `pace` | the rules of those names | The `systemone` rules whose answers the memory records. |
| `questions.role` | none | A role question to record as well. |
| `questions.complexity` | none | A choice of `easy`, `medium` or `hard` the policy scores with; without it every instruction is `medium`. |
| `questions.task_type` | the rule of that name | A choice of `code`, `knowledge`, `writing` or `other`, the kind of work the instruction asks for; the policy's record carries its probabilities as `task_type`. |
| `cues.another_approach` | `approach_cue` | A keyword rule whose match is an explicit ask for another approach. |
| `cues.satisfied`, `side`, `back`, `wrong`, `reask`, `faster`, `deeper` | `satisfied_cue`, `side_cue`, `back_cue`, `wrong_cue`, `reask_cue`, `faster_cue`, `deeper_cue` | Keyword rules that stand in for a continuity, feedback or pace answer the decision model left out; see [When the Decision Model Gives No Answer](#when-the-decision-model-gives-no-answer). |
| `calibration_id`, `priors_file` | placeholder rates | The base success rates the policy scores each step with, and the calibration the file must name. |
| `priors` | none | The same rates inline instead of a file, named by `calibration_id`. |
| `value_usd` | `1` | What an instruction solved first time is worth, the weight that trades quality against spend. |
| `decisions[].session_policy.value_usd` | `value_usd` | The same worth for the instructions one decision matches, such as more for code than for chat. |
| `margin_usd` | `0.02` | How much better than keep another action must score. |
| `failover.enabled`, `failover.cooldown_seconds` | `false`, `600` | Retry the routed model once, then fail a session over to other vendors after a server error, and keep it off the vendor this long after a second error within ten minutes (a minute after a first); see [Failover After a Server Error](#failover-after-a-server-error). |
| `fresh_gate.calibration_id`, `score_threshold`, `type_threshold`, `code_harnesses` | none, none, `0.5`, none | The fresh gate's calibration: the least score that starts coding work on the gated model, how sure the task-type answer must be of `code`, and the harnesses whose instructions are coding work; see [The Fresh Gate](#the-fresh-gate). |
| `decisions[].session_policy.mode` | `mode` | The policy's mode for the instructions one decision matches, such as `apply` on one A/B arm's decisions while the rest observe. |
| `decisions[].session_policy.fresh_gate` | none | Turn the fresh gate on for a decision: its `mode` (`observe` or `apply`), the `model` a new task the gate passes starts on, and the `otherwise` model every other new task starts on. |

The policy asks its questions on every instruction the recipe routes, whether
or not a decision reads them. A question that reads the same input as the
instruction's other questions shares their call. The configuration is refused
when:

- a rule reads `input.session_memory` and the session policy is not enabled;
- the session policy is enabled without `global.router.learning` and its
  protection, whose key the memory is kept under;
- `input.session_memory` is on a response-stage rule or on a span question.

The policy is global and its questions belong to the recipes that route agent
sessions, so a `questions` entry no recipe declares records nothing, and a
`cues` entry no recipe declares never matches; the Router logs a warning when
it loads the configuration.

## What the Decision Model Reads

With `input.session_memory: segment` and `render: text`, the state starts with
a `Session tasks:` section. On a session's fourth instruction, after a side
question, it reads:

```text
Session tasks:
Active task (1 instruction): decision=work model=worker
  opened with: "Unrelated quick question: what does HTTP 429 mean?"
Earlier tasks:
  [1] decision=work model=worker; opened with: "Plan a TTL cache module."

Previous instruction:
Unrelated quick question: what does HTTP 429 mean?

Previous answer:
Too many requests.

Current instruction:
Back to the cache module: add eviction.
```

- The open task comes first, then up to three earlier ones, the most recent
  first and numbered 1 to 3: a continuity answer names the task it returns to
  by its number, `returns:1` to `returns:3`. Each line has the decision its first instruction matched, its role
  answer when the policy records one, and the model of its last answer.
- `last outcome` says how the instruction before the current one went so far:
  its tool results and how many failed, its last test run, whether the user
  interrupted it or sent it again, and the feedback it got.
- A session the Router remembers nothing of yet, such as its first
  instruction, has no `Session tasks:` section.

## No User Text in the Memory

A task points at its opening instruction instead of copying it:

- `from_end` is that instruction's position among the session's
  instructions, counted from the end. Instructions are user messages without
  tool results, in the routing-input view, that are not only an interrupt
  marker.
- `hash` is an HMAC-SHA256 of the instruction, cut to 64 bits, under a key
  derived from `USER_SCOPE_NAMESPACE_SECRET` and the session's protection key.
  A hash proves a match, and it cannot be inverted or compared across
  sessions. Without the secret the key is a plain hash of the session key: it
  still stores no text, but whoever knows the session key can test a guessed
  instruction. Set the secret in production.

When an instruction's questions are asked, the Router looks each pointer up in
the conversation the request carries. If the hash matches, the instruction's
first sentence, cut to `opener_excerpt_bytes`, goes into that call's summary
and nowhere else. A pointer is also looked for two positions either side, for
instructions the memory missed, and the pointer moves to where it matched. A
task whose opening instruction is no longer in the conversation, because the
harness compacted it, gets a line with its labels only.

## How It Is Kept

| Event | What the memory records |
| --- | --- |
| A user instruction, after its decision | The new record: the matched decision and the answers. The previous record is closed with this instruction's feedback answer, an interrupt and a repeat. The instruction goes on a task: `continues` and `related` keep the open task, `returns:1` to `returns:3` reopen the earlier task of that number in the summary's list, a bare `returns` the most recent one, `new` opens one, and no answer keeps the open task. |
| A turn of its tool loop | The turn's tool results and failures so far, and its last test run (see [Read how the turn is going](../signal/heuristic/conversation#read-how-the-turn-is-going)). It asks nothing. |
| A server error from a vendor's upstream, with `failover` on | The vendor, kept off until its cool-down ends. |
| Every response | Its model, effort, tokens and cost, and that model's warm prompt cache: when it was used, the prefix it holds and the share of it the next request can read, which is what the answer read and what it wrote. A session whose answers read nothing while the last prompt was still there shares no prompt, and its share is 0. |

- **Bounds.** At most 16 records, 8 tasks and 8 warm models, or the
  `max_instructions`, `max_segments` and `max_warm_models` set. When the
  encoding exceeds `max_bytes`, the oldest records are dropped first, then the
  least recently used closed tasks. No update grows with the session.
  - A record of an instruction with tool results takes about 290 bytes, so
    4096 bytes hold about 8 such records beside full tasks and warm models.
  - A memory set to keep more must also get the bytes for it: validation asks
    that `max_bytes` be at least the largest of 256 × `max_instructions`,
    512 × `max_segments` and 512 × `max_warm_models`, which is 4096 for the
    defaults.
- **Key.** The memory sits under the session's protection key, so a subagent
  or a side request that protection holds apart keeps a memory of its own. A
  request without a session the client repeats keeps none.
- **Replicas.** The memory is a session memo. With
  `global.router.learning.state_store.backend: redis`, or `global.stores.redis`,
  every Router reads the memory another one wrote, under a key that is a hash
  of the session's.
  - A request reads the store's memory, or the Router's own copy when that one
    is later: it holds more instructions, or as many and more responses to the
    last, as when the Router's last write to the store failed.
  - A write that finds a later memory in the store, such as the usage of a slow
    response after another Router served the next request, is dropped
    (`newer_kept` in Replay), and the Router keeps the store's memory.
- **Store traffic.** A request reads the memory once when it arrives, and each
  update reads it again before its write: one update per instruction and one
  per response.

## The Policy in Observe Mode

On each instruction of a session that holds a step, the policy scores what it
could do from that step on the matched decision's ladder, a decision whose
`modelRefs` carry rungs. It records its choice and takes none of them.

| Action | Step |
| --- | --- |
| `keep` | The held step. |
| `effort_up` | The same model at the ladder's next effort. |
| `model_up` | The next model up the ladder. |
| `next_model` | The nearest other model. |
| `down` | One step down. |
| `fresh` | The model the decision chose for the instruction. |
| `return` | The step that last served the task the instruction returns to. |

Each action's utility, in USD, is
`value_usd · P − tokens − cache − latency − friction − hysteresis`, with the
matched decision's `session_policy.value_usd` when it sets one:

- `P` is the chance the instruction succeeds first time at the step: the
  priors' rate for the step's place on the ladder (bottom, middle or top) and
  the instruction's complexity. For `keep` the held step's rate moves with the
  evidence against it: a negative answer (a likelihood ratio of 4.7 at full
  confidence, less below 0.6), earlier negatives in the task, the last
  instruction's failed tool results (1.6 for one, 3.4 for two or more), a
  failed test run, an interrupt and a repeat. The continuity answer's weight
  on `continues` and `related` mixes that rate with the base rate.
- `tokens` is the instruction's expected requests at the step's prices, with
  the session's prompt read from cache and what each request adds written to
  it. The session's own tool loops say how many requests to expect: the mean of
  its last eight instructions, drawn towards five, what an agent's later
  instructions averaged in recorded sessions, as if it had seen four of those
  before. An agent that works alone for thirty requests at a time pays a dearer
  step's prices thirty times over, and its cache write once.
- `cache` is the one-time cost of writing the prompt on a model whose cache is
  cold, relative to `keep`. Once the held model's cache has gone cold too,
  `keep` writes the prompt again as well, so a step that writes it for less has
  a negative cost: that is when a move is cheapest. The harness's static
  prefix, its system prompt and tools, counts as warm: about 21,800 tokens for
  Claude Code and 10,000 for OpenClaw.
  - A model's cache is warm for as long after its last answer as its provider
    keeps it: 5 minutes over Anthropic Messages, or an hour with
    `prompt_cache.ttl: 1h`, and 30 minutes over the OpenAI APIs.
  - A step of the held model at another effort is cold after the static
    prefix when the model is reached over Anthropic Messages
    (`api_format: messages`) and the Router sets the effort. Anthropic renders
    the thinking configuration and the effort into the prompt, so a change
    misses the cached conversation. On Claude Opus 5, Sonnet 5, Fable 5,
    Mythos 5 and earlier models it can miss the system prompt and tools too,
    which this cost leaves out.
  - On any other API, or when the Router leaves the client's reasoning and
    effort as sent, the policy counts another effort on the held model as
    warm.
- `latency` is the first-byte cost of the cold part.
- `friction` is $0.02 for another model of the same API format and $0.05 for
  another format.
- `hysteresis` is $0.02 for going back to a model the session left within its
  last four instructions.

The choice then follows these rules:

- An explicit ask wins: `faster` chooses among `down` and `fresh`, `deeper`
  among `effort_up` and `model_up`, and another approach `next_model`. The
  session keeps its step only when none of them is on the ladder.
- `down` needs a new task or an ask for speed, and `fresh` a new task.
- After a switch the step is held for one instruction, unless a new negative
  answer, a tool failure or a failed test arrives. At most two switches go
  into four instructions.
- Another action must beat `keep` by `margin_usd`.

### When the Decision Model Gives No Answer {#when-the-decision-model-gives-no-answer}

The policy reads the session cues of
[`config/fragments/signal/keyword/session-cues.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/keyword/session-cues.yaml)
on every instruction. When the decision model leaves out the continuity,
feedback or pace answer, a matched cue stands in for it, for the policy and
the memory alike: at probability 0.8 for continuity and feedback, and as the
pace itself:

| Cue | Continuity | Feedback | Pace |
| --- | --- | --- | --- |
| `back` | `returns` | | |
| `side` | `related` | | |
| `satisfied` | `continues` | `positive` | |
| `wrong` | | `negative-explicit` | |
| `reask` | | `negative-implicit` | |
| `faster` | | | `faster` |
| `deeper` | | | `deeper` |

A back or side cue outranks the satisfied cue it often opens with, so "OK,
back to the cache module" returns. A re-ask cue, an instruction that opens by
asking for the last answer again, such as "Can you go through that once more,
carefully?", also counts as a repeat whatever the decision model answers, so
a re-ask it reads as neutral still counts against the held step. A pace cue is the user's explicit ask, so
the choice keeps to the moves that satisfy it; an instruction that matches
both the faster and the deeper cue asks for neither. With no cue the answer
stays empty: the
instruction continues the open task, and only the tool and test results, an
interrupt and a repeat count as evidence. Either way the memory's record of
the instruction says `source: fallback` and the trace `fallback: true`. A
question the policy does not read has no answer to leave out.

The same holds when every decision call fails or times out, and on a recipe
that asks none of the policy's questions, such as one a gateway routes to
while its decision model is down: the cues the recipe declares still stand
in, a cue that does is a fallback, and the tool loop's results and test runs
still close each instruction and count as evidence.

Replay records the decision under `session_policy.utility`, in labels and
numbers only. Every instruction of a session with a memory gets one: an
instruction the policy has nothing to score, such as the session's first,
records its answers and evidence with no actions. For "That's wrong: the entry never expires." in a session held
on its ladder's cheapest step, whose first answer read nothing from cache, it
records:

```json
{"version": 1, "mode": "observe", "calibration_id": "placeholder@0", "value_usd": 1, "instr": 2,
 "held": {"model": "fast", "rung": 0},
 "evidence": {"negatives": 0, "negative": 0.9, "tool_results": 0, "tool_failures": 0, "gap_odds": 1.443333, "continuing": 0.9, "p_warm": 0, "prefix_tokens": 30200, "requests": 4.2},
 "actions": {"keep": {"p": 0.443349, "quality": 0.443349, "tokens": 0.033159, "cache": 0, "latency": 0.00302, "friction": 0, "hysteresis": 0, "u": 0.40717},
             "model_up": {"p": 0.88, "quality": 0.88, "tokens": 0.099477, "cache": 0.06946, "latency": 0.00302, "friction": 0.02, "hysteresis": 0, "u": 0.688043}},
 "steps": {"keep": {"model": "fast", "rung": 0}, "model_up": {"model": "sonnet", "rung": 1}},
 "chosen": "model_up", "runner_up": "keep", "margin": 0.280873}
```

The memory's record of the instruction keeps the chosen action as `chosen`.
A priors file is JSON, the calibration it names and a rate for each place and
complexity:

```json
{"calibration_id": "bench@2026-12",
 "success": {"bottom": {"easy": 0.95, "medium": 0.75, "hard": 0.45},
             "middle": {"easy": 0.96, "medium": 0.88, "hard": 0.70},
             "top": {"easy": 0.97, "medium": 0.93, "hard": 0.85}}}
```

The same rates can go inline as `priors`, for a deployment that renders its
config and mounts no other file:

```yaml
global:
  router:
    learning:
      protection:
        session_policy:
          calibration_id: bench@2026-12
          priors:
            bottom: {easy: 0.95, medium: 0.75, hard: 0.45}
            middle: {easy: 0.96, medium: 0.88, hard: 0.70}
            top: {easy: 0.97, medium: 0.93, hard: 0.85}
```

Without `priors_file` or `priors` the policy reads placeholder rates in that
order, `placeholder@0`. Its choices are for analysis until a bench's file replaces
them.

## Routing-Memory API

The management API serves each session's routing memory as Router Replay
recorded it, with the `replay.read` permission, labels and numbers only:

| Endpoint | Returns |
| --- | --- |
| `GET /api/v1/observability/routing-memory/sessions` | A page of session summaries, latest activity first: turns, requests, tasks, spend and what keeping the first step would have cost, cache reads and writes, switches, escalations and flaps. `since`, `recipe`, `harness`, `min_turns`, `sort` (`last_at`, `turns`, `cost`), `limit` (at most 200) and `cursor` select it. |
| `GET /api/v1/observability/routing-memory/sessions/{ref}` | One session: a turn per user instruction with its answers, the policy's decision and each action's utility, the tool and test results of its loop, its cost by part and its outcome; its tasks with the returns between them; and the moves between its steps. At most 500 turns, the latest. |
| `GET /api/v1/observability/routing-memory/fleet` | The window's sessions: cache savings by session length, switching rates per harness (or per recipe with `group_by=recipe`), and the feedback answers binned by probability against what the judged turn's tools showed. |
| `GET /api/v1/observability/routing-memory/mock` | A deterministic synthetic list, session and fleet view in the same shapes, for building and testing a client. |

- `since` is a window back from now (`24h`, `90m`, `7d`) or an RFC 3339
  time; the session list and the fleet default to the last 24 h, filtered in
  the store on the record time, and any window up to the retention works. A
  session's own view shows all of that session's turns once it was active in
  the window.
- The session list and the fleet answer from their window's last finished
  scan; a read that finds it older than 30 s starts a refresh in the
  background and still answers from it, so a read never waits on a scan. `refreshed_at` says when that scan finished and
  `since` where its window starts. A window's very first read waits up to 2 s
  for its scan and otherwise answers 503; retry it shortly. A Router keeps the
  scans of the 32 windows read last.
- `ref` is an HMAC of the session id under `USER_SCOPE_NAMESPACE_SECRET`, 16
  hex characters; no response carries a session id, a hash of an instruction
  or text from the conversation.
- `live` says the session's last activity is within the memory's TTL.
- A turn's tool and test results are the ones the next instruction's decision
  read, so the session's last turn shows none. `always_best` repeats the
  actual cost until a policy acts.
- A turn's `source` is `system_one` when the decision model answered and
  `fallback` when the deterministic fallback stood in. A fallback's
  `fallback_cause` is `unavailable` (the decision call timed out, was
  refused or met an open breaker), `unanswered` (a question the recipe asks
  got no answer) or `cue` (a cue stood in where no question was asked). A
  turn the session policy recorded nothing for, such as one from before the
  policy was on, is `unrecorded`, not a fallback.
- The fleet's `fallbacks_rate` and `unavailable_rate` are shares of its
  `recorded_turns`. `unrecorded_turns` counts the rest.
- A session's `client_protocol` is the wire format its client called the
  Router with: `openai.chat.v1`, `openai.responses.v1` or
  `anthropic.messages.v1`. Each Replay record names it; a record from before
  the Router did takes the one its tool trace's first step names, or
  Responses when it continues an earlier response, and otherwise the field is
  left out.
- A session's turns are its main agent's user turns. A subagent's calls, side
  requests (a title, compaction or probe) and Looper hops count in the turn
  they ran in, in its `requests` and spend, and move no step, so they add no
  switch or flap. Only a window that holds none of the main agent's calls
  shows them as turns of their own.
- A turn's `held_requests` counts its tool requests that protection held on
  their instruction's decision.
- A turn's `failover`, present only when something failed over:
  - `moved` is the selection the session failover moved off a vendor it kept
    off, with that `vendor`, `from` and `to`;
  - `fallback_requests` counts the requests a fallback answered on another
    model, and `served_by` names the model that answered the last of them;
  - `retried_same_model` says the routed model was retried first, and
    `anchor` is the step the session returns to once the vendor cools down.
- A turn's `unscored_reason` says why the session policy scored no action
  for it. It is left out on a scored turn, and where the records don't say:
  - `first_instruction`, `no_held_step` (the session holds no step to score
    from) or `no_decision` (the matched decision lists no models), as the
    policy recorded it. A record from before the Router recorded a reason
    only shows `first_instruction`, read from its instruction number.
  - When the turn's first record has no trace of the policy: `tool_turn`
    (protection held the request on its instruction's decision), `subagent`
    or `side_request` (a title, compaction or probe; in a window without the
    main agent's calls) or `policy_off` (recorded with no session policy).
- The agent runs API (`GET /api/v1/observability/replays/runs` and
  `/replays/run`) names each session's `routing_memory_ref`, its `ref` here,
  so a run links to its routing memory.

## Failover After a Server Error

An empty 500 from one model behind a gateway route tends to come back from
that route's other models for the same request. With
`session_policy.failover.enabled`, the Router acts on it for the sessions it
remembers:

- **One retry of the routed model comes first.** A call of the routed model
  that fails before any answer byte goes once more to the same model and
  publisher, within the request's budget, before any fallback. This applies to
  a `500`, `502`, `503` or `529`, whatever its body says, and to a connection
  the backend refused or reset. The Router waits 250 ms first, or up to two
  seconds when the reply's `retry-after` or `retry-after-ms` asks for it. A
  retry that answers keeps the session where it was routed and starts no
  cool-down; one that fails falls back as below. The retry doesn't count
  against the fallback's `max_attempts`, which counts candidates, so a retry
  that fails still leaves the decision's other candidates.
  - **What is not retried:** a call that failed after more than ten seconds or
    timed out, a `429`, which the client waits out by its `Retry-After`, a
    reply that asks for a longer wait or, with `x-should-retry: false`, for no
    retry, and any other status, such as a `501` or `504`.
  - **A decision with one model** has no fallback, but its model gets this
    retry too, from the standalone gateway. When the retry fails, the client
    gets that failure, with its `retry-after` and `x-should-retry`.
- **The request's fallback** tries the candidates on another vendor first,
  nearest in rung to the step that failed, then the rest in the decision's
  order. A model's vendor is its card's publisher (`providers.models[].publisher`,
  or its catalog card's), so an error from one vendor leaves the others behind
  the same gateway route alone. A model whose card names no publisher counts
  its backend, the one its circuit breaker counts. A LoRA adapter's card is
  its base model's, and an error counts the card and backend that served it,
  since several base models may declare adapters of the same name.
- **The session keeps off the vendor** for a minute after its first server
  error, and for `cooldown_seconds` when it fails again within ten minutes of
  the last one, so a one-off blip keeps the session on its fallback for about
  a minute. A request's errors on one vendor count once, and a
  `cooldown_seconds` shorter than a minute stands as set. While it lasts, a
  selection that lands on the vendor moves to the nearest-rung candidate on
  another vendor of the decision's ladder, and an instruction held on one of
  its models is not put back on it. A hard-locked selection does not move.
- **An answer that breaks off** has reached the client in part, so nothing
  falls back within the request, and the client asks again. Its first try goes
  to the same model. When the vendor breaks off a second answer, or fails
  otherwise, within ten minutes, the session keeps off it for
  `cooldown_seconds`, and the rest of the instruction goes to the nearest-rung
  candidate of another vendor, its tool loop included. The log says
  `session_handed_over`. A buffered answer that breaks off counts too, and so
  does a stream that ends with the vendor's own error, such as `overloaded_error`,
  or that can't be read. An error that blames the request, or a rate limit, doesn't.
- **The session returns to its anchor.** A fallback that answers notes the
  model it took the instruction from: the model the instruction was held on,
  or the one it was routed to. The instruction keeps the model that answered
  for its tool turns, so a loop meets one failure, not one per turn. The
  first instruction after the vendor's cool-down returns to the anchor while
  the session is still on the model that answered. In between, the session
  policy scores from the anchor's step. Without the failover, a protected
  session returns at its next instruction.
- The memory's current step says `how: failover` while a fallback's answer
  holds it.
- **Replay records what the failover did.**
  - The selection it moved is under `session_policy.failover.moved`, with its
    `vendor`, `from` and `to`.
  - The request's fallback outcome records what happened while the response
    was on its way: each attempt's vendor (`publisher`, when its card names
    one), the retry of the routed model (`retry_same_model`, also
    on that attempt of its execution record), the anchor (`anchor_model`,
    `anchor_effort`) with the model that answered (`served_by_fallback`), the
    vendors the session started keeping off with their cool-downs
    (`avoided`), and whether the chain was reordered (`reordered`).
  - An instruction given its anchor back reads `session_action:
    restore_anchor`, with `session_reason: vendor_cooled_down`, or
    `new_instruction` without the failover. One kept off it reads
    `session_reason: anchor_cooling_down`.

Unlike the policy's observe mode, failover routes, so it is off by default.
Which statuses start a fallback stays with the fallback policy's
`retryable_status_codes`: failover orders the candidates a fallback tries,
and only a server error that starts one starts a cool-down. List `500` there
for an empty 500 to fail over.

## Apply Mode {#apply-mode}

In `apply` mode the policy's choice routes. On an instruction a decision in
apply mode matches (`decisions[].session_policy.mode`, else the policy's
`mode`), the Router scores the policy at selection, from the step the session
holds, and selects the step it chooses: keep the held step, a step up in
effort or model, a step down, the next model, the decision's own choice
(`fresh`), or a return to an earlier task's step. It runs after the fresh
gate and before failover, which still moves a selection off a vendor that
cools down.

- A session that holds no step yet keeps the decision's own choice.
- Tool turns keep their hold.
- A hard-locked selection stays.
- A chosen step the request can't be served at leaves the selection as it was.

The trace says `mode: apply` and whether it `applied`, with an
`apply_reason` (`not_eligible`, `hard_locked`) when it did not, and the
selection method reads `session_policy`. A decision's own `mode` overrides
the policy's either way, so one arm of an A/B can apply while the rest
observe.

## The Fresh Gate {#the-fresh-gate}

The model a new task starts on decides most of what a session spends. The
fresh gate starts a new coding task on a smaller model when the decision
model's answers make it likely enough to succeed there, and every other new
task on a larger one. Its thresholds come from a calibration, so the
decisions that turn it on start tasks by evidence rather than by the
ladder's order.

On a decision that sets `session_policy.fresh_gate`, an instruction that
starts a task (the session's first, or one the continuity answer reads as
`new`) goes through these steps:

- **Is it coding work?** Yes when its harness is one of
  `fresh_gate.code_harnesses`, such as Claude Code or Codex, or when the
  task-type answer gives `code` at least `type_threshold`.
- **Its score** is P(complexity: easy) + P(role: ask) − P(complexity: hard),
  from the rules `questions.complexity` and `questions.role` name.
- **The step it starts on** is the decision's `model` when it is coding work
  scoring at least `score_threshold`, and its `otherwise` model when it is
  not.

A move up from the gate's `model`, such as a retention move after the user
says the answer is wrong, goes to its `otherwise` model rather than to the
next rung, and the policy scores `model_up` there.

`observe` records what the gate would do. `apply` routes by it: the
selection moves to the gate's step when the request can be served there and
the selection is not hard-locked, and the selection method reads
`fresh_gate`. Continuing instructions, tool turns and retention moves pass
the gate by.

Replay records the gate under `session_policy.fresh_gate`:

- its `mode` and `calibration_id`;
- whether the instruction is coding work (`code`) and what said so
  (`type_source`, with `harness` or `p_code`);
- the `score` against its `threshold`, and `pass`;
- the `model` it starts the task on, and whether it was `applied`, with a
  `reason` when apply mode left the selection.

```yaml
global:
  router:
    learning:
      enabled: true
      protection:
        enabled: true
        session_policy:
          enabled: true
          questions: {complexity: complexity, role: role, task_type: task_type}
          fresh_gate:
            calibration_id: example-gate@1
            score_threshold: -0.8
            type_threshold: 0.5
            code_harnesses: [claude_code, codex, opencode, openclaw]
recipes:
  - name: default
    decisions:
      - name: work
        modelRefs: [{model: haiku}, {model: sonnet}, {model: opus}]
        session_policy:
          fresh_gate: {mode: observe, model: haiku, otherwise: sonnet}
```

The thresholds belong to the decision model's answers as a bench calibrated
them: a new decision model, or new wording for its questions, needs a new
calibration.

## Limitations

- A Responses chain that sends only `previous_response_id` carries no earlier
  instructions. Its pointers resolve only when the Router expands the history
  from its response store; otherwise its tasks get labels-only lines.
- A return names its task by its number in the summary's list, which only a
  question that reads `session_memory` sees. Without the list, a return is
  `returns:1`, the most recent earlier task, as is the back cue's bare
  `returns`.
- Observe mode records; it does not route. The memory's summary changes what
  the rules that read it answer, so give those rules `session_memory` only
  where their answers are meant to see the session's tasks.
