# Session Routing Memory

## Overview

Protection's session policy keeps a routing memory of each agent session: the
tasks the session has worked on, a record of each instruction and how its
answer went, and the models whose prompt cache is still warm. The decision
model reads a summary of it through a `systemone` rule's
`input.session_memory`, so a question such as `continuity` can see the tasks
before the previous instruction and how the last one went.

In `mode: observe`, the only mode so far, the memory changes no routing. It
records what each instruction's questions answered, for the rules that read
it and for later analysis.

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
            choices: [{key: continues}, {key: related}, {key: returns}, {key: new}]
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
| `mode` | `observe` | Record only; no routing changes. |
| `memory.ttl_seconds` | `7200` | How long an idle session's memory lives, refreshed on every read. |
| `memory.max_bytes` | `4096` | The encoded memory's size limit; the oldest records go first. |
| `memory.opener_excerpt_bytes` | `120` | How much of a task's opening instruction a summary quotes for one call. |
| `questions.continuity`, `feedback`, `pace` | the rules of those names | The `systemone` rules whose answers the memory records. |
| `questions.role` | none | A role question to record as well. |

The policy asks its questions on every instruction the recipe routes, whether
or not a decision reads them. A question that reads the same input as the
instruction's other questions shares their call. The configuration is refused
when:

- a rule reads `input.session_memory` and the session policy is not enabled;
- the session policy is enabled without `global.router.learning` and its
  protection, whose key the memory is kept under;
- `input.session_memory` is on a response-stage rule or on a span question.

The policy is global and its questions belong to the recipes that route agent
sessions, so a `questions` entry no recipe declares records nothing; the
Router logs a warning when it loads the configuration.

## What the Decision Model Reads

With `input.session_memory: segment` and `render: text`, the state starts with
a `Session tasks:` section. On a session's fourth instruction, after a side
question, it reads:

```text
Session tasks:
Active task (task 2, 1 instruction): decision=work model=worker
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
  first. Each line has the decision its first instruction matched, its role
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
| A user instruction, after its decision | The new record: the matched decision and the answers. The previous record is closed with this instruction's feedback answer, an interrupt and a repeat. The instruction goes on a task: `continues` and `related` keep the open task, `returns` reopens the most recent earlier one, `new` opens one, and no answer keeps the open task. |
| A turn of its tool loop | The turn's tool results and failures so far, and its last test run (see [Read how the turn is going](../signal/heuristic/conversation#read-how-the-turn-is-going)). It asks nothing. |
| Every response | Its model, effort, tokens and cost, and that model's warm prompt cache: when it was used, the prefix it holds and the share read from cache. |

- **Bounds.** At most 16 records, 8 tasks and 8 warm models. When the encoding
  exceeds `max_bytes`, the oldest records are dropped first, then the least
  recently used closed tasks. No update grows with the session.
- **Key.** The memory sits under the session's protection key, so a subagent
  or a side request that protection holds apart keeps a memory of its own. A
  request without a session the client repeats keeps none.
- **Replicas.** The memory is a session memo. With
  `global.router.learning.state_store.backend: redis`, or `global.stores.redis`,
  every Router reads the memory another one wrote, under a key that is a hash
  of the session's.
- **Store traffic.** One read per request, and one write per instruction and
  per response.

## Limitations

- A Responses chain that sends only `previous_response_id` carries no earlier
  instructions. Its pointers resolve only when the Router expands the history
  from its response store; otherwise its tasks get labels-only lines.
- `returns` reopens the most recent earlier task; the answer does not say
  which earlier task it means.
- Observe mode records; it does not route. The memory's summary changes what
  the rules that read it answer, so give those rules `session_memory` only
  where their answers are meant to see the session's tasks.
