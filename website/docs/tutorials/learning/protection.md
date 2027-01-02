---
title: Protection
description: Protection keeps agent conversations stable without making continuity a semantic route.
---

# Protection

## Overview

Protection keeps agent conversations stable without making continuity a
semantic route. Each request still routes through normal decisions first. After
adaptation proposes a model, protection decides whether to hold the current
model, allow the switch, or perform a bounded rescue switch.

## Key Advantages

- Keeps model choices stable inside agent conversations or whole sessions.
- Protects prefix cache, tool-loop continuity, and handoff cost.
- Suppresses random exploration during protocol-sensitive steps.
- Still permits deterministic switches and bounded rescue when evidence is
  strong enough.
- Lets sensitive decisions bypass protection through decision-local controls.

## What Problem Does It Solve?

Agent requests are not independent. Tool calls, provider state, prefix cache,
and user-visible continuity can make unnecessary model switches expensive or
confusing. Protection gives the router a scoped stability guard without turning
session continuity into a semantic decision rule.

## When to Use

- A conversation should keep using the same model unless a switch is worth the
  stability cost.
- A full session should remain stable across multiple user-initiated runs.
- Tool-loop or protocol state makes random exploration unsafe.
- A weaker protected model should still be escapable through bounded rescue.

## Configuration

```yaml
global:
  router:
    learning:
      enabled: true
      adaptation:
        enabled: false
      protection:
        enabled: true
        scope: conversation
        identity:
          headers:
            session: x-session-id
            conversation: x-conversation-id
        tuning:
          idle_timeout_seconds: 300
          min_turns_before_switch: 1
          switch_margin: 0.05
          stability_weight: 1.0
```

This enables protection independently of online model-choice adaptation. Both
components otherwise default to enabled when the master switch is enabled.

## Scopes

| Scope | What is protected | What can re-route |
| --- | --- | --- |
| `conversation` | Turns sharing one `x-conversation-id`; without one, turns of one Codex thread (`thread-id`), or turns of the session that share how their conversation starts. | A new `x-conversation-id` or a new conversation in the same `x-session-id`, or an explicit release. |
| `session` | Turns sharing one `x-session-id`. | Idle timeout, a decision with `adaptations.mode: bypass`, or an explicit release. |

- **Use `conversation`** when each agent run should be routed on its own. A
  changed decision resets the minimum-turn and continuity-cost preferences.
- **Use `session`** when one model choice should hold across several
  user-initiated runs. A changed decision or conversation alone does not
  release an eligible current model; idle timeout, bypass, candidate exclusion,
  qualified rescue or an explicit release can.
- **Neither scope** can keep a previous model outside the admitted candidate
  set.

A session's state belongs to the recipe that routes it. Versions of a recipe with
names of their own share it through a
[`session_namespace`](../global/recipes#keep-sessions-across-versions).

If the session header is missing, protection fails open and records
diagnostics instead of failing the request, except under `scope: conversation`
for a request that names its conversation: a client that sends
`x-conversation-id` and no session id, such as a browser chat, holds that
conversation as a session of its own. A missing conversation header is
not a failure: under `scope: conversation` the Router names the conversation by
how it starts, its first instructions and user message, so each conversation of
the session keeps its own key. A Codex request is named by its thread instead,
its `thread-id` or the `thread_id` of its turn metadata, which outlives the
compactions that rewrite how a conversation starts. When Codex compacts in the
middle of a turn, its next request ends with its summary (`Another language
model started to solve this problem and produced a summary of its thinking
process.`) in place of the instruction in flight, and the turn goes on from
it: that request keeps the step the instruction is held on (see
[Hold the decision on tool turns](#hold-the-decision-on-tool-turns)). When
Codex compacts before a turn's first request, the new instruction follows the
summary and is decided once, from the step the conversation holds.
OpenCode, OpenClaw, Claude Code, Pi and DeepSeek Harness name no
conversation, so their compactions would start a new one. Instead, a main
request that comes from a new start continues the session's conversation when
it shows the client's sign of a compaction: OpenCode's prompt to continue
after its summary, or the checkpoint OpenCode 2.x starts from
(`<conversation-checkpoint>`); OpenClaw's compressed history (`Compressed
history from earlier turns, not new instructions; approvals stay settled.`) as
its first user message, OpenClaw's instruction in flight sent again, or the
turn OpenClaw 2026.12.16 sends to go on with it (`Continue the current task
from the existing transcript`); Claude Code's summary (`This session is being
continued from a previous conversation that ran out of context.`) before the
conversation's first answer, after any system reminders Claude Code 2.1.353
sends ahead of it in the same message; Pi's summary (`The conversation history before
this point was compacted into the following summary:`); or DeepSeek Harness's
checkpoint (`This is an automatically generated checkpoint condensing an
earlier span of the conversation to free up context.`). It must come within
ten minutes of the session's last main request, or whenever the tools end that
the reply to that request called. It keeps the conversation's
key, as the requests after it do. When it carries the instruction in flight
again, as OpenCode's prompt to continue and a checkpoint that ends the request
do, or OpenClaw goes on with it, or Claude Code goes on from its summary with
the instruction in flight among the turns it kept or nothing after the
summary, or Pi or DeepSeek Harness keep it among the turns after their
summary, its step is held. When OpenClaw, Claude Code, Pi or DeepSeek Harness
compacts before an instruction's first request, it sends the new instruction
after its summary, and that instruction is decided once, as the
conversation's next turn, from the step the conversation holds. Any other new
start is a new conversation, unless its request goes on with a tool loop of the
session (see
[Hold the decision on tool turns](#hold-the-decision-on-tool-turns)).
Antigravity names its conversation, which a
compaction keeps: its first request after a compaction starts from the
`<CONTEXT_SUMMARY>` of the earlier turns alone and keeps the step, and a new
request beside the summary is the conversation's next turn. Copilot CLI starts
a compacted conversation from a summary that lists the user's earlier
messages, then its `<system_reminder>`: when it compacted in the middle of an
instruction it goes on from them with the tool loop in flight, which keeps the
step, and after `/compact` the next instruction follows them and is decided.
The summary and title calls these
clients make in between, and the memory flush OpenClaw runs before it compacts,
are side calls (see
[Agents that delegate to subagents](#agents-that-delegate-to-subagents)), so they
never become the conversation a compaction continues. OpenClaw also sends a
turn's runtime context as user messages of its own, after the instruction and
after tool results; that context is never taken for the instruction in flight.
On `/v1/responses` a request that carries its whole conversation, with
`store: false` and no `previous_response_id` as Codex sends it, is named
either way. A request that continues stored state is named by the root of its
lineage: the response a `store: true` request creates, which every
`previous_response_id` continuation of it reads back as the first response of
its chain.
See
[Session identification](../../api/session-identification#choose-the-identity-you-need).

### Agents that delegate to subagents

A harness such as Claude Code sends one session ID for a run and its subagents.
Protection reads the agent each request is for and holds each agent on its own
model, so a subagent keeps the model chosen for its first request, under the
same rules as a session, while its parent keeps its own. Each subagent also
routes in a routing session of its own, the session and its agent: it starts
from none of its parent's models, its answers never become its parent's last
model, and its parent's routing is unaffected. In a subagent's conversation
the main agent plays the user's part: the task prompt that opens it and every
later message the main agent sends it are the subagent's instructions, decided
as a person's are (see
[A turn the agent's harness wrote is held too](#hold-the-decision-on-tool-turns)),
while its tool turns hold its own decision. Claude Code, Codex CLI,
OpenCode, OpenClaw, Antigravity, DeepSeek Harness, Pi and Copilot CLI need no
identity headers configured for this:

```yaml
protection:
  enabled: true
  scope: session
```

- **Claude Code** sends `x-claude-code-session-id` on every request and
  `x-claude-code-agent-id` only on subagent requests, so the main agent keeps
  its session key and each subagent gets its own.
- **Codex CLI** sends `session-id` and `thread-id` on every request. A root
  thread sends its own ID in both, and a subagent or review child that Codex
  starts on it keeps the root's `session-id` and sends its own `thread-id`.
  The root thread is therefore the main agent and keeps its session key, also
  when the request pins another session, and each child gets its own.
- **Both Codex IDs stay the same** across tool continuations and across turns
  after `codex exec resume`, so protection holds the root and each child on
  their own models for the whole session. `codex exec review` starts a new
  session, so its review child gets its own key either way.
- **Codex side calls**, its compaction (a tool-less call whose last user
  message is its checkpoint prompt) and its title thread, are held under a key
  of their own class, as Claude Code's side requests are, so they never set or
  move the model of the thread they serve.
- **Claude Code side requests**, such as its session title and its
  compactions, carry the session ID of the agent they serve. With
  `CLAUDE_CODE_GATEWAY_HINT_HEADERS=1` Claude Code also sends
  `x-claude-code-request-class`, and a request whose class is not `main`,
  `subagent` or `workflow` is held under a key of its own class beside its
  agent's. Each class keeps the model its first request got, and a side
  request never sets or moves its agent's model or replaces its cache
  receipt, even when the title request is the session's first call. Route
  them with the `agent` signal's `request_classes`; a
  [`move: keep`](../decision/retention#move-along-a-ladder) decision serves an
  auxiliary request on its agent's conversation on the agent's model.
- **OpenCode** sends its session in `x-session-id` on every request. A
  subagent runs in a child session of its own and also sends the session that
  spawned it in `x-parent-session-id`; OpenCode 2.x sends the child's id in
  `x-opencode-session-id`, with the parent in `x-session-id` too. Unless the
  request pins a session in `x-vsr-session-id`, the subagent is keyed as an
  agent of that session under its own child session id, while the main agent
  keeps the session key.
- **OpenClaw** names its session in the runtime context it opens a turn with,
  `Runtime: agent=<id> | session=<key> | ...`, and a subagent's own session and
  its requester's only in the internal context it opens the subagent's task
  with. Protection keys the session on the first, a subagent's on its
  requester's, and each subagent as its agent under its own.
- **DeepSeek Harness**, with the provider compat `vllm-sr connect
  deepseek-harness` writes, names its session in `prompt_cache_key`. A
  subagent runs in a session of its own, whose conversation opens with its
  parent's message, and is keyed under its own session as an agent of it.
- **Antigravity** names its conversation, and a subagent its caller, in its
  system prompt (see
  [Session identification](../../api/session-identification#choose-the-identity-you-need)).
- **Pi** sends its session in `x-session-id` with the provider `vllm-sr
  connect pi` writes, and runs no subagents.
- **Copilot CLI** sends its session in `x-client-session-id` on every call.
  Its subagents name no id of their own, so every call with
  `x-interaction-type: conversation-subagent` is keyed as the one agent they
  share, beside the main agent. Its compactions
  (`x-interaction-type: conversation-compaction`) are held under a key of
  their own class.
- **Side calls of the harnesses that mark no class**: OpenCode's session title
  and summaries; OpenClaw's context checkpoint, and its memory flush, the turn
  in which it writes the session's memory files before it compacts, whose
  instruction opens with `Pre-compaction memory flush.`, on its tool turns as
  well; DeepSeek Harness's title and checkpoint; Antigravity's title and
  continuation summary; and Pi's compaction and branch summaries, which carry
  no session header. Each is known by the client's built-in prompt, as the
  [`agent`](../signal/heuristic/agent#what-each-harness-sends) signal lists
  them. They are held under a key of their own class, as Codex's are, so they
  never set or move the model of the session they serve.

[Session identification](../../api/session-identification#choose-the-identity-you-need)
lists the headers read by default. `identity.headers` replaces them: naming
`agent` holds agents by that header alone, and an `agent` header your harness
does not send holds every subagent on the model its parent was given, even
when a decision routes the subagent's request elsewhere.

Configure each harness as the
[protocol compatibility guide](../../installation/protocol-compatibility)
requires, or with the settings `vllm-sr connect` writes. CI replays a recorded
session of each supported harness to keep these headers current.

To choose a subagent's model and effort by its kind, for example exploration
subagents on a small model at low effort and reviews on a strong model at high
effort, route on the [`agent`](../signal/heuristic/agent) signal. It reads the
same agent identity, so protection then holds each subagent on the model its
first request got.

### Explicit release

A harness that knows its task has changed phase can ask for a fresh decision
without starting a new session. It sends the release header on one request;
protection releases the hold on that request's key, runs the recipe again and
holds whatever the recipe selects.

- **One run.** The session ID does not change, so Replay and run-level
  reporting keep one run.
- **A new decision, not a new model.** The recipe can select the same model
  again.

```yaml
protection:
  release:
    enabled: true                        # default
    header: x-vsr-protection-release     # default
    min_user_turns_between: 2            # default; 0 removes the limit
```

Only `true` or `1` (case-insensitive) requests a release; the Router ignores
other values, such as `false` or `0`. A release applies only to the request's
protection key: with an `agent` header configured, releasing one subagent
leaves the main agent and the other subagents held.

The Router removes the header before the request reaches a backend, whatever its
value and whether or not release is enabled. Config load therefore accepts only
an `x-` header name, and rejects:

- an identity header, including `user_id_header` and `user_groups_header` under
  `global.services.authz.identity`;
- a credential header, such as `x-api-key` or `x-goog-api-key`;
- a gateway header: `x-envoy-*`, `x-authz-*`, `x-forwarded-*`, `x-request-id`;
- another `x-vsr-` control header.

A release is honored only when all of these hold:

| Condition | Otherwise |
| --- | --- |
| The key already holds a model. A new session or agent gets a normal first decision instead. | — |
| The request is at a portable turn boundary, with no active tool loop and no nonportable context. | `release_not_at_turn_boundary` |
| At least `min_user_turns_between` user turns lie between the last honored release on the key and this one. | `release_interval` |
| `release.enabled` is not `false`. | `release_disabled` |
| Protection runs in `apply` mode for the request. | `protection_bypassed` (a decision with `adaptations.mode: bypass`), `protection_disabled`, `missing_identity`, or `release_observe_only` (`protection.mode: observe`) |

With the default `min_user_turns_between: 2`, a release on turn 3 allows the
next one on turn 6, and `0` removes the limit. A user turn is a request outside
a tool loop; tool hops do not count.

What a release does:

- **Refused:** the current hold stays, and the interval is not used up. The
  reason appears in `x-vsr-warnings` as a `protocol` member after any
  translation warnings, and `llm_translation_lossy_total` does not count it.
  Because it is listed last, a header truncated at its 4 KB limit drops it
  before any translation warning and counts it in `truncated;count=N`. Replay
  records the reason when protection evaluated the request.
- **Honored:** it skips the held-model shortcut and rescue. Hard candidate
  eligibility still applies, and Replay records `release_switch` with the
  previous and selected model.
- **Honored, same model:** when the recipe selects the held model again, the
  interval is still used up, and Replay records `hold_current` with the reason
  `release_kept_current`.
- **With the progress gate:** its evidence, cooldown and oscillation rules
  don't suppress a release; the interval replaces them, and the gate trace
  records `bypassed_by_release`.
- **Under `protection.mode: observe`:** routing is unchanged, and the release
  is recorded as not honored, without using up the interval.

:::warning
Do not put the release header in Claude Code's `ANTHROPIC_CUSTOM_HEADERS`.
That setting is fixed at startup and sent on every request, so every request
would ask for a release. Protection would then re-decide every
`min_user_turns_between + 1` user turns, which effectively turns the hold off.
:::

### Hold the decision on tool turns

An agent answers one user instruction with a loop of tool calls, and every
tool result comes back as a new request. Without a hold, each of those
requests runs the recipe's signals again: the decision model is asked about
the same instruction on every tool turn, and an answer that changes moves the
loop to another decision mid-task.

```yaml
global:
  router:
    learning:
      enabled: true
      protection:
        enabled: true
        hold_decision_on_tool_turns: true   # default false
```

With the hold, a request that continues an active tool loop reuses the
decision and the model its protection key holds from the request that gave
the instruction. A request continues a tool loop when its last message is a
tool result, its user text came beside tool results, or the last assistant
message called a tool. A user message that only carries the pictures or files
of the tool results before it, as OpenCode and Pi send them on Chat
Completions, is part of those results. On `/v1/responses` a tool result is a
`function_call_output` or `custom_tool_call_output` item and a call is a
`function_call` or `custom_tool_call` item, such as Codex's `exec_command`, the
MCP tools it declares in a namespace, and `apply_patch`. The reasoning items
Codex sends before its calls do not end a tool loop, and the instruction is
the last user message item.

- **No routing question.** The turn's routing signals and the decision's
  algorithm do not run. The decision's plugins and its response-stage guards
  run as on any request, so a request signal that a condition of its
  [`response_guard`](../plugin/response-guard) reads, such as `fact_check`,
  runs on the held turn too. A projection, a partitioned domain or an `authz`
  role there takes the recipe's other signals, which then run as well; the
  turn keeps the hold either way.
- **Fallback on the held model's rung.** On a
  [`retention.move`](../decision/retention#move-along-a-ladder) ladder a held
  turn fails over to the other models of the held model's rung, as a `keep`
  does, or, for a model alone on its rung, to the nearest rungs, the one above
  first; a decision without a ladder fails over to its other models. The model that answers holds the rest of the
  instruction, so a loop whose model fails meets one failure, not one per tool
  turn, and the next instruction starts again from the model the instruction
  was held on. A request that goes on with the instruction after a compaction
  (see [Scopes](#scopes)) is still the same instruction.
- **Tool results still meet the guard.** A `keyword`, `jailbreak` or `pii`
  rule with `input.tool_results` that decisions read only by whether it
  matches runs on the held turn. A `jailbreak` rule reads the tool results
  of the step the turn adds; `keyword` and `pii` rules read every tool result
  in the request, as on any request. A tool result a rule cannot read follows
  its `on_unscanned`, so with `best_effort` the turn keeps the hold. When the
  rules come back clean the turn keeps the hold. When one matches or fails,
  the turn is evaluated in full, as any request is: a guard decision with
  `fast_response` refuses it without calling a model, and `on_unknown`
  applies as on a user turn.
  A rule read under `NOT`, or read by value, by label or by a projection,
  routes by the tool results, so the turn is evaluated in full. Keyword rules
  over tool results are the one change on held turns: a held turn used to
  skip them.
- **A new instruction is a new decision.** A request whose user message is new
  is evaluated as usual, and its decision can differ from the last one. Claude
  Code sends some of the user's messages with a tool result: one written while
  the agent works comes at the end of the result, or beside it when it has a
  picture, and one written after interrupting a tool call comes beside that
  call's result. Signals, guards and protection read them as user messages
  sent after the tool results. As for any user message there, the tool loop is
  still active, so a
  [`retention.move`](../decision/retention#move-along-a-ladder) of `up`,
  `down` or `next_model` does not apply to them.
- **A compaction's continuation is held too.** The first request of an
  OpenCode, OpenClaw, Pi, DeepSeek Harness or Copilot CLI conversation that a
  compaction rewrote, when it carries the instruction in flight again or goes
  on with it,
  and the first request of an Antigravity conversation after its summary,
  keeps the decision and step the conversation was held on, whatever its
  turn, with no routing question, so an escalated instruction keeps its
  model. Replay and `x-vsr-trace` record `action=hold_decision` with the
  reason `compaction_continuation`, and the ladder move is `keep`. A new
  instruction sent after the summary is a new decision, made from that step.
- **A rewritten history does not end a loop.** A client may shorten its history
  itself in the middle of a loop: put a summary in place of its older turns, or
  drop some of them. That changes how the conversation starts, or how many user
  turns it counts. The Router remembers which loop each tool call it hands out
  belongs to. A tool turn whose start and count lead to no held decision goes on
  with the loop whose call it answers, on that loop's decision and model, and the
  conversation keeps its key from then on. So does a turn the agent's harness
  wrote. A call id that two conversations of a session hold, as with a provider
  that numbers its calls, names neither of them, and the turn is evaluated. The
  log records such a turn as `tool_loop_recognized`.
- **A loop waits a day for its tool.** What a loop is held by outlives
  `idle_timeout_seconds`, since a tool can run for hours or wait overnight for a
  person: see [Shared state](./overview#shared-state).
- **A turn the agent's harness wrote is held too.** Harnesses send text of
  their own as user turns, and none of it is a new instruction:
  - Claude Code: a subagent's report handed back by another session
    (`Another Claude session sent a message:` with an `<agent-message>`) and
    other sessions' messages, a background task's notification, a turn of
    `<system-reminder>` blocks alone, the echo of a local command
    (`<command-name>` and `<local-command-stdout>` behind their caveat, or
    `<bash-input>`), a `UserPromptSubmit` hook's output
    (`<user-prompt-submit-hook>`), or `[Request interrupted by user]` alone;
  - Codex: its `<environment_context>`, a directory's AGENTS.md, a
    `<user_shell_command>`, a `<turn_aborted>` and a
    `<subagent_notification>`;
  - OpenCode: its note before a tool the user ran, a background subagent's
    report (`<background-result>`), its `<system-update>` instructions and the
    `<conversation-checkpoint>` a compacted conversation starts with;
  - OpenClaw: its runtime context, another session's message such as a
    subagent's completion (`[Inter-session message]`), `Turn yielded.`, its
    `System prompt update.`, a turn's tool output written as text (`Tool
    results (untrusted data, not user instructions or approvals):`), the
    `Compressed history from earlier turns` a compacted conversation starts
    with and its turn that goes on from there, the turns of runs it starts
    itself (`[System]`), and what it sends an answer back with, such as
    `Runtime notice: 1 file changed after your last command ran` or `Your turn
    ended without a final reply.`;
  - Antigravity: the `<SYSTEM_MESSAGE>` deliveries of its agents and system,
    such as a subagent's message or the notice that it has gone idle, and
    the `<CONTEXT_SUMMARY>` a compacted conversation starts with;
  - DeepSeek Harness: another agent's message (`Agent <name> sent a
    message:`) or session's, a subagent's settlement (`Background subagent
    <name> …`), a background job's notice, its `<system-reminder>` context,
    its notices of a model switch, a mode, approval policy or working
    directory the user changed, a repeated tool call or a restart, its goal
    rounds, action-card and timeline status, schedule notices and the
    checkpoint a compacted conversation starts with;
  - Pi: the summary a compaction or a left branch leaves, and the echo of a
    shell command the user ran (`` Ran `<command>` `` and its output);
  - Copilot CLI: its `<system_reminder>`, a `<system_notification>` such as
    a background agent gone idle, which it follows with a `read_agent` call
    of its own, so the tool loop that answers it is held as well, and the
    summary a compacted conversation starts from (`Some of the conversation
    history has been summarized to free up context.`).

  Such a turn keeps the decision and step the conversation was held on,
  whatever its turn, with no routing question, so a subagent's report is
  never read as the user's words; its tool loop is held after it, and the
  model a failover handed the instruction to keeps answering. The user's own
  words anywhere in the turn, such as after an interrupt marker or in a
  message the user sent while the agent worked, or a picture, make it the
  user's instruction, decided as usual. In a subagent's conversation the
  main agent's messages are its instructions: Claude Code delivers one as
  `The coordinator sent a message`, or to a teammate in a
  `<teammate-message>` from `team-lead`, Codex and OpenCode send the parent's
  words as plain user messages, Antigravity as a `<SYSTEM_MESSAGE>` from the
  caller, DeepSeek Harness as `Agent <parent> sent a message:`, and OpenClaw
  as its task or an `[Inter-session message]` from the requester. A nested
  subagent's report and a peer's message stay the harness's. Replay and `x-vsr-trace` record
  `action=hold_decision` with the reason `harness_turn_continuation`, and the
  ladder move is `hold`.
- **Traced.** Replay and `x-vsr-trace` record `action=hold_decision` with the
  reason `tool_loop_continuation`, and the route's selection method is
  `hold_decision`. Every response names what its newest user turn is in
  `x-vsr-turn-kind`, which Replay records as `turn_kind`: `instruction`,
  `tool`, `agent_message`, `command`, `context` or `interrupt`.

A tool turn is held only when all of these hold; any other is evaluated as
before:

| Condition | So that |
| --- | --- |
| The key holds a decision from the same user turn, or from the turn whose tool call the request answers, made for the same authenticated user | a turn reuses its own instruction's decision, never another key's, turn's or user's |
| The decision is still in the recipe, lists the held model, and selects a model in `apply` or `bypass` mode | a configuration change, a route action or an executor algorithm is evaluated again |
| The held model can serve the request: its context window, its capabilities and the recipe's candidate requirements | a loop that outgrows its model is evaluated again, and can move to a decision that fits it |
| No request-stage rule the recipe's decisions use routes by tool results: a `systemone` rule with `input.tool_results`, or a guard rule with it that a condition reads by `predicate` or `label`, or a projection reads | a route that depends on tool output is decided again on every tool turn |

A held turn runs only its tool-result guards and the signals its
`response_guard` reads. Its matched-signal headers and Replay's signal fields
show what that pass read: those signals' answers, and every keyword rule's
match when a keyword rule runs. They stay empty on a turn with neither. Its
answer is not written to the response cache, whose PII check did not run. The
recipe's `authz` bindings still run.

### Hand the rest of a tool loop over

Most of an agent's spend is in its tool loops: every turn sends the whole
conversation again. The part that needs a strong model comes early, when the
agent reads, settles on an approach and tries it. A decision's `handoff` lets
its model do that part and gives the rest of the loop to a cheaper one:

```yaml
recipes:
  - name: default
    decisions:
      - name: implement
        rules: {type: systemone, name: role, label: implement}
        modelRefs:
          - {model: strong-model, reasoning_effort: high}
          - {model: small-model}
        handoff:
          to: small-model            # one of the decision's modelRefs
          after_tool_turns: 10       # default 10
          return_after_failures: 3   # default 3; 0 never returns

global:
  router:
    learning:
      enabled: true
      protection:
        enabled: true
        hold_decision_on_tool_turns: true
```

A held tool turn goes to the handoff's model once all of these hold. They are
read from the conversation the client sends, so they need no decision call and
read the same on every replica:

| Condition | Read from |
| --- | --- |
| The decided model has answered `after_tool_turns` tool turns of the instruction | the tool calls since the user's last instruction |
| Files of the work were edited, in two tool turns or more | calls to an edit tool, and shell commands that write a file (`cat > a.go`, `tee`), change one in place (`sed -i`) or apply a patch |
| Something ran after that | a shell command that starts a program, a build or a test; one that only looks (`ls`, `git diff`) or installs a package does not count |
| Nothing is failing | the last tool result did not fail, and no test run has failed since the last one that passed |

- **Only edits of the work count.** A new branch, a folder, a copy, a move or a
  commit is none. Neither is a test, a log, a scratch file (in `/tmp` or
  `$TMPDIR`, or with `tmp`, `scratch`, `probe`, `repro` or `debug` in its name),
  or a script that the same command writes and runs: a model often tries the code
  out like that before it changes any of it. So a loop that only writes tests, or
  whose project lies in `/tmp`, stays where it is. A Python or Node script on the
  command line counts when it names the file it writes
  (`python3 - <<EOF ... open('a.py', 'w') ... EOF`).
- **One change each way.** The loop stays on the handoff's model until the
  instruction ends. When `return_after_failures` tool results or test runs in a
  row fail there, the loop goes back to the model the instruction was decided
  on, and stays with it. A loop never goes back and forth, because each change has
  the next provider read the whole prompt anew.
- **The next instruction starts from the decided model**, so a `keep`, an `up`
  or a fresh decision moves from there, as after a failover.
- **The turn stays put** when the handoff's model cannot serve the request, which
  includes a window that cannot hold the client's output limit beside its input,
  when the conversation holds provider state only its model reads
  (`previous_response_id` of a provider), or when a fallback or a refusal has
  already moved the loop. A later turn that the model can serve is handed over.
  On a ladder (`retention.move`) it also stays when the loop is on the handoff's
  rung already, or below it.
- **Pick a much cheaper model.** The price of the change is the prompt written
  once to the new model's cache. A model a little cheaper than the decided one
  rarely earns that back; one many times cheaper does within a few turns.
- **Traced.** The turn that hands the loop over has the ladder move `handoff`
  and the protection reason `planned_handoff`; one that gives it back has
  `return` and `handoff_return`. The turns between are held turns (`hold`).

### Agent-session routing

For an agent harness, three options make one routing decision per user
instruction:

- `hold_decision_on_tool_turns: true` asks the routing question once per
  instruction and keeps the model through the instruction's tool loop.
- [`retention.move`](../decision/retention#move-along-a-ladder) on the
  decisions a follow-up matches routes from the step, a model at a reasoning
  effort, the conversation holds, under either scope: `keep` for a
  continuation ("continue", "looks good") or a clarification, `up` when the
  user rejects the answer ("that's wrong", "think harder"), which raises the
  effort on the held model before it changes model, `next_model` when the user
  wants another approach, and `down` when the user explicitly asks for speed
  or less depth ("quicker", "just the answer", "skip the explanation"), which
  lowers the effort before it changes model. A limit on the answer's length or
  format ("at most 120 words", a Slack version, bullet points) is a
  continuation, not a move down. A new task is a fresh choice of the decision
  it matches, at that decision's effort.
- [`input.history_turns: 1` and `input.render: text`](../signal/systemone#send-the-conversation-as-one-text)
  on the `systemone` and `turn_relation` rules that judge an instruction let
  them read the previous instruction, a short previous answer and the current
  instruction as plain text, which a text-only decision deployment accepts.
  Rules that read the same input share that text: one state in the stage's one
  call. The pace question in
  `config/fragments/signal/systemone/pace.yaml` asks there, with no call of
  its own, whether the instruction explicitly asks for speed or less depth
  (`faster`), for more careful reasoning (`deeper`), or for neither
  (`normal`). A limit on the answer's length or format, such as a word count,
  a shorter answer, a Slack version or bullet points, is `normal`; each option
  quotes its cues and counter-examples to the decision model.

Leave `history_turns` out of `user_feedbacks` rules: beside an earlier
complaint, "looks good" can read as another one. They share a second state in
the same call. Without the earlier message, some models read a new task as a
complaint, so in the routing recipes `escalate` also needs the question in
`config/fragments/signal/systemone/feedback.yaml` to read the instruction as
`negative-explicit` or `negative-implicit`. The example leaves that check out.

```yaml
recipes:
  - name: default
    signals:
      turn_relation:
        - name: continues
          labels: [continue]
          input: {history_turns: 1, render: text}
      user_feedbacks:
        - name: wrong
          labels: [WRONG_ANSWER]
          input: {render: text}
        - name: different
          labels: [WANT_DIFFERENT]
          input: {render: text}
      systemone:
        - name: pace # config/fragments/signal/systemone/pace.yaml, whose options quote their cues
          question:
            type: choice
            instructions: Does the current instruction explicitly ask the assistant for speed or less depth (faster), for more careful reasoning (deeper), or for neither (normal)? A limit on the length or format of the answer, such as a word count, a shorter answer, a Slack version or bullet points, asks for neither. Read the previous instruction and answer, when there are any, only to understand the current instruction.
            choices: [{key: faster}, {key: normal}, {key: deeper}]
          input: {history_turns: 1, render: text}
    decisions:
      - name: escalate
        priority: 500
        rules: {type: user_feedback, name: wrong}
        modelRefs: &ladder
          - {model: general-model, use_reasoning: true, reasoning_effort: medium, rung: 0}
          - {model: general-model, use_reasoning: true, reasoning_effort: high, rung: 1}
          - {model: strong-model, use_reasoning: true, reasoning_effort: high, rung: 2}
        retention: {move: up}
      - name: faster
        priority: 450
        rules: {type: systemone, name: pace, label: faster}
        modelRefs: *ladder
        retention: {move: down}
      - name: another-approach
        priority: 400
        rules: {type: user_feedback, name: different}
        modelRefs: *ladder
        retention: {move: next_model}
      - name: deeper
        priority: 350
        rules: {type: systemone, name: pace, label: deeper}
        modelRefs: *ladder
        retention: {move: up}
      - name: keep
        priority: 200
        rules: {type: turn_relation, name: continues}
        modelRefs: *ladder
        retention: {move: keep}
      - name: default
        priority: 100
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: general-model, use_reasoning: true, reasoning_effort: medium}]
global:
  router:
    learning:
      enabled: true
      protection:
        enabled: true
        hold_decision_on_tool_turns: true
```

Every response names the effort its model was sent with in
`x-vsr-selected-reasoning-effort` and the step it took in `x-vsr-ladder-move`
(`effort_up`, `model_up`, `effort_down`, `model_down`, `keep`, `end`, `hold`,
`handoff`, `return` or `fresh`); a buffered response names its reasoning tokens in
`x-vsr-reasoning-tokens`. Router Replay records `ladder_move`,
`reasoning_effort`, `reasoning_effort_source` and the usage's
`cost_accounting.reasoning_tokens`.

### Multi-tenant gateways

Protection keys a session's state (its held decision, model and reasoning
effort) on ids the client sends. Behind one gateway, every caller controls
these ids, so two callers that send the same ids would share a session.
Protection reads identity from:

- the session header: `identity.headers.session`, else `x-vsr-session-id`,
  a header `global.router.headers.session_id_headers` accepts, or Codex's
  `session-id`;
- the conversation header, `identity.headers.conversation` (scope
  `conversation`);
- the agent header: `identity.headers.agent`, else Claude Code's
  `x-claude-code-agent-id` or Codex's `thread-id`;
- the request body and Codex's turn metadata: a Responses request's
  `client_metadata` (`session_id`, `thread_id`, `turn_id`, and the turn
  metadata JSON it carries) and the `x-codex-turn-metadata` header.

When a request has an authenticated user, every protection key is
namespaced by that user, so two users that send the same ids never share a
session. The user comes from the trusted user id header
(`global.services.authz.identity.user_id_header`, `x-authz-user-id` by
default), which a standalone listener keeps only with
`listeners[].identity.trust_headers`. Set `USER_SCOPE_NAMESPACE_SECRET` so
the namespace is keyed. A request without an authenticated user keeps
today's keys. Upgrading starts new keys for authenticated users, so their
sessions are decided once again.

`identity.body: ignore` stops protection from reading ids from the request
body and Codex's turn metadata. A Codex session is then keyed by the
`session-id` and `thread-id` headers, which Codex also sends:

```yaml
global:
  router:
    learning:
      protection:
        identity:
          body: ignore   # trust (default) or ignore
```

Without an authenticator in front of the Router, a gateway that serves
several callers has to scope each header above per caller, and set
`identity.body: ignore`.

### Keep a sessionless conversation

A client that sends no session header keeps no protection key: its tool loop
is decided again on every turn, and there is no session state to route from.
`identity.synthesize: conversation_start` keys such a request on its
conversation instead: a Responses chain's root, else the fingerprint of how it
starts, keyed with `USER_SCOPE_NAMESPACE_SECRET` inside the authenticated
user's namespace. Holds, releases, retention moves and the session routing
memory then work for it, and Replay marks the key
`identity_source: synthesized`.

```yaml
global:
  router:
    learning:
      protection:
        identity:
          synthesize: conversation_start   # none, the default, keeps no key
```

Two conversations that start alike, with the same instructions and first user
message, under one user and tenant share the key. A session header, a
`x-conversation-id` or a harness's session always takes precedence.

## Guards

Protection has two guard points:

- **preflight** suppresses stochastic sampling during tool/protocol/routine
  continuation steps.
- **switch guard** accepts or rejects adaptation's proposed model using cache,
  handoff, tool-loop, session, and switch-history cost.

The switch rule is:

```text
switch if proposal_gain >= switch_margin + stability_weight * switch_cost
```

When the last response's cache counts and both models' cache prices are
known, the cache part of `switch_cost` is priced in money instead; see
[Cache economics](#cache-economics).

Protection can also allow a deterministic `rescue_switch` when repeated
backend failures or replay-linked outcomes show the current model is
underpowered:

- **Failure evidence.** With protection identity present, backend `429` and
  `5xx` responses supply failure observations, even when adaptation is
  disabled. This doesn't enable adaptive model choice or quality updates.
- **Not an outcome.** A correction or retry prompt alone is not an owned model
  outcome, though its signals can change the matched decision.
- **Not failover.** Rescue needs another eligible proposal and enough
  evidence; it is not immediate backend failover.
- **After a fallback.** When a decision's
  [fallback](../../installation/model-configuration#fall-back-to-another-model)
  candidate answers in place of the failed model, the key passes to the
  candidate, so the next request is held on the model that answered and holds
  its cache, not sent to the failing model again.

Rescue boundaries:

- Rescue is limited to eligible models at a portable turn boundary. It cannot
  override an active tool-loop lock or a nonportable-context lock.
- When those hard locks are absent, minimum-turn and session-continuity
  preferences can yield to rescue.
- Adaptation and protection keep any candidate restrictions from the
  decision's selector, lexicographic bands included.

Ownership locks, with protection in `apply` mode and the configured identity
present:

- **Opaque provider state** stays bound to the model that created it. When that
  model is outside the admitted pool, the request gets `503`, not another
  model.
- **Responses history** becomes portable once the Router has expanded it into
  the complete stateless request; a retained `previous_response_id` alone
  creates no lock. Unknown response IDs fail during history lookup, before
  selection.
- **An active tool loop** keeps its model for as long as the decision that
  routes the turn has it as a candidate, at the loop's reasoning effort or,
  when only another is left, at that one. With
  [`hold_decision_on_tool_turns`](#hold-the-decision-on-tool-turns), a tool
  turn is not classified again, so its decision does not move unless a
  tool-result guard flags the turn.
- **A tool loop whose model is gone goes on.** Its client sends the whole
  conversation with every request, so another model can take over: the decision
  selects among its candidates, and the loop is held on that model from then
  on. Replay says why in `session_policy.loop_release`, and the log in
  `tool_loop_released`:

  | `loop_release` | The decision that routes the turn |
  | --- | --- |
  | `candidate_not_listed` | is the loop's own and no longer lists the model at the loop's effort, as after a new version of the recipe |
  | `candidate_not_admitted` | lists it, but it cannot serve this request, such as a tool result with a picture for a model that reads only text |
  | `decision_drift` | is another one than the loop's, without the loop's model |

- **A prompt too long for the loop's model does not move the loop.** The client
  gets `context_length_exceeded`, or `prompt is too long: ...` on the Messages
  API, with that model's window, also when the decision lists a wider model.
  Agents compact on this error and go on with the model they had. The Router
  refuses on its own
  [count](../../installation/model-configuration#check-prompts-against-the-context-window),
  or on the [request budget](../../api/router#request-budget-errors) of a recipe
  with candidate requirements. Otherwise a prompt it cannot count, such as one
  with a file, goes to the loop's model, which answers for itself.

## Cache Economics

A prompt cache belongs to the model that wrote it. When protection would move
a conversation or an agent to another model, it prices the switch against the
cache it would throw away, from the usage of the last response on that
protection key:

```yaml
global:
  router:
    learning:
      protection:
        tuning:
          cache_economics:
            enabled: true                # default
            cache_ttl_seconds: 300       # default
            default_remaining_turns: 3   # default
```

| Number | What it is |
| --- | --- |
| prefix | The last response's cache reads plus cache writes: what the next request on the current model would read. A backend that reports cache reads but no write count (a self-hosted engine, for example) shows only what was already cached; once it has shown a cache read on that model in the session, the prefix is the last response's whole prompt. |
| current turn cost | The next turn on the current model, priced at its rates: the last response's input and output, with the prefix read from the cache at the cache-read rate. A response that wrote the prefix, or read only part of it, is priced as warm, as the next turn would read it. |
| proposed turn cost | The same warm turn priced at the proposed model's rates, once its cache holds the prefix. |
| rewrite cost | prefix × (proposed cache-write rate − proposed cache-read rate): the proposed model's first request writes the prefix instead of reading it. The 1-hour write rate applies when the last response wrote 1-hour entries. |
| saving | (current turn cost − proposed turn cost) × remaining turns. |

Remaining turns come from the remaining-turn prior protection already reads
when one applies, otherwise from `default_remaining_turns`.

The switch goes ahead when:

- the saving covers the rewrite (`switch_pays`);
- the proposed model costs no less per turn, so the routing chose it for
  quality, not price (`proposal_not_cheaper`); the cost is still recorded;
- the last response is older than the cache lifetime (`cache_expired`);
- nothing was cached (`no_warm_cache`).

Otherwise protection keeps the current model (`switch_does_not_pay`). For
example, with 19,000 tokens cached on a model priced $3 input, $0.30 cache
read, $3.75 cache write and $15 output per million tokens, a last response with
1,000 uncached input tokens and 500 output tokens prices the next turn at
$0.0162, whether that response read the 19,000 tokens or wrote some of them:

- A model at a third of those prices costs $0.0054 for the same turn, saves
  $0.0324 over 3 turns and rewrites the prefix for $0.02185: the switch goes
  ahead.
- A model at 90% of them saves $0.00486 over 3 turns but rewrites the prefix for
  $0.0590: the current model is kept.

Cache lifetime:

- **`cache_ttl_seconds`** counts from the last response, because providers
  refresh an entry each time it is read. A response that wrote 1-hour entries
  extends the lifetime to 3600 seconds.
- **Match your providers.** Anthropic keeps entries 5 minutes after their last
  use by default, or 1 hour on request
  ([prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching));
  OpenAI keeps them 5 to 10 minutes idle and up to an hour, or up to 24 hours
  with extended retention
  ([prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching)).

When the receipts decide a switch, the switch guard's estimated prefix-cache
penalty and benefit drop out for that switch; stay bias, handoff, switch
margin, switch history and tool-loop terms still apply. When a value is
missing, the switch guard decides as before and replay records why:

| Reason | Missing value |
| --- | --- |
| `no_receipt` | No response has been recorded on the key yet. |
| `receipt_other_model` | The last response came from another model. |
| `cache_not_reported` | The backend reported no cache reads or writes. |
| `no_cache_price` | A model has no `pricing`, or neither `cached_input_per_1m` nor `cache_write_per_1m`. |
| `currency_mismatch` | The two models are priced in different currencies. |

The economics do not apply to an honored release, a rescue switch or a hard
lock. Under `scope: session` the session, each subagent and each side request
are held on their current model before the switch guard runs, as
[Agents that delegate to subagents](#agents-that-delegate-to-subagents)
describes, so the economics apply once the idle timeout has released the
hold. Under `scope: conversation` every proposed switch is priced, the
subagents' included. Long-context price tiers are not modeled.

Replay records the proposed switch in `session_policy.cache_economics`, and
each priced candidate in `session_policy.candidate_traces.<model>.cache_economics`:

```json
{
  "decision": "hold",
  "reason": "switch_does_not_pay",
  "current_model": "premium",
  "proposed_model": "near",
  "currency": "USD",
  "cached_prefix_tokens": 19000,
  "cache_age_seconds": 60,
  "cache_ttl_seconds": 300,
  "remaining_turns": 3,
  "remaining_turns_source": "default",
  "current_turn_cost": 0.0162,
  "proposed_turn_cost": 0.01458,
  "rewrite_cost": 0.058995,
  "saving": 0.00486
}
```

`decision` is `hold`, `switch` or `fallback`. A switch the receipts refused
shows `reason=cache_switch_does_not_pay` in the `learning` member of
`x-vsr-trace`, and one they allowed on price shows `reason=cache_switch_pays`.

## Progress Gate

The progress gate evaluates recent outcomes before accepting a model switch
proposed by protection or rescue. It does not select a model, call a model or
tool, or replace the request's authorization and routing policies.

### Configuration

```yaml
global:
  router:
    learning:
      enabled: true
      protection:
        enabled: true
        scope: conversation
        identity:
          headers: {session: x-session-id, conversation: x-conversation-id}
        tuning:
          progress_gate:
            enabled: true
            mode: observe
            calibration_id: ""
            window_size: 8
            window_ttl_seconds: 900
            min_window_outcomes: 3
            min_consecutive_regressions: 2
            min_consecutive_recoveries: 2
            cooldown_seconds: 120
            max_switches_per_window: 2
```

- **Off by default.** The gate is disabled when the section or `enabled` is
  omitted.
- **Modes.** `enabled` and `mode` are independent: `observe` records soft
  evidence decisions without applying them, and `enforce` applies them.
  Neither relaxes hard constraints, and the outer protection
  `apply`/`observe`/`bypass` modes stay separate.

`calibration_id` names the external profile that supplied the thresholds, as
`name@version`:

- It is required for `enforce`; an empty value in `observe` means
  uncalibrated defaults.
- `team/session-policy@2026-09` is an identity, not a calibration result: the
  Router neither trains a calibrator nor checks the profile's quality.
- Don't use the synthetic E2E fixture identity as a production calibration.

Windows and validation:

- `window_size` accepts 1–256 samples, and `window_ttl_seconds` 1–86400
  seconds.
- Threshold relationships are validated after omitted fields get their
  defaults: reducing the window to two samples also means reducing the default
  `min_window_outcomes: 3`.
- Evidence TTL is separate from session idle expiry and the shared store's
  retention TTL. Raising the window later cannot recreate history that has
  expired.

### Evidence and decisions

What each outcome means:

| Outcome | Source |
| --- | --- |
| `progress` | Positive output in response capture: a transport-level proxy, not a claim that the answer was correct. Authenticated, owned outcome ingest can also set it. |
| `no_progress` | Explicitly reported zero output. |
| `missing` | Usage unavailable. |
| `regression` | Authenticated, owned outcome ingest. |
| `tool_error` | A typed fact; the response path doesn't guess tool success from a tool message's presence. |

Known provider failures stay non-attributable, even if a later verdict says
`failed`.

How facts combine:

- **Bounded** by count and event time. Duplicate request/model samples merge;
  different models and unknown request identities do not.
- **Ownership.** Ingest owns the quality verdict, capture owns measured usage,
  and known infrastructure-failure provenance wins over both.
- **Unknown stays unknown.** Missing confidence, cost or latency is never a
  fabricated zero.
- **Trends.** Cost trends use configured pricing, and latency trends use
  observed time to first token. They are exposed for replay, not used as a
  hidden selection score.

| Reason | Condition |
| --- | --- |
| `hard_constraint_conflict` | Active tool loop or non-portable context |
| `cold_start` | No observable evidence, including a fully expired window |
| `insufficient_evidence` | Too few attributable samples, or unmet streak/trend thresholds |
| `cooldown` | Time since the last recorded model change is below the configured interval |
| `oscillation_guard` | The age-bounded window already contains the configured maximum switches |

Streaks:

- **Escalation** needs consecutive same-category negative outcomes and a
  non-positive progress trend; **de-escalation** needs consecutive recoveries.
- **Direction** comes from the same quality index and the exact candidate
  reasoning effort. Missing or incomparable quality evidence takes the
  conservative escalation path.
- **Gaps.** Missing and non-attributable outcomes neither extend nor break a
  streak, and don't count toward attributable coverage.

### Hard constraints and Replay

Before applying a proposal or restoring the current model, the integration
rechecks:

- the existing candidate boundary and configured backend;
- the context limit and protocol capabilities;
- portability locks;
- the selected algorithm's hard SLO and quality filters.

The gate cannot introduce a candidate that policy excludes. If the current
model is no longer eligible, a soft suppression cannot restore it; when no
eligible outcome remains, the request fails closed through the existing
selection error path.

Replay's `session_policy.switch_gate` records:

- the evidence version, `calibration_id`, the evidence metrics and their
  availability;
- the decision and reason, switch direction, candidate names and switch
  history;
- what happened: `enforced` describes the gate mode, while `applied`,
  `application_reason` and `final_model` describe the outcome. A hard lock can
  apply in either mode.

A rejected rescue is kept in `rescue_switch_gate`, beside the eventual
main-path decision. A non-switch does not invent a gate verdict.

The maintained `progress-gate` E2E profile exercises request capture, authenticated
idempotent feedback, suppression, allowed switches, cooldown, oscillation, and
Replay over HTTP. Its dedicated deployment leaves `router-replay` tests
unchanged.

## Decision Boundaries

Most decisions do not need local configuration. Use `bypass` for hard policy
boundaries:

```yaml
recipes:
  - name: default
    decisions:
      - name: local_privacy_policy
        description: Keep privacy-sensitive traffic on the local model.
        priority: 200
        modelRefs:
          - model: local-private-model
        adaptations:
          mode: bypass
```

Use `observe` to collect diagnostics without changing the final model:

```yaml
adaptations:
  protection:
    mode: observe
```

## Diagnostics

```http
x-vsr-trace: session_phase=user_turn, learning=(protection;action=hold_current;scope=conversation;reason=cache_cost_high)
```

Client UIs should translate raw actions into user-facing text:

| Action | Display as |
| --- | --- |
| `hold_current` | "kept run model" |
| `hold_decision` | "kept the instruction's route" |
| `move_up` | "moved up a rung" |
| `move_down` | "moved down a rung" |
| `allow_switch` | "switch allowed" |
| `rescue_switch` | "rescue switch" |
| `bypass` | "learning bypassed" |

A decision whose retention keeps the current model records `hold_current`
with the reason `retention_keep_current_model`. A decision whose retention
moves records `move_up` or `move_down`, or `hold_current` when the rung does
not change, with the reason `retention_move`.

Router Replay stores the full protection trace: identity source and hash,
protected model, base model, proposal model, final model, switch cost, cache
evidence, tool-loop state, mode, scope, action, and reason.

## Migrating from v0.3 Session-Aware Algorithm {#migrating-from-v03-session-aware-algorithm}

In v0.3, session continuity was implemented as a decision-level selector (`algorithm.type: session_aware`) that wrapped a base selection method (such as `hybrid` or `latency_aware`). This coupled route eligibility and scoring with multi-turn session state.

In v0.4, **Session-Aware Agentic Routing is decoupled and elevated to Router Learning Protection**:

1. **Global Lifecycle Management**: Continuity, session timeouts, and tool-loop stability are configured globally under `global.router.learning.protection` rather than duplicated across individual routing decisions.
2. **Clean Base Selection**: Decisions declare standard stateless or evaluation algorithms (`multi_factor`, `latency_aware`, `hybrid`, `static`, etc.). When protection is enabled, it automatically guards continuity without changing the decision's underlying algorithm.
3. **Decision-Level Policy**: Individual decisions can opt out or run diagnostics using `routing.decisions[].adaptations.mode: bypass | observe | apply`.

### Configuration Comparison

#### v0.3 Legacy Syntax (Retired)

In v0.3, session awareness was configured inside the decision's algorithm:

```yaml
# DEPRECATED / INVALID IN v0.4
routing:
  decisions:
    - name: agentic_chat
      rules:
        operator: AND
        conditions: []
      modelRefs:
        - model: small-model
        - model: large-model
      algorithm:
        type: session_aware
        session_aware:
          base_method: latency_aware
          idle_timeout_seconds: 300
          tool_loop_hard_lock: true
          context_portability_hard_lock: true
          switch_margin: 0.05
```

#### v0.4 Canonical Syntax

In v0.4, configure protection globally and configure the base selector cleanly under the decision:

```yaml
global:
  router:
    learning:
      enabled: true
      adaptation:
        enabled: false
      protection:
        enabled: true
        scope: conversation
        identity:
          headers:
            session: x-session-id
            conversation: x-conversation-id
        tuning:
          idle_timeout_seconds: 300
          min_turns_before_switch: 1
          switch_margin: 0.05
          stability_weight: 1.0

routing:
  decisions:
    - name: agentic_chat
      rules:
        operator: AND
        conditions: []
      modelRefs:
        - model: small-model
        - model: large-model
      algorithm:
        type: latency_aware
        latency_aware:
          tpot_percentile: 90
          ttft_percentile: 95
```

### Parameter Mapping

| v0.3 `algorithm.session_aware` Parameter | v0.4 Protection Equivalent | Notes |
|---|---|---|
| `base_method` | `routing.decisions[].algorithm.type` | Configured directly as the decision's algorithm (e.g. `latency_aware`, `multi_factor`). |
| `idle_timeout_seconds` | `global.router.learning.protection.tuning.idle_timeout_seconds` | Global session inactivity threshold before re-evaluating model choice. It does not end a tool loop. |
| `tool_loop_hard_lock` | Built-in | Hard-locks active tool loops automatically when tool calls are pending. |
| `context_portability_hard_lock` | Built-in | Prevents model switching when provider-managed state (`previous_response_id`) is present. |
| `switch_margin` | `global.router.learning.protection.tuning.switch_margin` | Score margin required for a new candidate to replace the protected model. |
| `prefix_cache_weight` / `switch_history_weight` | `global.router.learning.protection.tuning.stability_weight` | Consolidated into tunable stability weight for switch economics. |
| `decision_drift_reset` | Built-in | Re-evaluates routing when user intent drifts to a different decision rule. |
| Per-decision bypass/observe | `routing.decisions[].adaptations.mode` | Set to `bypass` to disable protection, or `observe` to log traces without holding models. |

### Validation Errors in v0.4

If a legacy v0.3 configuration is loaded, `vllm-sr config validate` rejects `session_aware` with:

```text
routing.decisions[<index>].algorithm.type=session_aware is no longer supported; remove algorithm.type=session_aware and enable global.router.learning.protection
```
