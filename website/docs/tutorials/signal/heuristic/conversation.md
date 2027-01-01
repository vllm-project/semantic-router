---
title: Conversation Signal
description: conversation routes on chat structure and protocol facts, such as message count, developer instructions, available tools, explicit tool-use constraints, or an active tool loop.
---

# Conversation Signal

## Overview

`conversation` routes on chat structure and protocol facts, such as message
count, developer instructions, available tools, explicit tool-use constraints,
or an active tool loop. Define these rules under `recipes[].signals.conversation`.

This family is heuristic: it inspects the request's `messages[]` and `tools[]` arrays without any model inference.

## Key Advantages

- Routes agentic (tool-heavy) requests to capable models without keyword heuristics.
- Distinguishes single-turn from multi-turn conversations at the structural level.
- Uses an in-memory scan of already-parsed request fields; no model inference is required.
- Produces named signals that projections and decisions can consume like any other family.

## What Problem Does It Solve?

Modern LLM requests vary dramatically in shape. A simple "What is 2+2?" is structurally different from an agentic coding session with developer instructions, three tool definitions, and multiple tool-call cycles. `conversation` turns these structural differences into stable named signals so the decision tree can route each shape to the right model tier.

## When to Use

Use `conversation` when:

- routing depends on conversation depth (single-turn vs multi-turn)
- agentic requests with tool definitions should go to more capable models
- the presence of a developer message changes routing policy
- you need to count tool-call cycles to detect complex agentic workflows

## Configuration

```yaml
recipes:
  - name: default
    signals:
      conversation:
        - name: multi_turn_user
          description: At least two user messages.
          feature:
            type: count
            source:
              type: message
              role: user
          predicate:
            gte: 2
        - name: has_developer_message
          description: Request includes a developer message.
          feature:
            type: exists
            source:
              type: message
              role: developer
        - name: tool_heavy
          description: Three or more tool definitions.
          feature:
            type: count
            source:
              type: tool_definition
          predicate:
            gte: 3
```

## Feature Types

| `feature.type` | Description | Predicate required? |
|---|---|---|
| `count` | Counts matching items. Returns the raw integer. | Yes |
| `exists` | Returns 1.0 if at least one item matches, else 0.0. | No (implicit boolean) |

## Source Types

| `source.type` | Optional `role` | Description |
|---|---|---|
| `message` | `user`, `assistant`, `system`, `developer`, `tool`, `non_user`, or empty (all) | Counts messages, optionally filtered by role. |
| `tool_definition` | — | Counts entries in the request-level `tools[]` array. |
| `tool_choice_required` | — | Returns 1 when the request protocol requires a tool call, including a named tool choice. |
| `tool_choice_none` | — | Returns 1 when the request protocol explicitly forbids tool calls. |
| `assistant_tool_call` | — | Counts `tool_calls` across all assistant messages. |
| `assistant_tool_cycle` | — | Counts `tool` role messages (completed tool results). |
| `active_tool_loop` | — | Returns 1 when the request tail is actively continuing a tool loop: the last assistant message requests a tool, the last message is a tool result, or the latest user turn directly follows a tool result. A system message inside the conversation, which Claude Code inserts after a tool result or the user's message, is passed over. Older unmatched or completed calls do not keep later turns in the tool loop. |
| `flow_tool_state` | — | Returns 1 only when the request ends with a Router Flow tool result carrying resumable workflow state. Historical Flow tool results do not match. |
| `invalid_tool_call` | — | Counts tool calls in the last assistant message whose arguments miss a required property of the named tool's schema, or are not a JSON object at all. |
| `failed_tool_result` | — | Counts the failed tool results of the current user turn since the last two successful results in a row. See [Escalate when tool calls keep failing](#escalate-when-tool-calls-keep-failing). |
| `last_tool_call` | — | Counts the tool calls of the latest assistant turn, the latest run of consecutive assistant messages: every call, the calls named in `tools`, or the calls that match an entry of `calls`. With `match: no_match` it counts the calls that match no entry. |
| `failed_test_result` | — | Counts the test runs of the current user turn whose summary reports a failure, since the last run whose summary reports none. See [Read how the turn is going](#read-how-the-turn-is-going). |
| `interrupted_turn` | — | Returns 1 when the user stopped the assistant since it last spoke, as the harness marks it in the conversation. |
| `repeated_instruction` | — | Counts how many times in a row the current user instruction has been sent again: 1 when it repeats the instruction before it, 2 when that one was a repeat too. See [Tell a retry from a loop](#tell-a-retry-from-a-loop). |
| `turn_image` | — | Counts the images in the messages since the assistant last spoke: the user's newest message, or the newest tool results. Images from earlier turns, which the client sends again, do not count. |
| `session_idle_seconds` | — | Seconds since the session's last answer ended, from the [session's routing memory](../../learning/session-memory). Resolves to 0 for a session the Router does not remember, and always without `protection.session_policy`. |
| `turn_index` | — | Zero-based user turn index within the session. Tool continuations (tool results, including tool-result text the client sent as user content) are grouped with the user message that started them, matching the router-replay turn semantics. Resolves to 0 when no user history is visible. |
| `session_history_tokens` | — | Estimated token size of the conversation history the request carries, excluding the current user message. Resolves to 0 when no history is visible. |

To route on images anywhere in the conversation, use an
[`input_modality`](./input-modality) rule with `modality: image`. It matches
every request after an image until the client compacts the conversation, so a
decision that should serve only the instruction an image came with reads
`turn_image` instead.

### Session-position example

`turn_index` enables position-aware policies, such as only allowing a cheaper
lane once a session has progressed past its early exploration turns:

```yaml
recipes:
  - name: default
    signals:
      conversation:
        - name: late_session
          description: Third or later user turn of the session.
          feature:
            type: count
            source:
              type: turn_index
          predicate:
            gte: 2
```

`turn_index` counts user turns, not tool steps: a tool result the client sends
as user content is grouped with the turn that started it, so a single-prompt
coding-agent session keeps `turn_index: 0` for its whole tool loop. Gate agent
loops on `assistant_tool_cycle` or `session_history_tokens` instead.

## Routing on What the Agent Just Did

`last_tool_call` describes the agent's previous turn, so a decision can route each
turn of an agent session by what that turn did. A `calls` entry matches a call
whose name is in `tools` (any name when `tools` is empty) and, when `pattern` is
set, whose `argument` matches it. `argument` names a string field of the call's
JSON arguments, such as Bash's `command` or Codex's `exec_command` `cmd`. When
the arguments are not a JSON object, or that field is missing, null or not a
string, the entry does not match, whatever the pattern. Without an `argument`,
the pattern reads the raw arguments, and an entry without a `pattern` matches on
the name alone. Patterns are RE2 regular expressions. `tools` and `calls` cannot
both be set on one source.

Coding agents read files through shell tools as often as through read tools, so a
read-only turn has to be judged by the command as well as the tool name. The
pair below matches a turn that only read: at least one read call, and no call
that is not a read. The command pattern is a lexical heuristic, not a guarantee
that a command cannot write: it accepts one command from a short list, with no
chaining, pipe, redirection, substitution or line break. It leaves out commands
such as `find`, `sed` and `git diff`, which can write through an option, but some
listed commands can too (`git log --output`, `tree -o`), so it decides which model
serves a turn and is no permission check. In a Responses history each call of a
turn is its own item, and consecutive assistant items count as one turn. Tool
results that follow the calls do not end the turn.

```yaml
recipes:
  - name: default
    signals:
      conversation:
        - name: last_turn_read
          description: The previous assistant turn read files.
          feature:
            type: count
            source:
              type: last_tool_call
              calls:
                - tools: [Read, view_image]
                - tools: [Bash]
                  argument: command
                  pattern: '^[ \t]*(ls|cat|head|tail|wc|file|stat|rg|grep|tree|pwd|git (status|log|show))([ \t][^;&|<>\n`$]*)?$'
                - tools: [exec_command]
                  argument: cmd
                  pattern: '^[ \t]*(ls|cat|head|tail|wc|file|stat|rg|grep|tree|pwd|git (status|log|show))([ \t][^;&|<>\n`$]*)?$'
          predicate:
            gte: 1
        - name: last_turn_other
          description: The previous assistant turn made a call that is not a read.
          feature:
            type: count
            source:
              type: last_tool_call
              calls:
                - tools: [Read, view_image]
                - tools: [Bash]
                  argument: command
                  pattern: '^[ \t]*(ls|cat|head|tail|wc|file|stat|rg|grep|tree|pwd|git (status|log|show))([ \t][^;&|<>\n`$]*)?$'
                - tools: [exec_command]
                  argument: cmd
                  pattern: '^[ \t]*(ls|cat|head|tail|wc|file|stat|rg|grep|tree|pwd|git (status|log|show))([ \t][^;&|<>\n`$]*)?$'
              match: no_match
          predicate:
            gte: 1
```

A decision whose rule is `last_turn_read AND NOT last_turn_other` then sends the
turn after a read-only turn to a cheaper model. A turn with no call never counts
as a read, and neither does a shell call whose arguments the pattern cannot read.
The source reads only the history the request carries, so after compaction it
judges the latest assistant turn that compaction kept.

## Decision Usage

```yaml
recipes:
  - name: default
    decisions:
      - name: agentic_routing
        description: Send tool-heavy chats to an agent-capable model.
        priority: 100
        rules:
          operator: AND
          conditions:
            - type: conversation
              name: tool_heavy
            - type: conversation
              name: multi_turn_user
        modelRefs:
          - model: gpt-4o
```

## Escalate When Tool Calls Keep Failing

An agent whose tool calls keep failing is often on a model too weak for the
step. A `failed_tool_result` rule lets a recipe send those requests to a
stronger model and bring the session back once the tools work again. Nothing
changes until a recipe declares the rule and a decision routes on it.

```yaml
recipes:
  - name: agent
    signals:
      conversation:
        - name: repeated_tool_failures
          description: Two tool results of the current turn failed.
          feature:
            type: count
            source:
              type: failed_tool_result
          predicate:
            gte: 2
    decisions:
      - name: escalate_on_tool_failures
        priority: 200
        rules:
          type: conversation
          name: repeated_tool_failures
        modelRefs:
          - model: premium-ref
      - name: default_route
        priority: 1
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: qwen-chat
```

**What counts as a failure.** The Router reads only the status markers a
client puts in the request, never the wording of an error. Each tool result
is a failure, a success, or neither, and a result that is neither leaves the
count as it is:

- Anthropic Messages: a `tool_result` block with `is_error: true` is a
  failure, whatever the tool. Claude Code sets it when a command exits
  nonzero, when a tool reports an error such as a missing file, when a tool
  call is denied permission, and when the user rejects the call. The cause is
  not read, so a denied write counts like a failed build. A success is a
  result of Claude Code's `Bash` tool without that flag, for a command run in
  the foreground. A result of any other tool without the flag, such as a read
  or a background command's start, is neither: it does not show that the
  failing work now succeeds.
- OpenAI Responses and Chat Completions: a tool output has no status field.
  The one marker the Router reads is the exit code Codex writes above the
  output of its shell tools, `exec_command` and `write_stdin`, and `shell` and
  `shell_command` in older Codex versions: `Process exited with code N` or
  `Exit code: N`. That header ends with an `Output:` line, and it counts only
  when every line above that line is one Codex writes there (`Chunk ID`,
  `Wall time`, the exit code, `Process running with session ID`,
  `Original token count`, `Total output lines`). Nothing a command prints and
  no text another tool returns can pass for a status. Exit code 0 is a
  success, any other code a failure, and a command still running is neither.
  Every other tool's output is neither, among them `apply_patch`,
  `update_plan`, MCP tools, and the `exec` tool of Codex code mode, whose
  result carries a command's exit code only when the script prints it.
- A Chat client without that header never escalates, since its tool messages
  carry no marker at all.
- The classify API reads Chat Completions messages, so it counts as live
  routing does for a Chat request: Codex shell results whose assistant
  message names the tool in `tool_calls`. Its messages have no `is_error`,
  so a Claude Code history sent through it counts no failures.

**When it starts and when it returns.** The count runs over the tool results of
the current user turn, in order. A failed result adds one, two successes with
no failure between them reset it to zero, a result that is neither changes
nothing, and a user message that is not sent with tool results starts a new
turn at zero. So does what the user wrote while Claude Code worked, or after
interrupting a tool call, which it does send with tool results.
With `gte: 2`, two failures escalate,
the escalation holds through one success, and the request after the second
success in a row matches the normal decision again. A failure between single
successes keeps counting, so alternating results escalate once and stay there
instead of switching models on every request. The count comes from the
history the client resends, so it needs no session state and gives the same
answer on every replica.

**Prompt cache.** The stronger model has not cached the conversation, so the
first escalated request starts its prompt cache cold. Whether the worker still
holds its cached prefix when the session returns depends on how long its
backend keeps it. The two-success reset keeps the switches to one each way per
run of failures.

**API format.** Give the models of both decisions an API format that keeps
the client's markers, or translation refuses the request: a Claude Code
request sent to a Chat Completions model would lose `tool_result.is_error`,
which the Router refuses unless `global.router.allow_lossy_translation` lists
it.

**Session protection.** Router Learning protection keeps a session on its
model, also inside a tool loop, but a change of matched decision releases it,
so the escalation and the return both take effect. Protection still holds the
session on its current model while that model is a candidate of the matched
decision, so list the stronger model only in the escalation decision. If the
normal decision listed it as well, the session would stay on it after the
return.

**Seeing why.** The response names the decision in `x-vsr-selected-decision`
and the model in `x-vsr-selected-model`. The replay record lists the rule
under `signals.conversation` and the count under `signal_values`, as
`conversation:repeated_tool_failures`, and `x-vsr-trace` lists
`conversation:repeated_tool_failures` under `signals` for a caller allowed to
see it.

## Read How the Turn Is Going

Three more sources say how an agent's work is going, from the conversation the
client resends: whether its test runs fail, whether the user stopped it, and
whether the user sent the same instruction again. Like `failed_tool_result`
they need no session state and read the same on every replica.

```yaml
recipes:
  - name: agent
    signals:
      conversation:
        - name: failing_tests
          description: A test run of the current turn failed.
          feature:
            type: count
            source:
              type: failed_test_result
          predicate:
            gte: 1
        - name: interrupted
          description: The user stopped the assistant since it last spoke.
          feature:
            type: exists
            source:
              type: interrupted_turn
        - name: repeated_instruction
          description: The current instruction repeats the previous one.
          feature:
            type: exists
            source:
              type: repeated_instruction
```

**What counts as a test run.** A tool result is a test run when one of its
last 40 lines is the summary a test runner ends its output with, in the
runner's own format:

| Runner | Fails on | Passes on |
| --- | --- | --- |
| pytest | `=== 1 failed, 2 passed in 0.12s ===`, or the same counts bare under `-q`, with any failure or error | the same line with passes and no failure or error |
| Python unittest | `FAILED (failures=N)` or `FAILED (errors=N)` below `Ran N tests in Xs` | `OK` below `Ran N tests in Xs` |
| go test | `--- FAIL: TestName (0.00s)`, or `FAIL <package> <time>` or `FAIL <package> [build failed]` | `ok <package> <time>` with no failing line |
| Jest | `Tests: 1 failed, 5 passed, 6 total` | `Tests: 6 passed, 6 total` |
| Vitest | `Tests 2 failed \| 10 passed (12)` | `Tests 12 passed (12)` |
| cargo test | `test result: FAILED. ...` | `test result: ok. ...` |

The last summary in the result wins, so a run that fails and then passes on
a retry passes. Output that only mentions failures, such as a log line or a
task description, is no summary, and a bare `FAIL` line is not go's. The text
is read whatever the tool, so a CI log an agent fetches counts when it ends
with a runner's summary. The count runs over the test runs of the current user
turn: a failing run adds one, a passing run resets it to zero, a result with
no summary changes nothing, and a new user turn starts at zero, as it does for
the count of failures.

**Interrupts.** Claude Code writes `[Request interrupted by user]`, or
`[Request interrupted by user for tool use]`, as user text when the user stops
the assistant. `interrupted_turn` is 1 from that marker until the assistant's
next message, so it describes the instruction the user writes next, and its
tool loop no longer reads it.

**Repeated instructions.** `repeated_instruction` compares the current user
instruction with the ones right before it, ignoring case, spacing and
punctuation, and counts those that say the same, up to 16.
User text sent with tool results continues the turn and is no instruction,
unless the user wrote it while the agent worked or after interrupting a tool
call, and neither is an interrupt marker. It holds through the instruction's tool
loop. A reworded instruction is not a repeat; to read those, ask the decision
model, as the `feedback` question in
[`config/fragments/signal/systemone/feedback.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/systemone/feedback.yaml)
does.

The classify API reads Chat Completions messages the same way, so a preview
reports the same three values as live routing for a Chat request. The replay
record lists each value under `signal_values`, as
`conversation:failing_tests` for the example above. See
[`config/fragments/signal/conversation/turn-outcome.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/conversation/turn-outcome.yaml).

## Tell a Retry From a Loop

A user who sends an instruction again usually did not get what they asked for,
and a stronger model may do better. A loop or a schedule sends one instruction
over and over because it is due, whatever the last answer was: an agent told to
go on until the work is done, or a check that runs every few hours in one long
session. Two more facts tell them apart:

```yaml
recipes:
  - name: agent
    signals:
      turn_relation:
        - name: asked_again
          labels: [reask]
      conversation:
        - name: loop
          description: The third time in a row or later.
          feature:
            type: count
            source:
              type: repeated_instruction
          predicate:
            gte: 2
        - name: idle_half_an_hour
          description: The session's last answer ended at least 30 minutes ago.
          feature:
            type: count
            source:
              type: session_idle_seconds
          predicate:
            gte: 1800
    decisions:
      - name: retry
        priority: 200
        rules:
          operator: AND
          conditions:
            - {type: turn_relation, name: asked_again}
            - {operator: NOT, conditions: [{type: conversation, name: loop}]}
            - {operator: NOT, conditions: [{type: conversation, name: idle_half_an_hour}]}
        modelRefs:
          - model: premium-ref
```

A session that has been idle for longer than its provider keeps a prompt cache
has no warm model to stay on either, so `session_idle_seconds` also serves a
decision that would otherwise keep one.

## Dependencies and Limitations

The signal inspects the incoming `messages`, `tools`, and tool-choice controls
but does not persist them. `tool_choice` is an execution constraint rather than
tool availability: `required`, a named tool, or Anthropic `any` matches
`tool_choice_required`, while `none` matches `tool_choice_none`. When modern
`tool_choice` and legacy `function_call` are both present, `tool_choice` is
authoritative. These facts describe request shape, not tool safety or user
intent. Apply authorization at the tool boundary. See a complete example:
[`config/fragments/signal/conversation/agentic-shape.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/conversation/agentic-shape.yaml).
