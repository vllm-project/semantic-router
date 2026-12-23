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
| `invalid_tool_call` | — | Counts invalid calls in the latest assistant turn of the current instruction. For a tool with required properties, arguments must be a JSON object containing them. A new user instruction clears the count. A tool result keeps it. |
| `failed_tool_result` | — | Counts the failed tool results of the current user turn since the last two successful results in a row. See [Escalate when tool calls keep failing](#escalate-when-tool-calls-keep-failing). |
| `failed_test_result` | — | Counts the test runs of the current user turn whose summary reports a failure, since the last run whose summary reports none. See [Read how the turn is going](#read-how-the-turn-is-going). |
| `repeated_tool_result` | — | Consecutive repeats after the first completed call with identical tool, arguments, status and nonempty result. Parallel calls do not count. |
| `tool_argument_sweep` | — | Count changes after the first serial call when one numeric value or whitespace-separated word varies, another stays fixed, and the tool returns identical nonempty feedback and status. Values must be distinct within the current run. Polling can match. Use `count` with `{gte: 3, lte: 3}` for four calls. In an explicit session, overlapping pairs with the same instruction keep the dispatched trigger consumed even after the hold ends. Set additional steps with `tool_turn_hold`. |
| `tool_feedback_plateau` | — | Count successive low-variation observations. Structured arguments can grow with unchanged feedback, or multiple values can change together with the same terse response. The same operation can also repeat with a single changing identifier in otherwise stable output. A fresh local retry can corroborate prior copies of the same instruction and operation sequence. No previous hold or failure crosses that boundary. |
| `tool_result_cycle` | — | Count steps in a repeated sequence of distinct operations with identical paired results. The first complete second copy counts as one. For example, A B A scores zero, A B A B scores one and A B A B A scores two. A changed result breaks the cycle. |
| `resumed_tool_repeat` | — | On the first fresh serial result after a text-only user message, count immediately preceding identical tool, arguments, status and result pairs across text interruptions. No prior failures or holds carry over. A deliberate recheck can also match. |
| `repeated_assistant_reply` | — | The latest two assistant replies in this instruction match, including paired results for tool calls. |
| `identical_request_repeat` | — | Consecutive resends of the same decoded request in an explicit session. Transport retries also count. |
| `completed_tool_call` | — | Unambiguous completed calls in this user turn. |
| `tool_operation_cycle` | — | Count a repeated sequence of at least two distinct operations even when results vary. The second full copy counts as one, then each further matching step adds one. Identical feedback belongs to the result signals. A recovery or changed outcome breaks the cycle. Repeated successful checks with unchanged status can still match. Only the last 64 complete serial calls under one instruction are eligible. Polling can match, so calibrate the count and hold against normal work. |
| `tool_revisit_run` | — | Count consecutive switches back to a known operation with the same full result and status. With stable results, A B C B A C counts 0, 0, 0, 1, 2, 3. A fresh operation or adjacent duplicate resets the count. Changed feedback on a known operation, recovery or verification also clears previous observations. Uses at most 64 complete serial calls within one instruction. Useful polling can match. |
| `tool_failure_event` | — | Failures reported by the latest assistant tool batch. |
| `tool_failure_candidate` | — | Same count except for explicit access or availability errors. On an already failed result, a complete JSON error envelope can report `error.status` (`UNAUTHENTICATED`, `PERMISSION_DENIED`, `RESOURCE_EXHAUSTED`, `UNAVAILABLE`) or HTTP `error.status_code` (401, 403, 429, 503). An argument error, unknown failure, timeout or failed test stays eligible. Exclusion does not signal recovery. |
| `tool_repair_failure` | — | Latest failed calls issued after an earlier failure of the same operation. |
| `tool_failure_recurred` | — | First new foreground failure of the same operation after a confirmed recovery in this instruction. |
| `tool_timeout` | — | Latest paired foreground results with an explicit deadline failure. A configured limit, exit code or log mention alone does not count. |
| `tool_failure_recovered` | — | Positive retries of the same failed operation in the latest batch. Test failures require a matching passing summary. |
| `unresolved_test_failure` | — | Outstanding failed test summaries for distinct operations in this user turn. |
| `tool_failure_review` | — | One repeated ambiguous result is eligible for local review. |
| `recent_tool_error` | — | Unrecovered operation errors among the last two completed calls. |
| `tool_evidence_incomplete` | — | Missing, ambiguous, pending or partially visible tool evidence. |
| `interrupted_turn` | — | Returns 1 when the user stopped the assistant since it last spoke, as the harness marks it in the conversation. |
| `repeated_instruction` | — | Returns 1 when the current user instruction repeats the instruction before it. |
| `turn_index` | — | Zero-based user turn index within the session. Tool continuations (tool results, including tool-result text the client sent as user content) are grouped with the user message that started them, matching the router-replay turn semantics. Resolves to 0 when no user history is visible. |
| `session_history_tokens` | — | Estimated token size of the conversation history the request carries, excluding the current user message. Resolves to 0 when no history is visible. |

To route on images in the request, use an [`input_modality`](./input-modality)
rule with `modality: image`.

### Interpreting tool observations {#recover-from-repeated-reads-and-return-after-verification}

For `tool_timeout`, send one complete JSON result, for example
`{"ok":false,"error":{"code":"deadline_exceeded"}}`. Mark the failure
with `ok: false`, the protocol's `is_error: true` or the prefix `Error:` followed by a space.
Report `timed_out: true` or use `timeout`, `timed_out` or `deadline_exceeded`
in `error.code` or `error.status` (case insensitive). The router checks
up to 16 KiB and ignores conflicting fields. A terminal report such as
`[timed out after 500ms]` remains supported.

Use `tool_call_id` to pair each result with its call. A retry needs the same
tool namespace, kind, name and complete arguments. JSON object key order is
irrelevant. A changed selector, working directory or page is a different
operation. A new user instruction resets paired history. Incomplete evidence
cannot establish a retry streak. Terminal output markers and standard runner
summaries are client reports and can be quoted in ordinary output.

Two equal results may be normal polling. Use a repeat threshold appropriate
for the tools and combine it with explicit failure signals where needed.
A count of two repeats takes three consecutive observations. A retry with
plain output does not clear a failure. Leaving the recent error window
does not prove recovery. The Router does not infer workspace edits,
pipeline state or task progress from command syntax.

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
turn at zero. With `gte: 2`, two failures escalate,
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
no summary changes nothing, and a user message that is not sent with tool
results starts a new turn at zero.

**Interrupts.** Claude Code writes `[Request interrupted by user]`, or
`[Request interrupted by user for tool use]`, as user text when the user stops
the assistant. `interrupted_turn` is 1 from that marker until the assistant's
next message, so it describes the instruction the user writes next, and its
tool loop no longer reads it.

**Repeated instructions.** `repeated_instruction` compares the current user
instruction with the one before it, ignoring case, spacing and punctuation.
User text sent with tool results continues the turn and is no instruction,
and neither is an interrupt marker. It holds through the instruction's tool
loop. A reworded instruction is not a repeat; to read those, ask the decision
model, as the `feedback` question in
[`config/fragments/signal/systemone/feedback.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/systemone/feedback.yaml)
does.

The classify API reads Chat Completions messages the same way, so a preview
reports the same three values as live routing for a Chat request. The replay
record lists each value under `signal_values`, as
`conversation:failing_tests` for the example above. See
[`config/fragments/signal/conversation/turn-outcome.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/conversation/turn-outcome.yaml).

## Dependencies and Limitations

The signal inspects the incoming `messages`, `tools`, and tool-choice controls
but does not persist them. `tool_choice` is an execution constraint rather than
tool availability: `required`, a named tool, or Anthropic `any` matches
`tool_choice_required`, while `none` matches `tool_choice_none`. When modern
`tool_choice` and legacy `function_call` are both present, `tool_choice` is
authoritative. These facts describe request shape, not tool safety or user
intent. Apply authorization at the tool boundary. See a complete example:
[`config/fragments/signal/conversation/agentic-shape.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/conversation/agentic-shape.yaml).
