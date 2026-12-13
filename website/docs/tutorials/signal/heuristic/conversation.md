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
| `failed_test_result` | — | Counts the test runs of the current user turn whose summary reports a failure, since the last run whose summary reports none. See [Read how the turn is going](#read-how-the-turn-is-going). |
| `repeated_tool_read` | — | Length of the current streak of identical completed, sequential read operations and identical nonempty results. Different arguments, results, user instructions, writes, polling, incomplete or parallel calls break the streak. |
| `completed_tool_call` | — | Completed, unambiguous tool calls since the current task's user instruction. Use this to keep a task description alone from activating an observation-based rule. |
| `tool_argument_repair` | — | Counts consecutive completed shell calls rejected solely for a missing descriptive label on the same already specified command. A successful retry or different operation resets the streak. Other missing operands, execution failures, parallel and pending calls do not qualify. |
| `unresolved_test_failure` | — | Test scopes that failed and have not subsequently passed the corresponding verification. Unrelated passes do not clear them. |
| `tool_repair_failure` | — | New repair failures in the latest tool batch: a sequential repeated failure of the same operation/check, or a test failure after a recognized edit. Old unresolved failures and a first baseline failure do not count. |
| `tool_timeout` | — | Foreground shell deadlines reported in the latest completed tool batch. A configured time limit, a warning or a kill signal alone does not establish a timeout. |
| `pre_edit_repeated_output` | — | Consecutive foreground probes returning the same nonempty result before a recognized edit. Different inputs remain distinct operations. |
| `tool_failure_recovered` | — | Previously failed operations/checks cleared by matching verification in the latest tool batch. This is scoped recovery, not task completion. |
| `tool_failure_review` | — | Returns 1 when exactly one ambiguous local repair result qualifies for the exclusive System One input of the same name. Otherwise 0. |
| `recent_tool_error` | — | Unrecovered operation errors among the latest two completed calls. Leaving this window is not proof of recovery. |
| `tool_evidence_incomplete` | — | Returns 1 for missing or ambiguous call/result pairing, pending calls, or incomplete active-failure evidence. An incomplete history must not be treated as verified success. |
| `interrupted_turn` | — | Returns 1 when the user stopped the assistant since it last spoke, as the harness marks it in the conversation. |
| `repeated_instruction` | — | Returns 1 when the current user instruction repeats the instruction before it. |
| `turn_index` | — | Zero-based user turn index within the session. Tool continuations (tool results, including tool-result text the client sent as user content) are grouped with the user message that started them, matching the router-replay turn semantics. Resolves to 0 when no user history is visible. |
| `session_history_tokens` | — | Estimated token size of the conversation history the request carries, excluding the current user message. Resolves to 0 when no history is visible. |

To route on images in the request, use an [`input_modality`](./input-modality)
rule with `modality: image`.

### Recover from repeated reads and return after verification

The tool-progress sources reuse the Router's call-ID pairing. They need no
model inference or session protection. `repeated_tool_read` is a level, not a
one-request event: after a threshold is crossed, the condition remains true
while the same read keeps returning the same result. Use a higher-priority
limit decision with `fast_response.block: true` to stop an exhausted rescue
with an error, rather than returning a successful canned answer or silently
dropping back to the cheaper model.

The detector recognizes explicit `read`/`read_file` tools and a limited set of
shell reads. These include `cat`, bounded `head` and `tail`, numeric `sed -n`,
directory listings, simple `grep`/`rg` searches and `pip list`. It accepts
pipelines and sequences joined by `&&` or `;` only when every stage matches
the read grammar. A leading `cd dir &&` and simple stderr redirects to
`/dev/null` or stdout are allowed. A write, an unknown stage, a substitution
or a continuous follow operation such as `tail -f` breaks the streak.
Only sequential completed observations count; command descriptions and timeout
settings are not operation identity, but working directories and environments
are. Full visible history is required; compaction can hide a streak.

Harness notifications may use the Chat Completions participant name
`vsr_runtime`. Such a user-role message continues the current task; it does
not reset tool-progress counts or the task observation window. This name is
caller-supplied context, not authentication. Unnamed legacy DSH repeat notices
are recognized only when their exact format, operation and repetition count
agree with completed identical reads and results. Unknown or quoted notices
and ordinary user instructions retain the normal reset behavior.

`unresolved_test_failure` is different from `failed_test_result`: it matches
failures to their verification scope instead of clearing all failures when any
test run passes. The paired System One inputs `recent_tool_calls` and
`active_tool_failures` expose the same evidence. Standard test summaries and
direct Python test loops with an identifiable imported test module are
supported. Named PASS results clear only matching tests in the same execution
environment; expected XFail/skip results do not open a new failure and do not
clear an earlier unexpected failure. Incomplete runs cannot establish recovery.
Terminal color/bold codes are ignored when parsing summaries and tool evidence.
Unknown scripts, successful commands and passing unrelated tests do not prove
the task is repaired. Semantic mismatches still need task-specific evidence.

Use `tool_repair_failure` for a new escalation event instead of routing every
request with `unresolved_test_failure` to a stronger model. A matching pass
resets the failed-retry history; an unrelated pass does not. An intervening
read can return to the normal lane while the failed check remains recorded.
Events are reconstructed within the current task and describe only the latest
assistant tool batch. Missing, pending or ambiguously paired calls suppress
these events; they never establish recovery. Recognized mutations are explicit
edit/write tools and direct patch commands, not arbitrary shell scripts.

`tool_timeout` accepts a terminal harness deadline marker such as
`[timed out after 5000ms]` or exit status 124 from a simple leading
`timeout` command. A downstream filter can hide the first stage's exit
status. The optional Recipe Lab Bash observer preserves that evidence in
the corresponding tool result. A shell exit of zero cannot verify a check
that timed out. A timeout is local to its batch and clears on the next
ordinary result. It is a routing hint supplied by the caller.

Use `pre_edit_repeated_output` to offer bounded help when varying probe inputs
produces no new visible output. It covers simple deadline-wrapped programs
and inline evaluations using `-c`, `-e` or `--eval`. The executable and working
context must match. A different result, an intervening read or a verified
check breaks the streak. A recognized edit disables the counter for the
rest of the visible user turn. A script can still do work without changing
its output. Use a bounded range such as `{gte: 4, lt: 7}` for routing and
avoid blocking on this signal.

For results that native parsers cannot classify, `tool_failure_review` selects
one completed shell result with explicit failure-like wording after a visible
edit or repeated report from the same operation. It excludes reads, known
metadata corrections, recognized outcomes and multi-result review batches.
Its [System One input](../systemone) asks a small local question only when this
evidence exists. It does not ask the model to judge overall task difficulty,
choose a backend or certify that a repair is complete.

The opt-in Recipe Lab preparation script
`tools/recipe-lab/examples/agent-signal-ablation/recovery.py` builds these rules
from an existing two-backend recipe. It replaces the old strong-lane trigger,
preserves the parent, leaves session protection disabled, and does not run an
experiment. See that example's README for preparation and offline replay.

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
