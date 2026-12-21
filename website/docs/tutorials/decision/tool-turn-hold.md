# Tool Turn Hold

## Overview

A decision can keep its selected model for a bounded number of additional
tool turns in one user instruction. The default is off. A hold needs an
explicit session identifier, prior dispatch state and a continuous, paired
tool history. A derived message hash or request ID cannot open a window.

## What Problem Does It Solve?

A model that receives a failed retry may need several tool calls to finish
the recovery. Routing every follow-up solely on the latest failure can
interrupt that sequence.

## When to Use

Use a short window when a client sends full tool history and has reliable
session identity. Leave it off for stateless clients or ordinary polling.

## Configuration

This recipe fragment applies to a retry of the same failed operation.

```yaml
signals:
  conversation:
    - name: repeated_failure
      feature: {type: exists, source: {type: tool_repair_failure}}
decisions:
  - name: recover
    rules: {type: conversation, name: repeated_failure}
    modelRefs: [{model: expert}]
    tool_turn_hold: {steps: 2, exit: repair}
```

Set `steps` from 1 to 32. The opening request does not count against the
limit. A held turn keeps the decision's plugins and tool-result guards.
Diagnostics report `hold_decision` and `tool_turn_hold_window`.
The DSL equivalent is `TOOL_TURN_HOLD { steps: 2 exit: "repair" }`.

### Optional retry reserve

Use `tool_turn_hold: {steps: 2, retry_steps: 1, exit: progress}` to allow
one more turn for an unresolved failure. The reserve defaults to zero.
The combined limit is 32 turns. The DSL accepts the same `retry_steps` field.

At the base limit the Router checks the exact operation that opened the
window. A failed test must still be unresolved. A generic error also needs
a failed retry of that operation **after** the opening. An old error,
a timeout alone or a successful read cannot earn a reserve. The extra
budget applies once. Matching recovery or loss of supporting evidence
ends it early. At the boundary a fresh failure goes through ordinary
routing so another decision can take over. An uninterrupted identical
failure still belongs to the original run.

The dispatch trace reports `retry_pending` when the evidence supports an
extension, the effective `limit` on a held turn and `retry_end` on early
release from the reserve. No tool text is included in those fields.

## When a hold ends

The default `failure_clear` tracks feedback from the opening batch through
the latest served turn.

- An operation failure needs a successful retry of that operation. A failed
  test needs a passing check. Two unrelated successes or the disappearance
  of a recent error do not clear the original failure.
- For a timeout alone, a later successful alternative can also end the hold.
  The original timeout remains unresolved in the evidence.
- For repetition alone, different nonempty feedback from a completed,
  sequential operation can end the hold. Background acknowledgements,
  incomplete results and parallel siblings do not establish progress.

The stricter `repair` mode requires a matching recovery during this window
and no outstanding failure in the instruction.

Use `exit: progress` for a decision that handles both stalls and failures.

- A stalled operation can release the hold when a different operation
  produces different nonempty output, or the same check passes with new
  output. Changing only the arguments, a partial check, or another
  identical result does not qualify.
- A failure or timeout from the opening batch onward requires a matching
  recovery. An unrelated success cannot clear it. The first failure
  following a confirmed recovery can trigger `tool_failure_recurred`.
- A changed observation can break a loop without proving the task is done.

All modes stop at the bound, at a new instruction or on loss of continuity. Ordinary
routing resumes and another decision can still select the same model.

A resend of a served prefix does not spend an extra step. Consecutive calls
with identical operations and results do not keep reopening a spent window
on the same evidence, even with new call IDs. A new run crossing the
configured threshold or an independent timeout can still trigger routing.
Other decisions continue to see the raw counts.

A single-request preview cannot determine prior dispatch state. It shows
request signals and reports model selection as unavailable. Stateless
Recipe Lab replay marks window-dependent routes unknown. Use actual dispatch
records to measure how often the selected model served a held turn.

## Audit a hold

With replay enabled and an explicit session, inspect
`route_diagnostics.tool_window` on stored records or `tool_window` in the
completion log. The trace uses digests for the session and tool prefixes.
It contains no tool arguments or results.

- Order committed requests by `session` and `sequence`. Check `action`,
  `step` and `limit` alongside the record's decision and selected model.
- On `open`, `triggers` lists the decision engine's matching rule keys.
  On `hold`, `origin` identifies the opening prefix and `previous` the
  last served prefix. A repeated `batch` preserves the step.
- `parent_batch` identifies the immediately preceding serial tool batch.
  It can differ from `previous`. The optional `revisited` flag records a
  return to the same operation and result after a different operation.
  These observations do not trigger a hold.
- `exit` explains why the hold ended. `suppressed` names the conditions
  consumed by the previous owner and the reason for each. These may still
  be filtered after the exit.

Use Recipe Lab's `audit-tool-windows` with the recorded recipe to check
the selected routes in dispatch order. A gap or an ambiguous order can
leave the route unknown.
