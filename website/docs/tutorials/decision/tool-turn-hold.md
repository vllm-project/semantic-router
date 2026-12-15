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

## When a hold ends

- `failure_clear` is the default. After a held turn, return to ordinary
  routing when the current failure signals clear. A matching verified retry
  can end the window earlier.
- `repair` requires positive evidence that a failed operation recovered.
  Edits, silent output and a successful unrelated command do not prove this.
- Both modes stop at the bound, at a new user instruction or when continuity
  is lost. A consumed failure cannot block an independent new timeout.

A single-request preview cannot determine prior dispatch state. It shows
request signals and reports model selection as unavailable. Stateless
Recipe Lab replay marks window-dependent routes unknown. Use actual dispatch
records to measure how often the selected model served a held turn.
