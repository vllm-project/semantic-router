# Agentic Subagent Cost Study

This directory holds the paired coding study artifacts for
[vllm-project/semantic-router#5362](https://github.com/vllm-project/semantic-router/issues/5362),
comparing hosted `claude-sonnet-5-5` and `claude-haiku-5-5` as delegated
`general-purpose` builders while keeping the parent agent on
`claude-sonnet-5-5`.

## Files

- `REPORT.md`: Study method, paired results, token/cost accounting, and rework
  examples.
- `agentic-comparison.json`: Sanitized per-run records for all 48 scored runs
  (8 SWE-bench Verified tasks x 3 trials x 2 arms), including dataset revision,
  base commits, role-level token and cost totals, wall-clock timings, and
  manually reviewed parent verdicts.
- `trajectory-examples.jsonl`: Chronological model requests, tool calls and
  results, handoff excerpts, and SWE-bench verdicts for the three example
  pairs in the report.
- `router/control.yaml`: Sanitized Router config routing both parent and
  subagent requests to `claude-sonnet-5-5`.
- `router/treatment.yaml`: Sanitized Router config routing `general-purpose`
  subagents to `claude-haiku-5-5` and all other requests to
  `claude-sonnet-5-5`.

## Experimental setup

- **Arms**: `control` keeps parents and `general-purpose` builders on
  `claude-sonnet-5-5`; `treatment` routes `general-purpose` builders to
  `claude-haiku-5-5`.
- **Routing and pinning**: Claude Code sends `x-claude-code-session-id` and
  `x-claude-code-agent-id` headers, and per-agent protection pins each agent ID
  to one model for its entire run.
- **Accounting**: Router Replay and client request journals are joined by
  `x-request-id`. Costs in `REPORT.md` and `agentic-comparison.json` are
  Router estimates using the base API rates in `router/*.yaml`.
- **Rework verdicts**: Parent actions after the builder returns are classified
  as `kept`, `verified`, or `reworked` via manual transcript review.
