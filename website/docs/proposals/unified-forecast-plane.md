---
title: Unified Forecast Plane
description: One prediction contract for vLLM Semantic Router, covering what is predicted, the algorithm, whether live routing uses the result, and how each consumer reads it.
created: 2027-01-01
status: Implemented
---

> **Status:** Implemented · **Created:** 2027-01-01

## Problem

vLLM Semantic Router already predicts several quantities, but they live in
separate places and are used inconsistently.

- Context length is a request fact used by routing and admission.
- `multi_factor.expected_output_tokens` is a configured cost forecast.
- Candidate `estimates` can replace that forecast, in observe or apply mode.
- `vllm-sr estimate` predicts next-call length and time, and keeps the live
  `expected_output_length` unset.
- Protection reads a remaining-turn prior for continuation mass and cache
  economics, then often falls back to `default_remaining_turns: 3` because
  public `lookup_tables` is rejected.
- Session policy estimates how many requests the current instruction will take.
- `max_tokens` and other capacity limits answer whether a request can run.

The result is that some predictions change routing, some are only recorded,
remaining turns and remaining steps are easy to confuse, and a capacity limit
can be mistaken for an expected output length.

## Design

Prediction belongs in one Forecast snapshot. Protection, selection, and session
policy are consumers. Capacity stays outside the snapshot.

```text
Facts / Estimate
  -> Forecast snapshot
  -> selection cost, protection cache economics, session policy
  -> Replay
Capacity limits
  -> admission and backend request parameters
```

Every quantity has four answers: what it predicts, which algorithm produces
it, whether live routing may use it, and how the consumer uses it. The
forecast package owns the algorithms. Selection, protection, and session
policy read the snapshot. The previous per-consumer estimators are removed.
Missing evidence is left unset. Remaining tokens, next-tool, and next-call
latency stay observe. `remaining_turns` is used by cache economics, and
`remaining_steps` is used by session-policy apply.

User turns and tool steps stay separate. A turn is a user message and groups
its tool continuations. A step is one model request, including a tool-loop
continuation. Main-agent and subagent trajectories stay separate scopes.

Fallback order is: request or candidate model, then session or agent history,
then category prior, then the configured default.

`vllm-sr estimate catalog` prints the same contract.

## Catalog

| Quantity | What it predicts | Algorithm | Use the result? | How it is used |
| --- | --- | --- | --- | --- |
| `input_tokens` | Tokens already present in this request. | Request-visible token or script-aware byte count. This is a fact. | Always. | Route by context length, compress, and admit against the model window. |
| `next_output_tokens` | Output tokens of the current model call. | Decision-model `output_length` bands when candidate estimates are present. Otherwise the session median of output tokens per request. Otherwise the configured `expected_output_tokens` cost forecast. The CLI HistGBM estimator stays observe-only. | When a cost forecast is available from candidate estimates, session history, or configuration. | Price the current call for `multi_factor` cost and estimated-cost ceilings. This value is not `max_tokens`. |
| `next_llm_ms` | Latency of the current model call, and of the following tool when one is already known. | CLI `ObserveEstimator`: harness/model medians, or HistGradientBoosting with at least 30 labeled rows. | Never. | Record in Replay and CLI eval. Live routing does not wait on this estimate. |
| `next_tool` | Whether the current call will emit a tool call. | Observe-only. `p_tool` is 1 when a tool row or `had_tool_call` is already known, else 0. A known tool row may time that tool. | Never. | Record for later evaluation. Do not switch models from this quantity. |
| `remaining_steps` | How many model requests remain in the current instruction, including its tool loop. | Among the last eight completed instructions that already reached the requests spent in this instruction, take the median remaining requests and shrink toward the default remaining. | When session policy is in apply mode. Observe mode records the same number. | Session policy prices an instruction as `remaining_steps` times the forecast output length. |
| `remaining_turns` | How many user turns remain in the current task. | Replay prior groups by session and agent scope and counts user turns. It stores expected total user turns and remaining turns among sessions that reached the current turn. Live remaining uses the turn-conditioned prior when it has enough samples. If no accepted prior exists, use `default_remaining_turns` (3). | Always for cache economics. | Protection cache economics multiplies per-turn savings by `remaining_turns` and compares that with the prefix rewrite cost. |
| `remaining_tokens` | Output tokens still expected for the current instruction. | `remaining_steps` times `next_output_tokens` when both are present. | Never. | Record for budget analysis. Live spend limits keep using measured usage and configured reserves. |
| `program_forecast` | Backend forecasts for Programs that already exist. | Read from the serving backend. These values describe running Programs, not the new request. | Never. | Keep as analysis evidence. Do not rank a new request or set its token budget from them. |

## Replay

Each routed request writes `route_diagnostics.forecast`. The snapshot records
scope (`request`, `main`, or `subagent`), the winning source, whether a live
policy applied the value, and the catalog algorithm. `vllm-sr estimate remaining`
labels remaining turns, remaining steps, and remaining tokens from Replay and
keeps the estimator in observe mode.

## What changed

The old remaining-turn prior counted Replay records and lived inside
protection. Session policy kept its own loop-request average. Cost selection
read a configured constant. Those estimators are gone. One Forecast snapshot
is built before selection, refreshed with the selected candidate's output
estimate, and read by `multi_factor`, protection, and session policy.
Remaining turns are conditioned on sessions that already reached the current
turn, and remaining steps are conditioned on instructions that already lasted
as long as the current tool loop.
