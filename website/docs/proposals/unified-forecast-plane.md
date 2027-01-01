---
title: Unified Forecast Plane
description: One prediction contract for vLLM Semantic Router, covering what is predicted, the algorithm, whether live routing uses the result, and how each consumer reads it.
created: 2027-01-01
status: Implemented
---

> **Status:** Implemented · **Created:** 2027-01-01

## Problem

vLLM Semantic Router already predicted several quantities, but they lived in
separate places and were used inconsistently.

- Context length is a request fact used by routing and admission.
- `multi_factor.expected_output_tokens` was a configured cost forecast.
- Candidate `estimates` can replace that forecast, in observe or apply mode.
- `vllm-sr estimate` predicted next-call length and time.
- Protection read a remaining-turn prior for continuation mass and cache
  economics, then fell back to `default_remaining_turns: 3`.
- Session policy estimated how many requests the current instruction would take
  from a loop-request average.
- `max_tokens` and other capacity limits answer whether a request can run.

The result was that some predictions changed routing, some were only recorded,
remaining turns and remaining steps were easy to confuse, and a capacity limit
could be mistaken for an expected output length.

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
it, whether live routing may use it, and how the consumer uses it. One
HistGBM behavior model predicts next-call length, latency, tool use, remaining
steps, and remaining turns. Selection, protection, and session policy read the
snapshot. Missing evidence is left unset. Remaining tokens, next-tool, and
next-call latency stay observe. `remaining_turns` is used by cache economics,
and `remaining_steps` is used by session-policy apply.

User turns and tool steps stay separate. A turn is a user message and groups
its tool continuations. A step is one model request, including a tool-loop
continuation. Main-agent and subagent trajectories stay separate scopes.

The live order is: candidate `output_length` bands when they are present, then
the loaded HistGBM behavior model. Without a candidate estimate or a loaded
model, the quantity stays unset.

`vllm-sr estimate catalog` prints the same contract.

## Catalog

| Quantity | What it predicts | Algorithm | Use the result? | How it is used |
| --- | --- | --- | --- | --- |
| `input_tokens` | Tokens already present in this request. | Request-visible token or script-aware byte count. This is a fact. | Always. | Route by context length, compress, and admit against the model window. |
| `next_output_tokens` | Output tokens of the current model call. | Decision-model `output_length` bands when candidate estimates are present. Otherwise the unified HistGBM behavior model. | When candidate estimates apply or the loaded model produces a value. | Price the current call for `multi_factor` cost and estimated-cost ceilings. This value is not `max_tokens`. |
| `next_llm_ms` | Latency of the current model call, and of the following tool when one is already known. | Unified HistGBM behavior model on request-visible features. | Never. | Record in Replay and CLI eval. Live routing does not wait on this estimate. |
| `next_tool` | Whether the current call will emit a tool call. | If a tool call is already known, `p_tool` is 1. Otherwise the unified HistGBM classifier predicts the probability. | Never. | Record for later evaluation. Do not switch models from this quantity. |
| `remaining_steps` | How many model requests remain in the current instruction, including its tool loop. | Unified HistGBM behavior model on request-visible features. | When session policy is in apply mode. Observe mode records the same number. | Session policy prices an instruction as `remaining_steps` times the forecast output length. |
| `remaining_turns` | How many user turns remain in the current task. | Unified HistGBM behavior model on request-visible features. | Always for cache economics. | Protection cache economics multiplies per-turn savings by `remaining_turns` and compares that with the prefix rewrite cost. |
| `remaining_tokens` | Output tokens still expected for the current instruction. | `remaining_steps` times `next_output_tokens` when both are present. | Never. | Record for budget analysis. Live spend limits keep using measured usage and configured reserves. |
| `program_forecast` | Backend forecasts for Programs that already exist. | Read from the serving backend. These values describe running Programs, not the new request. | Never. | Keep as analysis evidence. Do not rank a new request or set its token budget from them. |

## Replay

Each routed request writes `route_diagnostics.forecast`. The snapshot records
scope (`request`, `main`, or `subagent`), the winning source, whether a live
policy applied the value, and the catalog algorithm. `vllm-sr estimate remaining` labels remaining turns, remaining steps, and
remaining tokens from Replay. `vllm-sr estimate fit` trains the unified
behavior model and exports it for live Forecast through `VLLM_SR_FORECAST_MODEL`.
CLI remaining and fit stay in observe mode. Live Forecast uses a loaded model
for the quantities the catalog already applies, and keeps next-tool, next-call
latency, and remaining tokens in observe.

## What changed

The remaining-turn prior, remaining-step session history, harness/model median
fallbacks, configured `expected_output_tokens` cost forecast, and
`default_remaining_turns` are gone. One Forecast snapshot is built before
selection, refreshed with the selected candidate's output estimate, and read by
`multi_factor`, protection, and session policy. The live predictor is one
HistGBM family with separate heads for next-call length, latency, tool use,
remaining steps, and remaining turns.
