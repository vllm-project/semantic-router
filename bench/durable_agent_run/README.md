# Durable Agent Run Correlation (`bench/durable_agent_run`)

Offline correlation harness and regression suite joining **Router Replay**, a **content-free OpenTelemetry GenAI trace**, and an **exported `sr-bench` comparison** across one durable **Temporal + Deep Agents** workflow (`temporalio.deepagents` + `temporalio.contrib.opentelemetry`).

## What It Verifies

Without any external cloud account, Temporal server deployment, or GPU, the suite boots:

1. An in-process OTLP gRPC trace collector (`collector.py`) receiving spans from both Go `bin/router` and Python's Temporal `OpenTelemetryPlugin` / `ReplaySafeTracerProvider`.
2. A deterministic loopback OpenAI `/v1/chat/completions` upstream (`mock_upstream.py`).
3. Standalone `bin/router` (`-gateway=standalone`, `router_harness.py`) with Router Replay (`capture_request_body: false`, `capture_response_body: false`) and OTLP gRPC tracing enabled.
4. Temporal's `WorkflowEnvironment.start_time_skipping()` running `CorrelatedDurableDeepAgentWorkflow` (`workflow_defs.py`, `durable_agent.py`) and exporting receipts into `sr-bench`.

Across one exported JSON bundle (`build_correlated_example_bundle`), an operator can distinguish and join:

- **Direct call**: `1` Temporal Activity attempt (`durable_attempt: 1`), `1` Replay `RunCall` (`record_id` == `x-vsr-replay-id`, `span_id` == `semantic_router.request`), and `1` `semantic_router.upstream.request` child span.
- **Gateway fallback**: `1` Temporal Activity attempt (`durable_attempt: 1`), `1` Replay `RunCall` with `2` `RunAttempt`s (`primary` `503` discarded + `secondary` `200` selected), each carrying its own `span_id` matching the corresponding `semantic_router.upstream.request` span under `semantic_router.request`.
- **Durable Activity retry vs deterministic history replay**:
  - Live retry: `2` `RunActivity:deepagents.invoke_model` spans (`durable_attempt: 1` failed `503` + `durable_attempt: 2` succeeded `200`) joined to `2` distinct Replay `record_id`s under one shared `trace_id`.
  - Replay (`temporalio.worker.Replayer`): replaying completed workflow history dispatches **`0` model calls**, surfaced in `sr-bench`'s `unobserved.cases_without_subject_calls`.
- **Durable tool call (`tool_as_activity`)**: executes inside Temporal (`RunActivity:deepagents.invoke_tool` + `execute_tool`) and joins Replay's `tool_loop` without recording prompts, completions, tool arguments, or API keys.
- **Mid-flight workflow cancellation**: cancelling an in-flight workflow surfaces partial evidence (`status: "cancelled"`, `unobserved_fields: ["replay_id", "usage", ...]`) instead of silently dropping the call.

## Running Locally

```bash
make test-durable-agent-run
```

Or export a sample correlated bundle directly:

```bash
python -m bench.durable_agent_run.export_example --output /tmp/durable_agent_bundle.json
```
