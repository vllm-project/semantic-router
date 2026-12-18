# Independent benchmark receipts

## Provider endpoint control

Measure a client calling the provider without a Router hop. Keep the task,
client, decoding controls and independent grader fixed. Freeze a separate
policy file describing the provider deployment. It need not be a Router
configuration. Do not put credentials in any evidence.

```sh
recipe-lab loop --workspace "$W" record --format endpoint --run "$RUN" \
  --config provider.yaml --public-model public --strong premium --arm direct \
  --hypothesis "Measure whole-task latency at the provider endpoint"
```

Use the returned record ID in the v3 baselines list. Declare a separate
entry for the initial parent. An endpoint record cannot be a recipe parent,
candidate or prefix source.

```json
{
  "id": "all_strong",
  "source": {
    "kind": "provider_endpoint", "measurement": "rec-...",
    "model": "premium", "returned_model": "large",
    "endpoint_sha256": "<sha256 of upstream without trailing slashes>",
    "reasoning_mode": "default"
  },
  "objective": "batch_time"
}
```

Define `batch_time` with `guards: [{metric: resolved}]` and
`improve_all: [{metric: seconds}]` for a batch comparison. Use `default`
only for a verified absence of a reasoning override. Other modes are
`enabled`, `disabled` and `adaptive`. A supplied `reasoning_effort` must
match every call. A default setting does not attest a provider's internal
reasoning behavior. As with gateway controls, a good development result
requires a separate holdout.

## Development bundle

The evaluation adapter exports observed facts. Never synthesize a response
from a planned route. Hash files over exact bytes. Hash controls over compact
key-sorted JSON with Python JSON defaults. Freeze the task list before launch.

- `RUN/frozen.json` contains `schema: recipe-lab-run-receipts-v1`, `split: dev`,
  `planned_tasks` (unique names), shared `controls` including `runner_sha256`,
  `client_window` and the experiment's version, budget and isolation settings,
  and a `cases` object keyed by task. Each case pins `instruction_sha256`,
  `judge_sha256`, `expected_criteria` and task-specific controls. Comparable
  arms use identical controls, with the case added under the key `case`.
- `RUN/bindings/TASK/ARM.json` pins `task`, `arm`, `public_model`,
  `source_sha256` (the supplied policy), `active_runtime_hash`,
  `controls_sha256` and `frozen_sha256`.
- Under `RUN/runs/TASK/ARM/main/`, supply `result.json` with `binding_sha256`,
  `agent_seconds`, `termination`, `model_requests`, `requests_sha256` and
  `transport_sha256`. The latter two pin the exact logs described below.
  Keep runner or judge errors as errors.
- The independent `grade/score.json` references `result_sha256` and
  `judge_sha256`. Its `criteria` maps each expected name to an object with a
  boolean `passed`. Its boolean `correct` must match the conjunction.

Each client row in `requests.jsonl` needs a unique `request_id`, `upstream`
(the sanitized endpoint), `status` (success), `status_code` (200), and any
observed `input_tokens`, `output_tokens`, `cached_tokens`, `latency_seconds`.
An independent provider-boundary log `provider.jsonl` supplies one row per
ID with `request_id`, `policy_sha256`, `endpoint_sha256`, `model` (alias),
`returned_model` (observed provider ID), `reasoning_mode`, optional
`reasoning_effort` and `done: true`. Validate the endpoint against the client
log and reject mixed gateway evidence. For the frozen holdout, pin both
files as `native` and `provider` in the native run's `usage_receipts`.
The same source checks apply to both splits.

## Routed development runs and controlled stream termination

Use `record --format routed` with the same bundle layout, the **actual**
v0.5 deployment as `--config`, and a separate `router-replay.jsonl` for
each task. Bind its bytes with `transport_sha256`. Keep the same task
controls, budgets and judge across direct and routed runs. Both formats
use an independent grade. Do not embed it in the result. A scheduled
task additionally needs the normal prospective assignment in its binding
and the original execution-start and execution-end receipts.

For routed runs export `requests.jsonl` as one dispatch and one response
per call. Use real client observations, without credentials or message
bodies. Below is a single interrupted stream.

```jsonl
{"event":"dispatch","call":1,"request_id":"client-1","model":"public","last_role":"tool"}
{"event":"response","call":1,"replay_id":"route-1","selected_model":"premium","returned_model":"large","http":200,"elapsed_s":1.9,"done":false,"client_canceled":true}
```

For a completed stream set `done: true`, omit `client_canceled`, and include
the observed `usage` and `finish` when available. A client cancel must match
a 200 response and the same selected model and ID in a Router replay with
`lifecycle_state: aborted` and `terminal_reason: client_canceled`. Do not
infer cancellation from a generic proxy error. For a direct request the
client status must be `client_canceled` and the provider observation must
confirm the same terminal reason and `done: false`. The call counts toward
the task. Only the independent task outcome decides success.

For an undelivered budget stop use `submitted: false` and the observed
`termination` (`timeout`, `max_tokens` or `agent_step_limit`) in both
`result.json` and `execution-end.json`. The end receipt must pin
`result_sha256`. Omit the grade. Import counts the task as unresolved
and preserves its elapsed time and requests. Keep infrastructure failures
out of scored measurements.

### Optional provider totals

For an exclusive measurement with idle boundaries supply `counters.json`
and its `counters_sha256` in the result. Pin the same file as `counters`
in a holdout native run. Routed holdout inputs use `events` and `replay`.
Example for a single aborted call with no completed responses follows.

```json
{
  "requests_sha256": "<digest of requests.jsonl>", "isolated": true,
  "models": {
    "premium": {
      "start": {"runtime":"a","pending":0,"completed":9,"input_tokens":150,"output_tokens":42},
      "end":   {"runtime":"a","pending":0,"completed":9,"input_tokens":218,"output_tokens":45}
    }
  }
}
```

Use a process identity for `runtime`, include queued and running work in
`pending`, and count input tokens including cache hits. The model set and
completed request deltas must match the logs. A restart, shared window,
counter reset or inconsistent totals invalidate the proof. The report
keeps per-call observed sums separate from the model totals. It does not
spread a residual over canceled calls or invent a price. Without adequate
coverage the missing total stays unknown.

## Export development requests for tool-policy replay

Capture full chat request bodies **only** for an authorized development run.
Keep them local. The export contains user and tool data. Leave capture
disabled for holdout. Keep the standard Router replay ID, dispatch order,
committed tool-window diagnostics and request-class hints. For each request
choose one of these existing evidence locations.

- Include the intact wire JSON string as `request_body` in the corresponding
  Router replay when full capture is available. Disable truncation only
  within the development environment. Do not export redacted placeholders.
- Alternatively, record `request_body` on the dispatch event and set
  `body_sha256_sent` to the SHA-256 of its exact UTF-8 bytes. This option
  avoids changing the deployed Router capture policy.

Include the actual `protocol` on the dispatch for non-default prefixes.
Use the same config bytes for recording and replay. Supply completed
`--schedule-card` files to release assigned measurements.

```sh
recipe-lab loop --workspace "$W" export-replay --measurement "$DEV_ID" \
  --output-dir "$PRIVATE"
recipe-lab replay-tool-policies --config "$PARENT" --public-model public \
  --strong premium --fast worker --replay-bin "$HELPER" \
  --signal-evidence "$PRIVATE/signals.json" --prefixes "$PRIVATE/prefixes.jsonl" \
  --output "$W/routes.json" --report "$W/routes-report.json"
```

Use a fresh private directory. The export publishes both files together
after checking the identities, body digests when supplied, and contiguous
session sequences. A verified canceled stream remains a routing observation.
Raw bodies stay out of the ledger and signal packet. A hash-only archive
can support outcome and usage audits, but cannot supply the missing messages.
Run the native helper to check actual parent delivery and window transitions
before using candidate route differences. Replay cannot establish quality
or elapsed-time gains on new trajectories.
