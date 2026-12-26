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

## Reviewing historical transport differences

For new runs keep common execution controls in one frozen manifest. Pin
arm-specific deployment and logging provenance in the policy and receipts.
Recipe Lab compares full task controls by default. If a historical endpoint
and a routed development run bundled deployment provenance with shared
controls, review those differences **before** enrolling a search.

1. Inspect the original manifests and the file diffs. Reject changes to
   task execution, prompts, tools, grading, timeouts, concurrency, caching or
   accounting. A hash identifies bytes. It cannot prove that two programs
   behave alike. When that equivalence is uncertain, collect matched runs.
2. In the fixed baseline declaration beside `source`, add
   `"transport_review": {"file": "pair.json", "sha256": "<file digest>"}`.
   Use a separate pinned sibling file per pair. Keep the file private and free
   of credentials.
3. Supply the inventories of **both** recorded development measurements.
   For example, replace each placeholder below with the original value.

```json
{
  "schema": "recipe-lab-transport-review-v1",
  "client_file": "client.json",
  "parent": {
    "measurement": "<initial measurement ID>",
    "adapter": {"common": "<digest>", "client.json": "<digest>", "launch": "<digest>"},
    "client": {"runtime": "v1", "sr_source": "gateway"}
  },
  "baseline": {
    "measurement": "<fixed measurement ID>",
    "adapter": {"common": "<digest>", "client.json": "<digest>", "launch": "<digest>"},
    "client": {"runtime": "v1", "sr_source": "direct"}
  },
  "changes": {"launch": "The gateway starts before the timed task begins"}
}
```

The adapter map must hash to `batch_adapter_sha256`. Its client entry must
match both `client_manifest_sha256` and the supplied client object. Hash
sorted compact JSON with the same encoding as `schedule.canonical`. The client
file may end in one newline. Both inventories must have the same keys, share
at least one unchanged non-client file and account for each changed non-client
file exactly once. Only `experiment_date` and `sr_source` may differ in the
client manifest. Keep only deployment provenance in those fields.

Both sides must pin the runner, adapter, dataset, instructions and judges.
The task sets and all remaining controls must match exactly. Enrollment
retains the original hashes, review digest, changed filenames and the paired
parent hashes. Future candidates must match the parent controls even after
promotion. This review cannot relax trial comparisons, holdout checks or
verification of the model actually served.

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
