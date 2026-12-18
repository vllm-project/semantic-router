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
