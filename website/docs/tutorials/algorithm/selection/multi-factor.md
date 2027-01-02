---
title: Multi Factor
description: multi_factor chooses one candidate from quality, latency, cost, and load.
---

# Multi Factor

## Overview

`multi_factor` chooses one candidate from quality, latency, cost, and load. Hard
eligibility rules run first; the surviving candidates are then compared with a
weighted or lexicographic objective.

| Factor | Source | Direction |
| --- | --- | --- |
| Quality | Versioned Overall, capability, or operator index | Higher is better |
| Latency | TTFT or TPOT observed on successful responses, at the selected percentile | Lower is better |
| Cost | Input/output pricing applied to this request's token budget | Lower is better |
| Load | Current in-flight requests in this Router process, or an explicit fleet metrics adapter | Lower is better |

Quality is resolved for the candidate's exact reasoning effort. A score from a
different effort is never borrowed. Coverage is not part of the objective; when
both the final objective value and intelligence score tie, higher coverage is
the deterministic tie-breaker.

Set `latency_metric: ttft` to favor a fast first token, or `tpot` to favor fast
streaming after generation starts. Omitting it keeps the TPOT-then-TTFT
behavior.

- **No substitution.** With either setting, a missing measurement stays
  unknown; the other metric is never used instead.
- **Lexicographic needs full coverage.** It compares latency only when every
  candidate still in the objective has a measurement. Otherwise it skips
  latency and moves to the next priority.
- **No first-request advantage.** A measured model therefore cannot exclude an
  unmeasured one just because it received the first request after startup.

## What Problem Does It Solve?

A model pool often contains a stronger model, a cheaper model, and a faster
model. This selector keeps eligibility explicit and makes that trade-off one
auditable decision policy.

## When to Use

Use `multi_factor` when a decision has at least two candidate models and must
optimize a quality/latency/cost/load trade-off. Use `static` when order alone is
the policy. When latency is the only selection signal, weight `multi_factor` on
latency alone, as [Latency-Aware Selection](./latency-aware) shows.

## Configuration

### Balanced

The default `weighted` strategy min-max normalizes each available factor over
the surviving pool and computes:

$$
S(m)=w_Q\hat Q(m)+w_T(1-\hat T(m))+w_C(1-\hat C(m))+w_L(1-\hat L(m))
$$

```yaml
algorithm:
  type: multi_factor
  multi_factor:
    objective:
      strategy: weighted
    quality:
      index: vllm-sr/coding@1.0.0
      on_missing: exclude
      min_coverage: 1.0
    weights:
      quality: 0.4
      latency: 0.2
      cost: 0.2
      load: 0.2
```

Weights are normalized to sum to one. If every configured weight is zero, the
selector recovers to equal weights.

### Backend fleet metrics

When several Semantic Router processes or other clients share a backend fleet,
local in-flight counts do not describe the whole load. Opt into a runtime
metrics source on the decision:

```yaml
algorithm:
  type: multi_factor
  multi_factor:
    runtime_metrics:
      type: vllm_router
      endpoint: http://fleet-observer:8000
      timeout_millis: 250
      refresh_millis: 1000
      on_error: fail
    weights:
      quality: 0.4
      latency: 0.2
      cost: 0.2
      load: 0.2
```

The built-in `vllm_router` and `dynamo` adapters read fleet health once
per refresh interval and share the observation between
concurrent decisions using the same source. SR matches the exact served
`model_id` to a candidate's model name. Set `model_ids` when SR uses aliases,
mapping each alias to its served ID. Configure provider bindings to send each
selected model to that same infrastructure router; the router continues to
choose its replica and apply its native policies. No prompts are sent to the
metrics endpoint.

`on_error: fail` is the default when transport, authentication, decoding or
freshness checks fail. `on_error: local` explicitly permits the original SR
signal sources during an outage. It does not restore models excluded by a
successful health observation. A failed refresh never renews old health data;
an observation expires `refresh_millis` after the HTTP request started.
Selection reasoning records `runtime_metrics=external` or
`runtime_metrics=local:unavailable`. Omit `runtime_metrics` for the original
behavior. Timeouts and refresh intervals default to 250 ms and 1000 ms.

#### vLLM Router

The load factor uses in-flight requests on healthy regular replicas divided by
their replica count. `slo.max_inflight` uses the fleet total, including active
requests on unhealthy regular replicas, without replica normalization.
Between refreshes, each count also respects SR's current local in-flight count
as a lower bound: the selector takes the maximum, not the sum, of the two
overlapping observations. This retains immediate feedback for new local
requests without counting the same requests twice. It is not an exact union of
all clients' requests; the next fleet refresh updates the external observation.
Models absent from a successful observation, or with neither a healthy regular
replica nor a complete healthy prefill/decode pool, are excluded even when
`on_no_candidates` permits a fallback. Those models also remain excluded from
subsequent candidate adaptation. Prefill and decode workers are not
independent regular replicas: a complete healthy pair keeps the model
available, but does not provide a regular-replica load value. When such a
pool participates in a selection, load ranking is disabled for that decision
because its load is unknown. `/workers` health does not expose circuit-breaker
availability, engine queue length, KV occupancy or token throughput, so these
must not be inferred from this observation.

Quality still comes from the configured evidence index, cost from the model's
currency-denominated input/output prices, and TTFT/TPOT from SR's successful
response observations. The worker's `cost` field is a relative placement
factor, not a currency price. Router-wide latency histograms are not assigned
to individual models. The adapter never substitutes these unrelated values.

Only `vllm_router` accepts nonempty `scheduling_endpoints`. These optional
model-scoped scheduler owners provide **analysis evidence**.

```yaml
runtime_metrics:
  type: vllm_router
  endpoint: http://fleet-observer:8000
  timeout_millis: 250
  refresh_millis: 1000               # >= 2 * timeout_millis
  # Optional per-model scheduling owners when the Source supports them:
  scheduling_endpoints:
    model-a: http://scheduler-a:8100
    model-b: http://scheduler-b:8200
```

Each owner must own Program scheduling for its declared served model pool.
Owners are not inferred from worker URLs or arbitrary rank names. A multi-model
IGW can serve `/workers` while `/scheduling/diagnostics` returns 404; that means
`unsupported` for this capability, not zero KV pressure. Up to 16 distinct
owners are allowed, with a refresh interval at least twice the HTTP timeout.
Independent endpoints are fetched concurrently with the existing credential,
redirect and response-size limits. Optional scheduler failures do not discard
valid worker observations.

The normalized snapshot retains per-rank KV usage, token capacity/estimated
headroom and accounting source, backend and router queues, acting/reasoning
states, cache reuse/context-growth windows, timing/throughput windows, and
existing Program forecasts. Backend observation age/freshness, window support
and completeness, and forecast support/maturity remain attached. Missing
measurements stay absent. DP rank capacities are not summed as replicas;
window means are not TTFT/TPOT percentiles; existing Programs' forecasts are
not forecasts for a new request. Program/session/request identities are omitted
from these analysis projections.

#### NVIDIA Dynamo

To use one Dynamo frontend, set `algorithm.multi_factor.runtime_metrics`
as follows. Use the base URL of the frontend that serves the candidate models.

```yaml
runtime_metrics:
  type: dynamo
  endpoint: http://dynamo-frontend:8000
  on_error: fail
```

SR reads `GET /metrics` directly and selects a model pool. Dynamo selects
the worker. Omit `scheduling_endpoints`. The adapter supports aggregated
workers, including those labeled `decode` by Dynamo 1.8. Disaggregated
serving has not been verified.

- **Health and load.** SR sums available workers across target groups for
  each ready model. A pool with only pending or excluded workers has zero
  healthy replicas. Other models remain eligible. Load uses complete worker
  bookings per healthy replica, falling back to frontend active requests per
  replica. The frontend active total feeds `slo.max_inflight`.
- **Queue.** SR sums scheduler pending counts across policy classes and
  rounds up after dividing by healthy replicas. Waiting for the first token
  includes preprocessing. Missing pending counts leave queue depth unknown.
- **KV capacity.** For a single group, SR uses the highest rank usage and
  the smallest token headroom derived from router-tracked decode blocks.
  Dynamo reports block size and capacity per model. During a rollout the
  latest group can overwrite these gauges. When the scrape shows multiple
  target groups or another worker role, SR leaves KV usage and headroom
  unknown, even if the groups have identical hardware. A withdrawn group
  can leave its block count behind. If SR observed the overlap, it keeps
  that count out of admission while the same frontend reports it for the
  model. A new SR instance cannot detect a rollout it never observed.
  Health, load and queue checks still apply.

#### Capacity and ranking

Capacity evidence feeds **Validity → Admit → Rank**, not the weighted score.
`weights.kv_pressure`, `headroom`, `queue`, and `cache_affinity` remain accepted
for config compatibility and are ignored by scoring.

1. **Validity** keeps only models with healthy regular replicas in the fleet
   snapshot.
2. **Admit** removes pools that are infeasible for large requests
   (`InputTokens + ExpectedOutputTokens >= 512`) when fresh KV is near-full
   (`>= 0.75`), headroom is below demand, or the queue is a decision-grade
   hotspot. When KV/headroom evidence is missing, Admit returns Unknown and
   keeps the candidate unless its queue is hot. Short requests skip the
   KV/headroom gates, but `QueueHot` can still exclude a pool.
3. **Rank** compares Admit survivors with `weighted`, `lexicographic`, or
   `utility` (and optional candidate `estimates`).

Each healthy serving pool in the candidate list contributes one queue depth
to the median if it reports one. A reported zero counts. If only one pool
reports a queue, the selector uses the absolute threshold of 8 requests.
Aliases and reasoning efforts that share a pool receive the same queue
decision and remain separate candidates for ranking if admitted.

Program forecasts, rolling latency means and per-Program state stay
**analysis-only**: they describe existing Programs, not the new request.
`bench/runtime_metrics` can still collect them for controlled experiments.
Collecting a field does not establish a performance improvement.

The selector depends on the `runtimemetrics.Source` interface and its normalized
`Model` and `Pressure`. Each adapter decodes its backend's metrics. The
shared cache coalesces refreshes. Concurrent selectors can make the same
choice, and the backend router handles replica admission.

### Compose Admit with estimates / utility

`runtime_metrics` and `estimates` compose on the same `multi_factor` decision:
Admit filters first; `estimates.apply` + `objective.strategy: utility` then
ranks the survivors. Candidate estimates are answered by the decision-model
deployment (`estimates.deployment`, defaulting to the router decision model).

```yaml
multi_factor:
  runtime_metrics:
    type: vllm_router
    endpoint: http://fleet-observer:8000
    timeout_millis: 500
    refresh_millis: 1500
    on_error: fail
  objective:
    strategy: utility
    value_per_success: 0.01
  estimates:
    mode: apply
    timeout_ms: 2500
  on_no_candidates: fail
```

Use this optional compose when fleet pressure matters and you still want
decision-model estimates on Admit survivors. The fragment default remains
`weighted` in
[`config/fragments/algorithm/selection/multi-factor.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/algorithm/selection/multi-factor.yaml).
Short prompts (`TokensNeeded < 512`) skip KV/headroom Admit checks; `QueueHot`
can still exclude a pressurized pool.

### Utility only (decision-model estimates)

Omit `runtime_metrics` when you want the decision model to rank quality vs
cost without Admit. `estimates.apply` still calls the decision-model
deployment for `success_probability` / `estimated_cost`; latency and load stay
on live signals.

```yaml
multi_factor:
  objective:
    strategy: utility
    value_per_success: 0.01
  estimates:
    mode: apply
    # deployment defaults to the decision model
    timeout_ms: 2500
  on_no_candidates: fail
```

### Accuracy-first

`lexicographic` applies priorities in order. Each stage keeps candidates within
the declared relative tolerance of the best observed value, then passes that
band to the next stage.

Latency requires complete measurement coverage in the current band. This does
not relax quality eligibility or cost restrictions; missing quality and cost
evidence continue to follow their existing policies.

Only candidates surviving every priority remain eligible for later adaptation,
session protection, and dispatch. These steps cannot restore a model excluded
by an earlier quality or cost band. Recorded scores may still include excluded
models to explain the selection.

Preview returns `selection_trace` for lexicographic selection, and the request
record that the Dashboard's **Requests** page shows saves the same structure
under `route_diagnostics.selection_trace`:

- the stages reached and skipped, with measurement coverage and the available
  values;
- elimination reasons, and the final objective survivors.

Unknown values stay absent, while a measured zero remains zero. The trace shows
the base selector's candidates before Router Learning; the selected model is
reported separately.

:::note
Live measurements can change after a Preview, so its trace explains that
observation; it does not guarantee a later route.
:::

```yaml
algorithm:
  type: multi_factor
  multi_factor:
    objective:
      strategy: lexicographic
      priorities:
        - {factor: quality, tolerance: 0.03}
        - {factor: cost, tolerance: 0.05}
        - {factor: latency, tolerance: 0.05}
    quality:
      index: vllm-sr/intelligence@1.0.0
      on_missing: exclude
      min_coverage: 1.0
```

This keeps models within 3% of the best quality score, then chooses the cheaper
and faster candidate inside that band.

### Cost-first with a quality floor

```yaml
algorithm:
  type: multi_factor
  multi_factor:
    quality:
      index: vllm-sr/intelligence@1.0.0
      on_missing: exclude
      min_coverage: 1.0
      min_score: 65
    objective:
      strategy: lexicographic
      priorities:
        - {factor: cost, tolerance: 0.05}
        - {factor: quality, tolerance: 0.03}
        - {factor: latency, tolerance: 0.05}
```

The quality floor excludes models below 65 before optimization. The objective
then keeps the models within 5% of the cheapest estimate and chooses the best
quality inside that cost band.

`weights` cannot be combined with a lexicographic objective. A priority factor
may appear only once.

## Quality eligibility and missing data

```yaml
quality:
  index: acme/clinical-quality@1.0.0
  on_missing: exclude
  min_coverage: 0.5
  min_score: 60
```

- `index` selects a versioned built-in or operator index.
- `min_coverage` applies after the index's own missing-data policy. It can make a
  route stricter than the index definition.
- `min_score` is a hard floor on the index's declared scale and requires
  `on_missing: exclude`.
- `exclude` removes a candidate without qualifying exact-effort evidence.
- `disable_quality` keeps the pool, but one missing candidate disables quality
  for the entire comparison. It never changes weights for only one model.
- Selection diagnostics report the chosen intelligence score and coverage, or
  mark intelligence evidence unavailable; missing evidence is not shown as zero.

See [Open Intelligence Index](../../../benchmarking/open-intelligence-index) for
the built-in hierarchy and [Custom evaluations](../../../benchmarking/custom-evaluations)
for operator-defined evidence.

## Cost and SLOs

| Cost part | Source |
| --- | --- |
| Input | The request's pre-routing token estimate |
| Output | The output limit the backend receives: the caller's `max_tokens` or `max_completion_tokens` after the decision's `request_params`, when there is one |
| Neither known | The configured per-million-token rates |

The same request mix feeds the cost factor, `max_cost_per_1m` and the
`cheapest` fallback. A candidate without rates has no cost for any of them,
but a Model without `pricing` may carry its catalog
[list price](../../../installation/catalog-backed-models#list-prices), which
they read like any other rates.

```yaml
multi_factor:
  slo:
    max_tpot_ms: 200
    max_ttft_ms: 800
    max_cost_per_1m: 5.0
    max_inflight: 50
  latency_percentile: 95
  on_no_candidates: cheapest
```

The cost ceiling is inclusive. At $0.10 per million input tokens and $0.40
per million output tokens, a request with 32 input and 16 output tokens
meets a $0.20 ceiling exactly. With 31 input tokens and the same output,
the blended rate exceeds the ceiling even though it rounds to $0.20.

SLO ceilings are enforced only when the corresponding observation is
available. If every candidate is excluded, `on_no_candidates` chooses:

- `cheapest` or `first`;
- `fail`, a strict policy: the Router returns HTTP 503 and never substitutes
  the first configured candidate. Eval dry-runs report the selection as
  unavailable for the same request.

## Cache affinity

A provider's prompt cache belongs to one model, so switching models in the
middle of a conversation recomputes its whole context. On a continuing
conversation (a later turn, carried history, a `previous_response_id` or a
`prompt_cache_key`), the weighted objective adds a bounded bonus to the
candidate that served the session's earlier turns:

- **A tie-breaker.** It grows with the share of the request the cache would
  reuse, and never outweighs a clear quality, cost or SLO difference.
- **Lexicographic order holds.** The bonus applies only within the final band.

## Candidate estimates

`estimates` asks the decision model, for each candidate within the SLO
ceilings, how likely it is to answer the request and how long its answer will
be. It follows [CONCUR strategy routing](../../../proposals/concur-strategy-routing).

- **`observe`**: the estimates are recorded, and the selection, its scores and
  its objective stages are unchanged.
- **`apply`** (experimental): the objective chooses with them. The Router logs
  a warning at load, since the estimates are the decision model's own,
  uncalibrated answers.

```yaml
multi_factor:
  estimates:
    mode: observe
    # deployment: estimator   # defaults to the decision model
    # timeout_ms: 1000
```

The model answers two zero-shot presets about each candidate:

| Preset | Type | Recorded as |
| --- | --- | --- |
| `candidate_success` | Yes/no | `success_probability`, the probability of yes |
| `output_length` | Choice of four bands | `expected_output_tokens`, and each band's probability in `output_length_probabilities` |

- **Exact candidates.** Each candidate is its own state, described by its
  model, description, adapter and reasoning setting, so two reasoning efforts
  of one model are estimated separately. All states go in one call.
- **Expected output tokens.** The bands stand for 128, 640, 2,560 and 8,192
  tokens. Each is capped at the candidate's output capacity (the output limit
  the backend receives, the provider-rendered budget or the model's
  `max_output_tokens`, whichever is lowest), then weighted by its probability.
  The output limit is the caller's `max_tokens` or `max_completion_tokens`
  after the decision's `request_params`, so a `max_tokens_limit` caps it, in
  live selection and in Preview alike. That capacity is recorded as
  `output_capacity`, so an offline evaluation can recompute the expected
  tokens and cost for other band representatives.
- **Estimated cost.** The request's input tokens and the expected output tokens
  at the model's configured rates. A model without rates has no estimated cost.
- **Not calibrated.** `success_probability` is the model's own answer, and
  `calibrated` stays `false`.

`timeout_ms` bounds the whole call, so a decision with estimates waits up to
that long. In `observe` mode they are asked once the selection is made, so
they cannot change the load and latency signals the selection reads. In
`apply` mode they are asked first, and the objective reads those signals once
the answers arrive. A candidate whose answer is late is recorded as
`deadline_exceeded`, and one the model could not answer as `unavailable` with
its reason. Neither fails the request.

The estimates are saved under `route_diagnostics.selection_trace.estimates`
and returned by Preview, beside the stages of a lexicographic objective. A
weighted or utility objective records a trace that holds only the estimates.
The deployment that answers them must answer yes/no and choice questions.

### Choosing with the estimates

In `apply` mode the estimates replace two of the values the objective
compares, and nothing else:

| Factor | Without estimates | With estimates applied |
| --- | --- | --- |
| Quality | Catalog index score | `success_probability` |
| Cost | Configured rates on the cost forecast | `estimated_cost` |
| Latency, load | Live signals | Live signals |

- **Eligibility is unchanged**, apart from the estimated cost ceiling below.
  The SLO ceilings, the quality floor (`quality.min_score`) and
  `quality.on_missing: exclude` still decide which candidates take part, on
  the catalog index.
- **The objectives keep their meaning.** `weighted` normalizes the estimated
  values over the pool, and `lexicographic` compares them in priority order.
- **Two settings read only the estimates**, and are refused at load without
  `estimates`:
  - `objective.strategy: utility` with `objective.value_per_success`;
  - `slo.max_estimated_cost`.

```yaml
multi_factor:
  objective:
    strategy: utility
    value_per_success: 0.01   # value of one correct answer, pricing currency
  slo:
    max_estimated_cost: 0.002
  estimates:
    mode: apply
```

**Utility** chooses the candidate with the highest
`value_per_success * success_probability - estimated_cost`, CONCUR's rule for
trading accuracy against cost. It compares raw values, so a candidate's
utility does not depend on which other candidates are in the pool. Without
applied estimates, a utility objective compares with `weights`, as
`weighted` does. Cache affinity does not apply to it.

**The estimated cost ceiling** removes candidates whose `estimated_cost`
exceeds it before the objective runs. With a lexicographic objective whose
first priority is quality, that chooses the most likely candidate within the
budget. When no candidate fits, `on_no_candidates` applies: `cheapest` picks
the candidate with the lowest estimated cost, which can still exceed the
ceiling, so a decision that must never exceed it sets `fail`.

**Fallback.** Estimated and catalog values are never mixed in one pool. When
any candidate within the SLO ceilings lacks an available estimate, or, for
utility or the ceiling, an estimated cost (a model without rates), the
decision selects exactly as it would without estimates. The ceiling then does
not apply; `max_cost_per_1m` still does.

The trace records the base choice (`base_choice`), the choice with the
estimates (`estimate_choice`), whether they were applied (`applied`) and, if
not, why (`fallback_reason`: `estimate_unavailable` or
`estimated_cost_unavailable`). In `observe` mode `estimate_choice` is the
candidate the objective would have chosen, from the same live signals as the
selection, so the two modes can be compared before switching. Router Learning
and session policy may still choose among the eligible candidates afterwards.

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `objective.strategy` | `weighted` | `weighted`, `lexicographic`, or `utility` (needs `estimates`) |
| `objective.value_per_success` | — | Utility only: value of one correct answer, in the pricing currency |
| `objective.priorities[].factor` | — | `quality`, `latency`, `cost`, or `load` |
| `objective.priorities[].tolerance` | `0` | Relative band from the best value, from 0 to 1 |
| `quality.index` | Catalog default | Versioned quality index |
| `quality.on_missing` | `exclude` when explicit | `exclude` or pool-wide `disable_quality` |
| `quality.min_coverage` | Index policy | Minimum admitted evidence coverage, from 0 to 1 |
| `quality.min_score` | Off | Hard quality floor on the index scale |
| `weights.*` | `0.25` | Balanced quality, latency, cost, and load weights |
| `latency_percentile` | `95` | Observed latency percentile, from 1 to 100 |
| `latency_metric` | TPOT, then TTFT | Compare `ttft` or `tpot` consistently across candidates |
| `on_no_candidates` | `cheapest` | `cheapest`, `first`, or `fail` |
| `slo.max_estimated_cost` | Off | Ceiling on the estimated request cost, when the estimates are applied |
| `estimates.mode` | Off | `observe` records candidate estimates; `apply` (experimental) chooses with them |
| `estimates.deployment` | Decision model | Deployment that answers the estimates |
| `estimates.timeout_ms` | `1000`, or a `systemone` deployment's own | Bound on the estimate call, up to `60000` |

Latency and load observations are local to each Router process. Replicas may
therefore make different choices. Use shared telemetry or an infrastructure
router when fleet-global capacity is required.

See the complete fragment:
[`config/fragments/algorithm/selection/multi-factor.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/algorithm/selection/multi-factor.yaml).
