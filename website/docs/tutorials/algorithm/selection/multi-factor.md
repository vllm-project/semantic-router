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
| Load | Current in-flight requests in this Router process | Lower is better |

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

## Candidate estimates (observe only)

`estimates` asks the decision model, for each candidate within the SLO
ceilings, how likely it is to answer the request and how long its answer will
be. It is the first step of
[CONCUR strategy routing](../../../proposals/concur-strategy-routing). In
`observe` mode, the only mode, the estimates are recorded and the selection,
its scores and its objective stages are unchanged.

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

`timeout_ms` bounds the whole call. The estimates are asked once the
selection is made, so they add up to that much latency to the request but
cannot change the load and latency signals the selection reads. A
candidate whose answer is late is recorded as `deadline_exceeded`, and one the
model could not answer as `unavailable` with its reason. Neither fails the
request.

The estimates are saved under `route_diagnostics.selection_trace.estimates`
and returned by Preview, beside the stages of a lexicographic objective. A
weighted objective records a trace that holds only the estimates. The
deployment that answers them must answer yes/no and choice questions.

## Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `objective.strategy` | `weighted` | `weighted` or `lexicographic` |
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
| `estimates.mode` | Off | `observe`: record candidate estimates without changing the selection |
| `estimates.deployment` | Decision model | Deployment that answers the estimates |
| `estimates.timeout_ms` | `1000`, or a `systemone` deployment's own | Bound on the estimate call, up to `60000` |

Latency and load observations are local to each Router process. Replicas may
therefore make different choices. Use shared telemetry or an infrastructure
router when fleet-global capacity is required.

See the complete fragment:
[`config/fragments/algorithm/selection/multi-factor.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/algorithm/selection/multi-factor.yaml).
