# Backend runtime evidence

This collector observes vllm-router without sending inference or changing its
scheduler. It uses the same normalized metric source as the SR selector.

```bash
make run-runtime-metrics-collect GO_TOOL_ARGS='--endpoint http://127.0.0.1:8000 --owner economy=http://127.0.0.1:8100 --samples 30 --interval 1s' > observations.jsonl
```

The owner must serve **one declared model pool** and own Program scheduling.
A multi-model IGW's `/workers` endpoint is not necessarily the scheduler owner.
`--owner` keys are exact served model IDs; SR aliases use `model_ids` separately.
`--token-env` names a bearer-token environment variable, never a literal token.

Evidence is retained at rank granularity:

- KV usage, estimated used/headroom tokens, configured capacity, accounting source;
- backend running/waiting requests and router queued requests;
- active/paused reasoning and acting Programs;
- rolling prompt/completion/cached tokens, cached ratio, context growth,
  throughput, E2E/decode/router-queue means, fitted acting TTL;
- Program output token forecasts and quantiles, return probability, TTL,
  support counts, source and maturity, shared prefix size/freshness.

Scheduler mode (binding-only, global queue, prediction mode, token-count mode)
and profile counts accompany observations. Backend usage scaled into tokens
remains separate from the router's token estimate. Each successful scheduler
response has its own collection timestamp; this does not replace backend age.

Missing values remain null/absent, measured zero stays zero, backend observation
age and freshness remain attached. Rolling means retain sample counts and window
completeness. They are not latency percentiles. Program forecasts describe
existing Programs, not the next incoming request. No cross-rank sum or average
is assumed, and DP ranks are not independent replicas.

Statuses distinguish `available`, `disabled`, `unsupported` (404), `unavailable`
(transport/auth/server failure), and `invalid` (malformed evidence). Optional
scheduler failures preserve valid `/workers` facts. The collector removes
Program/session/request identifiers from forecasts; raw rank identities may
still identify infrastructure. Keep raw captures local and publish sanitized
aggregates only.

SR selection consumes health and load by default. The opt-in `kv_pressure`,
`headroom`, `queue` and `cache_affinity` weights additionally read the
adapter's worst-fresh-rank pressure. Everything else here, including Program
forecasts and rolling means, is **analysis-only**: it needs explicit scope,
freshness, support and request-identity gates plus separate ablation tests
before it may influence routing. Collecting a field does not establish a routing
benefit.

## Controlled follow-up profiles

Keep the current workers-only run as its own baseline. A feature experiment
must enable the relevant capabilities on the actual routing path, then compare
router alone, workers-only SR, and enriched SR with the same models and traffic.

1. Mixed short/long contexts: correlate KV pressure, token headroom, queueing
   and latency; separate observed backend pressure from router token estimates.
2. Hot/cold shared prefixes: measure cached token ratios and recomputation
   alongside quality and latency; do not infer request-specific affinity from
   a fleet-wide hit rate.
3. Multi-turn Programs with acting pauses and returns: observe retention,
   context growth, return/output forecast support and maturity. New requests
   without matching context must not inherit another Program's forecast.
4. Missing/stale observations and absent scheduler owners: assert unavailable
   states remain visible, rather than making a model appear idle or cheap.

A single-turn QA throughput test cannot validate all of these mechanisms.

| Evidence | Question to test | Paired outcome |
| --- | --- | --- |
| Token headroom, KV usage, backend/router queues | Does equal request count hide different token pressure? | TTFT/E2E tails, goodput, failures |
| Cached prompt ratio, shared prefix freshness, context growth | Does retaining affinity avoid recomputation as conversations grow? | Actual prompt/cached tokens, accelerator time, quality |
| Acting/reasoning states and return/TTL estimates | Does retention help returning Programs without starving active work? | Resume latency, queue age, cache reuse |
| Output quantiles, support, maturity and prediction mode | Are forecasts calibrated before they affect reservations? | Coverage of predicted quantiles, token error, latency |

Collect these alongside request-level quality grades, genuine content TTFT,
E2E latency and measured accelerator allocation. Router pressure and forecast
metrics are not quality labels or currency prices. Compare workers-only and
enriched policies with one feature family enabled at a time; include scheduler
shadow/active controls, hold out calibration tasks, counterbalance arm order and
report confidence intervals plus failure and observation-coverage rates.
