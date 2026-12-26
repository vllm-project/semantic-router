---
title: Cache probe results
description: Interpret repeated-prefix cache observations, check validation thresholds, and export a saved report for the native release checks.
---

# Cache probe results

The [repeated-prefix cache diagnostic](./tasks-and-targets#repeated-prefix-cache-diagnostic)
records what the provider reports about prompt-cache use. A completed probe
means the repeats finished, not that the cache thresholds passed.

## Per-repeat evidence

The `cache_observation` block contains the frozen `native_probes`, configured
target identity and every planned repeat. Each repeat links its call ID, session,
HTTP `response_status`, transport status, output completion, observed model and
config acknowledgement. Undispatched repeats have no invented response or token
values. Requested models and session IDs sent are distinct from Router response
evidence. A failed call retains the configuration hash acknowledged in
`x-vsr-trace` if response headers arrived. The expected hash is not a receipt.

Call receipts retain a `provider-cache-observation-v1` observation with the
selected source, present fields, qualification and usage-event index. Full call
detail and bounded SSE files retain the raw evidence. The diagnostic recognizes
the two nested cached-token paths and the verified DeepSeek hit alias.
[DeepSeek's schema](https://api-docs.deepseek.com/api/create-chat-completion/)
defines that alias as the nested cached count and requires hit plus miss tokens
to equal prompt tokens. Duplicate fields must agree, including aliases for prompt
and output token counts and cache writes across both token-detail objects.
Each count is used once.
The root `usage.cached_tokens` field remains unqualified legacy evidence.
An omitted count supplies no evidence. Any prompt, completion, hit, miss or write
count explicitly set to `null` is malformed, even when another alias reports a
valid count. This includes counts in either token-detail object.

Malformed, conflicting, incomplete and unqualified observations carry distinct
reasons. Earlier malformed/conflicting/unqualified events remain in `event_issues`
even if a later event supplies valid values. A call has one set of prompt
counts across SSE usage events: prompt total, cache hits, cache misses and
cache writes. Each event constrains only the counts it reports. An omission
does not assert zero; an explicit zero must agree. Hits plus misses must equal
the prompt total, and writes are part of misses, not an additional bucket.
For example, 40 hits out of 100 prompt tokens cannot agree with a later report
of 100 misses, even if that event omits hits.

Once a verified cache read and its prompt total have been reported together,
the report combines consistent prompt buckets with the final completion count;
it never adds repeated snapshots together. A contradictory event leaves the
ratio unknown and cache-dependent checks incomplete, even if a subsequent
event repeats the original values. For older receipts, the report checks the
selected observation against both the separately saved cache read and the final
usage. A saved read of zero conflicts with a later hit count of 40 even if the
final event reports only completion tokens. Older normalized receipts used zero
for omitted writes, so that zero alone cannot contradict a later write count.
An explicitly recorded stream bucket still counts, even when it is zero.
Reporting does not change the stored provider snapshot or billing.

## Ratios and validation thresholds

The full-cohort `cached_prompt_ratio` is available only when every planned repeat
completed and has qualified, complete usage. Its denominator includes fresh input,
cached input and cache-write tokens. Missing observations make that ratio null;
the report does not substitute the successful or reported-field subset. Generic
`cache_read_ratio` and billing retain their existing contracts and are separate
from this probe's response-facing observations. Final-response cache fields do
not establish cache reporting for hidden MoM child calls.

The reporting state, field count and source counts use only completed 2xx
responses. A non-2xx response cannot satisfy a reporting threshold, even if it
streams a cache count. Its receipt remains visible in the full cohort.

The frozen native thresholds produce pass/fail/incomplete predicates under
`validation`. Rates use the native four-decimal rounding and the cache ratio uses
six decimals. Zero-valued numeric thresholds are disabled, with
`enabled: false`; that does not turn an unknown measurement into zero. The default
minimum reporting state is `missing`, so the default gate only requires request
success. A success-only predicate can pass without any qualified cache evidence.
Cache-dependent predicates remain incomplete when they need malformed,
conflicting, unqualified or incomplete usage.

`success_rate` counts HTTP successes over all planned repeats. While outcomes are
missing it is an observed lower bound. A length-limited response can be an HTTP
success and a completed transport, but it counts as a failed probe repeat.
The normal run command can therefore finish successfully even
when a configured observation threshold fails. Gate the report explicitly:

```bash
vllm-sr benchmark report RUN_ID > report.json
jq -e '.status == "completed" and
  ([.benchmarks[] | select(.result_kind == "cache-observation-v1")] |
   length > 0 and all(.[]; .cache_observation.validation.status == "pass"))' report.json
```

## Native cache report compatibility

The top-level `cache_probe_compatibility` projection uses
`cache-probe-compatibility-v1`. Its `router` and optional `baseline` summaries
provide the field names consumed by the retained branch-image and GA tools,
including repeat count, prompt identity, endpoint/model settings, status counts
and cache thresholds. The native `stable_prefix_sha256` is the original 16-character
digest; `stable_prefix_full_sha256` preserves the full digest alongside it.
Each arm's `turns` uses the native row field names and retains the call ID,
transport status and existing provider observation.

For complete, qualified observations, the two nested cached-token paths and the
DeepSeek hit field reproduce the native token totals, reporting states,
source counts and threshold decisions. Repeated aliases and SSE snapshots still
count once. Input and output counts are projected independently. A completion-only
final event can use the prompt total from a qualified cache observation.
A count without evidence stays null, and contradictory aliases cannot supply
a total. Conflicting prompt buckets cannot supply a cache ratio.

Every planned repeat stays present, including an unstarted baseline. Unknown
HTTP status, usage, latency and model names remain null rather than adopting the
native runner's zero or empty-string defaults. `response_model` requires an actual
provider model field and retains it even if the stream ends early. If a completed
turn lacks that field, the projection is incomplete even when the Router sent its
selection header. Neither the requested model nor the header fills `response_model`.
For a MoM target, `selected_model` requires the recorded `x-vsr-selected-model`
response header, including when a routed request returns an HTTP error. A model
in the SSE body identifies the backend response, not the Router's selection.
A request refused before routing and a repeat never sent have no selection.
A failed repeat still makes the sequence incomplete. Older calls without header
evidence cannot qualify the Router arm. Direct baselines can still use their
observed response model.
Latency and requests-per-second describe this streaming execution,
not the buffered native run or a cache-performance comparison.

The projection carries `validation_failures` for incomplete execution, unknown
or unqualified cache usage, missing model/config/session evidence and failed
frozen thresholds. Both legacy readers consume those failures before their
numeric fallbacks, so null values cannot become a passing zero-cache result.
The projection status is `complete`, `incomplete` or `unsupported`; `complete`
does not certify full release readiness. The readers still apply their own
thresholds and require the remaining release artifacts.

The optional ref/image fields are explicitly caller-declared through
`evidence_identity_source: declared`. The per-call config hash and session
evidence remain distinct; these declarations do not prove which image served a
request. Root `usage.cached_tokens` remains unqualified compatibility evidence.
Null nested cache fields, unsupported response formats and transport/accounting/
budget failures retain their existing strict handling. This projection does not
retire either the original probe or its release-report consumers.
