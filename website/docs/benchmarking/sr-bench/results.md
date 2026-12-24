---
title: Read the results
description: Read sr-bench reports, scores and paired comparisons, use the Dashboard's evaluation pages, and recover unfinished work.
---

# Read the results

This page explains report metrics and scores, paired comparisons, the Dashboard
evaluation pages, and explicit recovery of unfinished work.

## Report metrics

Every report shows:

- **Denominators and counts:** the full planned denominators, and the scored,
  correct and failed counts.
- **Quality:** per-benchmark accuracy and uncertainty.
- **Tokens:** four exclusive token buckets.
- **Cost:** subject costs, and judge or simulator costs.
- **Time:** TTFT and latency percentiles, the request-time sum and the actual
  wall time.

Missing metrics stay null. Failed and partial runs stay visible, and don't
qualify as completed evaluations.

An explicitly incomplete `model_usage` receipt in `x-vsr-trace` means that
accounting is unknown. Usage, cost and inference count remain null, and any
listed calls are kept only as a partial trace. An incomplete receipt without
call entries doesn't mean that no inference occurred, even if the trace also
declares `inference_calls=1`. Capability-only runs can still grade a complete
answer; priced calls and explicit inference bounds fail when the required
evidence is unknown.

### Reconcile usage after a live run

For a terminal live run, `vllm-sr benchmark reconcile-usage RUN_ID` verifies
retained SSE usage and appends an idempotent, versioned accounting correction,
without model requests:

- **What changes.** Reports, comparisons and later exports use this derived
  accounting. The original call and result detail receipts, and the frozen
  manifest, stay unchanged.
- **What the report shows:** the correction hash, its time, the verified and
  changed counts, and the old and new known spend. Missing or conflicting
  evidence stays unknown.
- **What it can reprice:** single-model calls and proven direct MoM calls. A
  multi-call MoM can't be repriced from its final response stream alone.

### Cache-neutral cost

Reports also provide `cache_neutral_cost_usd`: a counterfactual,
token-equivalent subject cost that prices all prompt tokens at the frozen
fresh-input rate, plus output. Comparisons show its saving percentage against
the same selected baseline, beside the observed four-bucket costs.

Use both when sequential runs warm caches. The cache-neutral figure is not
billed spend, nor a measured cache-free execution.

### Continuity across a task's requests

Each target and benchmark also carries a `continuity` block. It reads each
task's subject requests in stored order, without judge or simulator calls:

| Field | Counts |
| --- | --- |
| `multi_request_tasks` | Tasks with two or more subject requests, such as agent and coding tasks |
| `model_switches` | Consecutive requests whose selected model differs, with the per-task mean and maximum |
| `model_switches_by_phase` | The same switches, each under the phase of the later request |
| `decision_changed_tasks` | Tasks whose routing decision changed |
| `switched_accuracy`, `unswitched_accuracy` | Accuracy of the tasks with and without a switch, over `switched_tasks` and `unswitched_tasks`; failures count as incorrect |
| `unknown_model_requests` | Requests without a selected model |
| `multi_inference_tasks` | Tasks with a request that made several inference calls, such as an executor's or a fallback's |

- **A switch is a fact, not a penalty.**
- **Unknown models aren't switches.** Switches are counted between the known
  selections around a request without a selected model.
- **Multi-inference tasks are counted only there,** because a request that
  made several inference calls hides its own model sequence.

### Session mode

Each continuity block reports the target's `session_mode`:

- **`stateless`** is the default.
- **`session_aware`** sends an opaque `x-vsr-session-id` and the same value as
  `x-conversation-id` on every subject call in a
  live run. The value stays the same across calls in one case, and differs
  across runs, cases and targets. Judge and simulator calls never carry the
  headers, and subject call receipts keep both identities as `session_id` and
  `conversation_id`.
- **The Router's session policy** must be enabled in its own configuration.
  Preview and replay reports stay `stateless`.

To compare both modes on the same tasks, include a target of each mode against
the same Router.

### Phases

A selected-model response header takes precedence over the model named in the
stream. Successful receipts record `provider_model_observed` separately from
the requested model used for request and pricing identity. If neither the header
nor the stream names a model, the selection stays unknown. Reports keep the
legacy fallback only for older receipts without this observation field.

Subject call receipts include `phase` and `phase_source`. For MoM targets,
sr-bench requests the Router's `x-vsr-trace` to read its session policy phase:

| `phase_source` | Means |
| --- | --- |
| `router` | The trace contained `session_phase`. An unsupported nonempty Router phase is stored as `unknown`. |
| `request` | The trace had none, so sr-bench derived `tool_loop` or `user_turn` from the latest messages. |

### Provider cache reads

Provider cache fields keep their presence separately from their numeric
values:

- **Reported flags.** `cache_read_reported` and `cache_write_reported` are
  true only when the provider sent the corresponding field, including an
  explicit zero.
- **Ratios.** The target and benchmark metrics expose `cache_read_ratio` and
  `cache_read_call_count` over only the subject calls with
  `cache_read_reported=true`, so missing cache usage stays unknown instead of
  becoming a zero-hit observation.
- **Streamed calls.** `cache_read_usage` keeps the normalized usage event that
  reported cache reads; later events that omit cache fields don't erase it. If
  that event lacks normalized prompt usage, its sample is counted but its ratio
  stays null, because its denominator is unknown.
- **Older runs** stay readable: missing phases group under `unknown`, and
  cache-read metrics report a null ratio with a zero sample count.

## Scores and comparisons

### The sr-bench score

The full sr-bench score uses fixed benchmark weights, and requires all nine
complete benchmarks:

| Benchmark | Weight |
| --- | --- |
| MMLU-Pro | 10% |
| SimpleQA | 10% |
| GPQA | 15% |
| HLE | 15% |
| ARC | 10% |
| LiveCodeBench | 10% |
| SciCode | 10% |
| Terminal-Bench | 10% |
| τ³ | 10% |

A subset macro result keeps its subset label, and is not the full score.

### Router Flow GPQA diagnostic

The opt-in `router-flow-gpqa-evalscope` smoke diagnostic has its own frozen
adapter version. It applies EvalScope 1.8.1's grader to completed final answers,
while sr-bench retains streaming, no retries and output-limit failures.
Its accuracy still divides by all planned cases, including failed and
undispatched cases. Reports label it an extension diagnostic and leave
`sr_bench_score` null. This is not unchanged native benchmark parity.
Retain the frozen manifest for the native source and suite digests, choice
order, sampling and any smaller-prefix disclosure; the report's plan and case
hashes identify that manifest. Public reference scores are not included.

### Paired comparisons

Paired comparison selects the strongest observed single model, by the same
aggregate over identical cases, and records that selection:

- **Ties.** Exact weighted-quality ties prefer the single with the lowest
  complete known total cost, then a stable target ID. The report lists every
  tied-best single; if any of them has incomplete total cost, savings stay
  unknown.
- **Savings.** Comparisons report **total cost savings** across subject and
  judge or simulator calls, and **subject cost savings** separately. Both use
  `100 × (1 − candidate cost / baseline cost)`, with the same scope and
  complete, compatible accounting. The API names them
  `total_cost_saving_percent` and `subject_cost_saving_percent`; cache-neutral
  comparisons stay subject-only.

:::caution
A small dev sample shows direction. A quality non-inferiority claim needs a
prespecified margin and a holdout confidence interval, and token-equivalent
self-hosted prices don't establish GPU invoice savings.
:::

### Confidence intervals

- **The default paired quality interval** is a conservative weighted
  Hoeffding bound for independent case differences. It stays nonzero when
  every observed pair ties, including all-wrong samples.
- **The stratified bootstrap interval** is kept as a diagnostic. A degenerate
  `[0, 0]` bootstrap from a small tied sample doesn't prove equivalence.
- **Neither interval** includes the uncertainty from selecting the strongest
  observed baseline, from tuning selection, or from dataset contamination.

### Keep the holdout unseen

Before reserving a Standard holdout, exclude previously generated, inspected
or tuned-on cases by stable ID and input fingerprint. A different seed or a
`holdout` split label doesn't establish independence. Retests are still
useful, but report their exposure separately from unseen validation.

## Cache-observation diagnostics

`cache-token-probe-v1` declares `cache-observation-v1`. A completed result means the
repeat sequence finished through the bounded transport. It has null answer,
correctness and score fields; it is counted as `observed`, not `scored`.
Threshold failure is separate from execution failure.

The `cache_observation` block contains the frozen `native_probes`, configured
target identity and every planned repeat. Each repeat links its call ID, session,
HTTP `response_status`, transport status, output completion, observed model and
config acknowledgement. Undispatched repeats have no invented response or token
values. Requested models and session IDs sent are distinct from Router response
evidence.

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
final event reports only completion tokens. Reporting does not change the stored
provider snapshot or billing.

The full-cohort `cached_prompt_ratio` is available only when every planned repeat
completed and has qualified, complete usage. Its denominator includes fresh input,
cached input and cache-write tokens. Missing observations make that ratio null;
the report does not substitute the successful or reported-field subset. Generic
`cache_read_ratio` and billing retain their existing contracts and are separate
from this probe's response-facing observations. Final-response cache fields do
not establish cache reporting for hidden MoM child calls.

The frozen native thresholds produce pass/fail/incomplete predicates under
`validation`. Rates use the native four-decimal rounding and the cache ratio uses
six decimals. Zero-valued numeric thresholds are disabled, with
`enabled: false`; that does not turn an unknown measurement into zero. The default
minimum reporting state is `missing`, so the default gate only requires request
success. A success-only predicate can pass without any qualified cache evidence.
Cache-dependent predicates remain incomplete when they need malformed,
conflicting, unqualified or incomplete usage.

`success_rate` counts HTTP successes over all planned repeats. While outcomes are
missing it is an observed lower bound. Strict sequence completion also requires
complete output. The normal run command can therefore finish successfully even
when a configured observation threshold fails. Gate the report explicitly:

```bash
vllm-sr benchmark report RUN_ID > report.json
jq -e '.status == "completed" and
  ([.benchmarks[] | select(.result_kind == "cache-observation-v1")] |
   length > 0 and all(.[]; .cache_observation.validation.status == "pass"))' report.json
```

For new plans that include a non-binary benchmark, `result_kinds` in the frozen
manifest and report provenance lists every benchmark, including binary ones.
Binary-only plans still omit the field. Workers, run summaries and reports expand
implicit binary kinds when loading older mixed plans. The saved manifest retains
the exact declarations and digest that were reviewed.

Cache and mixed cohorts have no combined quality, Wilson interval or published
sr-bench score. Their `fault_summary` counts faulted and unfaulted tasks, but
leaves each group's `correct` and `accuracy` null. The Dashboard shows
**Not applicable** for cache-only quality. Mixed cohorts have no combined
accuracy; graded rubric and token-coverage benchmarks retain their own scores.
Observed cases do not become scored cases. Binary-only comparison, replay,
regrade and training export reject
them. Latency, URL differences and a stable session ID do not prove cache reuse,
model equivalence or savings. Local HTTP fixtures establish observation behavior;
real runtime/model qualification, downstream compatibility and owner review still
gate removal of the retained probe.

### Native cache report compatibility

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
provider model field and retains it even if the stream ends early. A requested
model or selected-model header does not fill it.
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

## Session-routing observations

`live-session-routing-v1` declares `session-observation-v1`. These custom cases
measure request and routing behavior, not answer correctness. Accuracy and score
are null, and the Dashboard labels quality **Not applicable**. They do not change
the published benchmark IDs or weights.

The `session_observation` report keeps planned, attempted, completed, failed and
undispatched turn counts separate. The HTTP success rate uses every frozen turn
as its denominator, so a partial run is a lower bound. A length-truncated HTTP
success still counts as a failed turn, not an undispatched turn. Latency uses
successful responses; p95 is assessable only for a complete session run. Selected-model
continuity and tool-loop switch violations use only transitions with known
models. Missing model, usage and cache evidence remains unknown. Each turn's
cache qualification is checked against the saved call's final usage without
changing the original provider receipt.

For mixed targets, the Dashboard shows scored and observed case counts separately
alongside their combined count over planned cases. Session details come from the
per-benchmark report even when the target also ran other benchmarks.

Each turn records three distinct phase values: `benchmark_phase` comes from the
frozen schedule, `request_phase` is derived from the messages actually sent, and
`router_phase` is present only when the Router response supplies its phase
header. The `previous_response_id_sent` field reflects the actual outgoing
request body, not the presence of a response ID in a native report. Phase
metrics keep those sources separate.

Threshold validation is a routing and transport check, not a quality grade.
`session_recovery.error_recovery_status` remains `not_measured`: a failed call
ends that frozen session case. Idle-resumption counts show whether a later
request was attempted and reused the same client session ID; they do not prove
Router recovery or session retirement. The `stateful-heavy` schedule labels
prompt phases and does not send Responses API state. Retry and provider-state
controls that require unsupported behavior are rejected.

## Scripted agent-task diagnostics

`agent-task-chat-v1` declares `token-coverage-v1`. A task's credit is the native
case-insensitive substring match fraction, rounded to four decimals. For example,
three matched terms out of seven earn `0.4286`. These terms are required answer
strings, not tokenizer usage. Each completed result retains expected, matched and
missing terms plus an independent `full_credit` flag. Binary `correct` stays null.

The `token_coverage` report block names planned, graded, failed, cancelled and
pending task instances. `mean_credit` is the native four-decimal mean and appears
only when the entire planned cohort is graded. A failed or unattempted grade is
missing, not zero. `full_completion_rate` counts full-credit task completions over
all planned instances; for an incomplete run it is an observed lower bound, not
a success-only quality estimate.

Scripted phases stay in `scripted_phase_counts` and each turn's `scripted_phase`.
`observed_router_phase_counts` includes only Router response evidence;
`derived_request_phase_counts` identifies the request-based fallback. Each turn
links its call receipt, session ID, observed model, finish reason and error.
Unattempted turns remain visible. `scripted_tool_loop_switches` counts observed
model changes at scripted tool-loop turns, without claiming that tools ran.
The separate `continuity` block retains request-level model and decision changes.

These cohorts have no binary accuracy, Wilson interval, macro accuracy or
published sr-bench score. Mixed runs expose each benchmark separately and have no
combined quality score. Binary-only compare, replay, regrade and training export
reject this result kind until those protocols are defined for it. The Dashboard
shows the mean task credit for a fully graded cohort and marks binary accuracy as
unavailable; an incomplete cohort has no mean credit, not a credit of zero. Read
the report JSON for completion rates and phase evidence; this slice does not add
Dashboard charts.

Healthy, fully graded cohorts preserve the native metrics. Streaming,
visible-final-only grading, strict output limits and stopping after unexpected
transport failures can change incomplete legacy results. Controlled HTTP fixtures
establish transport and reporting behavior, not model quality or permission to
retire the retained runner.

## Router Flow MRCR diagnostic

`router-flow-mrcr` preserves EvalScope 1.8.1's `mrcr_score` sequence ratio and
token-count bins as an opt-in diagnostic. Preparation needs an operator-supplied
JSON, JSONL or Parquet source file and a declared `--revision`; it does not fetch
the corpus. The prepared manifest records the file digest, declared revision,
native EvalScope revision and selection parameters.

From the repository root, install the extra with
`pip install -e 'src/vllm-sr[mrcr]'`, then prepare the local source:

```bash
vllm-sr benchmark dataset prepare --benchmark router-flow-mrcr --local \
  --source-path /path/to/mrcr.jsonl --revision SOURCE_REVISION --profile smoke
```

The smoke profile scans at most the first five source rows before filtering to
two needles and context sizes greater than 65,536 and at most 262,144 tokens.
The quick profile matches the formal eight-needle selection capped at 131,072
context tokens, without a row cap. Context sizes use the native `o200k_base`
content-token count; bin assignment adds reference-answer tokens and uses the
native inclusive edge rules.

The adapter passes native role/content messages through `context.call` and
grades its final visible text. The registered EvalScope adapter sets
`prefix_filter` to `None`, so its `lstrip(None)` removes leading whitespace
before the prefix check, prefix removal and `SequenceMatcher` ratio. Trailing
whitespace stays in the prediction and can change the score. This uses
sr-bench's streaming calls, frozen plans and failure accounting, not EvalScope's
native runner or report pipeline. Incomplete output has no grade. The transport
does not reproduce hidden tool calls or other configured EvalScope filters and
extractors.

Reports expose `mrcr.overall` and nonempty `mrcr.by_token_bin` cohorts. Scores
are available only when every planned case in that cohort is graded; failures,
cancellation and pending cases stay missing rather than zero. MRCR has no
binary accuracy and is excluded from fixed published weights. Mixed runs keep
per-benchmark results but have no combined quality score. Binary-only compare,
replay, regrade and training export reject MRCR runs.
The Dashboard marks binary accuracy as not applicable; the sequence-ratio
cohorts remain in the report JSON.

Local HTTP fixtures validate this transport and report contract. They do not
establish corpus or model parity, and do not qualify the retained native runner
for retirement; that still needs real-corpus validation and native-owner review.

## Weighted rubric diagnostics

DRACO uses the versioned `weighted-rubric-v1` result kind. Its
`weighted_rubric` report block retains planned, graded, failed, cancelled and
pending counts, with separate domain summaries. Per-case results retain signed
totals, positive ceilings, positive rewards, negative penalties and criterion
verdicts. A valid normalized grade remains clamped to [0, 1]; a negative total
can therefore produce a valid zero.

For weighted and mixed cohorts, `fault_summary` still counts faulted and
unfaulted tasks, but both groups report `correct` and `accuracy` as null.

A missing or failed grade is not zero. Invalid rubric denominators, malformed
judge output and incomplete generations fail explicitly, and the weighted mean
remains null unless every case in that cohort is graded. The legacy comparison's
intersection of successful cases is a different denominator and is not used here.

Weighted cohorts have no binary correctness, accuracy, Wilson interval or
published sr-bench score. Mixed runs retain each binary benchmark's existing
metrics and each weighted benchmark's separate report; they have no combined
macro accuracy. Call counts, costs and completion counts still cover all tasks.
The Dashboard shows the normalized weighted score for a fully graded cohort
and marks binary accuracy as unavailable. An incomplete weighted cohort has
no score, not a score of zero. The report JSON also includes the domain breakdown.

Binary-only compare, replay, regrade and training export reject weighted or mixed
runs. The first DRACO slice covers final-answer execution and reporting, not
paired policy efficacy. Controlled fixture results do not establish population
quality or authorize legacy retirement; those require real-corpus, pinned-judge
qualification and the area's owner review.

## Use the Dashboard

### Runs

**Observe → Evaluations** opens on **Runs**, with a search box and **Status**,
**Benchmark**, **Profile** and **Type** filters. Each row shows the run, its
benchmarks and targets, its status, the best score and the cost. Read-only
polling reconnects after a temporary network failure
and discovers CLI-created runs; closing or refreshing the page doesn't restart
a run.

### Create an evaluation

In **New evaluation**:

1. **Choose a profile:** **smoke**, **quick** or **standard**. These are the
   actual run profiles; standard uses the holdout split.
2. **Select benchmarks,** one or more, or **Select all benchmarks**. Available
   sources must share a profile, seed and split.
3. **Review plan.** It reuses verified prepared groups, downloads missing
   groups and supported data dependencies in one background preparation job,
   then composes the frozen sources without calling a model:
   - selecting all benchmarks from one source reuses its original identity;
   - a subset or multi-source composition creates a reusable frozen dataset;
   - conflicting selections are rejected rather than silently merged.
4. **Set sampling, budget and request or case limits** with the form
   controls; no JSON editing is needed. Registered target settings override
   run defaults and stay read-only, and a **Dry run** also accepts
   optional session and conversation context, for inspecting
   session-dependent routing.
5. **Review the frozen plan** before starting. Plan review doesn't generate
   model answers.

### Datasets

**Datasets → Prepare dataset** is an optional management entry point that
downloads and freezes a built-in source, through the same service as
`benchmark dataset prepare`. Preparation progress and errors survive page
refreshes, and completion refreshes the available datasets.

- **Find a dataset** with search, profile and benchmark filters, and
  pagination.
- **Open a dataset** to browse its questions, benchmark coverage and subject
  groups. Questions load in pages of 25, with benchmark and category filters
  and text search. Opening one shows the task instructions and choices,
  including complete code and agent task inputs when the pinned source is
  available.
- **Never shown:** reference answers, hidden tests and tool credentials.
  Source details and hashes are behind disclosure controls.
- **Evaluate dataset** reuses the chosen data.
- **Question totals.** Each profile's total is the sum across its prepared
  sets. Sets may overlap, so it's not a count of unique questions, nor the
  selected run's denominator.

:::caution
Browsing public questions doesn't establish that they're unseen. Never use
standard tasks for tuning.
:::

### Run details

Opening a run shows its status, progress, best score, cost and duration, then
**Results**, **Questions**, **Calls**, **Activity** and **Protocol**. Start with
the aggregate results, then inspect individual responses, live activity and
events, accounting and the frozen configuration as needed.

While a run is active:

- **Elapsed time** keeps updating, even when no further question has finished.
- **Active calls** show their phase, elapsed time, latest recorded response
  activity and received bytes. That tells a long response from one that has
  stopped arriving; it doesn't establish answer quality or billable token
  usage. Tokens and costs need a complete usage receipt.
- **From the CLI,** `vllm-sr benchmark show RUN_ID --calls --active` reads the
  same activity; `--after` and `--limit` bound each page.

### Compare runs

Select runs in the table and choose **Compare**, or open a run and choose
**Compare with…**. The comparison guides two choices: a live single-model
baseline with compatible saved outcomes, then any number of eligible candidate
runs.

- **Baselines** without a compatible candidate are excluded.
- **Candidates.** Search narrows the list, and **Select all** selects matching
  available runs across pages. Candidates are ordered by creation time, and
  selections are kept in the URL.
- **Changing a selection.** Changing the baseline clears the candidates, and
  changing any selection hides earlier comparison results until
  **Compare runs** is selected. The service still validates every paired
  outcome before showing a comparison.
- **Results.** Quality and cost, and iteration charts accompany paired
  confidence intervals, savings, tokens, latency and wall time. Result cards
  are paginated; charts and CSV and JSON exports keep all selected
  comparisons. The interface isn't limited to two tuning iterations.

:::note
A positive estimate with an interval spanning zero is not proof of a gain.
:::

### Frozen recipes

For a MoM target, the operator can register `capture_recipe: true` with its
`config_hash` and canonical `preview_url`. The worker then captures a redacted
recipe projection from the Router config API, but only when:

- the generated and active runtime hashes match the frozen target, before and
  after capture; and
- the source config ETag stays unchanged.

**Frozen recipes** displays and downloads that server-observed snapshot, its
capture time and projection hash; runtime calls separately acknowledge the
active config hash. Deployment wiring and secrets are omitted, so the download
is a recipe artifact, not a complete deployable configuration. Existing runs
without a snapshot show that it's unavailable, rather than borrowing a later
recipe.

### Paging and events

- **Calls and results** fetch at most 100 rows at a time and display 25 per
  page; full call bodies load on inspection. Search applies to loaded rows,
  while metrics and routing distributions come from the complete report.
  Recovery candidates, exclusions and child attempts are paginated too.
- **Run events** shows human-readable saved activity, oldest first, with
  event-type filters and 25 rows per page. Opening details fetches at most
  1,000 events, and **Load more events** reads the next saved page. A full API
  page is labelled as a loaded count, because the endpoint provides no total,
  and filtering applies only to loaded events.
- **Snapshots.** Events are a snapshot: **Reload evidence** in the run's menu
  loads a new one, while run progress keeps polling independently. A failed
  page read keeps its cursor and existing rows.
- **No new calls.** Regrade and training export reuse saved evidence, without
  new model calls.

## Recover unfinished work explicitly

A stopped worker or a lost acknowledgement is not permission to retry
generation. Inspect saved dispatches and calls first. On a terminal run,
**Review recovery plan** separates two scopes:

- **Continue undispatched cases** selects cells that have never dispatched a
  model call.
- **Retry known failed cases as new attempts** requires explicit cell selection
  and acknowledgement of additional attempts and spend. Ambiguous calls, unknown
  billing, completed answers and already-claimed cells are excluded.

Both create a separate child run and keep the parent:

- **Scope.** Progress, denominator and costs belong to the child; parent spend
  stays separate in the lineage panel. A recovery child doesn't turn a partial
  parent into a completed benchmark.
- **Lost responses.** The Dashboard saves the exact pending recovery
  submission in the current tab, and reuses its idempotency key after a lost
  response.
- **Nothing automatic.** There's no automatic generation retry or worker
  restart.

```bash
vllm-sr benchmark recover-plan RUN_ID --mode undispatched --output recovery.json
# Review eligible/excluded cells. Optionally set selected_cells to a reviewed subset.
vllm-sr benchmark recover RUN_ID --plan recovery.json --idempotency-key recovery-1
```

For `--mode failed`, the final command also requires
`--acknowledge-new-attempt`. Reuse the same plan, cells and idempotency key
when reconciling an uncertain submission.
