# Eval for Routing

**Status: Phases 1–5 are available in the local quickstart. Managed startup and real inference were verified with local Ollama.**

This plan replaces the previous component checklist. It describes the intended
product, what we reuse from sr-bench, and five delivery phases. Existing local
code is provisional; its presence does not make a design decision approved or a
phase complete. All work remains local: no publishing, issues, PRs or pushes.

## 1. The problem we are solving

A developer already has an application calling an LLM. Before adopting Semantic
Router, they need to answer:

> On my application's requests, will routing preserve answer quality while
> improving cost, latency or reliability? Where will it make things worse?

The repository already supports meaningful evaluation. The gap is the path from
an application workload to a useful, repeatable routing comparison:

- **Benchmark coverage is not workload coverage.** Public suites do not establish
  performance on a customer's prompts, context, traffic mix and success criteria.
- **Capturing application calls is still separate work.** The existing benchmark
  workflow does not provide the proposed lightweight application SDK and trace inbox.
- **Preparing a customer dataset requires engineering.** Users must assemble
  replayable inputs, preserve context, define scoring and connect model targets.
- **Custom evaluation records are measurements, not collection and execution.**
  Adding a record to router configuration does not capture or evaluate requests.
- **The adoption loop is fragmented.** Capture, curate, compare, inspect failures
  and evaluate a revised configuration need one coherent user experience.

The product is a workload evaluation workspace within Dashboard's Evaluation
area. It helps users make an adoption decision and improve routing afterward.
It does not automatically change their application's routing configuration.

## 2. The user journey

### Connect: “Let me try this with my application.”

The user starts the local Semantic Router stack and opens **Evaluation → My
workload**. They create a project and receive a project-specific SDK snippet.
The page shows the endpoint, an ingest-only token and connection status.

Installation is one command; recording requires explicit initialization and a
wrapped model client. The initial package supports Python and OpenAI-compatible
Chat Completions, including async and streaming. It should not pull the router
CLI or database driver into the user's application.

The SDK observes calls to the application's existing provider. It does not route
those calls elsewhere or launch evaluations. Content capture is opt-in, with a
redaction hook and sampling controls. The UI makes the difference between
metadata-only observation and replayable content clear.

**Success:** a developer sees their first application call in the portal and
knows whether its content was captured and whether it can be evaluated.

### Collect and curate: “Which requests should I evaluate?”

The trace inbox shows time, model, duration, status, tags and replay eligibility.
Users inspect inputs and outputs, filter a representative sample, exclude
irrelevant or incomplete calls, add reference answers where appropriate, and
save an immutable dataset version.

JSONL upload feeds the same validation and dataset flow. Import first shows a
preview with accepted, duplicate, rejected and non-replayable counts. SDK users
should not need to understand the upload format; users bringing logs get a
schema and a small example.

A dataset records its source events, selection rules, content hash and grouping.
Related turns stay together when creating development and held-out selections.
An edited label or changed selection creates a new version. A held-out label
alone does not prove that a user has never inspected the data.

**Success:** the user has a named, reproducible workload with understandable
coverage and exclusions, rather than a collection of unexplained logs.

### Configure: “What am I comparing, and what will it cost?”

The comparison form asks for:

- A dataset version and development, held-out or exploratory selection.
- One fixed baseline model and one router target with its available model pool.
- The router configuration revision and the effective generation settings.
- A scoring method: diagnostics, reference/task checks, or a model judge.
- Time, call, concurrency and spending limits, plus acceptance thresholds.

Model destinations and credentials come from the existing registered-target
workflow. The form selects those targets; credentials are never embedded in a
trace or copied into a report. If targets are missing, guide the user through
registration instead of presenting an unexplained empty dropdown.

**Review comparison** validates replay eligibility, target settings, scoring
requirements and available pricing, and checks connectivity without generating
answers. It shows how many model and judge calls are planned, cost-estimate
assumptions, and any limitations. **Start evaluation** is the separate action
that authorizes model calls. A lost submission response reuses the same request
identity; it does not create another run.

### Run and investigate: “Did routing help, and why?”

The worker runs the same saved inputs through two paths:

- **Baseline:** call the selected fixed model directly.
- **Candidate:** call the router, then observe the backend and result it selects.

The portal shows queued/running/partial/failed/completed states, progress, known
spend and cancellation. Closing the page does not stop the run. Opening it again
shows the saved state.

The report connects overall tradeoffs to individual requests: paired answers,
quality evidence, selected model, decision/fallback evidence when available,
latency and cost. Users can inspect categories that regressed even when the
average improved. They can export the report, revise the routing configuration
and create a new comparison while retaining the original dataset and results.

**Success:** the user can explain whether routing is suitable for this workload,
what evidence supports that conclusion, and what to change next.

## 3. Architecture and ownership

```mermaid
flowchart TD
    A[Application + small SDK] -->|background batches| B[Capture API]
    U[Existing logs / JSONL] -->|preview and validated import| B
    B -->|acknowledge after commit| P[(Postgres)]
    UI[Dashboard workload workspace] -->|authenticated management API| S[sr-bench service]
    S <-->|projects, traces, datasets, plans, jobs, results| P
    S -->|freeze plan and enqueue on Start| Q[Postgres evaluation jobs]
    Q --> W[Workload worker]
    W --> E[Shared sr-bench call execution and accounting]
    E --> F[Fixed model]
    E --> R[Router → selected backend]
    F --> G[Workload scoring and report reduction]
    R --> G
    G --> P
    P -->|saved evidence through service| UI
```

**Application boundary.** The SDK has a bounded memory buffer and a background
exporter. It batches and retries telemetry with stable event IDs. Capture failure
must not change provider responses or fail application inference. Queue overflow,
exhausted retries and lost events are observable. Unsent memory-buffered events
can be lost on a process crash; the first version does not promise durable SDK
spooling. Streaming records indicate complete versus partial consumption.

**Service boundary.** Extend the existing independent sr-bench service. Dashboard
continues to authenticate users and proxy management requests. SDK ingestion uses
a separate project-scoped credential that cannot read private traces, manage
projects or start evaluations. The service owns validation, authorization and
persisted state; the browser does not calculate authoritative scores.

**Storage and queue.** Postgres stores workload projects, traces, dataset versions,
plans, jobs, call attempts and results. Ingestion commits bounded batches directly
to Postgres; there is no separate ingestion broker. Evaluation jobs reference
frozen data instead of copying large payloads into queue messages. Workers claim
jobs in short transactions with leases, then release database locks before model
calls. No Kafka, Redis or ClickHouse is needed for the initial deployment.

**Local deployment.** Add Postgres and workload configuration to the existing
`vllm-sr serve` lifecycle, with migrations, readiness, persistent volumes and
clear status messages. Start with one workspace and one worker, then increase
bounded concurrency only after measuring behavior. A user may connect an
existing Postgres instance. Local storage still permits remote inference when
the user configures remote models or judges; the review screen must say so.

## 4. What we reuse from sr-bench, and what we build

The table describes the intended integration, not a claim that current modules
already support arbitrary application traces.

| Area | Existing capability to reuse | New work / integration boundary |
| --- | --- | --- |
| Service and lifecycle | Independent HTTP owner in `service.py`; local service wiring in `sr_bench_runtime.py`; shared CLI/Dashboard access. | Add workload endpoints, SDK authentication, Postgres configuration and worker lifecycle within this service. |
| Dashboard access | Existing authenticated Go proxy, Evaluation permissions, read-only behavior and frontend request layer. | Register workload route contracts and build the Connect → Dataset → Compare → Report screens. SDK tokens bypass neither browser authentication nor run permission checks. |
| Model targets | Registered `single`/`mom` targets, credential references, configuration hashes, model prices and target profiles. | Use the same registry. Add workload-oriented selection and preflight feedback; do not invent a second model/credential configuration system. |
| Model calls | `transport.py` already handles bounded streaming, cancellation, final-answer extraction, routing receipts, usage buckets and model/config acknowledgments. | Reuse this transport. Share the paid-call lifecycle currently in `engine.Context`—dispatch journal, budgets and receipts—through a storage-neutral interface rather than copying it into a second executor. |
| Evaluation extension | `BenchmarkAdapter` and `AdapterContext` provide trusted server-owned execution and grading seams. | Add a workload adapter and scoring configuration. Captured reference labels remain separate from inference inputs. Do not disguise application tasks as MMLU or another built-in benchmark. |
| Frozen plans | Existing target/request validation, content identities and reviewed-plan semantics in `contracts.py` and related helpers. | Extend or extract common validators for workload datasets and labels. A new workload plan type must use the same rules for generation settings, credentials and runtime evidence. |
| Persistence and scheduling | Existing benchmark store uses SQLite plus filesystem artifacts; its engine is coupled to that journal and task lifecycle. | Build a Postgres workload store and durable queue. Reuse execution rules through a shared call interface; do not assume the existing Store or Engine is a drop-in Postgres implementation. Existing benchmark history stays readable. |
| Reporting and comparison | Existing cost accounting, latency/usage metrics, planned denominators, paired-comparison validation and provenance. | Reuse compatible metric helpers and validation rules. Add workload slices, reference scoring, blinded preference judging and workload reports. A customer workload never receives a misleading aggregate sr-bench benchmark score. |
| Preview and saved-answer replay | Existing routing preview and conservative offline replay eligibility. | Keep preview as optional routing diagnostics. Start workload evaluation with fresh paired calls. Reuse saved answers later only when the authoritative compatibility checks permit it; never silently substitute them for fresh measured latency. |
| Recovery | Existing idempotent submissions and explicit recovery of undispatched versus known failed work. | Add Postgres leases and recovery UI while preserving the distinction between queue recovery and retrying paid inference. No automatic repeat of an ambiguously dispatched call. |
| Experiment history | Existing baseline/candidate/validation lineage and immutable prior results. | Connect workload iterations to that model, adapting persistence as needed. Dataset equality and configuration provenance—not shared experiment membership—establish comparability. |

**New product capabilities:** application SDK, capture contract/API, trace inbox,
JSONL import preview, dataset curation and labeling, Postgres workload persistence,
workload-specific graders, and the guided workload workspace.

**Implementation constraint:** a Postgres scheduler is justified by this product;
a duplicate HTTP model client, accounting policy, credential registry or competing
recovery policy is not. Before completing the executor, identify the common call
interface and migrate the provisional workload code to it. Preserve benchmark
behavior while introducing that seam; a wholesale benchmark-storage rewrite is
outside this project.

## 5. The data we need to preserve

| Object | Contract and purpose |
| --- | --- |
| Project | Ownership, ingest token hash, capture settings, retention and ingestion health. Tokens are shown on creation/rotation, never recovered from stored plaintext. |
| Captured event | Schema version, stable event/trace/span IDs, timestamp, provider/model identity, supported request parameters, response, usage, duration, completion/error status, optional session and tags. Content capture and redaction policy are explicit. |
| Dataset version | Frozen eligible inputs, source IDs, selection/exclusion counts, references, grouping/split policy and content hash. Changes create a new version. |
| Comparison plan | Dataset identity, baseline/router/judge definitions, router config identity, generation settings, graders, price basis, limits and thresholds. Reference answers never enter subject prompts. |
| Job and call attempt | Durable queue state, lease, dispatch identity, request fingerprint, terminal/uncertain outcome and spend evidence. A queue retry cannot erase a prior call attempt. |
| Report | Paired outcomes, coverage, exclusions, slices, uncertainty, scoring basis, total evaluation spend and full reproducibility links. Missing values remain missing. |

Version the capture envelope and use it for SDK ingestion and JSONL. Reject an
unsupported schema with an actionable error. Deduplicate identical event IDs;
report conflicting content instead of overwriting history. Sensitive content is
redacted before transmission where configured. Keep credentials outside payloads,
and enforce project access, deletion and retention in the service.

## 6. What counts as a good routing result?

### Separate behavior from outcomes

Routing diagnostics explain the chosen model, matched decision, fallback and
available routing overhead. Selecting the same model as the baseline is not a
quality score. Only report routing accuracy when a user supplies meaningful
expected-route labels. Missing router diagnostics must be shown as unavailable.

Outcome evaluation asks whether answers satisfy the user's task and whether
cost, latency and failures meet their requirements:

| Evidence | Method | Interpretation |
| --- | --- | --- |
| Reference/task quality | Versioned exact/structured checks and trusted task-specific scorers; human-reviewed labels where available. | Correctness for the declared task. A textual reference is not automatically a valid exact-match rubric for open-ended answers. |
| Judge-based quality | Blinded paired answers, randomized presentation order and a frozen judge/rubric. Review a calibration sample with humans. | Preference or rubric score, with its own uncertainty. Do not call preference a factual accuracy measurement. Uncalibrated judging remains diagnostic. |
| Cost | Complete subject usage, including router child calls/overhead where available, priced using frozen rates. Show judge, failed-attempt and retry spend separately and in total evaluation spend. | Unknown prices or usage cannot become zero or evidence of savings. Reservations are estimates, not a provider-enforced monetary cap. |
| Latency and reliability | Fresh calls for both paths; matched concurrency, recorded cache conditions, end-to-end p50/p95, TTFT where measured, failures and timeouts. | Historical production responses are context, not a fresh latency baseline. Preserve the full planned denominator and show matched-pair exclusions. |

Users set acceptance thresholds before the run. A possible policy is quality
within a declared non-inferiority margin, useful cost reduction, latency within
budget and no unacceptable regression in designated critical slices. Avoid one
universal “routing score.” Distinguish **meets criteria**, **does not meet
criteria**, and **insufficient evidence**.

Keep development and held-out selections separate, preserve session groups and
report sample size and uncertainty. Configuration hashes do not freeze evolving
router learning state or caches: record those conditions, isolate them where
supported, and disclose uncontrolled differences. Compare another configuration
through a new run; never modify the earlier result or silently expose held-out
failures as a fresh validation set.

## 7. Failure behavior that shapes the design

| Situation | Expected behavior |
| --- | --- |
| Application cannot reach ingestion | Bounded background retries; visible dropped-event counts; application inference continues. |
| Duplicate batch after a lost acknowledgment | Same event IDs produce one stored event; conflicting bytes are rejected. Acknowledgment follows commit. |
| Inputs lack context, are truncated, or use unsupported tools/media | Show eligibility reasons; do not silently rewrite them into an apparently valid comparison. |
| Browser closes or Start response is lost | Work continues in the service. Reconcile the original submission ID before offering another run. |
| Worker restarts | Reclaim undispatched work. Preserve dispatched/uncertain calls; require explicit recovery for eligible new paid attempts. Cancellation stops further dispatch and retains partial evidence. |
| Budget, model or configuration check fails | Stop or block the affected work with an actionable explanation. Preserve failed outcomes and spending; do not return a clean success. |
| Data is deleted or retention expires | Respect active-run references, explain retained evidence, and delete related private payloads consistently when eligible. |

## 8. Five delivery phases

These phases deliver progressively usable user journeys. They replace the prior
backend-first phase sequence. Each includes the necessary UI and service work;
a folder of backend code is not an accepted phase outcome.

### Phase 1 — Connect an application and see its first traces

**User outcome:** start the local stack, create a project, copy the setup snippet,
make an application call and see it arrive.

Reuse service startup, Dashboard access and local runtime wiring. Build the small
SDK, scoped ingestion, initial Postgres setup and Connect/trace-inbox screens.
Include content opt-in, redaction, sampling, delivery status and clear setup
errors. Resolve the shared execution/storage interface here before extending the
provisional executor further.

**Review evidence:** a real SDK call reaches the local UI; provider behavior is
preserved when ingestion is unavailable; metadata/content modes are visible.

### Phase 2 — Turn traces or uploaded logs into a trusted dataset

**User outcome:** curate and save a representative workload that is ready to
compare.

Build import preview, trace inspection/filtering, eligibility explanations,
reference labeling and immutable dataset versions. Reuse content identity and
selection-provenance rules where they apply. Preserve grouping and explicit
development/held-out membership; provide an understandable empty/error flow.

**Review evidence:** SDK traces and JSONL produce the same validated representation;
users can explain every excluded case and reopen the exact saved dataset.

### Phase 3 — Run a complete fixed-model versus router comparison

**User outcome:** configure targets and limits, review a frozen plan, start/cancel
an evaluation and inspect paired outputs with routing, cost and latency evidence.

Reuse target registration, shared call execution, transport and accounting.
Build Postgres jobs and attempts, workload planning, the comparison form and
progress/detail views. Implement idempotent submission and explicit recovery.
Start with diagnostics and reference checks; do not hide incomplete quality
coverage behind a positive headline.

**Review evidence:** one dataset executes through both paths, survives page reload,
retains interrupted attempts, and produces inspectable results without repeating
paid calls merely because a worker or client disconnected.

### Phase 4 — Make the adoption decision and iterate

**User outcome:** understand overall gains, important regressions and confidence,
then compare a revised configuration against the same workload.

Add calibrated pairwise judging, human review of selected answers, critical-slice
analysis, acceptance criteria, workload report/export and iteration comparison.
Reuse applicable comparison validation, metrics and lineage. Clearly separate
measured results, diagnostics and unsupported claims.

**Review evidence:** a known quality regression is visible even when routing is
cheaper; missing evidence yields an inconclusive result; prior runs remain intact.

### Phase 5 — Finish the local product and developer experience

**User outcome:** a new developer can follow one short quickstart from installation
to a useful report without assembling database commands or internal API calls.

Finish lifecycle/migration/upgrade handling, retention/deletion, token rotation,
packaging, examples and actionable troubleshooting. Polish accessibility,
loading/error/empty states and large-list pagination. Complete focused end-to-end
verification and the repository's required affected checks. Document measured
limits rather than promising an untested scale.

**Review evidence:** a clean local setup completes Connect → Dataset → Compare →
Report → Iterate, and stop/start preserves its evidence. Verify a real router/model
path separately from a controlled mock-provider demonstration.

## 9. Initial scope and review decisions

Initial delivery is local/self-hosted, one workspace with project isolation,
Python SDK, text Chat Completions, JSONL, and bounded workload comparisons.
The service owns the model calls; workers do not execute uploaded Python code or
external tool side effects. TypeScript, OTLP ingestion, multimodal/agent execution,
managed multi-tenant hosting and high-volume analytics follow later.

The first review should settle these proposed choices:

1. **Product home:** a workload workspace within Dashboard Evaluation, using the
   existing sr-bench service rather than a disconnected portal.
2. **Storage boundary:** Postgres for the new workload domain; existing benchmark
   journals remain intact, with shared execution/accounting logic across both.
3. **Adoption comparison:** fresh fixed-model and routed calls on the same frozen
   inputs; saved-answer replay is an explicitly qualified later optimization.
4. **Quality policy:** workload-specific evidence and user-defined criteria;
   diagnostics alone never qualify routing as better.
5. **Delivery scope:** the five user-visible phases above, with local onboarding
   included from the first phase and product polish completed in the fifth.

## 10. Existing local work and next action

The SDK, capture and dataset workflows, and paired comparisons are available
in the Dashboard's local preview, including aggregate reports and config
comparison. The preview uses host Postgres.

**Phase 1 evidence.** The local browser preview creates a project, provisions its
ingest credential and shows both metadata-only and replayable calls from the
installed SDK. Both traces survived an sr-bench restart. A separate offline
ingestion check preserved the provider response and reported the dropped event.
The preview uses host Postgres. The managed container path is
implemented but has not been exercised because Docker is unavailable.

**Phase 2 evidence.** The browser saved a dataset with one SDK trace and one
JSONL record, excluded a duplicate, malformed line and incomplete call, then
reopened both cases and the expected answer after a reload. An authenticated
service check confirmed that changing upload content invalidates the preview and
that calls from the same session stay together in the saved split. JSONL
uploads accept the SDK event envelope, with limits of 500 records and 1 MiB.
Selected uploads are stored in the dataset snapshot. Only SDK captures appear
in the trace inbox.

**Phase 3 evidence.** The browser reviewed a saved dataset and started a
fixed-model versus router run against two loopback simulator targets. Both
answers, selected backend, decision, latency and cost remained available after
reload. A second local run used the dataset's saved reference to grade both
answers. Local checks also confirmed idempotent submission and cancellation.
The benchmark journal and the workload Postgres ledger share the inference
transport and bounded call reservation. Workload lease recovery may reclaim
undispatched work without repeating a recorded dispatch. The simulator's
answers, routes, and prices demonstrate the interface and do not measure a
real router or model.

**Phase 4 evidence.** Two simulator configs ran on the same 24 holdout cases.
The cheaper revised config regressed on the tagged arithmetic slice. The
Dashboard reopened the exact paired answers, exported the report, reused the
run settings and compared both config hashes and paired scores. A blinded
review saved one human preference and showed agreement while keeping the judge
result inconclusive. The local judge agreement gate requires 20 distinct
case groups and at least 80% agreement. Before using this workflow for actual
adoption, use representative workloads and real registered targets.

**Phase 5 evidence.** The [local quickstart](../../../../dev/workload-quickstart/README.md)
started from a fresh state directory, installed the SDK, built the Dashboard
and initialized private Postgres. A browser walkthrough created a project,
ran the SDK sample, saved three labeled traces, exported a report and
compared both simulator configs. Both reports reopened after a full restart.
Token rotation invalidated the old token. A disposable project's expired inbox
trace was pruned while its dataset and report remained available, then deleting
that project removed its evidence. Large trace, case and paired-result lists
use paginated queries.

**Managed runtime evidence.** An isolated Colima stack started through
`vllm-sr serve` with a v0.3-compatible router image, a Dashboard built from
this checkout, and managed sr-bench and Postgres. The SDK captured three live
Ollama completions. The Dashboard saved a labeled dataset and completed a
direct-vs-routed comparison against the same local Qwen3 8B model. Both arms
matched all three expected answers. The routed arm recorded the arithmetic
and default decisions. The exported report reopened after a browser reload.
The cohort was exploratory and unpriced, so the report did not establish
adoption criteria or cost savings.

## Source map used for the reuse assessment

Paths are relative to the repository root:

- `src/vllm-sr/cli/sr_bench/service.py`, `engine.py`, `adapters.py`, `contracts.py`:
  service ownership, execution context, adapter seam and plan validation.
- `src/vllm-sr/cli/sr_bench/transport.py`, `accounting.py`, `report.py`:
  call transport, routing/usage evidence, accounting and comparison metrics.
- `src/vllm-sr/cli/sr_bench/store.py`, `experiments.py`, `recovery.py`, `offline.py`:
  current persistence, lineage, explicit recovery and saved-answer replay.
- `src/vllm-sr/cli/sr_bench_runtime.py` and
  `dashboard/backend/handlers/sr_bench.go`: local lifecycle and authenticated proxy.
- `website/docs/benchmarking/sr-bench/`: documented target, planning, iteration,
  reporting and recovery behavior.
- `website/docs/benchmarking/custom-evaluations.md`: model evaluation records are
  configuration evidence, separate from the execution ledger.
