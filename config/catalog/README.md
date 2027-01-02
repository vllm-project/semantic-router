# Built-in model catalog

This directory is the repository source of truth for built-in protocols,
providers and their native model mappings, model cards, reasoning behavior,
benchmark definitions, evaluation records, and composite indices.

The source manifest is `manifest.yaml`. Resource files live under `resources/`;
physical models are grouped into one focused file per creator under
`resources/models/single/`, and their measurements use the matching creator
file under `resources/evaluations/single/`. Router recipes and their logical
entrypoints live separately under `resources/models/virtual/`, with recipe-run
measurements under `resources/evaluations/virtual/`. Secrets, operator
endpoints, and request-facing aliases do not belong here.

Run:

```bash
make model-catalog-generate
make model-catalog-check
```

Generation validates the resource graph and rewrites one built-in distribution
snapshot, the Router embed, and one public JSON snapshot shared by the website
and Dashboard. The CLI reads the distribution snapshot directly in a source
checkout. Python source builds automatically stage an ignored byte-for-byte
package copy; `make model-catalog-package-stage` exposes that step for release
validation. Do not edit generated projections or the staging tree by hand.
Ordinary user YAML never includes the catalog release, digest, or default index
identity; those are embedded build metadata.

## Resource ownership

- `protocols.yaml`: supported operations and their wire paths, including the
  default protocol base path used when an endpoint does not supply an API root.
  A configured `base_url` path replaces this default base path; the operation
  suffix is then appended exactly once.
- `providers/`: one file per stable Provider ID, including the runtime serving
  contract: protocol compatibility, auth defaults, provider-native model IDs,
  per-provider restrictions/pricing, non-secret request-header defaults,
  reasoning transport, support tier, conformance, and presentation metadata.
  The optional repository-owned `presentation.featured` flag curates the
  default Dashboard picker without removing any provider from search or the
  runtime registry. Each provider owns its `models[]` mappings;
  every mapping explicitly classifies the creator-to-serving-channel
  relationship as `first_party`, `managed_cloud`, `gateway`, or `self_hosted`.
  An optional `price_list[]` gives the list price of a provider-native model
  ID that has no Model Card: `id`, `pricing` and a `verification.source`. An
  entry only prices a custom model whose backend calls that ID on that
  provider's own host; it is never a model, so it needs no card or
  evaluations and is not listed or selectable. Credential-bearing headers are forbidden here.
  A provider's `capabilities` declares what its API takes beyond its protocol:
  `additional_tools` for an `additional_tools` item anywhere in a Responses input,
  for models whose card lists it too,
  `cache_directives` for Anthropic's `cache_control` markers in a Chat
  Completions request, `deferred_tools` for `defer_loading` and `tool_reference`
  in a Messages request, `mid_conversation_changes` for those and for tool changes
  and `clear_at`, which need beta headers, `mid_conversation_effort` for a change
  of the effort in the conversation, for models whose card lists it too,
  `thinking_block_binding` for
  `thinking.block_binding` in a Messages request, and `thought_signatures` for
  the signature Gemini puts in a tool call's `extra_content` and needs back.
  Other providers receive none of them.
  A provider's `unsupported_capabilities` declares request fields or roles its
  API cannot accept; models using it inherit those defaults, which their own
  `unsupported_capabilities` list can extend.
  A provider's `reasoning_history` says what its Chat Completions API does with
  the `reasoning_content` of earlier replies when it does not just take it:
  `refused` or `required`. A model's own `reasoning_history` replaces it.
  A provider's `system_messages` says what its Chat Completions and Responses
  APIs do with a system message that is not the first message: `anywhere` follows
  it where it stands, `first` reads one system message alone. A model's own
  `system_messages` replaces it.
- `models/single/`: intrinsic facts for physical models, grouped by creator.
- `models/virtual/`: recipe-backed logical model identities and role contracts.
- `reasoning-families.yaml`: reusable request projections for reasoning knobs.
- `benchmarks.yaml`: versioned benchmark and metric definitions, including
  optional semantic tags and a raw-to-percentage display normalization.
- `evaluations/single/`: exact benchmark measurements for physical models,
  grouped by creator.
- `evaluations/virtual/`: recipe-run measurements for virtual models.
- `indices.yaml`: auditable normalization, weights, and missing-data policy.

A provider's `conformance.status` says how far its wire contract has been
verified. The optional `conformance.checks[]` records each client compatibility
check run, or not run, against it, one row per check, so two Router builds can
be compared row by row. Every row carries every field below; generation rejects
a row that leaves one out.

| Field | Meaning |
| --- | --- |
| `router` | The Router build: the 40-hex source commit that Router images and wheels record, or a `sha256:` image, wheel or source-tree digest. |
| `client.package`, `client.version` | The client package as `npm/<name>`, `npm/@<scope>/<name>` or `pypi/<name>`, named as its registry names it (PyPI names in normalized form), such as `pypi/openai` or `npm/@openai/codex`, and one exact version, written as its registry records it: npm's semver form without build metadata, such as `7.82.1` or `1.0.0-rc.1`, or the PEP 440 normal form, such as `3.76.1`, `1!2.0` or `1.0.0rc1`. So `7` and `7.82`, which npm reads as ranges, are not npm versions, and `01.2`, which PEP 440 writes as `1.2`, is not a PyPI version. |
| `backend` | The backend the check reached or replayed, with its version when it has one, such as `ollama 0.40.17`. |
| `operation` | One of the provider's `supported_operations`. |
| `stream` | Whether the client streamed the response. |
| `obtained` | `replayed` from a protocol codec fixture, `observed_live` against a running backend, or `not_run`. |
| `fixture` | Replayed rows only: the fixture's path under `src/semantic-router/pkg/protocolcodec/testdata/`, with `#<case>` for one named case of a golden file. Image builds compile the catalog without that testdata, so generation checks only the form, and `TestCatalogReplayedChecksNameCodecFixtures` in that package checks that the file and case exist. |

A check that was skipped, such as a live check without a credential, is
`not_run` and names no fixture; it never counts as passed. A `not_run` row is
the only row for its check, so once the check is replayed or observed live,
that row replaces the `not_run` one rather than joining it. A check replayed
from several fixtures has one row per fixture, and a check both replayed and
observed live has a row for each.

Missing evaluation evidence stays missing. Never insert a guessed zero or a
parameter-size proxy. Two available records for the same model, effort,
versioned benchmark profile, and metric are rejected instead of choosing a
hidden winner; revise the evaluation identity or resolve the conflicting
evidence explicitly.

Evaluation records always preserve the benchmark's raw published measurement.
The Hub renders every built-in benchmark on a percentage scale: proportion and
fraction metrics map directly, while other units declare an explicit metric
`normalization`. For example, GDPval-AA v2 and Briefcase keep their raw Elo but
display `clamp((elo - 500) / 2000, 0, 1) * 100`. This presentation mapping is
separate from index aggregation and never rewrites evidence.

Benchmark `tags` are catalog-owned presentation facets. The curated `core` tag
contains MMLU-Pro, GPQA Diamond, HLE 1.0 text-only, LiveCodeBench, SciCode,
and Terminal-Bench 2.1. Hub surfaces place Core first among semantic filters
while keeping All as the unfiltered default. SWE-bench Verified and other
useful measurements remain additional, individually visible evidence.

Every available repository record carries a calendar anchor. Use
`measured_at` when the evaluation run date is known; otherwise use
`observed_at` for the date the published value was reviewed. The latter is not
silently presented as a run date, and neither field belongs in the minimal
user-authored evidence surface unless the operator actually knows the run date.

The audit derives exactly six default-index slots for every Model Card and
every selectable reasoning effort: MMLU-Pro, GPQA Diamond, HLE 1.0 text-only
without tools, LiveCodeBench, SciCode, and Terminal-Bench 2.1. A slot links only
to an exact model/effort measurement and one of the component's ordered
compatible profiles. Available, partial, and missing index rows are serialized
in the public snapshot so the Hub can distinguish a ranking result from an
evidence gap. The runtime projection contains only available routing priors. A
vendor-published score with an unspecified effort stays on a separate
`unspecified` row and is never copied into `low`, `medium`, `high`, or another
selectable effort.

Evaluation admission and selectable-effort completeness are separate facts.
Every physical card must have at least five distinct benchmarks in one exact
model/effort/provenance evidence bucket. A reasoning family may expose
additional real runtime levels whose effort-specific measurements have not been
published; those
levels retain derived evidence gaps. The catalog audit reports selectable
levels as complete, partial, or unmeasured and can enforce them with a stricter
opt-in gate, but neither generation nor the Hub copies a score across levels.
For a card without `reasoning_family`, labels such as `enabled`, `disabled`,
`default`, and `unspecified` describe the published run condition only; they do
not create a user-configurable selector.

Runtime selectors consume the same exact-effort boundary. They never copy
index evidence between efforts or multiply an index score by coverage; coverage
may only break a tie between otherwise equal available scores.

A physical Model Card represents one canonical upstream model identity. Date
snapshots, cloud aliases, quantizations, and serving-engine packaging do not
become duplicate cards: provider-specific names belong in that provider's
`models[]`, while runtime or quantization details belong in an evaluation
subject. A distinct checkpoint only becomes a new card when the publisher
treats it as a separately selectable model with materially different behavior.

Every active physical Model Card must be reachable through at least one
provider-owned mapping. A card may therefore appear under several providers
without duplicating its intrinsic identity. Virtual recipes are materialized
from packaged assets and keep their own evaluation directory.

The built-in physical inventory is curated at the creator-company level, and
virtual cards are stored separately. The generated
`website/static/model-catalog/catalog.json` is the source for current card and
provider counts. For each creator, prefer roughly the
latest three generations or representative product lines over accumulating a
shallow long tail of lesser-known creators. This policy is about Model Cards,
not serving endpoints: the `ProviderDefinition` resources remain broad so
Add Model and handwritten custom models can use a known runtime contract even
when that provider has no curated built-in model mapping. `ModelCard.publisher`
is the creator; a `ProviderDefinition` is the runtime API contract for the
cloud, gateway, or runtime serving it; and a binding's `relationship` states
how that serving channel relates to the creator. This prevents a gateway from
being mistaken for the model publisher without overloading provider category
or support tier.
The repository-only `manifest.yaml.inventory.physical` policy records the
creator allowlist, reviewed current representative model IDs, and minimum
depth. Generation rejects unlisted physical creators, missing or stale
representatives, or a creator that falls below that depth. The policy
is not emitted into runtime snapshots or exposed in user configuration; whether
a candidate is mainstream and which recent lines are representative remains a
review decision rather than a mechanical release-date ranking.
A creator may carry a reviewed `min_representatives` below the default when it
has fewer current, separately selectable product lines and the alternative
would be reviving a retired or deprecated product, or when it has only ever
published one separately selectable line. Thinking Machines Lab holds
a two-representative exception. Writer holds a one-representative exception:
its first-party catalog, reviewed on 2026-09-20, lists Palmyra X6 as the only
line not on a deprecation path, since Palmyra X5 and Palmyra X4 are both
scheduled for deprecation on 2026-12-14 with migration to X6. The Palmyra X5
card stays in the catalog with `lifecycle: deprecated` so its mapping and
evidence remain visible until Writer removes the model, but it is not a
representative. Meituan / LongCat holds a two-representative exception,
reviewed on 2026-11-25. LongCat-2.5 and LongCat-2.0 meet the evidence rules and
have a serving path that the provider or the runtime documents: the LongCat API
and the SGLang cookbook. LongCat-Flash-Lite-Sparse meets the evidence rules
too, but the SGLang change its model card cites was closed unmerged and its
serving path is unverified; it becomes the third representative once that path
is verified. LongCat-Next is not a candidate: it is an any-to-any model that
also generates images and speech, and its results are a chart without
settings. The other LongCat-Flash models were retired from Meituan's API as
legacy on 2026-05-29.
Reflection holds a one-representative exception: its Hugging Face inventory,
reviewed on 2026-11-22, has one separately selectable model, Beam 1.0. Its FP8
and NVFP4 repositories are numerics of the same model and its DFlash2
repository is a speculative-decoding draft, so none of them is a card. Revisit
the exception when Reflection ships a second model line.

## User configuration boundary

Catalog adoption is additive within the existing v0.3 hierarchy:

- `providers.models[].catalog` optionally selects a canonical built-in Model
  Card, while `providers.models[].name` remains the request-facing alias.
- `backend_refs[].provider` selects the stable runtime Provider ID. The
  provider's `models[]` mapping connects the canonical card to a native model
  ID when that provider has a built-in mapping.
- `api_format` only selects a wire format. It does not infer a Provider from
  whichever compatible registry entry happens to exist. A physical model used
  by a Router-owned listener therefore has an explicit `backend_refs` entry;
  external-gateway metadata and built-in virtual models may remain backendless.
  Because `vllm-sr serve` owns its local Envoy transport, that command requires
  physical backends even when it supplies the legacy default listener for an
  empty listener list.
- A catalog-backed model materializes its card and reasoning family
  automatically. An intentional `providers.models` override uses the
  canonical `catalog` value as its `name`.
- A custom vLLM, SGLang, private, or newly released model omits `catalog`. It
  can remain a minimal binding or supply a handwritten Model Card, custom
  reasoning behavior, and top-level `evaluation.records[]` linked by its card
  identity.

Catalog release versions, digests, internal index identities, generated
defaults, and binding relationship classifications never belong in normal
user YAML. Users select a Provider ID but do not declare or override the
repository-owned relationship.

The `reasoning` capability and `reasoning_family` serve different purposes. A
card can truthfully advertise reasoning even when vLLM Semantic Router has not
yet verified a configurable reasoning projection for that family. Only attach a
built-in reasoning family when its user-facing levels and wire transport are
implemented and tested; otherwise the model remains usable without inventing a
toggle.

Most reasoning families have one control axis. A family may additionally set
`activation_parameter` when a model has an independent on/off switch as well as
an effort ladder. For example, Qwen3.8 uses `enable_thinking` for activation and
`reasoning_effort` for `low`, `medium`, or `xhigh`; `none` is not fabricated as
an effort level. Provider bindings still own whether those controls travel as
chat-template kwargs, top-level fields, or a provider-native object.
Some templates expose effort as mutually exclusive boolean flags instead of a
string. `effort_flags` maps each named level to its real template parameter;
one remaining active level may be represented by omitting every effort flag.
This is catalog or custom-model schema, never a new decision field.

Virtual-model `recommended_pool` entries are suggestions, not foreign keys.
They may name catalog-backed models or operator-defined models that only exist
in a deployment configuration. The list may be omitted or empty. Its length does
not change a role's required assignment or `minimum_candidates`: operators must
still provide enough eligible backends. For private routing, the operator owns
the deployment boundary; a recommendation does not establish where a model runs
or how that deployment handles data. Declared capabilities, context and output
limits, and quality evidence must match the assigned deployment and policy.

The MoM 2.0 policy's reference pools use DeepSeek V4 Flash and Pro at `max`
reasoning effort and GLM-5.1 with reasoning enabled. Configure the assigned
backend's reasoning mode to match the catalog evidence; other effort levels may
not have the required index. These examples do not establish image capability or
measured deployment latency and pricing. Vault leaves recommendations empty so
operators explicitly assign deployments that meet their privacy requirements.

Model Hub is a catalog, not an overall model ranking. The generated product
views may compare only one selected benchmark version, profile, and metric.
Every bar is one exact model-and-reasoning-effort record and labels that effort
explicitly; missing records are omitted rather than treated as zero. Internal
index resources remain available to routing code, but they do not create a
public composite leaderboard. Benchmark comparisons render every record matching
the selected version, profile, metric, and current model filters in one chart;
pagination remains a directory concern and never splits a comparison set. A
comparison tuple enters the Hub picker only after ten distinct models have
available results. Repeated reasoning-effort records do not count as additional
models. Lower-coverage evidence remains in the source catalog for audit and
routing, but is omitted from every public Model Hub view.

See the [Day-0 support guide](../../website/docs/community/model-provider-day-0-support.md)
for the end-to-end contribution workflow.
