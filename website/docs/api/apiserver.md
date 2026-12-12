# Router management API

The router management API provides configuration, routing previews, plugin
inspection, model diagnostics, storage, and observability. It listens on port `8080`
by default and the local stack binds it to `127.0.0.1`.

For model traffic, use the configured inference listener described in
[Router API](./router).

## Start with the live schema

The running router generates its endpoint discovery and OpenAPI document from
the routes it has registered. Use these pages for registered methods, path and
query parameters, request-body fields, access policy, and response media:

| Path | Purpose |
| --- | --- |
| `GET /api/v1` | Endpoint discovery with permission and sensitivity metadata |
| `GET /openapi.json` | Complete OpenAPI 3.0 document |
| `GET /openapi.json?path=...&method=...` | One valid path or operation document |
| `GET /docs` | Interactive Swagger UI |

This page groups the API by user task. The live OpenAPI document is the
field-level source of truth for the version you are running.

```bash
curl -sS http://localhost:8080/health
curl -sS http://localhost:8080/openapi.json
curl -sS 'http://localhost:8080/openapi.json?path=/api/v1/config&method=PATCH'
```

Agents should call these Router endpoints directly; the Dashboard is not part
of the discovery path. The Website also renders the generated contract in the
[searchable OpenAPI reference](./openapi).

## Resource boundaries

| Capability | Responsibility |
| --- | --- |
| `config` | Canonical configuration, recipes, validation, planning, and activation |
| `routing` | Evaluate a request through the configured routing pipeline |
| `plugins` | Discover plugin types, inspect recipe/decision bindings, and preview or probe behavior |
| `inventory` | Inspect configured and prepared runtime resources |
| `diagnostics` | Invoke a specific prepared model or a routing classifier |
| `storage` | Manage stored data, response-cache partitions, and context-recovery scopes |
| `observability` | Read metrics, replays, and management audit; submit outcome evidence |
| `system` | Health, startup, readiness, and API discovery |

Plugin configuration belongs to its recipe decision in the canonical document.
Use `/api/v1/config/recipes/{name}` with `If-Match` to change it. There is no second
plugin configuration database or independent plugin enable/disable state.
`/config/router` is not registered; the canonical configuration API is
`/api/v1/config`.

## Access and authentication

The local CLI keeps the management port on loopback. For a remote router,
prefer a private network or an SSH tunnel instead of publishing the port:

```bash
ssh -N -L 8080:127.0.0.1:8080 router-host
```

Management authentication is disabled unless configured. To require bearer
tokens, set `global.services.management_api.auth.mode: bearer` and define roles
and token sources in the management API configuration. Then send:

```http
Authorization: Bearer <token>
```

`GET /health` remains public. When bearer authentication is enabled, other
routes enforce their assigned permission. On the management port,
`GET /v1/models` requires `config.read` and returns a catalog with
`Cache-Control: no-store`. Configuration and replay responses can redact
sensitive fields according to the principal's detail permission.

## Health and discovery

| Method | Path | Use |
| --- | --- | --- |
| `GET` | `/health` | Process liveness |
| `GET` | `/ready` | Whether startup has completed |
| `GET` | `/startup-status` | Startup and model-download progress |
| `GET` | `/api/v1/status` | Versioned replica-local startup and configuration observations |
| `GET` | `/api/v1` | Registered endpoint discovery |
| `GET` | `/openapi.json` | Generated OpenAPI schema, optionally narrowed by exact `path` and `method` |
| `GET` | `/docs` | Swagger UI |

Use `/health` for liveness and `/ready` for readiness. During model download or
runtime preparation, a process can be healthy while `/ready` still returns
`503`.

Startup completes once every model deployment the Router manages for its
configuration is ready, decision models included. While the Router waits for
them, `/ready` and `/startup-status` report `phase: loading_model_deployments`,
`pending_models` names the deployments that are not ready, and `ready_models`
and `total_models` count them. `/startup-status` also lists them in
`model_deployments`, each with its `name`, `artifact`, `process`, `state`,
`ready` and, after a failure, `reason`, and keeps the list once startup is
complete. A model that fails to load ends startup with `phase: error`. A
configuration reload does not turn `/ready` back to `503`: the previous
configuration serves until the new one's models are ready. The standalone
listeners and the ext_proc gRPC port open only once those models are ready, so
the listener's `/ready` and the gRPC health service never report ready before
the management `/ready` does. With `config_source: kubernetes`, both also wait
until the first configuration from Kubernetes is active. Both report not ready
once shutdown begins, while in-flight requests drain.

For a Router with a runtime registry, `/ready` and `/startup-status` report that
replica's observed startup state. Another replica's shared file or Redis record
cannot change these responses. Until the local replica reports startup progress,
both endpoints return `503`.

### Replica-local status

`GET /api/v1/status` requires `ready.read`. It returns `schema_version: "v1"`,
an opaque `instance_id`, an observation timestamp, and conditions with `True`,
`False`, or `Unknown` status. The instance identity changes when the Router
registry is recreated.

The response reads in-process startup observations and the active configuration
registry. It does not treat a shared Redis value as this replica's state.
Configuration hashes identify the active snapshot and the most recent candidate
observed by the activation coordinator. They do not claim to describe an
unobserved external desired configuration.

| Condition | Meaning |
| --- | --- |
| `Live` | The process answered the request |
| `StartupComplete` | The local startup writer reported completion or failure |
| `ActiveConfigAvailable` | The registry has a classification runtime that can still be acquired |
| `ConfigConverged` | The active and latest observed configuration hashes match |
| `Ready` | Known startup/runtime failures are false; required dependency and quorum readiness is otherwise unknown |

The stable reason codes are `ProcessRunning`, `StartupUnobserved`,
`StartupIncomplete`, `StartupFailed`, `StartupComplete`, `NoActiveConfig`,
`ActiveConfigAvailable`, `ConfigIdentityUnobserved`, `ConfigHashesMatch`,
`ConfigActivationPending`, `ConfigActivationFailed`,
`ConfigActivationSuperseded`, and `RequiredDependenciesUnobserved`.
Activation stages are diagnostic metadata, not additional readiness conditions.

A failed reload reports `ConfigActivationFailed` without discarding the
last-known-good active hash. Successful publication changes the active hash and
reports `ConfigHashesMatch`. Raw startup messages, credentials, and activation
failure details are excluded.

This first contract does not evaluate every required dependency, recipe
capability, or quorum. `RequiredDependenciesUnobserved` must not be treated as
ready. HTTP `200` means the status document was retrieved, not that traffic can
be served. The existing `/health`, `/ready`, and `/startup-status` contracts are
unchanged; this endpoint does not replace their deployment probes. Fleet
aggregation and probe wiring remain separate work.

### Redis startup persistence

With `global.services.startup_status.store_backend: redis`, the Router publishes
`vllm-sr:startup-status:<instance_id>` using the same opaque process identity as
`/api/v1/status`. `/startup-status` includes that identity too. A restart creates
a new identity, so an old process cannot overwrite its replacement's record.

Records expire after 30 seconds; the publisher refreshes the last observation
every 10 seconds. Heartbeats preserve `updated_at`, which identifies the last
startup observation, not the last Redis refresh. They establish process presence,
not dependency health or request readiness. Shutdown stops the heartbeat, and
crashed or stopped processes disappear within the remaining TTL.

Redis may be unavailable at startup or lose connectivity later. The publisher
retains only its latest observation and retries on the next heartbeat. Local
`/ready` and `/startup-status` continue using in-process state during an outage.
External readers must treat a missing, expired, or unreadable record as unknown.

Consumers of Redis must select an explicit instance ID and require a positive
TTL. The Go `startupstatus.LoadFromRedis(client, instanceID)` helper checks both
the expiry and the payload identity. The former unscoped key
`vllm-sr:startup-status` is no longer written or read; it may remain from an older
version and must not be used as a fallback. Existing single-instance Router and
Dashboard HTTP status clients continue using the same endpoints.

An API server embedded without a runtime registry cannot infer which Redis
record belongs to it. With Redis configured, that legacy path now returns
unknown (`503`) instead of substituting shared Redis or file state. Embedders
must supply a runtime registry. File-only startup status behavior is unchanged.
This slice does not enumerate replicas, compute fleet readiness, or change
deployment probes.

## Inspect signals without an inference call

The classification endpoints are useful when tuning signals or diagnosing why
a decision did not match. They do not call a generation backend.

```bash
curl -sS http://localhost:8080/api/v1/diagnostics/classify/intent \
  -H 'Content-Type: application/json' \
  -d '{"text":"Write a Python function that merges two sorted lists."}'
```

| Method | Path | Use |
| --- | --- | --- |
| `POST` | `/api/v1/diagnostics/classify/intent` | Evaluate intent/domain routing |
| `POST` | `/api/v1/diagnostics/classify/pii` | Detect configured PII types |
| `POST` | `/api/v1/diagnostics/classify/security` | Evaluate jailbreak and security classification |
| `POST` | `/api/v1/diagnostics/classify/fact-check` | Decide whether text needs fact checking |
| `POST` | `/api/v1/diagnostics/classify/user-feedback` | Classify user feedback |
| `POST` | `/api/v1/diagnostics/classify/combined` | Run intent, PII, and security classification |
| `POST` | `/api/v1/diagnostics/classify/batch` | Run a selected classifier over a batch |
| `POST` | `/api/v1/routing/preview` | Evaluate all configured signals |

Names, scores, and matched rules depend on the active recipe. Use the live
schema for each endpoint's supported input forms.

When the matched decision uses `fast_response`, Preview reports
`selection_status: not_required` and `selection_method: fast_response`, with no
`selected_model`. This immediate response needs no model assignment or candidate
capability/context admission. The client-facing response model identifier does
not imply that a generation backend was selected or called.

When no decision matches, Preview reports the model the live router uses for an
unmatched request: `selected_model` is `providers.defaults.model`, with
`selection_status: fallback` and `selection_method: default`. A configuration
with no routing decisions is the exception: the live router answers no route
for it, so Preview leaves `selected_model` empty.

Guard and PII report `input_limit` in `signal_errors` when input exceeds their
configured inference budget. Check the effective model and deployment limits
before retrying. Other inference failures retain their bounded signal error
codes; the configured unknown-signal policy determines the route outcome.

Standalone classification diagnostics return `400 INVALID_INPUT` when
inference reports that a model's input budget was exceeded. The error retains
the model's limit details; other inference failures remain server errors.
Embeddings serve recall only, so the Router has no endpoint that returns them;
`POST /api/v1/diagnostics/models/embeddings` inspects a prepared embedding
binding.

### Typed intent and batch inputs

`/api/v1/diagnostics/classify/intent` accepts an `input` in place of legacy
`text` or `messages`. The variants are exact and cannot be combined:

```json
{"input":{"type":"text","text":"Explain this diagram."}}
```

```json
{"input":{"type":"image","image_url":"data:image/png;base64,<base64-image>"}}
```

Images must be inline base64 data URIs with an allowed PNG, JPEG, GIF, or WebP
MIME type. External URLs, filesystem paths, audio, unknown input fields, and mixed
payload fields are rejected. Payload base64 is validated before inference;
the runtime can report image decoding failures as signal errors. The Router
never fetches an image URL on this path. Image intent requires a routed
request-stage System One rule that reads images. Every such rule must use a
prepared local model-runtime deployment whose model card supports images.
Unsupported combinations return
`400 UNSUPPORTED_INPUT` before inference. Existing successful `text` and
`messages` requests are unchanged.

`/api/v1/diagnostics/classify/batch` accepts either legacy `texts` or typed
`inputs`, never both, including when a supplied field is empty or null:

```json
{
  "task_type": "intent",
  "inputs": [
    {"type": "text", "text": "Explain this diagram."},
    {"type": "image", "image_url": "data:image/png;base64,<base64-image>"}
  ]
}
```

Typed `intent` items reuse single-input signal evaluation, including matched
image signals. Typed `pii`, `security`, and `all` use the existing unified text
classifier and reject image items with `UNSUPPORTED_INPUT`; they never send
images to text-only heads. `task_type` defaults to `intent`. As with legacy
batches, `all` runs all three text tasks and returns intent fields plus nested
`pii` and `security` objects. Their confidence is `null` when scores are
unavailable.
Legacy `texts` retain the existing successful response shape and text-head
semantics; typed intent can therefore differ from legacy batch intent when the
recipe uses signal-driven decisions.

After request validation and runtime setup succeed, a typed batch returns `200`
and exactly one result in each input position.
Typed results carry their zero-based `index`. An `error` object
with `code` and `message` marks an unsuccessful item; its empty category and
zero confidence are not a classification. Invalid, unsupported, failed,
canceled, and expired items do not discard successful siblings. Error codes
are `INVALID_INPUT`, `UNSUPPORTED_INPUT`, `CLASSIFICATION_ERROR`,
`CLASSIFIER_UNAVAILABLE`, `CANCELED`, and `DEADLINE_EXCEEDED`. Statistics exclude
unsuccessful items. Unscored intent successes carry `confidence_available: false`;
their numeric zero confidence is not a measured score. Typed confidence averages
and low-confidence counts exclude these unscored results; category counts retain
them. Runtime errors do not echo input payloads.

Runtime setup failures remain whole-request errors. Legacy `texts` batches also
report classifier failures as whole-request errors.

Malformed JSON, ambiguous/missing input envelopes, empty arrays, invalid task
names, unknown recipes, and oversized batches are whole-request errors. Both
input forms use the generation's configured `max_batch_size`; typed batches
have a limit of 100 when that setting is absent or nonpositive. The existing
10 MiB HTTP request-body limit also applies. All capability checks and item execution
retain the same runtime generation across configuration replacement.

Typed similarity inputs and image support in classifier heads are separate
work; this contract does not change similarity, embedding dimensions, or
routing policies.

## Diagnose a prepared model binding

`GET /api/v1/diagnostics/models?recipe=<name>` lists the bindings actually
prepared for that recipe. Select a returned `name` and its `contract`; the
Router does not infer a model from a family name or silently load a fallback.
Both `recipe` and `binding` are required for the typed invocation endpoints.

| Operation under `/api/v1/diagnostics/models` | Prepared task | Vela use |
| --- | --- | --- |
| `POST /labels` | Label distribution, including configured window scanning | Domain, Guard, FactCheck, Feedback, Modality |
| `POST /label-scores` | Independent label scores and configured operating point | Safety, Hazard |
| `POST /tokens` | Token spans with original UTF-8 byte offsets | PII |
| `POST /embeddings` | The binding's configured embedding representation | Embedding |
| `POST /rerank` | Query/document relevance scores in input order | Reranker |

For example, take a label-distribution binding name from discovery:

```bash
curl -sS 'http://localhost:8080/api/v1/diagnostics/models?recipe=default'
curl -sS http://localhost:8080/api/v1/diagnostics/models/labels \
  -H 'Content-Type: application/json' \
  -d '{"recipe":"default","binding":"<prepared-binding-name>","text":"Explain this Python error."}'
```

Every invocation returns the actual binding identity, artifact revision,
provider, device, precision, and task limits alongside the result. Calls retain
the owning runtime generation until inference finishes, including during reload.
An unprepared or foreign-recipe binding fails explicitly. Windowed Guard and
PII keep their prepared scan geometry; Hazard keeps its operating-point
thresholds and policy digest. The shared Vela Encoder is an artifact used by
task bindings, so it does not need a separate inference endpoint.

The convenience classification, embedding, and similarity endpoints also
accept an optional `recipe`. Omitting it retains their default-recipe behavior;
a supplied recipe is resolved explicitly. The typed model endpoints are the
preferred way to verify exactly which loaded model produced a result. Rerank
batches obey `global.services.api.batch_classification.max_batch_size` (100 pairs when
unset). Typed calls share their prepared resource's admission gate and have a
two-minute request deadline; a model call retains its lease until the model
runtime answers, even after cancellation. Actual coverage follows active configuration: discovering a task does not load it.

## Inspect models and metrics

| Method | Path | Use |
| --- | --- | --- |
| `GET` | `/api/v1/inventory/models` | Loaded model inventory |
| `GET` | `/api/v1/inventory/classifier` | Classifier configuration and status |
| `GET` | `/api/v1/inventory/embedding-models` | Loaded embedding models |
| `GET` | `/v1/models` | OpenAI-compatible model list |
| `GET` | `/api/v1/observability/classification-metrics` | Classification counters and timing |

Secrets in classifier information are redacted unless the caller has
`secret_view`.

The model inventory reports successfully prepared task bindings in the active
runtime generation, including each binding's `recipe` and effective provider,
device, precision, and input limit in `metadata`. Shared artifacts may appear
under several recipe bindings. Configured but unused models are not marked ready.
During startup, the inventory can instead report pending artifact downloads.
`registry.repo_id` preserves the Hugging Face source identity, including for a
derived local graph whose declared source revision uniquely matches a registered
checkpoint. Such a match is reported as `metadata.registry_match: source_revision`;
it identifies the declared source, not byte-for-byte equivalence of the derived
artifact. `metadata.resource_id` remains the physical runtime identity.

Input limits have separate meanings: `forward_max_tokens` is the model's single
forward-pass capacity, `input_max_tokens` is the effective input budget, and
windowed bindings also expose `document_max_tokens`, `window_size`, and
`window_overlap`. Unknown values are omitted. The legacy `max_sequence_length`
field retains its effective-input-limit meaning and must not be interpreted as
the physical context window.

`system.gpu_available` means an active prepared binding uses local GPU execution;
it does not indicate whether the host has unused GPU hardware.

## Read and change router configuration

Read the current canonical document and its `ETag` before making a change:

```bash
curl -i http://localhost:8080/api/v1/config \
  -H "Authorization: Bearer ${VSR_MGMT_TOKEN}"
```

| Method | Path | Use |
| --- | --- | --- |
| `GET` | `/api/v1/config` | Read the active canonical configuration |
| `POST` | `/api/v1/config/validate` | Validate and normalize without writing |
| `POST` | `/api/v1/config/plan` | Plan the exact candidate and return the current/candidate ETags without writing |
| `PATCH` | `/api/v1/config` | Merge, validate, persist, and hot-reload an update |
| `PUT` | `/api/v1/config` | Replace, validate, persist, and hot-reload the document |
| `GET` | `/api/v1/config/versions` | List the configuration history |
| `POST` | `/api/v1/config/rollback` | Activate a recorded version again, as a new version |
| `GET` | `/api/v1/config/hash` | Compare persisted, generated, and active hashes |

Recipe operations use the same canonical document:

| Method | Path | Use |
| --- | --- | --- |
| `GET` | `/api/v1/config/recipes` | List default and named recipes and their entrypoints |
| `POST` | `/api/v1/config/recipes/validate` | Validate a recipe mutation without applying it |
| `GET` | `/api/v1/config/recipes/{name}` | Read one recipe |
| `PUT` | `/api/v1/config/recipes/{name}` | Create or replace one recipe |
| `DELETE` | `/api/v1/config/recipes/{name}` | Delete an unreferenced named recipe |

Every config mutation, including rollback and Recipe `PUT`/`DELETE`, requires
the exact current `ETag` in `If-Match`. The Router does not accept unguarded
writes. A mutation response and `GET /api/v1/config/hash` use the same explicit
runtime identity fields: `source_config_hash`, `generated_runtime_hash`,
`active_runtime_hash`, and `activation_status`. Config mutations validate,
keep the replaced document in the configuration history, write the config
file with the mode, owner and group it had, and trigger reload;
an active config still does not prove that upstream model backends are
healthy. Check `/ready` and send a representative request after a change.
One mutation runs at a time; another meanwhile answers `409
DEPLOY_IN_PROGRESS`. A `PUT` or `PATCH` of `/api/v1/config` whose client
disconnects before the new document is validated, such as a process restarted
mid-request, changes nothing and releases the lock at once.

For file-backed configuration, the Router uses filesystem notifications when
available for paths with no symbolic links. If the config file or a parent
directory is a symbolic link, the Router polls the resolved path and file
contents every three seconds. On a whole-directory ConfigMap mount, rotating
the `..data` link can trigger a reload even when the YAML bytes are identical,
because relative assets can resolve in a different directory.

A mutation stores keys rather than writing them literally. Before it writes
the document and its history, the Router replaces each literal backend
`api_key`, and in standalone mode each literal listener `api_keys` entry, with
a reference to a stored copy: a mode `600` file in `router-keys/` beside the
config file (`auth.api_key_file`, `api_key_files`), or on a Kubernetes
ConfigMap target an entry of the chart's key Secret (`auth.api_key_env`, a
`"${NAME}"` listener key). A value that holds an environment reference the
Router expands is not literal and stays as written. The response's `ETag` is
that of the stored document, and a mutation that fails to write the document
removes the copies it stored. `POST /api/v1/config/plan` reads keys already
stored the same way, so a plan of a document already applied reports
`changed: false`. Where the Router has no key store it can write, a ConfigMap
target without the key Secret or one it may not update, the key stays as
written and the response lists a `literal_key_kept` entry in `warnings` for
each, by path and never by value.

`activation_status` is `active`, `pending`, `failed`, or `unknown`. When a
candidate has been attempted, `activation` includes its document hash, attempt,
stage, timestamps, and a redacted failure detail. A failed candidate leaves the
previous generation active. Config mutation responses return `503` with
`status: activation_failed` when that failure is observed during the activation
wait: the document was persisted, so read its current `ETag` and inspect or
roll back that candidate instead of blindly retrying the write. The status is
process-local and describes the latest attempted candidate. A newer file
supersedes an older attempt.

Each activation takes the next configuration version. A mutation that
activates returns it as `config_version`. A rejected one carries
`activation.reasons`: each has a `stage` (`parse`, `compile`, `validate`,
`warm` or `activate`), a `code`, an optional `path` into the document, and a
redacted `message`. `GET /api/v1/config` names the version that serves in the
`x-vsr-config-version` header and its document hash in `x-vsr-config-hash`;
both can trail the persisted document while it activates or after it is
rejected. `GET /api/v1/config/hash` adds `active_version` and
`last_rejection`.

An activation rebuilds only what its changes reach. When the signals and the
models they use are unchanged, the new version keeps the loaded classifiers
and embedding models. Under `--gateway standalone`, it also keeps the upstream
connection pools when the providers' backends and the listeners are unchanged.
A request in standalone mode is served by the version it started on, from routing through
its fallback chain to the last byte. Such a Router binds its listeners at
startup, so a change to the set of listeners or to a listener's `address`,
`port`, `timeout` or `tls` is rejected with code `restart_required` at that
listener's path; restart the Router to apply it. A listener's `api_keys`,
`apis` and `identity` change without a restart.

The Router records every activation, from any source, in one history of the
last 10 versions (`-config-history-limit` changes it). Every configuration file
has its own history, so a restart keeps it and Routers whose files share a
directory never mix theirs: a workspace's `config.yaml` keeps it in
`.vllm-sr/config-backups` beside the file, and any other file in a directory
named after it inside that one. `VLLM_SR_CONFIG_BACKUP_DIR` moves it. The
Helm chart keeps it on the models volume for one persistent replica, and each
Pod keeps its own when replicas would share it; the other Kubernetes manifests
keep it per Pod, since the ConfigMap is the document replicas share. Writers
of one history take turns under a lock, so
no version names two activations. A Router that restarts on the newest
recorded document keeps its version. `GET /api/v1/config/versions`
lists the history newest first. Each entry keeps `version` (its timestamp),
`timestamp`, `source` and `filename`, and adds `config_version`, `hash`,
`active` on the version that serves, and `rollback_of` on a rollback. `POST
/api/v1/config/rollback` takes `{"version": "<number or timestamp>"}` or
`{"config_version": <number>}`, persists the recorded document, and activates
it as a new version whose `rollback_of` names the restored one. Versions that
came from Kubernetes resources record no document; restore those at their
source.

Tracing settings are initialized at process startup. Config plans, updates,
and rollbacks that change `global.services.observability.tracing` return
`409 RESTART_REQUIRED` without persisting the candidate. Apply those changes
through the deployment workflow and restart the Router.

## Manage stored data

Router-managed storage and memory:

| Resource | Base path | Operations |
| --- | --- | --- |
| Long-term memory | `/api/v1/storage/memories` | List and delete by scope; read or delete by id |
| Vector stores | `/api/v1/storage/vector-stores` | Create, list, read, update, delete, and search |
| Vector-store files | `/api/v1/storage/vector-stores/{id}/files` | Attach, list, inspect, and detach files |
| Files | `/api/v1/storage/files` | Upload, list, inspect, download, and delete |

These routes return `503` when their required service is unavailable. File
upload uses multipart form data and accepts documents (`.txt`, `.md`, `.json`,
`.csv`, `.html`) for vector-store ingestion; upload an image (`.png`, `.jpg`,
`.jpeg`, `.gif`, `.webp`) with `purpose=vision` to reference it from a Response
API `input_image` part by `file_id`. Consult the live schema for limits and
fields. They exist only on the management listener. `/v1/files` and
`/v1/vector_stores` are not inference-listener aliases and are not registered
by the Router API.

Deleting a file first detaches it from every vector store it is attached to,
so its chunks stop answering searches. If a detach fails, the delete returns
`500` and the file and its attachments stay, so the delete can be retried.

## Discover and inspect plugins

`GET /api/v1/plugins` projects the canonical plugin registry, including each
plugin's schema URL, bindings URL, and supported operations. It includes all
registered types, including plugins without a separate runtime operation.
`GET /api/v1/plugins/{type}` selects one descriptor;
`GET /api/v1/plugins/{type}/bindings?recipe=<name>&decision=<name>` inspects active
bindings, declared enablement, reachability, and dependency availability.
Availability is not a network health probe; `runtime_inspected: false` means
that only configuration was available for inspection. Configuration links point back to
the owning recipe. An empty binding list means the plugin is not configured in
the selected scope.

Operation metadata distinguishes `read`, `preview`, `probe`, and `mutation`.
A descriptor links to shared storage or observability resources where applicable;
it does not duplicate their state under a plugin-specific resource tree.

| Plugin behavior | Operation |
| --- | --- |
| `system_prompt`, `request_params`, `header_mutation`, `fast_response` | `POST /api/v1/plugins/{type}/preview` using a typed candidate `configuration` or an active `binding` |
| `response_guard` | Read an active guard's rules over a supplied question, context and answer; `mode: probe` invokes the configured models |
| `context` | Preview a RAG source's context injection with `supplied_context`; `mode: probe` performs configured retrieval without the RAG result cache. Compression has its own preview under `/api/v1/plugins/context/compression` |
| `tools` | Preview the tools policy; the decision model's tool selection requires explicit `mode: probe` |
| `response_cache`, memory sources | Operate their resources under `/api/v1/storage` |
| `router_replay` | Inspect recorded outcomes under `/api/v1/observability/replays` |

The guard, RAG, and tool previews require an explicit
`binding: {"recipe":"<name>","decision":"<name>"}`. Their default `mode` is
`preview`; they do not automatically escalate to a probe. A probe may invoke the
decision model, an embedding deployment, or a retrieval backend.
RAG previews require `data.read`, tool-policy previews require `config.read`,
and guard probes require `classify.invoke`. These operations never execute a
selected tool or generate a provider response. Returned
`mode`, `persisted`, and `backend_calls` describe the operation: `persisted: false` means it does not write plugin data or conversation state; a probe may
update runtime metrics or embedding memoization, and a configured external
retrieval service may have its own effects. Header values in previews require
`secret_view`.

## Operate the response cache

Response-cache endpoints are separate from inference-time cache lookup. They
let operators inspect the backend, test a candidate configuration, and perform
audited invalidation.

| Method | Path | Use |
| --- | --- | --- |
| `GET` | `/api/v1/storage/response-cache/capabilities` | Backend capabilities |
| `GET` | `/api/v1/storage/response-cache/health` | Backend health |
| `GET` | `/api/v1/storage/response-cache/stats` | Redacted statistics |
| `POST` | `/api/v1/storage/response-cache/test` | Validate and probe a candidate configuration |
| `POST` | `/api/v1/storage/response-cache/invalidate` | Dry-run or invalidate a scoped partition |
| `POST` | `/api/v1/storage/response-cache/flush` | Advance a scoped or global cache epoch |

`invalidate` advances the epoch of the partition `selector.partition` names,
so that partition's entries become misses, and refuses a selector without a
partition with `400`. `flush` advances a partition's epoch or, without a
partition, the global epoch, and needs `cache.manage` and
`"confirm": "flush response cache"`. Neither call deletes or counts the
entries it reaches, so both report `matched_estimate` and `deleted` as `0`
with `count_unknown: true`.

Each Router process keeps these epochs in memory. They carry over a
configuration reload, but a restart starts them again from zero, so a store
that keeps entries across restarts, such as Redis, serves the flushed entries
again until they expire. A flush also reaches only the replica that received
it; send it to every replica that shares the store.

Prefer scoped invalidation and a dry run before a destructive cache mutation.
Bearer roles distinguish read, invalidate, and broader cache-management
permissions.

## Inspect management audit

`GET /api/v1/observability/audit` requires `audit.read` and covers audited
management operations across config, recipes, data, cache, and compression.
It also records how every configuration update ended, whatever its source:
`config.activate`, `config.reject` and `config.supersede` entries carry a
`config` object with the attempt, result, source, version and document hash,
and for a rejection its stage and reason codes. Their `request_id` and `role`
name the management request that caused the update, when one did; they have
no method, path or status.
Use an exact `action` filter, `limit` (1–1000, default 100), and `after_sequence`
for pagination. Continue with the returned `next_sequence` and keep the same
filter. `has_more` indicates more matching entries; `truncated` means the
requested cursor predates retained data.

The hash-chained ring retains the latest 10,000 entries in this process.
`oldest_sequence` identifies its retention boundary; the oldest entry can refer
to a predecessor outside the ring. Restart resets the log and its sequence, so
this endpoint is not a durable compliance archive. Audit records contain route
and authorization metadata, not request bodies or plugin payloads.

## Inspect context compression

| Method | Path | Use |
| --- | --- | --- |
| `GET` | `/api/v1/plugins/context/compression/capabilities` | Runtime capabilities |
| `GET` | `/api/v1/plugins/context/compression/health` | Runtime health |
| `GET` | `/api/v1/observability/plugins/context/compression/stats` | Redacted statistics |
| `POST` | `/api/v1/plugins/context/compression/preview` | Preview compression without persistence |
| `POST` | `/api/v1/storage/context-recovery/invalidate` | Invalidate a trusted recovery scope |

Use `preview` to evaluate what would be retained before enabling compression on
important traffic.

## Inspect replay and submit outcomes

Router Replay is management-only. Its query endpoints and redaction model are
described in [Router API](./router#router-replay).

Router Learning can ingest an outcome linked to an owned replay record:

```bash
curl -sS http://localhost:8080/api/v1/observability/outcomes \
  -H "Authorization: Bearer ${VSR_MGMT_TOKEN}" \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: feedback-123' \
  -d '{
    "replay_id": "replay_...",
    "target": "model",
    "verdict": "good_fit",
    "score": 0.9
  }'
```

`replay_id`, `target`, and `verdict` are required. The authenticated principal,
not the optional `source` body field, determines provenance. Use a stable
`Idempotency-Key` when a client may retry. Ingestion also requires an active
Router Learning runtime and the `learning.ingest` permission when bearer auth
is enabled.

A harness plugin reports the tool calls it ran, so Router Replay's run view can
show each call's own time instead of the gateway's window:

```bash
curl -sS http://localhost:8080/api/v1/observability/tool-events \
  -H "Authorization: Bearer ${VSR_MGMT_TOKEN}" \
  -H 'Content-Type: application/json' \
  -d '{
    "harness": "claude-code",
    "session_id": "0b6f8c2e-3d1a-4f6b-9a57-2c8e4d1f7a90",
    "events": [{
      "tool_call_id": "toolu_01A",
      "tool": "Bash",
      "status": "succeeded",
      "approval_requested_at": "2026-11-17T01:00:00.000Z",
      "started_at": "2026-11-17T01:00:04.500Z",
      "ended_at": "2026-11-17T01:00:05.250Z"
    }]
  }'
```

`session_id` is the session Replay files the run under, and each event needs
`tool_call_id`, `tool` and `status` (`succeeded`, `failed`, or `denied` for a
call refused before it ran). A batch holds at most 64 calls, a body at most
64 KiB, and a field the request does not define, such as a tool's arguments,
refuses the batch. The answer is `{"accepted": n}`. Replay keeps at most 5,000
reported calls, none older than its records' TTL (seven days without one),
beside the records: in `.vllm-sr/router-tool-events.jsonl` with the file store,
and in memory, across configuration reloads but not restarts, with the others.
The `learning.ingest` permission is required when bearer auth is enabled, and a
Router without Router Replay answers 404.

## API boundaries

- The management API is an operational surface, not the public inference
  gateway.
- Endpoint availability can depend on compiled features and enabled services.
- The OpenAPI document describes shape, not the behavior of a particular
  model, store, or external backend.
- Keep bearer tokens out of URLs and logs. Give automation only the permissions
  it needs.

## Complete endpoint index

The following reference is generated from the Router's registered route
catalog. Use it to scan every endpoint; use the task-oriented sections above
for guidance and the running `/openapi.json` for exact schemas.

The former `/api/v1/response-cache/*` and
`/api/v1/context-compression/*` routes are retired. Clients should rediscover
operations from `/api/v1` or `/api/v1/plugins`: cache operations now use
`/api/v1/storage/response-cache/*`; compression capabilities, health, and preview
use `/api/v1/plugins/context/compression/*`; statistics, recovery invalidation,
and audit use the observability/storage paths above. No redirect or legacy
handler changes a mutation's meaning.

<!-- BEGIN-GENERATED-ENDPOINT-INDEX -->
### system

Health, readiness, and API contract discovery.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Health check endpoint |
| `GET` | `/ready` | Readiness endpoint that turns green only after startup completes |
| `GET` | `/startup-status` | Detailed router startup and model-download status |
| `GET` | `/api/v1/status` | Versioned replica-local startup and configuration status; not a deployment probe |
| `GET` | `/api/v1` | Progressive API capability discovery |
| `GET` | `/openapi.json` | OpenAPI 3.0 specification; optionally narrowed to one path or operation |
| `GET` | `/docs` | Interactive Swagger UI documentation |

### config

Validate, inspect, apply, version, and roll back Router configuration and Recipes.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/v1/config/recipes` | List the recipes with their entrypoints |
| `POST` | `/api/v1/config/recipes/validate` | Validate a recipe mutation without writing or reloading config |
| `GET` | `/api/v1/config/recipes/{name}` | Read one routing recipe and its entrypoints |
| `PUT` | `/api/v1/config/recipes/{name}` | Atomically create or replace one routing recipe; requires If-Match |
| `DELETE` | `/api/v1/config/recipes/{name}` | Delete an unreferenced named routing recipe; requires If-Match |
| `GET` | `/api/v1/config/schema` | Discover the canonical Router configuration contract progressively or return the complete JSON Schema |
| `GET` | `/api/v1/config` | Get the current router config as JSON (secrets redacted without secret_view) |
| `POST` | `/api/v1/config/validate` | Validate and normalize a router config without writing it |
| `POST` | `/api/v1/config/plan` | Plan an exact merge or replace mutation, including hot-reload compatibility, without writing it |
| `PATCH` | `/api/v1/config` | Compare-and-swap merge of a router config update (validates, backs up, writes, triggers hot-reload) |
| `PUT` | `/api/v1/config` | Compare-and-swap replacement of the router config (validates, backs up, writes, triggers hot-reload) |
| `POST` | `/api/v1/config/rollback` | Compare-and-swap rollback to a previous router config version |
| `GET` | `/api/v1/config/versions` | List available router config backup versions |
| `GET` | `/api/v1/config/hash` | Compare persisted source, generated runtime, and active router config hashes |

### routing

Preview routing behavior without generating an answer.

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/v1/routing/preview` | Preview configured signals and model selection without generating an answer. Supported native-output requests use backend render APIs to resolve per-candidate capacity; paths requiring execution remain unresolved. Learning uses read-only captured state with selection_provenance; preview_context supplies session identity and an optional preview-only sampling seed. A state-dependent or sampled result does not guarantee a later live selection. global.services.api.routing_preview controls the request deadline and concurrent worker bound. |

### inventory

Inspect configured and loaded model and classifier resources.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/v1/inventory/models` | Get information about loaded models |
| `GET` | `/api/v1/inventory/classifier` | Get classifier information and status (secrets redacted without secret_view) |
| `GET` | `/api/v1/inventory/embedding-models` | Get information about loaded embedding models |
| `GET` | `/api/v1/inventory/model-runtime` | Get the model_runtime deployments: process, readiness, restarts and served model cards |
| `GET` | `/v1/models` | List OpenAI-compatible models visible to the caller |

### observability

Inspect routing replays, metrics, and management audit; submit outcome evidence.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/v1/observability/classification-metrics` | Get classification metrics and statistics |
| `POST` | `/api/v1/observability/outcomes` | Submit Router Learning outcome feedback linked to a replay record |
| `POST` | `/api/v1/observability/tool-events` | Report a harness session's tool calls for Router Replay's run view: each call's tool name, call id, start and end, outcome, and when it was put to approval, never its input or output. Router Replay joins them to the run's tool calls by session and call id. |
| `GET` | `/api/v1/observability/replays` | List Router Replay records |
| `GET` | `/api/v1/observability/replays/aggregate` | Aggregate Router Replay routing and cost metadata |
| `GET` | `/api/v1/observability/replays/trajectory` | Build a recipe-scoped session trajectory with each recorded routing result |
| `GET` | `/api/v1/observability/replays/runs` | List agent runs, one summary per session over the filtered records, latest activity first |
| `GET` | `/api/v1/observability/replays/run` | Read one agent run as a tree: its agents and their calls in time order, with each call's route, cost and outcome |
| `GET` | `/api/v1/observability/replays/models` | List the configured models, each with the label Insights shows for it: its catalog display name, else its provider model id, else its configured name where two models would read alike |
| `GET` | `/api/v1/observability/replays/dataset` | Export a shadow comparison dataset manifest built from the selected Router Replay records |
| `GET` | `/api/v1/observability/replays/dataset/judge-tasks` | Build blinded pairwise judge tasks over the shadow comparison dataset |
| `GET` | `/api/v1/observability/replays/{id}` | Read one Router Replay record |
| `GET` | `/api/v1/observability/routing-memory/sessions` | List agent sessions with their routing memory summaries, latest activity first |
| `GET` | `/api/v1/observability/routing-memory/sessions/{ref}` | Read one session's turns, tasks and moves as the session policy saw them |
| `GET` | `/api/v1/observability/routing-memory/fleet` | Aggregate the window's sessions: stickiness, switching and answer calibration |
| `GET` | `/api/v1/observability/routing-memory/mock` | A deterministic synthetic session list, session and fleet view, for building and testing clients |
| `GET` | `/api/v1/observability/audit` | Page through this Router process's bounded management mutation audit, configuration lifecycle outcomes included; filter by action and resume after a sequence |
| `GET` | `/api/v1/observability/plugins/context/compression/stats` | Get redacted context-compression statistics |

### storage

Manage Router-owned memories, files, vector stores, cache partitions, and context recovery.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/v1/storage/response-cache/capabilities` | Get response-cache backend capabilities |
| `GET` | `/api/v1/storage/response-cache/health` | Check response-cache backend health |
| `GET` | `/api/v1/storage/response-cache/stats` | Get redacted response-cache statistics |
| `POST` | `/api/v1/storage/response-cache/test` | Validate and probe a response-cache candidate configuration |
| `POST` | `/api/v1/storage/response-cache/invalidate` | Dry-run or invalidate a scoped response-cache partition |
| `POST` | `/api/v1/storage/response-cache/flush` | Advance a scoped or global response-cache epoch |
| `POST` | `/api/v1/storage/context-recovery/invalidate` | Invalidate a trusted context-recovery request scope |
| `GET` | `/api/v1/storage/memories` | List long-term memories |
| `DELETE` | `/api/v1/storage/memories` | Delete memories by scope |
| `GET` | `/api/v1/storage/memories/{id}` | Read one long-term memory |
| `DELETE` | `/api/v1/storage/memories/{id}` | Delete one long-term memory |
| `POST` | `/api/v1/storage/vector-stores` | Create a vector store |
| `GET` | `/api/v1/storage/vector-stores` | List vector stores |
| `GET` | `/api/v1/storage/vector-stores/{id}` | Read a vector store |
| `POST` | `/api/v1/storage/vector-stores/{id}` | Update a vector store |
| `DELETE` | `/api/v1/storage/vector-stores/{id}` | Delete a vector store |
| `POST` | `/api/v1/storage/vector-stores/{id}/search` | Search a vector store |
| `POST` | `/api/v1/storage/vector-stores/{id}/files` | Attach a file to a vector store |
| `GET` | `/api/v1/storage/vector-stores/{id}/files` | List files attached to a vector store |
| `DELETE` | `/api/v1/storage/vector-stores/{id}/files/{file_id}` | Detach a file from a vector store |
| `POST` | `/api/v1/storage/files` | Upload a file |
| `GET` | `/api/v1/storage/files` | List uploaded files |
| `GET` | `/api/v1/storage/files/{id}` | Read uploaded-file metadata |
| `DELETE` | `/api/v1/storage/files/{id}` | Delete an uploaded file |
| `GET` | `/api/v1/storage/files/{id}/content` | Download uploaded-file content |

### plugins

Discover recipe-scoped plugin bindings, dependencies, and typed behavior previews.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/v1/plugins/context/compression/capabilities` | Get context-compression capabilities |
| `GET` | `/api/v1/plugins/context/compression/health` | Check context-compression runtime health |
| `POST` | `/api/v1/plugins/context/compression/preview` | Preview context compression without persistence |
| `GET` | `/api/v1/plugins` | Discover every registered recipe-scoped plugin, its schema, bindings, and supported operations |
| `GET` | `/api/v1/plugins/{type}` | Describe one canonical plugin type and its supported management operations |
| `GET` | `/api/v1/plugins/{type}/bindings` | Inspect active recipe and decision plugin bindings and published dependency availability; does not probe network health |
| `POST` | `/api/v1/plugins/system_prompt/preview` | Preview system instruction changes using the dispatch protocol codec; no persistence or backend calls |
| `POST` | `/api/v1/plugins/request_params/preview` | Preview the dispatch parameter policy, including blocked fields, defaults, and caps; no persistence or backend calls |
| `POST` | `/api/v1/plugins/header_mutation/preview` | Preview ordered Envoy header operations; values require secret_view; no persistence or backend calls |
| `POST` | `/api/v1/plugins/fast_response/preview` | Preview fixed assistant text before transport encoding; no persistence or backend calls |
| `POST` | `/api/v1/plugins/response_guard/preview` | Preview what an active binding's response_guard does with an answer; mode=probe reads the guard's request-stage conditions on the question and its response-stage signals on the answer and context, without generation or persistence |
| `POST` | `/api/v1/plugins/context/preview` | Preview the context plugin's rag source injection using supplied_context; mode=probe recalls from the configured backend and judges the documents, without the RAG result cache or generation |
| `POST` | `/api/v1/plugins/tools/preview` | Preview the configured tools policy; mode=probe also lets the selection ask the decision model, and never executes tools |

### diagnostics

Inspect and invoke recipe-scoped prepared models, classifiers, embeddings, and rerankers.

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/v1/diagnostics/classify/intent` | Classify user queries into routing categories |
| `POST` | `/api/v1/diagnostics/classify/pii` | Detect personally identifiable information in text |
| `POST` | `/api/v1/diagnostics/classify/security` | Detect jailbreak attempts and security threats |
| `POST` | `/api/v1/diagnostics/classify/fact-check` | Classify if text needs fact-checking |
| `POST` | `/api/v1/diagnostics/classify/user-feedback` | Classify user feedback type (satisfied, need_clarification, wrong_answer, want_different) |
| `POST` | `/api/v1/diagnostics/classify/combined` | Perform combined classification (intent, PII, and security) |
| `POST` | `/api/v1/diagnostics/classify/batch` | Batch classification with configurable task_type parameter |
| `POST` | `/api/v1/diagnostics/models/systemone/forward` | Forward a public native inference or discovery request through one active listener grant; requires management authorization and the original listener credentials |
| `GET` | `/api/v1/instance` | Read the serving frontend capability mode and default native deployment |
| `GET` | `/api/v1/diagnostics/models/tasks` | List shared judgment task templates, structural model capabilities and binding provenance |
| `GET` | `/api/v1/diagnostics/models/systemone` | List published model deployments and their native System One question capabilities |
| `POST` | `/api/v1/diagnostics/models/systemone` | Test native System One questions against a published deployment; preserves choice, score, noul, set, span, usage and metadata; 48 MiB request, 4 MiB response, 30 second deadline |
| `GET` | `/api/v1/diagnostics/routes/systemone` | List active native recipe entrypoints for operator diagnostics without probing models; availability describes the routing plan, not backend health |
| `POST` | `/api/v1/diagnostics/routes/systemone` | Run a native recipe using operator classify.invoke permission; signals and the selected algorithm share one deadline and physical call ledger, with per-decision limits tightening the request ceiling; independent of public listener grants |
| `GET` | `/api/v1/diagnostics/models` | List prepared model bindings in an explicitly selected recipe |
| `POST` | `/api/v1/diagnostics/models/embeddings` | Run the explicitly selected prepared embedding binding at its published representation |
| `POST` | `/api/v1/diagnostics/model-pools` | Explain declared pool roles and evidence gaps without changing routing |
<!-- END-GENERATED-ENDPOINT-INDEX -->

### Testing the Decision Model

`GET /api/v1/diagnostics/models/systemone` lists the published model deployments
and the question types each model actually serves. `POST` to the same path runs
native System One inference against the selected deployment. It does not change
routing configuration or load another model.

```json
{
  "deployment": "your-deployed-decision-model",
  "request": {
    "state": "Explain how to optimize a SQL query.",
    "questions": {
      "task": {
        "type": "choice",
        "instructions": "What kind of work is requested?",
        "criteria": {"coding": "Programming or databases", "other": "Other work"}
      },
      "difficulty": {
        "type": "score",
        "instructions": "How difficult is the request?",
        "criteria": ["Simple", "Moderate", "Complex"]
      },
      "needs_facts": {"type": "noul", "instructions": "Does this require precise facts?"}
    },
    "options": {"return_meta": true}
  }
}
```

The deployment ID comes from the capability list. The Router supplies its served
model ID and forwards the native response, including probabilities, uncertainty,
usage, per-question errors, Set answers and Span offsets where supported. Question
and criteria order are preserved. The model runtime's `/v1/systemone` contract
remains the source of truth for request fields and response semantics.

The test bypasses the Router result cache and records real model-runtime request,
latency and server-phase metrics. Requests are limited to 2 MiB, responses to
4 MiB, and execution to 30 seconds. Discovery requires `config.read`; inference
requires `classify.invoke`. The Dashboard's
**Models → Decision models → Playground** tab
uses its own authenticated gateway with `config.read` and `evaluation.run`.
