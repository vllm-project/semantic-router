# End-to-end test framework

The Go E2E runner builds the checked-out Router image, creates or reuses a Kind
cluster, deploys one named profile, runs that profile's registered test cases,
and writes `test-report.json` and `test-report.md` in the current directory.

A profile owns environment setup and a list of tests. A test case owns one
externally visible contract and can be reused by several profiles.

```text
e2e/cmd/e2e             command-line entry point
e2e/pkg/framework       cluster, profile lifecycle, execution, and reports
e2e/pkg/testcases       reusable test implementations and registry
e2e/profiles            deployment-specific profile implementations
e2e/config              focused Router configs for profiles and smoke tests
```

The scripts under [`testing/`](testing/) are older or specialized manual
utilities. New Kubernetes E2E coverage belongs in the Go runner unless the test
has a documented reason to remain a separate integration suite.

## Requirements

- Docker;
- Kind and `kubectl`;
- Helm;
- Go matching `e2e/go.mod`;
- enough local CPU, memory, and disk for the selected profile;
- credentials or accelerators declared by that profile.

The default run creates and deletes a Kind cluster named
`semantic-router-e2e`. Do not point `E2E_USE_EXISTING_CLUSTER=true` at a shared
or production cluster.

## Run a profile

From the repository root:

```bash
make e2e-test
```

The default profile is `envoy-ai-gateway`, which owns the broad Router contract.
Select another registered profile explicitly:

```bash
make e2e-test E2E_PROFILE=dashboard
make e2e-test E2E_PROFILE=routing-strategies
```

List the runner's current profile names and flags from the built binary:

```bash
make build-e2e
./bin/e2e -help
```

[`tools/agent/domains.yaml`](../tools/agent/domains.yaml)
records CI ownership, selection mode, and path triggers. Profile code remains
the source of truth for deployment behavior and its exact test list.

## Run selected test cases

```bash
make e2e-test-specific \
  E2E_PROFILE=envoy-ai-gateway \
  E2E_TESTS='chat-completions-request,decision-fallback-behavior'
```

Names must be registered under `e2e/testcases`. A test can be runnable by name
without being part of every profile's default contract.

## Run the standalone model PVC rollback case

Run this opt-in profile on a Kind cluster with two schedulable workers. Provide
three **disposable**, writable NFSv4.1 exports, each on its own capacity-limited
filesystem. The directories under the NFS root are `control` (5 GiB),
`manual` (3 GiB), and `atomic` (3 GiB). Export them to both workers and make
them writable to the Router's UID and GID (65532). A PV's requested size alone
does not enforce a filesystem limit. Start with empty exports for each run.

```bash
export E2E_MODEL_PVC_NFS_SERVER=nfs-server.example
export E2E_MODEL_PVC_NFS_ROOT=/
make e2e-test-specific E2E_PROFILE=standalone-model-pvc-rollback \
  E2E_TESTS=standalone-helm-model-pvc-rollback E2E_USE_EXISTING_CLUSTER=true
```

The case uses pinned Vela and Qwen model weights from Hugging Face. Set
`E2E_MODEL_PVC_OLD_HF_ENDPOINT` and `E2E_MODEL_PVC_NEW_HF_ENDPOINT` to route
the downloads through compatible mirrors. It creates and removes its own Helm
releases, namespaces, PVs, and PVCs. The exports retain the model caches for
inspection. The constrained scenarios reserve space after the old model loads,
leaving 2 MiB for the new model download to exhaust. It records separate
evidence for a successful upgrade, manual
rollback, and Helm's automatic rollback.

## Keep an environment for debugging

```bash
make e2e-test-debug E2E_PROFILE=envoy-ai-gateway
```

Or split setup from repeated test runs:

```bash
make e2e-setup E2E_PROFILE=envoy-ai-gateway
make e2e-test-only E2E_PROFILE=envoy-ai-gateway
make e2e-test-only \
  E2E_PROFILE=envoy-ai-gateway \
  E2E_TESTS='chat-completions-request'
make e2e-cleanup
```

Use the same `E2E_CLUSTER_NAME` and profile for each command. `e2e-test-only`
assumes the expected releases, values, images, and Services are already in the
cluster; it does not reconcile drift first.

## Runner options

| Make variable | Default | Effect |
| --- | --- | --- |
| `E2E_PROFILE` | `envoy-ai-gateway` | Registered deployment profile. |
| `E2E_CLUSTER_NAME` | `semantic-router-e2e` | Kind cluster name. |
| `E2E_IMAGE_TAG` | `e2e-test` | Tag used for locally built images. |
| `E2E_KEEP_CLUSTER` | `false` | Preserve the cluster after the run. |
| `E2E_USE_EXISTING_CLUSTER` | `false` | Skip Kind creation and use current access. |
| `E2E_TESTS` | empty | Comma-separated test names; empty uses the profile list. |
| `E2E_BASELINE_SUITE` | `standard` | Case scope by priority: `p0` runs P0 cases only, `standard` P0 and P1, `full` every case. Ignored when `E2E_TESTS` names cases. |
| `E2E_PARALLEL` | `false` | Run selected test cases concurrently. |
| `E2E_VERBOSE` | `true` | Print lifecycle and test details. |
| `E2E_SETUP_ONLY` | `false` | Deploy the profile without tests. |
| `E2E_SKIP_SETUP` | `false` | Run against an already deployed profile. |
| `E2E_USE_WORKSPACE_MODELS` | `false` | Mount the workspace `models/` directory into a new Kind cluster. |

Parallel tests must not mutate the same runtime state. Leave parallel mode off
until the selected cases are known to be isolated.

## Profile selection

### Supported Profiles

- **envoy-ai-gateway**: baseline routing, safety, cache, and decision contracts.
- **standalone**: the Router's own listener with Helm defaults, provider-observed chat routing, model listing, backend failover, typed errors, decision-model configuration, an in-place `helm upgrade` from the chart main last published, config rollout, and SSE streaming on the native listener, including a client that drops a stream.
- **model-runtime**: Router-managed and attached model runtimes on tiny fixture models: process groups, task signals and decision signals against the runtimes' own answers, the decision selector, request bundles, supervisor restarts, and fail-open.
- **model-runtime-real** (opt-in, downloads about 4 GB): real Decision 2.0 Kai-0.6B and the vela3-fast decision model (the `primary` deployment) on CPU in the Router's managed runtime; clear prompts take the routes the models decide, and the Router routes on Kai's own answer. Run it with `make e2e-test E2E_PROFILE=model-runtime-real` on a machine with Hugging Face Hub access.
- **model-runtime-vela3** (`/ci run full` and Nightly, downloads about 6.6 GB): real vela3-fast on CPU as the Router's default decision deployment; prompt attacks and personal data take their routes on its calibrated thresholds, and the Router matches its Noul and Span decision signals exactly when vela3-fast's own answers pass their predicates. Run it with `make e2e-test E2E_PROFILE=model-runtime-vela3`.
- **external-gateway-responses**: ExtProc-only Responses create, get, and conversation chaining with external gateway-owned dispatch.
- **dashboard**: dashboard API, validation, and routing-authoring contracts.
- **routing-strategies**: keyword, entropy, and fallback routing.
- **selector-algorithms**: deterministic selector algorithm contracts.
- **signal-routing**: rule matching of the structure, context, conversation, complexity, preference, user_feedback, fact_check, safety, agent and domain signals, one recipe per signal behind its own `vllm-sr/<signal>` entrypoint, so no signal's decisions compete with another's; behind `vllm-sr/projection`, projection scores over keyword signals and over another score, mapped by `threshold_bands` and `multi_emit`; behind `vllm-sr/projection-failure`, a score whose input signal failed; behind `vllm-sr/projection-partition`, a partition over domain signals; behind `vllm-sr/projection-values`, inputs read by `value_source`, and an output's calibrated confidence.
- **dynamic-config**: CRD-driven routing and embedding signals.
- **remote-embedding**: OpenAI-compatible remote embedding providers, and all four Router error probes through Envoy with no provider default, so `no_route` is a real refusal. The baseline keeps its three unknown-model probes and its default-provider fallback checks; `standalone` also runs all four error probes.
- **looper**: deterministic Looper algorithm contracts.
- **production-stack**: HA, load balancing, failover, and load checks.
- **multi-endpoint**: environment policy across several backends.
- **authz-rbac**: authorization routing and rate-limit behavior.
- **streaming**: streamed request bodies and cache round trips.
- **masking**: the masking plugin on Chat, Responses and Anthropic, including a coding-agent tool loop whose tool results and tool call arguments reach the backend masked, scan errors that refuse the request without dispatching it, and session protection that holds a session's model, scopes subagents to their own key and releases after the idle timeout.
- **provider-protocols**: affected-change Anthropic backend and cross-protocol matrix coverage.
- **response-api**: affected-change memory-backed Responses API and cross-protocol matrix coverage.
- **route-action**: decision route action for detected prompt attacks and benign traffic, and, behind `vllm-sr/response-guard`, response-direction jailbreak signal and response_guard coverage for LLM output carrying jailbreak content past the classifier's sequence window, and the streamed-response pass-through contract; behind `vllm-sr/refusal`, response_guard block, annotate and pass outcomes for the refusal signal.
- **image-routing**: routing on what a request's image shows through a `systemone` question with `input.image`, and decisions whose output contract generates an image, for Responses and Images API clients, on the provider mocker's System One fixture and images API.
- **response-api-redis**: manual Redis persistence and TTL coverage.
- **response-api-redis-cluster**: manual Redis Cluster persistence and TTL coverage.
- **router-replay**: manual management-boundary, restart-recovery, and single-shadow failure-isolation coverage.
- **vectorstore-registry**: affected-change vector store restart recovery under the chart's hardened Pod: store and file records in Postgres, file bytes on the Router's data-directory PersistentVolumeClaim.
- **rag-hybrid-search**: manual Llama Stack hybrid-search coverage.
- **hallucination**: manual fact-check gating and warning behavior.
- **jailbreak-onerror**: manual PromptGuardConfig.OnError coverage against an unreachable classifier endpoint.

### Coverage Ownership Matrix

| Selection | Meaning | Source of truth |
| --- | --- | --- |
| Default local | Runs when no profile is specified | `default_local: true` in the domain registry |
| Full CI | Runs in the complete E2E matrix | `full_ci: true` in the domain registry |
| Affected | Selected only by declared contract paths | `selection: pr` and `paths` in the domain registry |
| Manual only | Requires explicit selection and profile prerequisites | `selection: manual` in the domain registry |

[`tools/agent/domains.yaml`](../tools/agent/domains.yaml)
owns the exact selection mode, path triggers, and coverage role for every entry.
“Manual” describes lifecycle and prerequisites; it is not evidence that the
profile passed in another environment.

The `response-api` and `provider-protocols` affected-change profiles jointly own the
three native protocol backends used by the pairwise codec matrix. Their default
contracts exercise Chat Completions, Responses, and Messages clients against each
backend in buffered and streaming modes: 3 client protocols x 3 backend protocols
x 2 response modes, for 18 required end-to-end cells. Each cell validates the
client-native response envelope or SSE sequence, the terminal event, translated
backend output, and the absence of leaked backend wire shapes. The same profiles
also cover tool-call lifecycles, structured JSON Schema output, provider transport
errors, incomplete streams, and midstream failures. Both profiles also replay the
captured Claude Code and Copilot CLI tool loops in
[`testcases/testdata/agent_clients`](testcases/testdata/agent_clients/README.md)
against each backend a capture declares. The `response-api` profile
also verifies the deployed provider fixture's native image-generation endpoint: two
valid deterministic PNG payloads and strict unknown-field rejection. This direct
fixture assertion does not claim Router image-generation support.

### Single-shadow failure isolation

The manual `router-replay` profile covers the existing single-shadow feature.
This is a bounded slice related to
[the failure-isolation tracker](https://github.com/vllm-project/semantic-router/issues/3284);
multi-arm dispatch, judging, privacy enforcement, dataset qualification,
training, promotion, and rollback are outside this profile's shadow coverage.

The profile uses real Envoy, Router, and Postgres with the local `provider-mocker`
image. It requires CPU capacity for that stack, but no GPU or external provider
credentials. Its manifest explicitly enables the provider's shadow controls;
other profiles retain the default simulator behavior. The E2E owner and manual
selection are recorded in `tools/agent/domains.yaml`.
Response caching and tool retrieval are disabled in this profile because these
cases exercise dispatch and Replay.

| Test | Required result |
| --- | --- |
| `shadow-dispatch-observes-candidate-model` | The candidate completes without changing the primary response. |
| `shadow-dispatch-fail-open-unreachable-backend` | The unavailable candidate records a transport failure or timeout. |
| `shadow-dispatch-fail-open-timeout` | A held shadow reaches its five-second deadline; the primary finishes before it, and the same route recovers. |
| `shadow-dispatch-fail-open-malformed-response` | HTTP 200 with an invalid JSON response shape records `malformed_response`; the same route recovers. |
| `shadow-dispatch-fail-open-queue-full` | With concurrency and queue depth both one, exactly three requests produce one running shadow, one queued shadow, and one `queue_full` drop. |

Each case sends two primary warmups. The second warmup and every measured
primary must finish within two seconds and return exactly
`Hello from openai/gpt-oss-20b.` with that model. Complete response bodies must
match the baseline except for the provider's `created` timestamp. Replay rows
must retain the same primary response and exist in Postgres.

The queue case waits for provider and Router readiness signals before each
request. After release, only the two admitted shadows may reach the provider.
The dropped request retains its primary Replay row without a shadow outcome;
the drop counter must increase by exactly one. A subsequent request must succeed
on both paths. The queue deadline is 30 seconds and the fixture barrier expires
after 60 seconds, independently of cleanup.

Run all five cases explicitly and sequentially:

```bash
make e2e-test E2E_PROFILE=router-replay E2E_CLUSTER_NAME=sr-shadow-3284 \
  E2E_PARALLEL=false \
  E2E_TESTS=shadow-dispatch-observes-candidate-model,shadow-dispatch-fail-open-unreachable-backend,shadow-dispatch-fail-open-timeout,shadow-dispatch-fail-open-malformed-response,shadow-dispatch-fail-open-queue-full
```

The runner's report retains primary bodies, elapsed times and ceilings, Replay
IDs and outcomes, provider counts, and queue metric snapshots. Verbose logs
include the response and Replay evidence for diagnosing a failed contract.

## Add or change a profile

1. Add or update a package under `e2e/profiles/<name>`.
2. Implement `framework.Profile`: name, setup, teardown, test list, and Service
   access.
3. Register it in `e2e/profiles/all/imports.go`.
4. Add its ownership and selection mode to
   `tools/agent/domains.yaml`.
5. Reuse test cases where the contract is shared; add a new test only for a new
   externally visible behavior.
6. Add deterministic assertions. A request that merely returned any response
   is not sufficient evidence for routing, safety, cache, or fallback behavior.

For test-case boundaries, read [`testcases/AGENTS.md`](testcases/AGENTS.md).

## Validate framework changes

```bash
make build-e2e
(cd e2e && go test ./...)
make impact ENV=cpu CHANGED_FILES='e2e/...'
```

Then run the relevant profile explicitly with
`make verify PROFILE=<profile>`.

## Diagnose a failed run

The runner prints the failing test and writes reports even when the run fails.
With a preserved cluster:

```bash
kubectl get pods --all-namespaces
kubectl get events --all-namespaces --sort-by=.lastTimestamp
kubectl get gateway,httproute --all-namespaces
```

Separate setup failure, test assertion failure, and teardown failure. Keep the
profile only long enough to inspect it, then delete the named Kind cluster:

```bash
make e2e-cleanup E2E_CLUSTER_NAME=semantic-router-e2e
```
