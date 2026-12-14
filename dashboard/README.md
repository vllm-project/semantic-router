# Semantic Router Dashboard

The Dashboard is the authenticated control and observability UI for a Semantic
Router deployment. It combines a React frontend with a Go backend that serves
the SPA, stores dashboard state, and proxies Router, Envoy, Grafana,
Prometheus, and Jaeger endpoints.

Use it to:

- complete first-run model and recipe setup;
- inspect, edit, validate, deploy, and roll back Router configuration;
- import and activate Recipe packages;
- test routes in the Playground and inspect the selected path;
- view topology, requests, evaluations, status, logs, metrics, and traces;
- manage security policies, ML selection workflows, and MCP tools when those
  features are enabled.

The sidebar lists Home, Get started and Playground first, then groups pages
under **Routing** (Recipes, Decisions, Signals, Projections, Topology, Config
editor), **Models** (Backend models, Decision models, Model Hub) and
**Observe** (Requests, Evaluations, Status, Logs, Metrics, Traces).
**Settings** is one entry with its own navigation for Router settings,
Integrations, Users & access, and Schema reference. The top bar shows the
breadcrumb and router status, and ⌘K or Ctrl+K opens the command menu. Light
and dark themes follow the operating system, with a toggle. `/` opens Home after
sign-in. [`frontend/src/app/routeManifest.ts`](frontend/src/app/routeManifest.ts)
lists every route and redirects each earlier path, such as `/insights` or
`/config/:section`, to its new location.

Playground starts with the default route advertised by the Router. Named recipe
entrypoints and orchestration aliases remain selectable alongside it; adding a
Fusion route does not change ordinary chat's default. If the Router advertises
only explicit entrypoints, Playground selects the first available entrypoint.

The Dashboard is a control plane, not an inference proxy. Applications should
send inference requests to the Router's listener (to Envoy with
`--gateway extproc`).

## Local development

Start the frontend and backend in separate terminals from the repository root:

```bash
make dashboard-dev-frontend
```

```bash
ROUTER_CONFIG_PATH="$PWD/config/config.yaml" \
TARGET_ROUTER_API_URL=http://127.0.0.1:8080 \
TARGET_ENVOY_URL=http://127.0.0.1:8899 \
DASHBOARD_ALLOWED_ORIGINS=http://127.0.0.1:3001 \
DASHBOARD_ADMIN_EMAIL=admin@example.com \
DASHBOARD_ADMIN_PASSWORD=choose-a-local-password \
DASHBOARD_ADMIN_NAME="Local Admin" \
make dashboard-dev-backend
```

Open `http://127.0.0.1:3001`. Vite proxies backend requests to port `8700`.
The Router and Envoy must be running for live config, status, and Playground
operations.

`DASHBOARD_ALLOWED_ORIGINS` must exactly match the origin in the address bar:
`http://127.0.0.1:3001` and `http://localhost:3001` are different origins, so
include each one you use. Without it, Playground writes fail with `403
Forbidden: request origin is not permitted`. The `DASHBOARD_ADMIN_*` variables
bootstrap the first administrator; without one, sign-in is unavailable until
setup mode is enabled. `TARGET_ENVOY_URL` must point at a reachable inference
endpoint: Playground chat is relayed through it, and a direct `go run main.go`
without that variable fails with the misleading `Router management mutation is
not exposed by the Dashboard` error.

For the complete local stack, use the CLI instead:

```bash
vllm-sr serve --config config/config.yaml
vllm-sr dashboard
```

The current installation and first-run workflow is documented in
[`website/docs/installation/installation.md`](../website/docs/installation/installation.md).

## Build and test

```bash
make dashboard-build
make dashboard-check
make dashboard-test-e2e-evaluation
make dashboard-test-backend
```

The required `Dashboard` CI workflow runs `dashboard-check`, then the sr-bench
and shell navigation browser acceptance target shown above. Both gates are
available locally; run `dashboard-check` before every Dashboard change and the
browser acceptance gate when changing sr-bench UI or workflows, or the shell's
navigation. `dashboard-check` runs, in order:

| Step | What it covers |
| --- | --- |
| `dashboard-lint` | ESLint on the frontend, golangci-lint on the backend |
| `dashboard-type-check` | TypeScript type checking (frontend) |
| `dashboard-test-frontend` | Frontend unit tests |
| `dashboard-test-backend` | Go test inventory and JSON test evidence on `dashboard/backend`, including authentication, ownership forwarding and the sr-bench service proxy |
| `dashboard-go-mod-tidy` | Verifies `go.mod` / `go.sum` are tidy |

The dashboard backend is a **separate Go module**, so `go test ./...` from the
repository root does not cover it. Use `make dashboard-test-backend`, or run
`go test ./...` from `dashboard/backend` directly.

Some backend tests shell out to the `vllm-sr` CLI (for example to regenerate Envoy
config), so they need its Python dependencies importable:

```bash
pip install -e src/vllm-sr
```

Without it, those tests fail with `ModuleNotFoundError`. CI installs the same package.

`dashboard-check` runs plain `go test`. The race detector roughly doubles the
runtime, which is a poor trade on every PR, so it is deliberately **not** in the
always-on gate. Run it locally before pushing concurrency-sensitive work — anything
touching shared state, goroutines, caches, or resolvers:

```bash
cd dashboard/backend && go test ./... -race
```

## Runtime configuration

The backend accepts matching command-line flags for these environment
variables. Defaults are defined in
[`backend/config/config.go`](backend/config/config.go).

| Variable | Purpose |
| --- | --- |
| `DASHBOARD_PORT` | Backend listen port; default `8700`. |
| `DASHBOARD_BIND_ADDRESS` | Address to listen on, such as `127.0.0.1` behind a reverse proxy on the same host; default empty (every interface). |
| `DASHBOARD_BASE_PATH` | Path prefix the dashboard is served under behind a reverse proxy that passes it through, such as `/vllm-sr`; default empty (the root). Every page, asset, API call, redirect and cookie then stays under the prefix, and nothing is answered outside it. One frontend build serves at any prefix. |
| `DASHBOARD_STATIC_DIR` | Built frontend assets. |
| `ROUTER_CONFIG_PATH` | Canonical Router YAML read or updated by config APIs. |
| `DASHBOARD_CONFIG_DIR` | Directory for config versions and related state. |
| `VLLM_SR_CONFIG_BASE_DIR` | Absolute shared asset root for relative tools database paths; defaults to the process working directory. The development launcher sets the repository root and the CLI sets `/app`. |
| `TARGET_ROUTER_API_URL` | Router management API; default `http://localhost:8080`. |
| `TARGET_ROUTER_METRICS_URL` | Router Prometheus endpoint. Without Prometheus, **Models › Decision models** reads the decision calls' latency from it when it answers; their volume, timeouts and answers come from Router Replay. |
| `DASHBOARD_PACKAGED_DATA_DIR` | A directory holding `model-catalog.json` and `builtin-recipes.json`, which a build generates from the vllm-sr package, for an install that runs the Dashboard without that package: Model Hub and the built-in recipes read them when the package does not answer. Default: `data/` beside the binary's directory. |
| `DASHBOARD_DECISION_FORWARD_URL` | A local forward for Playground tests of external decision APIs, for a Dashboard that reaches only the loopback: each test goes to this URL with the deployment's endpoint path and query. Unset, tests go to the endpoints themselves. |
| `DASHBOARD_DECISION_FORWARD_TOKEN_FILE` | A file holding the forward's token, read at each test and sent in `DASHBOARD_DECISION_FORWARD_TOKEN_HEADER` (default `X-VSR-Forward-Token`). |
| `DASHBOARD_DECISION_FORWARD_TOKEN_ENV` | The name of an environment variable holding the forward's token, read at each test, for a forward that shares a token the Dashboard already has. `DASHBOARD_DECISION_FORWARD_TOKEN_FILE` wins when both are set. |
| `TARGET_ENVOY_URL` | Inference endpoint used by Playground and route probes. |
| `TARGET_ROUTING_URL` | Where clients reach routing in a deployment without Envoy; **Status** checks routing access there, says which address it probed, and counts any HTTP answer below 500, a `401` included, as reachable. Unset, Status probes `TARGET_ENVOY_URL` when it is set, and otherwise the first listener the Router config declares: its address, or `127.0.0.1` for a listener on every interface, at its port, over HTTPS when it serves TLS. That last guess holds only when the Dashboard shares the Router's host; in Kubernetes, set `TARGET_ROUTING_URL` or `TARGET_ENVOY_URL` to the Router's Service. In the Dashboard container of a `vllm-sr serve` stack, Status checks `TARGET_ROUTING_URL` when it is set, Envoy's health when the stack runs Envoy, and otherwise `TARGET_ENVOY_URL`; it does not guess from the config's listener there. With no listener and no Envoy, routing access is listed as not configured, which counts toward no Degraded state. |
| `TARGET_GRAFANA_URL` | Optional Grafana base URL. |
| `TARGET_PROMETHEUS_URL` | Optional Prometheus base URL. |
| `TARGET_JAEGER_URL` | Optional Jaeger base URL. |

Feature controls:

| Variable | Purpose |
| --- | --- |
| `DASHBOARD_READONLY` | Hard-disable all config mutation: every state-changing request to a route that needs `config.write` (Router configuration, Recipes and their packages, setup imports, model discovery) answers `403 read_only`, and the config editor opens as a read-only viewer. Dashboard accounts stay manageable. |
| `DASHBOARD_RUNTIME_CONFIG_WRITABLE` | Allow mutation of the mounted runtime config surface. |
| `DASHBOARD_RECIPE_STORE_WRITABLE` | Allow Recipe package import. |
| `DASHBOARD_SETUP_MODE` | Deprecated; still read only to report disagreement on `/api/setup/state`. Setup mode is declared by `setup.mode` in the router config. |
| `DASHBOARD_ALLOWED_ORIGINS` | Comma-separated browser origins permitted for cookie-authenticated writes; default empty (own request origin only). See [Authentication and write safety](#authentication-and-write-safety). |
| `DASHBOARD_PLAYGROUND_CLIENT_KEY_ENVS` | Comma-separated environment variable names the Dashboard may use for protected Playground calls. Inject the key values into the Dashboard process as secrets. |
| `DASHBOARD_JWT_EXPIRY_HOURS` | Session JWT lifetime in hours; default `12`. |
| `DASHBOARD_PLATFORM` | Platform branding, e.g. `rocm` for AMD GPU deployments; default empty. |
| `DASHBOARD_STATUS_DB_PATH` | SQLite path for durable hourly service history. Empty selects `status.sqlite` beside `DASHBOARD_AUTH_DB_PATH`, which is `./data/status.sqlite` with the default auth path. |
| `SR_BENCH_URL` | Server-owned sr-bench service origin; default `http://127.0.0.1:8090`. |
| `SR_BENCH_TOKEN_ENV` | Environment variable containing the service token; default `SR_BENCH_TOKEN`. The browser never receives this token. |
| `MCP_ENABLED` | Enable MCP server and tool management. |

Deployment facts, which have no flags:

| Variable | Purpose |
| --- | --- |
| `VLLM_SR_PUBLIC_BASE_URL` | The address clients use to reach the Router's gateway when it sits behind a proxy or edge, as an `http` or `https` URL without credentials, for example `https://gateway.example.com`. **Get started** shows it in place of the address it derives from the listener port and the host the Dashboard is open at, which is wrong behind a proxy. Empty means unset; an invalid value is ignored with a warning. |
| `VLLM_SR_PUBLIC_REQUIRES_KEY` | `true` when clients of `VLLM_SR_PUBLIC_BASE_URL` must send an API key; **Get started** then puts the key in its snippets. It also does so whenever the listener itself checks client keys. |
| `VLLM_SR_K8S_CONFIGMAP_NAME`, `VLLM_SR_K8S_CONFIGMAP_NAMESPACE` | The ConfigMap that backs the mounted Router config. With both set, the Dashboard saves and reads the config through the Kubernetes API; see [Config on Kubernetes](#config-on-kubernetes). |
| `VLLM_SR_K8S_CONFIGMAP_KEY` | The key that holds the config in that ConfigMap; default `config.yaml`. |
| `KUBERNETES_SERVICE_HOST` | Set in every Kubernetes pod. With it, or the service account's namespace file, Status reports the deployment as Kubernetes rather than Docker. |
| `VLLM_SR_GATEWAY` | `standalone` when the Router serves the listeners itself, with no Envoy in front. Status then lists no Envoy service, `/api/settings` reports `gateway: "standalone"`, and no page or message names Envoy. Unset, the Dashboard assumes Envoy. |
| `VLLM_SR_LOG_SPOOL_DIR` | A directory holding `router.log`, `envoy.log` and `dashboard.log`, such as the bounded log spool `vllm-sr serve` mounts. **Logs** reads it when it is set, and shows no request text, credential or email address: those fields and values are redacted before a line leaves the Dashboard. |
| `VLLM_SR_K8S_ROUTER_LOG_SELECTOR` | Label selector of the Router pods **Logs** reads when no spool is mounted and the Dashboard runs in Kubernetes; default `app=router`. |
| `VLLM_SR_K8S_DASHBOARD_LOG_SELECTOR` | Label selector of the Dashboard pods; default `app=dashboard`. |
| `VLLM_SR_K8S_ENVOY_LOG_SELECTOR` | Label selector of the Envoy pods; unset, Envoy logs are not read from Kubernetes. |
| `VLLM_SR_K8S_LOG_COMPONENTS` | More components **Logs** reads from pods, as comma-separated lowercase names such as `api,worker`; each needs its own `VLLM_SR_K8S_<NAME>_LOG_SELECTOR`, with `-` in the name written `_`. |
| `VLLM_SR_K8S_<NAME>_LOG_CONTAINER` | The container a component's logs come from, for example `VLLM_SR_K8S_ROUTER_LOG_CONTAINER=semantic-router`; default the container named after the component. |
| `VLLM_SR_K8S_KUBECONFIG` | A kubeconfig whose credentials read pod logs in place of the Dashboard's service account, for clusters where it cannot be granted a Role. Mount it from a Secret. |
| `VLLM_SR_K8S_NAMESPACE` | The namespace of the pods **Logs** reads. |

### External decision APIs

A decision deployment the model catalog serves with `provider: systemone` is
an external decision API: the model runtime never runs it, so **Models ›
Decision models** shows its endpoint and what its recent decision calls show
(the share answered, timeouts, and latency when `TARGET_ROUTER_METRICS_URL`
answers) instead of replicas or an engine. Its Monitoring reads the calls
from Router Replay. The Playground lists it under External decision APIs and
sends an admin's test from the Dashboard process to the API itself, so the
Dashboard's host must reach the API, or a local forward set with
`DASHBOARD_DECISION_FORWARD_URL` that passes the test on. For a deployment with `auth.credential:
delegated`, the admin gives the credential for each test; it is sent once and
never stored or logged.

### Config on Kubernetes

On Kubernetes the Router config is a ConfigMap mounted with `subPath`, a file
that never changes in a running pod. With the ConfigMap's name and namespace
set, the Dashboard saves to it through the Kubernetes API and reads the saved
document back from it: the configuration pages, model health and verification
on **Models**, the topology preview and the tools catalog show a saved change
within a few seconds, without a Dashboard restart. The Router and Envoy apply
it when their deployments roll out. A key added to the provider-keys Secret
reaches the Dashboard's environment when its pod restarts. The service
account needs `get` and `update` on that ConfigMap, which the chart's
`rbac.create` grants.

### Logs on Kubernetes

Without a log spool, a Dashboard running in Kubernetes reads recent log lines
of the pods those selectors match through the Kubernetes API, with its own
service account, or with the credentials of the kubeconfig in
`VLLM_SR_K8S_KUBECONFIG` when that is set. It reads the namespace in
`VLLM_SR_K8S_NAMESPACE`, else `VLLM_SR_K8S_CONFIGMAP_NAMESPACE`, else the
kubeconfig context's, else its own. From each pod it reads the container a
component's `_LOG_CONTAINER` variable names, else the container named after
the component, else the pod's first container; a native sidecar (an init
container with `restartPolicy: Always`) counts as a container. Replicas are
merged by timestamp and each line names its pod. Lines pass the same
redaction and size limits as the spool, and the Dashboard still runs no
container runtime. The service account, or the kubeconfig's user, needs this
Role in that namespace, bound to it with a RoleBinding:

```yaml
rules:
  - apiGroups: [""]
    resources: ["pods"]
    verbs: ["list"]
  - apiGroups: [""]
    resources: ["pods/log"]
    verbs: ["get"]
```

Without it, **Logs** names the missing permission.

## sr-bench evaluation

The Evaluations page (**Observe → Evaluations**) is sr-bench 1.0. It uses the
same durable Python service as
`vllm-sr benchmark`; the Go backend authenticates each request and forwards the
user identity. Closing the browser or restarting the Dashboard does not cancel
a run. The benchmark service owns execution, persisted results and cancellation.

`vllm-sr serve` starts an independent core benchmark worker with the Dashboard
image. Its store is `<state-root>/.sr-bench/<stack>/store`; its private service
token is adjacent to that store, outside the Router and Dashboard mounts. The
worker publishes a loopback port, `8090 + port offset`, and receives neither a
Docker socket nor GPU devices. Dashboard/config reloads reuse a matching running
worker. A stopped or changed worker requires explicit reconciliation; `vllm-sr
stop` stops it without deleting its evidence.

Active runs and dataset preparations block an image upgrade. An
unverifiable preparation journal also preserves the running worker for inspection.

The core image does not include every upstream execution environment. For code
and interactive benchmarks, prepare a dedicated worker host with the required
pinned harnesses and sandbox dependencies. `SR_BENCH_URL` selects that external
worker and suppresses local worker creation. Use an origin reachable from the
Dashboard container and the same server-side token for both clients. In local
Dashboard development:

```bash
# Set SR_BENCH_TOKEN to the same private value in both server environments.
vllm-sr benchmark --store ./data/sr-bench serve
SR_BENCH_URL=http://127.0.0.1:8090 make dashboard-dev-backend
```

The standalone service binds loopback by default. Keep the token server-side and use the authenticated
Dashboard origin for browser access. Register operator-owned targets with
`vllm-sr benchmark --store ./data/sr-bench target register --file targets.json`.
Targets contain endpoint and model identities, four token prices, and credential
environment references. The Dashboard selects registered targets; it cannot
redirect their credentials to another endpoint.

Start with **New evaluation** on **Observe → Evaluations**: choose benchmarks, a
smoke, quick, or standard size, targets and limits. **Review plan** reuses
available datasets and automatically prepares missing data and its supported
dependencies. Progress stays in the **New evaluation** sheet; the service
completes accepted preparation jobs even if the page closes. Review the frozen
plan before **Start evaluation**.

**Datasets → Prepare dataset** remains a management entry point. It and
`vllm-sr benchmark dataset prepare` use the same worker, progress and frozen
datasets. Repeat `--benchmark` to prepare a collection in one background job.
Required data preparation packages are installed automatically on the
worker; execution harnesses, sandbox images and model servers are not. Gated
sources require access approval and credentials in the worker environment.
Preparation continues when the page closes and makes no model requests. It
requires Evaluation write permission and is disabled in read-only mode; viewing
its progress only requires Evaluation read permission.
Read-only users can still browse every benchmark and compare smoke, quick and
standard question counts. **Refresh access** retries failed settings reads and
refreshes the current account permissions without starting a download.

The CLI waits for the manifest by default; use `dataset prepare --no-wait` and
`dataset preparations [PREPARATION_ID]` to submit and inspect background work.
`--url` prepares on the selected service. File imports and history selection use
explicit `dataset prepare --local` on the worker host or shared store, not an
implicit upload from a remote CLI.

Existing frozen datasets can also be selected explicitly. Live runs record
capability and usage; dry runs (route previews) record routing diagnostics only.
The **Runs** table filters by status, benchmark, size, type and experiment; an
experiment lists its runs as a sequence: reference, starting recipe, numbered
versions and validation. For finished live runs the table shows the best fully
scored accuracy and recorded cost; the Go backend reads each such report once and
caches a compact per-target summary keyed by the run's last update. Select runs
and choose **Compare**, or open a run and choose **Compare with…**. The run sheet
shows per-target and per-benchmark results, four token buckets, latency, wall
time, failures, routing distributions, case and call evidence, live activity and
the frozen protocol. Comparisons require completed live runs on the same frozen
cases. Unknown costs remain unknown.

Mount the sr-bench store as writable persistent storage. Its SQLite ledger and
run artifacts survive service restarts. Interrupted requests are preserved for
reconciliation and are never resent automatically. Dashboard-owned SQLite paths
remain `DASHBOARD_AUTH_DB_PATH`, `DASHBOARD_WORKFLOW_DB_PATH`, and
`DASHBOARD_CONFIG_PROJECTION_DB_PATH`. Historical Evaluation Plane files are not
imported or deleted by sr-bench.

## Authentication and write safety

Set a stable `DASHBOARD_JWT_SECRET` and provision the first administrator with
`DASHBOARD_ADMIN_EMAIL`, `DASHBOARD_ADMIN_PASSWORD`, and optionally
`DASHBOARD_ADMIN_NAME`. Public web-form bootstrap is disabled by default; only
set `DASHBOARD_ALLOW_OPEN_BOOTSTRAP=true` in a controlled first-run environment.

### Roles and request content

Four roles ship by default: **Admin** (`admin`), **Builder** (`write`),
**Read** (`read`) and **Viewer** (`viewer`). Only admins and builders hold
`requests.content.read`, the right to see what requests carried: prompts,
answers, tool arguments and results, and log or trace lines that may quote
them. The server enforces it on every route that can answer with such text:
Router Replay (records, lists, runs, trajectories) answers everyone else with
that text removed and the record's structure intact; Logs, traces, and
sr-bench cases, calls, results and comparisons refuse them. A viewer only
looks: configuration, routing, topology and Replay's structure, with no
chat, tools, tests, feedback or evaluation.

Every role holds `routing.preview`: a dry-run route preview on Topology, in
the Playground and on Get started shows the signals, decision and model a
prompt would get, and calls no model. A Playground chat and Get started's
test request make a model answer and need `inference.run` (a model probe
needs `evaluation.run`), so a viewer's Playground previews routes only.
Previews are limited to 30 a minute per account and, behind
`DASHBOARD_TRUSTED_PROXIES`, 120 a minute per network.

When the connected Router supports `entrypoints[].client_auth`, a protected
chat model is available in Playground to admins with both `inference.run` and
`playground.protected.run`. The Dashboard uses the first usable `api_key_envs`
reference listed in `DASHBOARD_PLAYGROUND_CLIENT_KEY_ENVS` and provisioned in its
own environment. The key stays on the server. A missing key makes the model
unavailable in Playground. A Router `401` reports a model authorization error
and keeps the Dashboard session signed in.

### Administrator password reset

`POST /api/admin/users/password` requires an `Idempotency-Key` header of 1 to
128 visible ASCII characters. A request without one gets `400`. The new
password hash, the revocation of every session the target holds and the
`user.password` audit row commit in one transaction. The response reports
success only after that commit. The audit row names the actor, the target and
the outcome. It carries the key as its correlation key and never the password
or a hash.

A retry with the same key, user and password replays the first result as
`{"ok":true,"replayed":true}`. It writes no second hash and no second audit
row. The same key with a different password, target or administrator gets
`409`. A retry also gets `409` when the password changed after the first
attempt, as when another reset ran in between. A sign-in or a role change by
itself does not block a replay. The server keeps each key for 24 hours.
After that a retry with the same key counts as a new reset. Retry within that
window and use a new key for a new reset. The Users page keeps one
key per user and password draft until the save succeeds or the sheet closes.

Every retry rechecks the caller first. An administrator demoted after the first
attempt gets `403` on the retry. One whose session was revoked or whose account
was disabled gets `401`.

Resetting your own password ends all your sessions, including the one that sent
the request. Sign in again with the new password. A self-reset that fails with
`401` may or may not have changed the password. Sign in to find out.

### Self-service sign-up

`DASHBOARD_SIGNUP=open` lets people make their own accounts on the login page.
Every such account is a viewer; only an admin can raise its role. Each sign-up
solves a signed, single-use SHA-256 proof of work in the browser (a few
seconds), and sign-ups are limited per network (a /24 of IPv4, a /64 of IPv6)
and in total. No email is sent: the address is an unverified sign-in name, and
a forgotten password is reset by an admin. Sign-in failures are throttled per
email and per network; the per-network count applies only behind `DASHBOARD_TRUSTED_PROXIES`, since without it a Dashboard behind an ingress or gateway sees every client as that proxy. Admins see sign-ups under **Users & access › Sign-ups**,
remove them, and open or close sign-up at runtime, which overrides
`DASHBOARD_SIGNUP` until changed again.

| Variable | Purpose |
| --- | --- |
| `DASHBOARD_SIGNUP` | `open` or `closed` (default). |
| `DASHBOARD_SIGNUP_DOMAINS` | Comma-separated email domains that may sign up, subdomains included; empty allows any. |
| `DASHBOARD_SIGNUP_POW_BITS` | Leading zero bits each sign-up's proof of work needs; default 20 (8 to 28). |
| `DASHBOARD_SIGNUP_PER_NETWORK_HOUR`, `DASHBOARD_SIGNUP_PER_NETWORK_DAY` | Sign-ups from one network an hour and a day; defaults 5 and 20; 0 means no limit. |
| `DASHBOARD_SIGNUP_DAILY_LIMIT` | Sign-ups from everyone in a day; default 500; 0 means no limit. |
| `DASHBOARD_TRUSTED_PROXIES` | Peers whose `X-Forwarded-For` names the client, for the sign-up limits and the per-network sign-in throttle: CIDRs or addresses, `private` (loopback, private, shared and link-local ranges) or `all`. With a list, the client is the nearest entry that is not a trusted peer; with `all`, only the last entry, the one the peer added. Set it behind an ingress or gateway: unset, the client is the connection's peer, so every client behind that proxy shares one network's sign-up budget, and the per-network sign-in throttle is off. |

The network of a sign-up is kept only as a keyed hash, so admins can see that
accounts share a network without the address being stored.

### Single sign-on (OpenID Connect)

The Dashboard can sign people in through an OpenID Connect provider. It is off
until both `DASHBOARD_OIDC_ISSUER` and `DASHBOARD_OIDC_CLIENT_ID` are set; then
the sign-in page shows one **Sign in with _label_** button.

How it works:

- **The flow.** The button opens `/api/auth/oidc/start` under the base path.
  That sends the browser to the provider with the authorization code flow and
  PKCE (S256). The provider returns to `/api/auth/oidc/callback`.
- **No server-side state.** State, nonce and the PKCE verifier travel in a
  sealed, HttpOnly cookie scoped to the callback path, which lives 10 minutes.
- **Verification.** The ID token is checked against the provider's discovery
  document and signing keys; an unknown key ID fetches the keys again. The
  checks are the signature (asymmetric algorithms only), `iss`, `aud` and
  `azp`, `exp`, `iat` and `nbf` within the clock skew, the nonce,
  `email_verified`, and the domain allowlist.
- **Accounts.** The first sign-in creates the account, or links an existing
  account with the same email. Every sign-in sets the role from the role claim,
  so a demotion at the provider takes effect at the next sign-in. A turned-off
  account stays turned off.
- **After sign-in.** The person returns to the page they asked for. Only a path
  inside the Dashboard is accepted; anything else lands on the home page.
- **Audit.** Each outcome is audited as `auth.oidc.<outcome>`: `created`,
  `linked`, `role_synced`, `state`, `denied`, `exchange`, `token`, `email`,
  `domain`, `role`, `disabled`, `unavailable` or `error`. Tokens, codes,
  secrets and email addresses are never logged or audited.

With `DASHBOARD_PASSWORD_LOGIN=off`, the sign-in page has no password form and
no sign-up. Every password endpoint answers 403 `password_login_disabled`: sign
in, sign-up, first-admin registration and invitation acceptance. Password
sign-in can be off only while OIDC is on, and `DASHBOARD_SIGNUP=open` needs it
on.

The settings come from the environment, from a YAML file named by
`DASHBOARD_OIDC_CONFIG_FILE`, or both; a variable wins over the file. Each file
key is the variable name without `DASHBOARD_OIDC_`, in lower case.

| Variable (file key) | Purpose |
| --- | --- |
| `DASHBOARD_OIDC_ISSUER` (`issuer`) | The provider's issuer URL. It must be https, except a loopback host for development. |
| `DASHBOARD_OIDC_CLIENT_ID` (`client_id`) | The client registered for the Dashboard. |
| `DASHBOARD_OIDC_CLIENT_SECRET_FILE` (`client_secret_file`) | A file holding the client secret, sent with `client_secret_basic`. Without one, the client is public and relies on PKCE. |
| `DASHBOARD_OIDC_SCOPES` (`scopes`) | Default `openid email profile`; `openid` is always added. |
| `DASHBOARD_OIDC_REDIRECT_URL` (`redirect_url`) | The exact callback URL registered with the provider, such as `https://example.com/vllm-sr/api/auth/oidc/callback`. Unset, it is built from the request and the base path, using `X-Forwarded-Proto` and `X-Forwarded-Host` only from `DASHBOARD_TRUSTED_PROXIES`. Set it behind a proxy. |
| `DASHBOARD_OIDC_LABEL` (`label`), `DASHBOARD_OIDC_LOGO_URL` (`logo_url`) | The button reads **Sign in with _label_**, with the logo when one is set. |
| `DASHBOARD_OIDC_ROLE_CLAIM` (`role_claim`) | The claim whose value maps to a role. For a list, such as groups, the most privileged mapped role wins. |
| `DASHBOARD_OIDC_ROLE_MAP` (`role_map`) | `value=role` pairs, such as `admin=admin,user=viewer`; roles are `admin`, `write`, `read` and `viewer`. |
| `DASHBOARD_OIDC_DEFAULT_ROLE` (`default_role`) | The role when no mapping matches: default `viewer`, or `none` to refuse the sign-in. |
| `DASHBOARD_OIDC_ALLOWED_DOMAINS` (`allowed_domains`) | Email domains allowed to sign in, subdomains included; empty allows any. |
| `DASHBOARD_OIDC_CLOCK_SKEW` (`clock_skew`) | Tolerance for `exp`, `iat` and `nbf`; default `1m`, at most `10m`. |
| `DASHBOARD_PASSWORD_LOGIN` (`password_login`) | `on` (default) or `off`. |
| `DASHBOARD_SIGNUP` (`signup`) | Self-service password sign-up, as above. |

For example, a Dashboard served under `/vllm-sr` that takes its roles from the
provider and signs in with OIDC only:

```yaml
# DASHBOARD_OIDC_CONFIG_FILE
issuer: https://idp.example.com/oidc
client_id: vllm-sr-dashboard
client_secret_file: /etc/vllm-sr/dashboard-oidc-secret
redirect_url: https://idp.example.com/vllm-sr/api/auth/oidc/callback
label: Example
role_claim: example_role
role_map: {admin: admin, user: viewer}
default_role: none
password_login: false
signup: false
```

To keep local Docker or Podman sessions valid when recreating the stack:

1. Load the same `DASHBOARD_JWT_SECRET` into the host environment before every
   `vllm-sr serve` invocation. Use your existing secret store; do not generate a
   new value on each launch.
2. Keep the Dashboard authentication database on its persistent volume.
3. Start the stack normally. This variable configures Dashboard only; do not
   pass it through `--recipe-env`.

Without a stable key, each Dashboard restart requires users to log in again.
Rotating the key also ends existing sessions, but does not change stored
administrator accounts. If a temporary connection or server error interrupts
session verification, choose **Retry** to reconnect without signing in again.

Writes authenticated by the session cookie must carry an `X-CSRF-Token` header
and a matching `Origin`. The frontend does this on its own. Set
`DASHBOARD_ALLOWED_ORIGINS` to a comma-separated list when the browser's origin
differs from the backend's `Host`, as behind a reverse proxy or the Vite dev
proxy (`http://localhost:3001`, or `http://127.0.0.1:3001` when browsing via
the loopback IP). When unset, the origin check still runs but derives the
allowed origin from the request's `Host` — with Vite rewriting `Host` to the
backend address, the browser's origin no longer matches, so list the frontend
origin explicitly for the local dev setup. The CSRF token is checked as well;
`Authorization: Bearer` requests are exempt from both.

sr-bench APIs are intentionally stricter: they accept browser
requests only when `Origin` exactly matches the request scheme and `Host`.
TLS-terminating proxies must overwrite `X-Forwarded-Proto` with the external
scheme; arbitrary sibling origins never receive credentialed CORS headers.

Read-only mode and the two writable-surface flags are independent. A read-only
ConfigMap, GitOps-owned config, or read-only Recipe store should be reflected in
the matching flag so the UI does not offer operations the runtime cannot
persist.

The Dashboard holds no container runtime: its image has no container CLI, and
`vllm-sr serve` mounts no runtime socket. A saved change the Router hot-reloads
applies at once; one the running containers can't take (the Router answers
`restart_required`, or an extproc stack's generated Envoy config changes) is
recorded beside the runtime config as a pending activation, and the Dashboard
answers "Restart required: run `vllm-sr serve` to apply." The CLI applies it
(`src/vllm-sr/cli/pending_activation.py`). A Recipe activation or deactivation
that needs the containers recreated (new listeners, storage or management API)
is committed the same way and answered `202` with `status: restart_required`;
the Dashboard reads the stack's storage from what `vllm-sr serve` passed it and
never inspects containers.

The Status page (**Observe → Status**) reads the Router's and Envoy's HTTP probes. For a service that
does not answer, it reads the stack's files instead: the runtime config's setup
block (standby), the heartbeat of a `vllm-sr serve` that is starting the stack
(starting), and the pending activation. Logs come from the bounded log spool,
or from the Kubernetes API (see [Logs on Kubernetes](#logs-on-kubernetes)).

`vllm-sr serve` owns the Router management credential the Dashboard uses
(`VLLM_SR_DASHBOARD_RECIPE_TOKEN`) and passes it in the environment; the
Dashboard never writes it down. The entrypoint shares the Recipe store with the
group in `VLLM_SR_RECIPE_STORE_GID`, the CLI user's, so a non-root CLI reads it.
See the [security hardening guide](../website/docs/installation/security-hardening.md)
for the deployment boundary.

## Session contract

Browsers authenticate with the `vsr_session` cookie the backend sets at login,
and with nothing else. It is `HttpOnly`, `SameSite=Lax`, and `Secure` behind
HTTPS, so page script cannot read it and the browser attaches it to same-origin
requests on its own — `fetch`, `EventSource`, `WebSocket`, and iframes alike.
The frontend does not store, copy, or forward it.

- **`?authToken=` is not accepted.** The backend used to read a session token
  from the query string, which put a live credential into reverse-proxy access
  logs, browser history, and the `Referer` header. Any saved link or automation
  still using it now receives `401`; move it to `Authorization: Bearer`.
  Token-shaped query parameters are redacted from the logs the dashboard writes,
  because old links keep arriving for a while.
- **Non-browser clients use `Authorization: Bearer`.** `POST /api/auth/login`
  returns the token in its response body for exactly this case. Bearer requests
  are exempt from the CSRF check described above, since a browser never attaches
  that header by itself.
- **`vsr_csrf` is readable by script on purpose.** The frontend reads it and
  copies the value into `X-CSRF-Token` on every unsafe request
  ([`frontend/src/utils/authFetch.ts`](frontend/src/utils/authFetch.ts)), which
  is why it is not `HttpOnly`. It is not a credential: it authenticates nothing
  on its own, and the server recomputes the expected value from the session id
  inside the session token rather than reading the cookie back, so planting one
  achieves nothing without the session cookie as well.
  The embedded Grafana document loads a same-origin request adapter before its
  application scripts. It performs the same CSRF-cookie echo for Grafana API
  writes (including Prometheus queries); it does not exempt those requests from
  the Dashboard's authentication, origin, CSRF, or permission checks.
- **`SameSite=Lax` is deliberate.** `Strict` would withhold the cookie from
  top-level navigation into the dashboard, so following a link from chat or an
  alert would land on the login page despite a valid session. `Lax` still
  withholds it from cross-site subrequests and form posts, and the CSRF token
  covers what is left.

## Setup mode contract

Setup mode is the dashboard's first-run state. While it is active the UI forces the setup wizard and the **unauthenticated** first-admin bootstrap endpoint (`/api/auth/bootstrap/register`) is open, so what turns it on and off is a security boundary, not a cosmetic flag.

- **`setup.mode` in the router config file declares setup mode, and nothing else does.** It is read live from disk, behind an mtime+size cache, by one resolver (`dashboard/backend/setupmode`). Every surface derives from that single value: the bootstrap gate, `/api/setup/state`, `/api/settings`, and the setup write endpoints (`validate`, `activate`, `import-remote`).
- **What it enables:** the setup wizard, and creation of the first admin without logging in. Both end together.
- **It ends automatically when activation rewrites the config, with no restart.** Activation strips the `setup` block and the resolver's cache is invalidated in the same request, so the bootstrap endpoint closes at the moment setup finishes. Activation restarts the router and Envoy but deliberately not the dashboard, which is why the state must be read live rather than captured at startup.
- **`--setup-mode` / `DASHBOARD_SETUP_MODE` is deprecated and ignored.** It is still read, but only so that a value disagreeing with the config file can be reported: `/api/setup/state` returns a `reason`, and the backend logs one `WARNING` per change (not per request, since the endpoint is unauthenticated). A stale environment value can no longer open bootstrap on its own.
- **An unreadable or unparsable config resolves to "not in setup mode", deliberately.** Failing closed is the only safe posture for something gating unauthenticated admin creation; the resolver never falls back to the legacy flag on an error path. `/api/setup/state` answers `200` with a diagnostic `reason` (rather than a `500` the frontend silently coerced to "not in setup mode") so the condition is visible instead of silent. The reason never contains config file contents.
- **`--allow-open-bootstrap` is a separate, still-supported operator escape hatch.** It is unaffected by setup-mode resolution and has no config-file counterpart. Production should provision the admin via `DASHBOARD_ADMIN_*` rather than enabling it.
- **The `-openclaw*` flags are deprecated and ignored.** OpenClaw was removed. `-openclaw`, `-openclaw-url`, `-openclaw-data` and `-openclaw-token` still parse for this release, so an older manifest keeps starting, and the backend logs one `DEPRECATED` line naming the flags and `OPENCLAW_*` variables it was given. The next release no longer accepts the flags.

## WebSearch rate-limit diagnostics

Authenticated callers with `tools.use` can read the current WebSearch limiter
snapshot from `GET /api/tools/web-search/stats`. The response contains only
aggregate counts and fixed limits: active limiter keys, upstream reservations,
the 60-second rolling window, and the existing per-client and global limits.
`global_requests` counts reservations in the current Dashboard process, not
successful requests or a multi-replica deployment total. The endpoint does not
return identities, IP addresses, client keys, or query content.

## Router contract access

**Settings → Integrations** manages MCP servers and their tools. MCP keeps its
existing read and management permissions.

### Decision models

**Models → Decision models** (`/models/decision`) has three tabs, selected by
`?tab=`: **Deploy**, **Playground**, and **Monitoring**. **Deploy** selects and
deploys the router's decision models. Search and filter the provider catalog by
family or question capability.
Vela controls built-in router intelligence; the default is vela3-fast.
Decision 1.0 and 2.0 are separate custom runtimes for Choice, Score and Noul
questions or decision selectors. Their deployment dialog saves a pinned
declaration and an explicitly selected consumer binding in one canonical config
update. It preserves the Vela default, other bindings and existing runtime tuning.
Saving an unbound declaration does not start a model. Saved configuration,
activation and observed readiness remain separate states. Configuration readers
can inspect the catalog but cannot deploy. **Models → Model Hub** contains the
broader backend model catalog.

The lightweight Decision catalog is generated from the canonical model-runtime
registry and family capabilities without importing ML dependencies. Run
`make decision-runtime-catalog-generate` after changing its source tables;
`make decision-runtime-catalog-check` rejects stale projections in the generated
contract and pre-commit gates. Production frontend builds consume the checked-in
projection without requiring Python or downloading models.

**Monitoring** (`/models/decision?tab=monitoring`) charts runtime traffic,
unsuccessful calls, latency and result-cache behavior using Prometheus samples for each deployment. Select a
time range to inspect trends. Missing samples remain unknown; statistics require
observability read access and aggregate matching deployments across the routers
scraped by Prometheus.

Management reads configuration on entry, explicit refresh, deployment, or an
observed configuration change. Routine polling reads operational state only;
metrics and chart code load on the Monitoring tab. Home identifies Router or
Engine mode.

**Playground** (`/models/decision?tab=playground`) is a System One workspace.
Compose a state and named Choice, Score, Noul, Set or Span questions, then
inspect structured answers or the native request and response. Available question types come from the running model's capabilities.
Viewing the workspace requires `config.read`; running a test requires
`evaluation.run`. Tests run against an already configured deployment and do not
change routing configuration or select a new model.

The Dashboard's `/api/decision-model/capabilities` and
`/api/decision-model/test` endpoints use the Router's
`/api/v1/diagnostics/models/systemone` diagnostic API. When connected to a
standalone Engine, they use that Engine's `/v1/models` and `/v1/systemone` APIs.
The native System One contract remains owned by the model runtime; request
targets come from the connected service rather than a caller-supplied URL.

### Memory

**Observe → Memory** (`/observe/routing-memory`) shows how each
session's routing memory shaped its decisions. It reads the Router's read-only
routing-memory API through the management proxy and needs `replay.read`. The
API serves labels and numbers only; no user or assistant text, and no hash
that points at it, reaches the page.

| Endpoint (under `/api/router`) | Page view |
| --- | --- |
| `GET /api/v1/observability/routing-memory/sessions` | the session list, filtered by `harness` and `min_turns` |
| `GET /api/v1/observability/routing-memory/sessions/{ref}` | one session: summary, timeline, decision anatomy, segment graph and transition Sankey |
| `GET /api/v1/observability/routing-memory/fleet?group_by=harness` | the fleet view: stickiness savings, switching, answer calibration and regret |
| `GET /api/v1/observability/routing-memory/mock` | a deterministic synthetic session for development |

- **Session header and KPI cards.** The harness, the session ref, its recipe,
  window and models, then turns, cost against the counterfactuals, cache
  savings, switches and the decision model's share of answers, each with its
  per-turn series on a fixed scale (0–1 for probabilities, zero to the
  largest value for counts and cost).
- **Timeline.** Every track shares the turn axis: task segments, role and
  type lanes, feedback, answer confidence, cache prefix and warm probability,
  the utility of each action with the chosen one and its hysteresis band, the
  decision (the action, and the session policy's rule when one held it), the
  model and effort, and the cost split. Idle gaps take space, and a gap past
  the held model's cache TTL is marked. A utility line joins only the turns
  that offered its action. Hover a turn for its exact values; click it, or use
  the arrow keys, to open its decision anatomy below.
- **Long sessions.** Past 48 turns the timeline draws a window of turns, and a
  mini-map of every turn moves it (drag it or its edges, click, or focus it
  and use the arrow keys, Page Up/Down, Home/End, `+` and `-`).
- **Playback.** Play, pause, step, 0.5–4× and a scrubber step the selected
  turn through the session, and the decision anatomy follows. Space plays or
  pauses from the timeline.
- **Decision anatomy.** The selected turn's inputs, a waterfall of an
  action's utility (quality, then token, cache, latency, friction and
  hysteresis costs) against the runner-up, the margin over keep (the chosen
  action's utility minus keep's, as the session policy computes it), the
  counterfactual costs and links to the turn's Replay records.
- **Marks and icons.** Harnesses and model vendors show their marks, a model
  the Router configuration serves from an engine run on premises shows an
  on-prem badge, and actions, rules, answer sources, feedback and cache warmth
  have icons beside their labels. The marks come unaltered from
  `@lobehub/icons-static-svg` (MIT); `public/THIRD-PARTY-NOTICES.txt` carries
  the licences.
- **Charts** use colour-blind-safe palettes (Okabe–Ito for actions and costs,
  Paul Tol's for models and segments), and each exports as SVG or PNG. Their
  entrances, the selection, the anatomy and the Sankey's flow move, and none
  of it does with `prefers-reduced-motion`.
- A Router that does not serve the API answers 404, and the page says so; its
  **Preview with sample data** (`?sample=1`) draws a synthetic session and
  fleet, labelled as such.

### Router API reference

**Router API reference** in the top bar's help menu opens the running Router's
Swagger UI (`/api/router/docs`) through the authenticated Dashboard origin. Its companion
proxies are `/api/router/api/v1` and `/api/router/openapi.json`; they expose the
Router's `/api/v1` and `/openapi.json` responses through the existing read-only
management proxy and do not maintain another API definition. Agents should
query the Router endpoints directly and do not depend on the Dashboard.

## Architecture

```text
Browser
  -> React SPA (dashboard/frontend)
  -> Go API and reverse proxy (dashboard/backend)
       -> Router management API
       -> Envoy inference listener
       -> sr-bench service (durable execution and evaluation store)
       -> optional monitoring services
       -> local SQLite and config/Recipe storage
```

- [`frontend/src/app/`](frontend/src/app/) owns routing, authentication gates,
  and the application shell.
- [`frontend/src/pages/`](frontend/src/pages/) owns page orchestration.
- [`backend/router/`](backend/router/) registers public and authenticated API
  routes.
- [`backend/handlers/`](backend/handlers/) implements control-plane workflows.
- [`backend/recipe/`](backend/recipe/) validates and materializes Recipe
  packages.

Keep detailed user workflows in the website and keep this README focused on
developing and operating the Dashboard itself.
