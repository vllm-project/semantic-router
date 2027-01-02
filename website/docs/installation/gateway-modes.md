---
title: Gateway Modes
description: Choose where client traffic enters the Router, standalone or behind an Envoy-based gateway, on the docker and kubernetes targets.
---

# Gateway Modes

Gateway mode chooses where client traffic enters; the target chooses where
the stack runs. These are separate from `--engine`, which serves native
judgment requests without Chat routing. Omitting `--engine` starts Router
mode. See [component architecture](../overview/component-architecture) for
the shared frontend and model runtime.

| Mode | Client traffic enters at | Use it for |
| --- | --- | --- |
| `standalone` (default) | the Router, which serves the OpenAI-compatible API on the config's `listeners` | one host, development, edge, most self-hosting |
| `extproc` | an Envoy-based gateway in front of the Router, which serves ext_proc | Envoy features such as rate limiting, mTLS and advanced route matching, or a gateway you already run |

| Target | `standalone` | `extproc` |
| --- | --- | --- |
| `docker` (default) | the Router container serves the listeners; there is no Envoy container | the Envoy container the CLI starts, in front of the Router, as in earlier releases |
| `kubernetes` | the Router pods serve the listeners, and the Service exposes them | the Router serves ext_proc for your Envoy Gateway, Envoy AI Gateway, Istio or KServe |

```bash
vllm-sr serve                                      # standalone, docker
vllm-sr serve --gateway extproc                    # Envoy in front, docker
vllm-sr serve --target kubernetes --config config.yaml
```

Start with `standalone` unless you need one of the Envoy features above. On
docker, switching is a restart on the active configuration: run
`vllm-sr serve --gateway extproc`, and plain `vllm-sr serve` to come back. In
standalone mode there is no Envoy container, so `vllm-sr logs envoy` and the
`x-envoy-*` response headers belong to `extproc` only.

Both modes run the same routing core, so a request gets the same decision, the
same upstream request and the same response transformations in either. The
[design](../proposals/standalone-mode#differences-from-envoy-mode) lists the few
deliberate differences, such as the `x-envoy-*` headers that only Envoy adds.

The maintained Envoy configurations set `failure_mode_allow: false`. If Envoy
cannot reach the Router's ExtProc service or processing times out, affected
requests fail, including requests to public entrypoints. Monitor ExtProc
availability and latency when deploying this mode.

:::note Upgrading
Earlier releases always put Envoy in front of the Router. Standalone is now the
default; `vllm-sr serve --gateway extproc` restores Envoy ingress.
See the [release note](../release-notes/standalone-mode).
:::

## What a standalone Router does

- **Root URL** — In Router mode, the default listener answers `GET /` and
  `HEAD /` locally with `404 not_found` after any required authentication.
  Neither request reaches a model backend. If you configure `apis`, the
  listener keeps its own 404 for paths it does not serve. Use `GET /v1/models`
  to list models or `POST /v1/chat/completions` for chat.
- **Listeners:** a standalone Router needs at least one, and a config without
  any fails `vllm-sr config validate` as it fails the start. Each entry of
  `listeners` is served with HTTP/1.1 and prior-knowledge HTTP/2 (`h2c` in
  cleartext), matching Envoy's automatic codec. HTTP/1.1 `Upgrade: h2c`
  (`101 Switching Protocols`) is not served; requests carrying `Upgrade: h2c`
  are handled as HTTP/1.1 instead (clients needing HTTP/2 can use
  prior-knowledge HTTP/2 or TLS with ALPN). Its `timeout` bounds reading a
  request, so a client that stops sending its body gets 408, and how long an
  idle connection stays open; it does not bound a response the backend is
  still streaming. A request body is limited to 500 MiB and a listener to
  50,000 connections, the limits of the Envoy template.
- **Client authentication.** Configure [entrypoint Bearer keys](../tutorials/global/entrypoints#protect-an-entrypoint)
  for protected aliases. Both gateways pass the credential to the Router.
  Enforce listener-wide restrictions at the deployment gateway.
- **Model allow-list:** with `models` set, the listener accepts only those
  request models (see [Model allow-list](#model-allow-list)).
- **TLS:** `tls` serves the listener over TLS 1.2 or later, with HTTP/2 or
  HTTP/1.1 negotiated by ALPN. Relative paths are relative to the config file's
  directory. The Router reloads the key pair when its files change, so a renewed
  certificate (a rotated Kubernetes secret, cert-manager) serves new connections
  without a restart; a pair that fails to load leaves the previous one serving.
  `--gateway extproc` does not serve it.

  ```yaml
  listeners:
    - name: https-8443
      address: 0.0.0.0
      port: 8443
      tls:
        cert_file: certs/tls.crt
        key_file: certs/tls.key
  ```

  For automatic renewal with `vllm-sr serve --target docker`, place the
  certificate and key in dedicated directories and list their exact parent
  directories in `VLLM_SR_LISTENER_TLS_DIRS` on the host. Use `:` to separate
  multiple directories on Linux, macOS, and WSL. Relative directory entries
  resolve from the source config's directory.

  ```bash
  VLLM_SR_LISTENER_TLS_DIRS=/etc/vllm-sr/certs:/etc/vllm-sr/keys \
    vllm-sr serve --target docker --gateway standalone --config config.yaml
  ```

  The Router can read the entire contents of each mounted directory. The
  `:z` mount option recursively relabels those directories on SELinux hosts.
  Keep the directories in place and ensure the Router can read the renewed
  files. Files outside the listed directories, certificate or key symlinks,
  and files directly under a filesystem root use per-file mounts. Older Router
  images always use per-file mounts. Restart the stack after an atomic
  replacement of any file on a per-file mount.

- **The edge's trust boundary:** two kinds of client-sent headers never reach
  routing or a backend:
  - identity headers (`x-authz-*`, and the names
    `global.services.authz.identity` sets), unless the listener trusts them
    (see [Identity headers](#identity-headers));
  - proxy-control headers only a trusted proxy may set: `x-envoy-internal` and
    Envoy's retry, timeout and tracing controls, such as
    `x-envoy-max-retries`, `x-envoy-retry-on` and
    `x-envoy-upstream-rq-timeout-ms`. The list is the one Envoy strips from
    external requests.

  Envoy-based layers behind the Router, such as sidecars or gateways in front
  of model servers, obey those controls from the Router. Stripping them keeps
  the Router's reliability policy the one retry and timeout authority.
- **Probes:** `GET /health` answers while the process runs, and `GET /ready` once
  the routing core can take traffic. Prometheus metrics stay on the Router's
  metrics port (9190, `-metrics-port`), on every interface unless
  `-metrics-bind` names one address, such as `127.0.0.1` for scrapes from the
  same host only.
- **Reloads:** the Router reloads its config in place. A change to a listener's
  address, port, timeout or `tls` paths, or a new or removed listener, is
  rejected as `restart_required` until the Router restarts; `apis`
  with their model allow-lists, and identity trust reload in place.
- **Shutdown:** on SIGTERM, `GET /ready` answers 503, the listeners stop
  accepting connections, and every HTTP/2 connection, h2c included, gets a
  GOAWAY. The requests in flight have `global.router.drain_timeout_seconds`
  (25 by default) to finish; see [Draining on shutdown](#draining-on-shutdown).

### Model allow-list

An API's `models` in a listener's `apis` lists the only request `model` values
it accepts there. In this example the public listener accepts only
`vllm-sr/auto`, while the internal listener accepts every model. Both listeners
require a valid entrypoint key for `vllm-sr/auto`.

```yaml
listeners:
  - name: dashboard-internal   # first listener: the Dashboard Playground uses it
    address: 127.0.0.1
    port: 8898
  - name: public
    address: 0.0.0.0
    port: 8899
    apis:
      chat_completions: {models: [vllm-sr/auto]}
      responses: {models: [vllm-sr/auto]}
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    client_auth: {type: bearer_api_key, api_key_envs: [WORKSHOP_KEY]}
```

- Names match exactly (case-sensitive, after trimming the request value), and
  aliases are not expanded: list every name clients may send. Empty or absent,
  the listener accepts every model.
- The allow-list check runs after entrypoint authentication and before any signal, cache or
  decision, on the model the Router parsed for routing. Any other model the
  Router serves, including a provider model that would otherwise pass
  through, gets `403` with `{"error": {"code": "model_not_allowed", ...}}` in
  the client's protocol. A model it serves on no listener gets `404`
  `model_not_found`, as OpenAI SDKs expect. A request without a model gets
  `400 model_required`.
- `GET /v1/models` on the listener lists only the allowed names the catalog
  has.
- The model calls a decision makes in process (Looper and request-graph hops)
  are not client requests and are not restricted, so `vllm-sr/auto` can still
  reach every provider model its decisions name.
- The listener ignores the `x-vsr-skip-processing` opt-out even when
  `global.router.skip_processing.enabled` is on, because a skipped request
  would bypass the check.
- `--gateway extproc` rejects a listener with `models` as unsupported: the
  Envoy listener the CLI generates does not enforce it yet.

### Identity headers

By default a listener drops the identity headers a client sends, because
nothing in front of the Router has authenticated it: anyone could claim any
user. A standalone Router drops them itself; with `--gateway extproc`, the Envoy
listener the CLI generates removes them before any filter or the Router reads
them. Behind an authenticating proxy, or for a trusted application server that
sets the user itself, let the listener keep them:

```yaml
listeners:
  - name: http-8899
    address: 0.0.0.0
    port: 8899
    identity:
      trust_headers: true
      # Optional: keep them only on connections from the proxy's network.
      trusted_peers: ["10.0.0.0/8"]
```

- `trust_headers` keeps the `x-authz-*` headers (`x-authz-user-id`,
  `x-authz-user-groups`, `x-authz-team-id`, `x-authz-tenant-id`) and the names
  `global.services.authz.identity` sets. A standalone Router also keeps the
  `global.services.authz.delegated_credential` header, for Chat and System One
  requests alike; the `--gateway extproc` listener removes a client's copy of
  it either way.
- `trusted_peers` (CIDRs) keeps them only when the connection's peer address is
  in one of the networks; the Router never reads `X-Forwarded-For` for this.
  Empty, every peer of a trusting listener is trusted. Only standalone mode
  checks the peer: `--gateway extproc` refuses `trusted_peers`, so there keep
  `trust_headers` alone, behind a proxy that removes the identity headers
  clients send.
- Each listener decides for its own requests, and a reload applies a change.
  Requests on a listener that doesn't trust identity are anonymous.
- No identity header reaches a model provider, in either mode: the Router and
  the generated Envoy listener remove them from every upstream request.

Memory and router replay record the user of each request. Without a trusting
listener they still load and treat every request as anonymous, and the Router
logs one warning at startup that names them. Replay is named only where a
`router_replay` plugin turns it on, not for the routing record a configuration
without one keeps by default.

### Draining on shutdown

When Kubernetes deletes a pod, it runs the container's `preStop` hook, if any,
then sends the Router SIGTERM, and kills it `terminationGracePeriodSeconds`
after the deletion began. The Router uses that time in three parts:

1. **`preStop`:** the Router still serves while load balancers and the
   Service's endpoints take the pod out of rotation.
2. **The drain:** `GET /ready` answers 503, the listeners close, and the
   requests in flight on every protocol (HTTP/1.1, HTTP/2 over TLS and h2c)
   have `global.router.drain_timeout_seconds` to finish: 25 when it is unset,
   and none for `0`, which leaves the requests in flight only the 5 s below.
   The drain ends as soon as the last of them does.
3. **5 s** for the Router's own resources to retire.

Give the pod a grace period of at least preStop + drain + 5 s, with some
margin: when it runs out, Kubernetes kills the Router whatever it is doing.
The Helm chart's defaults, a 5 s preStop sleep, the 25 s drain and a 40 s
grace period, leave 5 s of margin; a `lifecycle` set in its values replaces
that preStop, and `{}` removes it. Pods created by an older chart have no
preStop hook, so the first upgrade to this chart can still refuse connections
while those pods are replaced; later upgrades are covered. With no preStop,
the 25 s drain fits Kubernetes' 30 s with no margin. For requests that run
longer, such as long generations or agent sessions, raise the drain and the
grace period together. With requests of up to about 100 s, for example:

```yaml
global:
  router:
    drain_timeout_seconds: 120
```

and, in the Helm chart's values:

```yaml
# 10 s preStop + 120 s drain + 5 s, and 15 s of margin
terminationGracePeriodSeconds: 150
lifecycle:
  preStop:
    exec:
      command: ["sleep", "10"]
```

- A drain that ends with requests still in flight logs
  `standalone_drain_incomplete` with how many (`in_flight`); they are cut when
  the Router exits. A drain whose requests all finished logs
  `standalone_drain_completed` with its duration.
- Trace spans still queued after the drain get at most 2 s to reach the
  tracing collector. Spans it has not taken by then, as when nothing answers
  at `global.services.observability.tracing.exporter.endpoint`, are dropped
  with a `tracing_flush_abandoned` warning, so an unreachable collector does
  not hold a stopping Router.
- Only standalone mode honors `drain_timeout_seconds`: behind Envoy, Envoy
  drains the client connections, and a config that sets it fails to load with
  `--gateway extproc`.
- The operator sets neither a grace period nor a `preStop` hook, so its pods
  get Kubernetes' 30 s, which fits the default drain; it does not expose
  `drain_timeout_seconds` yet.
- `vllm-sr serve` stops its Router container with `docker stop --time 40`,
  which fits a drain of up to 35 s.

### What needs `extproc`

Policy that enforces access by a client identity needs an identity source. The
Router refuses it at startup and on reload when no listener sets
`identity.trust_headers`, and the error names that option and
`--gateway extproc`:

- a decision on an `authz` (role binding) signal;
- a rate limit rule that matches `user` or `group`;
- `global.services.authz.providers`, which resolve per-user API keys.

Two setups provide one:

- **Standalone:** set `identity.trust_headers` on a listener behind an
  authenticating proxy.
- **`--gateway extproc`:** run behind a gateway that authenticates clients and
  removes the identity headers they send. The Envoy listener the CLI generates
  authenticates no one, so it too needs `identity.trust_headers` behind an
  authenticating proxy.

Otherwise every request is anonymous, and a role binding refuses the requests
it evaluates.

:::note
Token-bucket rate limiting, mTLS, JWT or OIDC, and advanced route matching are
planned for standalone mode. Until then they need Envoy.
:::

### Listener APIs behind Envoy

In both modes, a listener's `apis` decide which request paths it serves, and the
Router matches them against the path the client sent. With `--gateway extproc`,
it does so when it reads the request headers, before it sets the provider's
path. A Messages client is served by a Chat Completions model, and a path the
listener does not serve answers `404` with the same `detail` as in standalone
mode. An API's `models` allow-list is still served in standalone mode only; see
[Model allow-list](#model-allow-list).

The Router learns the listener from the `x-vsr-listener` request header. The
Envoy listener the CLI generates sets it to the listener's `name` ahead of
ext_proc, replacing any value a client sends, and removes it before the request
goes upstream. An Envoy you configure yourself gets the listener's `apis` only
when a filter ahead of ext_proc sets the header the same way:

```yaml
- name: name-listener
  typed_config:
    "@type": type.googleapis.com/envoy.extensions.filters.http.header_mutation.v3.HeaderMutation
    mutations:
      request_mutations:
      - append:
          header:
            key: x-vsr-listener
            value: claude   # the listener's name in the Router's config
          append_action: OVERWRITE_IF_EXISTS_OR_ADD
```

An API's `prefix` follows the same header: the Router reads a request under the
prefixes of the listener Envoy names, so `/anthropic/v1/messages` is the
Messages API only on the listener that mounts `messages` under `/anthropic`.

Without the header, the Router applies no listener's `apis`, reads a request
under every listener's prefixes, and a client can name a listener itself. A
name the Router's configuration does not have answers `503`. Standalone mode
ignores the header.

The header name is reserved. Configuration rejects `x-vsr-listener` as an
identity header (`global.services.authz.identity.user_id_header` or
`user_groups_header`) and as the delegated credential `header`: the generated
listener removes a client's copy of those headers, which would remove the
listener's name too.

## Targets and platforms

`--platform auto` detects the execution backend on the selected target.
Choose `cpu`, `rocm` or `cuda` explicitly to use `vllm-sr`, `vllm-sr-rocm`
or `vllm-sr-cuda`, respectively.

- **docker:** `rocm` passes the ROCm devices through, and `cuda` the NVIDIA GPUs.
  Use `--device-ids` to select host GPUs for the default model deployment.
  `auto` picks `rocm` only for an AMD GPU the `vllm-sr-rocm` image has code
  for (gfx90a, gfx942, gfx950 and gfx1151). Any other AMD GPU, such as the
  Radeon graphics of most Ryzen laptops, stays on `cpu` unless you pass
  `--platform rocm`.
- **kubernetes:** the generated Helm values set `gateway.mode`, the image
  repository for the platform, and GPU resources (`amd.com/gpu` or
  `nvidia.com/gpu`) for the configured placements. The cluster needs the matching
  device plugin. Use allocation ordinals such as `rocm:0` in YAML; host
  `--device-ids` applies only to Docker. `--target k8s` is the old name of `--target kubernetes`
  and works for this release only.

Without the CLI, the Helm chart takes the same value, `gateway.mode` (default
`standalone`), and the Operator runs the Router standalone unless
`spec.gateway` names a Gateway, which selects extproc. To move a release that
an Envoy-based gateway calls, see
[Upgrade and Rollback](upgrade-rollback#2a-helm-chart-upgrade).

### macOS

On macOS the docker target is CPU only: the built-in models run on the CPU in
the arm64 image, because Apple's virtualization gives Docker's Linux VM no Metal
or GPU compute. `--platform rocm` and `--platform cuda` fail there with a clear
message. GPU support through the host is tracked in
[#4636](https://github.com/vllm-project/semantic-router/issues/4636).

- **Comfortable on the CPU:** vela3-fast, the default decision model (about
  7 GB once loaded), the 307M Vela embedding model, Vela Omni Nano, and the
  Decision 2.0 Kai-0.6B and Eos-0.8B decision models.
- **Larger models:** a model needs about 4 bytes per parameter on the CPU, so a
  2B decision model needs about 8 GB. Raise the memory of Docker's VM (Docker
  Desktop: Settings, Resources) above what the config's models need, or pick a
  smaller model. See [Choose a model](../model-runtime/get-started/choose-a-model).

## Options of `vllm-sr serve`

`vllm-sr serve --help` groups options by deployment target. Router and Engine
run the same instance frontend: `--engine` (`-e`) disables routing at startup;
every invocation without it starts Router mode and retains saved routing. Both retain model
management, Dashboard and the explicitly published System One API.

| Group | Applies to | Options |
| --- | --- | --- |
| Instance and models | docker, kubernetes | `MODEL`, `--engine`, `--revision`, `--data-parallel-size`, `--max-num-seqs`, `--max-num-batched-tokens`, `--batch-window-ms`, `--dtype`, `--enable-shared-context`, `--batch-invariant`, `--platform`, `--image`, `--log-level` |
| Instance configuration | docker, kubernetes | `--config`, `--target`, `--gateway`, `--minimal`, `--readonly`, `--algorithm` |
| Container options | docker | `--image-pull-policy`, `--container-runtime` |
| Docker target | docker | `--router-image`, `--envoy-image` (with `--gateway extproc`), `--dashboard-image`, `--startup-timeout`, `--replace-active-config`, `--recipe-env`, `--device-ids` |
| Kubernetes target | kubernetes | `--namespace`, `--context`, `--profile`, `--chart-dir` |

Multiple models, replica placement, listener ports and API grants use the
canonical config. Model resource flags update the configured default deployment;
MODEL and all resource overrides are optional.

`--container-runtime` (`docker` or `podman`) replaces `--runtime`, which works
for this release only, on `serve`, `status`, `logs`, `stop` and `dashboard`.
