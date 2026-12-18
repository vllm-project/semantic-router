---
title: LiteLLM Gateway
description: Run Semantic Router in front of a LiteLLM proxy so semantic routing selects a logical model and LiteLLM dispatches it to its configured provider.
---

# LiteLLM Gateway

This guide puts Semantic Router in front of a [LiteLLM proxy][litellm-config].
A client calls the Router's OpenAI-compatible listener, Semantic Router selects a
logical model from the request, and LiteLLM maps the model name the Router sends
to the configured provider deployment.

The checked example uses two Router models and two LiteLLM deployments:

| Router model | `provider_model_id` sent to LiteLLM | LiteLLM `model_name` | Example upstream |
| --- | --- | --- | --- |
| `fast-lane` | `sr-fast` | `sr-fast` | A local vLLM server serving `Qwen/Qwen3-8B` |
| `reasoning-lane` | `sr-reasoning` | `sr-reasoning` | OpenAI `gpt-5.4-mini` |

Replace the upstream model IDs with models your endpoints serve. LiteLLM
support for a provider and model is independent of this project.

## Responsibility split

| Component | Owns |
| --- | --- |
| Semantic Router | Matching the recipe and decision, selecting the logical model (`fast-lane` or `reasoning-lane`), applying the route-local response cache, and emitting the `x-vsr-*` response headers. |
| LiteLLM proxy | Authenticating the Router call, mapping each `model_name` (`sr-fast`, `sr-reasoning`) to a provider deployment, holding provider credentials, and any LiteLLM-owned retry, fallback or rate-limit policy. |
| Upstream provider | Serving the configured model and producing the answer. |

The request path is:

```text
client
  -> POST http://localhost:8899/v1/chat/completions
  -> Semantic Router: choose fast-lane or reasoning-lane
  -> POST http://host.docker.internal:4000/v1/chat/completions
     model: sr-fast | sr-reasoning
  -> LiteLLM proxy: model_name -> litellm_params.model
  -> upstream provider endpoint
```

Semantic Router does not store provider credentials. `router.yaml` keeps only
the environment variable name `LITELLM_MASTER_KEY`; LiteLLM reads the provider
keys from its own environment.

## Example files

- Router configuration: [`router.yaml`](/files/litellm-gateway/router.yaml)
- LiteLLM configuration: [`litellm.yaml`](/files/litellm-gateway/litellm.yaml)

`router.yaml` is loaded by the repository's checked-example config test.
`litellm.yaml` is a LiteLLM proxy configuration, not a Semantic Router
configuration.

## Example configuration

### Semantic Router (`router.yaml`)

```yaml title="router.yaml"
version: v0.5
listeners:
  - name: public
    address: 0.0.0.0
    port: 8899
    timeout: 600s
providers:
  defaults:
    model: fast-lane
  models:
    - name: fast-lane
      provider_model_id: sr-fast
      api_format: openai
      backend_refs:
        - name: litellm
          provider: openai-compatible
          endpoint: http://host.docker.internal:4000/v1
          auth:
            api_key_env: LITELLM_MASTER_KEY
    - name: reasoning-lane
      provider_model_id: sr-reasoning
      api_format: openai
      backend_refs:
        - name: litellm
          provider: openai-compatible
          endpoint: http://host.docker.internal:4000/v1
          auth:
            api_key_env: LITELLM_MASTER_KEY
recipes:
  - name: default
    strategy: priority
    signals:
      keywords:
        - name: needs_reasoning
          description: Requests that ask for a proof, derivation, or step-by-step answer.
          operator: OR
          keywords: ["prove", "derive", "theorem", "step by step"]
          case_sensitive: false
    decisions:
      - name: reasoning-route
        description: Route proof and derivation requests to the reasoning lane.
        priority: 200
        rules:
          operator: AND
          conditions:
            - type: keyword
              name: needs_reasoning
        modelRefs:
          - model: reasoning-lane
        plugins:
          - type: response_cache
            configuration:
              enabled: true
              mode: exact
              scope: global
              ttl_seconds: 3600
              request_controls:
                enabled: true
                header: x-vsr-cache-control
                allowed: [bypass, no-cache, no-store, max-age, ttl]
                max_ttl_seconds: 3600
              personalized:
                mode: disabled
      - name: fast-route
        description: Default route for all other requests.
        priority: 100
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: fast-lane
        plugins:
          - type: response_cache
            configuration:
              enabled: true
              mode: exact
              scope: global
              ttl_seconds: 3600
              request_controls:
                enabled: true
                header: x-vsr-cache-control
                allowed: [bypass, no-cache, no-store, max-age, ttl]
                max_ttl_seconds: 3600
              personalized:
                mode: disabled
global:
  stores:
    response_cache:
      backend_type: memory
      max_entries: 1000
      ttl_seconds: 3600
      eviction_policy: lru
```

### LiteLLM (`litellm.yaml`)

```yaml title="litellm.yaml"
model_list:
  - model_name: sr-fast
    litellm_params:
      model: openai/Qwen/Qwen3-8B
      api_base: http://127.0.0.1:8001/v1
      api_key: os.environ/LOCAL_VLLM_API_KEY
  - model_name: sr-reasoning
    litellm_params:
      model: openai/gpt-5.4-mini
      api_key: os.environ/OPENAI_API_KEY

general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
```

## Prerequisites

- The `vllm-sr` CLI with its Docker stack, as in the
  [Quickstart](installation.md).
- A LiteLLM proxy installation that provides the `litellm` command, for example
  `python3 -m pip install 'litellm[proxy]'`, or an existing LiteLLM deployment
  whose endpoint you can reach.
- Two OpenAI-compatible model endpoints that work when called directly. The
  example LiteLLM config expects a local vLLM server at
  `http://127.0.0.1:8001/v1` serving `Qwen/Qwen3-8B`, and an OpenAI API key for
  the reasoning deployment.
- Free local ports `8899` for the Router and `4000` for LiteLLM.
- Network access from the Router container to the LiteLLM host address,
  `host.docker.internal:4000`, on Docker Desktop and on Linux with the CLI's
  host-gateway mapping.

## Step 1: Export provider secrets

The committed YAML contains no secrets. LiteLLM reads provider keys with its
`os.environ/` references, and the Router sends the LiteLLM master key from
`LITELLM_MASTER_KEY`:

```bash
export LITELLM_MASTER_KEY="sk-local-litellm-demo-key"
export LOCAL_VLLM_API_KEY="your-vllm-api-key"
export OPENAI_API_KEY="sk-..."
```

Export these in the shell that starts both processes. `vllm-sr serve` passes
exported environment variables to the Router container. Do not put real keys
in either YAML file or commit them.

## Step 2: Start LiteLLM

Start the proxy with the example config, listening on an interface the Router
container can reach:

```bash
litellm --config litellm.yaml --host 0.0.0.0 --port 4000
```

Binding to `0.0.0.0` is for this local demo; apply host firewall and network
policy as appropriate. Confirm LiteLLM loaded the model aliases and can reach
its upstreams:

```bash
curl -sS http://localhost:4000/v1/models \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY"

curl -sS http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"sr-fast","messages":[{"role":"user","content":"Say hello in one sentence."}]}'
```

If the direct LiteLLM request fails, fix the upstream configuration before
debugging Semantic Router. The example `litellm.yaml` maps `sr-fast` to
`openai/Qwen/Qwen3-8B` at `http://127.0.0.1:8001/v1` and `sr-reasoning` to
`openai/gpt-5.4-mini`.

## Step 3: Validate and start Semantic Router

Save the checked `router.yaml` as `router.yaml`, then validate and serve it:

```bash
vllm-sr config validate --config router.yaml
vllm-sr serve --config router.yaml
```

Wait until the stack is ready (`vllm-sr status`). The Router serves its
OpenAI-compatible listener at `http://localhost:8899` and sends both logical
lanes to `http://host.docker.internal:4000/v1`, which reaches LiteLLM on the
host from inside the Router container.

## Step 4: Verify two routing outcomes

The router config defines one keyword signal and two decisions. Requests that
mention `prove`, `derive`, `theorem` or `step by step` match `reasoning-route`.
All other requests match the catch-all `fast-route`.

### Outcome 1: fast lane

```bash
curl -sS -i http://localhost:8899/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"vllm-sr/auto","messages":[{"role":"user","content":"Say hello in one sentence."}]}'
```

Expected response headers include:

```http
x-vsr-schema-version: 3
x-vsr-response-path: upstream
x-vsr-selected-recipe: default
x-vsr-selected-decision: fast-route
x-vsr-selected-model: fast-lane
```

The response body and its `model` field follow LiteLLM and the upstream
provider, while `x-vsr-selected-model` reports the Router alias `fast-lane`.
Semantic Router forwarded the request to LiteLLM with `model: sr-fast`, and
LiteLLM mapped that alias to its upstream deployment.

### Outcome 2: reasoning lane

```bash
curl -sS -i http://localhost:8899/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"vllm-sr/auto","messages":[{"role":"user","content":"Prove step by step that the sum of angles in a triangle is 180 degrees."}]}'
```

Expected response headers include:

```http
x-vsr-schema-version: 3
x-vsr-response-path: upstream
x-vsr-selected-recipe: default
x-vsr-selected-decision: reasoning-route
x-vsr-selected-model: reasoning-lane
```

This request matched the `needs_reasoning` keyword signal and the higher
priority `reasoning-route` decision. Semantic Router sent `model: sr-reasoning`
to LiteLLM, which mapped it to its reasoning deployment.

`x-vsr-config-version`, response IDs and response text vary by run. Assert on
the routing headers, not on generated content.

## Response-cache behavior

Both decisions enable the `response_cache` plugin in `exact` mode, backed by
the in-memory store in `global.stores.response_cache`. The store is
process-local and does not survive a Router restart.

Send the same fast-lane request again with an identical body:

```bash
curl -sS -i http://localhost:8899/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"vllm-sr/auto","messages":[{"role":"user","content":"Say hello in one sentence."}]}'
```

Expected response headers include:

```http
x-vsr-schema-version: 3
x-vsr-response-path: cache
x-vsr-selected-recipe: default
x-vsr-selected-decision: fast-route
x-vsr-selected-model: fast-lane
```

A cache hit is served by the Router without calling LiteLLM or the upstream
provider. Exact mode matches the same request on the same route and partition;
it does not use embeddings or semantic similarity. TTL is 3600 seconds for the
plugin and store.

To check the request control, send the same request with the cache bypass
directive:

```bash
curl -sS -i http://localhost:8899/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'x-vsr-cache-control: bypass' \
  -d '{"model":"vllm-sr/auto","messages":[{"role":"user","content":"Say hello in one sentence."}]}'
```

Expected `x-vsr-response-path` is `upstream`: `bypass` skips both the cache
lookup and the cache write. `no-cache` skips the lookup but still writes,
`no-store` skips the write but still reads, and `max-age` and `ttl` bound
freshness and write lifetime within `max_ttl_seconds`.

The example sets `scope: global` so anonymous demo requests share the cache.
Cached responses can contain user or tenant data: in a multi-user deployment,
use trusted identity headers and a `user`, `team` or `tenant` scope, and review
TTL, backend security and invalidation. See
[Response Cache](../tutorials/plugin/response-cache.md) for cache modes,
backends and operational controls.

## Configuration notes

- `providers.models[].provider_model_id` is the model sent upstream. Here it
  must match a LiteLLM `model_list[].model_name`, `sr-fast` or `sr-reasoning`.
- `providers.models[].backend_refs[].endpoint` is the LiteLLM API root as seen
  from the Router container, and `auth.api_key_env` names the environment
  variable that holds the LiteLLM master key.
- The Router's `fast-route` uses `rules.conditions: []`, the match-all form,
  and priority 100. `reasoning-route` has priority 200, so a matching keyword
  decision wins under `strategy: priority`.
- In `litellm.yaml`, `openai/` tells LiteLLM to call an OpenAI-compatible
  endpoint, `api_base` is resolved from LiteLLM's own host or container, and
  `os.environ/NAME` keeps each credential out of the file.
- `general_settings.master_key` makes LiteLLM require the bearer key the Router
  sends. Do not use an empty or default key outside a trusted local demo.

## Failure modes and limits

| Symptom | Likely cause and fix |
| --- | --- |
| Router returns a connection error or `502` before an answer | LiteLLM is not reachable at `host.docker.internal:4000`. Start LiteLLM with `--host 0.0.0.0 --port 4000`, check the port, and use the reachable host or service DNS name instead of `localhost` when either process runs in a container. |
| LiteLLM returns `401` to the Router | `LITELLM_MASTER_KEY` was not exported in the environment that started `vllm-sr serve`, or it differs from the key LiteLLM loaded. Export the same value and restart. |
| LiteLLM returns a model-not-found error | The Router `provider_model_id` does not match any LiteLLM `model_name`. Keep `sr-fast` and `sr-reasoning` identical in both files, or update both. |
| LiteLLM returns an upstream `401`, `404`, `429` or `5xx` | The provider deployment is misconfigured or unavailable. Check `litellm_params.model`, `api_base`, provider key and upstream reachability with the direct LiteLLM request in Step 2. |
| Request takes `fast-route` instead of `reasoning-route` | The keyword signal reads the current user message by default and matches the listed literals case-insensitively. A prompt without those words matches the catch-all. Check `x-vsr-selected-decision`. |
| A repeated request does not hit the cache | Exact mode requires the same normalized request, matched decision and partition within the TTL. Streaming and non-streaming requests use separate cache identities. A request naming a concrete model bypasses recipe decisions and their plugins; use `vllm-sr/auto`. |
| A request hits the cache unexpectedly | The same request was already served within the TTL, or another client shared the `scope: global` entry. Use `x-vsr-cache-control: bypass`, change the scope, or lower the TTL. |
| The config fails to load with a removed-field error | The example uses the current `version: v0.5` contract: `signals.keywords`, the `response_cache` plugin and `global.stores.response_cache`. Removed v0.3 names such as `semantic_cache`, `semantic-cache` or flat cache thresholds are rejected; see [Migrate to v0.5](migrate-to-v0-5.md). |
| `x-vsr-schema-version` is absent | Router-owned endpoints such as `GET /v1/models` do not run the routing pipeline. Use a routed inference response such as `POST /v1/chat/completions`. |

Support boundaries:

- This is a single-host, local integration example. It does not configure
  production Kubernetes, high availability, TLS termination, rate limits or
  provider credential management.
- Semantic Router chooses the logical model; LiteLLM may apply its own retries,
  fallbacks or load balancing after that. `x-vsr-selected-model` reports the
  Router's choice, not which upstream deployment LiteLLM ultimately called.
- The example enables exact response caching only, so it needs no embedding
  model for the cache. It makes no claim about model quality or cost savings.
- LiteLLM is an independent project with its own configuration and release
  cycle. The YAML here follows LiteLLM's documented proxy configuration syntax;
  it is not a LiteLLM product commitment. See the
  [LiteLLM YAML reference][litellm-config].
- The configuration targets the repository's current `main` v0.5 contract.
  See [Configuration](configuration.md) for the canonical top-level structure.

[litellm-config]: https://docs.litellm.ai/docs/proxy/configs
