---
title: Streamed ExtProc and immediate responses
description: Run vLLM Semantic Router behind an Envoy-compatible gateway that streams request bodies to ExtProc, including immediate responses to streamed clients.
---

# Streamed ExtProc and immediate responses

This guide explains how to run vLLM Semantic Router behind an Envoy-compatible gateway when request bodies are delivered to ExtProc in streamed mode, and how streamed clients receive Semantic Router immediate responses such as executor, `response_cache` and `fast_response` results.

Use this guide when you need one of the following:

- large OpenAI-compatible request bodies that should not be fully buffered by the gateway before ExtProc sees them;
- agentgateway `FullDuplexStreamed` ExtProc processing;
- Agent Router (formerly Envoy AI Gateway) or raw Envoy `STREAMED` request body processing, or raw Envoy `FULL_DUPLEX_STREAMED`;
- streamed Chat Completions clients (`"stream": true`) that may be short-circuited by Semantic Router before the upstream backend responds.

## How it works

Semantic Router is an Envoy External Processor:

- **Buffered mode.** The gateway sends the full request body in one ExtProc
  message.
- **Streamed mode.** The gateway sends multiple body chunks. Semantic Router's
  streamed body handler accumulates them, applies the same routing and
  mutation pipeline at end-of-stream, then emits one complete mutated request
  body or an immediate response.

Requests that name a concrete model are accumulated the same way as `vllm-sr/auto` requests, and the `streamed_body.max_bytes` and `streamed_body.timeout_sec` limits apply to them. Their chunks are held until end-of-stream because the pipeline can still rewrite the model to the provider's model ID, translate the request to the backend's API format, or add `stream_options.include_usage` to a streamed Chat Completions request.

Each chunk is checked against the remaining `max_bytes` budget before it is
copied into the body buffer; a body exactly at the limit is allowed. If a size
or timeout guard rejects the request, Semantic Router sends one immediate
response (413 or 408), releases the body handler, and ends the ExtProc stream.
Later chunks or trailers cannot resume routing or invoke request-body plugins.

For streamed Chat Completions responses, immediate responses keep OpenAI-compatible behavior:

- executors (`escalate`, `fusion`, `remom`, `ratings` and `workflows`) return `Content-Type: text/event-stream` when the original request has `"stream": true`;
- executor responses report the models called, the algorithm and the iterations in the `looper` member of `x-vsr-trace`;
- non-streaming immediate responses, including many `fast_response` blocks, return a complete JSON response immediately;
- Response API requests are translated back through the Response API layer, so executors run non-streaming internally for those requests.

:::note
"Streamed request body" and "streamed model response" are separate knobs. `request_body_mode: STREAMED` or `requestBodyMode: FullDuplexStreamed` controls how the gateway sends the request body to Semantic Router. The OpenAI request field `"stream": true` controls whether the client expects Server-Sent Events from the final model or immediate response.
:::

## Semantic Router configuration

Enable streamed request body handling in the Semantic Router runtime config. The setting lives under `global.router.streamed_body` in the canonical config.

```yaml
global:
  router:
    streamed_body:
      enabled: true
      max_bytes: 10485760   # reject larger accumulated bodies with 413
      timeout_sec: 30       # reject slow body accumulation with 408
```

Keep `max_bytes` high enough for your largest prompt or multimodal payload. Keep `timeout_sec` greater than the expected upload time between the first body chunk and end-of-stream.

The Router records three series, labeled by `recipe`, to size these guards:

| Metric | Measures | Use it for |
| --- | --- | --- |
| `llm_streamed_body_arrival_seconds` | Upload time, from the first body chunk to end-of-stream | `timeout_sec`: set it above the p99 or maximum over a representative window |
| `llm_streamed_body_bytes` | Accumulated body size | `max_bytes` |
| `llm_streamed_body_chunks` | How many body messages the gateway sent | Seeing how the gateway splits bodies |

For example, the p99 upload time over an hour is
`histogram_quantile(0.99, sum by (le) (rate(llm_streamed_body_arrival_seconds_bucket[1h])))`.
These series are recorded only in STREAMED and FULL_DUPLEX_STREAMED modes,
after the request resolves an entrypoint; requests that name a concrete
backend model use `recipe="unknown"`.

:::note
The 10 MiB and 30-second values above are example guardrails matching the
streaming e2e profile in `e2e/profiles/streaming/values.yaml`, not runtime
defaults or calibrated limits. Omitting either value, or setting it to zero,
disables that guard. The reference `config/config.yaml` uses a smaller 1 MiB
and 15-second policy.
:::

With the Kubernetes Operator, set the same fields under
`spec.config.streamed_body`; the Operator renders them into
`global.router.streamed_body`:

```yaml
spec:
  gateway:
    existingRef:
      name: shared-gateway
      namespace: gateway-system
  config:
    streamed_body:
      enabled: true
      max_bytes: 10485760
      timeout_sec: 30
```

The Operator's standalone mode serves HTTP directly and has no Envoy sidecar.
The `spec.config.streamed_body` setting applies when an existing Gateway
invokes ExtProc in a streamed mode. Raw Envoy deployments must choose their
body-processing mode as described below.

## Agent Router / Envoy Gateway

For Agent Router examples that use `EnvoyPatchPolicy`, change the Semantic Router ExtProc filter from buffered request bodies to streamed request bodies.

```yaml
apiVersion: gateway.envoyproxy.io/v1alpha1
kind: EnvoyPatchPolicy
metadata:
  name: ai-gateway-prepost-extproc-patch-policy
  namespace: default
spec:
  jsonPatches:
  - name: default/semantic-router/http
    operation:
      op: add
      path: /default_filter_chain/filters/0/typed_config/http_filters/0
      value:
        name: semantic-router-extproc
        typedConfig:
          '@type': type.googleapis.com/envoy.extensions.filters.http.ext_proc.v3.ExternalProcessor
          allowModeOverride: true
          grpcService:
            envoyGrpc:
              authority: semantic-router.vllm-semantic-router-system:50051
              clusterName: semantic-router
            timeout: 60s
          messageTimeout: 60s
          processingMode:
            requestHeaderMode: SEND
            requestBodyMode: STREAMED
            requestTrailerMode: SKIP
            responseHeaderMode: SEND
            responseBodyMode: BUFFERED
            responseTrailerMode: SKIP
```

The important fields are:

- `requestBodyMode: STREAMED` so request chunks are sent to ExtProc;
- `allowModeOverride: true` so Semantic Router can request per-route response-body processing changes when needed;
- `messageTimeout` and `grpcService.timeout` large enough for classification and body accumulation.

A complete Kubernetes example is available in `deploy/kubernetes/streaming/aigw-resources/gwapi-resources.yaml`.

## Raw Envoy

If a raw Envoy route table or backend depends on Semantic Router's request
headers, as the configuration `vllm-sr serve` generates does, use
`request_body_mode: BUFFERED` or `FULL_DUPLEX_STREAMED`, not `STREAMED`:

- **Why not `STREAMED`.** In `STREAMED` mode, Envoy passes the request headers
  on as soon as Semantic Router answers them. A body that arrives after that
  answer can still be rewritten, but Envoy no longer applies
  [header mutations](https://www.envoyproxy.io/docs/envoy/latest/api-v3/service/ext_proc/v3/external_processor.proto#envoy-v3-api-field-service-ext-proc-v3-commonresponse-header-mutation)
  to that request.
- **What breaks.** Semantic Router sets the provider credential, the provider
  request path and the `x-vsr-route-model` routing header at end-of-stream,
  so such a request reaches Envoy's default route with its original path and
  the client's own `Authorization` header. Whether a request is affected
  depends on how long its body takes to arrive, so the failures are
  intermittent.
- **What works.** With `request_body_mode: FULL_DUPLEX_STREAMED`,
  `request_trailer_mode: SEND` and `global.router.streamed_body` enabled,
  Envoy applies these header changes, because Semantic Router holds its reply
  to the request headers until the body is routed.

:::caution
Keep that filter's `failure_mode_allow` at its default, `false`. While the
reply is held, a failed ExtProc stream would otherwise let Envoy forward the
request with the client's original headers.
:::

The Agent Router example above routes on `x-ai-eg-model`, which Semantic Router does not set, so its routing does not depend on these header changes.

## agentgateway

agentgateway uses the Gateway API `AgentgatewayPolicy` abstraction rather than raw Envoy `processing_mode` names. For streamed bodies use `FullDuplexStreamed`.

Buffered request bodies remain common in proxy defaults and other deployment
examples. The bundled agentgateway example opts into streaming explicitly in
`deploy/kubernetes/agentgateway/extproc-policy.yaml`; the Helm command in the
[agentgateway installation guide](./agentgateway) explicitly enables
`global.router.streamed_body`. Use both settings together when adopting that
example.

```yaml
apiVersion: agentgateway.dev/v1alpha1
kind: AgentgatewayPolicy
metadata:
  name: semantic-router-extproc
  namespace: agentgateway-system
spec:
  targetRefs:
  - group: gateway.networking.k8s.io
    kind: Gateway
    name: agentgateway-proxy
  traffic:
    extProc:
      backendRef:
        name: semantic-router
        namespace: agentgateway-system
        port: 50051
      processingOptions:
        requestHeaderMode: Send
        requestBodyMode: FullDuplexStreamed
        responseHeaderMode: Send
        responseBodyMode: FullDuplexStreamed
        requestTrailerMode: Send
        responseTrailerMode: Send
        allowModeOverride: true
```

agentgateway does not support a separate `Streamed` request-body mode. Use `FullDuplexStreamed` for streamed request bodies and enable `global.router.streamed_body` in Semantic Router.

To route on `x-vsr-route-model` or another header Semantic Router sets, add `phase: PreRouting` under `traffic`: in the default `PostRouting` phase, agentgateway selects the route before ExtProc runs.

Semantic Router detects the negotiated ExtProc body mode:

- **With `FullDuplexStreamed`,** it buffers intermediate request chunks
  without emitting body replacements, and holds its reply to the request
  headers until the body is routed. It then sends the header reply, carrying
  the routing header mutations, followed by the complete processed request as
  one `StreamedBodyResponse`. When the request has trailers, they mark the end
  of the body and are answered last.
- **With Envoy `STREAMED`,** it keeps the one-response-per-chunk behavior that
  mode requires.

Response bodies follow the negotiated response body mode the same way:

- **With `FullDuplexStreamed` response bodies,** it answers each SSE chunk
  with a `StreamedBodyResponse` as the chunk arrives, so the client receives
  the stream as the model writes it. A chunk larger than 64 KiB goes back as
  several `StreamedBodyResponse` messages. A JSON answer, an error body, or a
  streamed answer that a `response_guard` holds is read whole first: the
  response header reply waits for it and carries the response stage's header
  changes, followed by the body as one `StreamedBodyResponse`. A body read
  whole that is larger than the Router reads, or a held reply that no longer
  fits in one ExtProc message once it is decoded or rewritten, is answered
  with 502, and the answer is not cached, stored, or recorded as delivered.
  A held stream that outgrows the guard's hold limit while it arrives still
  ends under HTTP 200, with the block's message as the answer, as
  `response_guard` describes for streamed answers. When the response has trailers, they mark the end of the
  body and are answered last; Envoy requires `responseTrailerMode: SEND` for
  this mode.
- **With `Buffered` response bodies,** it asks for `STREAMED` on SSE answers
  through `mode_override`. agentgateway does not implement `Streamed`, and
  Envoy ignores every `mode_override` while either body mode is
  `FULL_DUPLEX_STREAMED`, so with those gateways an SSE answer reaches the
  client only once it is complete. Use `FullDuplexStreamed` response bodies to
  stream it.

## Configure an immediate streamed executor response

Executors are the main immediate-response path. A decision whose algorithm is
an executor, with multiple `modelRefs`, can return an immediate ExtProc
response instead of forwarding the original request to one backend.

Example decision fragment:

```yaml
recipes:
  - name: default
    decisions:
      - name: streamed_confidence_route
        description: Escalate code requests when the first model is uncertain.
        priority: 100
        rules:
          operator: AND
          conditions:
            - type: domain
              name: computer science
        modelRefs:
          - model: small-code-model
            use_reasoning: false
          - model: large-code-model
            use_reasoning: false
        algorithm:
          type: escalate
          escalate:
            order: size
            accept:
              # gte is a placeholder; see the Escalate tutorial, "Choose gte".
              confidence: {method: hybrid, gte: 0.72}
```

The `computer science` signal and both provider models must also exist in the
same recipe. See the [Escalate tutorial](../../tutorials/algorithm/looper/escalate.md)
for the complete contract.

When the client sends `"stream": true`, Semantic Router calls the candidate model(s), aggregates the executor's result, and returns an immediate SSE body to the gateway. The client still receives a normal OpenAI-compatible stream:

```bash
curl -N -i http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "vllm-sr/auto",
    "stream": true,
    "messages": [
      {"role": "user", "content": "Write and explain a Python debounce decorator."}
    ],
    "max_tokens": 128
  }'
```

Look for:

- `HTTP/1.1 200 OK`;
- `content-type: text/event-stream`;
- `x-vsr-response-path: looper`;
- SSE events beginning with `data: {"id":"chatcmpl-...","object":"chat.completion.chunk"...}`;
- final `data: [DONE]`.

## Configure a streamed-body safety block

`fast_response` can also short-circuit requests that arrive as streamed body chunks. This is useful for safety decisions such as PII or jailbreak blocking.

```yaml
recipes:
  - name: default
    signals:
      jailbreak:
        - name: streamed_jailbreak
          predicate: {gte: 0.6}
          description: Detect prompt-injection attempts before forwarding.
    decisions:
      - name: streamed_jailbreak_block
        description: Return a policy response for detected prompt injection.
        priority: 1000
        rules:
          operator: AND
          conditions:
            - type: jailbreak
              name: streamed_jailbreak
        modelRefs: []
        plugins:
          - type: fast_response
            configuration:
              message: This request was blocked by policy.
```

With `request_body_mode: STREAMED` or `requestBodyMode: FullDuplexStreamed`, Semantic Router accumulates the body, runs the safety signal at end-of-stream, and returns the configured immediate response without forwarding the request to the backend.

## Verification checklist

1. Confirm the gateway policy/filter is accepted:

   ```bash
   kubectl describe envoypatchpolicy ai-gateway-prepost-extproc-patch-policy -n default
   # or
   kubectl describe agentgatewaypolicy semantic-router-extproc -n agentgateway-system
   ```

2. Confirm Semantic Router has streamed body handling enabled:

   ```bash
   kubectl logs deploy/semantic-router -n vllm-semantic-router-system | grep -i streamed
   ```

3. Send a large or chunked request with `"model": "vllm-sr/auto"` and verify it routes normally.

4. Send a streamed Chat Completions request with `"stream": true` that matches an executor decision and verify SSE output plus, for a caller `global.router.headers.debug` allows, the `looper` member of `x-vsr-trace`.

5. Send a request that matches a `fast_response` decision and verify the backend model is not called.

## Troubleshooting

- **Gateway accepts requests but Semantic Router never sees body chunks**: the ExtProc filter still uses buffered or skipped request body mode. Set Envoy `requestBodyMode: STREAMED` or agentgateway `requestBodyMode: FullDuplexStreamed`.
- **Request fails with 413**: the accumulated body exceeds `global.router.streamed_body.max_bytes`. Compare `max_bytes` with `llm_streamed_body_bytes`, then increase `max_bytes` or reduce request size.
- **Request fails with 408**: body chunks did not finish before `timeout_sec`. Compare `timeout_sec` with the upper quantiles of `llm_streamed_body_arrival_seconds`, then increase `timeout_sec` or investigate client upload speed.
- **Client expected SSE but got JSON**: the OpenAI request did not include `"stream": true`, or the matched path is a non-streaming immediate response. Add `"stream": true` for Chat Completions executor routes and verify the matched decision.
- **agentgateway rejects `Streamed`**: agentgateway supports `FullDuplexStreamed`, not `Streamed`. Use `requestBodyMode: FullDuplexStreamed`.
- **Duplicate or partial upstream request body**: gateway and Semantic Router streamed modes are mismatched. Enable both the gateway streamed request-body mode and Semantic Router `streamed_body.enabled`.
- **Some requests reach the default backend with the client's `Authorization` header**: a raw Envoy filter uses `request_body_mode: STREAMED`. Switch it to `BUFFERED`, or to `FULL_DUPLEX_STREAMED` with `request_trailer_mode: SEND` and `streamed_body` enabled, as described in [Raw Envoy](#raw-envoy).
