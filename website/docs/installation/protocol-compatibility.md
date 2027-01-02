---
title: Protocol Compatibility Matrix
description: Match client-facing inference APIs to supported backend model protocols and understand cross-protocol feature boundaries.
---

# Protocol Compatibility Matrix

Semantic Router supports three inference wire formats on both sides of the
data plane, the Images API for image generation, and the Speech API for
text-to-speech. A client request is decoded into a protocol-neutral form, routing
policy selects a model, and that model's `api_format` selects the backend codec.
Chat, Responses, Messages and Images responses are translated back to the client's
original format. A Speech response is the backend's audio bytes, forwarded unchanged.

```text
client endpoint -> client codec -> routing -> backend codec -> model endpoint
```

Protocol compatibility is separate from target configuration and deployment
support:

- use [Backend Target Compatibility](backend-target-compatibility) for URLs,
  weights, headers, discovery, and producer preservation; and
- use [Deployment Support](support-matrix) for
  project-maintained stacks, integrations, and hardware profiles.

For client connection settings, virtual model limits, and a tool-loop check,
start with [Connect your agent](agent-harness).

## Client-facing protocols

| Client API | Inference endpoint | Buffered | Streaming | Availability |
| --- | --- | --- | --- | --- |
| OpenAI Chat Completions | `POST /v1/chat/completions` | Supported | Supported | Available on the public inference listener. |
| OpenAI Responses | `POST /v1/responses` | Supported | Supported | Requires `global.services.response_api` and its store to be available. Router-owned object operations are not forwarded to a model backend. |
| Anthropic Messages | `POST /v1/messages` | Supported | Supported | Send the Anthropic request shape and an appropriate `anthropic-version` header. Client authentication remains deployment-specific. |
| OpenAI Images | `POST /v1/images/generations` | Supported | Not supported | Answered only by a decision whose `output` is an image. See [Images API](../api/router#images-api). |
| OpenAI Speech | `POST /v1/audio/speech` | Supported | Not supported | Routed on the input text to a model with `api_format: speech`. The audio bytes are forwarded unchanged. See [Speech API](../api/router#speech-api). |

The public listener also serves `GET /v1/models` and Anthropic's
`POST /v1/messages/count_tokens`, which coding agents use to size a file before
reading it. See the
[Router API](../api/router) for the complete method and path inventory,
Responses object operations, and request examples.

System One is a separate typed API:

- **Endpoints:** `POST /v1/systemone` (alias `/v1/decisions`) and
  `GET /v1/systemone/models`.
- **Availability.** It's available in either startup mode when
  `listeners[].apis.systemone.models` publishes a concrete model. Router mode can
  also publish an explicit native recipe through an `api: systemone`
  entrypoint and a matching listener grant.
- **Not translated.** These typed requests don't use the Chat
  protocol-translation matrix or the Chat model allowlist.

See the [System One quickstart](../model-runtime/get-started/quickstart.md).

## Backend model protocols

Set `api_format` on each `providers.models[]` entry. It describes the wire
contract implemented by that model endpoint, not the provider brand.

| `api_format` | Backend request and response shape | Default upstream path | Notes |
| --- | --- | --- | --- |
| `openai` | OpenAI Chat Completions | `/v1/chat/completions` | Default when `api_format` is omitted. `backend_refs[].chat_path` can override the Chat path. |
| `responses` | OpenAI Responses | `/v1/responses` | The backend itself must implement the Responses wire contract; enabling the Router's Responses service does not add that API to a backend. |
| `anthropic` | Anthropic Messages | `/v1/messages` | Configure provider authentication and required version headers on the backend ref. vLLM serves this API from 0.11.1, so a vLLM backend keeps `provider: vllm`, which sends the bearer token vLLM checks for `--api-key`. |
| `images` | OpenAI Images | `/v1/images/generations` | Generates images only, for a decision whose [output](../tutorials/decision/output) is an image; it never streams. |
| `speech` | OpenAI Speech | `/v1/audio/speech` | Speaks the input text. `stream: true` and `stream_format` are rejected. The response is the backend's audio, not a JSON completion, so response policy, the response cache, token limits and cost estimates do not apply. Request-text checks still run, on `input` only: `instructions`, `ref_text` and the other fields are forwarded unchecked. A model that cannot speak fails closed with `unsupported_capability`. |

These fields are easy to confuse:

- model `api_format` selects the request, response, error, and streaming codec;
- backend-ref `protocol` selects HTTP or HTTPS transport; and
- backend-ref `provider` supplies provider-specific authentication and path
  defaults. It does not prove that the endpoint implements an API format.

For every backend format, a full URL in `endpoint` names the complete upstream
API root. Its path is retained and the protocol operation suffix is appended
exactly once; the protocol's default `/v1` base path is used only when the URL
has no path. `chat_path` applies only to Chat Completions.

With `--gateway extproc`, the generated Envoy cluster for an HTTPS backend
verifies both the server certificate chain and its DNS hostname:

- **One hostname per pool.** The supported Envoy runtime shares its TLS
  context within a cluster, so an HTTPS replica pool must keep one hostname
  and one `tls` block. Use separate model aliases for different HTTPS hosts.
- **No IP literals.** IP-literal HTTPS targets are rejected, instead of
  silently weakening hostname verification.
- **A CA bundle.** A backend's `tls.ca_file`, else
  `providers.defaults.tls.ca_file`, names the bundle its certificate must
  chain to; see [Trust a private CA](backend-target-compatibility#trust-a-private-ca).
  Without either, a custom Envoy image used with `vllm-sr serve` must provide
  the system CA bundle at `/etc/ssl/certs/ca-certificates.crt`. Startup
  validation fails when that trust store is missing, rather than silently
  disabling verification.

### What a warning means

A translation warning says that a client or a backend didn't get something the
other sent, or got it changed. The Router counts it in
`llm_translation_lossy_total`, logs it at debug level, and lists it in the
`x-vsr-warnings` of a buffered reply. A stream has sent its headers before its
own losses are known, so those are only counted and logged, once a reply.

A plain question, its tools and its answer carry no warning, whichever formats
the client and the backend use. The Router doesn't warn of:

- a reply that reaches its client as the backend sent it;
- a field that is `null` or empty, or a request field that asks for what a
  backend does without it, such as `service_tier: auto`;
- what only describes a reply: who served it and how fast, what the request
  had set, how its `usage` splits;
- what a client's library sends for itself, such as Codex CLI's
  `client_metadata`.

### Response fields the Router does not model

Providers and gateways add fields of their own to replies: a gateway's trace
ID or credits, provider metadata, or a field a provider ships before the
Router models it. Any backend can send them, and no setting is needed. These
two backends, one serving the Anthropic Messages format through a gateway and
one serving Chat Completions through a relay, need nothing beyond their
addresses, even when every reply carries a field such as `"credits_used": 7`
inside `usage`:

```yaml
providers:
  models:
    - name: claude-via-gateway
      provider_model_id: example-claude
      api_format: anthropic
      backend_refs:
        - name: gateway
          provider: anthropic-compatible
          endpoint: https://gateway.example.com/anthropic
    - name: gpt-via-relay
      provider_model_id: example-gpt
      api_format: openai
      backend_refs:
        - name: relay
          provider: openai-compatible
          endpoint: https://relay.example.com/v1
```

- A reply, a stream event, or an error body that carries a field its
  `api_format` does not define still succeeds. A client that uses the
  backend's format receives the reply unchanged, field included. A client of
  another format receives the translated reply without the field.
- The translated reply reports each such field that carries a value as
  `dropped`, except one inside `usage`. See
  [What a warning means](#what-a-warning-means).
- Fields the Router models are still validated: their types and values, the
  usage totals, the rule that a streamed usage counter never decreases, and
  the rule that no counter is negative. A field the Router does not model
  never counts toward usage, and the response cache stores the reply without
  it.
- When a Chat Completions reply names its usage counters `input_tokens` and
  `output_tokens`, as some relays in front of Anthropic models do, the Router
  reads them as `prompt_tokens` and `completion_tokens`.
- Router Replay records the model a reply names, and the provider OpenRouter
  names in its `provider` field, in the record's
  `route_diagnostics.upstream.reported`, beside the backend the Router called.
  This changes no client's reply. A provider a gateway names is its claim, not
  proof of where the call ran.
- Error bodies in a provider's own shape are decoded by the backend's
  `provider`: `cloudflare-workers-ai`, `openrouter`, and `snowflake-cortex`.
- A Chat reply that carries `fusion`, `flow`, or `reasoning_mom_responses` is
  refused. These names belong to the Router's own Looper output, so a client
  must not receive a backend's value under them.

This applies to the first attempt and to native fallback, and to buffered,
streamed, and gzip-compressed replies.

### A gateway's charge for a call

A gateway that bills per call can report its charge in the reply's usage as
`total_cost`, such as `"total_cost": 3e-05`, on Chat Completions, Responses
and Messages: in a buffered reply, and in a stream's usage, Chat's final usage
chunk, Responses' `response.completed`, or Messages' `message_start` and
`message_delta`, where the last one stands. The Router reads it as the call's
billed cost:

- `x-vsr-cost` reports it in place of the usage at the model's pricing, and
  `x-vsr-cost-source` says `billed`. Without a charge the usage is priced as
  before, cache reads and writes at their own rates, and the source is
  `priced`. A stream sends its headers before its usage exists, so it carries
  neither header.
- Router Replay records it as the call's `actual_cost`, with
  `cost_accounting.cost_source: billed`. Spend budgets, session telemetry, and
  the `llm_usage` log event count the same figure.
- It is read in the model's `pricing.currency`, USD when the model has no
  pricing.
- A client of any format receives it as `total_cost` in its own usage
  object, so a client that reads a stream's usage finds the charge beside the
  tokens.
- A negative charge is ignored. A Looper answer, whose usage spans several
  calls, takes no billed cost. A response cache hit made no call, so the
  Router counts no cost for it, although the stored reply's usage still shows
  the original call's tokens and charge.

OpenRouter reports its charge on Chat Completions as `cost`, in credits, in a
buffered reply's usage and in a stream's final usage chunk. For a backend whose
`provider` is `openrouter`, Router Replay records that charge beside the call's
cost as `cost_accounting.reported_charge`, with `reported_charge_unit:
credits`. Credits are not the model's currency, so the call's cost stays its
usage at the model's pricing:

- A `cost` of zero is recorded as a charge of zero. A reply without `cost`
  has no charge: `cost_details.upstream_inference_cost`, what OpenRouter paid
  upstream, never stands in for it. A stream that ends before its usage chunk
  has neither a charge nor usage, whatever finish reason it sent.
- Another backend's `cost` has no unit the Router knows, so it is not read.
- The charge prices nothing. Spend budgets, session telemetry and
  `x-vsr-cost` never read it, and clients receive OpenRouter's replies without
  it, as before. A context recovery answer, which the Router rebuilds from two
  calls, records no charge.

A fallback keeps each attempt's cost apart. Each attempt in a fallback
outcome's `execution_record` has its own `cost`, with its `currency` and
`cost_source`, and its own `reported_charge` with `reported_charge_unit`; a
zero stays zero. The attempt whose answer the Router settled has the figures
its record has, even when a response guard then refused that answer or its
stream was cut short. A failed attempt before it keeps the usage and charge
its reply reported, as a refused answer does, but no cost. When it reached a provider,
as a `429` does, its cost is unknown, not zero: the record counts it in
`cost_accounting.unpriced_attempts`, is never fully priced in Replay's coverage
or in the run view, and claims no saving (`baseline_unavailable:
fallback_attempt_unpriced`). A failed attempt that got no reply, because its
connection failed, was reset or timed out, charged nothing and is not counted,
as a request no provider answered is not.

The backend-ref setting `compat_gateway`, also spelled
`openai_compat_gateway`, no longer exists. A configuration that still sets
it:

```yaml
providers:
  models:
    - name: claude-via-gateway
      provider_model_id: example-claude
      api_format: anthropic
      backend_refs:
        - name: gateway
          provider: anthropic-compatible
          endpoint: https://gateway.example.com/anthropic
          compat_gateway: true
```

fails to load with this message. Delete the field:

```text
providers.models[claude-via-gateway].backend_refs[0]: compat_gateway was removed; gateway response fields are accepted by default, so delete it
```

## Client-to-backend matrix

Every client format can route to every backend format. Each cell is covered in
both buffered and streaming mode.

| Client protocol | `openai` backend | `responses` backend | `anthropic` backend |
| --- | --- | --- | --- |
| OpenAI Chat Completions | Supported | Supported through codec translation | Supported through codec translation |
| OpenAI Responses | Supported through codec translation | Supported | Supported through codec translation |
| Anthropic Messages | Supported through codec translation | Supported through codec translation | Supported |

"Supported" means the Router owns the request, response, transport-error, and
streaming translation path. It does not mean every field from one protocol can
be represented by every other protocol, or that every model behind an endpoint
supports the requested capability.

## Feature portability

The Router checks required semantics before encoding a backend request. A
feature that the selected backend format cannot represent fails explicitly
instead of being silently dropped. An optional sampling control is the
exception: it is left out for that backend and reported as `dropped`, so a
model is never passed over for one (see
[Optional sampling controls](#optional-sampling-controls)).

| Semantic feature | Chat Completions | Responses | Messages |
| --- | --- | --- | --- |
| Text, image input, and file input | Supported | Supported | Supported |
| Tools, parallel tool calls, and strict tool schemas | Supported | Supported | Supported |
| Custom (free-form) tools and their calls | Supported | Supported | Not supported |
| Text verbosity (`low`, `medium`, `high`) | Supported | Supported | Not forwarded; reported as `dropped` |
| Strict JSON Schema output | Supported | Supported | Supported |
| Buffered and streaming responses | Supported | Supported | Supported |
| Reasoning content and effort | Supported, signed thinking blocks only with an opt-in | Supported, signed thinking blocks only with an opt-in | Supported |
| Reasoning summary requests (`reasoning.summary`) | Not forwarded, since the backend returns its reasoning without being asked | Supported; reported as `dropped` if the provider uses `chat_template_kwargs` for reasoning controls | Supported as [`thinking.display`](#what-a-client-sees-of-the-reasoning) |
| JSON object mode without a schema | Supported | Supported | Not supported |
| Audio input | Supported | Not supported | Not supported |
| Hosted image-generation lifecycle | Not supported | Supported | Not supported |
| Multiple response candidates (`n` above 1) | Buffered only. A streamed request fails with `stream_multiple_choices` before dispatch, unless `request_params` `max_n: 1` lowers it to one choice. A Looper decision, such as Ratings, fails with the same error only when every model call it makes is refused for this reason. If any call passes this check or fails for a different reason, the decision keeps its own result | Not supported | Not supported |
| Prompt-cache directives | Supported | Not supported | Supported |
| Prompt cache key (`prompt_cache_key`) | Supported | Supported | Not forwarded, since Messages finds a cached prompt by its text |
| Prompt cache retention (`prompt_cache_retention`: `in_memory` or `24h`) | Supported | Supported | Not forwarded; reported as `dropped` |
| Assistant message phase (`input[].phase`: `commentary` or `final_answer`) | Not forwarded, since only OpenAI's models read it | Supported | Not forwarded, since only OpenAI's models read it |
| Reasoning token budget | Supported extension | Not supported | Supported |
| Seed and frequency or presence penalties | Supported | Not forwarded; reported as `dropped` | Not forwarded; reported as `dropped` |
| `top_k` sampling | Supported extension | Not forwarded; reported as `dropped` | Supported for nonnegative values; `-1` (no limit, the Messages default) is not forwarded and is reported as `dropped` |
| `min_p` and repetition penalty | Supported extensions | Not forwarded; reported as `dropped` | Not forwarded; reported as `dropped` |
| Cache salt | Supported extension | Not supported | Not supported |
| Token logit bias (`logit_bias`) | Supported | Not forwarded; reported as `dropped` | Not forwarded; reported as `dropped` |
| Stop sequences | Supported | Not supported | Supported |
| Native response or conversation state fields | Not supported | Supported | Not supported |
| Deferred tool loading (`tools[].defer_loading`) | Not supported; opt-in sends tools in full | Not supported; opt-in sends tools in full | Supported toward `anthropic` backends and, in OpenAI's form, GPTs on `responses` backends; elsewhere opt-in sends tools in full |
| Anthropic server tools, their result blocks and citations | Not supported | Not supported | Supported toward an `anthropic` or `anthropic-compatible` backend |

This table describes codec representation, not model capability. For example,
an OpenAI-compatible server can accept the Chat request shape while rejecting
images or tools for a particular model. Qualify the actual endpoint and model
revision before adding them to a routing pool.

### Images and empty text

Responses requires a detail level on every input image. An image that arrives
without one, as every Messages image and tool-result image does, reaches a
Responses backend with `detail: auto`, the Responses default.

A Chat tool message carries text only. Toward a Chat backend, the images a
tool result holds, as Claude Code's `Read` of a picture or Codex's
`view_image` returns, go in one user message right after the tool messages
that answer the turn, opened with "The tool results above returned these
images."; a tool message whose result held only images says that they follow.
`x-vsr-warnings` reports the move as `approximated` with field
`messages[].content.tool_result.image`. Other media in a tool result, such as
a document, are still refused with `tool_result_media`.

Messages has no image detail level and no document file name. Toward an
`anthropic` backend, an image `detail` other than `auto` and a file `filename`
are omitted, and `x-vsr-warnings` reports each as `dropped`.

When Chat history is translated to an Anthropic Messages backend, empty text
blocks are omitted:

| Chat input | Sent to Messages as |
| --- | --- |
| An assistant's `content: ""` beside `tool_calls` | `content: null` |
| An empty tool result | Its call ID, with `content: []` |
| An empty system prompt | Nothing; it's omitted |
| Non-empty text, including whitespace | The same text |
| A message with only empty text, or an empty text block that carries a cache directive | Nothing; the request is rejected, because removing it would discard a turn or a cache boundary |

### Empty answers

A model can end its turn with nothing to say, which Anthropic answers with
`end_turn` and no content block. The Router passes that on as an empty
completion, buffered or streamed: a Messages client gets `content: []` with
`end_turn`, a Chat Completions client an assistant message with `content: ""`
and `finish_reason: stop`, and a Responses client a `completed` response with
no output. Router Replay records it `completed`, with its usage and cost. A
reply with no output under any other stop, such as a tool call that names no
call, and a stream without its stop reason or its `message_stop`, are still
invalid upstream answers.

A Chat Completions backend can give the same answer as `content: null`, as vLLM
can when it runs with a reasoning or tool parser and the model writes no text.
With `finish_reason` `stop`, `length` or `content_filter`, the Router reads it
as `content: ""`, so a Chat Completions client gets `content: ""`, a Messages
client an empty text block and a Responses client a message with empty text.
With `tool_calls` and no call, it is still an invalid upstream answer.

A Chat Completions backend can also end a stream with
`finish_reason: content_filter` before any answer, while it answers the same
request in full when it isn't streamed, as one gateway does for a whole model
family, some of whose models stream their reasoning first. The Router holds
what such a stream would send its client, its reasoning included, until the
model's first answer: text, a tool call or an image. While it holds a stream,
the client gets an SSE comment (`: keep-alive`) every 15 seconds, so a client
or proxy that gives up a silent response keeps it while the model reasons. A
stream that ends filtered before any answer is sent to the same model again,
unstreamed, and the client, whatever its API, receives that answer as its
stream, with both calls' usage and none of the held reasoning. A stream whose
answer already reached the client is never sent again, so it ends
`content_filter` as the backend ended it.

### Chat request fields the Router refuses

The Router fails closed on a Chat Completions field it can't carry to every
backend: the request gets `400` with the code below and reaches no backend. A
value that asks for nothing a backend wouldn't do without the field is
accepted instead, and the backend receives the request without the field. Of
these, `x-vsr-warnings` reports only `safety_identifier` as `dropped`, since
the provider would have used it. A `null` value counts as no field.

| Field | Code | Accepted |
| --- | --- | --- |
| `audio` | `unsupported_audio` | None |
| `function_call` | `unsupported_function_call` | None |
| `functions` | `unsupported_functions` | None |
| `logprobs` | `unsupported_logprobs` | `false` |
| `modalities` | `unsupported_modalities` | Exactly `["text"]` |
| `moderation` | `unsupported_moderation` | None |
| `prediction` | `unsupported_prediction` | None |
| `prompt_cache_options` | `unsupported_prompt_cache_options` | None |
| `safety_identifier` | `unsupported_safety_identifier` | Any string: an end-user ID for the provider's abuse monitoring, which a backend doesn't use |
| `service_tier` | `unsupported_service_tier` | `"auto"` and `"default"` |
| `top_logprobs` | `unsupported_top_logprobs` | `0` |
| `web_search_options` | `unsupported_web_search_options` | None |
| `messages[].audio`, output audio in replayed history | `unsupported_output_audio` | None |
| `messages[].function_call`, a legacy function call in history | `unsupported_legacy_function_call` | None |
| `messages[].tool_calls[].function.TokenizedArguments` | `unsupported_messages_tool_calls_function_tokenized_arguments` | None |
| A content part the message's role can't hold, such as an image in a system message | `unsupported_content` | None |
| A tool whose `type` is not `function` or `custom` | `unsupported_tool` | None |
| `tool_choice` of type `allowed_tools` | `unsupported_tool_choice` | None |
| A `response_format` other than `text`, `json_object` or `json_schema` | `unsupported_output_format` | None |

A Responses request's `service_tier`, `safety_identifier`, `background: false`
and `top_logprobs: 0` follow the same rule. Any other value of those fields
fails with `unsupported_<field>`, as do its other top-level fields the Router
can't carry: `context_management`, `conversation`, `max_tool_calls`,
`moderation`, `prompt` and `prompt_cache_options`.

`prompt_cache_retention`, a prompt-cache retention hint (`in_memory` or
`24h`), is carried like `prompt_cache_key` in both Chat Completions and
Responses: OpenAI Chat and Responses backends receive it as sent, and an
Anthropic Messages backend gets the request without it and a `dropped`
diagnostic. Any other value fails with `invalid_prompt_cache_retention`.

### The session's name in the provider's cache

A provider spreads a model's calls over many machines, and only the one that
read a prompt has it cached. `prompt_cache_key` keeps the calls of one
conversation together. A Messages client has no such field, and most Chat
clients leave it out, so the Router names their session to `openai` and
`responses` backends itself:

- **The name** is a hash of the user, the session
  [the client names](../api/session-identification#choose-the-identity-you-need)
  and, on a subagent's calls, the agent. Every Router gives the same one, on
  every model, after a new version of the recipe and after a compaction. A
  request that names no session gets none.
- **A client's own key** goes as sent, or as its hash when it is longer than the
  64 characters OpenAI takes.
- **A backend that refuses the field** gets none when the model's
  [`unsupported_capabilities`](#sampling-controls-a-backend-rejects) lists
  `prompt_cache_key`, as `provider: gemini`, `groq` and `nvidia-nim` do by
  themselves. One that refuses it anyway gets the same request once more
  without it, and no name from then on; the log says `prompt_cache_key_refused`.
  Behind Envoy that first request fails, so list the field there.
- **A decision** keeps the name from all its models with
  `request_params.blocked_params: [prompt_cache_key]`.

### The answer after reasoning

A reasoning parser, such as vLLM's `qwen3` parser, splits a model's output at
the closing think tag and keeps the blank line the model writes after it at the
start of the answer. The Router drops the whitespace in front of the first
answer text of a reply that carries reasoning, so a Chat Completions,
Responses, or Messages client reads `Red` and not a blank line and `Red`,
buffered or streamed. A reply without reasoning keeps its text, leading
whitespace included, and the reasoning and tool calls are never changed.

A Messages client of an `anthropic` backend that streams reasoning still gets
the backend's frames as sent, so a separator in front of its answer stays.

### Anthropic Messages clients on other backends

For an Anthropic Messages client using a Chat Completions or Responses
backend:

| Messages control | What happens |
| --- | --- |
| `thinking.type: adaptive` | The backend model's default reasoning behavior applies; `output_config.effort` is kept. |
| `thinking.type: between_tools` | The same as `adaptive`. Only Claude Sonnet 5.5 has this type. A Messages backend whose request keeps the client's reasoning gets it as it came, and any other Claude refuses it. |
| `thinking.display: omitted` | Reasoning is removed from the translated response, including streaming output. An answer whose output limit went to reasoning comes back with no content blocks and the `max_tokens` stop reason, buffered or streamed. |
| `thinking.display: summarized` or `updates` (Claude Code sends these) | A Responses backend is [asked for a summary](#what-a-client-sees-of-the-reasoning), a Chat Completions backend returns its reasoning without being asked, and either comes back as thinking. |
| `thinking.block_binding` | Omitted, since only Anthropic binds thinking to its conversation. `x-vsr-warnings` reports a `dropped` diagnostic for `thinking.block_binding`. |
| `thinking.type: disabled` | Needs a configured reasoning family and an effective backend reasoning-off control. The backend runs with reasoning off whatever the decision chose, and the `reasoning` member of `x-vsr-trace` reads `off`. An `output_config.effort` beside it is left out, since on these APIs an effort is how much to reason. |
| A `context_management` edit `clear_thinking_20251015` with `keep: all` | Omitted, since it has no effect. Edits that would change history are rejected. |
| `cache_control` boundaries, toward a Responses backend | Omitted, since Responses can't represent them. The prompt and tool result still dispatch, and `x-vsr-warnings` reports a `dropped` diagnostic for `cache_control`. |
| `cache_control` boundaries, toward a Chat Completions backend | Kept where the backend reads them: a Claude model, `provider: openrouter` or `dashscope`, and a model that lists `cache_directives` in its `capabilities`. Omitted with the same diagnostic anywhere else, since OpenAI and Mistral refuse a request that has one. A Chat Completions client's own boundaries follow the same rule. |

Other unsupported controls fail with a typed request error.

On every backend, `max_tokens` covers thinking as well as the answer. A
request without `thinking` whose decision turns reasoning on can spend a small
`max_tokens` on thinking and come back without text. With
`providers.defaults.reasoning_min_output_tokens` set, such a request below that
limit reaches the backend with the model's reasoning off; see
[Model reasoning](model-reasoning#turn-reasoning-off-for-small-output-limits).

A stop sequence can also end such a request before any text, because
backends such as vLLM match `stop_sequences` against the thinking as well as
the answer. Such a request that sets `stop_sequences` therefore reaches the
backend with the model's reasoning off; see
[Model reasoning](model-reasoning#turn-reasoning-off-for-requests-with-stop-sequences).

Replies reach these clients in the shape an `anthropic` backend gives them:

- **Thinking signatures.** Every thinking block carries a `signature`, empty
  when the backend gave none. A stream sends it on `content_block_start` and
  ends the block with an empty `signature_delta`. When a later turn sends such
  a block back, the Router accepts it whatever the backend's format.
- **Identifiers.** The message id starts with `msg_` and each tool call id
  with `toolu_`. Both are derived from the backend's ids, so a buffered and a
  streamed reply carry the same ones, and the `tool_result` blocks the client
  sends back pair with their calls.
- **Input usage on `message_start`.** These backends report usage only when
  the answer ends, so a stream's `message_start` reports the Router's estimate
  of the input tokens. The final `message_delta` reports the backend's count.

### Request extension fields

Some backends accept top-level request members their wire contract does not
declare — a vLLM fork may read `vllm_xargs` for an acceleration algorithm,
for example. The Router fails such requests closed: an unmodelled member
would be silently erased by the neutral translation that model selection
and plugins perform, so it is rejected instead of lost.

Listing a member in `global.router.allow_request_extension_fields` changes
that:

- **Captured at ingress.** The Router lifts the member out of the request
  before decoding, bounded by an extension budget, and carries it opaquely
  through routing, model rewrite, and policy plugins.
- **Merged on same-format dispatch.** The backend receives the member with
  its original value; a replayed request keeps the original bytes.
- **Dropped across formats, reported.** Dispatch that translates the
  request to another wire format drops the member with a `dropped`
  diagnostic in `x-vsr-warnings`.
- **Never interpreted.** The Router does not read the member's value, and
  it never influences routing decisions. Every member not listed keeps
  failing closed.

```yaml
global:
  router:
    allow_request_extension_fields:
      - vllm_xargs
```

### System and developer messages inside the conversation

System and developer messages before the first conversation message lead
the request: Chat Completions and Responses backends receive them first, and
a Messages backend receives them in `system`. A later one stays where the
client put it, whichever client protocol sent it. Claude Code inserts one
for its environment section and its file-change notices, and Chat and
Responses clients send one when an instruction changes during a session.

- Chat Completions and Responses backends receive it as a system or
  developer message in the same place.
- A Messages backend receives it as a system message in the same place.
- A system or developer message between a tool call and its output moves
  after the output for a Chat Completions or Messages backend, whichever
  client protocol sent it. This also applies to same-format requests. The
  backend needs the output right after the call. `x-vsr-warnings` reports an
  `approximated` diagnostic for `input` on Responses clients and `messages`
  on Chat or Messages clients. A Responses backend keeps the original order
  unless `messages[].role` converts the instruction to user text; that
  projection moves it after the output and reports both diagnostics.
- Empty instruction text creates no user turn under `messages[].role`.
  Chat and Responses clients' empty instructions are omitted for Messages
  backends, just like empty top-level instructions. A per-message
  `output_config.effort` control is retained. Instructions omitted by
  `messages[].role` produce no placement warning. Re-encoding a Messages
  request with no messages left fails with `anthropic_messages_required`.

For templates that accept one system message, only first, see
[System messages a chat template refuses](#system-messages-a-chat-template-refuses).

### Files a model can't read

A model whose declared capabilities leave out `file_input` can't receive a
file, so a request that holds one fails with `unsupported_capability`. That
matters for coding agents: an agent that reads a PDF returns it as a document
in a tool result, and every later call of the session resends it.

Listing `content.file` in `global.router.allow_lossy_translation` changes
that:

- **Each file becomes a note.** Such a model receives a short note saying the
  file wasn't sent, so the agent can read it another way.
- **Reported.** `x-vsr-warnings` reports a `dropped` diagnostic for
  `content.file`.
- **Capable models are unaffected.** A model that declares `file_input`, or
  declares no capabilities, still receives the file.

### Images a model can't read

A coding agent opens a picture with a tool of its own, such as Codex's
`view_image`, and resends it with every later call of the session. When no
model of the decision declares `vision` or `image_input`, or the client names a
model that doesn't, the model receives a line of text in place of each image:
that it was left out, and to go on without it. This needs no setting.

- **Reported.** `x-vsr-warnings` reports a `dropped` diagnostic for
  `content.image`.
- **An image the user sends just now** is refused with `unsupported_capability`,
  because the user can act on that. It is one in the user's newest message, when
  the request ends with that message. The next message goes through, with the
  line in the image's place.
- **A model that reads images comes first.** When the decision has one, the
  request goes there with its images. The others are the last candidates of the
  decision's [fallback](model-configuration#fall-back-to-another-model), for when that one
  fails.
- **A model that declares no capabilities** still receives the image.

### How many tools a request may declare

A request may declare up to 512 tools by default. One that declares more is
refused before routing with HTTP 400, code `tools_limit`, and a message that
names the count and the limit, such as `tool limit exceeded: the request
declares 600 tools, and the Router accepts at most 512`.

- **The Router's limit.** `global.router.max_tools_per_request` sets it, up to
  4096. The default is the fewest tools a major provider takes: Gemini on
  Vertex AI takes at most 512 function declarations, while OpenAI's and
  Anthropic's APIs take more.
- **A model's limit.** `providers.models[].max_tools` declares the most tools
  that model's backends accept, such as `512` for a Gemini model when the
  Router admits more. Auto routing passes the model over for a request that
  declares more and picks a decision candidate that takes them. When no
  candidate does, or the request names the model, the client gets the same
  400 with the model's limit, such as `tool limit exceeded: the request
  declares 600 tools, and model "gemini-flash" accepts at most 512`.

```yaml
global:
  router:
    max_tools_per_request: 1024
providers:
  models:
    - name: gemini-flash
      max_tools: 512
```

### Deferred tool loading

A Messages client can change its request in the middle of a conversation
without touching its start, which keeps the prompt cache and the model's earlier
thinking valid:

- **`tools[].defer_loading`** declares a tool that the model doesn't see yet. A
  `tool_reference` in the result of a tool search shows it to the model.
- **`tool_addition` and `tool_removal`** blocks in a `role: "system"` message
  offer a tool, by name or with its definition, or take one back.
- **`clear_at: next_user_message`** ends a system message with the user's next
  message.

Claude Code uses the first two for its tool search and for MCP servers that
connect late.

**A backend that takes them** gets them as the client sent them. That is
`provider: anthropic`. For a gateway in front of Claude, say what it takes in the
`capabilities` of the model:

- `deferred_tools`: `defer_loading` and `tool_reference`. They need no beta header.
- `mid_conversation_changes`: those, `tool_addition`, `tool_removal` and `clear_at`.
  Anthropic refuses the tool changes without their beta header, so the gateway has
  to pass on the client's `anthropic-beta`.

**A GPT on the Responses API** gets a tool that waits where the conversation first
names it: in an `additional_tools` item behind the result of the search, or behind
the message that offers or defines it. A tool that nothing has named yet isn't sent.
So the tool list stays the same, the cached prompt with it, and nobody has to accept
a loss. This goes for GPT-5.6 and later on `provider: openai`. For a gateway, list
`additional_tools` in the model's `capabilities`, but not for GPT-5 or a GPT-5 Codex
model: these take the item and refuse the next request, in which the call of such a
tool has no namespace. A tool that is taken back leaves the list, which has the
prompt read anew once.

**Any other backend** gets the tools the model can call at that point, each in
full: tools added in the conversation behind the declared ones, a new definition
in place of an earlier one, removed tools not at all. Sending deferred tools in
full costs the context that deferring saves, so it needs the operator's consent:

- **Without it,** the Router rejects a request with `defer_loading` with
  `unsupported_tools_defer_loading`. If no model of the configuration takes
  deferred tools, it does so before routing. Claude Code then retries without
  the field and sends every tool definition on every call.
- **With `tools.defer_loading` in `global.router.allow_lossy_translation`,** tool
  search stays on. A `tool_reference` reaches the backend as the tool's name, and
  `x-vsr-warnings` reports a `dropped` diagnostic for `tools.defer_loading`.

A backend that can't end a system message keeps it in force, and
`x-vsr-warnings` reports an `approximated` diagnostic for
`messages[].clear_at`.

A Responses client's `defer_loading` always needs the opt-in.

### Thinking whose prefix changed

Claude Opus 5.6, Sonnet 5.6 and Fable 5.2 refuse a thinking block when the
system prompt, the tools or an earlier message isn't what it was when the block
was written. A client can ask Anthropic to leave such blocks out with
`thinking.block_binding.prefix_mismatch_behavior: drop_block` and the beta
header `thinking-binding-controls-2026-08-01`, as OpenCode does for these
models. The Router carries both to Anthropic's own API (`provider: anthropic`)
and to a model that lists `thinking_block_binding` in its `capabilities`. A
gateway can refuse a request that has the field, so any other Messages backend
gets the request without it, and `x-vsr-warnings` reports a `dropped` diagnostic
for `thinking.block_binding`. See Anthropic's page on
[prefix checks](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks).

When a backend refuses a thinking block for this reason, the Router sends the
request to the same model once more, without the refused thinking and all
thinking after it. It leaves the same blocks out of the session's later
requests. Tool calls and their results stay.

- **Reported.** `x-vsr-warnings` has `thinking_left_out` with the number of
  blocks and the part that changed: `system`, `tools`, `messages` or `unknown`.
  On the session's later answers it has `remembered` in place of the part.
  `llm_thinking_left_out_total` counts the refusals.
- **Not a fallback.** It needs no configuration and uses up no fallback
  attempt. If the second try fails, the client gets that failure.
- **Up to the client.** A client that sends `prefix_mismatch_behavior: error`
  gets the refusal.
- **Behind Envoy.** The refusal reaches the client, and the session's next
  request goes to the backend without the thinking it had.

### Encrypted reasoning a backend can't read

A GPT's encrypted reasoning can be read only where it was written. A gateway that
spreads a model over OpenAI and Amazon Bedrock, or a client that brings its session
from elsewhere, can send a backend some that it can't read. The backend answers with
a `400`, such as `invalid_encrypted_content`, and would do so for every later request
of the session.

The Router sends such a request to the same model once more without encrypted
reasoning, and leaves the same items out of the conversation's later requests. What
the model writes from then on comes back to it. All else is as for
[thinking whose prefix changed](#thinking-whose-prefix-changed), and
`thinking_left_out` names `provider` as the part that changed.

### Item ids and a gateway's deployments

The items of a GPT's reply have ids, such as `msg_…`, `rs_…` and `fc_…`, and come back
with the conversation. A gateway in front of many deployments can take a conversation to
the one that its ids come from. When that one is slow, every later step is. When it is
away, or doesn't have the GPT that the session goes on with, the gateway answers this
request and every later one with a `503` that the conversation's pinned deployment is
unavailable.

A backend that gets the whole conversation needs no id: it reads an item, encrypted
reasoning included, by what the item holds. So the ids stay behind, and any deployment
can answer, for:

- a Chat or a Messages client, which sends the whole conversation each time;
- a Responses client with `store: false`, as Codex sends it.

**When a Responses client has the provider store its conversation,** with `store: true` or
without `store`, an id goes to the model that gave it, and another model gets the same
items without. An id that the Router doesn't know, as in a session from elsewhere, goes
along. If the gateway then refuses the request, the Router sends it once more without
any, leaves the same ids out of the session's later requests, and logs
`item_ids_left_out`.

Hosted tool calls, generated images and reasoning that isn't encrypted always keep
their ids, which the API requires.

### Auto mode's classifier context

Claude Code in auto mode sends a top-level `safeguards` array for Anthropic's
server-side classifier review. The Router carries it unchanged to a Messages
backend. A Chat or Responses backend has no use for it, so the Router leaves it
out and `x-vsr-warnings` reports a `dropped` diagnostic for `safeguards`. The
array holds Claude Code's working directory, permission rules and git state, so
on a decision with the `masking` plugin its string values are masked like a
structured tool result's, and an array that will not decode refuses the request.

### Anthropic server tools

A Messages tool with a `type`, such as `web_search_20250305`,
`web_fetch_20250910` or `code_execution_20250825`, is one Anthropic defines,
and the server tools among them run on Anthropic's side. Claude Code's
WebSearch sends `web_search_20250305` in a request of its own. The Router has
no neutral form for these tools, so it carries every typed tool as written,
including those a client runs, such as `bash_20250124`, whose calls come back
as ordinary `tool_use` blocks:

- **Toward Anthropic.** A Messages backend whose `provider` is `anthropic` or
  `anthropic-compatible` receives the tool definitions unchanged, and the
  `server_tool_use` and `*_tool_result` blocks and the citations on text that
  a client sends back in later turns. Its reply, buffered or streamed,
  reaches a Messages client with every block and citation, and a reply the
  Router passes through as sent keeps Anthropic's `usage.server_tool_use`
  counts.
- **Toward any other backend.** A Chat Completions or Responses backend, or a
  Messages backend with another provider, such as `vllm`, cannot run the
  tool. The exception is web search, which a Responses backend that runs
  OpenAI's receives as that tool (see
  [Web search across vendors](#web-search-across-vendors)). A request that
  declares any other server tool is refused before it is sent, with HTTP 400
  and the code `unsupported_server_tool`, for example `Anthropic tool
  "web_fetch" (web_fetch_20250910) runs only on an Anthropic backend, and
  model "qwen-chat" is served by provider vllm over openai.chat.v1`. Selection
  and fallback pass over such a model when the decision has one that runs the
  tool, and a decision with none returns the refusal. Router Replay records it
  as `request_rejected` with the status the client got.
- **History on another backend.** A later turn that declares no server tool
  but carries the blocks an earlier one left can still go to any backend.
  The Router leaves out the calls and results, whose search results Anthropic
  encrypts, keeps the text that cites them without its citations, and
  `x-vsr-warnings` reports a `dropped` diagnostic for `content.server_tool`.
- **Masking.** On a decision with the `masking` plugin, the string values of
  these blocks and citations are masked like a structured tool result's.
- **Cost.** The Router prices the tokens Anthropic reports, which include the
  search results a turn reads. It does not price Anthropic's fee per search,
  $10 per 1,000 web searches on the Claude API on 2026-11-17, or code
  execution time: `pricing` has no per-request rate, so neither enters a
  call's cost in Router Replay or a spend budget.

The request field `container`, which picks up a code execution container
again, stays unsupported, so each request starts in a new one.

### OpenAI hosted web search

Codex declares OpenAI's hosted `web_search` tool (`web_search_preview` in
older clients) on every Responses call, unless its `web_search` setting is
`disabled`. The tool runs on OpenAI's side:

- **Toward a backend that runs it.** That's a Responses backend whose
  `provider` is `openai`, or whose model lists `server_tools` in its
  `capabilities`, as a gateway in front of OpenAI's models can. It receives
  the tool as the client sent it. Its `web_search_call` items, with each
  search's query, reach the client as the backend wrote them, buffered or
  streamed: the item's added and done events and its
  `response.web_search_call.in_progress`, `searching` and `completed`
  progress, in OpenAI's order. The answer's `url_citation` annotations come
  with it. The `web_search_call` items a client sends back in later turns
  reach such a backend with the encrypted reasoning that produced them, when
  it receives that reasoning: an OpenAI-hosted backend, or one whose model
  lists `reasoning_continuity` (see [Codex CLI](#codex-cli)). Otherwise
  they're left out and the answer stays. A response kept for
  `previous_response_id` keeps them.
- **Toward a Messages backend of an Anthropic provider.** It receives the
  tool as Anthropic's web search (see
  [Web search across vendors](#web-search-across-vendors)).
- **Toward any other backend.** The request is refused before it is sent,
  with HTTP 400 and the code `unsupported_tool`, which names the setting
  below. Selection and fallback pass over such a backend when the decision
  has one that runs the tool.

Listing `tools.web_search` in `global.router.allow_lossy_translation` keeps a
client working on a backend that runs neither vendor's web search, such as a
Gemini model on Chat Completions. The setting covers Anthropic's web search
too:

- **The decision's order stands.** Selection never passes a model over for a
  tool a turn merely carries, as every Codex call carries web search: whether
  the turn searches is the model's choice, made mid-answer. The model the
  decision chooses answers, with the tool in the form it runs, or without it.
- **Without the tool.** The request reaches that backend without the web
  search tool, and without the searches of earlier turns, so the model
  answers without searching. Its other tools stay.
- **Reported.** `x-vsr-warnings` reports a `dropped` diagnostic for
  `tools.web_search`.
- **Never for a search call.** A request made for the search is never sent
  without it (see
  [A search call goes to a model that runs it](#a-search-call-goes-to-a-model-that-runs-it)).

### A search call goes to a model that runs it

A request made for a hosted tool goes to a model of its decision that runs
the tool, as written or as the other vendor's web search, and is never
answered by a model without it, since its answer would be made up. Such a request's
only tools are hosted, as in Claude Code's WebSearch call, or its
`tool_choice` forces one:

- **Capable first.** Selection and fallback consider only the decision's
  candidates that run the tool, in the decision's order.
- **Reported.** `x-vsr-warnings` names each candidate passed over, for
  example `passed_over;model="gemma-4-31b";field="tools.web_search";reason="runs no web search (web_search_20250305), which claude-haiku-5-5 runs"`,
  and the Replay record lists them in `route_diagnostics.passed_over`. No
  model is called for a candidate passed over, so it counts as no failure for
  its backend's circuit breaker or the session's failover.
- **A hosted tool executor when none runs it.** The request goes to the
  first model of the decision's `hosted_tool_executors` that runs the tool,
  as written or as the other vendor's web search, and passes the checks a
  candidate passes. The executors after it are its fallback chain, when the
  decision's fallback is on. Its answer reaches the client in the client's
  own protocol, as a candidate's would. `x-vsr-warnings` names the executor
  and why in a `hosted_tool_executor` member, for example
  `hosted_tool_executor;model="claude-haiku-5-5";reason="no model of decision \"gemini-only\" runs the request's web search (web_search_20250305)"`,
  beside each `passed_over` candidate. The Replay record has the same in
  `route_diagnostics.hosted_tool_executor`, and its selected model is the
  one that answered. The executor answers the call, not the session: it
  never becomes the session's model.
- **Answered as unavailable when nothing runs it.** With no executor that
  runs it either, the Router calls no model and answers with a successful
  response in the client's own protocol, as a search that ran and failed:
  for a Messages client, a `server_tool_use` block and a
  `web_search_tool_result` whose content is a `web_search_tool_result_error`
  with `error_code` `unavailable`; for a Responses client, a
  `web_search_call` whose `status` is `failed`; then a short text saying web
  search isn't available, buffered or streamed. `x-vsr-response-path` is
  `search_unavailable`, and `x-vsr-warnings` names the reason in a
  `search_unavailable` member, beside each `passed_over` candidate. Claude
  Code 2.1.341 reports such a result to its model as
  `Web search error: unavailable` and carries on. A request made for another
  server tool, such as `web_fetch`, goes to an executor that runs it too,
  and is refused with HTTP 400 when none does.
- **Not with `tool_choice: none`.** Such a request calls no tool, so it keeps
  the decision's order, like any turn that merely carries the tool.

`global.router.hosted_tool_executors` names the executors by
`providers.models[].name`, in order of preference. A recipe's
`hosted_tool_executors` replaces the list for its decisions, and a
decision's replaces its recipe's. An empty list names none, for a decision
whose queries must stay with its own models:

```yaml
global:
  router:
    hosted_tool_executors: [claude-haiku-5-5, gpt-6-luna]
recipes:
  - name: agent
    decisions:
      - name: private
        hosted_tool_executors: []   # answered as unavailable
```

A turn that merely carries a hosted tool, as every Codex call carries web
search, never goes to an executor.

### Web search across vendors

A client's web search reaches a backend that runs the other vendor's as that
vendor's tool, so Codex and Claude Code both search on GPT and Claude models.
`x-vsr-warnings` reports an `approximated` diagnostic for `tools.web_search`:

- **Codex on Claude.** A Messages backend whose `provider` is `anthropic` or
  `anthropic-compatible` receives OpenAI's `web_search` as Anthropic's
  `web_search_20250305`, keeping `filters.allowed_domains` and
  `user_location`. Anthropic's tool has no `search_context_size` or
  `external_web_access`, so they're left out. Claude's `server_tool_use` and
  `web_search_tool_result` blocks reach the client as one `web_search_call`
  item, with the query and each result's URL as its `sources`, buffered or
  with each of OpenAI's events, streamed. Claude's citations become
  `url_citation` annotations spanning the text they cite.
- **Claude Code on GPT.** A Responses backend that runs OpenAI's hosted web
  search receives `web_search_20250305` as OpenAI's `web_search`, keeping
  `allowed_domains` and `user_location`, and is asked for each search's
  sources. OpenAI's tool has no `max_uses` or `blocked_domains`, so they're
  left out. Each `web_search_call` reaches the client as a `server_tool_use`
  block with its query and a `web_search_tool_result` that lists each
  source. A buffered reply titles a source by the citation of it; a stream
  has no citations yet when the result is written, so it titles a source by
  its URL. The answer's `url_citation` annotations become
  `web_search_result_location` citations quoting the text they span, with
  an empty `encrypted_index`: only Anthropic can index its own results.
- **History.** Each vendor's backend can take only its own searches.
  OpenAI doesn't know the other's calls, and Anthropic needs results it
  encrypted. So a later turn sends a backend only the searches it ran. A
  translated search a client sends back reaches no backend, and a Messages
  backend gets earlier turns' text without its URL citations.
  `x-vsr-warnings` reports each as a `dropped` diagnostic.

A failed search fails in the other vendor's form too. Anthropic's other
server tools, such as `web_fetch`, have no OpenAI counterpart and stay
refused on a Responses backend.

### Optional sampling controls

`seed`, `top_k`, `frequency_penalty`, `presence_penalty`,
`repetition_penalty`, `min_p` and `logit_bias` shape only how a model
samples its answer. A model is never passed over for one, so a route pinned
to a Messages model still answers from it when a client sends `seed`:

- **Left out for that model.** Toward a backend whose API cannot carry a
  control (the table above), as the decision's choice or as a fallback
  candidate, the request goes without it.
- **Reported.** `x-vsr-warnings` reports a `dropped` diagnostic for each
  field left out, for example
  `protocol;action=dropped;reason="Anthropic Messages has no seed control";field="seed"`.
- **Other models are unaffected.** A model whose API carries the control
  still receives it, and the client's request keeps it.

Stop sequences, structured output, `n`, `cache_salt`, tools, inputs such as
images, and the context window still decide which models can serve a request.

### Sampling controls a backend rejects

Some backends reject a sampling control or another optional field that their
wire format defines. A vLLM backend that runs speculative decoding, for example,
answers any request that carries `min_p` or `logit_bias` with HTTP 400, and
Mistral's API answers a field it doesn't define, such as `user`, with HTTP 422.
List such fields in the model's `unsupported_capabilities`:

```yaml
providers:
  models:
    - name: qwen3-mtp
      api_format: chat_completions
      unsupported_capabilities: [sampling_min_p, sampling_logit_bias]
      backend_refs:
        - name: mtp-pool
          endpoint: mtp-server:8000
          provider: vllm
```

- **Left out for that model.** A request sent to the model, as the decision's
  choice or as a fallback candidate, reaches it without the listed fields.
- **Reported.** `x-vsr-warnings` reports a `dropped` diagnostic for each field
  left out, with the reason `the selected model does not support min_p`.
- **Other models are unaffected.** Another model of the same decision still
  receives the fields.

The list accepts these names. Any other fails at load.

| Name | Fields left out |
| --- | --- |
| `sampling_seed` | `seed` |
| `sampling_top_k` | `top_k` |
| `sampling_penalties` | `frequency_penalty`, `presence_penalty` |
| `repetition_penalty` | `repetition_penalty` |
| `sampling_min_p` | `min_p` |
| `sampling_logit_bias` | `logit_bias` |
| `end_user_id` | `user`, as which a Messages client's `metadata.user_id` reaches a Chat or Responses backend |
| `participant_names` | `name` of a Chat message |
| `request_metadata` | `metadata` |
| `request_storage` | `store` |
| `prompt_cache_key` | `prompt_cache_key` |
| `prompt_cache_retention` | `prompt_cache_retention` |
| `cache_isolation` | `cache_salt` |
| `text_verbosity` | `verbosity` |
| `chat_template_kwargs` | `chat_template_kwargs` |
| `developer_role` | none: developer messages are [sent as system messages](#developer-messages-a-backend-drops) |

- **`provider: mistral`** lists what Mistral's API doesn't define by itself, and
  gets the output limit as `max_tokens` and `seed` as `random_seed`. For a
  Mistral model behind a gateway, list the fields on the model.
- **Several backends.** The gateway spreads a model's requests across its
  `backend_refs`, so list a field when any of them rejects it.
- **A whole decision.** To remove a field for every model a decision routes to,
  list it in the decision's
  [`request_params`](../tutorials/plugin/request-params) `blocked_params`
  instead.

### System messages a chat template refuses

A request can carry several system and developer messages. A Chat
Completions client may give each instruction its own system message, a
Responses request has its `instructions` and developer items, and coding
agents insert system messages inside the conversation. Many open-model chat
templates accept one system message, only first: Qwen3.5 and later reject the
request with "System message must be at the beginning.", and gpt-oss drops
the text. Gemini's own endpoint takes several, reads the last one and says
nothing, so an agent's system prompt is lost as soon as a second system message
follows. The same request then passes or fails with the model the decision
picks.

`system_messages` says what a model's Chat Completions and Responses backends do
with a system message that is not the first message:

| Value | The backend | The Router sends | Set for |
| --- | --- | --- | --- |
| `anywhere` | follows each one where it stands | each one in its own role and place | OpenAI, Azure OpenAI |
| `first` | reads only one | one system message, first, and later ones as user text | Gemini's own endpoint |
| not set | is not known to the Router | what `messages[].role` in `allow_lossy_translation` says: as for `first` when it is listed, else as for `anywhere` | every other provider |

The provider's entry in the catalog sets the value. For other backends, set it
on the model, which also replaces the provider's value:

```yaml
providers:
  models:
    - name: qwen3.5-27b
      api_format: chat_completions
      system_messages: first
      backend_refs:
        - name: qwen-pool
          endpoint: qwen-server:8000
          provider: vllm
```

To have all backends without a value treated as `first`, add `messages[].role`
to `global.router.allow_lossy_translation` (see
[Validation and failure behavior](#validation-and-failure-behavior)):

```yaml
global:
  router:
    allow_lossy_translation: ["messages[].role"]
```

If you use the opt-in, set `anywhere` on every model whose backend follows
later system messages. As user text, an instruction only has the weight of the
user's words. Inside a tool loop it also starts a new user turn, and templates
such as Qwen3.5's then leave out the model's reasoning from before it.

A backend that reads only one system message receives this:

- **One system message, first.** A Chat backend receives the system and
  developer messages that lead the conversation as one system message, their
  texts in order with a blank line between them: a Chat request's leading
  system and developer messages, or a Responses request's `instructions` and
  leading developer and system items. A `cache_control` boundary stays at the
  end of the text that set it. A request with one leading system message
  reaches the backend unchanged.
- **Later messages as user text.** A system or developer message inside the
  conversation reaches Chat and Responses backends as user text in the same
  place, whichever client protocol sent it: it joins the user turn right before
  it, or becomes a user turn of its own after an assistant turn or a tool
  result. One between a tool call and its results first moves after the results.
- **Reported.** `x-vsr-warnings` reports one `approximated` diagnostic for
  `messages[].role`.
- **Leading instructions on other backends are not merged.** Responses
  backends keep each leading instruction's role, and Messages backends receive
  them in `system`.
- **Messages backends take later instructions where Anthropic does.**
  `system_messages` doesn't apply to them, only the opt-in does. A later instruction reaches a Messages backend as a system message inside
  the conversation where Anthropic takes one: right after a user turn or tool
  results, or after an assistant turn that ends in a server tool's result,
  and right before an assistant turn or at the end. A system message that
  only sets effort goes anywhere. Codex sends developer items right after an
  assistant turn, and between two user turns after it compacts, where
  Anthropic refuses a system message. With the opt-in, such an instruction
  becomes user text opening the next user turn, or a user turn of its own
  before an assistant turn or at the end. Instructions in a row are placed
  together: where Anthropic takes them, they become one system message, with
  the effort the last of them sets. Earlier turns are rewritten the same way
  on every turn, so the cached prefix holds. Without the opt-in, it reaches
  the backend where the client put it, and Anthropic refuses the request.

Any other Chat or Responses backend receives each system and developer message
in its own role and position, except for instructions moved out of a tool
call's span as described above.

### Developer messages a backend drops

OpenAI reads a `developer` message as an instruction, like a `system` one. Chat
Completions clients send instructions in the `developer` role, and a Responses
request's `instructions`, and its `developer` input items, reach a Chat backend
as developer messages. DeepSeek V4's encoding, which vLLM follows, treats a
developer message as a turn of its own instead: when the model thinks and the
request has no tools, it drops every developer message before the last user
message, so the model never sees those instructions. Mistral's API
refuses the role, so `provider: mistral` sets `developer_role` by itself. For
other models, list it in `unsupported_capabilities`:

```yaml
providers:
  models:
    - name: deepseek-v4-flash
      api_format: chat_completions
      unsupported_capabilities: [developer_role]
      backend_refs:
        - name: deepseek-pool
          endpoint: deepseek-server:8000
          provider: vllm
```

- **Sent as system for that model.** Every developer instruction and message
  of a request sent to the model, as the decision's choice or as a fallback
  candidate, reaches it in the `system` role.
- **Reported.** `x-vsr-warnings` reports an `approximated` diagnostic for
  `messages[].role`.
- **Other models are unaffected.** Another model of the same decision still
  receives the `developer` role.

A Chat backend that reads only one system message receives the leading
developer messages in it ([above](#system-messages-a-chat-template-refuses)),
and the request reports that diagnostic alone.

### Control tokens in user and tool text

A model server such as vLLM renders the chat template to one string and
tokenizes it with the tokenizer's added tokens recognized, so text that
spells one of those tokens becomes the token. `<think>` and `</think>` typed
by a user, or returned inside a tool result, become a Qwen3.5 model's
reasoning delimiters (its tokenizer does not even mark them special), and a
typed `<|im_end|>` ends the user's turn.

The Router keeps such text text. For a model whose own tokenizer it has
(`providers.models[].tokenizer`, or the Hugging Face repo it counts with: see
[Check prompts against the context window](model-configuration#check-prompts-against-the-context-window)),
it puts U+2060 WORD JOINER, a character with no width, after the first
character of every added token's text in user and tool text before the
request leaves:

- **Every added token, every protocol.** Special or not, as the model
  server's tokenizer matches them, in Chat, Responses and Messages requests,
  for the decision's model and for each fallback candidate.
- **Only user and tool text.** The text of user messages and of tool results
  is escaped. System and developer instructions, the assistant's turns and
  tool calls go as the client sent them. A token split across two text parts
  of one message is broken where the parts meet.
- **Nothing else changes.** Text without an added token's text reaches the
  backend byte for byte. A model that repeats escaped text may repeat the
  word joiner too.
- **Models without their own tokenizer** (none named, or one that has not
  loaded) receive the text unchanged.

### Signed reasoning from Anthropic backends

Reasoning content translated out of an Anthropic backend fails when the
backend attaches a reasoning signature, which its thinking responses carry by
default. Same-format traffic, including Messages clients reading an Anthropic
backend, is unaffected. A Chat Completions or Responses client receives a
typed `unsupported_capability` failure:

- **Buffered requests** get the failure as the response.
- **Streaming requests** get it mid-stream, after the response headers and any
  earlier deltas, because the signature reaches the encoder only with the
  reasoning delta.

Listing `reasoning.signature` in `global.router.allow_lossy_translation` lets
these responses through: the Router drops the signature, keeps the reasoning
text and reports the loss as `approximated`. A `redacted_thinking` block has no
text and stays out. Neither comes back on later turns, so use this only with
backends that don't need it, such as vLLM, or where [the client carries
it](#reasoning-that-the-client-carries).

A Messages client sends that thinking back, signature included, on every
later turn. When a session an `anthropic` backend answered moves to a Chat
Completions or Responses backend, the request fails before routing with
`unsupported_capability`, and the message names the first signed block:

```text
messages[1].content[0].signature: the selected model cannot accept signed thinking; an operator can accept this loss by listing reasoning.signature in global.router.allow_lossy_translation or, for an entrypoint that sets its own list, in that entrypoint's allow_lossy_translation
```

The same setting lets these requests through:

- **Text kept.** Such a backend receives each thinking block's text without
  its signature, unless it [refuses reasoning in a
  history](#reasoning-in-the-history-of-a-chat-backend). A `redacted_thinking`
  block stays out.
- **Reported.** `x-vsr-warnings` reports an `approximated` diagnostic for
  `reasoning.signature`.
- **Anthropic backends are unaffected.** An `anthropic` backend, as the
  decision's choice or as a fallback candidate, still receives the signature.
- **Looper decisions drop the text too.** A Looper decision such as Fusion or
  ReMoM sends its models the conversation without the thinking blocks. It
  reports a `dropped` diagnostic for `reasoning.signature` instead.

A thinking block whose signature is empty, `"signature": ""`, carries none, so
it reaches Chat Completions and Responses backends without the setting.

### Unsigned reasoning toward Messages backends

Anthropic takes back only the thinking its own model signed, and a gateway in
front of it can answer a thinking block without a signature with an empty
`500`. Reasoning in the history that carries no signature would fail the call
and every fallback to a Messages backend. That reasoning includes the summary
of an OpenAI model's reasoning that a Responses client sends back, a Chat
client's `reasoning_content`, and thinking a Messages client got from another
model. So the Router leaves it out:

- **Left out.** A Messages backend, as the decision's choice or as a fallback
  candidate, receives the history without that reasoning. An assistant turn
  that held nothing else goes too.
- **Reported.** `x-vsr-warnings` reports a `dropped` diagnostic for
  `reasoning`.
- **Signed thinking is kept**, and so is redacted thinking. Typed continuity
  blocks follow their own rules: a Responses item's encrypted reasoning is
  dropped, and other `reasoning_details` still fail closed.

No setting turns this on or off, since such a backend accepts that reasoning
in no form.

### Reasoning that the client carries

A model wants its reasoning back while its turn goes on. Without it the model starts
each step of a tool loop from nothing. OpenAI gives it out encrypted and Anthropic
signed, in a form for which only their own API has a place, and Codex returns no
reasoning that isn't encrypted. So a Claude Code session on a GPT goes without it, an
OpenCode session on a GPT or a Claude, and a Codex session on a Claude or an open model.
With `sealed_reasoning` on the model, the client carries it:

```yaml
providers:
  models:
    - name: gpt-6.2-sol
      api_format: responses
      sealed_reasoning: [messages, chat]
      backend_refs:
        - provider: openai
    - name: claude-sonnet-5-6
      api_format: messages
      sealed_reasoning: [chat, responses]
      backend_refs:
        - provider: anthropic
    - name: deepseek-v4-pro
      api_format: openai
      sealed_reasoning: [responses]
      backend_refs:
        - provider: deepseek
```

| Value | Clients | Carry it in | Of |
| --- | --- | --- | --- |
| `messages` | Claude Code, and any other that asks for thinking | the signature of a thinking block | a GPT |
| `chat` | OpenCode 2, Pi, and any other that returns `reasoning_details`, as OpenRouter asks for | an entry of `reasoning_details` with the format `vsr1` | a GPT or a Claude |
| `responses` | Codex, and any other that asks for `reasoning.encrypted_content` | the `encrypted_content` of a reasoning item | a Claude or an open model |

- **How it travels:** the client sends the field back as it got it. In the next request
  the model has its reasoning again where it stood, such as before the call it led to.
  The Router keeps nothing of it.
- **For whom:** a GPT has to take encrypted reasoning. OpenAI's own endpoints do, and
  behind a gateway one that lists [`reasoning_continuity`](#codex-cli). Every Chat client
  gets the entry, and one that doesn't know the field leaves it alone.
- **When the session goes to another model,** the words of the reasoning go along
  as before, and what was sealed stays out. No provider ever gets it. The model reads
  it again when the session comes back.
- **What it costs:** the client sends it along with every request, for a GPT some 18
  bytes for each token of a long thought, for a Claude some 3, for an open model its
  words. What goes past 1 MB in one reply isn't sealed, nor is an item of more than 64 KB
  for a Messages client.
- **A Codex session with `responses` can't go on at OpenAI itself.** OpenAI refuses
  encrypted content that isn't its own, and Codex doesn't leave it out. Without the
  setting, a session that only had a Claude or open models can be taken there.
- **Before you turn it on,** update every Router that shares the sessions. An older
  one takes what is sealed for a provider's own and would send it to one.

A provider can lose the key to it, as when a gateway changes its account. The session
then goes on [without the old reasoning](#encrypted-reasoning-a-backend-cant-read).

### Reasoning in the history of a Chat backend

A client sends a model's earlier reasoning back with the conversation, and a
Chat Completions backend gets it as `reasoning_content`. OpenAI's API doesn't
define that field, so every provider has a rule of its own, and a session meets
another one when it moves to another model. `reasoning_history` names the rule:

| Value | The backend | The Router sends | Set for |
| --- | --- | --- | --- |
| `accepted` | takes the reasoning where there is any | the reasoning the client sent | every provider not named below, such as vLLM and SGLang |
| `refused` | answers it with a `400` | the replies without their reasoning | OpenAI, Azure OpenAI, Groq, Cerebras |
| `required` | answers a reply without it with a `400` while its model thinks | the reasoning, and a space for a reply that has none | DeepSeek, Moonshot, Reflection |

The provider's entry in the catalog sets it. For a provider of your own or a
gateway, set it on the model. The model's value also replaces the provider's:

```yaml
providers:
  models:
    - name: deepseek-v4-pro
      api_format: chat_completions
      reasoning_history: required
      backend_refs:
        - name: gateway
          endpoint: https://gateway.example.com/v1
          provider: openai-compatible
```

- **Reasoning left out is reported.** `x-vsr-warnings` reports a `dropped`
  diagnostic for `reasoning`. A reply that held nothing else goes too.
- **Why a space.** The reasoning of a reply is missing when another model gave
  the reply, or when the client doesn't send it back, as Codex doesn't. DeepSeek
  V4 Pro and Reflection's Beam refuse an empty string as they do a missing
  field, and take a space.
- **Signed thinking** still needs the opt-in
  [above](#signed-reasoning-from-anthropic-backends) before it reaches either.

### Stored completions

A Chat Completions client asks the provider to keep the completion with
`store: true`. A Messages backend keeps no completions:

- **`store: false`** asks for nothing such a backend doesn't already do, so
  the request reaches it without the member.
- **`store: true`** fails with `unsupported_capability` (`request_storage`),
  because the backend can't keep the completion.

Listing `store` in `global.router.allow_lossy_translation` sends such a
request without `store` and reports a `dropped` diagnostic for `store` in
`x-vsr-warnings`. Chat Completions and Responses backends still receive
`store` as the client sent it (see [Responses state](#responses-state-custom-tools-and-verbosity)).

### Thinking budgets

A client can say how much a model may think by a number of tokens: Messages
`thinking: {type: enabled, budget_tokens: 8192}`, or Chat
`reasoning_budget_tokens`. Few models take a number. Each gets it in the way that
it has:

| Model | What it gets |
| --- | --- |
| Chat, on a vLLM server | vLLM's `thinking_token_budget`. The public Chat endpoint takes only the neutral field from a client. |
| Messages, with the mode `enabled` in its reasoning family, or without a family | `thinking.budget_tokens`, as the client sent it |
| Any other that is known to take efforts, by its `reasoning_efforts` or its reasoning family | The nearest effort that it takes, on a Claude with `thinking.type: adaptive`. `x-vsr-warnings` reports the budget as `approximated`. |
| One of which neither is known | The request is refused with `lossy_translation`. With `reasoning_budget_tokens` in `global.router.allow_lossy_translation` the model thinks by its default, and the budget is reported as `dropped`. |

Agents make the number of a level that a person chose. The Router goes back to
the level by the numbers of Pi, OpenClaw and OpenCode: 1024 tokens are `minimal`,
2048 `low`, 8192 `medium`, 16384 `high` and 32768 `max`. An effort beside the
budget stays as it is, and a decision's reasoning replaces both under
[`reasoning_effort_policy: always`](model-reasoning#replace-or-keep-a-clients-effort).

### What a client sees of the reasoning

Claude and GPT models return none of their reasoning unless the request asks for
a summary. Each API has its own words for that, and the Router puts a client's
wish into those of the backend:

| Client | Its wish |
| --- | --- |
| Messages | `thinking.display: summarized`, or `updates`, which Claude Code sends |
| Responses | `reasoning.summary: auto`, `concise` or `detailed`; Codex and GitHub Copilot CLI send `auto` |
| Chat Completions | `reasoning_display: summarized`, a field of the Router's own |

| Backend | The Router sends | What comes back |
| --- | --- | --- |
| Responses | `reasoning.summary: auto`, or a Responses client's own value | The summary |
| Messages | `thinking.display: summarized`, or a Messages client's own value | The summary |
| Chat Completions | Nothing, since the API can't be asked | What the model returns by itself |

A Messages client reads it as thinking and a Chat client as
`reasoning_content`. A Responses client reads a summary in the `summary` of a
reasoning item, where Codex shows it, and any other reasoning in its `content`,
which Codex hides.

- **Which models are asked.** Those with a reasoning family that reason in this
  request, so none when the decision or the client turns reasoning off. A model
  on the Messages API is asked when its family has the mode `adaptive`. A Claude
  model that thinks by default then gets `thinking.type: adaptive` with the
  display. One that thinks only when told to is not told by this.
- **A preference.** No model is passed over for it, each fallback candidate is
  asked in the words of its own API, and a shadow model isn't asked. There is no
  warning where a backend needs no asking. With `omitted`, or without a wish,
  nothing is asked.
- **A backend that refuses.** OpenAI gives no summaries to an organization it
  hasn't verified and answers 400. Such a backend gets the same request once more
  without the wish and isn't asked from then on. `x-vsr-warnings` reports the wish
  as `dropped`, and the log says `reasoning_summary_refused`. Behind Envoy that
  first request fails.

### Responses state, custom tools and verbosity

- **Stored state.** A Responses client can still use `previous_response_id`
  with a Chat Completions or Messages backend. The Router retrieves and
  materializes the retained history, removes Router-owned object controls,
  then encodes the stateless request in the selected backend format. The
  developer and system items at the start of the stored input come back as
  instructions, after the current request's top-level `instructions`. The
  current input follows the stored turns, so its developer and system items
  stay in their place there, at its start or later. The earlier request's
  top-level `instructions` are not carried over.
- **`store` as sent.** A Responses backend, as the decision's choice or a
  fallback candidate, gets the client's `store` as the client sent it, and
  none when the client sent none. The Router keeps the conversation itself,
  so a backend of another format gets no `store`. A shadow is sent
  `store: false`, and so is a backend on a person's login, whatever the
  client sent (see the security guide).
- **Access to stored Responses.** Use the creation entrypoint's exact alias
  for every continuation, including requests with `store: false`. Two aliases
  that share a recipe or keys still have separate histories. Requests made
  directly to a model can continue through that same model name. The Router
  applies these checks even when the client asks to skip processing.
  Retrieval, input-item listing, and deletion use the creation alias's
  current access policy. Removing an alias denies access to its retained
  Responses. Recreating it before expiry restores access under its current
  policy. Strict routing does not change object access.
  An access denial returns `401`. Missing or expired history returns `404`,
  and an unavailable store returns a server error.
- **Stored Responses and authenticated users.** A response stored by a
  request with an authenticated user (the trusted user id header,
  `global.services.authz.identity.user_id_header`, `x-authz-user-id` by
  default) belongs to that user. Only the same user can continue it with
  `previous_response_id`, retrieve it, list its input items or delete it.
  Every record of a continuation is checked. Another user, and a request
  without an authenticated user, get the answer for an unknown id
  (`previous_response_not_found`, or `404` on the object paths), so a
  response id reveals nothing about another user's responses. The record
  keeps a digest of the user, not the user id. The user is read only from the
  trusted header, never from the request body, and a standalone listener
  keeps that header only with `listeners[].identity.trust_headers`. A response
  stored without an authenticated user, or by an older Router, follows the
  entrypoint rules above.
- **Upgrades and rollback.** The Router keeps the origin in the existing
  stored JSON record. Records from older versions have no origin and are
  accessible only while every entrypoint is public. Older binaries ignore
  the origin and may discard it when rewriting a record. Rolling back restores
  the older access behavior. The public configuration still reserves
  `entrypoints[].client_auth` for a later step.
- **Conversations.** The Router keeps no Conversations objects, so it can
  neither load a conversation's items nor add a response to them. A request
  that names a `conversation`, as an ID or an object, fails with `400`
  `unsupported_conversation` and `param: "conversation"` before it reaches a
  backend; `conversation: null` names none. Continue a stored response with
  `previous_response_id` instead.
- **Custom tools.** Responses custom tools use `type: custom` with a flattened
  `format` object. Their `custom_tool_call` and `custom_tool_call_output`
  items keep free-form input, tool results and call IDs through Chat or
  Responses backends, buffered and streaming. Messages has only function
  tools, so a Messages backend gets each custom tool as a function with one
  string input, `input`, that carries the free-form input. A custom call in
  the conversation goes as a `tool_use` of `{"input": …}`, its output as a
  `tool_result`, and a forced custom tool as a forced tool. The backend's call
  of one reaches the client as the custom call, buffered and streaming, with
  the input's own text in each streamed delta. This applies to Chat clients'
  custom tools too.
  - A custom tool with the `text` format loses nothing.
  - A grammar, such as that of Codex's `apply_patch`, goes in the input's
    description, which the model reads but Messages cannot enforce. It reaches
    a Messages backend only when `tools.custom.format` is listed in
    `global.router.allow_lossy_translation`, or in the entrypoint's own list,
    and is then reported as `approximated`. Otherwise the request is refused,
    naming that setting.
- **Verbosity.** Responses `text.verbosity` maps to the Chat `verbosity`
  field. Messages has no equivalent, so the Router drops this hint and reports
  `text.verbosity` in `x-vsr-warnings`.
- **Response objects.** The response object, buffered and in every streamed
  `response.*` event, repeats the request's `instructions`, `tools`,
  `tool_choice`, `parallel_tool_calls`, `max_output_tokens`, `temperature`,
  `top_p`, `text`, `reasoning`, `metadata`, `truncation`, `user` and
  `prompt_cache_key` as the client sent them, whatever routing changed for the
  backend. A member the request leaves out or sets to `null` keeps its
  default. `created_at` is the backend's creation time, or the Router's when
  the backend reports none, as Messages backends don't. When the output limit
  ends the answer, its message item is `incomplete`, in
  `response.output_item.done` and in the terminal response.
- **Streamed items.** A stream closes each output item before the next one
  starts, as OpenAI's streams do: the item's `response.output_text.done` or
  `response.reasoning_text.done`, its `response.content_part.done` and its
  `response.output_item.done` come before the next
  `response.output_item.added`, and `response.completed` or
  `response.incomplete` holds every item. A Chat Completions backend ends its
  outputs only when its stream ends, so the Router closes an item when the
  backend moves on to another one: from reasoning to the answer, from the
  answer to a function call, from one call to the next. A function call whose
  arguments don't form a JSON object yet stays open until they do, so a
  backend that interleaves calls still streams them, and content that comes
  back to an item already closed, such as answer text after reasoning that
  followed it, goes into a new item of its kind. Responses and Messages
  backends end each item themselves, and their order is kept.
- **Reasoning text.** Reasoning text is a content part of its reasoning item:
  `response.content_part.added` and `response.content_part.done` with a
  `reasoning_text` part bracket its `response.reasoning_text.delta` and
  `response.reasoning_text.done` events, whatever the backend format. A
  reasoning summary, a Claude model's as well, has its own
  `response.reasoning_summary_part.added` and
  `response.reasoning_summary_part.done` events.

### Structured output with tools

Model servers such as vLLM apply an output format (Chat `response_format`,
Responses `text.format`, Messages `output_config.format`) to the whole
completion. A model given callable tools and a JSON Schema then can't call
them; it answers with made-up JSON in the schema. The Router keeps the OpenAI
contract for such a turn: the model may call tools, and only a final answer
without tool calls is held to the schema.

This applies to a request with `json_schema` or `json_object` output, at least
one tool, and a `tool_choice` other than `none`:

- **First call without the format.** The backend receives the turn with its
  tools and `tool_choice` as the client sent them, without the output format.
- **A tool call is the answer.** An answer that calls a tool reaches the client
  as the backend gave it. So does one that refuses or doesn't end on its own:
  cut at the output limit, filtered, or failed.
- **A final answer is asked for again.** For an answer without tool calls, the
  Router sends the same backend a second call with the same request,
  `tool_choice: none` and the output format, and returns that call's answer. A
  Chat Completions backend receives this call without its tools, like any
  `tool_choice: none` request; Messages and Responses backends keep them. The
  first answer's text and reasoning are discarded.
- **Usage counts both calls.** The answer's usage, `x-vsr-cost`, spend, the
  rate limiter's token counts and the Router Replay record add up the two
  calls. The replay record also carries a `structured_output` outcome with
  each call's output tokens.
- **Streams wait for the answer.** A streamed request is held until the first
  call ends. A tool call then arrives as the stream the backend sent, and a
  final answer arrives as the second call's answer, all at once. Such a turn
  doesn't stream incrementally.
- **Failure.** When the second call fails, the client receives the backend's
  error with its status, or `503` (`504` on timeout) when no backend
  answered. A streamed request receives it as the stream's error event. The
  first answer isn't sent instead, because it doesn't follow the format.
- **Timeout.** The second call is bounded by the shortest `total_timeout` or
  `per_try_timeout` that the decision's and the model's `reliability` set,
  else by 300 seconds, and always by the request's own deadline. Behind
  Envoy, the ext_proc `message_timeout` bounds it too.

Every backend format takes the two calls, including APIs that already allow
tool calls beside an output format, except OpenAI's own Responses API
(`api.openai.com`, `chatgpt.com` and Azure OpenAI). That API holds only the
final answer to the format, and its ChatGPT login refuses a call that does
not stream, so it receives the tools and the format in one call. `x-vsr-warnings` still reports what the
format loses toward the backend, such as `output_format.name` toward Messages,
although the first call carries no format. A format the backend can't carry is
refused before any call, as without tools.

These requests keep one call with the format: `tool_choice: none`, no tools,
several candidates (`n` above 1), fallback candidates, Looper decisions, and
metadata-only models whose transport an external gateway owns.

## Configure a backend format

The client can use any supported client-facing endpoint; `api_format` controls
what the selected backend receives:

```yaml
providers:
  models:
    - name: hosted/claude
      provider_model_id: claude-model-id
      api_format: anthropic
      backend_refs:
        - name: anthropic-primary
          endpoint: https://api.anthropic.com
          provider: anthropic
          auth: {api_key_env: ANTHROPIC_API_KEY}
          headers:
            anthropic-version: "2023-06-01"
          weight: 100
```

`api_format` chooses only the backend codec; it doesn't imply Anthropic,
OpenAI or any other runtime provider. Who supplies transport and credentials
depends on the deployment:

| Deployment | Transport and credentials |
| --- | --- |
| Router-owned listeners | Each physical model must declare `backend_refs[].provider`. |
| Metadata-only, `listeners: []` | Left to the external gateway. |
| Local `vllm-sr serve` | Owned by its standalone frontend or generated Envoy configuration, so a backendless physical model isn't accepted. Use the external-gateway deployment profile for that topology. |

To check a new backend:

1. Test the backend directly, with its native path and a minimal request.
2. Send the same request through the Router, using the client API your agent
   harness or other client needs.

A successful health check doesn't validate the request schema, streaming,
tools or error translation.

## Validation and failure behavior

- Public requests are decoded into the neutral contract even when client and
  backend formats match. Unknown or unsupported request fields fail closed
  with `400` `invalid_request_error`, naming the field as OpenAI does:

  | Request | Code | Message |
  | --- | --- | --- |
  | A member the API does not define | `unknown_parameter`, `param` the member's path | `Unrecognized request argument supplied: new_field`; inside a message, `messages[].new_field` |
  | Valid JSON with a value of the wrong type | `invalid_type`, `param` the member's path | `Invalid type for 'max_tokens': expected an integer, but got a decimal number instead.` |
  | A body that is not JSON | `invalid_json` | `request JSON is invalid` |
  | A member the Router knows but cannot carry | `unsupported_<field>` | Names the field |

  Anthropic Messages clients get the same message in Anthropic's
  `invalid_request_error`, which has no code field.
- A request whose history holds a tool call that no later tool result
  answers fails with `400` `unanswered_tool_call` and reaches no backend,
  which could otherwise answer in place of the tool. The message is the one
  the client's API gives for such a history, naming the call:

  | Client API | `param` | Message |
  | --- | --- | --- |
  | Chat Completions | `messages` | `An assistant message with 'tool_calls' must be followed by tool messages responding to each 'tool_call_id'. The following tool_call_ids did not have response messages: call_1` |
  | Responses | `input` | `No tool output found for function call call_1.`, or `custom tool call` for a custom tool |
  | Anthropic Messages | none | ``messages.1: `tool_use` ids were found without `tool_result` blocks immediately after: toolu_1. Each `tool_use` block must have a corresponding `tool_result` block in the next message.`` |

  A result anywhere later in the history answers a call, and a client that
  interrupts or denies a call answers it with a result that says so. A
  Responses request with `previous_response_id` is judged with the stored
  history: a function call that the stored response ended with is answered by
  a `function_call_output` in the request's `input`.
- A backend's `4xx` error reaches the client in the client's error format,
  with the Router's codes and the field names the client sent; see
  [request budget errors](../api/router#request-budget-errors).
- Chat requests accept and don't forward the fields that client libraries add
  to the assistant messages they replay: LiteLLM's `provider_specific_fields`,
  which holds the reply fields its message type lacks, and `parsed` and
  `tool_calls[].function.parsed_arguments`, the openai SDK's own parse
  results. Like the other Responses input items, a reasoning item may carry
  `status`, which the openai SDK's stream helper sets.
- A function tool whose `parameters` is `null`, which typed OpenAI clients
  send for a tool that takes no arguments, is read like a tool without
  `parameters`, in Responses `tools[]` and Chat `tools[].function` alike:
  every backend receives the schema `{"type":"object"}` in place of the
  `null`.
- Backend replies are decoded into the same contract. A reply field that its
  `api_format` does not define never fails the reply; see
  [Response fields the Router does not model](#response-fields-the-router-does-not-model).
- Cross-protocol requests preserve shared semantics. Target-specific features
  that cannot be represented return a typed protocol error. A
  `lossy_translation` error for a loss an operator may accept, such as
  `tool_result.is_error`, names the `global.router.allow_lossy_translation`
  setting and the entrypoint's own `allow_lossy_translation` that accept it,
  and so do the `unsupported_tools_defer_loading`
  error and the `unsupported_capability` error for signed thinking in a
  request. The `unsupported_capability` errors for files, signed reasoning in
  a response and stored completions don't; their sections above name the
  setting.
- Anthropic `tool_result.is_error: true` has no equivalent in OpenAI Chat or
  Responses requests. By default the Router rejects this translation with
  `lossy_translation`, while a false or absent flag remains supported and
  Anthropic backends preserve the flag. Coding agents such as Claude Code mark
  every failed tool call this way and do not retry the rejected request, so a
  run against an OpenAI-format backend ends at its first failing command. To
  serve them, list the field in `global.router.allow_lossy_translation`:

  ```yaml
  global:
    router:
      allow_lossy_translation: [tool_result.is_error]
  ```

  The Router then omits the flag, leaves the tool-result content unchanged,
  and reports the loss as `approximated` with field `tool_result.is_error` in
  `x-vsr-warnings` and in `llm_translation_lossy_total`. The list
  also accepts `messages[].role` for system and developer messages a chat
  template refuses and `content.file` for files a model cannot read and `tools.defer_loading`
  for deferred tool loading, all described above,
  `reasoning.signature` for signed thinking in a response or in a Messages
  request's history (see signed reasoning above), `store` (see stored
  completions above), `reasoning_budget_tokens` (see thinking budgets
  above), `tools.web_search` for OpenAI's hosted web search tool (see
  OpenAI hosted web search above), and `tools.custom.format` for a custom
  tool's grammar on a Messages backend (see custom tools above). Every other
  lossy translation still fails closed.
  An entrypoint's own `allow_lossy_translation` replaces the global list for
  the requests that name it, and `[]` accepts no loss; see
  [One gateway for Claude Code and Codex](agent-harness-router#one-gateway-for-claude-code-and-codex).
- The response keeps the client protocol's JSON or SSE shape. Provider
  transport errors and incomplete streams are translated separately from
  successful model responses. A gateway in front of providers, such as
  AMD's, may wrap the provider's error in an envelope of its own, with a
  `statusCode` and the provider's error, Anthropic's or OpenAI's, in
  `response`, as an object or a JSON string. The client gets that provider
  error in its own protocol, without the gateway's own fields. A provider
  error body that is not a readable error, such as an empty one, reaches the
  client with the provider's HTTP status and a message that names the status
  and what came back: its size and media type, and the error `type`, `code`
  and `param` it names, else its top-level JSON keys, as in `the model service
  answered HTTP 400 with a reply that is not a readable error (220 bytes of
  application/json with keys message, statusCode)`. The body's text is not
  repeated, since a provider may echo the prompt there, and Router Replay
  keeps it when response capture is on. Every upstream error reply, readable
  or not, is also recorded without its text in the record's
  `route_diagnostics.upstream_error`.
- For Anthropic-compatible providers, an absent nullable `stop_sequence` is
  read as null. This applies to buffered Messages, `message_start.message`,
  and `message_delta.delta`. A `stop_sequence` stop reason still requires a
  non-empty matched sequence, and terminal deltas still require `stop_reason`.
- When an OpenAI-compatible Chat provider names the matched stop string in
  `choices[].stop_reason`, as vLLM does, Anthropic Messages clients receive a
  `stop_sequence` stop reason with that sequence. Chat and Responses clients
  are unaffected.
- vLLM's serving metadata never fails a reply, whatever its value:
  `prompt_logprobs`, `prompt_token_ids`, `prompt_text`,
  `prompt_routed_experts`, `kv_transfer_params`, `ec_transfer_params` and
  `metrics` at the top level of a reply or stream chunk, and `token_ids`,
  `routed_experts` and `weight_versions` in its choices. No client receives
  them, nor the server's `system_fingerprint`, which names vLLM's version,
  commit and parallel layout; the Router has no stable fingerprint of its own
  to send instead, and `x-vsr-config-version` names the configuration that
  served. A Chat client of a Chat backend receives the rest of the reply as
  the backend sent it, buffered and streamed. In a vLLM-Omni stream, a chunk
  whose `modality` is not `text` fails with `unsupported_upstream_audio` (or
  `unsupported_upstream_modality`), because its `delta.content` carries
  encoded media, not answer text.
- A request whose `tool_choice` is `none` reaches a Chat Completions backend
  without its `tools`, `tool_choice` and `parallel_tool_calls`, and
  `x-vsr-warnings` reports `tools` as `dropped`. Model servers such as vLLM
  render declared tools into the prompt whatever the choice, so a model could
  start a call the server then drops, leaving only the sentence before it.
  Messages backends receive the tools, which they require while the history
  holds `tool_use` blocks, and Responses backends receive them with
  `tool_choice: "none"`, which the Responses API enforces.
- A Chat provider ends a forced named tool call with `finish_reason: "stop"`.
  Anthropic Messages clients receive `stop_reason: "tool_use"` for a turn that
  ends that way and carries `tool_use` blocks. A turn that ends at the output
  limit, on a stop sequence, or on a refusal keeps that reason.
- When the output limit cuts a buffered reply inside a tool call, the client
  gets the reply with the limit stop: `finish_reason: "length"` for Chat, an
  incomplete response with reason `max_output_tokens` for Responses, and
  `stop_reason: "max_tokens"` for Anthropic Messages. Chat and Responses
  clients get the call's arguments as the backend sent them. Because
  `tool_use.input` must be an object, Messages clients get the members the
  model completed before the cut, and the Router reports an `approximated`
  diagnostic for `content.tool_use.input`. Only the reply's last call can be
  cut. Arguments that don't start a JSON object, or a cut call that more
  output follows, still fail the reply.
- A backend can report a call the output limit cut as stopping for its tool
  calls: vLLM's buffered Chat reply says `finish_reason: "tool_calls"`
  whenever its tool parser found a call, and some parsers close the cut
  arguments as `{}`. When a reply that stops for its tool calls counts at
  least as many output tokens as the limit the backend received (the
  request's `max_tokens`, `max_completion_tokens` or `max_output_tokens` as
  the decision's `request_params` leave it), the Router reads it as stopped
  at that limit: every client gets the limit stop and the call
  exactly as described above, and the reply's `x-vsr-warnings` reports an
  `approximated` diagnostic for `response.stop_reason`. A stream that ends with
  `tool_calls` after that many tokens, as some vLLM tool parsers end one, ends
  the same way; a Chat client of a Chat backend gets the stream as the backend
  sent it with only that `finish_reason` changed to `length`. Without usage,
  below the limit, or with several choices, whose usage counts them all, the
  backend's stop stands.
- A Chat or Responses client can send such a cut call back in the history of
  its next request, as agents keep it. A function call whose arguments stop
  before their JSON object closes is accepted as the last call of its
  assistant turn: the last of an assistant message's `tool_calls`, or the
  last `function_call` item before a tool result, a user message or the end
  of the input. Every backend receives the members the model completed before
  the cut, as for a Messages client above, and `x-vsr-warnings` reports an
  `approximated` diagnostic for `tool_call.arguments`. A cut call that
  another call or text of its turn follows, and arguments that don't start a
  JSON object or break JSON before the cut, still fail with
  `invalid_tool_call`. A Messages client's history carries `tool_use.input`
  as an object, so it never holds a cut call.
- A Chat stream chunk can carry several `tool_calls` entries with the same
  `index`, as vLLM's last chunk does when its tool parser flushes the rest of
  a call. They continue one call in order, as OpenAI's SDKs join them.
  Entries with the same index that name different calls fail with
  `duplicate_stream_tool_index`.
- A Chat Completions stream whose request sets `stream_options.include_usage`
  carries `"usage": null` on every chunk before its final usage chunk, as
  OpenAI's does, whatever the backend's format. The final chunk carries the
  totals and `choices: []`. A Chat backend's chunks keep their other bytes.
  Without `include_usage`, no chunk carries `usage`.
- A Chat stream that ends cleanly after its `finish_reason` without
  `data: [DONE]` completes, as some OpenAI-compatible providers such as
  Bedrock Mantle end one. Responses and Anthropic Messages clients get their
  usual completion, with usage when the backend sent a usage chunk. A Chat
  client of a Chat backend gets the backend's chunks, each with
  `"usage": null` under `include_usage` as above. It then receives no
  `[DONE]` and no usage chunk when the backend sent neither. A
  stream that ends before its `finish_reason` still fails with
  `stream_incomplete`. A stream that ends inside a frame or with a transport
  error also still fails.
- A streamed answer that its backend breaks off ends with an error event of the
  client's own protocol, after what came before: Messages' `event: error`,
  Responses' `error`, or a Chat chunk with an `error`. That holds when the
  backend closes the connection, ends the body before its protocol's end, or
  sends nothing for the model's `idle_timeout`. No event says that the answer is
  whole. A tool call whose arguments were cut stays open, since nobody can tell
  what the model left out; it is closed only when the backend itself reports
  that the output limit ended it. Behind Envoy, a closed connection or a timeout
  resets the client's stream instead. A buffered answer that breaks off gets a
  `502`, or a `504` after a timeout.
- An Anthropic `model_context_window_exceeded` stop reaches Chat clients as
  `finish_reason: "length"` and Responses clients as an incomplete response
  with reason `max_output_tokens`, as vLLM reports output that reaches
  `max_model_len`. The Router reports an `approximated` diagnostic for
  `response.stop_reason`. A `pause_turn` stop still fails for these clients.
- When an OpenAI-compatible Chat provider reports an error inside a
  successful stream, with an integer HTTP status as its `code` as vLLM does,
  streamed clients receive the provider's message:
  - **Responses and Anthropic Messages clients** get the Router's error frame,
    with the status as a string `code` for Responses and the mapped error type
    for Messages.
  - **Chat clients** get the stream as the Router passes it, up to the error
    event, then the Router's error frame with a string `code` and no
    `[DONE]`. That holds however the stream is split into body chunks, as long
    as each frame is within the Router's SSE frame limit.
- A Chat or Responses request that omits its output limit:
  - reaches `openai` and `responses` backends without one, so the backend's
    remaining context bounds the output;
  - reaches an `anthropic` backend with `max_tokens: 4096`, because Messages
    requires a limit, and reports `max_tokens` as `generated`. Thinking counts
    toward that limit, and a positive integer in the decision's
    `request_params.default_max_tokens` replaces the 4096.
- When the output limit ends a streamed tool call inside its arguments, or
  right after its name with none, the Router passes the partial call on with
  the limit stop, as the providers do: `max_tokens` for Messages, `length` for
  Chat, and `incomplete` with `max_output_tokens` for Responses. For
  Chat-to-Responses streaming only, a function call confirmed to have finished
  normally with omitted, empty, or whitespace-only arguments is normalized to
  `{}`. The joined argument deltas, arguments-done event, completed item, and
  terminal output agree; whitespace-only argument prefixes are held until an
  object follows or the call finishes. This is a wire-level guarantee, not tool
  schema validation: required-field validation remains with the tool consumer.
  A wire `arguments: null` can be a streaming placeholder: later object argument
  text is accepted, but a normally finished call with only null and no non-whitespace
  argument text is rejected. Arrays, other non-objects, and malformed non-empty JSON
  still end the stream with `invalid_stream_tool_arguments`; other translation
  directions retain their existing validation. A cut response is not cached,
  stored, or kept as the replay response body.
- A Responses reasoning item can carry different non-empty `encrypted_content`
  strings in `response.output_item.done` and the corresponding output item in
  `response.completed` or `response.incomplete`. The Router accepts this
  difference while checking every other item field, output count, and output
  order. A non-empty string becoming missing, null, or empty still fails with
  `stream_terminal_output_mismatch`. For Responses clients, the Router keeps
  the item-done ciphertext and reuses it in terminal output. Other client
  formats omit it with the reasoning continuity diagnostic.
- A Responses terminal event whose `output` list is empty ends the stream
  normally. ChatGPT's Codex backend sends one for a request that carries
  namespace tools, and the items streamed before it are the answer, so a
  Responses client gets them in its terminal event. A terminal output that
  lists some streamed items but not all still fails with
  `stream_terminal_output_mismatch`.
- `x-vsr-warnings` and the `client_protocol` and `upstream_protocol` members of
  `x-vsr-trace` expose translation details when applicable. See
  [VSR routing headers](../api/headers).
  Diagnostics discovered after streaming headers have been sent are recorded
  in translation-warning metrics and structured debug logs; they cannot be
  added to the already-sent response header.

The repository verifies all three protocols pairwise in codec tests, at the
Envoy ExtProc boundary, and in an 18-cell deployment matrix: three client
formats by three backend formats by buffered or streaming mode. See the
[implemented codec design](../proposals/multi-protocol-adaptor) for the full
verification and extension contract.

## Codex CLI

Codex CLI uses the Responses endpoint and sends several compatibility fields.
The Router handles them as follows:

| Field | Router behavior |
| --- | --- |
| `prompt_cache_key` | Forwarded to `openai` and `responses` backends. A route to an `anthropic` backend omits it, because Messages finds a cached prompt by its text. A decision's `request_params.blocked_params` can remove it before dispatch. |
| `include: ["reasoning.encrypted_content"]` | Forwarded to OpenAI-hosted Responses targets, and to Responses targets whose model lists `reasoning_continuity` in its `capabilities`. Responses clients receive `encrypted_content` verbatim on reasoning items, including encrypted-only items. For any other model with `sealed_reasoning: [responses]` [the Router fills it in](#reasoning-that-the-client-carries). Other `include` values remain unsupported. |
| `client_metadata` | Accepted and not forwarded, because it carries Codex telemetry rather than model input. |
| `input[].internal_chat_message_metadata_passthrough` | Accepted and not forwarded. Codex CLI 0.163 attaches it to every input message to record which instructions the message carries; it is client metadata, not model input. |
| `text.verbosity` | Forwarded to `responses` backends, mapped to `verbosity` for `openai` Chat backends, and reported as `dropped` for `anthropic` Messages backends. The only accepted values are `low`, `medium`, and `high`. |
| `reasoning.context` | Forwarded to `responses` backends. Chat Completions and Messages can't choose which turns' reasoning a model reads, so a route to an `openai` Chat or `anthropic` backend omits it and reports `dropped`. The accepted values are `auto`, `current_turn`, and `all_turns`. Codex CLI sends it in [Responses lite mode](#responses-lite-additional_tools). |
| `phase` on assistant messages | OpenAI labels its messages `commentary` (text between tool calls) or `final_answer`, and Codex CLI sends the labels back with its history. A Responses client receives the label a `responses` backend sent, buffered or streamed, including a label sent only on `output_item.done`, and a `previous_response_id` turn sends the stored label back. When `output_item.done` changes the label `output_item.added` carried, the client and the stored reply get the label from `output_item.done`. A `responses` backend receives the label the client sent. A Chat or Messages client has none to send, so the Router sets it for OpenAI and for a model that lists `reasoning_continuity`: `commentary` for text beside a tool call, else `final_answer`. Chat Completions and Messages have no such label: a route to an `openai` Chat or `anthropic` backend omits it, without a warning, since only a GPT reads it, and a Chat or Messages client receives a reply without it. The accepted values are `commentary` and `final_answer`; any other fails with `invalid_input_phase`, and a label on a user, system or developer message fails with `unsupported_input_phase`. |
| `configuration_update` input items | Another reasoning effort from there on. Kept in place for a model that takes [another effort in the conversation](model-reasoning#change-the-effort-in-a-conversation), as a per-message effort toward an `anthropic` backend. Any other model gets the last one as the request's own effort, unless the decision sets one. An item that changes `text` or `tools` is rejected. |
| `additional_tools` input items | Accepted. Codex CLI declares its tools in one in [Responses lite mode](#responses-lite-additional_tools). |
| `text.format` with `strict: false` | Codex CLI's Approve for me review asks for its answer this way, with a schema that requires only some of its properties. Forwarded with the flag to `openai` and `responses` backends. Messages always enforces an output schema, so an `anthropic` backend receives the schema without the flag, and `x-vsr-warnings` reports `output_format.strict` as `approximated`. The same applies to a Chat `response_format`. |
| Omitted `max_output_tokens` | Codex CLI sends no output limit, so a route to an `anthropic` backend gets `max_tokens: 4096` as described above. A reasoning model can spend all of it before it answers, which Codex CLI reports as `Incomplete response returned, reason: max_output_tokens`. Set a positive integer `request_params.default_max_tokens` on the decisions that send Codex CLI to an `anthropic` backend. |

Responses reasoning replay is projected separately for each selected backend,
including fallbacks and shadows. A model is an OpenAI-hosted Responses target
only when every endpoint in its pool has provider `type: openai` and a resolved
address or profile base URL whose host is exactly `api.openai.com` or
`chatgpt.com`, or ends in `.openai.azure.com`. A shadow checks only its own
endpoint. Hosted targets receive encrypted reasoning items with `content: []`;
unsigned plaintext-only reasoning items are omitted. Signed thinking stays
subject to the signature capability check. Other targets receive the existing
plaintext representation, with the Responses ciphertext and its `include`
omitted. Internal Chat paths, including Looper, context recovery, and memory
history, also drop Responses blobs and the include. Other reasoning continuity
formats still fail closed on paths that cannot carry them. These omissions are
reported through translation diagnostics.

A gateway in front of OpenAI's models takes the encrypted reasoning back, but
the Router can't tell it from another compatible Responses server. List
`reasoning_continuity` in such a model's `capabilities`, and it receives the
encrypted reasoning as a hosted target does:

```yaml
providers:
  models:
    - name: gpt-gateway
      api_format: responses
      capabilities: [chat, tools, streaming, server_tools, reasoning_continuity]
```

A Responses target that receives no encrypted reasoning also gets the history
without the hosted tool items, such as a `web_search_call`, that the withheld
reasoning produced. OpenAI refuses such an item without the reasoning item
that produced it ("provided without its required 'reasoning' item"), and the
item can't go without its id, as the other items do. The answer that used the
search stays, with its URL citations, and `x-vsr-warnings` reports a `dropped`
diagnostic for `content.server_tool`.
The Router's `previous_response_id` store retains the ciphertext with the item.
A blob's format does not establish its account or model provenance; replay still
requires a compatible provider context.

Each accepted field that a backend doesn't get appears as a `dropped` entry in
`x-vsr-warnings`, except the two that no backend reads: `client_metadata` and
`internal_chat_message_metadata_passthrough`.

In Responses output, `usage.input_tokens_details.cached_tokens` is always an
integer, as the Responses schema requires: a backend that reports no cache-read
count, such as vLLM's Chat server without `--enable-prompt-tokens-details`,
gives `0`, which is also what vLLM's own Responses server sends.
`cache_write_tokens` is omitted when the backend does not report a cache-write
count. Reported zero and positive counts are preserved. Codex CLI fails a turn
on a `null` count (0.163.0 for `cache_write_tokens`, 0.166.0 for
`cached_tokens`) and on a details object without `cached_tokens`.

Every output item a Responses client receives has the id prefix the
Responses API gives its type: `msg_` for a message, `rs_` for reasoning, `fc_`
for a function call, `ctc_` for a custom tool call and `ig_` for an image
generation call. A backend's id that has its type's prefix, as an OpenAI
backend's does, passes unchanged. Any other item is named by the Router, the
same way for the same answer: the items of a Chat or Messages backend's
answer, which the Router splits into reasoning, message and call items, and
those of an answer the Router makes itself. A call keeps its `call_id`. Codex
sends the items back with their ids, and an OpenAI backend refuses an id whose
prefix is not its type's, so a session whose turn a local Chat model answered
can go on with a model on the ChatGPT backend.

Codex sends each step of its history as separate items: reasoning, the
assistant message and every call. Toward Chat and Messages backends, the
Router joins adjacent items in that order into one assistant turn, as those
formats represent a step. The messages carry no item ids: neither format has a
field for one, and Chat providers such as Fireworks, Groq and Mistral refuse a
message with a field they don't define.

Sent one message per item, a backend such as vLLM would render each item as its
own turn. The model, seeing turns that end in text with no call, could then end
its own turn the same way, which ends the Codex run.

- **Reasoning summaries.** Codex shows the summary of a model's reasoning. The
  Router [asks a Responses or Messages backend for
  it](#what-a-client-sees-of-the-reasoning). The reasoning of a Chat Completions
  backend is no summary: Codex shows it with `show_raw_agent_reasoning = true`.
- **Unsupported:** hosted web search. Disable it in the Codex `config.toml`
  that points at the Router:

```toml
web_search = "disabled"
```

Point Codex at the Router through a model provider of your own, not
`openai_base_url`:

- **Why.** The built-in `openai` provider opens a Responses WebSocket first,
  which the Router doesn't serve. Codex CLI 0.163.0 retries it for about six
  seconds at the start of every run before it sends the first turn over HTTP,
  and tries again before later turns. A provider defined in `config.toml` uses
  HTTP from the start, since `supports_websockets` defaults to `false`.
- **The model.** Set `model` to a Router entrypoint as well, such as
  `vllm-sr/auto`; a name that matches no entrypoint is sent to a backend model
  of that name.
- **The catalog.** On a ChatGPT login (`requires_openai_auth = true`, see
  [Agent Harness](agent-harness-router#codex-on-its-own-chatgpt-login)), Codex also
  asks for its own model catalog with `GET /v1/models?client_version=…`. The
  Router answers that request with an empty `models` catalog beside the model
  list, so Codex keeps its default model metadata instead of logging that it
  cannot read the list.

```toml
model = "vllm-sr/auto"
model_provider = "vllm-sr"

[model_providers.vllm-sr]
name = "vLLM Semantic Router"
base_url = "http://localhost:8899/v1"
wire_api = "responses"
```

### Namespace tools: multi-agent and MCP

Codex groups tools into Responses `namespace` tools: `multi_agent_v1` holds
`spawn_agent` and the other multi-agent tools when `multi_agent` is on, and each
MCP server's tools arrive in a namespace named `mcp__<server>` by default. The
Router accepts them, so `multi_agent` can stay enabled.

- Every backend, a compatible Responses backend included, receives each
  namespaced tool as one tool named `<namespace>__<name>`, for example
  `mcp__echo__echo` or `multi_agent_v1__spawn_agent`. The namespace's
  description precedes the tool's own.
- An OpenAI-hosted Responses backend (provider `openai` at `api.openai.com`,
  `chatgpt.com` or an Azure OpenAI host) reads namespaces, and receives them as
  Codex declared them, as it would without the gateway. Its models are trained
  on that surface: through a flat name, `gpt-6-luna` on a ChatGPT login did not
  use the `Agent` tool that `vllm-sr connect codex --delegate claude-code`
  registers, and said the tool was not available.
- A flat name keeps to 64 characters of letters, digits, `_` and `-`. A longer
  name, or one with other characters, is shortened and made unique with a hash
  of the namespace and name; a call in a later turn maps to the same name.
- A request in which two different tools would get the same flat name fails
  with `tool_namespace_collision`, whether the tools are declared or called in
  the input history or in history retained behind `previous_response_id`. For
  example, `mcp__a` with `b__c` and `mcp__a__b` with `c` both flatten to
  `mcp__a__b__c`. A namespace inside a namespace, a hosted tool inside a
  namespace, and a named `tool_choice` that selects a namespaced tool by its
  own name are rejected.
- The model's calls reach Codex with `namespace` and the tool's own `name`,
  buffered and streamed. Calls in the input history, including history
  retained behind `previous_response_id`, are sent to the backend under the
  flat name, or under their namespace to an OpenAI-hosted backend.
- A custom tool inside a namespace follows the custom-tool rules above. A
  Messages backend gets it as a function under the flat name.
- Tool filters, conversation signals and Router Replay see the flat name.

A multi-agent child is a separate Codex request. Codex CLI 0.166.0 sends it with
the parent's `session-id`, its own `thread-id`, `x-codex-parent-thread-id`
naming the parent, and `x-openai-subagent: collab_spawn`. Its tools keep the
MCP namespaces but not `multi_agent_v1`.

`spawn_agent` can start a child on another model. Codex checks the model name
against its own model catalog before it sends the child's request, and the
Router answers a name its entrypoints do not publish with `model_not_found`.
Publish the name in an entrypoint's `model_names`:

```yaml
entrypoints:
  - model_names: [vllm-sr/auto, vllm-sr/cheap]
    recipe: default
```

Then give Codex a catalog that lists every name it may use, with
`model_catalog_json` in `config.toml`. Codex also decides the request shape from
the catalog entry, so base each entry on an entry the Router accepts.
`codex debug models --bundled` prints the bundled catalog. In Codex CLI 0.166.0,
copy its `gpt-5.5` entry, set `slug` and `display_name` to the Router model name,
and set `supports_search_tool` to `false`, because Codex otherwise replaces the
namespaces with a `tool_search` tool, which the Router does not support. For a
Messages backend, also set `apply_patch_tool_type` to `null`, because Codex
otherwise sends `apply_patch` as a custom tool with a grammar, which needs
`tools.custom.format` (see custom tools above). The `gpt-6` entries run Codex in
[Responses lite mode](#responses-lite-additional_tools). `vllm-sr connect codex`
writes such a catalog: the bundled entries and
one for the profile's model, with `apply_patch_tool_type` set to `null`
whatever the backends; add an entry to it for each other name.

### Responses lite: `additional_tools`

For a model its catalog runs in Responses lite mode, such as the bundled
`gpt-6` and `gpt-5.6` entries in Codex CLI 0.179.0, Codex declares no top-level
tools. Its first input item is an `additional_tools` item that holds them: its
code-mode `exec` and the other function tools in a namespace named
`functions`. Its requests also set `reasoning.context`. This was checked with
Codex CLI 0.179.0, whose `spawn_agent` started a subagent on `gpt-6.3-astra`.

- The item's tools join the request's tools, after the top-level ones. A name
  declared twice takes its later definition, so no backend receives a name
  twice.
- An OpenAI-hosted Responses backend receives the item as Codex sent it, in its
  place in the input, as it receives namespaces.
- Every other backend, a compatible Responses backend included, receives the
  item's tools among the top-level tools, under the flat names above, such as
  `functions__exec`. So does an OpenAI-hosted backend when a tool filter
  removed one of them, or when the request continues history retained behind
  `previous_response_id`.
- Tool filters, conversation signals and Router Replay see the item's tools.
- `exec` is a custom tool with a grammar and follows the custom-tool rules
  above, so a request in Responses lite mode reaches a Messages backend only
  where the operator accepts `tools.custom.format`.
- `reasoning.context` reaches `responses` backends. Chat Completions and
  Messages backends omit it and report `dropped` in `x-vsr-warnings`.
