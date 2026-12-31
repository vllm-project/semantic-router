---
title: Router settings for agent harnesses
sidebar_label: Router settings
description: The Router settings agent harnesses need, from protocols, sessions and model names to the harness's own login, budgets, timeouts and prompt caching.
---

# Router settings for agent harnesses

A routing recipe's configuration already has what every supported harness
needs, and `vllm-sr connect` reports what a configuration of your own lacks.
This page explains those settings, for writing or reviewing a configuration
by hand.

## The inference connection {#choose-the-inference-connection}

| Setting | What to use |
| --- | --- |
| Address | The public inference listener, `http://localhost:8899` on a local stack. The management API and the Dashboard have other addresses. |
| Protocol | Chat Completions (`/v1/chat/completions`), Responses (`/v1/responses`) or Messages (`/v1/messages`), matching the harness. Responses needs `global.services.response_api` and its store. |
| Model | `vllm-sr/auto`, or another entrypoint `GET /v1/models` lists. A concrete provider model bypasses recipe routing. |
| Key | The listener's API key, when it has `api_keys`. Backend credentials stay with the operator. |

The harness's protocol and the backend's can differ, within the
[protocol compatibility](protocol-compatibility) matrix. A free-form custom
tool with a grammar, such as Codex's `apply_patch`, reaches a Messages backend
only when the operator accepts `tools.custom.format`.

## Settings each harness needs

**Claude Code:**

```yaml
global:
  router:
    allow_lossy_translation: [tools.defer_loading]
    learning:
      enabled: true
      adaptation:
        enabled: false
      protection:
        enabled: true
        scope: session
```

- **Session protection** keeps each session and each subagent on the model it
  was given. It reads Claude Code's `x-claude-code-session-id` and
  `x-claude-code-agent-id` with no identity headers configured.
- **Adaptation** samples a decision's models on a session's first calls; turn
  it off to keep the decision's own choice. `vllm-sr connect` asks for one or
  the other.
- **`tools.defer_loading`:** Claude Code's tool search marks tools for loading
  on demand. An `anthropic` backend and a GPT on `responses` get them so.
  Without this loss the Router refuses the first calls of a session that goes
  to any other. Toward an `openai` backend, also accept `tool_result.is_error`,
  `messages[].role` and `content.file`
  ([why](protocol-compatibility#validation-and-failure-behavior)).
- **A model's own reasoning** comes back to it in the next step of a tool loop. With a
  client of another API than its own the model needs `sealed_reasoning`
  ([how](protocol-compatibility#reasoning-that-the-client-carries)).
- **WebSearch** goes to a model whose backend runs web search: `anthropic`,
  `anthropic-compatible`, or an OpenAI Responses model with `server_tools`. See
  [Web search across vendors](protocol-compatibility#web-search-across-vendors).

**Codex CLI:**

```yaml
recipes:
  - name: default
    decisions:
      - name: agents
        # rules and modelRefs as in your recipe
        plugins:
          - type: request_params
            configuration:
              default_max_tokens: 32000
global:
  router:
    allow_lossy_translation: [reasoning.signature]
    learning:
      enabled: true
      adaptation:
        enabled: false
      protection:
        enabled: true
        scope: session
  services:
    response_api:
      enabled: true
      store_backend: memory
```

- Codex sends no output limit, so a decision that sends it to an `anthropic`
  backend sets one with `request_params`.
- Thinking from an `anthropic` backend carries a signature a Responses client
  can't receive; without `reasoning.signature` the stream ends in a
  `lossy_translation` error.
- Protection reads the `session-id` and `thread-id` Codex sends, so the root
  thread and each subagent keep their own models. See
  [Codex CLI](protocol-compatibility#codex-cli) for the other fields Codex
  sends.

**Pi, OpenCode, OpenClaw, DeepSeek Harness and Antigravity** use Chat
Completions and send their own output limit. They need the same `learning`
block, and `reasoning.signature` only when a decision can pick an `anthropic`
model. Pi and OpenCode send their session in `x-session-id`; OpenClaw and
DeepSeek Harness send it as `prompt_cache_key`, and Antigravity names it in
its system prompt. Protection reads each without identity headers configured.

## One gateway for Claude Code and Codex

One Router can serve both harnesses. Give each its own entrypoint, with the
losses that harness needs on its entrypoint, so Claude Code's deferred tools
are accepted only on its entrypoint:

```yaml
version: v0.5
listeners:
  - name: http
    address: 0.0.0.0
    port: 8899
    apis:
      messages: {}
      responses: {}
providers:
  defaults:
    model: claude-sonnet-5-5
  models:
    - name: claude-sonnet-5-5
      provider_model_id: claude-sonnet-5-5
      api_format: anthropic
      backend_refs:
        - name: anthropic
          endpoint: https://api.anthropic.com
          provider: anthropic
          auth: {api_key_env: ANTHROPIC_API_KEY}
    - name: gpt-6-luna
      provider_model_id: gpt-6-luna
      api_format: responses
      backend_refs:
        - name: openai
          endpoint: https://api.openai.com/v1
          provider: openai
          auth: {api_key_env: OPENAI_API_KEY}
entrypoints:
  - model_names: [vllm-sr/claude-code]
    recipe: agents
    default: true
    allow_lossy_translation: [tools.defer_loading, tool_result.is_error, "messages[].role", content.file]
  - model_names: [vllm-sr/codex]
    recipe: agents
    allow_lossy_translation: [reasoning.signature]
recipes:
  - name: agents
    decisions:
      - name: agents
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: claude-sonnet-5-5}, {model: gpt-6-luna}]
        plugins:
          - type: request_params
            configuration:
              default_max_tokens: 32000
global:
  router:
    learning:
      enabled: true
      protection:
        enabled: true
        scope: session
  services:
    response_api:
      enabled: true
      store_backend: memory
```

An entrypoint's `allow_lossy_translation` replaces the global list for
requests that name it; `[]` accepts no loss. Point each harness at its
entrypoint:

```bash
vllm-sr connect claude-code --model vllm-sr/claude-code
vllm-sr connect codex --model vllm-sr/codex
```

Protection needs no identity headers here: it reads Claude Code's session
and subagent ids and Codex's `session-id` and `thread-id` by default, so each
session and subagent keeps its own model on either entrypoint.

Once `global.router.learning.protection.identity.headers` names a session or
agent header, protection reads only that header for it, and a harness that
sends another keeps no model.
Give that harness's entrypoint its own identity. `identity: {}` names no
headers, so protection reads the ones the harnesses send:

```yaml
entrypoints:
  - model_names: [vllm-sr/claude-code]
    recipe: agents
    default: true
  - model_names: [vllm-sr/codex]
    recipe: agents
    protection:
      identity: {}
global:
  router:
    learning:
      enabled: true
      protection:
        enabled: true
        scope: session
        identity:
          headers:
            session: x-claude-code-session-id
            agent: x-claude-code-agent-id
```

- **Unset**, an entrypoint takes the global identity.
- **An entrypoint's `identity`** names headers only, and they replace the
  global identity headers as a whole: a key it leaves out does not fall back
  to the global key. Name headers under `identity.headers` for a harness the
  defaults do not cover.
- **Everything else under protection** stays global, including scope,
  tuning, release, `identity.body` and `identity.synthesize`. The Router
  refuses `body` or `synthesize` under an entrypoint's `identity`.
- **A request that names a concrete model** takes the global identity, and a
  call the Router makes for a request, a Looper hop or a context-recovery
  follow-up, takes the request's.
- **A review or memory call** reaches its `review_model` or `memory_model`
  entrypoint, and takes that entrypoint's identity, the global one when it
  sets none. Set the identity on that entrypoint too.
- **The trace a request joins** is chosen from its headers before the Router
  reads which entrypoint it names, so it follows the global identity. Replay
  and run budgets follow the entrypoint's.

## Model names the harness picks itself

A harness can ask for models other than the one you configured: Claude Code
asks for its own Haiku model when it starts an Explore subagent. The Router
answers a model it doesn't publish with `404 model_not_found`, and that call
fails. Point every model setting at an entrypoint, or list the names the
harness sends in the entrypoint's `model_names`:

```yaml
entrypoints:
  - model_names: [vllm-sr/auto, claude-haiku-5-5]
    recipe: default
```

When a client sends names you can't list in advance, such as Cursor's
"Override OpenAI Base URL", route every model an API doesn't serve to one
entrypoint:

```yaml
listeners:
  - name: public
    port: 8899
    apis:
      chat_completions:
        models: [vllm-sr/auto]
        unserved_models: {policy: route, route_to: vllm-sr/auto}
```

## Use the harness's own login

A harness signed in to its provider can use the Router without an API key.
Give the backends of its provider's models `auth: {credential: caller}`, and
the Router sends each caller's own login upstream
([Security Hardening](security-hardening#send-the-clients-own-login-to-its-provider)).
Serve this to your own harness or your organization's members, never to other
people as a service.

The Router takes an Anthropic login only on Messages and an OpenAI login only
on Responses or Chat, so connect stops before writing when the caller backends
name the other provider. A cost on a login is the tokens at the API's list
price, not what the plan charges.

### Claude Code on its Claude login {#claude-code-on-its-own-claude-login}

Give Claude models `provider: anthropic` and caller backends, on a `messages`
listener. `vllm-sr connect claude-code` writes no gateway key for such a
configuration, so Claude Code sends its own login.

### Codex on its ChatGPT login {#codex-on-its-own-chatgpt-login}

Give OpenAI models `provider: openai`, the endpoint
`https://chatgpt.com/backend-api/codex` and caller backends. Connect adds
`requires_openai_auth = true` to the profile's provider, so Codex sends its
own login.

### Pi on its own login {#pi-on-its-own-claude-or-chatgpt-login}

Pi signed in with `/login` keeps that login: connect gives the provider Pi's
own command for it, `pi auth print-bearer-token`, which Pi runs before each
request. A login goes only to the provider that issued it.

### Mix a login with other models {#mixing-a-login-with-other-models}

A pool on the caller's login can sit beside models with keys of their own, or
none, so hard turns, easy turns and reviews each go to a model of their own:

```yaml
# A fragment: gpt-6.1-sol and gpt-6-luna use caller backends, local-coder a
# local vLLM server, and hard_work is a keyword signal of the recipe.
recipes:
  - name: agent
    candidate_requirements:
      context: known_limits
    decisions:
      - name: hard
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: hard_work}]}
        modelRefs: [{model: gpt-6.1-sol}]
      - name: easy
        priority: 100
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: local-coder}, {model: gpt-6-luna}]
```

- **Who pays:** the login reaches only the caller models; the local model
  answers without it, so easy turns keep working when the plan's limit is
  reached. A model's backends all take the login, or none does.
- **Long conversations:** with `candidate_requirements.context: known_limits`,
  a request too long for the local model goes to the larger model of the same
  decision. That needs each model's `context_window_size` and
  `max_output_tokens`.
- **What a decision may do:** a decision that can reach a caller model can't
  use `system_prompt` or in-process calls.

## Budgets and timeouts {#set-budgets-before-running-a-task}

`GET /v1/models` doesn't advertise context windows or output limits, so the
harness needs them configured: the smallest context window and output limit
across the recipe's models. `vllm-sr connect` does this for you. A recipe's
`candidate_requirements` can also check budgets and capabilities before
scoring; see
[limits for agent clients](../tutorials/global/entrypoints-and-recipes#limits-for-agent-clients).

<a id="keep-long-and-failed-calls-in-the-turn"></a>

:::warning Long reasoning calls hit the listener timeout
A listener's `timeout` (300 seconds by default) bounds a whole call, streaming
included. For agent models, set the model's `total_timeout` to `0s` and keep
`idle_timeout` to bound a stalled stream; see
[model configuration](model-configuration#tune-timeouts-retries-and-endpoint-health).
:::

The Router retries a connection the backend never received. A model that
answers with an error fails the call unless its decision falls back to its
next model; fallback is off by default, and its default timeouts are too short
for agent calls ([Fall back to another model](model-configuration#fall-back-to-another-model)).
`vllm-sr connect` reports, for the entrypoint it connects, each model whose
call the Router bounds and each decision whose fallback is off or too short,
with the block to add.

## Sessions and continuity {#preserve-tool-and-conversation-continuity}

Every supported harness sends a session id that protection reads with no
identity headers configured. For another client, send both `x-session-id` and
`x-conversation-id` on related calls, with stable values from the harness or a
trusted gateway.

- With only the session header, `scope: session` holds the whole session.
- Without it, requests stay routable, but protection keeps no model.
- `previous_response_id` doesn't replace these headers.

To ask for a fresh decision when a task changes phase, send
`x-vsr-protection-release: 1` on the first request of the new phase, at a user
turn ([Explicit release](../tutorials/learning/protection#explicit-release)).
Send it on that one request only, never through a setting such as Claude
Code's `ANTHROPIC_CUSTOM_HEADERS`.

**Harnesses that send tool output as messages,** such as mini-SWE-agent, look
like a new user turn on every step. Use `scope: session` with a new session id
for every agent run, so a changed decision alone doesn't move the run. See
[Session identification](../api/session-identification).

## Reasoning

For a model with a reasoning family, the decision's `modelRefs` entry decides
whether the backend thinks, whatever effort the harness asks for:

| Decision's `modelRefs` entry | What the Router sends |
| --- | --- |
| `use_reasoning` left out | Reasoning off |
| `use_reasoning: true` | The decision's `reasoning_effort`, or the family default |

Set `use_reasoning: true` and the effort you want on the decisions behind an
agent entrypoint. See [Model Reasoning](model-reasoning#select-reasoning-in-a-decision).

## Keep agent calls on a warm prompt cache

An agent resends its conversation on every call, so a cached prefix decides
much of a call's latency and cost. Five things lose it:

- **A model change:** a cache belongs to one model. Keep each run on one model
  with session protection; the
  [multi_factor selector](../tutorials/algorithm/selection/multi-factor#cache-affinity)
  also favors the model that served the previous turn.
- **An effort change:** the providers read the effort before the conversation.
  Models that take
  [another effort in the conversation](model-reasoning#change-the-effort-in-a-conversation)
  keep the prompt.
- **A replica change:** each replica keeps its own cache. For several
  replicas, route the model to a pool whose scheduler places requests by
  prefix, such as [llm-d](k8s/llm-d), rather than listing replicas as
  `backend_refs`.
- **A provider's other machine:** hosted providers and gateways spread calls
  too. The Router [names the session](protocol-compatibility#the-sessions-name-in-the-providers-cache)
  to them, for every harness whose session it knows.
- **Eviction:** a CPU offload tier on the backend, such as LMCache for vLLM,
  returns evicted prefixes.

A harness that compacts its history starts the prompt over itself; that drop
in reuse isn't a routing fault. Leave cross-model KV transfer
(`global.integrations.kv_transfer`) off for agent entrypoints.
