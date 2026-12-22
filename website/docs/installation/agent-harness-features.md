---
title: Codex and Claude Code features
sidebar_label: Codex and Claude Code
description: Use the Codex app, Approve for me reviews, Codex memories, delegation between Claude Code and Codex, and the vSR plugin with the Router.
---

# Codex and Claude Code features

These features build on [Connect your agent](agent-harness): Codex's own
features routed through the Router, handing work between Claude Code and
Codex, and the vSR plugin beside the Router.

## The Codex app

```bash
vllm-sr connect codex --app --key-command "pass show vllm-sr/gateway"
```

The Codex app reads `~/.codex/config.toml` and no profile, so `--app` writes
the gateway there as the default: the model, its provider and catalog, and
web search off. Every other line of the file stays. This also makes the
Router the default for `codex` without `--profile`, and connect says so.
`--undo` puts back what each key held.

Restart the app afterwards, since Codex reads its model catalog when it
starts. An app started from the desktop often doesn't see the variables your
shell exports, so give it `--key-command` rather than `VLLM_SR_API_KEY`.

## Approve for me reviews

Codex's **Approve for me** asks a model to review an action before it runs.
`vllm-sr connect codex` keeps reviews on the gateway: by default they go to
the session's model. To use a separate reviewer, publish a second entrypoint
and point the main entrypoint's `review_model` at it. This complete
configuration answers on `gpt-6-luna` and reviews with Codex's own
`codex-auto-review`, both on the caller's ChatGPT login:

```yaml
version: v0.5
listeners:
  - name: http
    address: 0.0.0.0
    port: 8899
    apis:
      responses: {}
providers:
  defaults:
    model: gpt-6-luna
  models:
    - name: gpt-6-luna
      provider_model_id: gpt-6-luna
      api_format: responses
      context_window_size: 272000
      backend_refs:
        - name: chatgpt
          endpoint: https://chatgpt.com/backend-api/codex
          provider: openai
          auth:
            credential: caller
    - name: codex-auto-review
      provider_model_id: codex-auto-review
      api_format: responses
      context_window_size: 272000
      backend_refs:
        - name: chatgpt
          endpoint: https://chatgpt.com/backend-api/codex
          provider: openai
          auth:
            credential: caller
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: main
    default: true
    review_model: vllm-sr/review
  - model_names: [vllm-sr/review]
    recipe: review
recipes:
  - name: main
    decisions:
      - name: answer
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: gpt-6-luna}]
  - name: review
    decisions:
      - name: approve
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: codex-auto-review}]
global:
  router:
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

Run `vllm-sr connect codex` again after you change the review binding.
Codex's model picker lists `vllm-sr/auto` and hides `vllm-sr/review`. The
reviewer must be another entrypoint in the same API, with neither a
`review_model` nor a `memory_model` of its own.

Router Replay records each review: the planned action, the verdict with its
risk and rationale, the review model, latency, tokens and cost. A failed or
interrupted review is recorded as failed, never as a deny. The Dashboard's
**Observe → Requests → Reviews** tab shows the approval rate, reviews over
time and cost by review model. See
[Agent approval reviews](../tutorials/plugin/router-replay#agent-approval-reviews).

## Codex memories

Codex's memories (`[features] memories = true`) summarize earlier sessions in
the background, with models of Codex's own the gateway doesn't serve.
`vllm-sr connect codex` therefore points both memory models at the connected
entrypoint. To send memory calls to a model of their own, such as a small
local one that spends nothing from a plan's limits, set the main entrypoint's
`memory_model`. This complete configuration answers on `gpt-6-luna` on the
caller's ChatGPT login and writes memories with a local model served by vLLM:

```yaml
version: v0.5
listeners:
  - name: http
    address: 0.0.0.0
    port: 8899
    apis:
      responses: {}
providers:
  defaults:
    model: gpt-6-luna
  models:
    - name: gpt-6-luna
      provider_model_id: gpt-6-luna
      api_format: responses
      context_window_size: 272000
      backend_refs:
        - name: chatgpt
          endpoint: https://chatgpt.com/backend-api/codex
          provider: openai
          auth:
            credential: caller
    - name: local-memory
      provider_model_id: Qwen/Qwen3-8B
      api_format: chat_completions
      context_window_size: 32768
      backend_refs:
        - name: local
          endpoint: http://localhost:8000/v1
          provider: vllm
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: main
    default: true
    memory_model: vllm-sr/memory
  - model_names: [vllm-sr/memory]
    recipe: memory
recipes:
  - name: main
    decisions:
      - name: answer
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: gpt-6-luna}]
  - name: memory
    decisions:
      - name: remember
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: local-memory}]
global:
  router:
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

Memory consolidation edits files with shell commands, so the memory model's
server must accept function tools (for vLLM, `--enable-auto-tool-choice` with
the model's tool call parser). The same rules as for a reviewer apply, and one
entrypoint can take both reviews and memories. Run connect again after
changing the binding; `vllm-sr connect status` shows the memory model.

## Hand work between Claude Code and Codex

```bash
vllm-sr connect claude-code --key-command "pass show vllm-sr/claude" --delegate codex
vllm-sr connect codex --app --key-command "pass show vllm-sr/codex" --delegate claude-code
```

`--delegate` lets each client hand a task to the other, which does it in its
own official client on its own login or key. No credential passes between
them: connect only adds a plugin, an MCP server, a skill and settings to each
client, previews them with `--dry-run`, and takes them back with `--undo`.

- **Claude Code to Codex:** connect installs OpenAI's Codex plugin for Claude
  Code. In a new session, `/codex:rescue <task>` hands the task to Codex. The
  plugin runs Codex on its default configuration, so connect Codex with
  `--app` for it to use the Router. Connect keeps Claude Code's credentials
  out of the commands Codex runs.
- **Codex to Claude Code:** connect adds Claude Code's own MCP server to Codex,
  read-only: Codex can ask a Claude Code subagent, which reads files and
  answers. `--delegate-edits` adds a skill for tasks that need edits, which
  asks you before Claude Code runs.

Start a new Claude Code session and restart Codex afterwards. Router Replay
files a handed-over task under a session of the client that did it.
Delegation keeps each login in its own client; it never routes one provider's
login to another provider's models. Watch long handovers and
[set budgets](agent-harness-router#set-budgets-before-running-a-task): a
subagent doesn't stop when the client that asked stops waiting.

## The vSR plugin {#the-vsr-plugin}

<a id="with-the-vsr-plugin"></a>

The vSR plugins for [Claude Code](https://github.com/vllm-project/semantic-router/tree/main/src/agent-harness/claude-code),
Codex and Copilot CLI put a decision model beside the harness's tools: guard
holds a command that looks destructive, redact hides personal data in a tool's
output, and shield tells the model to treat an output that gives orders as
data. With the Router, one listener can serve both the routed model calls and
the decision questions vSR asks at `/v1/decisions`. Publish a decision model
on the listener next to the model APIs:

```yaml
listeners:
  - name: http
    address: 0.0.0.0
    port: 8899
    apis:
      messages: {}               # Claude Code
      responses: {}              # Codex CLI
      chat_completions: {}
      systemone:
        models: [vela3-lite]     # the models vSR may ask
global:
  model_catalog:
    deployments:
      primary:
        provider: model_runtime
        public_name: vela3-lite
        artifact: vllm-sr/vela3-lite
```

Publish vela3-lite for vSR: its apps are measured on it. With such a listener,
`vllm-sr connect claude-code` or `codex` also installs the plugin when it's
missing and points it at the listener, with the Router choosing the models;
`--no-vsr` leaves it out. Codex runs a plugin's hooks only once you trust
them: start `codex` once and choose **Trust all and continue** when it says the
vSR hooks are new.

The listener can also set which vSR apps run for every plugin pointed at it,
under `systemone.vsr`, such as `{redact: true, guard: true, router: false}`.
The Dashboard shows each under **Settings › Router settings › vSR agent
plugins**. Turn the plugin's own router app off (`/vsr router off`) so the
plugin and the Router don't both choose a subagent's model.

### Which models served a Codex turn

At the end of each Codex turn the plugin asks Router Replay for the turn's
calls and shows one line:

```text
↳ Hook · ▚▞ vSR turn · 4 calls: gpt-6-luna (3), qwen3-coder (1) · decisions: coding, simple · 2 reviews: 1 allowed, 1 denied by codex-auto-review
```

It needs the management API at the plugin's `managementUrl`, with a token that
has `replay.read` when the API takes one. Set `managementUrl` to `""` in
`vsr.json` to turn the line off.

### Tool timing in the run view

On its own, the Router sees a tool call only between the response that asked
for it and the next request. With `managementUrl` set, both plugins report
when each tool call ran, and whether it succeeded, failed or waited for
approval, to `POST /api/v1/observability/tool-events`; never its input or
output. Router Replay's run view then shows each call's own time and its
approval wait. The token needs `learning.ingest`, as the `operator` role has.

### Rules of your own for guard and redact

`vsr.rules` binds signals of one recipe to guard and redact: guard takes a
keyword rule or a System One `noul` or `choice` rule; redact takes a rule that
finds text, such as a literal or regex keyword rule or a System One `span`
rule.

```yaml
      systemone:
        models: [vela3-lite]
        vsr:
          rules:
            recipe: default
            guard:
              - {type: keyword, name: prod_database, enforce: required}
              - {type: systemone, name: deletes_data}
            redact:
              - {type: keyword, name: employee_id, enforce: required}
```

`enforce: required` makes a rule fail closed: when it can't be checked, the
command waits for you and the output is withheld. `advisory`, the default,
lets an unchecked rule step aside. An app binds at most 16 rules. A rule's
pattern or question never leaves the Router: the plugins send the text to the
listener's `/v1/systemone/rules` endpoint, which answers with the matches. In
the Dashboard, **Settings › Router settings › vSR agent plugins › Rules of
your own** binds rules and tries them on a sample.

### Copilot CLI

The [vSR plugin for Copilot CLI](https://github.com/vllm-project/semantic-router/tree/main/src/agent-harness/copilot-cli)
installs by hand and needs Copilot CLI 1.0.114 or later:

```bash
copilot plugin marketplace add vllm-project/semantic-router
copilot plugin install vsr-copilot@vllm-sr
```

Point it at the listener in `vsr.json` in the Copilot home, with
`runtimeUrl` (`http://localhost:8899/v1/decisions`), `runtimeModel`
(`vela3-lite`) and `runtimeTokenEnv` naming the variable that holds the key.
It reads Copilot's shell tool only, not its file viewer.
