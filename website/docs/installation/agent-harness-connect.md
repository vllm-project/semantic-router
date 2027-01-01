---
title: vllm-sr connect reference
sidebar_label: vllm-sr connect
description: What vllm-sr connect checks and writes for each agent harness, its options, --check, --launch, status, settings by hand, and troubleshooting.
---

# `vllm-sr connect` reference

`vllm-sr connect <harness>` points an agent harness at the Router. This page
covers what it checks and writes, its options, and the settings it writes if
you'd rather write them by hand. For the walkthrough, see
[Connect your agent](agent-harness).

## Before it writes

1. **It finds the Router.** It reads `--config` (`config.yaml` by default),
   and the gateway is that configuration's first listener; `--base-url` names
   another. With no configuration in the current directory, it reads the one
   the local Router serves now, as `vllm-sr config get` does. When nothing
   answers there, it starts the Router from that configuration with the images
   this machine has; `--no-serve` leaves it stopped.
2. **It checks the selected entrypoint.** If a local entrypoint requires a
   key through `client_auth`, set `VLLM_SR_API_KEY` or use a supported key
   helper. When setting up the vSR plugin for Claude Code or Codex, connect
   also checks the local System One model the plugin will call. By default
   this is the first one published by the selected listener. If that model
   is protected, provide a key it accepts even when Chat is public.
   Without the required key, connect stops before writing settings.
   Use `--no-vsr` to skip plugin setup. The plugin cannot run `--key-command`,
   so that option also skips plugin setup.
3. **It refuses a Router that can't serve every decision:** one still in setup,
   or a decision whose models have nowhere to send calls. For the Router that
   runs now, it asks each bound model for a short reply, and refuses while a
   decision has no model that answers. A decision that answers by itself, such
   as one that blocks a request, needs no model.
4. **It reports three checks**, each on its own line:
   - `Router configuration`: what the configuration lacks for this harness, from
     the harness's file in [`recipes/harnesses/`](https://github.com/vllm-project/semantic-router/tree/main/recipes/harnesses);
   - `Basic reply`: a plain request in the harness's protocol gets an answer;
   - `Streamed tool loop`: a streamed tool call, then the answer once its
     result goes back. A model that answers without calling the tool leaves
     this `not tested`, a warning.

These probes carry `x-vsr-probe: connect`, so Router Replay records them as
probes and the Dashboard's **Requests** page lists no agent run for them.

## What it writes

It shows the change and asks before writing. It writes every file or none,
keeps each file's mode, and changes only the keys it owns.

| Harness | File | Key | Limits it sets |
| --- | --- | --- | --- |
| Claude Code | `env` in `~/.claude/settings.json`; `--scope project` writes `.claude/settings.local.json` | In the file, readable by you only | `CLAUDE_CODE_MAX_CONTEXT_TOKENS`, `CLAUDE_CODE_MAX_OUTPUT_TOKENS` |
| Codex CLI | The `~/.codex/vllm-sr.config.toml` profile and its model catalog; `--app` writes `~/.codex/config.toml` | `env_key = "VLLM_SR_API_KEY"` | `model_context_window` and the catalog entry |
| Pi | A `vllm-sr` provider in `~/.pi/agent/models.json` | `$VLLM_SR_API_KEY` | `contextWindow`, `maxTokens` |
| OpenCode | A `vllm-sr` provider in `~/.config/opencode/opencode.json` | `env: [VLLM_SR_API_KEY]` | `limit.context`, `limit.output` |
| OpenClaw | `models.providers` in `~/.openclaw/openclaw.json` | `${VLLM_SR_API_KEY}` | `contextWindow`, `maxTokens` |
| DeepSeek Harness | The profile's `~/.dsh/profiles/<profile>/cordis.patch.yml` | `apiKeyEnv: VLLM_SR_API_KEY` | `contextWindow`, `maxTokens` |
| Antigravity | `gateway` and `models` in `~/.gemini/config/config.json`, and a hook in `hooks.json` | In the file, readable by you only | `maxOutputTokens`, `maxInputTokens` |
| Copilot CLI | `COPILOT_PROVIDER_*` in `~/.copilot/vllm-sr.env` (`$COPILOT_HOME`), a shell file to load | `"${VLLM_SR_API_KEY}"` when it is loaded | `COPILOT_PROVIDER_MAX_PROMPT_TOKENS`, `COPILOT_PROVIDER_MAX_OUTPUT_TOKENS` |

- **Codex vSR plugin.** The plugin prefers `VSR_RUNTIME_TOKEN` over the gateway
  key. If you set `VSR_RUNTIME_MODEL`, `connect codex` checks that model and keeps
  the listener default in `vsr.json`. When `VSR_RUNTIME_URL` selects a different
  endpoint, connect skips the local System One key check and removes the
  plugin's reference to the gateway key. Set `VSR_RUNTIME_TOKEN` if that endpoint
  requires a key. Rerun connect when you change the runtime URL or model.
- **Context window:** the smallest `context_window_size` of the models the
  entrypoint can reach; a catalog model without one takes its card's limit.
  When a model states none, connect names it and sets none. `--context-window`
  sets it either way.
- **Output limit:** 32000, or the smallest `max_output_tokens` of those models
  when that is lower.
- **Antigravity's limits:** the output limit as `maxOutputTokens`, at most a
  quarter of the context window, and the rest of the window as
  `maxInputTokens`. Given the whole window as `maxTokens`, or most of a small
  window for output, agy fails every turn with
  `maxMessageTokens must be positive, got 0`.
- **Claude Code's WebSearch:** when no model the entrypoint reaches can run a
  web search, connect adds `WebSearch` to `permissions.deny`, and takes the
  rule out again once one can.
- **Copilot CLI's shell file:** Copilot CLI reads its gateway only from the
  environment. The file holds no key, and first unsets what a shell may still
  hold for another provider and Copilot CLI would use over it: the key, the key
  command, bearer token, providers file, headers and wire model. `--launch`
  leaves them out the same way. So `--api-key-env` can't name one of these,
  or a variable the file sets; `COPILOT_PROVIDER_API_KEY` itself is fine. Its
  output limit is at most a quarter of the window, and its prompt limit the
  rest, since it assumes 128,000 prompt tokens otherwise.
- **Comments:** a file whose comments connect can't keep, such as Pi's
  `models.json` or an OpenClaw file with comments, is refused, not rewritten.
- **Settings that win:** Claude Code's project settings in the directory it
  starts in, a trusted Codex project's `.codex/config.toml` that sets `model`,
  and an OpenCode project's `opencode.json` that sets `model` all win over
  what connect writes. Connect warns about them after writing.

## Options

| Option | What it does |
| --- | --- |
| `--config FILE` | The Router configuration to read, `config.yaml` by default. |
| `--base-url URL` | Another gateway origin than the configuration's first listener. |
| `--model NAME` | Another entrypoint than `vllm-sr/auto`. |
| `--scope project` | Claude Code: write the project's `.claude/settings.local.json`, kept out of git. |
| `--dry-run` | Show what it would write, and write nothing. |
| `--check` | Also run the harness once through the Router (below). |
| `--launch [-- ARGS]` | Start the harness through the Router for one session; write nothing. |
| `--worktree new[:NAME]` or `PATH` | With `--launch`: start in a new git worktree on its own branch, or an existing one. |
| `--home DIR` | With `--launch`: use another harness home, such as one signed in to a second account. |
| `--key-command CMD` | Have the harness run a command that prints the key, rather than store it. |
| `--api-key-env NAME` | Read the key from another variable than `VLLM_SR_API_KEY`. |
| `--yes` | Write without asking. |
| `--context-window N` | The context window to give the harness. |
| `--status-line` | Claude Code: show which models answered the session in its status line. |
| `--app` | Codex: make the Router the default in `config.toml`, for the Codex app. |
| `--delegate HARNESS` | Let Claude Code and Codex hand tasks to each other ([how](agent-harness-features#hand-work-between-claude-code-and-codex)). |
| `--profile NAME` | DeepSeek Harness: the dsh profile to connect, `web` by default. |
| `--no-vsr` | Leave the vSR plugin out when the listener serves System One. |
| `--no-serve` | Don't start the Router when nothing answers. |
| `--undo` | Put back what each setting held before the first run. |

`vllm-sr connect --help` lists every option.

## Check a connection {#check-and-status}

```bash
vllm-sr connect codex --check
vllm-sr connect claude-code --dry-run --check   # check the settings it would write
vllm-sr connect status
```

`--check` runs the harness itself, headless, in an empty temporary directory:
`claude -p`, `codex exec --profile vllm-sr`, `pi --mode json`, `opencode run`,
`openclaw agent --local`, `dsh --profile headless`, `agy -p`, or `copilot -p`
(in a Copilot home of its own, allowed only the check's command). It asks the
harness to run `cat` on a file holding a new token and answer with its output,
which the model can't know without running the tool, and stops it after 120
seconds. It spends a few short model calls on your key or login. Each step gets
a line:

- `Harness`: found on `PATH`, with its version.
- `Login`: the gateway accepted the harness's key or login.
- `Tool round trip`: the command ran and the model answered with its output.
- `Approval review` (Codex with a `review_model`): a review reached the review
  entrypoint.
- `Exit`: the harness finished in time with status 0.

Pi, OpenCode and Antigravity have no allowlist for a single command, so they
run whatever the model asks for, in that empty directory.

`vllm-sr connect status` lists each connection: the files written and whether
they still hold what connect wrote, the gateway, the entrypoint, the context
window, and whether the gateway answers a short request now. Under
`overridden here` it names project settings in the current directory that win
over the connection, so run it where you start the harness. `--json` prints
the same as JSON.

## Launch a session without writing settings {#try-it-without-writing-anything}

```bash
vllm-sr connect claude-code --launch
vllm-sr connect codex --launch -- exec "fix the failing test"
vllm-sr connect codex --launch --worktree new:fix-auth
```

`--launch` runs the same checks, then starts the harness through the gateway
for one session and exits with its status. The settings go on the command line
or in a temporary file only you can read, removed when the harness exits, so
they win over your user and project settings. Arguments after `--` go to the
harness.

- `--worktree new:NAME` runs `git worktree add -b vllm-sr/NAME` beside the
  checkout, from its committed `HEAD`. `--worktree PATH` uses an existing
  worktree.
- Every call of the session carries its id in `x-vsr-session-id`, so Router
  Replay files the whole session, subagents included, under it.
- `vllm-sr connect sessions` lists launched sessions with what is left of each:
  uncommitted changes and unmerged commits in their worktrees, and the steps
  that remove a worktree without losing work. It removes nothing itself.

Pi and OpenClaw read providers only from their configuration, so they have no
`--launch`.

## Fetch the key with a command {#fetch-the-key-with-a-command}

```bash
vllm-sr connect claude-code --key-command "pass show vllm-sr/gateway"
```

Where exporting `VLLM_SR_API_KEY` is awkward, such as for an IDE that starts
the harness, `--key-command` writes a command that prints the key, and the
harness runs it: Claude Code as its `apiKeyHelper`, Codex as its provider's
`auth` command, Pi as `"apiKey": "!<command>"`. Connect runs it only to probe
the gateway and never prints what it prints. A command that fails, prints
nothing, or takes longer than the harness waits (5 seconds for Codex, 10 for
Pi) stops connect before anything is written. OpenCode, OpenClaw and
Antigravity run no command for a key.

## Settings by hand

**Claude Code** reads these from the `env` of its settings:

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://localhost:8899",
    "ANTHROPIC_AUTH_TOKEN": "<the entrypoint's API key, or any value without one>",
    "ANTHROPIC_API_KEY": "",
    "ANTHROPIC_MODEL": "vllm-sr/auto",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "vllm-sr/auto",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "vllm-sr/auto",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "vllm-sr/auto",
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "32000",
    "CLAUDE_CODE_GATEWAY_HINT_HEADERS": "1"
  }
}
```

`ANTHROPIC_API_KEY` is empty so a key your shell exports isn't sent beside the
gateway's. `CLAUDE_CODE_GATEWAY_HINT_HEADERS` has Claude Code send each
request's class and subagent type, which the
[agent signal](../tutorials/signal/heuristic/agent) routes on.

**Codex** reads the profile `~/.codex/vllm-sr.config.toml` when started with
`codex --profile vllm-sr`:

```toml
model = "vllm-sr/auto"
model_provider = "vllm-sr"
web_search = "disabled"

[model_providers.vllm-sr]
name = "vLLM Semantic Router"
base_url = "http://localhost:8899/v1"
wire_api = "responses"
env_key = "VLLM_SR_API_KEY"
```

Leave `env_key` out for a public entrypoint. Codex refuses to start while
the variable it names is unset. Connect also writes a model catalog,
`vllm-sr.models.json`, so Codex knows the entrypoint's window. It turns off
tool search, which the Router doesn't serve, and the `apply_patch` custom tool,
which a Messages backend takes only where the operator accepts
`tools.custom.format`. Run connect again after updating Codex.

**Pi** reads a provider in `models.json`:

```json
{
  "providers": {
    "vllm-sr": {
      "name": "vLLM Semantic Router",
      "baseUrl": "http://localhost:8899/v1",
      "api": "openai-completions",
      "apiKey": "$VLLM_SR_API_KEY",
      "compat": {"sendSessionAffinityHeaders": true, "sessionAffinityFormat": "openrouter"},
      "models": [{"id": "vllm-sr/auto", "maxTokens": 32000, "contextWindow": 131072}]
    }
  }
}
```

**Copilot CLI**, to keep the provider in `providers.json` instead of the file
`vllm-sr connect copilot-cli` writes: Copilot CLI uses it only while
`COPILOT_PROVIDER_BASE_URL` is unset, doesn't add `/v1` to `baseUrl`, and reads
`apiKey` as the key itself, so keep the file private:

```json
{
  "providers": [
    {"name": "vllm-sr", "type": "openai", "baseUrl": "http://localhost:8899/v1", "apiKey": "<the entrypoint's API key>"}
  ],
  "models": [
    {"id": "auto", "provider": "vllm-sr", "wireModel": "vllm-sr/auto"}
  ]
}
```

Then run `copilot --model vllm-sr/auto`. Set `maxPromptTokens` and
`maxOutputTokens` on the model entry to the recipe's smallest limits; Copilot
CLI assumes 128,000 prompt tokens otherwise.

**VS Code:** install the
[extension](https://github.com/vllm-project/semantic-router/tree/main/src/agent-harness/vscode),
set `vllm-sr.gatewayUrl`, run **vLLM Semantic Router: Set Gateway API Key**
when the entrypoint requires a key, and set `vllm-sr.maxInputTokens` to the recipe's
smallest context window. After each reply, the status bar shows the model the
Router chose.

## Troubleshooting

`vllm-sr connect status` sends one short request with the key the harness
would send, and the Router logs a line for each request it refuses.

| Symptom | Check | Fix |
| --- | --- | --- |
| The gateway returns `401 invalid_api_key`. | `vllm-sr connect status` says `the gateway did not accept the key`. | Export the current key as `VLLM_SR_API_KEY` and connect again. Codex and Pi read the variable when they start. In VS Code, run **Set Gateway API Key**. |
| Codex: ``Missing environment variable: `VLLM_SR_API_KEY` ``. Pi: `No API key found for vllm-sr.` | `status` says `not probed: $VLLM_SR_API_KEY is not set`. | Export the key before you start the harness, or connect with `--key-command`. |
| `Connection refused`, or Codex keeps `Reconnecting...`. | `status` says `no connection`. | Start the Router, or connect with the `--config` it serves or with `--base-url`. |
| A `--key-command` fails or prints nothing. | `status` runs the command as the harness does. | Make the command print the key, such as by unlocking the password store. |
| `404 model_not_found` for a model you didn't choose. | `GET /v1/models` lists what the gateway serves; `status` names project settings that win. | Point the harness at an entrypoint, or add the name to an entrypoint's `model_names` ([Model names the harness picks itself](agent-harness-router#model-names-the-harness-picks-itself)). |
| Pi answers `401` though `VLLM_SR_API_KEY` is right. | `status` says Pi holds a key of its own for `vllm-sr` in `auth.json`. | Remove that entry from Pi's `auth.json`. |
| `Prompt is too long`, or `context_length_exceeded`. | `status` shows the context window the harness was given. | Connect again after the recipe's models change, or pass `--context-window`. |
| The reply is a policy's message, or starts `Response blocked`. | The request's Replay record is `request_rejected`; the response has `x-vsr-response-path: blocked`. | A decision's [blocking response](../tutorials/plugin/fast-response#block-a-request) or a [response guard](../tutorials/plugin/response-guard) refused it. Change the rules if they refuse what they shouldn't. |
| `--check` shows `not observed` for `Approval review`. | The Router logs a decision for `vllm-sr/review` when a review reached it. | Without such a line the model ran the command without asking; that doesn't fail the check. |
| The **Requests** page shows nothing. | `GET /api/v1/observability/replays` answers 404. | Replay is on by default; remove `enabled: false` from the `router_replay` plugin and restart. |
| Connect stops with `so every call would be refused` for a login gateway. | The caller backends name the other provider. | Point Claude Code at `anthropic` caller backends and Codex at `openai` ones ([logins](agent-harness-router#use-the-harnesss-own-login)). |
| A spend budget refuses the call: `out of budget`. | The reply carries `x-vsr-budget-scope`. | Raise the limit, or start a new session. See [Spend budgets](../tutorials/global/api-and-observability#spend-budgets). |
