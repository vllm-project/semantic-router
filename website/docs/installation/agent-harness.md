---
title: Connect your agent
sidebar_label: Connect your agent
sidebar_position: 3
description: Point Claude Code, Codex, Pi, OpenCode, OpenClaw, DeepSeek Harness or Antigravity at the Router with one vllm-sr connect command, check it, and undo it.
---

# Connect your agent

Your agent harness keeps its agent loop, tools and task state; the Router
picks the model for each of its calls. `vllm-sr connect <harness>` points the
harness at the Router's entrypoint, `vllm-sr/auto`, in one command: it shows
the change to the harness's settings, writes it once you agree, and can check
the connection and undo it.

**Before you start,** have a running Router whose decisions all have a model,
as [Quickstart: Router mode](quickstart.md) leaves it. If the selected
entrypoint requires an API key, export it first:

```bash
export VLLM_SR_API_KEY='<your entrypoint key>'
```

## Start from a recipe

```bash
vllm-sr serve --recipe 'https://recipes.vllm-sr.ai/r/software-engineering?style=closed-models'
# bind each decision's models in the Dashboard, then activate
vllm-sr connect claude-code --check
```

A routing recipe's configuration already gives every supported harness what
it needs from the Router: session headers, limits, and the protocol losses it
accepts. One Router started from a recipe serves Claude Code, Codex and the
others together. With a configuration of your own, `vllm-sr connect` reports
what it lacks for the harness; [Router settings for agent
harnesses](agent-harness-router.md) lists them.

## Supported harnesses

| Harness | Connect it | Then start it |
| --- | --- | --- |
| [Claude Code](#claude-code-and-codex-cli) | `vllm-sr connect claude-code` | `claude` |
| [Codex CLI](#claude-code-and-codex-cli) | `vllm-sr connect codex` | `codex --profile vllm-sr` |
| [Pi](#pi) | `vllm-sr connect pi` | `pi --provider vllm-sr --model vllm-sr/auto` |
| [OpenCode](#opencode) | `vllm-sr connect opencode` | `opencode` |
| [OpenClaw](#openclaw) | `vllm-sr connect openclaw` | `openclaw gateway restart` |
| [DeepSeek Harness](#deepseek-harness) | `vllm-sr connect deepseek-harness` | `dsh web` |
| [Antigravity](#antigravity) | `vllm-sr connect antigravity` | `agy` |
| [Copilot CLI](#copilot-cli) | `vllm-sr connect copilot-cli` | `copilot --model vllm-sr/auto` |

Each is **Supported**: it passes the twelve checks of [agent harness
support](agent-harness-support), from connecting to a recorded real session
replayed in CI. Copilot CLI is in **Preview**: it connects and the Router knows
it, with no recorded session yet. [VS Code](#vs-code) connects by hand.

## What `vllm-sr connect` does

- **Checks the Router first.** It reads the configuration in the current
  directory (`--config` names another), or else the one the local Router
  serves. It refuses while a decision has no model that answers, and names it.
  It then sends a basic reply and a streamed tool loop through the Router, in
  the harness's own protocol.
- **Shows the change, then writes it.** Only the keys it owns change; the rest
  of the harness's settings stay. It sets the harness's context window to the
  smallest window of the models the entrypoint reaches.
- **`--check`** also runs the harness itself once through the Router, on a
  small task that needs a tool call.
- **`--dry-run`** shows what it would write and writes nothing.
- **`--launch`** starts the harness through the Router for one session and
  writes no settings (all but Pi and OpenClaw).
- **`--undo`** puts back what each setting held before.
- **`vllm-sr connect status`** lists every connection and whether its gateway
  answers now.

The [`vllm-sr connect` reference](agent-harness-connect.md) covers every option
and what each harness's files hold.

## Claude Code and Codex CLI

<a id="claude-code"></a><a id="codex"></a>

```bash
vllm-sr connect claude-code --check
vllm-sr connect codex --check
codex --profile vllm-sr
```

- **Claude Code** gets the `env` block of `~/.claude/settings.json`;
  `--scope project` writes `.claude/settings.local.json` instead.
- **Codex** gets its own profile, `~/.codex/vllm-sr.config.toml`, so it uses
  the Router only when started with `--profile vllm-sr`. `--app` makes the
  Router Codex's default instead, for the Codex app.

A project's own settings can win over what connect writes: a
`.claude/settings.json` that sets the model, or a trusted project's
`.codex/config.toml`. Connect warns about them, and `vllm-sr connect status`
run in that directory names them.

**More for Claude Code and Codex:**

- <a id="approve-for-me-reviews"></a>**Approve for me reviews:** Codex's
  approval reviews can go to a model of their own. See
  [Approve for me reviews](agent-harness-features.md#approve-for-me-reviews).
- <a id="codex-memories"></a>**Codex memories:** send memory writing to a
  small local model. See [Codex memories](agent-harness-features.md#codex-memories).
- <a id="one-gateway-for-claude-code-and-codex"></a>**One gateway for both:**
  give each harness its own entrypoint on one Router. See
  [One gateway for Claude Code and Codex](agent-harness-router.md#one-gateway-for-claude-code-and-codex).
- **Their own logins:** Claude Code on a Claude subscription and Codex on
  ChatGPT can use the Router without an API key. See
  [Use the harness's own login](agent-harness-router.md#use-the-harnesss-own-login).
- **The vSR plugin:** guard, redact and shield in the harness, with the Router
  choosing the models. See [The vSR plugin](agent-harness-features.md#the-vsr-plugin),
  including <a id="tool-timing-in-the-run-view"></a>[tool timing in the run
  view](agent-harness-features.md#tool-timing-in-the-run-view) and
  <a id="rules-of-your-own-for-guard-and-redact"></a>[rules of your own for
  guard and redact](agent-harness-features.md#rules-of-your-own-for-guard-and-redact).
- **Hand work between them:** `--delegate` lets each client hand a task to the
  other. See [Hand work between Claude Code and Codex](agent-harness-features.md#hand-work-between-claude-code-and-codex).

## Pi

```bash
vllm-sr connect pi --check
pi --provider vllm-sr --model vllm-sr/auto
```

Connect adds a `vllm-sr` provider to Pi's `models.json` (in `~/.pi/agent`)
beside your other providers. Pi is not made the default: select the provider
as above, or with `/model`. Pi reads the key from `VLLM_SR_API_KEY` each time;
a key Pi stored for `vllm-sr` in its `auth.json` would win, so connect refuses
while one is there.

## OpenCode

```bash
vllm-sr connect opencode --check
opencode
```

Connect adds a `vllm-sr` provider to `opencode.json` (in
`~/.config/opencode`) and makes `vllm-sr/auto` the default model. An
`opencode.json` in a project that sets `model` wins there, and connect says
so.

## OpenClaw

```bash
vllm-sr connect openclaw --check
openclaw gateway restart
```

Connect adds a `vllm-sr` provider to `openclaw.json` (in `~/.openclaw`) and
makes it the default model. OpenClaw's gateway loads the provider when it
restarts. The file keeps `${VLLM_SR_API_KEY}` rather than the key.

## DeepSeek Harness

```bash
dsh web    # once, so dsh creates its web profile
vllm-sr connect deepseek-harness --check
dsh web
```

Connect writes a `vllm-sr` provider into the `web` profile's patch,
`~/.dsh/profiles/web/cordis.patch.yml`. Use `--profile headless` to connect
`dsh headless` instead.

dsh requires a key even for a public entrypoint. If `VLLM_SR_API_KEY` is
unset, connect prints a start command with a placeholder for that entrypoint,
such as `VLLM_SR_API_KEY=vllm-sr-no-key dsh web`. For a protected entrypoint,
export its key as `VLLM_SR_API_KEY` before running connect and keep it set
when starting dsh.

## Antigravity

```bash
vllm-sr connect antigravity --check
agy
```

Connect turns on Antigravity's gateway mode in
`~/.gemini/config/config.json`, so `agy`, the Antigravity app and its IDE
extensions send every model call to the Router with no Google sign-in. It also
adds a hook that turns off `search_web`, which needs Google Search. Over plain
`http://`, the Router must be on a loopback address; use HTTPS for a remote
one.

## Copilot CLI

```bash
vllm-sr connect copilot-cli --check
. ~/.copilot/vllm-sr.env
copilot --model vllm-sr/auto
```

Copilot CLI reads its bring-your-own-key provider only from the environment,
so connect writes the variables to `vllm-sr.env` in the Copilot home
(`$COPILOT_HOME`, by default `~/.copilot`); load it in the shell that starts
`copilot`, or add the `.` line to your shell's startup file. It is written for a
POSIX shell such as bash or zsh; fish cannot load it. With the provider set,
Copilot CLI needs no GitHub sign-in.

## VS Code

<a id="vs-code-and-copilot-cli"></a>

VS Code connects by hand, in **Preview**: the [vLLM-SR extension](https://github.com/vllm-project/semantic-router/tree/main/src/agent-harness/vscode)
puts the Router's entrypoints in the chat model picker. Set
`vllm-sr.gatewayUrl` to the Router's address. See
[Settings by hand](agent-harness-connect.md#settings-by-hand).

## Troubleshooting

| What you see | Fix |
| --- | --- |
| `401 invalid_api_key` | Export the entrypoint's current key as `VLLM_SR_API_KEY` and run connect again. `vllm-sr connect status` says whether the gateway accepts the key. |
| "Connection refused", or Codex keeps "Reconnecting" | Start the Router (`vllm-sr serve`), or connect again with the right `--config` or `--base-url`. |
| `404 model_not_found` | The harness asked for a model the Router doesn't publish, often from a project's own settings. See [Model names the harness picks itself](agent-harness-router.md#model-names-the-harness-picks-itself). |
| "Prompt is too long", or `context_length_exceeded` | Run connect again after the recipe's models change, or pass `--context-window`. |
| `vllm-sr connect` refuses to write | A decision has no model that answers. Bind one in the Dashboard and activate. |

The [full troubleshooting table](agent-harness-connect.md#troubleshooting)
covers keys fetched by a command, logins and spend budgets.

## Next

- [Router settings for agent harnesses](agent-harness-router.md): sessions,
  limits, timeouts and the harness's own login.
- [Codex and Claude Code features](agent-harness-features.md): reviews,
  memories, delegation and the vSR plugin.
- [Agent harness support](agent-harness-support): how each harness is
  checked.
- [Quickstart: Engine mode](../model-runtime/get-started/quickstart.md): serve
  a decision model on its own.
