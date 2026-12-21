---
title: Connect an agent harness
description: Connect an agent harness to a stable model API with explicit routing policy, model limits, and session continuity.
---

# Connect an agent harness

Point your harness at a Router entrypoint such as `vllm-sr/auto`. The harness
owns the agent loop, tools, and task state; the Router selects models or runs a
bounded multi-model workflow under your policy. Inference backends execute the
model calls.

[Install the Router](installation.md) first, or
[ask an agent to install it](agent).

## Choose the inference connection

Configure the harness's model provider. Setting names vary by harness version.

| Setting | What to use |
| --- | --- |
| Inference address | The public inference listener or gateway. The local Quickstart uses `http://localhost:8899`; the management API and Dashboard have different addresses. |
| Client protocol | OpenAI Chat Completions, OpenAI Responses, or Anthropic Messages, matching the requests your harness sends. |
| Public model ID | `vllm-sr/auto` for the default policy, or a published entrypoint from `GET /v1/models`. |
| Authentication | The credentials required by your inference listener or gateway. Backend provider credentials are configured separately by the operator. |
| Model limits and capabilities | Context, output, tools, vision, and reasoning settings that the selected recipe can support. |

Clients may append `/v1` themselves. Check that the final path matches:

| Client API | Final request path | Requirement |
| --- | --- | --- |
| Chat Completions | `POST /v1/chat/completions` | Send the Chat Completions request shape. |
| Responses | `POST /v1/responses` | The Router's `global.services.response_api` and its store must be available. |
| Messages | `POST /v1/messages` | Send the Messages request shape and an appropriate `anthropic-version` header. |

Client and backend protocols can differ, within the [compatibility
matrix](protocol-compatibility). Free-form custom tools cannot reach a Messages
backend; Codex CLI has additional limits listed there. Keep credentials in the
harness's supported secret store or environment bindings.

## Verify the public model

Configure at least one backend, then list the local stack's public models:

```bash
curl -sS http://localhost:8899/v1/models
```

Use a [virtual entrypoint](../tutorials/global/entrypoints) to apply routing
policy. Concrete provider model names bypass recipe routing.

Send a minimal request and include response headers:

```bash
curl -sS -i http://localhost:8899/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "vllm-sr/auto",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

For other deployments, use their inference address and authentication. Check
the answer plus `x-vsr-selected-recipe` and `x-vsr-selected-model`; HTTP success
alone does not verify the output or route. See [routing
receipts](../api/headers) and [CLI previews and probes](../api/cli).

### Model names the harness picks itself

A harness can request models other than the one you configured. Claude Code,
for example, asks for its own Haiku model ID when it starts an Explore
subagent. The Router answers a model it does not publish with 404
`model_not_found`, "The model ... does not exist or you do not have access to
it.", and that subagent fails. Point every model setting
the harness has at an entrypoint (for Claude Code, `ANTHROPIC_MODEL` and the
`ANTHROPIC_DEFAULT_*_MODEL` variables), or list the IDs it sends in the
entrypoint's `model_names`:

```yaml
entrypoints:
  - model_names: [vllm-sr/auto, claude-haiku-5-5]
    recipe: default
```

Some clients send every model of a provider family to one base URL, so the
names cannot be listed in advance. Cursor's "Override OpenAI Base URL" sends its
own models (`gpt-5.6-sol`, ...) to the Router next to the custom `vllm-sr/auto`.
For such a client, let the listener's API route the models it does not serve to
one of its own:

```yaml
listeners:
  - name: public
    port: 8899
    apis:
      chat_completions:
        models: [vllm-sr/auto]
        unserved_models: {policy: route, route_to: vllm-sr/auto}
```

A request naming any model the API does not accept, or the Router does not
serve, is then routed exactly as `vllm-sr/auto` would be, instead of being
answered with `403 model_not_allowed` or `404 model_not_found`. The answer's
`model` and `x-vsr-selected-model` name the model that served it, the Replay
record keeps the name the client gave in `requested_model`, and a caller allowed
debug headers reads it in `x-vsr-trace`. No signal reads that name. A System One
model named on an LLM API keeps its `400 model_api_mismatch`, and
`GET /v1/models` still lists only the API's models.

### Images on hosted System Two

Hosted System Two (`vllm-sr/auto` at `https://app.vllm-sr.ai`) accepts at most
8 images in one prompt. The backend rejects a larger prompt with:

```text
At most 8 image(s) may be provided in one prompt
```

Images already in the conversation count. A coding agent keeps every image it
has viewed in later turns, so the limit is also a limit on the session, not
only on the newest message. A self-hosted Router does not add this cap; it
comes from the hosted backend's multimodal prompt limit.

Send fewer images, or combine several frames into one contact sheet before the
agent views them. See
[A prompt has too many images](../troubleshooting/common-errors#a-prompt-has-too-many-images).

## Claude Code and Codex CLI

Claude Code on a Claude subscription runs Anthropic's models, and the
[vSR plugin](https://github.com/vllm-project/semantic-router/tree/main/src/agent-harness/claude-code)
adds guard, shield, redact and check to it without a gateway. Route Claude Code
or Codex CLI through the Router when your own models or provider keys should
answer: the Router then chooses the model for every call, the main
conversation included, while vSR keeps judging tool output and shell commands
inside Claude Code. Codex reaches the Router the same way, with its own vSR
plugin.

Each harness needs its own Router-wide settings: the losses the Router
accepts, the headers that identify a session and a subagent, and defaults for
what the harness leaves out. The harness layer of the recipes,
[`recipes/harnesses/<harness>.yaml`](https://github.com/vllm-project/semantic-router/tree/main/recipes/harnesses),
says what each harness needs, and it is the one source for both
sides: the recipes' configurations give every harness what it needs at once,
which CI checks for every recipe, style and harness, and `vllm-sr connect`
checks a configuration against the same file. So one Router from a recipe
serves Claude Code, Codex and the others together; a configuration of your own
may need the settings below for each. This was checked with Claude Code 2.1.322
with vSR 0.1.10, Claude Code 2.1.317 without it, and Codex CLI 0.166.0, against
`anthropic` provider models served by vLLM 0.32.0. `vllm-sr connect` was
checked again with Claude Code 2.1.353, Codex CLI 0.179.0 and Pi 1.10.0, end to
end through a Router on a scripted Chat Completions backend.

### Start from a recipe

```bash
vllm-sr serve --recipe 'https://recipes.vllm-sr.ai/r/software-engineering?style=closed-models'
# bind each decision's models in the Dashboard, then activate
vllm-sr connect claude-code --check
```

A recipe on [recipes.vllm-sr.ai](https://recipes.vllm-sr.ai) gives its link
and its ID, such as `software-engineering`. The CLI resolves either offline
from the recipes it comes with; the site is never contacted. A link's query
picks what runs, never an endpoint or a key:

| Key | What it picks | Default |
| --- | --- | --- |
| `style` | The recommendation style, a model pack: `open-weights`, `closed-models` or `hybrid-ai`. Its models are preselected, and any can be replaced. `frontier-api`, the old name of `closed-models`, still works, with a note. | The recipe's own, `open-weights` |
| `decision_model` | The decision model, by slug (`d3-flash`) or model ID (`vllm-sr/d3-flash`). Any decision model that runs on the hardware can be chosen. | The recipe's own for the hardware: its GPU default on a GPU, else its CPU default |
| `hardware` | Where the decision model runs: a hardware ID such as `mi300x` or `h100`, or `cpu`. | What `vllm-sr serve` detects |
| `v` | The recipe's version the link was made for. | |

An ID takes the same query, as in `software-engineering?style=open-weights`.
Quote a link in the shell, since `&` is a shell operator. A link made for a
newer recipe than this `vllm-sr` has, or one that names a recipe, style,
decision model or hardware it lacks, is refused with "Upgrade vllm-sr (pip
install -U vllm-sr)"; a link for an older version starts the one it has, and
says so.

On a CPU the decision model decides each instruction in about 2 seconds:
vela3.1-fast, the recipes' CPU default, took a median of 1.8 s, and 2.6 s at
the 95th percentile, over the recipes' probes on an AMD EPYC 9575F; an
instruction of 80 KB takes about 9 s
([measurement](https://github.com/vllm-project/semantic-router/blob/main/src/model-runtime/docs/records/cpu-vela3.1-fast-routing-recipes.md)).
Tool turns are held with no decision. On a GPU the recipes' default is
d3-flash.

For configuration as code, such as on Kubernetes, write the recipe's
configuration as a file instead:

```bash
vllm-sr recipe export 'https://recipes.vllm-sr.ai/r/software-engineering?style=closed-models&hardware=mi300x' --output config.yaml
```

The file binds each decision to the style's models, which read their
credentials from the variables it names, such as `ANTHROPIC_API_KEY`; no key
is written. The command validates the file before writing it, and replaces an
existing file only with `--force`; `--output -` prints it. `--style`,
`--decision-model` and `--platform` (`cpu`, `rocm` or `cuda`) win over the
link's choices. Without hardware or `--platform`, the file leaves the decision
model's device to the Router where it runs. The recipes' own composer writes
it, as it writes the files the site offers.

### Connect with `vllm-sr connect`

```bash
export VLLM_SR_API_KEY=<the listener's API key>   # leave unset when it has none
vllm-sr connect claude-code --config claude-code.yaml
vllm-sr connect codex --config codex.yaml
codex --profile vllm-sr
```

Here each harness has its own Router, served from `claude-code.yaml` and
`codex.yaml`. The command reaches the gateway at the first listener of the
configuration it is given (`config.yaml` by default); `--base-url` names
another origin. With no `--config` and no `config.yaml` in the current
directory, it reads the configuration the local Router serves now through its
management API, as `vllm-sr config get` does (with `VSR_MGMT_TOKEN` when the
API takes a token), and its first listener is the gateway. That is the Router
`vllm-sr serve --recipe` started. When nothing answers at that listener, the command first starts
the Router with `vllm-sr serve --config <the same file> --image-pull-policy
ifnotpresent`, the images this machine has, and goes on once it is healthy (run
`vllm-sr serve` yourself to pull newer ones); `--dry-run` only says it would, `--no-serve` leaves it stopped, and a
gateway named by `--base-url` is never started. When that listener has
`api_keys` or `api_key_files` and the variable is unset, the command stops
before writing anything, so a key written before is never replaced.

The command shows the changes and asks before writing them:

- Claude Code: the `env` block of `~/.claude/settings.json` (or
  `$CLAUDE_CONFIG_DIR/settings.json`; `--scope project` writes
  `.claude/settings.local.json`), and `WebSearch` in `permissions.deny` when
  no model the entrypoint reaches can run it
  ([Router settings for Claude Code](#router-settings-for-claude-code)). The
  other settings stay as they are. The
  file holds the key when one is set, so only you can read it afterwards. In a
  git repository, `--scope project` adds the file and the command's undo record
  to `.git/info/exclude` when git would otherwise track them, and refuses to
  write a key into either one once git already tracks it. `ANTHROPIC_API_KEY`
  is set empty: otherwise Claude Code also sends a key your shell exports, as
  `x-api-key` beside the gateway's token.
- Codex: the `~/.codex/vllm-sr.config.toml` profile, which holds a `vllm-sr`
  provider, selects it and turns off hosted web search, which the Router does
  not serve. `~/.codex/config.toml` is not touched, unless `--app` asks for it
  ([the Codex app](#the-codex-app)).

It writes what it showed or nothing: a file that changes while the command
waits, or while it writes the files before it, is refused, and when one file
is refused or cannot be written, the files written before it get back their
text and mode, except one edited again since, which is named and left as it
is. Each file is replaced in one step and keeps its mode, except that Claude
Code's settings become readable by you only.

Neither harness knows `vllm-sr/auto`, so the command gives them its context
window: the smallest `context_window_size` of the models the entrypoint can
reach in the configuration, which are the models its recipe's decisions name
and `providers.defaults.model` (a catalog-backed model without one takes its
card's limit). Image and System One models are left out. It says where the
number came from and writes it as `CLAUDE_CODE_MAX_CONTEXT_TOKENS` for Claude
Code and `model_context_window` for Codex. When a model states no window, the
command names it and sets none: Claude Code then assumes a window of its own
(1,000,000 tokens in 2.1.323) and says so at start, and Codex falls back to
default model metadata. `--context-window` sets the window either way.

Before it shows a change, the command refuses a Router that cannot serve
every decision the entrypoint can take: one still in setup, or a decision with
no model bound, where none of its models has somewhere to send its calls
(`backend_refs` or a `deployment`), as a recipe's recommended models have none
until you bind them. For the Router that runs now, it also asks each bound model
for a basic reply by its own name, all at once with `x-vsr-probe: connect`,
and refuses while a decision has no model that answers, with what each one
said. A decision that answers by itself, such as one that blocks a request,
needs no model. It writes nothing when it refuses, and points to the
Dashboard. A listener that takes no model's own name (`403
model_not_allowed`) skips the replies; the probes below still go through the
entrypoint.

It then reports three checks, each on its own line:

- `Router configuration`: what the configuration given with `--config` lacks
  for this harness and the models its entrypoint reaches, from the harness's
  file in the harness layer, without changing it. For every harness that includes
  [the timeout and fallback an agent call needs](#keep-long-and-failed-calls-in-the-turn).
- `Basic reply`: a plain request in the harness's protocol gets an answer, and
  the line names the model that gave it.
- `Streamed tool loop`: a streamed tool call, then the answer once its result
  goes back, as the harness sends them. A stream that ends in an error fails
  it, and the check runs only after the basic reply passed. A model that
  answers without calling the tool leaves the loop `not tested`, a warning
  rather than a pass.

Both requests carry `x-vsr-probe: connect`, so Router Replay records them with
`request_kind: probe` and **Requests** lists no agent run for them.

On a failure the line says what failed in words: a key the gateway refused, no
connection at that address, or no answer in time. Only the listener's own
refusal (`invalid_api_key`) is read as a refused key. Any other 401, such as
the Router's when it holds no credential for the selected backend or the
backend's own, is shown as its body says. The written changes stay, so
fix what failed and run the command again, or take them back with `--undo`.
With the vSR plugin installed it warns
while the plugin's router app is on, and when the listener also serves System
One it prints the setting that points vSR at it. `--dry-run` prints the plan
and writes nothing.

After writing, the command names any settings that win over what it wrote,
and how to stop them. For Claude Code that is a `.claude/settings.json` or
`.claude/settings.local.json` in the current directory that sets one of its
`env` keys: Claude Code reads project settings only in the directory it starts
in, and they win over the user's. Variables your shell exports do not win over
the settings' `env`. For Codex it is a `.codex/config.toml` from the
repository's top down to the current directory that sets `model`: once Codex
trusts the project, it asks for that model instead of the profile's.
`OPENAI_BASE_URL` does not change the `vllm-sr` provider. These were measured
with Claude Code 2.1.323 and Codex CLI 0.166.0.

`--status-line` also sets Claude Code's status line to show which models
answered this session, the last first, such as `vllm-sr ⇢ qwen36 (4) ·
qwen38-27b (2)`. Claude Code asks for `vllm-sr/auto`, so its own model display
names only the entrypoint. The line reads the session's transcript and its
subagents' transcripts, where each reply keeps the model that wrote it, so it
needs no Router access. The script
sits beside the settings as `vllm-sr-status-line.py`, and `--undo` puts back
the status line you had before.
`--undo` puts back what each key, or the Codex profile, held before the first
run, leaves alone what changed since, and keeps everything else in the files.
With `--dry-run` it only lists what it would restore or remove.
A file nothing else changed since the command wrote it gets back the very bytes
it had, its formatting and a missing final newline included.

### Check and status

```bash
vllm-sr connect codex --config codex.yaml --check
vllm-sr connect claude-code --config claude-code.yaml --dry-run --check
vllm-sr connect status
```

`--check` then runs the harness itself once through the gateway: `claude -p`
with the settings the command wrote, `codex exec --profile vllm-sr`, or
`pi --mode json --provider vllm-sr` ([Pi](#pi)), and with `--dry-run` the
settings it would write, given for that run only. OpenCode, OpenClaw,
DeepSeek Harness, Antigravity, Copilot CLI and Cursor CLI run their own
headless modes, as their sections below say. The
harness works in a temporary directory, where the check writes `vsr-check.txt`
with a token new for each run, is asked to run `cat vsr-check.txt` with its
shell tool, named as the harness names it (`Bash` in Claude Code,
`exec_command` in Codex, `bash` in Pi), and answer with its output, which the
model cannot know without running the command, and is stopped after 120
seconds. This spends a few short model calls on your login or key. The harness reads its own credentials
as it always does, and the lines shown hide the gateway key, the value of any
variable whose name says it holds a secret, and bearer tokens. Each step gets a
line, and a failed one fails the command.

The run sends `x-vsr-probe: connect`, so Router Replay records it as a check
and **Requests** lists no agent run for it: Claude Code through `ANTHROPIC_CUSTOM_HEADERS`
in a private copy of its settings, beside the custom headers it already sends,
and Codex through a `-c model_providers.vllm-sr.http_headers` override. The
settings connect writes for normal use carry neither. Pi takes headers only from
`models.json` in its agent directory, so only the check of a dry run, which
writes its own copy, marks its run; the check of a written provider is listed.

- `Harness`: found on `PATH`, with its version. A harness that exits before
  it runs the task, as Codex does on a `config.toml` it cannot load, fails
  here with the error it printed, and the steps after it do not run.
- `Login`: the gateway answered, so the key or login the harness sent was
  accepted.
- `Tool round trip`: the command ran and the model answered with its output.
  Codex runs it in its read-only sandbox, which on Linux needs bubblewrap and
  user namespaces; in a container without them, the line says the sandbox
  denied the command.
- `Approval review`, for Codex with a `review_model`: Codex runs with
  `--approve-for-me` and is asked to request approval for the command. The line
  says whether a request for the review entrypoint appeared in the Router's
  replay list, read from the management API on the gateway's host (at
  `global.services.management_api.port`, 8080 by default, plus
  `VLLM_SR_PORT_OFFSET`, with `VSR_MGMT_TOKEN`). When `enabled: false`
  turns replay off for the review recipe, or when the model runs the command
  without asking, it reads `not observed`, which does not fail the check. When
  every review that appeared ended `failed`, `invalid` or `cancelled`, the
  review model gave no verdict and the line fails.
- `Exit`: the harness finished in time, exited with status 0, and reported no
  failed turn or error result. A run that ends any other way fails the check,
  even after the steps above passed.

`vllm-sr connect status` reads the undo records beside Claude Code's user and
project settings, in the Codex home, in Pi's agent directory, and beside the
configuration of each harness below: OpenCode, OpenClaw, every DeepSeek
Harness profile, Antigravity, and the shell file in Copilot CLI's and Cursor
CLI's homes. For each
connection it shows the files written, the gateway, the entrypoint, the review and memory models (Codex), the context
window and the login, whether each file still holds what connect wrote
(`as written`, `changed` with the keys that differ, or `missing`; tables Codex
appends to the profile, and a TOML table Codex writes back with the same values,
as `codex mcp add` does with `300.0` for `300`, count as written, as for
`--undo`), and whether the
gateway answers a basic reply now. That sends one short request with the key
the harness would send and waits up to 5 seconds. It sends nothing, and says
why, once Claude Code's settings name another gateway or model than connect
wrote, or the Codex profile, Codex's shared `config.toml` (`--app`) or Pi's
`models.json` no longer holds what connect wrote, since the key they send may
then be for another gateway. A Pi connection fails when Pi's `auth.json` holds
a key of its own for `vllm-sr`, which Pi sends in its place. Under
`overridden here` it names the project settings in the current directory that
win over what connect wrote, the ones connect warns about after writing: a
`.claude/settings.json` or `.claude/settings.local.json` that sets one of the
keys of a user scope connection, and a `.codex/config.toml` that sets `model`.
Run it in the directory you start the harness in. These do not fail the
command, since the gateway itself still answers. `--json` prints the same as
JSON, the settings under `overrides`, and the command exits with status 1 when
a gateway check fails.

### Try it without writing anything

```bash
vllm-sr connect claude-code --config claude-code.yaml --launch
vllm-sr connect codex --config codex.yaml --launch -- exec "fix the failing test"
```

`--launch` runs the same checks and the same probe, then starts the harness
through the gateway for that one session and exits with its status. No setting
is written: Claude Code gets the settings with `--settings` from a temporary file
only you can read, and Codex gets them as `-c` overrides. Both read the key from
`VLLM_SR_API_KEY` in their own environment (Claude Code through an
`apiKeyHelper` that prints it), so it never appears on the command line or in a
file. The temporary file is removed when the harness exits, also when its
terminal closes. Both win over the user's and the project's settings, so the
overrides above do not apply. Arguments after `--` go to the harness, and a
gateway that fails the probe means the harness is not started. Claude Code's
`--resume` hint on exit names the removed file, so resume a launched session
with `vllm-sr connect claude-code --launch -- --resume <session id>`.

### Launch in a worktree or another home

```bash
vllm-sr connect codex --config codex.yaml --launch --worktree new:fix-auth
vllm-sr connect codex --config codex.yaml --launch --worktree ../feature-x
vllm-sr connect claude-code --config claude-code.yaml --launch \
  --worktree new --home ~/.claude-work
```

`--worktree new:NAME` starts the harness in a new worktree. Once the gateway
passes the probe, the command runs `git worktree add -b vllm-sr/NAME
<checkout>-NAME HEAD` in the git checkout it is run from, so the worktree sits
beside that checkout on a branch of its own and starts from the committed
`HEAD`; uncommitted changes stay in the checkout. `new` alone names it after the
harness and the time, such as `vllm-sr/codex-20261116-153012`. A name takes
letters, digits, `.`, `_` and `-`. A directory that already exists is refused
before anything is made, and `git worktree add` itself refuses a branch that
already exists, such as one whose worktree was removed, and the harness is not
started then. Give a directory called `new` as `./new`. `--dry-run` prints the
`git worktree add` command and makes nothing.

`--worktree <path>` starts the harness in an existing git worktree instead, and
only checks that git sees a work tree there. Neither form switches or removes a
branch or a worktree. Only a worktree needs git: without `--worktree`,
`--launch` starts the harness in the directory it is run from, with or without
git. The harness keeps its own home, `$CLAUDE_CONFIG_DIR` or
`~/.claude` and `$CODEX_HOME` or `~/.codex`, and with it its own login.
`--home` gives it another existing home for that session, such as one signed in
to a second account. Nothing is copied into it, so the harness signs in there as
that home's account does.

Before the harness starts, the command prints the session's header:

```text
Session 0b6f8c2e-3d1a-4f6b-9a57-2c8e4d1f7a90
  harness   claude-code
  model     vllm-sr/auto
  gateway   http://localhost:8899
  worktree  /src/app-fix-auth (made by connect from 1a2b3c4d5e6f)
  branch    vllm-sr/fix-auth
  home      /home/me/.claude
  started   2026-11-16T15:30:12+09:00
  requests  x-vsr-session-id, x-claude-code-session-id: 0b6f8c2e-3d1a-4f6b-9a57-2c8e4d1f7a90
```

Every model call of a launched session carries its id in `x-vsr-session-id`:
Codex sends it through `http_headers` in its provider settings, and Claude Code
through `ANTHROPIC_CUSTOM_HEADERS`, beside the headers it would send there
anyway. Claude Code takes that variable whole from its local, project or user
settings, the first that sets it, else from your shell, and the launch's
`--settings` would replace them all, so the launch reads them in that order
and keeps the lines it finds; for `--worktree new` the project's files are those
of the checkout it is made from. Claude Code also starts its conversation with
`--session-id` set to the same id, so its own `x-claude-code-session-id` carries
it too, and `-- --resume <id>` resumes it later. The harness also gets the id in
`VSR_SESSION_ID`, the session its vSR plugin reports tool timing under
([Tool timing in the run view](#tool-timing-in-the-run-view)).

The Router reads `x-vsr-session-id` before any other session header, so while
`global.router.learning.protection.identity.headers.session` is unset, as in the
Router settings below, Router Replay files every call of the launch under its
id, and `GET /api/v1/observability/replays?session_id=<id>` returns them all,
subagents included. A header named there replaces it: a call that carries the
header is filed under that header's value whenever protection can key the
call by it, as
[Session identification](../api/session-identification#choose-the-identity-you-need)
describes, and under the launch's id otherwise. Claude Code's
`x-claude-code-session-id` holds the launch's id too, unless the launch resumes
or continues a conversation, which keeps its own id, and Codex's `session-id`
holds the id Codex makes for each of its sessions.

### List and clean up launched sessions

```bash
vllm-sr connect sessions
```

Each launch is recorded in `$XDG_STATE_HOME/vllm-sr/sessions` (by default
`~/.local/state/vllm-sr/sessions`), a directory only you can read, and
`connect sessions` lists them, the newest first, with the header above and what
is left of each one now: whether the worktree still exists, how many
uncommitted changes it has, and when there are any, how many paths git ignores
there and how many commits on a detached `HEAD` no branch and no remote has.
For a worktree connect made it also counts the commits on its branch no other
branch and no remote has. `--json` prints the same as JSON.

The command removes nothing. For a worktree connect made it prints the steps
that remove it, and only steps that lose no change and no commit:

```text
  state     no uncommitted changes, no unmerged commits
  cleanup   git -C /src/app worktree remove /src/app-fix-auth, then git -C /src/app branch -d vllm-sr/fix-auth
```

While the worktree has uncommitted changes it says to commit or discard them
first, and while commits on a detached `HEAD` there are on no branch, to put
them on one first: removing the worktree would leave them unreachable. While
the branch has unmerged commits it says to push or merge the branch before
deleting it. `git worktree remove` and `git branch -d` refuse uncommitted
changes and unmerged commits too, but `git worktree remove` deletes the files
git ignores there, such as build output or a `.env`, so the steps then start by
saying how many paths it deletes. A launch with `--worktree <path>` or none is
listed but never offered for removal, since that launch did not make the
worktree. Without git on `PATH`, as for a launch with no `--worktree`, each
session is listed with its state unknown and no cleanup step, since both come
from git. The record stays after the cleanup, so the list keeps the session id
to look up in the Dashboard's **Requests** page.

### Fetch the key with a command

```bash
vllm-sr connect claude-code --config claude-code.yaml --key-command "pass show vllm-sr/gateway"
vllm-sr connect codex --config codex.yaml --key-command "pass show vllm-sr/gateway"
```

Where exporting `VLLM_SR_API_KEY` into a shell is awkward, as for a service or
an IDE that starts the harness, `--key-command` names a shell command that
prints the listener's key. The command writes it as the harness's own key
helper in place of the key or a variable, and the harness runs it:

- Claude Code: `apiKeyHelper` in the settings, with `ANTHROPIC_AUTH_TOKEN` and
  `ANTHROPIC_API_KEY` set empty, since either would win over it. Claude Code
  runs it in the system shell, sends what it prints as both `Authorization`
  and `x-api-key`, and runs it again after five minutes
  (`CLAUDE_CODE_API_KEY_HELPER_TTL_MS`). Without `--key-command` the command
  takes any `apiKeyHelper` out of the settings it writes, since a helper would
  send its key in place of Claude Code's own login on a caller gateway, and
  `--undo` puts it back.
- Codex: a `[model_providers.vllm-sr.auth]` table in the profile, with
  `command = "/bin/sh"` and `args = ["-c", "<the command>"]`, in place of
  `env_key`, which Codex 0.166 does not take beside it. Codex sends what it
  prints as the bearer key, waits up to 5 seconds for it, and runs it again
  after five minutes and after a refused key. Windows has no `/bin/sh`, so for
  the Codex app on Windows use `--api-key-env`, or run its agent in WSL.
- Pi: `"apiKey": "!<the command>"` for the `vllm-sr` provider in
  `models.json`. Pi runs it in the system shell before each request, waits up
  to 10 seconds for it, and sends what it prints as the bearer key.

The command runs it only to probe the gateway, for `--check` and for
`connect status`, and never prints or writes what it prints. A command that
fails, prints nothing, or takes longer than the harness waits for it (5 seconds
for Codex, 10 for Pi) stops it before anything is written. `--launch` passes
the same setting for that session and runs the command for its probe as the
harness will, in the `--worktree` and with the `--home` given, so the key
probed is the key the harness sends. `--undo` removes it with the rest. A
gateway that takes the harness's own login has no key to fetch, so the option
is refused there. The vSR plugin takes a stored key or a variable, not a
command, so vSR is not set up with it.

### The Codex app

```bash
vllm-sr connect codex --config codex.yaml --app --key-command "pass show vllm-sr/gateway"
```

The Codex app reads `~/.codex/config.toml` (`$CODEX_HOME/config.toml`), which
also holds the app's own settings, and no profile: Codex 0.166 layers a
`<name>.config.toml` profile over it only when `--profile` names one, and
refuses a `profile` key in it. `--app` therefore writes the gateway there, as
the default, in place of the profile:

- the top-level `model`, `model_provider`, `model_context_window`,
  `model_catalog_json` and `web_search`, and the `[model_providers.vllm-sr]`
  table, with its `auth` table for `--key-command`. The catalog is
  `vllm-sr-app.models.json`, so a profile's catalog is never replaced. A key of these that the
  command has no value for, such as a `model_context_window` of yours, is taken out, since it would
  describe another model.
- every other line, comment and table stays as it is. A file it cannot edit
  that way, such as one where a key it sets spans several lines or one that is
  not valid TOML, is refused and left alone. Reading TOML needs Python 3.11 or
  later.
- the preview is a diff of the whole file with no context lines: the lines the
  command writes or takes out, at their line numbers, so `patch` applies it.
  It never prints a line of yours, which can hold a secret no setting name
  gives away, such as an MCP server's `env`. One it changes, such as a last line
  that gets its missing newline, reads `(a line that is not connect's)`.

This changes the default for the Codex CLI too: every `codex` started without
`--profile` uses the gateway, and the command says so before it writes and
after. It never reads or writes `~/.codex/auth.json`. `--undo` gives each key
and the provider table their value from before, leaves those changed since as
they are, and keeps what you or Codex added. `--check` runs `codex exec`
without `--profile`, and `connect status` lists the connection as
`codex (config.toml, its default)`. `--launch` writes nothing, so it does not
take `--app`.

Restart the app afterwards: Codex reads `model_catalog_json` only when it
starts. An app started from the desktop often does not see the variables your
shell exports, so give it `--key-command` rather than `VLLM_SR_API_KEY`.

### Hand work between Claude Code and Codex

```bash
vllm-sr connect codex --config codex.yaml --app --key-command "pass show vllm-sr/codex"
vllm-sr connect claude-code --config claude-code.yaml \
  --key-command "pass show vllm-sr/claude" --delegate codex
vllm-sr connect codex --config codex.yaml --app \
  --key-command "pass show vllm-sr/codex" --delegate claude-code
```

`--delegate` lets each client hand a task to the other, which does it in its
own official client on its own login or key. No credential passes from one
client to the other: connect only adds a plugin, an MCP server, a skill and
settings to each client's own configuration. It previews them with
`--dry-run`, asks before writing, takes them back with `--undo` like every
other change it makes, and `connect status` names them under `delegates to`.

**Claude Code to Codex.** `--delegate codex` installs OpenAI's Codex plugin for
Claude Code ([openai/codex-plugin-cc](https://github.com/openai/codex-plugin-cc))
with Claude Code's own commands, each only when what it adds is missing:

```bash
claude plugin marketplace add openai/codex-plugin-cc
claude plugin install codex@openai-codex
```

`--delegate-source` installs from another source, such as a local checkout. In
a new Claude Code session, `/codex:rescue <task>` hands the task to Codex, which
can edit files in its workspace, and its answer comes back. The plugin runs
`codex app-server` on Codex's default configuration and no profile, so connect
Codex with `--app` for that Codex to use a gateway. The command says where
Codex's default configuration sends; without a gateway there, Codex works on
its own ChatGPT login, if it has one.

Claude Code's settings `env` reaches every program Claude Code starts, the
plugin's Codex and each command Codex runs included. Two settings keep Claude
Code's credentials out of them:

- For a listener that takes a key, `--delegate codex` needs `--key-command`,
  which Claude Code runs itself as its `apiKeyHelper`, and refuses to write the
  key from `VLLM_SR_API_KEY` into the settings. Claude Code on its own Claude
  login, or a listener without keys, needs no key command.
- It adds `ANTHROPIC_*` to `exclude` under `[shell_environment_policy]` in
  Codex's `config.toml`, keeping the rest of that table, so a command Codex runs
  sees no `ANTHROPIC_` variable. Codex's own provider still works, since it
  reads none of them.

`--undo` uninstalls the plugin, and removes its marketplace, only when connect
added them, and takes the shell setting back. Connect leaves the plugin's
review gate off: `/codex:setup --enable-review-gate` would have Codex review
Claude Code's work every time Claude Code stops.

**Codex to Claude Code.** `--delegate claude-code` adds Claude Code's own MCP
server to the Codex profile, or with `--app` to `config.toml`:

```toml
[mcp_servers.claude]
command = "claude"
args = ["mcp", "serve"]
env_vars = ["CLAUDE_CONFIG_DIR"]
enabled_tools = ["Agent"]
tool_timeout_sec = 300

[mcp_servers.claude.tools.Agent]
approval_mode = "approve"
```

Codex can then ask Claude Code. The `Agent` tool of `claude mcp serve` runs a
Claude Code subagent on the login or key of `$CLAUDE_CONFIG_DIR` (else
`~/.claude`), which reads files and answers. It cannot edit or run commands,
since nobody answers its permission prompts, so this way is read-only. The
other tools stay off. `Agent` is approved ahead, since `codex exec` refuses an
MCP call it would have to ask about, and Codex waits up to 300 seconds for it.
Codex offers it to the model as `mcp__claude__Agent`, with Claude Code's own
description, which reads much like Codex's own `spawn_agent`. A model may run
`spawn_agent` instead and still say Claude Code answered, so name the tool when
you ask, and look for an MCP call to `claude` in Codex's output. Codex 0.166
cannot be told to prefer it: its `tool_search_always_defer_mcp_tools` feature
is removed and stays on whatever the configuration says, and connect's model
catalog turns tool search off, so the tool is offered directly anyway.

`--delegate-edits` adds a skill, `$CODEX_HOME/skills/vllm-sr-claude-code/SKILL.md`,
for a task you ask Claude Code to do. Codex runs Claude Code's official command
once for it:

```bash
claude -p --output-format json --max-turns 10 --tools Read,Grep,Glob -- "<task>"
claude -p --output-format json --max-turns 10 \
  --tools Read,Grep,Glob,Edit,Write --permission-mode acceptEdits -- "<task>"
```

The first, read-only, is the default, and the second is for a task that asks
for edits. Claude Code reaches its model over the network and keeps its session
in its own home, so Codex asks you to run that one command outside its sandbox
(`require_escalated`), and Approve for me can answer for you. Network access
stays off for every other command. The skill never uses `--bare`, which would
skip Claude Code's own login.

You still sign each client in, or connect each to its gateway, start a new
Claude Code session, and restart Codex and the Codex app, which load MCP
servers and skills when they start.

**Loops.** A task one client hands to the other could come back. The command
wires neither client to do that on its own: `claude -p` above has no `Bash` or
`Agent` tool, so it cannot start Codex, the MCP subagent cannot run commands,
and the skill tells Codex not to hand back a task Claude Code gave it. The
plugin's `codex:codex-rescue` subagent is described to Claude Code as one to use
proactively, so Claude Code may hand a task to Codex you did not ask it to. A
`claude mcp serve` subagent does not stop when Codex stops waiting for it: in
one test it made about 164 model calls in ten minutes and went on after Codex
was killed. Stop such a process yourself, and
[set budgets](#set-budgets-before-running-a-task) before a long task.

**In Replay.** Each client calls its gateway itself, with its own session
headers, so Router Replay files a handed-over task under a session of the
client that did it: the Codex thread the plugin starts, or the session `claude
mcp serve` or `claude -p` starts. Nothing links it to the session that handed
it over. The gateway's access log names the client in its user agent: the
plugin's Codex sends `Claude Code/<Codex version> (...) (Claude Code; <plugin
version>)`, the MCP server `claude-cli/<version> (external, mcp)`, and the
skill's `claude -p` `claude-cli/<version> (external, sdk-cli)`.

**What delegation is not.** Caller mode forwards only the login that came with
each request, and never connects or refreshes a second account. Using another
provider's model inside one session needs that provider's API key on the
gateway, and Anthropic does not support routing Claude Code to non-Claude
models through a gateway. Delegation keeps each login inside its own official
client.

### Router settings for Claude Code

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

Session protection keeps each session and each subagent on the model it was
given. `learning.enabled` also turns on adaptation unless the configuration
sets it, and adaptation samples a decision's models on a session's first calls,
so a main agent can start on another of its models. Set
`adaptation.enabled: false` to keep the decision's own choice, or `true` to keep
sampling; `vllm-sr connect` asks for one or the other.

Claude Code's tool search marks tools for loading on demand. Without
`tools.defer_loading` the Router refuses the first calls of every session, and
Claude Code goes on without tool search. Toward an `openai` backend, also list
`tool_result.is_error`, `messages[].role` and `content.file`, as
[protocol compatibility](protocol-compatibility#validation-and-failure-behavior)
describes. An `anthropic` backend receives those as sent.

Claude Code's WebSearch runs as a request of its own that declares
Anthropic's server tool `web_search_20250305`. The Router carries it to a model
whose backend is `anthropic` or `anthropic-compatible`, or, as OpenAI's hosted
web search, to a Responses model that runs it: one of the `openai` provider,
or whose `capabilities` list `server_tools`. Of the decision that request
matches, the first such model in order answers, past any that cannot search;
see [A search call goes to a model that runs it](protocol-compatibility#a-search-call-goes-to-a-model-that-runs-it)
and [Web search across vendors](protocol-compatibility#web-search-across-vendors).
A decision with no such model sends it to the first of its
`hosted_tool_executors` that has one, and Claude Code gets that model's
search. With no such executor either, it gets no model call: even with
`tools.web_search` accepted, since the search is the call's only tool, the
Router answers it with the search's failure in Anthropic's own shape, and
Claude Code 2.1.341 tells its model `Web search error: unavailable` and
carries on.

When no model the entrypoint reaches has such a backend, as a candidate or
a hosted tool executor, every search would fail that way, so
`vllm-sr connect claude-code` adds `WebSearch` to
`permissions.deny` in the settings, after the rules already there, and says
so. `--dry-run` shows the rule, and `--undo` puts the deny rules back as they
were. Once the entrypoint reaches a model that runs it, connect run again
takes out the rule it added, and says so; a `WebSearch` rule you wrote
yourself stays. Otherwise connect leaves WebSearch alone.

Protection reads the session and subagent ids Claude Code sends,
`x-claude-code-session-id` and `x-claude-code-agent-id`, with no identity
headers configured, so each session and each subagent keeps its own model.
The Dashboard's **Requests** page then names each subagent in a session's
routing history.

For every harness, `connect` leaves protection out of what it asks for only
when the entrypoint reaches exactly one model, which leaves no model to keep.
An entrypoint whose recipe the configuration does not write out reaches no
model it can name, and is still asked for protection.

### Claude Code on its own Claude login

Claude Code signed in to a Claude subscription can use the gateway without an
API key: give the backends of its Claude models `auth: {credential: caller}`
([Security Hardening](security-hardening#send-the-clients-own-login-to-its-provider)),
and point Claude Code at the listener without a gateway token, so it sends its
own login:

```bash
env -u ANTHROPIC_API_KEY -u ANTHROPIC_AUTH_TOKEN -u CLAUDE_CODE_OAUTH_TOKEN \
  ANTHROPIC_BASE_URL=http://localhost:8899 \
  ANTHROPIC_MODEL=vllm-sr/auto \
  ANTHROPIC_DEFAULT_HAIKU_MODEL=vllm-sr/auto \
  ANTHROPIC_DEFAULT_SONNET_MODEL=vllm-sr/auto \
  ANTHROPIC_DEFAULT_OPUS_MODEL=vllm-sr/auto \
  CLAUDE_CODE_MAX_CONTEXT_TOKENS=1000000 \
  claude
```

`CLAUDE_CODE_MAX_CONTEXT_TOKENS` is the smallest context window among the
models the entrypoint reaches; without it Claude Code does not know
`vllm-sr/auto` and says so at start. `vllm-sr connect claude-code --config
<your config>` writes the same settings for such a configuration: it leaves
`ANTHROPIC_AUTH_TOKEN` empty, so neither a gateway key nor one your shell
exports replaces the login, and it does not probe the gateway, which answers
only on that login.

The Router then routes each call among Claude models on that login, and the
Dashboard's **Requests** page shows the session's calls with the model each
decision picked. A cost is the tokens at the API's list price, not what the
plan charges, and leaves out the fee Anthropic charges for each web search. A model
without `pricing` takes its list price from the built-in catalog, through its
`catalog` card or through the `provider_model_id` its `anthropic` backend calls,
such as `claude-sonnet-5-5` or `claude-haiku-5-5`
([list prices](catalog-backed-models#list-prices)). A model the catalog does
not price has no cost. The login stays its owner's: serve this
to your own Claude Code, or to your organization's members, never to other
people as a service
([Security Hardening](security-hardening#send-the-clients-own-login-to-its-provider)).

### Router settings for Codex CLI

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

Codex sends no output limit, so a decision that sends it to an `anthropic`
backend sets one. Thinking from an `anthropic` backend carries a signature that
a Responses client cannot receive: without `reasoning.signature` the stream
ends in a `lossy_translation` error where the thinking block closes, and Codex
reconnects until it gives up. The Responses endpoint needs the Router's
Responses service and store. See [Codex CLI](protocol-compatibility#codex-cli)
for the other fields Codex sends.

Protection reads the `session-id` and `thread-id` Codex sends with no identity
headers configured, so the root thread and each subagent or review child keep
their own models, and Replay files their calls under the Codex session.

### One gateway for Claude Code and Codex

One Router can serve both harnesses. Give each its own entrypoint and list the
losses that harness needs on that entrypoint, so Claude Code's deferred tools
are accepted only on its entrypoint and Codex's requests are held to Codex's
list:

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

An entrypoint's `allow_lossy_translation` replaces
`global.router.allow_lossy_translation` for the requests that name it. An
entrypoint without one takes the global list, and `[]` accepts no loss, which
narrows a global list for one entrypoint. A request that names a concrete model
takes the global list, and a call the Router makes for a request, a Looper hop
or a context-recovery follow-up, takes the request's list.

Point each harness at its entrypoint with `--model`:

```bash
vllm-sr connect claude-code --config config.yaml --model vllm-sr/claude-code
vllm-sr connect codex --config config.yaml --model vllm-sr/codex
```

Connect checks the entrypoint's own list when it sets one. Protection needs no
identity headers here: it reads Claude Code's session and subagent ids and
Codex's `session-id` and `thread-id` by default, so each session and subagent
keeps its own model on either entrypoint.

### Codex on its own ChatGPT login

Codex signed in with ChatGPT can use the gateway without an API key as well:
give the backends of its OpenAI models `provider: openai`, the endpoint
`https://chatgpt.com/backend-api/codex` and `auth: {credential: caller}`
([Security Hardening](security-hardening#send-the-clients-own-login-to-its-provider)),
and add `requires_openai_auth = true` to the gateway's provider in the Codex
profile, so Codex sends its own login with the request:

```toml
[model_providers.vllm-sr]
name = "vLLM Semantic Router"
base_url = "http://localhost:8899/v1"
wire_api = "responses"
requires_openai_auth = true
```

Keep `web_search = "disabled"` in the profile unless the models Codex reaches
run web search: a Responses backend of the `openai` provider, a model whose
`capabilities` list `server_tools`, or a Messages backend of the `anthropic`
or `anthropic-compatible` provider, which receives it as Anthropic's web
search. Codex's web search then works through the Router. A backend that runs
neither refuses the tool, unless the Router configuration lists
`tools.web_search` in `allow_lossy_translation`, which sends each call there
without it (see
[OpenAI hosted web search](protocol-compatibility#openai-hosted-web-search)
and [Web search across vendors](protocol-compatibility#web-search-across-vendors)). `vllm-sr connect codex --config <your config>` writes this profile for
such a configuration, with `requires_openai_auth` and without a key variable,
and does not probe the gateway, which answers only on Codex's own login. Each
`connect` command stops before writing anything when the caller backends of the
models its `--model` entrypoint reaches name the other provider: the Router takes
an `anthropic` login only on Messages and an `openai` one only on Responses or
Chat, so every call would be refused. For Codex this covers the entrypoint's
`memory_model` and, when the catalog sends reviews there, its `review_model`,
and the message names the one that failed; a caller backend of Codex's own
provider on either has Codex send its login too. A caller backend only another
entrypoint reaches does not stop it. The plan's usage limits apply to each
call, and a cost and the login
work as for Claude Code above, with `gpt-6.1-sol` on an `openai` backend for
example.

### Approve for me reviews

`vllm-sr connect codex` keeps approval reviews on the gateway. Without an
entrypoint's `review_model`, Codex's **Approve for me** uses the session model.
The generated catalog contains only that selected model, so Codex cannot pick
an unrelated bundled `codex-auto-review` model the gateway does not serve.

To choose a separate reviewer, publish a second entrypoint and set the main
entrypoint's `review_model` to one of its model names. This complete config
answers on `gpt-6-luna` and reviews with Codex's own `codex-auto-review`, both
on the caller's ChatGPT login:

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

Serve it, run `vllm-sr connect codex --config config.yaml`, then start
`codex --profile vllm-sr` (or use `connect codex --launch`). Connect prints where reviews go and keeps its catalog and provider settings in
separate profile files; `--undo` restores them.

The catalog lists `vllm-sr/auto` and hides `vllm-sr/review`, setting the main
model's `auto_review_model_override` to the review entrypoint. The review entry
retains the base model's reasoning levels, defaults to `low` effort, and gets
its own context window from the models its recipe can reach. Reviews use the
ordinary Responses API, including function tools and JSON schema output;
Responses Lite is not needed.

Any other model can be the reviewer: point the review recipe at that model's
provider binding instead. The target must be another entrypoint in the same
API namespace, and must have neither a `review_model` nor a `memory_model`
itself. A reviewer cannot refer back to the main entrypoint or form a chain.
With several recipes, keep `default: true` on the main entrypoint. Re-run
connect after changing the review binding to refresh the catalog.

### Codex memories

Codex's memories feature (off by default; `[features] memories = true` turns
it on) summarizes earlier interactive sessions in the background. It asks the
configured provider, the gateway here, for its own models: `gpt-5.6-luna` to
extract and `gpt-5.6-terra` to consolidate, which the gateway does not serve,
so no memory would be written. `vllm-sr connect codex` therefore sets
`[memories] extract_model` and `consolidation_model` in the profile, in
`config.toml` with `--app` (beside the `[memories]` settings you have, which
`--undo` restores), and on the command line with `--launch`. Without an
entrypoint's `memory_model` they name the connected entrypoint, and the Router
routes these calls like any other request to it.

To send memory calls to a model of their own, such as a small local one that
spends nothing from a plan's limits, publish a second entrypoint and set the
main entrypoint's `memory_model` to one of its model names. This complete
config answers on `gpt-6-luna` on the caller's ChatGPT login and writes
memories with a local model served by vLLM:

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

Serve it, run `vllm-sr connect codex --config config.yaml`, then start
`codex --profile vllm-sr` (or use `connect codex --launch`). Connect prints
where memories go and sets both memory models to `vllm-sr/memory`. It also
adds `vllm-sr/memory` to the catalog as a hidden entry, so it stays out of the
model picker, with its own context window from the models its recipe can
reach. Codex cuts each session it extracts to fit that window.
`vllm-sr connect status` shows the memory model.

Extraction asks for JSON schema output, and consolidation runs as an agent
that edits the memory files with shell commands, so the local server must
accept function tools (for vLLM, `--enable-auto-tool-choice` with the model's
tool call parser). The target follows the same rules as a review target:
another entrypoint in the same API namespace with neither a `review_model` nor
a `memory_model` of its own. One entrypoint can take both reviews and
memories. Re-run connect after changing the memory binding.

Router Replay records the reviews by default, under the recipe that answers
them: the `review` recipe above, or the main one when reviews use the session
model. A `router_replay` plugin with `enabled: false` on that recipe leaves
them out.

Each review's record holds the planned action, the verdict with its risk and
rationale, the reviewed session, the review model, latency, tokens and cost.
A failed or interrupted review is recorded as failed or cancelled, never as a
deny. The command and the rationale are request and response text, so they are
kept only with `prompt_capture: raw` and body capture on. Open
**Observe → Requests** and select the **Reviews** tab for the approval rate,
reviews over time, cost by review model and a table of reviews; a session's
routing history marks the turns
whose actions were reviewed. See
[Agent approval reviews](../tutorials/plugin/router-replay#agent-approval-reviews)
for the fields and the API filters.

### Mixing a login with other models

A pool on the caller's login can sit beside models with a key of their own or
none, so hard turns, easy turns and reviews each go to a model of their own:
here hard work goes to `gpt-6.1-sol` and reviews to `codex-auto-review` on the
ChatGPT login, and easy turns to a local model, with `gpt-6-luna` for the ones
too long for it.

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
    - name: gpt-6.1-sol
      provider_model_id: gpt-6.1-sol
      api_format: responses
      context_window_size: 500000
      max_output_tokens: 128000
      backend_refs:
        - name: chatgpt
          endpoint: https://chatgpt.com/backend-api/codex
          provider: openai
          auth:
            credential: caller
    - name: gpt-6-luna
      provider_model_id: gpt-6-luna
      api_format: responses
      context_window_size: 272000
      max_output_tokens: 128000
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
      max_output_tokens: 128000
      backend_refs:
        - name: chatgpt
          endpoint: https://chatgpt.com/backend-api/codex
          provider: openai
          auth:
            credential: caller
    - name: local-coder
      provider_model_id: Qwen/Qwen3-Coder-30B-A3B-Instruct
      api_format: chat_completions
      context_window_size: 65536
      max_output_tokens: 16384
      backend_refs:
        - name: local
          endpoint: http://localhost:8000/v1
          provider: vllm
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: agent
    default: true
    review_model: vllm-sr/review
  - model_names: [vllm-sr/review]
    recipe: review
recipes:
  - name: agent
    candidate_requirements:
      context: known_limits
    signals:
      keywords:
        - name: hard_work
          description: Work that needs the strongest model.
          operator: OR
          method: regex
          keywords: ['(?i)\b(refactor|architecture|migrate|debug)\b']
    decisions:
      - name: hard
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: hard_work}]}
        modelRefs: [{model: gpt-6.1-sol}]
        plugins:
          - type: request_params
            configuration: {default_max_tokens: 32000}
      - name: easy
        priority: 100
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: local-coder}, {model: gpt-6-luna}]
        plugins:
          - type: request_params
            configuration: {default_max_tokens: 8192}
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

- **Who pays.** The login reaches only the caller models. The local model
  receives neither the login nor the `chatgpt-account-id` beside it, and
  answers without one, so easy turns keep working when the plan's limit is
  reached. One model keeps one payer: its backends all take the login or none
  does. A decision may list models of both kinds, as `easy` does, and then
  either may answer.
- **What each decision may do.** The login rules bind only the decisions that
  can reach a caller model: there no `system_prompt` and no in-process calls.
  A decision whose models all take no login may use both, and a recipe-wide
  `response_cache` stays refused, since a request may name a caller model
  itself.
- **Long conversations.** With `candidate_requirements.context: known_limits`
  on the recipe, a request that no longer fits the local model's 65,536 tokens
  goes to `gpt-6-luna`, the larger model of the same decision. That needs each
  model's `context_window_size` and `max_output_tokens` and an output bound on
  the decision (`request_params.default_max_tokens`, since Codex sends none).
  `vllm-sr connect` then advertises 272,000 tokens, the smallest of each
  decision's largest window, instead of the local model's, so Codex does not
  compact at 65,536. Without `known_limits` a request too long for its model
  is refused, and connect advertises the smallest window of all.
- **What picks hard or easy.** A decision's rules read the last user message,
  so a task keeps its decision through the tool calls that follow it, and the
  session protection in `global.router.learning` keeps the session on its
  model. A System One rule
  reads more when its `input` asks for the history or tool results.

Claude Code on a Claude login mixes the same way: Claude models with
`provider: anthropic` and `auth: {credential: caller}` for hard turns and a
local model for easy ones, on a `messages` listener.

### With the vSR plugin

One listener can serve both systems: the routed model calls for Claude Code
and, at `/v1/decisions`, the System One questions vSR asks. Publish the decision
model on the listener and point vSR at it, so the plugin and the gateway share
one address, one API key and one decision model. A listener that names its
`apis` serves only those, so list the model APIs the harnesses use next to
`systemone`:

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
        models: [vela3-lite]     # the public names vSR may ask for
global:
  model_catalog:
    deployments:
      primary:
        provider: model_runtime
        public_name: vela3-lite
        artifact: vllm-sr/vela3-lite
```

vSR's apps are measured on vela3-lite. Models of the runtime's `vela3` family,
such as vela3-fast, answer no `score` question, which vSR's router app asks,
and score risky commands far below the line guard holds at, so publish
vela3-lite for vSR.

```bash
vllm-sr connect claude-code --config router.yaml
vllm-sr connect codex --config router.yaml --vsr-source /path/to/semantic-router
```

When the listener publishes a System One model, one command configures the
gateway (System Two) and vSR (System One); `--no-vsr` leaves vSR out. The
plugin installs from `--vsr-source`, this repository on GitHub by default, in
the agent's own CLI (`claude plugin` or `codex plugin`), and only when it is
missing. For Claude Code the command then sets the plugin's options through
`claude plugin configure`: a remote runtime, the gateway's `/v1/decisions`, the
first published System One model, `router: false` so the gateway chooses the
models, and `managementUrl` for tool timing (a plugin installed before that
option existed is left without it). When the API key variable is set it also passes `runtimeToken`, which
Claude Code keeps in its credential store, not in `settings.json`; the preview
names the variable and never shows the key. For Codex it writes
`runtimeUrl`, `runtimeModel` and `managementUrl` to `$CODEX_HOME/vsr.json`
(default `~/.codex/vsr.json`), keeping its other settings. `managementUrl` is
the Router's management API on the gateway's host, at
`global.services.management_api.port` (8080 by default) moved by the stack's
port offset.

Codex 0.166 runs a plugin's hooks only once a person trusted them, and asks
again after each plugin update. Trusting them is your consent, so the command
never does it for you and ends by saying the step: start `codex` once and,
when it says the vSR hooks are new or changed, choose **Trust all and
continue** (or **Review hooks**). `codex exec` never asks, so until then no
Codex session runs any of them: no guard before a command, no redact or shield
on its output, no turn line and no [tool
timing](#tool-timing-in-the-run-view).

Both harnesses preview everything with `--dry-run`, the plugin commands
included, which run only when writing. `--undo` sets back the plugin options the
command changed (an option that was never set returns to its default) but leaves
the plugin installed and the token in place. The gateway settings are written
even when vSR cannot be: without the agent's CLI on `PATH`, when the plugin's
options cannot be read, or when the plugin holds a token from before and no key
is given (Claude Code cannot clear a stored token, and the plugin would send it to
the new listener), the command says why and what to run. `--launch` writes
nothing, so it leaves vSR alone.

The listener can also set which of vSR's apps run, for every plugin pointed at
it, under `systemone.vsr`; the Dashboard shows each field as Default, On or Off
under Settings › Router settings › vSR agent plugins, where Default leaves the field
out. Each field set there wins over the plugin's own option, so turning
`redact` off here turns it off in every session that uses this listener, from
its next prompt a minute or more later. A choice a person makes in Claude Code
with `/vsr` stays theirs until `/vsr follow`:

```yaml
      systemone:
        models: [vela3-lite]
        vsr: {redact: true, guard: true, router: false}
```

#### Which models served a Codex turn

Codex knows only the entrypoint it asked for, such as `vllm-sr/auto`. At the
end of each turn the Codex plugin asks Router Replay for the turn's records and
shows one line:

```text
↳ Hook · ▚▞ vSR turn · 4 calls: gpt-6-luna (3), qwen3-coder (1) · decisions: coding, simple · 2 reviews: 1 allowed, 1 denied by codex-auto-review
```

Codex sends its turn metadata with every model call, in the
`x-codex-turn-metadata` header and the request's `client_metadata`, and the
Router records the call's `thread_id`, `turn_id` and `parent_turn_id` from it.
An approval review and a subagent name the turn that started them as their
parent turn, so `GET /api/v1/observability/replays?turn_id=<id>` returns the
turn's calls, reviews and subagent calls, and the plugin asks for the turn id
its `Stop` hook receives. The line does not use the session. Replay files a
Codex call under the `session-id` Codex sends when protection reads it, as it
does by default under `scope: session`
([Session identification](../api/session-identification#choose-the-identity-you-need)),
and under a session the Router derives otherwise.

- **Router Replay** records the turn and its reviews by default; a recipe
  whose `router_replay` plugin sets `enabled: false` leaves them out. A
  principal without `replay.detail` permission still sees the models,
  decisions and verdicts.
- **The management API** must be reachable at `managementUrl`. With bearer
  auth, set `VSR_MANAGEMENT_TOKEN` to a token with `replay.read`.
- **No answer within 1.5 seconds**, or no record of the turn, ends the turn
  without a line. Set `managementUrl` to `""` in `vsr.json` to turn it off.

#### Tool timing in the run view

On its own, the gateway sees a tool call only between the response that asked
for it and the next request that carries its result, so Router Replay's run view
shows that window for every call of one response. With `managementUrl` set, both
plugins report each tool call as the harness ran it, to
`POST /api/v1/observability/tool-events`: the tool's name and call id, when it
started and ended, whether it succeeded, failed or was refused, and when it was
put to approval. They never send a tool's input or output. The run view joins a
report to the call of the same id in the same session and shows its own time
and its approval wait apart, parallel calls each with their own time.

- **Claude Code** reports every tool, when the call settles, in batches sent a
  second later at most and never in the call's way. The start is Claude Code's
  own measure of the tool's run, which leaves out the permission prompt and the
  hooks, so the approval wait is the time from the ask to that start. A call
  refused before it ran is reported as denied.
- **Codex** runs the plugin as an async hook on every tool's `PreToolUse`,
  `PermissionRequest` and `PostToolUse`, which Codex does not wait for, and
  reports a call once it returns. Codex 0.166 runs `PostToolUse` only for a tool
  that returned, so a refused call keeps the gateway's window, and its hooks do
  not say when a person answered an approval: a call that asked for one
  reports when it asked and when it ended and no start, and the run view shows
  the time between, the wait included.
  A call is failed when its command exited with a code other than 0, and
  succeeded otherwise. `PostToolUse` carries the command's output alone, so
  the plugin reads how it ended from the header of the output Codex gave the
  model (`Process exited with code 1`), which Codex writes to the session's
  transcript on that machine, and sends only the status.
- **Codex runs the hooks only once trusted**: until a person trusts the vSR
  hooks in Codex's terminal UI, no Codex session reports a call, `codex exec`
  included, and the run view keeps the gateway's window and status for every
  call (see [With the vSR plugin](#with-the-vsr-plugin)).
- **The session** is `VSR_SESSION_ID` when `vllm-sr connect --launch` started
  the harness, else the harness's own session id, which is what Replay files
  the run under unless protection reads another identity header.
- **The management API** must be reachable at `managementUrl`. With bearer
  auth, set `VSR_MANAGEMENT_TOKEN` to a token whose role has `learning.ingest`,
  as `operator` does. Each accepted batch leaves a `tool_event.ingest` entry in
  the management audit log, and one principal may post 600 batches a minute;
  past that the route answers `429`. A retried batch needs no
  `Idempotency-Key`, since Replay keeps one report per session and call id. A
  report that cannot be sent within two seconds, or that is refused, is
  dropped, and the run view keeps the gateway's window for its calls.

#### Rules of your own for guard and redact

`vsr.rules` binds rules of one recipe to guard and redact. A rule is an
ordinary signal of that recipe: guard takes any [keyword
rule](../tutorials/signal/heuristic/keyword) and a [System
One](../tutorials/signal/systemone) `noul` rule, or `choice` rule with
`labels`; redact takes a rule that finds text, an `OR` keyword rule of literal
or regex keywords without `fuzzy_match`, `count` or `density`, or a System One
`span` rule. An entrypoint must reach the recipe, since the Router prepares the
rules of a reachable recipe only.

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

In the Dashboard, Settings › Router settings › vSR agent plugins › Rules of your
own picks the recipe and lists its rules that fit each app, each Off, Advisory
or Required. Once an app binds a rule, the rules left Off fold behind a
"Show N more rules" button. Try it under each app sends a sample command or output through
the Dashboard, which adds the listener's key on the server, and says which
rules match or what they would hide, as the Router runs the saved rules.

`enforce: required` makes a rule fail closed for the plugin that applies it:
when the rule cannot be checked, the command waits for the person and the
output is withheld. `advisory`, the default, lets an unchecked rule step aside
as the plugins' own checks do. An app binds at most 16 rules, each name once.

The listing (`GET /v1/systemone/models`) hands each rule's name, description
and `required` to the plugins under `vsr.rules`, with a `revision` that changes
with any rule's definition, binding or enforcement. A plugin that gets an
answer for another revision, such as after a change in the Dashboard, reads the
listing again and asks once more in the same call, so a change applies to a
running session at once. A rule's pattern or
question never leaves the Router. To evaluate them, a client sends the texts
to the same listener, with the same key as any System One call:

```bash
curl -s http://localhost:8899/v1/systemone/rules \
  -H 'Authorization: Bearer <listener key>' \
  -d '{"app": "redact", "parts": [{"id": "out-1", "text": "Paid by E-104233"}]}'
```

```json
{"revision": "3f9c0a1b2d4e", "parts": [{"id": "out-1", "coverage": "complete",
  "matches": [], "spans": [{"start": 8, "end": 16, "rule": "employee_id"}], "unchecked": []}]}
```

Each part comes back with the guard rules it matches, or the redact spans in
code points, overlapping spans of different rules merged into one under the
rule that starts first, and the rules the Router could not check with a reason.
`coverage` is `complete`, `partial` or `failed`. A request holds at most 16
parts and 256 KiB of text; a listener evaluates 8 such requests at once and
answers `429` with `Retry-After` beyond that, `404 rules_not_published` for an
app it binds no rules to, and `401` without its key. Every call is logged with
the rule names, counts and latency, never the text.

The vSR plugins for Claude Code and Codex read these rules from the listing and
call this endpoint themselves. Guard sends the whole command beside its own
questions and holds it when a rule matches; redact sends the tool output as the
tool gave it and puts `[vsr:<rule name>]` where a rule found text. A required
rule that cannot be checked holds the command or withholds the output in both;
the rules last read from a listener are kept, so an outage does not drop one
once a plugin has read the listing. Before that first read a plugin knows no
rules, and its checks step aside when the listener does not answer.
Turning guard or redact off for a session turns their rules off too, so a
protection nobody may turn off belongs in a decision or in masking at the
gateway.

A Router rule about what the agent reads, such as a prompt injection in a file
or a web page, should read the tool results and leave the user turn out
(`input: {tool_results: true, request: false}`). Claude Code's user turn carries
its own instructions and reminders, and a rule that reads it also judges those.

Turn the plugin's router app off (`/vsr router off`) so the plugin and the
Router do not both choose a subagent's model, and with it the plugin's routing
of your own turns (`routerTurns`), which is for Claude Code talking to Anthropic
directly. Its escalate app still asks Claude
to re-check an answer you push back on, but no longer moves the next subagent
up a model, since that step belongs to the router app. The other apps work as
before. When the plugin's decision runtime does not answer, its tally says
`model offline` and its checks step aside while Claude goes on, except guard's
fixed rules, which still hold, and an app set to wait until done, which withholds
the output or holds the command instead. A `SKIPPED` row says what one check
left unchecked. Both are explained in the
[plugin README](https://github.com/vllm-project/semantic-router/tree/main/src/agent-harness/claude-code#what-you-see).

### Settings by hand

The command writes these. Claude Code reads them from its settings:

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://localhost:8899",
    "ANTHROPIC_AUTH_TOKEN": "<the listener's API key, or any value without one>",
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

`CLAUDE_CODE_MAX_OUTPUT_TOKENS` is 32000, or the smallest `max_output_tokens`
of the models the entrypoint reaches when that is lower, since a model refuses
a request for more. `CLAUDE_CODE_GATEWAY_HINT_HEADERS` has Claude Code send
each request's class and each subagent's type, which Claude Code leaves out for
a custom base URL otherwise; the
[agent signal](../tutorials/signal/heuristic/agent) routes on them, and the
Dashboard's **Requests** page names a session's run with the title Claude Code
shows for it ([Session names](../tutorials/plugin/router-replay#session-names)).
The Codex terminal UI's title thread carries the first prompt, which ties it to
its run, so a Codex run reads by its title too; a headless `codex exec` or
`claude -p` run reads by its first prompt where Replay keeps the prompt
(`prompt_capture: raw` or a verified one), else by its session id.

Codex reads the profile from `~/.codex/vllm-sr.config.toml`, which
`codex --profile vllm-sr` layers over `~/.codex/config.toml`, and the provider
can live in the same file:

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

Leave `env_key` out for a listener without keys: Codex refuses to start while
the variable it names is unset, and `vllm-sr connect` writes it only when
`VLLM_SR_API_KEY` is set.

Codex does not know `vllm-sr/auto`, so without a catalog entry for it, it warns
that it uses fallback model metadata. `vllm-sr connect` writes one next to the
profile, `vllm-sr.models.json`, named by `model_catalog_json`. The file
replaces Codex's own catalog and holds only the selected gateway model and its
optional review and memory entrypoints. All adapt the installed Codex's `gpt-5.5` entry
(from `codex debug models --bundled`), with tool search and the `apply_patch`
custom tool turned off, since the Router does not serve the first and a
Messages backend refuses the second. The main entry uses Codex's fallback
reasoning settings, without the base model's upgrade prompt and Fast tier.
Codex then edits files through its shell. A name Codex already knows, such as
`--model gpt-5.5`, gets the same gateway adaptation. A Codex that bundles no
`gpt-5.5` entry gets no catalog and keeps the warning. Run `vllm-sr connect codex`
again after updating Codex, so the catalog follows its release.
`vllm-sr connect` also sets `model_context_window` and the main entry's window
from the configuration, or from `--context-window`, so the budget follows your
backends. See [Approve for me reviews](#approve-for-me-reviews) to select a
reviewer and [Codex memories](#codex-memories) to select a memory model.

Codex 0.166 also says it runs without its shared background server: a profile,
like `-c` overrides, starts a Codex process of its own. The session works as
usual.

The Codex TUI sends a `namespace` tool on every turn. A Router that refuses
namespace tools answers its first turn with `unsupported_tool`; on such a
Router, run `codex exec` with `[features] multi_agent = false` instead.

## Pi

```bash
export VLLM_SR_API_KEY=<the listener's API key>   # leave unset when it has none
vllm-sr connect pi --config pi.yaml
pi --provider vllm-sr --model vllm-sr/auto
```

[Pi](https://github.com/earendil-works/pi) reads custom providers from
`models.json` in its agent directory, `~/.pi/agent` or `$PI_CODING_AGENT_DIR`.
The command adds a `vllm-sr` provider there and leaves your other providers
and keys as they are. It shows the change, writes it all or nothing, and
`--undo` puts back the provider you had under that name, or removes it, as for
the other harnesses. Pi is not made the default: select the provider as
above, or with `/model`, where Ctrl+S saves it for new sessions.

- Pi talks to the gateway over Chat Completions (`api: openai-completions`),
  the API its documentation uses for OpenAI-compatible servers such as vLLM.
  On it Pi keeps its own model ID on each reply and records the model ID the
  reply names, the backend's `provider_model_id`, as `responseModel`.
- The file holds no key. `apiKey` is `$VLLM_SR_API_KEY`, which Pi reads from its
  environment before each request, or `!<the command>` with `--key-command`. A
  listener without keys gets a placeholder value, since Pi lists a model only
  once its provider has a key. A key Pi stored for `vllm-sr` in `auth.json`
  wins over `apiKey`, so the command refuses to connect while one is there.
- The model gets the context window the command works out as `contextWindow`
  (Pi assumes 128,000 tokens without one), and as `maxTokens` the output limit
  the command gives Claude Code: 32000, or the smallest `max_output_tokens` of
  the models the entrypoint reaches when that is lower. Pi lowers it for a
  request that leaves less room in the window.
- `compat.sendSessionAffinityHeaders` with `sessionAffinityFormat: "openrouter"`
  has Pi send its session ID as `x-session-id`, which session protection reads.

Pi accepts comments in `models.json`; a file with comments is refused rather
than rewritten without them. The command probes `/v1/chat/completions` with a
basic reply and a streamed tool loop. `--check` runs `pi --mode json` with only
its `bash` tool, no session file, and no extensions, skills or instruction
files. Pi has no allowlist for a single command, so it runs whatever the model
asks for, in the check's empty temporary directory. With `--dry-run` the check
gives Pi an agent directory of its own that holds only the `models.json` the
command would write, so it runs without your Pi login and settings, except
on [Pi's own login](#pi-on-its-own-claude-or-chatgpt-login).

There is no `--launch` for Pi: it reads providers only from `models.json`, so
it cannot reach a gateway for one session without one being written. There is
no vSR plugin for Pi. A gateway that presents each caller's own login upstream
gets Pi's own login, as the next section describes.

### Pi on its own Claude or ChatGPT login

Pi signed in with `/login` (or `pi auth login anthropic`, `pi auth login
openai-codex`) keeps that login on a gateway whose caller backends name its
provider, as [Claude Code](#claude-code-on-its-own-claude-login) and
[Codex](#codex-on-its-own-chatgpt-login) do. `vllm-sr connect pi --config
<your config>` then gives the provider Pi's own command for that login as its
key:

```json
{
  "providers": {
    "vllm-sr": {
      "name": "vLLM Semantic Router",
      "baseUrl": "http://localhost:8899",
      "api": "anthropic-messages",
      "apiKey": "!pi auth print-bearer-token --provider anthropic",
      "compat": { "supportsEagerToolInputStreaming": false },
      "models": [
        { "id": "vllm-sr/auto", "maxTokens": 32000, "contextWindow": 200000 }
      ]
    }
  }
}
```

- Before each request Pi runs `pi auth print-bearer-token`, the command Pi
  offers external clients: it prints the OAuth login Pi stored in `auth.json`,
  and refreshes it first when it expires within 30 minutes. The login stays in
  Pi's store and its refresh stays Pi's. `connect` reads only which kind of
  credential each provider holds there; it never runs the command, so it never
  holds or shows the login.
- A login goes only to the provider that issued it. A gateway whose caller
  backends name `anthropic` gets Pi's `anthropic` login, and one that names
  `openai` its `openai-codex` login (ChatGPT for Codex), or else its `openai`
  login (Sign in with ChatGPT). The command stops before writing anything when
  Pi holds no OAuth login of that provider, a login of the other provider or a
  stored API key included. A gateway key in `$VLLM_SR_API_KEY` is not used.
- The Router takes an Anthropic login only on Messages, so on one Pi talks to
  the gateway over Messages (`api: anthropic-messages`, the listener without
  `/v1` as `baseUrl`), with the login, Claude's OAuth beta and Claude Code's
  identity as Pi sends them to Anthropic. The Router refuses Pi's default
  `tools[].eager_input_streaming` there, so the provider turns it off and Pi
  asks for fine-grained tool streaming with its beta header instead. Pi sends
  no session header on this login, so session protection cannot hold its
  model for a session, and Messages keeps thinking signatures: the Router
  settings below do not apply.
- On an `openai` login Pi stays on Chat Completions. It sends the ChatGPT login
  without the `chatgpt-account-id` header Codex sends beside it.

The gateway is not probed, since it answers only on Pi's login. `--check` runs
Pi on that login. With `--dry-run` the provider in the check's own agent
directory runs the command with `PI_CODING_AGENT_DIR` set to yours, so it reads
your login there. `vllm-sr connect status` shows `Pi's own login (anthropic)`
and sends nothing, and `--undo` takes the provider back as for a key.

### Router settings for Pi

```yaml
global:
  router:
    # only when a decision can pick an anthropic model
    allow_lossy_translation: [reasoning.signature]
    learning:
      enabled: true
      adaptation:
        enabled: false
      protection:
        enabled: true
        scope: session
```

Pi names no subagent, and it sends its own output limit
(`max_completion_tokens`), so decisions need no `default_max_tokens`. The
command reports what the configuration given with `--config` lacks of these.

### Pi settings by hand

The command writes this provider into `models.json`; these settings follow the
`models.json` reference of Pi 1.5.2:

```json
{
  "providers": {
    "vllm-sr": {
      "name": "vLLM Semantic Router",
      "baseUrl": "http://localhost:8899/v1",
      "api": "openai-completions",
      "apiKey": "$VLLM_SR_API_KEY",
      "compat": {
        "sendSessionAffinityHeaders": true,
        "sessionAffinityFormat": "openrouter"
      },
      "models": [
        { "id": "vllm-sr/auto", "maxTokens": 32000, "contextWindow": 131072 }
      ]
    }
  }
}
```

## OpenCode

```bash
export VLLM_SR_API_KEY=<the listener's API key>   # leave unset when it has none
vllm-sr connect opencode --check
opencode
```

[OpenCode](https://opencode.ai) reads providers from `opencode.json` in its
configuration directory, `~/.config/opencode` or `$XDG_CONFIG_HOME/opencode`.
The command adds a `vllm-sr` provider there and makes its entrypoint the
default model (`model: vllm-sr/auto`), and leaves your other providers and
settings as they are. It shows the change, writes it all or nothing, and
`--undo` puts back what the two keys held, as for the other harnesses.
OpenCode 2 gets the provider under `providers`. When `opencode --version` says
1.x, it gets OpenCode 1's shape under `provider`, which OpenCode 2 also reads.

- OpenCode talks to the gateway over Chat Completions, with its
  `@opencode/ai/providers/openai-compatible` runtime and the listener's `/v1`
  as `settings.baseURL`.
- The file holds no key: `env: [VLLM_SR_API_KEY]` names the variable OpenCode
  reads. A listener without keys gets a placeholder `settings.apiKey`.
- The model's `limit.context` is the context window the command works out,
  where OpenCode compacts the session, and `limit.output` is the output limit
  it gives Claude Code.
- OpenCode sends its session in `x-session-id` on every call, and a subagent
  runs in a child session whose calls add the session that spawned it in
  `x-parent-session-id`. Session protection holds each session and subagent
  on its model, and the [`agent`](../tutorials/signal/heuristic/agent) signal
  matches it as `harness: opencode`. OpenCode 2 opens a session's title
  request with another prompt than OpenCode 1 (`You name conversations so the
  user can find them later…`), which the signal does not yet read as
  `auxiliary`.
- An `opencode.json` in the project directory that sets `model` wins there,
  and the command says so. An `opencode.jsonc` with no `opencode.json` beside
  it is refused, since connect would lose its comments.

`--check` runs `opencode run --format json --model vllm-sr/auto` once in a
temporary directory, with the provider given for that run only in
`OPENCODE_CONFIG_CONTENT` and `x-vsr-probe: connect` among its headers.
OpenCode 2 has no permission that allows a single command and keeps its shell
tool, so it runs whatever the model asks for, as Pi does, in a directory that
holds only the check's file. `--launch` starts OpenCode for one session the
same way and writes nothing; arguments after `--` go to `opencode`, as in
`vllm-sr connect opencode --launch -- run "fix the failing test"`. There is
no `--key-command`: OpenCode runs no command for a key.

The Router settings are those of [Pi](#router-settings-for-pi). These settings
were checked with OpenCode 2.6.6, through a Router on a scripted Chat
Completions backend.

## OpenClaw

```bash
export VLLM_SR_API_KEY=<the listener's API key>   # leave unset when it has none
vllm-sr connect openclaw --check
openclaw gateway restart
```

[OpenClaw](https://openclaw.ai) reads providers from `models.providers` in
`openclaw.json` in its state directory, `~/.openclaw` or
`$OPENCLAW_STATE_DIR`, or in the file `$OPENCLAW_CONFIG_PATH` names. The
command adds a `vllm-sr` provider there and makes its entrypoint the default
model, `agents.defaults.model.primary: vllm-sr/vllm-sr/auto` (OpenClaw names a
model by its provider, then its id), and leaves the rest as it is.

- OpenClaw talks to the gateway over Chat Completions (`api:
  openai-completions`).
- `apiKey` is `"${VLLM_SR_API_KEY}"`, which OpenClaw fills in from its
  environment when it loads the file, so the key is never written. A listener
  without keys gets a placeholder.
- The model gets the context window and output limit the command works out as
  `contextWindow` and `maxTokens`, and `compat.supportsPromptCacheKey`, which
  has OpenClaw send its session as `prompt_cache_key`, since it sends no
  session header. Session protection holds its model by that key, Router
  Replay groups a run by it, and the
  [`agent`](../tutorials/signal/heuristic/agent) signal knows OpenClaw by the
  comment its system prompt opens with.
- OpenClaw reads the file as JSON5. One with comments or trailing commas is
  refused rather than rewritten without them.
- Its gateway loads the provider when it restarts.

`--check` runs `openclaw agent --local` once, in a state directory of its own
that holds only the provider with `x-vsr-probe: connect` among its headers, so
none of your OpenClaw state is read or changed. There is no `--launch`:
OpenClaw reads providers only from its configuration, and its agents run
through its long-running gateway. There is no `--key-command` either:
OpenClaw's exec secrets run a program you own, which you can set up by hand.
These settings were checked with OpenClaw 2026.12.16.

## DeepSeek Harness

```bash
export VLLM_SR_API_KEY=<the listener's API key>
vllm-sr connect deepseek-harness --check
dsh web
```

[DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) (`dsh`)
builds each profile from its bundles, then the profile's own patch,
`~/.dsh/profiles/<profile>/cordis.patch.yml` (`$DSH_HOME`). The command
writes the `web` profile's patch, or the one `--profile` names, such as
`headless` for `dsh headless`: a `vllm-sr` provider in its `llm-pi-ai` entry,
beside the providers the entry holds already, since a patch replaces an
entry's settings whole, and the `agent-default-model` entry, which new
sessions start on. dsh makes a profile the first time it starts it, so start
`dsh web` once before you connect it.

- dsh talks to the gateway over Chat Completions (`api: openai-completions`,
  the listener's `/v1` as `baseURL`).
- `apiKeyEnv: VLLM_SR_API_KEY` names the variable dsh reads the key from.
  dsh refuses a provider without a key, so with a listener that takes none,
  set the variable to any value.
- The model's `maxTokens` is the output limit, since dsh asks for 128,000
  tokens for a model it does not know, and `contextWindow` is the context
  window.
- dsh writes the patch with comments at its top, which stay. A comment below
  them, or a `!!js` expression, is refused rather than lost.
- dsh sends no session header on Chat Completions. The provider's
  `compat.promptCacheKeyMode: enabled` has it send its session ID as
  `prompt_cache_key` on every call, titles included, and session protection
  holds its model by that key. The
  [`agent`](../tutorials/signal/heuristic/agent) signal knows dsh by its
  User-Agent.

`--check` runs `dsh --profile headless --json` once in a dsh home of its own,
so none of your profiles, sessions or credentials are read or changed, with
the provider laid over the profile by `--patch` and `x-vsr-probe: connect`
among its headers. `--launch` starts `dsh --profile <profile>` for one session
with the provider in a `--patch` file that is removed afterwards, and writes
nothing, as in `vllm-sr connect deepseek-harness --launch --profile headless
-- "fix the failing test"`. These settings were checked with DeepSeek Harness
0.3.0-rc.4.

## Antigravity

```bash
export VLLM_SR_API_KEY=<the listener's API key>   # leave unset when it has none
vllm-sr connect antigravity --check
agy
```

[Antigravity](https://antigravity.google) is Google's agent: the `agy` CLI,
the Antigravity app and its IDE extensions. Its enterprise gateway mode sends
every model call to a gateway you name instead of Google, with no Google
sign-in. The command writes two sections of `~/.gemini/config/config.json`,
the user configuration Google documents for that mode, and leaves the rest:

- `gateway`: the gateway (agy adds `/v1/chat/completions` itself), the key,
  and `wireProtocol: openai`, Chat Completions. agy takes plain `http://` only
  to a loopback address, so a remote gateway needs HTTPS.
- `models`: the entrypoint as the default model, listed with the context
  window and output limit as `maxTokens` and `maxOutputTokens`, and as each
  tier (`pro`, `flash`, `flashLite`) a subagent may ask for, so subagents stay
  on it.

It also adds one hook, `vllm-sr`, to `hooks.json` beside the file. agy's
`search_web` tool asks Google Search through a model call of its own, which
the gateway does not serve, and no agy setting removes the tool
([antigravity-cli#296](https://github.com/google-antigravity/antigravity-cli/issues/296)),
so the hook denies it before it runs and gives the model that reason. Your
own hooks stay, and `--undo` takes back only this one.

agy reads the key as text from the file or `AGY_LLM_GATEWAY_API_KEY` and runs
no command for it, so with `VLLM_SR_API_KEY` set the file holds the key and
becomes readable by you only, as Claude Code's settings do; the preview shows
the variable's name in its place. An administrator's `admin_settings.json`,
and `AGY_LLM_GATEWAY_*` variables your shell exports, win over the file, and
the command warns about the variables. agy rewrites the file itself when it
runs, adding settings of its own and sorting its keys, so after an agy
session `--undo` takes back the two sections and keeps what agy added.

agy sends no session header. It names the conversation each call belongs to
in its system prompt, and a subagent, which runs in a conversation of its own,
also names the conversation that invoked it. With `identity.headers` unset,
protection, Replay and routing memory key every call on the main agent's
conversation, and a subagent's call as an agent of it, as they do OpenCode's
subagents. The [`agent`](../tutorials/signal/heuristic/agent) signal matches it
as `harness: antigravity`, its `/compact` summaries as the `compaction`
request class, and the call that titles a new conversation as `auxiliary`.

`--check` runs `agy -p --output-format stream-json
--dangerously-skip-permissions` once, with a home of its own that holds only
the configuration and `x-vsr-probe: connect` in `gateway.customHeaders`, and
without your shell's `AGY_LLM_GATEWAY_*` variables. agy asks before each
command unless told not to, and print mode has no one to ask, so it runs
whatever the model asks for, in a directory that holds only the check's file.
`--launch` sends one session to the gateway through `AGY_LLM_GATEWAY_*`
variables, which win over the file, and writes nothing, so it adds no hook;
without one, `search_web`'s own call reaches the gateway, which refuses it. agy
then lists the gateway's models from `/v1/models` and asks each for up to
65,535 output tokens. Its default wire, `genai`, and the JetBrains and Zed extensions,
which speak only that wire, need Gemini's `generateContent` API, which the
gateway does not serve. These settings were checked with agy 1.6.1.

## VS Code

The [VS Code extension](https://github.com/vllm-project/semantic-router/tree/main/src/agent-harness/vscode)
puts the gateway's entrypoints, such as `vllm-sr/auto`, in VS Code's chat model
picker, for chat and agent mode. It sends each request to the gateway's Chat
Completions API, and the gateway does all the routing. After each reply the
status bar shows the model the gateway chose, from `x-vsr-selected-model`, and
its tooltip the decision, from `x-vsr-selected-decision`.

It needs VS Code 1.104 or later and installs from source, as its README
describes. Set `vllm-sr.gatewayUrl` to the inference address, run **vLLM
Semantic Router: Set Gateway API Key** when the listener has `api_keys`, and
set `vllm-sr.maxInputTokens` as the next section describes. Each VS Code window
sends one `x-session-id`, and no `x-conversation-id`.

## Copilot CLI

```bash
export VLLM_SR_API_KEY=<the listener's API key>   # leave unset when it has none
vllm-sr connect copilot-cli --check
. ~/.copilot/vllm-sr.env
copilot --model vllm-sr/auto
```

Copilot CLI reaches the gateway as a bring-your-own-key provider over Chat
Completions. With `COPILOT_PROVIDER_BASE_URL` set it uses that provider, needs
no GitHub sign-in, and ignores a saved `providers.json`. Its automatic model
selection does not apply to a provider you add, so name the model with
`--model`. The command writes the provider variables to `vllm-sr.env` in the
Copilot home (`$COPILOT_HOME`, by default `~/.copilot`). Load it in the shell
that starts `copilot`, or add the `.` line to your shell's startup file.
`--launch` starts Copilot CLI with the variables for one session instead, and
sends that session as `x-vsr-session-id` in `COPILOT_PROVIDER_HEADERS`.

```bash
unset COPILOT_PROVIDER_API_KEY COPILOT_PROVIDERS_CONFIG COPILOT_PROVIDER_API_KEY_COMMAND COPILOT_PROVIDER_BEARER_TOKEN ...
export COPILOT_PROVIDER_BASE_URL=http://localhost:8899/v1
export COPILOT_MODEL=vllm-sr/auto
export COPILOT_PROVIDER_TYPE=openai
export COPILOT_PROVIDER_WIRE_API=completions
export COPILOT_PROVIDER_MAX_OUTPUT_TOKENS=32000
export COPILOT_PROVIDER_MAX_PROMPT_TOKENS=99072
COPILOT_PROVIDER_API_KEY="${VLLM_SR_API_KEY}"
export COPILOT_PROVIDER_API_KEY
```

- The file holds no key. It reads `$VLLM_SR_API_KEY` when it is loaded, and a
  listener without keys gets no key line.
- It first unsets what a shell may still hold for another provider and
  Copilot CLI would use over these settings: the key, the key command and
  bearer token that win over it, a providers file that wins over the base
  URL, headers, and the wire model and transport. So no other credential
  reaches this gateway, and `--launch` leaves them out the same way.
- For a model it does not know, Copilot CLI assumes 128,000 prompt tokens. The
  command sets the output limit to the one it gives the other harnesses, or a
  quarter of the context window when that is lower, and the prompt limit to
  the rest of the window. Copilot CLI's opening request alone took 14,266
  tokens with Qwen3-32B, and it sends nothing when its system prompt and tools
  do not fit the prompt limit.

`--check` runs `copilot -p` once with its JSON events, allowed to run only the
check's command, with no custom instructions, in a Copilot home of the
check's own.

To keep the provider in `providers.json` instead, add it there yourself.
Copilot CLI does not add `/v1` to `baseUrl`, and it reads `apiKey` as literal
text, not as the name of a variable, so the file then holds the key:

```json
{
  "providers": [
    {
      "name": "vllm-sr",
      "type": "openai",
      "baseUrl": "http://localhost:8899/v1",
      "apiKey": "<the listener's API key>"
    }
  ],
  "models": [
    { "id": "auto", "provider": "vllm-sr", "wireModel": "vllm-sr/auto" }
  ]
}
```

`--model` then takes the provider name and the entry's `id`, so `id` is `auto`
and `wireModel` is the public model ID that goes to the gateway. Set
`maxPromptTokens` and `maxOutputTokens` on the entry as the command sets the
variables above. These settings were checked with Copilot CLI 1.0.129.

### The vSR plugin

The [vSR plugin for Copilot CLI](https://github.com/vllm-project/semantic-router/tree/main/src/agent-harness/copilot-cli)
puts the decision model beside Copilot CLI's shell tool: guard holds a command
that looks destructive, redact hides personal data in a command's output before
Copilot reads it, and shield tells Copilot to treat an output that tries to give
it orders as data. It does not change which model Copilot CLI uses, and
`vllm-sr connect` does not set it up, so install it and point it at a decision
model by hand. It needs Copilot CLI 1.0.114 or later and Python 3:

```bash
copilot plugin marketplace add vllm-project/semantic-router
copilot plugin install vsr-copilot@vllm-sr
```

The marketplace also lists the Claude Code plugin as `vsr`. Copilot CLI installs
that one as two skills and runs none of its hooks, so guard, redact and shield
come from `vsr-copilot`.

The plugin reads `vsr.json` in the Copilot home. Publish a System One model on
the listener as [With the vSR plugin](#with-the-vsr-plugin) describes, then give
the plugin its address:

```json
{
  "runtimeUrl": "http://localhost:8899/v1/decisions",
  "runtimeModel": "vela3-lite",
  "runtimeTokenEnv": "VLLM_SR_API_KEY",
  "timeoutSeconds": 12
}
```

`runtimeTokenEnv` names the variable that holds the listener's API key; leave
it out when the listener has no `api_keys`. The listener's `apis.systemone.vsr`
settings and rules reach this plugin too, and the plugin's
[README](https://github.com/vllm-project/semantic-router/blob/main/src/agent-harness/copilot-cli/README.md)
lists every setting.

- **Time to answer.** `timeoutSeconds` is how long the plugin waits for the
  decision model before it lets a call through unchecked, 3 seconds by default.
  A decision call takes about 4 seconds on a laptop CPU, so raise it, and keep
  it under the 15 seconds the plugin gives its guard hook.
- **Shell output only.** The plugin reads Copilot's shell tool, and the first
  16,000 characters of an output. Copilot's own file viewer, `view`, reached the
  model with personal data unhidden in the measured run, so a file read that
  way is not covered.

These settings were checked with Copilot CLI 1.0.114: the provider against a
mocked Chat Completions server, the plugin against a `vllm-srun` decision
model. The listener path was checked only against a mocked listener.

## Cursor CLI

```bash
export VLLM_SR_API_KEY=<the listener's API key>   # leave unset when it has none
vllm-sr connect cursor --check
. ~/.cursor/vllm-sr.env
cursor-agent-local --model vllm-sr/auto
```

Cursor's terminal agent calls the gateway itself when it runs as its local
build, `cursor-agent-local` (Cursor's `agent-cli-local` package). The `agent`
that `curl https://cursor.com/install | bash` installs is the other build,
which sends every call through Cursor's servers. Install the local build
beside it, with the version that installer names in its `DOWNLOAD_URL`:

```bash
V=2026.12.15-99da7c2
OS=$(uname -s | tr A-Z a-z); ARCH=$(uname -m | sed 's/x86_64/x64/; s/aarch64/arm64/')
URL=https://downloads.cursor.com/lab/$V/$OS/$ARCH/agent-cli-local-package.tar.gz
DIR=~/.local/share/cursor-agent-local/$V
mkdir -p "$DIR" ~/.local/bin
cd "$(mktemp -d)"
curl -fsSL "$URL" -o pkg.tar.gz
curl -fsSL "$URL.sha256" | sed 's/ .*/  pkg.tar.gz/' | sha256sum -c -
tar -xzf pkg.tar.gz --strip-components=1 -C "$DIR"
ln -sf "$DIR/cursor-agent-local" ~/.local/bin/cursor-agent-local
```

On macOS use `shasum -a 256 -c -` in place of `sha256sum -c -`. In its
authless mode, `CURSOR_ENABLE_AUTHLESS=1`, it signs in to no Cursor account
and sends nothing to Cursor's servers. The command writes its variables to
`vllm-sr.env` in `~/.cursor`. Load it in the shell that starts
`cursor-agent-local`, or add the `.` line to your shell's startup file.
`--launch` starts it with the variables for one session instead, and sends
that session as `x-vsr-session-id` in `CURSOR_LOCAL_AGENT_HEADERS`.

```bash
unset CURSOR_LOCAL_AGENT_API_KEY CURSOR_LOCAL_AGENT_API_KEY_HELPER CURSOR_LOCAL_AGENT_API_KEY_HELPER_TTL_MS CURSOR_LOCAL_AGENT_HEADERS
export CURSOR_LOCAL_AGENT_BASE_URL=http://localhost:8899/v1
export CURSOR_MODEL=vllm-sr/auto
export CURSOR_ENABLE_AUTHLESS=1
CURSOR_LOCAL_AGENT_API_KEY="${VLLM_SR_API_KEY}"
export CURSOR_LOCAL_AGENT_API_KEY
```

The file holds no key, and first unsets the key, the key helper and headers a
shell may hold for another provider, as for Copilot CLI. Cursor CLI has no
setting for a model's context window, so the command takes no
`--context-window`.
`--check` runs `cursor-agent-local -p` once with its event stream, in a home
of the check's own and a directory that holds only the check's file. It has
no allowlist for one command, so the check runs it with `--force`, as the Pi
check runs Pi. These settings were checked with `cursor-agent-local`
2026.12.15 against Qwen3-32B through the Router.

### The Cursor desktop app

The desktop app takes a gateway in its own settings, which `vllm-sr connect`
does not write. Its calls come from Cursor's servers, with
`User-Agent: Cursor/<version>`, so the gateway needs a public HTTPS URL that
they can reach, and the listener should require `api_keys`. It needs a paid
Cursor plan: on a free plan the app stops at "Cursor Subscription Required"
before any request leaves. In **Settings > Models**:

1. Under **API Keys > OpenAI API Key**, turn on **Override OpenAI Base URL**
   and set **Base URL** to the gateway's public URL with `/v1`, for example
   `https://gateway.example.com/v1`.
2. Set **API Key** to the listener's key, then turn on **Use OpenAI API Key**
   and confirm.
3. In **Add or search model**, choose **Add Custom Model** and add
   `vllm-sr/auto`.
4. Pick `vllm-sr/auto` in the chat's model picker.

The app sends `vllm-sr/auto` as the model. To also send the models Cursor
lists of its own through the gateway, route the ones the listener does not
serve with `unserved_models`, as
[Model names the harness picks itself](#model-names-the-harness-picks-itself)
shows. This was checked with the desktop app 3.35.11: an Agent turn that
wrote a file through the Router to Qwen3-32B.

## Set budgets before running a task

`GET /v1/models` discovers virtual names and routing metadata; it does not
advertise their context windows or output limits. Configure these in the
harness. To keep every candidate usable, take the smallest context window and
output limit across the recipe's selectable models, including the configured
default, and enable only their shared capabilities.

For heterogeneous pools, recipe-wide `candidate_requirements` can check output
budgets and declared tool, reasoning, and structured-output support before
scoring. This does not configure the harness's own context management. Follow
[Virtual Models: limits for agent clients](../tutorials/global/entrypoints-and-recipes#limits-for-agent-clients)
for the example and exact eligibility behavior.

### Keep long and failed calls in the turn

A listener's `timeout` (300 seconds by default) bounds a whole call, the
streamed response included, and arriving output does not extend it. A call
that reaches the limit is cut off: the stream is reset and the rest of the
answer never arrives.

:::warning Long reasoning calls hit the listener timeout
For agent models, set the model's `total_timeout` to `0s` and keep
`idle_timeout` to bound a stalled stream; see
[model configuration](model-configuration#tune-timeouts-retries-and-endpoint-health).
In live Terminal-Bench 2.1 runs of Claude Code 2.1.304 at `xhigh` effort on
Qwen3.8-27B-FP8 (vLLM 0.32, one MI300X), 2.5% to 4% of calls took more than
300 seconds, and the longest about 17 minutes.
:::

In standalone mode and behind the Envoy the CLI renders, a backend that
refuses a connection does not fail the call: the Router retries an attempt
the backend never received twice, and never resends one it did. An Envoy
configured elsewhere retries only as its routes say (see
[model configuration](model-configuration#tune-timeouts-retries-and-endpoint-health)).
A model that answers with an error, or keeps refusing, fails the call unless
its decision falls back to its next model. Fallback is off by default, because
the next model answers without the first one's prompt cache, and its default
timeouts (30 seconds in all, 10 for each model) end an agent's slower answer;
see [Fall back to another model](model-configuration#fall-back-to-another-model).

`vllm-sr connect` reports both for the entrypoint it connects: each model, or
decision override, whose whole call the Router bounds, with the
`total_timeout: 0s` to add; each decision whose fallback is off or too short
for an agent call, with the block to add where it is set (the decision's own
`fallback`, its recipe's, or `global.router.fallback`); and each decision that
names one model. A decision that names no model, such as one that blocks with
`fast_response`, calls no model and needs neither:

```text
- fallback on decision all, so a model call that fails moves to the decision's next model ... with 1200s for it: ...
  global:
    router:
      fallback:
        enabled: true
        total_timeout: 1200s
        per_attempt_timeout: 1200s
- total_timeout: 0s on qwen-msg (300s, the listener's timeout): the Router cuts a call off ...
  providers:
    models:
      - name: qwen-msg
        reliability:
          total_timeout: 0s
```

Behind Envoy a fallback answer also ends at the listener's `timeout` (300
seconds by default), since the Router holds the response while the fallback
call runs; raise it there for agents that fall back on long calls.

## Preserve tool and conversation continuity

Run a real tool loop: model requests a tool → harness executes it → next call
carries the matching result. For streaming, check complete tool arguments, the
terminal event, and final answer. Protocol compatibility alone does not verify
the model and harness together.

When Router Learning protection is configured, it needs an explicit session
identity. Send both headers on related calls:

```http
x-session-id: harness-demo-session
x-conversation-id: harness-demo-conversation
```

These are example values:

- **Use real identities.** Send distinct, stable identifiers for your sessions
  and conversations, from the harness or a trusted gateway.
- **With only the session header**, `scope: session` holds the whole session,
  and the default `scope: conversation` holds each conversation, named by how
  it starts.
- **Without the session header** the request stays routable, but no model is
  kept through protection.
- **Responses history**, including `previous_response_id`, does not replace
  these headers.

See [Session identification](../api/session-identification) for identity
priority and privacy boundaries.

When the task changes phase, the harness can ask for a fresh routing decision
in the same session: it sends `x-vsr-protection-release: 1` on the first
request of the new phase, at a user turn rather than inside a tool loop. A
refused release returns its reason in `x-vsr-warnings`. See
[Explicit release](../tutorials/learning/protection#explicit-release).

:::warning Send the release header on one request only
Don't set it through Claude Code's `ANTHROPIC_CUSTOM_HEADERS`, which sends it
on every request.
:::

Check the selected model on tool continuations and user follow-ups. The harness
retains tool permissions, task state, and the outer loop; recipes do not configure
delegated agents.

Claude Code sends `x-claude-code-session-id` instead of `x-session-id`, and
Codex CLI sends `session-id` and `thread-id`. Protection reads both without
identity headers configured; see
[Agents that delegate to subagents](../tutorials/learning/protection#agents-that-delegate-to-subagents)
for how they hold a run and its subagents.

### Agents that send tool output as messages

Some harnesses, such as mini-SWE-agent, don't use the protocol's tool calls.
The model writes a command in its reply, and the harness sends the command's
output back as the next user message. The Router can't tell that output from
a new user turn, so it never sees a tool loop, and signals read the output as
if the user had written it.

Under `scope: conversation`, a decision that changes on such an output releases
the current model, and `min_turns_before_switch` does not hold it. Use
`scope: session` with a new session ID for every agent run instead:

- **A changed decision alone** then keeps the run on its model.
- **Idle timeout, a bypass decision, candidate exclusion or a qualified
  [rescue](../tutorials/learning/protection)** can still release it.
- **To restart a task on another model,** start a new run with a new session
  ID, or name the concrete model, which bypasses recipe routing.

## Program the policy behind the entrypoint

[Connect models and publish a recipe](../tutorials/global/models-entrypoints-serving)
behind the same entrypoint. Signals, decisions, and algorithms define which
models are eligible and how they run.

The [routing recipes](https://recipes.vllm-sr.ai) are a starting point: each
recipe's decisions read every agent instruction and take their models from
levels (fast, general, strong, max) that a recommendation style fills. Review a
recipe's levels, decision-model questions and replay retention before using
it. On a CPU its default decision model takes about 2 seconds per instruction
(see [Start from a recipe](#start-from-a-recipe)). Use
the [recipe evaluation workflow](../benchmarking/agent-evaluation-loop) to test
representative tasks before adopting a policy change.

Decide reasoning in the decision as well. For a model with a reasoning family,
such as a catalog model, the decision's `modelRefs` entry chooses whether the
backend thinks and at what effort; the harness's own request does not:

| Decision's `modelRefs` entry | What the Router sends |
| --- | --- |
| `use_reasoning` left out | Reasoning off |
| `use_reasoning: true` | The decision's `reasoning_effort`, or the family default when none is set |

This holds whatever effort the harness asks for. Claude Code, for example,
asks for adaptive thinking with its effort setting on every call. When the
decision turns reasoning off for a Messages backend, the Router also drops the
thinking display the harness asked for, since no thinking comes back. For a
Chat or Responses backend the display stays: `omitted` keeps the backend's
reasoning out of the harness's answer, and `summarized` or `updates` return it
as thinking (see [Protocol Compatibility](./protocol-compatibility#anthropic-messages-clients-on-other-backends)). Set
`use_reasoning: true` and the effort you want on the decisions behind an agent
entrypoint. See [Model Reasoning](./model-reasoning#select-reasoning-in-a-decision).

## Keep agent calls on a warm prompt cache

An agent resends its conversation on every call, so most of each prompt is a
prefix the backend has already processed. Whether that prefix is still cached
decides much of a call's latency and cost, and three things lose it.

- **A model change.** A prompt cache belongs to one model, so a switch in the
  middle of a run computes the whole context again on the new model. Keep each
  run on one model as described above. The
  [multi_factor selector](../tutorials/algorithm/selection/multi-factor#cache-affinity)
  also favors the model that served the session's previous turn.
- **A replica change.** Each replica keeps its own prefix cache, and a model's
  `lb_policy` (`round_robin` or `least_request`, see
  [model configuration](model-configuration#tune-timeouts-retries-and-endpoint-health))
  does not keep a session on one replica. When several replicas serve agent
  sessions, route the model to a pool whose scheduler places requests by prefix
  cache and load, for example [llm-d](k8s/llm-d) (an experimental integration),
  instead of listing the replicas as `backend_refs`.
- **Eviction.** When the sessions in flight need more KV cache than the GPU
  holds, a returning session finds its prefix evicted. A CPU offload tier on the
  backend, such as LMCache for vLLM, returns those prefixes instead of computing
  them again.

The harness can also start the prompt over itself. When it compacts its history,
replacing earlier turns with a summary to stay within the context window, the
backend computes most of the new prompt again on the same model and replica.
The Router neither causes nor prevents this, so a drop in prefix reuse right
after a compaction is not a routing or placement fault.

Leave cross-model KV transfer (`global.integrations.kv_transfer`) off for agent
entrypoints. The receiving model must serve with prefix caching disabled, and
the [connector](https://github.com/vllm-project/semantic-router/tree/main/src/kv_connector)
rejects scaled RoPE, so neither model can serve a context extended past its
native length.

## Troubleshooting

Each row starts from what the harness shows. `vllm-sr connect status` sends one
short request with the key the harness would send, and the Router log has a
line for each request it refused. The messages are those of Claude Code
2.1.325, Codex CLI 0.166.0, Pi 1.5.2 and the VS Code extension in VS Code 1.146.

| Symptom | Check | Fix |
| --- | --- | --- |
| The gateway refuses the key. `claude -p` prints nothing for about three minutes while it retries, then `Failed to authenticate. API Error: 401 Unauthorized: missing or invalid API key`. Codex: `unexpected status 401 Unauthorized`. Pi: `401: {"message":"Unauthorized: missing or invalid API key"`. VS Code: `The gateway answered 401: Unauthorized: missing or invalid API key.` | `vllm-sr connect status` says `the gateway did not accept the key`. `claude -p --output-format stream-json --verbose` shows each retry as an `api_retry` event with `"error_status":401`. The Router logs an `access` line with `"response_code":401`. | The key is wrong, or the listener's `api_keys` changed. Claude Code keeps the key in its settings: export the current key as `VLLM_SR_API_KEY` and run `vllm-sr connect claude-code` again. Codex and Pi read the variable when they start, so export it in the shell that starts them. In VS Code, run **vLLM Semantic Router: Set Gateway API Key**. |
| Codex says `` Missing environment variable: `VLLM_SR_API_KEY`. `` Pi says `No API key found for vllm-sr.` | `vllm-sr connect status` says `not probed: $VLLM_SR_API_KEY is not set`. | Export the listener's key as `VLLM_SR_API_KEY` before you start the harness, or connect again with `--key-command` ([Fetch the key with a command](#fetch-the-key-with-a-command)). |
| The gateway does not answer at that address. `claude -p` retries for about three minutes, then `API Error: Connection refused`. Codex keeps printing `Reconnecting... waiting for network`. Pi: `Connection error.: connect ECONNREFUSED`. VS Code: `The gateway at <address> refused the connection`. | `vllm-sr connect status` says `no connection (Connection refused). Is the gateway running there?` after the URL it tried. | Start the Router, or run connect again with the `--config` the Router serves or with `--base-url`. In VS Code, set `vllm-sr.gatewayUrl`. |
| A `--key-command` fails or prints nothing. `vllm-sr connect` stops with `--key-command exited with status 1`, `--key-command printed no key` or `--key-command did not finish in 5 s`, and writes nothing. When it stops working after connect: Claude Code says `apiKeyHelper failed: did not return a value`, then `Your apiKeyHelper script is failing`. Codex: ``provider auth command `/bin/sh` produced an empty token``. Pi: `API key auth failed for provider vllm-sr`. | `vllm-sr connect status` runs the command as the harness does and says `--key-command printed no key` or `--key-command exited with status 1`. Run the command in a shell to see its error. | Make the command print the key, for example by unlocking the password store, and start a new session. The settings keep the command, so connect does not need to run again. |
| The harness asks for a model the gateway does not serve. The gateway answers `404` `model_not_found`: ``The model `<name>` does not exist or you do not have access to it.`` Codex first warns that it found no model metadata. | `GET /v1/models` lists what the gateway serves. The Router logs `specified_model_not_found` with the `model` the harness sent. `codex exec` names it on its `model:` line. | Ask for an entrypoint such as `vllm-sr/auto`, or add the ID to an entrypoint's `model_names` ([Model names the harness picks itself](#model-names-the-harness-picks-itself)). When a project's settings name the model, see the next two rows. |
| Claude Code started in one directory asks for another model. | `vllm-sr connect status` run in that directory shows `overridden here` with the file and keys, such as `.claude/settings.json sets ANTHROPIC_MODEL`, and `vllm-sr connect claude-code` there warns that `Claude Code started in this directory takes those over` the user settings. | Remove those keys from the project's settings, connect there with `--scope project`, or start with `--launch` ([Try it without writing anything](#try-it-without-writing-anything)). |
| Codex in a trusted project asks for another model: its `model:` line names it, and the gateway answers that the model does not exist (`404` `model_not_found`). | Run `vllm-sr connect codex` in that directory. It warns that `.codex/config.toml sets model, which Codex asks for instead of vllm-sr/auto once it trusts this project`. | Remove `model` from the project's `.codex/config.toml`, or start with `--launch`. |
| Pi answers `401` although `VLLM_SR_API_KEY` holds the right key. | `vllm-sr connect status` says `Pi holds a key of its own for vllm-sr in auth.json, which it sends in place of the one models.json names`. | Remove the `vllm-sr` entry from Pi's `auth.json`. |
| The request is larger than the context window. Claude Code: `Prompt is too long`. Codex: `This model's maximum context length is`, in an error with code `context_length_exceeded`. VS Code: `The gateway answered 400: This model's maximum context length is`. `pi -p` prints nothing and exits with status 0, and `pi --mode json` shows the error in `errorMessage`. | When the Router refuses it on its own count, it logs `context_window_exceeded` with the window and the count. `vllm-sr connect status` shows the `context window` the harness was given. | Give the harness the smallest window of the models the entrypoint reaches: run connect again after those models change, or pass `--context-window`. In VS Code, set `vllm-sr.maxInputTokens` ([Set budgets](#set-budgets-before-running-a-task)). |
| The reply is a policy's message: the one a decision's `fast_response` sets, or one that starts `Response blocked`. | In Insights, or `GET /api/v1/observability/replays` on the management API, the request's record is `failed` with `terminal_reason: request_rejected`, under the decision that refused it. The response carries `x-vsr-response-path: blocked`. | A decision with a [blocking `fast_response`](../tutorials/plugin/fast-response#block-a-request) refused the prompt, or a [`response_guard`](../tutorials/plugin/response-guard) refused the answer. The harness took the message as the reply, so the next prompt is a turn of its own and is routed on its own, unless the decision's rules also read earlier turns. The blocked prompt stays in the conversation and reaches the model as history with later prompts; to keep its content from the model, use [masking](../tutorials/plugin/masking) ([Later Requests Carry the Blocked Prompt](../tutorials/plugin/fast-response#later-requests-carry-the-blocked-prompt)). Change the rules if they refuse what they should not. |
| `vllm-sr connect codex --check` shows `not observed` on its `Approval review` line. | The Router logs a `routing_decision` line with `"original_model":"vllm-sr/review"` for a review that reached it. If `GET /api/v1/observability/replays?model=vllm-sr/review` on the management API then lists nothing, replay is off for the review recipe. Without that log line, the model ran the command without asking for approval. | Remove `enabled: false` from the `router_replay` plugin of the review recipe to record reviews. A model that runs the command without asking does not fail the check. |
| Approve for me reviews go to the session model after you set a `review_model`. | `vllm-sr connect status` shows `the session model` as the review model. | Run connect again after you set or change `review_model` ([Approve for me reviews](#approve-for-me-reviews)). |
| The Dashboard's **Requests** page shows no requests, although the harness gets answers. | `GET /api/v1/observability/replays` on the management API answers 404 with `router replay is disabled or unavailable`. | Replay is on by default. Remove `enabled: false` from the `router_replay` plugin in `global.plugins`, or set it to `true`, and restart the Router. |
| The **Requests** page lost the requests from before the Router restarted. | The list answers `"count":0` right after a restart, and either `global.services.router_replay.store_backend` is `memory` or the Router logged at startup that its records `stay in memory`. | Remove `store_backend: memory` so the default `file` store keeps them, make the configuration's directory writable, or configure Postgres or Redis ([Keep records across restarts](../tutorials/plugin/router-replay#keep-records-across-restarts)). |
| `vllm-sr connect` stops before writing anything, with `so every call would be refused`, for a gateway that presents each client's own login. | The configuration's `auth: {credential: caller}` backends name `openai` while Claude Code sends an `anthropic` login, or the reverse for Codex. For Pi the message names the provider it has no login for, such as `Pi holds no anthropic login`. | Point Claude Code at a gateway whose caller backends name `anthropic`, and Codex at one whose caller backends name `openai`. Sign Pi in with `pi auth login anthropic` or `pi auth login openai-codex`, and run connect again. |
| `claude -p` prints `[claude-code:unrecognized_model] {"model":"vllm-sr/auto","query_source":"sdk"}` before the answer. | The answer follows. | Nothing to fix: Claude Code does not know the entrypoint's name. |
| A spend budget refuses the call, and the turn ends at once. Claude Code: `API Error: Request rejected (429) · out of budget: the run spend budget of`, or on a Claude login `out of budget: the run spend budget of` alone. Codex: `You’ve hit your usage limit. Out of budget:`. Pi: `429: {"type":"rate_limit_error","code":"budget_exceeded","message":"out of budget:`. | The reply carries `x-vsr-budget-scope` and `x-vsr-budget-remaining`, and Replay records the call with `terminal_reason: budget_exceeded`. | Raise the limit in `global.services.budgets`, wait for a user budget's window to start again, or start a new session for a new run. See [Spend budgets](../tutorials/global/api-and-observability#spend-budgets). |
