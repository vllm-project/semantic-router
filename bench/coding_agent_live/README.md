# Coding agents on Harbor tasks

Run [Codex CLI](#codex-cli) or [Claude Code](#claude-code-lane) through a Router and join each trial to its Replay records. Only the offline tests run in CI.

## Claude Code lane

This lane runs Claude Code itself on Harbor tasks, such as Terminal-Bench, with
every model call going through the Router's Anthropic Messages ingress. It
answers what a contract test cannot: whether a real coding-agent session, with
its own system messages, failed tool calls, effort settings and subagents,
survives the Router to the end, which models the Router chose for the main
agent and for each subagent, and what the task's verifier says about the result.

Each trial reports the verifier reward, Harbor's exception (a timeout keeps the
reward the verifier gave), Claude Code's own result event (terminal reason,
turns, duration, subagents spawned by type), the API errors Claude Code printed,
and the Router's replay records for the session: calls and tokens per selected
model, response statuses, and protection actions. When the Router records agent
identity, calls are split into the main agent and its subagents, otherwise they
are reported together.

The lane needs a model backend, Docker and network access to install Claude
Code in each task container, so it runs locally and never in CI. The tests in
this directory check the command, the alias mapping and the report offline.

### Set up

Use a Python environment with Harbor installed. `vllm-sr bench` already sets one
up at a pinned revision for its Terminal-Bench harness, and the task checkout it
prepares can serve as the dataset.

The Router needs three things for the lane:

- a listener the task containers can reach, usually on the Docker bridge, with
  `identity.trust_headers` on and the bridge's network in `trusted_peers`, so
  Claude Code's session header reaches the Router;
- `global.services.router_replay.enabled: true` and the management API, so the
  report can read the session's records;
- an entrypoint `model_names` entry for every model name the lane sends.

The Router takes the session id of an Anthropic Messages request from
`x-claude-code-session-id` when no `x-session-id` is sent, so replay records and
Claude Code's result event share one id without extra configuration.

### Run

```bash
python bench/coding_agent_live/run.py \
  --dataset /path/to/terminal-bench-2-1/tasks \
  --task fix-git --task log-summary-date-ranges \
  --router-url http://172.17.0.1:8899 \
  --model vllm-sr/parent --haiku-model vllm-sr/small \
  --jobs-dir jobs --job-name lane-1

python bench/coding_agent_live/report.py jobs/lane-1 \
  --replay-url http://127.0.0.1:8080
```

`--model` is the Router model name of the main agent. `--opus-model`,
`--sonnet-model`, `--haiku-model` and `--subagent-model` map Claude Code's tier
aliases and its subagent default, and each defaults to `--model`. In Claude
Code 2.1.304 the general-purpose agent takes the subagent default and the
Explore agent keeps its parent's model. An empty value leaves that variable
unset, so a subagent inherits its parent's model. `--claude-code-version`
pins the release, and `--dry-run` prints the Harbor command and the mapping.
`--agent-kwarg KEY=VALUE`, repeatable, passes an option of Harbor's Claude Code
agent, for example `reasoning_effort=xhigh` to pin the effort Claude Code sends,
or `append_system_prompt=...`.
`--agent-env KEY=VALUE`, also repeatable, sets an environment variable for
Claude Code in the task container. Claude Code 2.1.304 starts Agent subagents in
the background and a print-mode run can end before they report, so subagent
runs pass `CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1`.
`--agent-timeout-multiplier` passes Harbor's agent timeout multiplier, for
hardware slower than the task limits assume. Keep it the same for every arm
that is compared.

The report prints one JSON row per trial and a final summary with the pass
count, the trials that ended on an API error, Harbor's exceptions, and the
subagents spawned.

## Codex CLI

Use the same Harbor environment and task checkout as [above](#set-up).
Codex sends Responses requests for every backend format. Point
`--router-url` at the listener visible from the container, without `/v1`.
Keep provider credentials on the Router. This runner uses a placeholder
API key for a test listener on an isolated network.

Enable Responses and Replay. On the listener, trust identity headers
only from the task network. Under
`global.router.learning.protection.identity.headers`, set
`session: session-id` and `agent: thread-id`. Map the entrypoint to
one backend at a time. See the [Codex harness](../../recipes/harnesses/codex.yaml)
for the Messages translation settings.

```bash
python bench/coding_agent_live/codex_run.py \
  --dataset /path/to/terminal-bench-2-1/tasks \
  --task fix-git --task log-summary-date-ranges \
  --router-url http://172.17.0.1:8899 --model vllm-sr/auto \
  --jobs-dir jobs --job-name codex-chat

python bench/coding_agent_live/codex_report.py jobs/codex-chat \
  --replay-url http://127.0.0.1:8080
```

Use a different job name for each backend. Run the report before an
in-memory Replay store is restarted. Without `--replay-url` the report
uses only the Harbor results and Codex logs.

The runner pins Codex CLI 0.179.0 by default (`--codex-version`), disables
web search and subagents, and uses HTTP Responses with reasoning summaries
off. Harbor normally strips the prefix from `--model`. The adapter keeps
the full Router entrypoint. Use `--dry-run` to inspect the command.

Each JSON row keeps the verifier reward and Harbor exception alongside
Codex's version, terminal event, API errors (including recovered retries)
and Replay counts by model. The root thread also carries a thread ID, so
the report groups calls by session. Check `replay_status` before interpreting
missing calls. A failed lookup leaves the trial in the report.
The summary counts a trial as `passed` when the verifier awards 1, even
if Harbor reports a timeout. API errors include incomplete responses
and do not identify which component caused the failure.

### Codex CLI 0.179.0 results

Each cell gives verifier reward and Replay calls for one Terminal-Bench
2.1 trial. Each backend ran behind its own fixed Router entrypoint.
The six sessions below completed with HTTP 200 on all 40 calls and no
Codex API errors.

| Backend format | Model | fix-git | log-summary-date-ranges |
| --- | --- | --- | --- |
| Chat Completions | qwen3.7-flash-2026-07-15 | 1 (7 calls) | 1 (5 calls) |
| Responses | gpt-6.1-terra | 1 (10 calls) | 1 (4 calls) |
| Messages | qwen3.7-flash-2026-07-15 | 1 (8 calls) | 1 (6 calls) |

The runs used Router `bff206da6`, Harbor `eeab9f08` and
Terminal-Bench `7131e437`. We preinstalled the Codex binary and ripgrep
in the task images and ran the original verifier tests with local
pytest 8.4.1 and pytest-json-ctrf 0.3.5. The reference solutions passed
both tasks and the empty runs scored zero.

For Chat Completions the backend rejected developer messages, so we set
`unsupported_capabilities: [developer_role]` on that model. During setup
the default OpenAI profile sent an unsupported
`stream_options.reasoning_summary_delivery` field. The runner uses a
custom HTTP provider instead. Two other Responses configurations failed
on fix-git. The Qwen endpoint returned inconsistent stream event and
status fields, and gpt-5.6-luna hit a rate limit. The table describes
the listed configurations only.
