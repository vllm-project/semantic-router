# Recorded agent-harness sessions

Each file is one session an official install of an agent harness sent
through its own API (Chat Completions, Messages or Responses, the file's
`path`): its main agent's tool loops, a subagent where the harness has one,
the titles and compactions it asks for on its own, and the turns it writes
into the conversation itself. The
`agent-harness-recordings` case of the `agent-harnesses` profile replays every
request through the gateway, and `TestRecordedHarnessSessions*` in
`src/semantic-router/pkg/extproc` replays them in process from identical copies
in that package's `testdata/harness_sessions`, since the Router's code may not
read this module's files. `TestAgentHarnessRecordingsMatchTheRouterCopies`
fails when the two copies differ.

| File | Recorded with |
| --- | --- |
| `claude-code-2.1.353-session.json` | `claude -p` and `claude -p --continue` with the settings `vllm-sr connect claude-code` writes, over Messages; the subagent through its `Agent` tool; an auto-compaction in the middle of an instruction, with `CLAUDE_CODE_AUTO_COMPACT_WINDOW` |
| `codex-cli-0.179.0-session.json` | `codex exec --subagents` and `codex exec resume` with the profile `vllm-sr connect codex` writes, over Responses; the subagent through `spawn_agent`; an auto-compaction with `model_auto_compact_token_limit`; then `codex exec review --uncommitted` |
| `codex-cli-0.179.0-responses-lite-session.json` | `codex exec --subagents` on `vllm-sr/auto`, whose `spawn_agent` starts the subagent on `gpt-6.3-astra`, a model Codex's bundled catalog runs in Responses lite mode: the subagent's requests declare its tools in an `additional_tools` input item, its code-mode `exec` among them, and send `reasoning.context` (the recording names the model `vllm-sr/auto` throughout) |
| `opencode-2.6.6-session.json` | `opencode run` and `opencode run --continue`, its 2.x `providers` entry for an OpenAI-compatible endpoint |
| `opencode-2.7.0-picture-session.json` | `opencode run --standalone --auto` on a model with image input: a picture its `read` tool returns, which it sends in a user message of its own, behind the file's name |
| `openclaw-2026.12.16-session.json` | `openclaw agent --local --session-id`, a `models.providers` entry with `compat.supportsPromptCacheKey: true`; the subagent through `sessions_spawn` |
| `openclaw-2026.12.23-session.json` | the same provider entry with a 56,000-token window: a compaction before an instruction that waits, whose prompts come behind that instruction in its message, and one in the middle of an instruction; its system prompt opens without the comment |
| `openclaw-2026.12.23-notice-session.json` | the same provider entry; the agent changes a file after its last command, and OpenClaw sends its answer back with a `Runtime notice` |
| `antigravity-1.6.1-session.json` | `agy -p` and `agy -p --continue` in gateway mode (`gateway.wireProtocol: openai`); the subagent through `invoke_subagent`; first, the title call of an interactive `agy -i` run, which only the TUI makes |
| `deepseek-harness-0.3.0-rc.4-session.json` | `dsh --profile headless --json` and `--session-id`, a `llm-pi-ai` provider with `compat.promptCacheKeyMode: enabled`, as `vllm-sr connect deepseek-harness` writes it |
| `pi-1.10.0-session.json` | `pi --mode rpc` (prompts, a steer, a `!` command, a compaction), the provider `vllm-sr connect pi` writes |
| `copilot-cli-1.0.129-session.json` | `copilot -p` and `copilot --resume -p` on its bring-your-own-key provider (`COPILOT_PROVIDER_TYPE=openai`, `COPILOT_PROVIDER_WIRE_API=completions`); subagents through its `task` tool, one waited on and one in the background, whose notification Copilot CLI follows with a `read_agent` call of its own; `/compact`, then two compactions in the middle of an instruction, forced by tool output larger than `COPILOT_PROVIDER_MAX_PROMPT_TOKENS` leaves room for |

Each harness ran from an empty home with outbound connections closed, a
placeholder key and no login, against a loopback recorder that answered with
scripted tool calls and summaries. Every task is synthetic.

## Format

`client`, `version` and `path` name the recording. Each entry of `requests`
holds the `headers` that identify the harness and its session, the `body` as
sent, and `expect`, what the Router must read from it:

| Field | Meaning |
| --- | --- |
| `harness` | The `agent` signal's harness. |
| `role` | `main`, `subagent`, or empty when the call names no session. |
| `request_class` | `main`, `subagent`, `compaction` or `auxiliary`. |
| `turn_kind` | The newest turn's `x-vsr-turn-kind`; empty for a title or compaction call. |
| `session`, `agent` | Labels: requests with one label share a protection session or agent id, and different labels never do. Empty means none. |
| `hold` | How protection keeps the request on its instruction's step under `scope: conversation` with `hold_decision_on_tool_turns`: `tool_loop`, `harness_turn`, `compaction` (the first request after a compaction that goes on with the instruction in flight), or empty for a request that is decided. |

## Adding a recording

1. Record a session from an official install against a loopback recorder that
   keeps every request in full. Cover the harness's tool loop, a subagent, its
   titles, a compaction and the turns it writes.
2. Replace ids with the placeholders the replay scopes to a run
   (`00000000-0000-4000-8000-<n>`, `ses_fixture<n>`, `openclaw-<32 hex>`),
   paths with `/workspace` and `/agent-home`, hosts with `fixture-host`, and
   dates with `2026-01-01`. Shorten system prompts, tool schemas and long texts
   around the parts the Router reads. `TestAgentHarnessRecordingsAreSanitizedAndLabelled`
   rejects the common leaks and any file over 128 KiB.
3. Label each request from the harness's own formats, and name the version in
   the agent signal and protection docs.
4. Copy the file to `src/semantic-router/pkg/extproc/testdata/harness_sessions`.
