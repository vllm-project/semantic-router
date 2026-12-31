# Recorded custom-tool sessions on a Messages backend

`codex-cli-0.179.0-messages-backend.json` is a real Codex CLI 0.179.0 session
that ran through a standalone Router built from the change that sends custom
tools to Messages backends, in front of a scripted Messages backend. Both ran
on one host's loopback, and no model was behind the backend. Codex's main agent
ran on `gpt-5.5`, whose bundled catalog entry sends freeform `apply_patch`,
with tool search off as the Router requires. It added a file with
`apply_patch` and started a subagent on `gpt-6.3-astra`, which runs in
Responses lite mode and ran a command through code mode's `exec`. Codex
carried out both custom calls.

Each turn holds the request Codex sent, the Messages reply the backend
streamed for it as sent, and the custom call Codex got back for it.
`TestARecordedCodexSessionRunsOnAMessagesBackend` replays the turns through the
Router. The requests are sanitized: ids are fixed placeholders, paths and hosts
are neutral, and long instructions, texts and function tool schemas are
shortened. Custom tools are kept whole, grammars included.
