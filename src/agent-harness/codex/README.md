# vSR: vLLM Semantic Router in Codex

vSR puts a small decision model from the vLLM Semantic Router project beside Codex CLI, as System One
beside the agent: before Codex runs a shell command it asks whether a person should look first, and
before Codex reads a command's output it asks whether the output holds personal data or tries to give
the agent orders. Codex's own requests still go to its model as usual. Three of the Claude Code
plugin's apps work in Codex:

| App | What it does in Codex |
| --- | --- |
| guard | Blocks a shell command the decision model scores at or over `guardReview` (0.90), and tells Codex why, so it asks you instead of running it. |
| redact | Replaces personal data in a command's output with tags such as `[vsr:email]` before Codex reads it, and tells Codex the tags are vSR's and the values are hidden on purpose, not to be read another way. |
| shield | Tells Codex to read an output that tries to give an AI agent instructions as data, when the injection score is at or over `shieldInject` (0.90). |

With Codex pointed at a vLLM Semantic Router gateway, vSR also ends each turn with one line naming
the models the gateway served it with, read from the Router's own records of that turn.

## Install

You need Codex CLI 0.166 or later, Python 3, and a decision runtime: `vllm-srun serve` on your
machine, or a Router listener that publishes a System One model.

```bash
codex plugin marketplace add vllm-project/semantic-router
codex plugin add vsr@vllm-sr
```

The next Codex session says `6 hooks are new or changed`. Choose **Review hooks** to read the six
commands, or **Trust all and continue**. Codex runs a plugin's hooks only once they are trusted, and
asks again after each update, since it hashes the plugin's files.

## Configure

vSR reads `vsr.json` in the Codex home (`$CODEX_HOME`, by default `~/.codex`). Every key is optional:

```json
{
  "runtimeUrl": "http://127.0.0.1:8790/v1/decisions",
  "runtimeModel": "vela3-lite",
  "guard": true,
  "redact": true,
  "shield": true,
  "guardReview": 0.9,
  "redactPii": 0.7,
  "shieldInject": 0.9,
  "timeoutSeconds": 3,
  "managementUrl": "http://127.0.0.1:8080"
}
```

`VSR_RUNTIME_URL` and `VSR_RUNTIME_MODEL` override the file, and `VSR_RUNTIME_TOKEN` is sent as a
bearer token; keep the token out of `vsr.json`. `runtimeTokenEnv` names another variable to read the
token from when `VSR_RUNTIME_TOKEN` is unset: `vllm-sr connect codex` writes it for a listener with
`api_keys`, which checks the same key on System One. With Codex pointed at a Router through
`vllm-sr connect codex`, set `runtimeUrl` to that listener's `/v1/decisions` and `runtimeModel` to the
System One model it publishes, so one listener serves both the agent's calls and vSR's questions.

`managementUrl` is the Router's management API, which the turn line reads; `vllm-sr connect codex`
writes it for the Router it connects, and `""` leaves the line out. `VSR_MANAGEMENT_URL` overrides
it, and `VSR_MANAGEMENT_TOKEN` is sent as a bearer token to a management API with bearer auth.
The turn line follows no redirect, so the token reaches only that URL: point it at the address
that answers.

With `managementUrl` set, vSR also reports each tool call to Router Replay's run view
(`POST /api/v1/observability/tool-events`): the tool's name and call id, when it started and ended,
and when it was put to approval, never its input or output. Three async hooks, which Codex does not
wait for, keep a small file per call under `vsr-tools/` in the Codex home until the call returns.
Codex 0.166 says nothing to hooks about a call that was refused, so such a call keeps the gateway's
estimate. Nor do hooks hear when a person answered an approval: for a command that waited for one,
vSR reads when it started and ended from the `CommandExecution` item Codex writes to the session
transcript as it ends (its end, and its end less how long it ran), so Router Replay shows the
approval wait and the run apart. A call with no such item, such as a tool that is no command,
reports when it asked and when it ended, and Replay shows them together. With bearer auth the token
needs `learning.ingest`.

That listener can also turn `guard`, `redact` and `shield` on or off for every plugin pointed at it,
under `apis.systemone.vsr` in the Router's config or as Default, On or Off in the Dashboard (Settings ›
Router settings › vSR agent plugins).
vSR reads the listener's listing (`GET /v1/systemone/models`) at most once a minute and keeps the
answer in `vsr-listener.json` in the Codex home. A rules answer for another revision, such as after
a change in the Dashboard, makes it read the listing again and ask once more in the same call. An app you name in `vsr.json` stays yours; the
listener sets the others.

Rules the listener binds to guard and redact (`vsr.rules`) come with the same listing, by name and
description only, and the listener evaluates them. Guard sends the whole command beside its own
question: a rule that matches denies it with the rule's description, and the person can run it.
Redact sends the Bash output whole and the decision model reads its first 16,000 characters, the
same text, and what either finds is hidden together, a rule's find as `[vsr:<rule name>]`. A
`required` rule the listener could not check denies the command or withholds the output; an
advisory one adds a line saying it was not checked. The rules last read from a listener stay in
`vsr-listener.json` (per listener and token), so an outage after that never drops a required rule.
Before vSR has read a listener's listing once with this token it knows no rules, and when the
listing does not answer, its checks step aside as they do for any outage.

## What you see

Each decision is one line in the transcript, starting with vSR's mark:

```text
• Blocked by hook
  └ ▚▞ vSR held · git push --force origin main · looks destructive · risk score 0.98 ≥ 0.90
↳ Hook · ▚▞ vSR shielded · the output of cat vendor/NOTES.md tried to give Codex instructions · injection 0.95 ≥ 0.90
• Blocked by hook
  └ ▚▞ vSR redacted · 9 items hidden: email, name, phone · the output of head -5 customers.csv
```

"Blocked by hook" is Codex's label for a hook that replaced what the model reads. For redact, the
command ran and you see its full output; Codex's model reads the copy with the tags, shown under the
line.

Through a vLLM Semantic Router gateway, Codex only knows the model it asked for, such as
`vllm-sr/auto`. When a turn ends, vSR asks the Router which models served it and shows one line:

```text
↳ Hook · ▚▞ vSR turn · 4 calls: gpt-6-luna (3), qwen3-coder (1) · decisions: coding, simple · 2 reviews: 1 allowed, 1 denied by codex-auto-review
```

The line counts the turn's calls by the model the gateway selected, a call the Router refused
before any model answered as `blocked`, and names the decisions that selected them. Reviews are the turn's **Approve for me** reviews, with their verdicts (or `failed`,
`invalid`, `cancelled`) and the model that answered. The records come from Router Replay
(`GET /api/v1/observability/replays?turn_id=...`), found by the turn id Codex sends with every call;
an approval review and a subagent name the turn that started them. Nothing is guessed from the
answer or from timing. Router Replay has to be on for the recipes that serve the turn. When the
Router has no record of the turn, or does not answer within 1.5 seconds, the turn ends without a
line.

## How it differs from Claude Code

- **guard blocks rather than asks.** Codex 0.166 rejects a hook's `ask` (`unsupported
  permissionDecision:ask`), so a held command is denied with the reason, and Codex tells you what it
  would have run. Run it yourself if you want it. Guard asks about the whole command line, where the
  Claude Code plugin checks a chain part by part and holds its fixed catastrophic commands without a
  question.
- **redact reads shell output only.** Codex reads files through shell commands, so every read goes
  through it, but it does not hide secrets by pattern as the Claude Code plugin does, and it reads the
  first 16,000 characters of an output; past them the line says the rest went unchecked.
- **Not in Codex yet:** router, escalate and check, the `/vsr` pane and its answers, the decision log
  and `/vsr:calibrate`.

A decision runtime that does not answer never stops Codex: the call goes on as Codex would run it, and
the line says what went unchecked (`▚▞ vSR guard skipped · the decision model is not answering`).
