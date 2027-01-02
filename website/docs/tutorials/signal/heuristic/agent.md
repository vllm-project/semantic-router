---
title: Agent Signal
description: "agent matches the agent a request belongs to: the main agent or a subagent, the harness that sent it, the type the harness gives the subagent, and the request's class, such as a compaction."
---

# Agent Signal

## Overview

`agent` matches the agent a request belongs to: the main agent or a subagent,
the harness that sent it, the type the harness gives the subagent, and the
request's class, such as a compaction. It reads what each supported harness
sends, its identity headers and the formats of its own calls, with no model
inference. Define these rules under `recipes[].signals.agent`.

## Key Advantages

- Gives each kind of subagent its own model and reasoning effort, for example
  exploration on a small model at low effort and reviews on a strong model at
  high effort, while the main agent keeps the recipe's default.
- Sends a harness's housekeeping, such as compactions and session titles, to
  a small model.
- Reads the same agent identity as [protection](../../learning/protection#agents-that-delegate-to-subagents),
  so a subagent stays on the model its first request got for its whole life.
- Combines with any other signal, so a decision can block a subagent that
  sends personal data or route a reviewer that sees dangerous content.

## What Problem Does It Solve?

A coding harness sends its main agent and every subagent through the same
model name. Without a signal for the agent, a recipe can only route each
request by its text, so an exploration subagent that greps files gets the
model and effort of the main agent, and a reviewer gets whatever its prompt
happens to match.

## When to Use

Use `agent` when:

- subagents of different kinds need different models or efforts;
- a policy applies only to subagents, or only to the main agent;
- traffic from several harnesses shares a recipe but needs different
  routes.

## Configuration

```yaml
recipes:
  - name: default
    signals:
      agent:
        - name: explore
          description: A Claude Code Explore subagent or a Codex spawn_agent child.
          role: subagent
          types: [Explore, collab_spawn]
        - name: reviewer
          description: A Codex review child.
          harness: codex
          types: [review]
        - name: any_subagent
          role: subagent
        - name: housekeeping
          description: Compactions and side requests such as session titles, from any harness.
          request_classes: [compaction, auxiliary]
```

| Field | Meaning |
| --- | --- |
| `role` | `main` or `subagent`. |
| `harness` | `claude_code`, `codex`, `opencode`, `deepseek_harness`, `cursor`, `openclaw`, `antigravity`, `pi` or `copilot_cli`. |
| `types` | Subagent types, any of which matches. The comparison ignores case. A rule with `types` matches subagents only, so `role: main` is refused with it. |
| `request_classes` | Request classes, any of which matches: `main`, `subagent`, `workflow`, `compaction` or `auxiliary`. Claude Code sends the class, and the calls of the other harnesses the table below lists get one as it shows; Cursor calls carry none, so `harness: cursor` is refused with it. |

A rule matches when every field it sets matches, and must set at least one.
Rule names are unique within a recipe.

### What each harness sends

The role is the agent identity protection reads: a request is a subagent's
when protection reads an agent id for it, and the main agent's when it names
a session and no agent. With `identity.headers.agent` configured, that header
decides the role.

| Harness | Main agent | Subagent | Type | Request class |
| --- | --- | --- | --- | --- |
| Claude Code | `x-claude-code-session-id` and no agent id | `x-claude-code-agent-id` | `x-claude-code-agent-type`: a built-in agent's name, such as `Explore`, `Plan` or `general-purpose`, or `custom` for every custom agent, `teammate` for an agent team member and `fork` for a fork | `x-claude-code-request-class`: `main`, `subagent`, `workflow`, `compaction` or `auxiliary`, on every request |
| Codex CLI | `thread-id` equal to `session-id` | `thread-id` not equal to `session-id` | `x-openai-subagent`: `collab_spawn` for a `spawn_agent` child, whatever its role, and `review` for a review child | none sent: its title thread (turn metadata `thread_title`) is `auxiliary`, a call without tools whose last user message opens with its checkpoint prompt, `You are performing a CONTEXT CHECKPOINT COMPACTION.`, is `compaction`, and every other call is `main` or `subagent` |
| OpenCode | its session and no parent session header | `x-opencode-parent-session-id`, else `x-parent-session-id`: the session that spawned the subagent, whose own session is in `x-opencode-session-id`, else `x-session-id` | none | none sent: a call without tools that opens with OpenCode's built-in title instructions is `auxiliary`, a call whose last user message asks for its summary is `compaction`, as was OpenCode 1.x's call without tools that opens with its summary instructions, and every other call is `main` or `subagent` |
| OpenClaw | the session its runtime context names, `Runtime: agent=<id> \| session=<key> \| ...`, and no subagent context | the internal context OpenClaw opens a subagent's task with, `[Subagent Context] You are running as a subagent`, which names the subagent's session in `- Your session: <key>.`; the subagent shares its requester's `prompt_cache_key` | none | none sent: a call that asks for its context checkpoint, `Write the context checkpoint for this session now.`, is `compaction`, as are its memory flush and, before OpenClaw 2026.12.16, its call without tools that opens with its summary instructions; every other call is `main` or `subagent` |
| Antigravity | `Conversation ID: <id>` in its system prompt, and no caller | its system prompt's `invoked by a caller agent (name: "…", id: "<id>")`: the conversation that invoked the subagent, whose own conversation is its `Conversation ID` | none | none sent: a call without tools that opens with its title instructions, `You are a conversation title generator.`, is `auxiliary`, a call whose last user message opens with its continuation-summary request, `You have been working on the task described above but have not yet completed it. Write a continuation summary`, is `compaction`, and every other call is `main` or `subagent` |
| DeepSeek Harness | its session in `prompt_cache_key`, with the provider compat `vllm-sr connect deepseek-harness` writes | a session of its own, whose first user message opens with its parent's message, `Agent <parent> sent a message:` | none | none sent: a call without tools that opens with its title instructions, `Create a concise title for an AI coding-assistant session`, is `auxiliary`, a call whose last user message opens with its checkpoint request, `You are performing a CONTEXT CHECKPOINT COMPACTION.`, is `compaction`, and every other call is `main` or `subagent` |
| Pi | `x-session-id`, with the provider `vllm-sr connect pi` writes | none: Pi runs no subagents | none | none sent: a call without tools that opens with its summary instructions, `You are a context summarization assistant.`, a compaction or the summary of a branch the user leaves, is `compaction`; Pi titles no session, and every other call is `main` |
| Copilot CLI | `x-client-session-id`, with `User-Agent: copilot-agent-runtime/<version>` | `x-interaction-type: conversation-subagent`: one agent its subagents share | none | `x-interaction-type: conversation-compaction` is `compaction`; every other call is `main` or `subagent` |
| Cursor CLI | `x-agent-id`, with `User-Agent: Cursor-CLI/<version>` | none: its subagents send the same `x-agent-id` | none | none sent |

Claude Code sends the type and the class only when
`CLAUDE_CODE_GATEWAY_HINT_HEADERS=1` is set in its environment, as
[Anthropic's gateway guide](https://code.claude.com/docs/en/llm-gateway-protocol#gateway-hint-headers)
documents; `vllm-sr connect claude-code` sets it in the `env` block of the
settings it writes. Without it, a rule with `role` or `harness` still matches,
and a rule with `types` or `request_classes` does not. The type comes only with
a subagent's own turns: a subagent's compaction or side request keeps its
agent id, so its role, and carries its class but no type. CI replays a
recorded session of each harness to keep this list current.

OpenCode is known by its User-Agent, `opencode/<version>` or on 2.x
`opencode/<channel>/<version>/<name>`. OpenCode 1.18.34 and later 1.x and 2.0.21 or later send
`x-opencode-session-id` and `x-opencode-parent-session-id`. From 2.0.19,
`x-session-id` carries the parent's id on a child's calls, so the Router reads
the `x-opencode-` headers when they are sent. OpenCode 2.0.19 and 2.0.20 send
none, so their subagents match as `role: main`. A subagent runs in a
child session of its own, so the Router files its calls under the session that
spawned it, with the child as the agent, unless the request pins a session in
`x-vsr-session-id`; its subagents cannot start subagents of their own by
default, so a run has one level. OpenCode 2.x runs a subagent in the
background and sends its calls the parent's session in `x-session-id` too, so
the child is read from `x-opencode-session-id`. OpenCode marks no request
class, so its side requests are known by the instructions they carry. A
session title opens with `You name conversations so the user can find them
later` (OpenCode 1.x: `You are a title generator.`). OpenCode 2.x compacts in
the conversation itself, with its tools: its last user message asks for the
summary, `You MUST summarize the conversation above into a structured
summary`, again when the answer missed its template (`The previous response
did not fill in the required summary template.`), or to update the checkpoint
a compacted conversation starts with (`Update the existing checkpoint in the
conversation above into one consolidated summary.`). OpenCode 1.x made a call
of its own that opened with `You are an anchored context summarization
assistant` (OpenCode 1.19: `You are a context summarization agent.`). A
project that replaces those prompts sends calls that read as `main`.

DeepSeek Harness is known by its User-Agent, `deepseek-harness/<version>`. It
sends no session header. With `compat.promptCacheKeyMode: enabled` on its
provider, which `vllm-sr connect deepseek-harness` writes, it sends its own
session id in `prompt_cache_key` on every call, its titles and compactions
included, and the Router keys its session on it; without it, its calls take
the `main` role only when the request pins a session in `x-vsr-session-id`. A
subagent runs in a session of its own, which opens with its parent's message,
`Agent <parent> sent a message:`, the root agent being `lead`; its parent's
session is not in the request, so Replay files it as a run of its own.

Antigravity is known by its User-Agent, which starts with `antigravity/`, as
in `antigravity/cli/1.5.31 (aidev_client; …; auth_method=gateway)`. It sends
no session header: the `<user_information>` block that ends its system prompt
names the conversation, and a subagent's `<subagent_reminder>` block names the
agent that invoked it. The Router files a subagent's calls under the
conversation that invoked it, with the subagent's own conversation as the
agent. A subagent that a subagent invoked is filed under that subagent. Its
`/compact` summary keeps the conversation and is `compaction`.

Copilot CLI is known by its User-Agent, which starts with
`copilot-agent-runtime/`. It sends its session in `x-client-session-id`, and
`x-interaction-type` names a call's kind: `conversation-subagent` for a call of
a subagent its `task` tool launched, which is `subagent`, and
`conversation-compaction` for its summary of the history, which is
`compaction`; every other call is `main`. Its subagents name no id of their
own, so they share one agent beside the main agent, and no subagent type. Run
with `-p` it makes no title call.

OpenClaw marks no request class either. OpenClaw 2026.12.16 compacts in the
conversation itself, with its tools: its last user message, after the minute
OpenClaw puts before each message, asks for the session's context checkpoint,
`Write the context checkpoint for this session now.`, and is `compaction`.
Earlier versions made a call without tools whose system prompt opens with its
summary instructions, `You are a context summarization assistant.`, also
`compaction`. So is its memory flush, the turn it runs before it compacts,
whose instruction opens with `Pre-compaction memory flush.`. When OpenClaw
compacts before it sends an instruction, both prompts come behind that
instruction, as another part of the same user message, and the call is still
`compaction`: the instruction is decided when it is sent on its own. Every
other call is `main` or `subagent`.

OpenClaw sends a `prompt_cache_key` when its model entry sets
`compat.supportsPromptCacheKey: true`, as `vllm-sr connect openclaw` writes.
Since 2026.12.15 it is `openclaw-<hash>`, the same for every conversation of
an agent and model, so protection keys the session on the one the runtime
context of each request names, `Runtime: agent=<id> | session=<key> | ...`;
earlier releases sent `<session>:<compaction generation>`, whose session it
keys on. OpenClaw runs its memory flush in a session of the agent's own,
`agent:<id>:internal-session-effects`, which keeps that session. OpenClaw runs a subagent,
which `sessions_spawn` starts, in a session of its own that shares its
requester's `prompt_cache_key`, and names it only in the internal context it
opens the subagent's task with: `[Subagent Context] You are running as a
subagent` beside `- Your session: <key>.`. The Router reads the subagent's
session there as its agent, and never from text outside that block.

Pi, the coding agent, is known by its User-Agent, `pi/<version> (<platform>;
<runtime>; <arch>)`, the detailed identity of the pi-ai library it calls
through. An application built on pi-ai that keeps the library's default
identity sends the same agent and reads as Pi; DeepSeek Harness and OpenClaw
set their own. Pi sends its session in `x-session-id` when its provider turns
session affinity headers on, as the provider `vllm-sr connect pi` writes does.
It runs no subagents and titles no session. Its compaction, and the summary of
a branch the user leaves with `/tree`, are calls without tools whose system
prompt opens with `You are a context summarization assistant.`, sent with no
session header; both are `compaction`.

Cursor, with a custom OpenAI base URL, sends its calls from Cursor's servers
with `User-Agent: Cursor/<version>`; an agent that only contains `Cursor/`,
such as the browser built into the Cursor desktop app, is not Cursor. OpenClaw
sends the generic agent of the OpenAI SDK it calls through, so it is known by
the `prompt_cache_key` it sends since 2026.12.16, `openclaw-` and 32 hex
digits, or by how its system prompt opens: with the sentence
`You are a personal assistant running inside OpenClaw.`, before 2026.12.23
behind the comment `<!-- openclaw:`. Before 2026.12.16 its compaction carried
neither and was known as a call without tools whose system prompt opens with
its summary instructions, sent with `User-Agent: OpenAI/JS` and a
`prompt_cache_key`. Neither sends a session header, Cursor names no subagent
or request class, so `request_classes` cannot go with `harness: cursor`, and
its calls take the `main` role only when the request pins a session in
`x-vsr-session-id`.

Cursor CLI, run as `cursor-agent-local`, calls the gateway itself with
`User-Agent: Cursor-CLI/<version>` and names its chat in `x-agent-id`. It is
also `harness: cursor`, and that chat is its session, so its calls take the
`main` role; its subagents send the same `x-agent-id` and take it too.

## Decision Usage

Each decision names its model and effort in `modelRefs`, as any decision does;
see [Model reasoning](../../../installation/model-reasoning#select-reasoning-in-a-decision).
The main agent matches no agent rule here and keeps the default decision,
except for its compactions and side requests, which the `housekeeping`
decision sends to the small model, ahead of the subagent routes so that a
subagent's compaction goes there too.

```yaml
recipes:
  - name: default
    decisions:
      - name: exploration
        priority: 100
        rules:
          type: agent
          name: explore
        modelRefs:
          - model: small-model
            use_reasoning: true
            reasoning_effort: low
      - name: review
        priority: 100
        rules:
          type: agent
          name: reviewer
        modelRefs:
          - model: strong-model
            use_reasoning: true
            reasoning_effort: high
      - name: housekeeping
        priority: 150
        rules:
          type: agent
          name: housekeeping
        modelRefs:
          - model: small-model
            use_reasoning: true
            reasoning_effort: low
      - name: default
        priority: 1
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: default-model
```

Protection holds each subagent on the model its first request got, under its
own key, so the subagent keeps it for its whole life. The agent headers come
with every request of the subagent, so its requests keep matching the same
decision; a decision of higher priority that matches one of them, such as a
personal-data route, moves that request. A compaction or side request is held
under a key of its class beside its agent's, so the `housekeeping` decision
never moves the model its agent is held on.

### Block a request

A decision whose `fast_response` sets `block: true` refuses the request with
its message; see [Fast Response](../../plugin/fast-response#block-a-request).
Here a subagent that sends personal data, and any request with dangerous
content, are refused:

```yaml
recipes:
  - name: default
    signals:
      pii:
        - name: personal_data
      safety:
        - name: dangerous
          labels: [Violence, Guns and Illegal Weapons, S1, S9]
          predicate: {gte: 0.7}
    decisions:
      - name: block_subagent_personal_data
        priority: 300
        rules:
          operator: AND
          conditions:
            - {type: agent, name: any_subagent}
            - {type: pii, name: personal_data}
        plugins:
          - type: fast_response
            configuration:
              message: Subagents may not send personal data.
              block: true
      - name: block_dangerous
        priority: 300
        rules:
          type: safety
          name: dangerous
        plugins:
          - type: fast_response
            configuration:
              message: This request was blocked by the safety policy.
              block: true
```

### Custom agents and roles

Claude Code reports every custom agent as `custom`, and Codex reports every
`spawn_agent` role as `collab_spawn`, so neither names one custom agent or
role. To give one its own model and effort, give it its own model name: publish
a name in an entrypoint's `model_names` and name it in the agent's definition,
the `model` field of a Claude Code agent's frontmatter. That entrypoint's
recipe chooses the model and effort.

```yaml
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
  - model_names: [vllm-sr/review]
    recipe: review
```

```markdown
---
name: code-reviewer
description: Reviews a change for mistakes.
model: vllm-sr/review
---
```

Claude Code sends that name as the subagent's model, so its requests resolve
to that entrypoint. In Codex, `spawn_agent` can start a child on another
published model name the same way, once Codex's model catalog lists it; see
[Protocol compatibility](../../../installation/protocol-compatibility#namespace-tools-multi-agent-and-mcp).

## Seeing Why

The response names the decision in `x-vsr-selected-decision`. The replay record
lists the rule under `signals.agent`, and `x-vsr-trace` lists `agent:<name>`
under `signals` for a caller allowed to see it.

## Dependencies and Limitations

The headers are sent by the client, so a caller can claim any role or type,
and any client can name itself OpenCode in its User-Agent. Use the signal to
choose models, not to grant access. The classify and routing
preview APIs receive no harness headers, so agent rules never match there.
A native System One recipe cannot read the signal.
See a complete example:
[`config/fragments/signal/agent/subagent-roles.yaml`](https://github.com/vllm-project/semantic-router/blob/main/config/fragments/signal/agent/subagent-roles.yaml).
