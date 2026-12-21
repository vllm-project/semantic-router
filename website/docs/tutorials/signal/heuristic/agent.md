# Agent Signal

## Overview

`agent` matches the agent a request belongs to: the main agent or a subagent,
the harness that sent it, the type the harness gives the subagent, and the
request's class, such as a compaction. It reads the identity headers Claude
Code, Codex and OpenCode send, with no model inference. Define these rules
under `recipes[].signals.agent`.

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
- Claude Code, Codex and OpenCode traffic share a recipe but need different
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
          description: Claude Code and OpenCode compactions and side requests such as session titles.
          request_classes: [compaction, auxiliary]
```

| Field | Meaning |
| --- | --- |
| `role` | `main` or `subagent`. |
| `harness` | `claude_code`, `codex`, `opencode`, `deepseek_harness`, `cursor`, `openclaw` or `antigravity`. |
| `types` | Subagent types, any of which matches. The comparison ignores case. A rule with `types` matches subagents only, so `role: main` is refused with it. |
| `request_classes` | Matches any listed class among `main`, `subagent`, `workflow`, `compaction`, `auxiliary` and `recovery`. Omit `harness` for client-independent routing. The table below lists the classes supplied by individual harnesses. |

A rule matches when every field it sets matches, and must set at least one.
Rule names are unique within a recipe.

### Use a caller-provided class

Agents can declare a request class without identifying a specific harness.
Both input names are optional and disabled by default.

```yaml
global:
  router:
    routing_input:
      request_class_header: x-request-purpose
      request_class_metadata_key: request_purpose
```

For example, a client can send `X-Request-Purpose: compaction` or, on a
wire format that supports custom metadata, `metadata.request_purpose` set
to `compaction`. Match it with `request_classes: [compaction]` and omit
`harness`. A recognized header wins over metadata, then the Router falls
back to native classification. Class values are trimmed and compared without
case. Use a lowercase header name and ensure the gateway forwards it. Only
use the hint for routing. It conveys no authorization.

Compaction, auxiliary and recovery calls keep separate tool-turn state within the
same recipe and public session. They neither inherit a main task's hold nor
advance its step counter. A later main call still needs the expected history
prefix to continue its hold.

### Give a correction one stronger response

With the routing input above, a client can send `X-Request-Purpose: recovery`
or set `metadata.request_purpose` to `recovery` for the corrective request
alone. Add a signal and a decision above your normal work rules, using a
model from your own provider list. The decision keeps tools available.

```yaml
signals:
  agent:
    - name: correction
      request_classes: [recovery]
decisions:
  - name: recover
    priority: 400
    rules: {type: agent, name: correction}
    modelRefs: [{model: premium}]
```

For an unclassified request, a recipe naming `recovery` also recognizes a
narrow pattern in the current history. A matching tool call and result must
immediately precede a text-only assistant response that repeats a substantial
line at least three times. The next text-only user message must quote the
start of that line, at least 24 characters including eight letters or digits.
The check reads at most 16 KiB of answer and 4 KiB of
follow-up, and skips longer messages. Cancellation alone, a repeated tool
result or an unrelated follow-up cannot trigger this inference.

This repetition check is a routing heuristic. Mark a
normal follow-up explicitly as `main` if it intentionally quotes repeated
material. A declared class takes precedence. The next tool result or new
instruction is evaluated on its own evidence.

### What each harness sends

The role is the agent identity protection reads: a request is a subagent's
when protection reads an agent id for it, and the main agent's when it names
a session and no agent. With `identity.headers.agent` configured, that header
decides the role.

| Harness | Main agent | Subagent | Type | Request class |
| --- | --- | --- | --- | --- |
| Claude Code | `x-claude-code-session-id` and no agent id | `x-claude-code-agent-id` | `x-claude-code-agent-type`: a built-in agent's name, such as `Explore`, `Plan` or `general-purpose`, or `custom` for every custom agent, `teammate` for an agent team member and `fork` for a fork | `x-claude-code-request-class`: `main`, `subagent`, `workflow`, `compaction` or `auxiliary`, on every request |
| Codex CLI | `thread-id` equal to `session-id` | `thread-id` not equal to `session-id` | `x-openai-subagent`: `collab_spawn` for a `spawn_agent` child, whatever its role, and `review` for a review child | none sent: its title thread (turn metadata `thread_title`) is `auxiliary`, a call without tools whose last user message opens with its checkpoint prompt, `You are performing a CONTEXT CHECKPOINT COMPACTION.`, is `compaction`, and every other call is `main` or `subagent` |
| OpenCode | `x-session-id` and no `x-parent-session-id` | `x-parent-session-id`: the session that spawned the subagent, whose own session is in `x-session-id` | none | none sent: a call without tools that opens with OpenCode's built-in title instructions is `auxiliary`, one that opens with its summary instructions is `compaction`, and every other call is `main` or `subagent` |
| Antigravity | `Conversation ID: <id>` in its system prompt, and no caller | its system prompt's `invoked by a caller agent (name: "…", id: "<id>")`: the conversation that invoked the subagent, whose own conversation is its `Conversation ID` | none | none sent: a call whose last user message opens with its continuation-summary request, `You have been working on the task described above but have not yet completed it. Write a continuation summary`, is `compaction`, and every other call is `main` or `subagent` |

Claude Code sends the type and the class only when
`CLAUDE_CODE_GATEWAY_HINT_HEADERS=1` is set in its environment, as
[Anthropic's gateway guide](https://code.claude.com/docs/en/llm-gateway-protocol#gateway-hint-headers)
documents; `vllm-sr connect claude-code` sets it in the `env` block of the
settings it writes. Without it, a rule with `role` or `harness` still matches,
and a rule with `types` or `request_classes` does not. The type comes only with
a subagent's own turns: a subagent's compaction or side request keeps its
agent id, so its role, and carries its class but no type. These headers were
checked with Claude Code 2.1.325 and Codex CLI 0.166.0.

OpenCode is known by its User-Agent, `opencode/<version>`. A subagent runs in a
child session of its own, so the Router files its calls under the session that
spawned it, with the child as the agent, unless the request pins a session in
`x-vsr-session-id`; its subagents cannot start subagents of their own by
default, so a run has one level. OpenCode marks no request class, so its two
side requests are known by the instructions they open with: `You are a title
generator.` for a session title and `You are an anchored context summarization
assistant` (OpenCode 1.19: `You are a context summarization agent.`) for a
summary of the session. A project that replaces those prompts
sends calls that read as `main`. This was checked with OpenCode 1.18.10.

DeepSeek Harness is known by its User-Agent, `deepseek-harness/<version>`. It
names no session, subagent or request class, so `request_classes` cannot go
with `harness: deepseek_harness`, and its calls take the `main` role only when
the request pins a session in `x-vsr-session-id`.

Antigravity is known by its User-Agent, which starts with `antigravity/`, as
in `antigravity/cli/1.5.31 (aidev_client; …; auth_method=gateway)`. It sends
no session header: the `<user_information>` block that ends its system prompt
names the conversation, and a subagent's `<subagent_reminder>` block names the
agent that invoked it. The Router files a subagent's calls under the
conversation that invoked it, with the subagent's own conversation as the
agent. A subagent that a subagent invoked is filed under that subagent. Its
`/compact` summary keeps the conversation and is `compaction`. This was
checked with agy 1.5.31 in enterprise gateway mode.

OpenClaw marks no request class either: a call without tools whose system
prompt opens with its summary instructions, `You are a context summarization
assistant.`, is `compaction`, and so is its memory flush, the turn it runs
before it compacts, whose instruction opens with `Pre-compaction memory flush.`
(checked with OpenClaw 2026.12.8). Every other call is `main` or `subagent`.

Cursor, with a custom OpenAI base URL, sends its calls from Cursor's servers
with `User-Agent: Cursor/<version>`; an agent that only contains `Cursor/`,
such as the browser built into the Cursor desktop app, is not Cursor. OpenClaw
sends the generic agent of the OpenAI SDK it calls through, so it is known by
the comment its system prompt opens with, `<!-- openclaw:`. Its compaction
carries no such comment and is known as a call without tools whose system
prompt opens with its summary instructions, sent with `User-Agent: OpenAI/JS`
and a `prompt_cache_key`. Neither sends a session header or names a
subagent, Cursor names no request class, so `request_classes`
cannot go with `harness: cursor`, and their calls take the `main` role only
when the request pins a session in `x-vsr-session-id`. This was checked
with OpenClaw 2026.11.5 and with Cursor's recorded calls.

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
