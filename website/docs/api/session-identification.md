---
title: Session identification
description: How the Router identifies sessions, conversations and agents from request headers, and which identity session protection needs.
---

# Session identification

Router Learning protection requires a stable, explicit session identity for
related turns. Replay and telemetry also group requests that carry none, by a
fingerprint of how their conversation starts, but that fingerprint never
enables protection.

For the inference connection and a tool-loop check, start with
[Connect an agent harness](../installation/agent-harness).

## Choose the identity you need

For the default `scope: conversation` protection, send both headers:

```http
x-session-id: tenant-42:session-7
x-conversation-id: conversation-3
```

Keep `x-session-id` stable for the session and `x-conversation-id` stable for
each conversation inside it. A policy with `scope: session` reads only the
session header. Use your configured header names if customized.

Under `scope: conversation`, a request with the session header but no
conversation header is still held per conversation. The Router names the
conversation by how it starts, with the fingerprint described under
[The session of a request](#chat-and-messages-api-priority). An agent's
main thread and its side calls, such as a title request, keep separate models.
Send `x-conversation-id` when your harness tracks its conversations: it
replaces the fingerprint and survives a change to the conversation's opening,
such as compaction. Replay reports a fingerprinted conversation with the
identity source `message_hash`. Codex names its conversations: its `thread-id`
replaces the fingerprint the same way. On `/v1/responses` a request that
carries its whole conversation, with no `previous_response_id` and
`store: false` as Codex sends it, or `store` left unset, is named the same
way. A request whose turns are tied by stored responses is named by the root
of that lineage instead: a request with `store: true` by the response it
creates, and a `previous_response_id` continuation by the first response of
the stored chain the Router reads for it. Every request of a chain then shares
the chain's key, keyed with `USER_SCOPE_NAMESPACE_SECRET` as the fingerprint
is, and never stands in for a session id. Replay reports it with the identity
source `response_chain`.

Without the session header the request still routes, but protection does not
retain a model, unless `identity.synthesize: conversation_start` keys it on
its conversation (see
[Protection](../tutorials/learning/protection#keep-a-sessionless-conversation)).

An agent harness that delegates work to subagents can also name each agent.
Protection then holds each named agent on its own model inside the session,
and requests without an agent keep the session or conversation key. The agent
is never required. The harnesses the Router supports need no identity headers
configured, because protection reads what they send:

| Harness | Session | Agent |
| --- | --- | --- |
| Claude Code | `x-claude-code-session-id`, a `session_id_headers` default | `x-claude-code-agent-id`, sent on subagent requests only |
| Codex CLI | `session-id` | `thread-id`; on a root thread it equals `session-id` |
| OpenCode | `x-opencode-session-id` when sent (1.18.34 and later 1.x, 2.0.21 and later), else `x-session-id`, a `session_id_headers` default; on a subagent's calls `x-opencode-parent-session-id` when sent, else `x-parent-session-id` | on a subagent's calls, its own session: `x-opencode-session-id` when sent, else `x-session-id` |
| Pi, with the provider `vllm-sr connect pi` writes, and the VS Code extension | `x-session-id`, a `session_id_headers` default | none |
| LiteLLM session convention (for example, OpenHands SDK) | `x-litellm-session-id`, a `session_id_headers` default | none |
| DeepSeek Harness, with the provider compat `vllm-sr connect deepseek-harness` writes | none: its session in `prompt_cache_key` | on a subagent's calls, its own session, in the same field |
| Cursor, with a custom OpenAI base URL | none | none |
| Cursor CLI, as `cursor-agent-local` | `x-agent-id`, read for Cursor CLI | none: its subagents send the same `x-agent-id` |
| OpenClaw, with `compat.supportsPromptCacheKey: true` on its model entry | none: the session its runtime context names, `Runtime: agent=<id> \| session=<key> \| ...`, or a subagent's requester session | on a subagent's calls, its own session, from the internal context that opens its task |
| Antigravity (`agy`), in enterprise gateway mode | none: `Conversation ID: <id>` in its system prompt; on a subagent's calls, the caller's conversation | on a subagent's calls, its own conversation |
| Copilot CLI, on its bring-your-own-key provider | `x-client-session-id`, read for Copilot CLI | on a subagent's calls (`x-interaction-type: conversation-subagent`), one agent its subagents share |

LiteLLM-compatible clients can send `x-litellm-session-id` with the caller's
conversation ID on each request. The Router accepts it through its existing
session header list. LiteLLM also uses `x-litellm-trace-id` for tracing.
That header does not pin a Router session by default, and this convention
does not supply a separate Router agent identity.

- **Session.** With `identity.headers.session` unset, protection reads the
  session the request pins, `x-vsr-session-id` or a `session_id_headers`
  header, and without one Codex's `session-id`. An OpenCode subagent runs in
  a child session of its own and sends the session that spawned it in
  `x-parent-session-id`. OpenCode 1.18.34 and later 1.x and 2.0.21 or later also send it in
  `x-opencode-parent-session-id`. Unless the request pins a session in
  `x-vsr-session-id`, protection keys the call by that parent session.
  OpenCode 2.0.0 to 2.0.18 send the session's own id in `x-session-id`. From
  2.0.19, `x-session-id` names the session OpenCode shares a prompt cache
  with: the parent for a subagent and the source for a fork. For OpenCode the
  Router reads `x-opencode-session-id` in its place when it is sent, so a
  fork keeps its own session. OpenCode 2.0.19 and 2.0.20 send no
  `x-opencode-` headers, so their subagents read as the main agent and their
  forks join the source session.
  Without a pinned session, an Antigravity call's session is
  `antigravity-<id>`, from the `Conversation ID` line of the
  `<user_information>` block that ends its system prompt; a subagent's
  `<subagent_reminder>` block names the agent that invoked it,
  `invoked by a caller agent (name: "…", id: "<id>")`, and that conversation is
  its session. Only the last such blocks are read, which Antigravity writes
  after the rules and skills a user adds. Without a pinned session, an
  OpenClaw call's session is `openclaw-<key>`, for the session key its runtime
  context names, or a subagent's requester session, since the
  `prompt_cache_key` OpenClaw 2026.12.15 and later send, `openclaw-<hash>`, is
  the same for every conversation of an agent and model (from earlier
  versions, the part before `:` of the key as `openclaw-<session>`), and a
  DeepSeek Harness call's is
  `deepseek-harness-<prompt_cache_key>`. The Router takes this session before
  the decision, as it takes a session header, and reports it with the identity
  source `harness`.
- **Conversation.** Under `scope: conversation`, for a request without a
  conversation header (`x-conversation-id`, or the one
  `identity.headers.conversation` names), protection reads Codex's
  `thread-id`, or the `thread_id` of its turn metadata, or the conversation an
  Antigravity call names as the conversation, and without one the
  conversation's start. Codex's compaction, a tool-less call whose last user
  message is its checkpoint prompt, its title thread, and Antigravity's
  `/compact` summary, whose last user message asks for a continuation summary,
  are held under a key of their own class beside the thread they serve.
- **Agent.** With `identity.headers.agent` unset, protection reads
  `x-claude-code-agent-id`, then `thread-id`. A `thread-id` equal to the
  request's `session-id` marks Codex's root thread, the main agent, and names no
  agent, also when the request pins another session, as
  `vllm-sr connect codex --launch` does. An OpenCode subagent's own session,
  its `x-opencode-session-id` when sent, else its `x-session-id`, is its agent.
  OpenCode is known by its User-Agent, `opencode/<version>` or on 2.x
  `opencode/<channel>/<version>/<name>`, and DeepSeek Harness by its
  User-Agent, `deepseek-harness/<version>`; DeepSeek Harness sends no session
  or agent header, so its calls keep the session the Router derives unless its
  session is in `prompt_cache_key` or the request
  pins one in `x-vsr-session-id`. Cursor is known by a User-Agent that starts
  with `Cursor/` or, for its CLI, `Cursor-CLI/`, and OpenClaw by the
  `<!-- openclaw:` comment its system prompt opens with. Cursor's servers and
  OpenClaw send no session or agent header. Cursor CLI names its chat in
  `x-agent-id`, which is the session while `identity.headers.session` is unset
  and the request pins none. Antigravity is
  known by a User-Agent that starts with `antigravity/`; a subagent's own
  conversation is its agent. An OpenClaw subagent's own session, named in the
  internal context that opens its task, is its agent, and so is a DeepSeek
  Harness subagent's, whose conversation opens with `Agent <parent> sent a
  message:`. Pi is known by a User-Agent that starts with `pi/` and names no
  agent. Copilot CLI is known by a User-Agent that starts with
  `copilot-agent-runtime/`; with `identity.headers.session` unset and no
  pinned session, its `x-client-session-id` is the session, and a call whose
  `x-interaction-type` is `conversation-subagent` belongs to the one agent its
  subagents share, since they name no id of their own.
- **Replay's conversation id for Cursor and OpenClaw.** The conversation-start
  fingerprint reads only the first 512 characters of the first user message,
  and Cursor opens that message with the same workspace preamble in every
  conversation, so its conversations would share one fingerprint. Replay
  therefore files a Cursor or OpenClaw call that pins no session under
  `cursor-start-<hash>` or `openclaw-start-<hash>`. OpenClaw names its session
  in `prompt_cache_key` when its model entry sets
  `compat.supportsPromptCacheKey: true`, and protection then keys on it: the
  session key OpenClaw 2026.12.16's runtime context names, or from earlier
  versions the part before `:` as `openclaw-<session>`, kept across its
  compactions. A
  DeepSeek Harness call without its session in `prompt_cache_key` is filed the
  same way, under `deepseek_harness-start-<hash>`. The hash covers
  the whole first user message, the first 512 characters of the system instructions, the
  request's `user` field and the authenticated tenant, keyed with
  `USER_SCOPE_NAMESPACE_SECRET` as the fingerprint is. Every call of one
  conversation resends them, and only the hash is kept. Replay and tracing
  read it; protection and routing never do. A compaction that rewrites the
  conversation's opening starts a new id.
- **Codex's turn metadata.** Without those headers, protection reads the
  `session_id` and `thread_id` of Codex's `x-codex-turn-metadata`, or of a
  Responses request's `client_metadata`.
- **A configured header replaces the defaults** for its part: set
  `identity.headers.agent` to a header your harness does not send to hold its
  subagents on their parent's model.

Replay records the session and conversation protection reads, from the
configured headers or the defaults above, when that identity is available.
When protection cannot key a call, Replay still files it under the session
the harness names: the configured session header, the pinned session, or
Codex's `session-id`. A Codex Responses call that continues stored state,
under `scope: conversation` without `x-conversation-id`, or a call under an
`identity.headers.session` Codex does not send, is filed under its
`session-id` that way, so a run is one session rather than one per call. An
OpenCode subagent's calls are filed under the session that spawned it.
Replay also records the agent of each call from the harness
defaults above, whichever agent header protection reads, and the agent that
spawned it, Codex's `x-codex-parent-thread-id`: see
[Agent runs](../tutorials/plugin/router-replay#agent-runs). Recording a
conversation ID does not change the protection scope or reset model ownership
under session scope.

The Responses API keeps conversations separate from response lineage. The
Router keeps no Conversations objects and refuses a request that names a
`conversation` with `unsupported_conversation`; see
[Responses state](../installation/protocol-compatibility#responses-state-custom-tools-and-verbosity).
`previous_response_id` retrieves retained history and provides an internal
lineage tracking key, without joining or creating a conversation. That key
doesn't replace the session header Router Learning protection requires; under
`scope: conversation` protection names the chain's conversation by its root,
as above.

## Model selection by Responses thread

The selector reads the previous model and idle time of the request's own
session and agent. If a Codex root thread uses model A and a child uses B, the
root still sees A when it resumes. Replay keeps both threads in one run. Codex
needs no setting for this. For stateless `/v1/responses` calls of a client that
names its threads in a header of its own, set `identity.headers.agent`:

```yaml
global:
  router:
    learning:
      protection:
        identity:
          headers: {session: session-id, agent: thread-id}
```

This works even with learning or protection disabled and needs no change to
`session_id_headers`. The example overrides the session and agent defaults
for all clients. To keep the default session lookup, omit `session`. An
explicit `session: x-session-id` misses Codex's `session-id`.

The request must carry the whole conversation (`store: false` or omitted,
no `previous_response_id`). Without a resolved session or a value in the
explicitly configured agent header, selection uses its usual session history.
A shared `prompt_cache_key` can still give a new thread cache affinity.

## The session of a request {#chat-and-messages-api-priority}

A request belongs to one session, whichever API it comes over. Everything the
Router keeps from one request to the next is kept under it: the session's
model and usage, the providers' own tool-call ids and reasoning signatures,
sticky tools, masking, the circuit breaker's count, memory and Replay. The first
of these that a request has is its session id:

1. The header `identity.headers.session` names.
2. An explicit `x-vsr-session-id` pin.
3. The first present header in `session_id_headers`. The default order is
   `x-session-id`, `x-claude-code-session-id`, then `x-litellm-session-id`.
   An explicit list replaces these client header defaults. An OpenCode
   subagent's request belongs to the session in `x-opencode-parent-session-id`
   when sent, else `x-parent-session-id`.
4. The session a harness names in another way, such as Codex in `session-id`:
   see [the table](#choose-the-identity-you-need).
5. For a Responses request with `store: true` or a `previous_response_id`, the
   first response of its chain.
6. Anthropic `metadata.user_id`, stored with an `ant-md-` prefix.
7. A fingerprint of the first user message and the authenticated user identity.
8. Without an authenticated user, a fingerprint of how the conversation
   starts, stored with a `cc-start-` prefix: the first 512 characters of the
   system and developer instructions and of the first user message, with the
   authenticated tenant (`x-authz-tenant-id`) when the gateway sets one.
9. A hash derived from `x-request-id` as the final fallback.

Protection reads the same session from the first four, and only from the first
when it is set. A Responses client that names no session and leaves `store`
unset can go on in two ways, with its whole conversation or with the
response's id. The Router keeps the providers' ids and signatures for both.

This order keeps explicit conversation keys stable while still giving clients
that send only message history a usable fallback. Every request of a
conversation repeats its start, so a client without a session header gets one
session id for the whole conversation: Replay shows it as one trajectory,
session telemetry accumulates across its turns, and each turn sees the model
the previous turn used. The Router keeps only the hash. With
`USER_SCOPE_NAMESPACE_SECRET` set, the hash is an HMAC-SHA256 under that
secret, as response-cache scoping is: whoever lacks the secret cannot confirm
a guessed conversation start from its id, and another deployment gives the
same start another id. Without the secret it is a plain SHA-256.

Two conversations that start the same way, with the same instructions and
first message in the same tenant, share that id. Their Replay, telemetry and
previous-model lookups then merge; protection, sticky tool state and KV
placement do not, because a derived fingerprint never enables them. Derived
fingerprints are not durable application identifiers either: a client that
rewrites the start of its history, for example by compacting it, starts a new
one. Protection recognizes the conversation behind the new start when the client
shows that it compacted, or when the request
[goes on with a tool loop](../tutorials/learning/protection#hold-the-decision-on-tool-turns)
of the session.

## Privacy and stability

Accepted session header values are trimmed and used as supplied. The Router
does not hash or namespace them. Do not send secrets or raw personal data in
these headers.

If identifiers must be tenant-scoped or pseudonymous, transform them in the
client or trusted gateway and write the result to `x-session-id`. Because that
header has the highest client-supplied priority, downstream router features use
the transformed value consistently.

Keep the chosen id stable for the lifetime of the session. Reusing one id for
unrelated users or conversations can mix session-aware routing state,
telemetry, or memory scope.
