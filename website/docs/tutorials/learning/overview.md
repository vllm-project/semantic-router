---
title: Router Learning
description: Router Learning adjusts the model a decision proposes using what earlier requests showed, such as session protection and adaptation.
---

# Router Learning

## Overview

Router Learning is the router layer for cross-request routing intelligence. It
adjusts the model proposed by semantic decisions without making online state
part of `decision.algorithm`.

The public concepts are:

- `global.router.learning.adaptation`: online model-choice learning.
- `global.router.learning.protection`: session and conversation stability.
- `recipes[].decisions[].adaptations`: per-decision apply, observe, or bypass
  controls.
- Router Replay: optional diagnostics and outcomes for offline recipe learning;
  persistence requires a durable replay backend.

Use Router Learning when a decision should remain semantic, but repeated
requests should consider current model, tool-loop state, prefix-cache evidence,
handoff cost, switch history, or runtime outcomes.

## Key Advantages

- Keeps semantic decisions readable and request-local.
- Gives online model-choice learning and stability protection one shared
  runtime pipeline.
- Lets hard policy decisions bypass learning without changing route rules.
- Records compact response headers and, when replay is enabled, detailed
  Router Replay diagnostics.
- Supports offline analysis that can identify routing problems and evaluate
  recipe changes before deployment.

## What Problem Does It Solve?

Semantic decisions are good at matching the current request, but they do not
remember whether a model was overprovisioned, underpowered, unstable, or expensive in
similar agent flows. Router Learning adds bounded online state and replay-linked
outcomes so the router can improve model choice while keeping recipes in
control.

## When to Use

- Your recipe has multiple candidate models and runtime evidence should improve
  the choice.
- Agent sessions need stability across tool loops, prefix cache, or provider
  state.
- Sensitive decisions need an explicit bypass from online learning.
- You want explicitly configured replay and outcomes to power offline recipe
  experiments.

## Configuration

When configuration omits a setting, the defaults are:

| Setting | Default |
| --- | --- |
| `global.router.learning.enabled` | `false`; the master switch must be enabled. |
| `adaptation.enabled` and `protection.enabled` | `true`, subject to the master switch. |
| `adaptation.candidate_set` | `decision` |
| `protection.scope` | `conversation` |
| Protection identity headers | The session the request pins, else Codex's `session-id`; `x-conversation-id`; the agent Claude Code (`x-claude-code-agent-id`) or Codex (`thread-id`) sends. See [session identification](../../api/session-identification#choose-the-identity-you-need). |

The routing recipes enable conversation protection (scope `conversation`,
holding the decision on tool turns) and leave online adaptation off. These are
configuration-wide settings; decision-level `bypass` controls still apply.

Clients must send a stable session identity for protection to retain a model;
under `scope: conversation`, a request without a conversation identity is held
per conversation, named by how it starts. A missing session identity leaves
routing unprotected and produces a diagnostic. See
[session identification](../../api/session-identification).

The reference `config/config.yaml` enables both components. To also enable online
adaptation and share protection state across replicas, configure:

```yaml
global:
  router:
    learning:
      enabled: true
      adaptation:
        enabled: true
        strategy: routing_sampling
        candidate_set: decision
      protection:
        enabled: true
        scope: conversation
        identity:
          headers:
            session: x-session-id
            conversation: x-conversation-id
        tuning:
          idle_timeout_seconds: 300
          switch_margin: 0.05
          stability_weight: 1.0
      state_store:
        backend: redis
        ttl_seconds: 86400
        timeout_ms: 50
        redis:
          address: redis:6379
          database: 2
          key_prefix: "vsr:router-session:v1:"
```

### Shared state {#shared-state}

The shared store is optional. Request-time reads use a strict timeout and fail
open to the bounded local store. Response-side updates write the same snapshot
to Redis so another replica can recover conversation protection state.

A request makes many calls to the store, so a store that is down is left alone:
after three calls in a row without an answer the Router works from its own
memory, and logs `session_state_store_rests`. It asks every second whether the
store is back, and logs `session_state_store_answers` when it is.

The shared store also keeps what a Router remembers of the replies it handed a
session's client: the provider id behind each short tool-call id, the
`extra_content` of each tool call, the model that signed each block of
reasoning, the tool loop each call belongs to, a held turn's failover, the model
that last served each `prompt_cache_key`, and the conversation a rewritten start
continues. Every Router writes these through, so a session's next request can
reach any replica.

- What never changes once written, an id's provider id or a block's signer, a
  Router reads from its own copy, and from the store on a miss.
- What changes or goes during the session, a Router reads from the store: a
  held turn's failover, which the next instruction drops on whichever Router
  serves it, and the model that last served a `prompt_cache_key`. Its own copy
  stands in only when the store doesn't answer.
- The conversation in flight, which a compaction continues, is whichever of
  the store's and the Router's own copy the later request left.

A tool can run for hours, or wait overnight for a person to approve it. So a
Router keeps what a tool loop needs for a day after its last use: the decision
and model the loop is held on, and the notes above, which live as long as
`idle_timeout_seconds` when that is longer. The model of a `prompt_cache_key`
keeps for an hour. In the shared store `ttl_seconds` sets the time of the
decision and model, a day when unset. Set it lower, and a loop whose tool runs
longer is decided again when another Router serves its next turn.

`address` may be left to the shared connection,
[`global.stores.redis`](../global/stores-and-tools.md#shared-redis-connection),
which can follow a Sentinel primary.

After an upgrade from an older Redis snapshot format, each session establishes
a new protection baseline on its next routed request. Use a durable Replay
store to retain conversation traces across router restarts.

Decision-local controls are sparse. Most decisions inherit global behavior:

```yaml
adaptations:
  mode: bypass
```

Use `bypass` for privacy, security, local-only, compliance, or any other hard
policy route. Use component-level controls when one component should observe or
bypass independently:

```yaml
adaptations:
  adaptation:
    mode: observe
  protection:
    mode: apply
    stability_weight: 1.5
```

## Runtime Flow

```text
base selector
  -> protection preflight
  -> adaptation
  -> protection switch guard
  -> final model
```

Adaptation answers which model looks better from experience. Protection answers
whether exploration or switching is safe now.

## Header And Replay

The `learning` member of `x-vsr-trace` is intentionally compact: each method
with its `action`, `scope` and `reason`.

```http
x-vsr-trace: learning=(adaptation;action=propose_switch;reason=sampled_win protection;action=allow_switch;scope=conversation;reason=switch_allowed)
```

When Router Replay is enabled, detailed fields such as base model, proposal
model, final model, cache warmth, switch cost, candidate scores, sampling
values, and hashed identity diagnostics are stored there and keyed by
`x-vsr-replay-id`.

## Related Pages

- [Adaptation](./adaptations) explains `routing_sampling` and candidate sets.
- [Protection](./protection) explains conversation and session stability.
- [Decision Adaptations](./decision-adaptations) explains decision-local
  controls.
- [Memory And Replay](./memory-and-replay) explains diagnostics and outcomes.

## Evaluate Recipe Changes Offline

Router Learning does not rewrite deployed recipes on the request path. Use the
offline recipe-learning command to turn replay and outcomes into findings,
metrics, candidate variants, experiment estimates, suggested changes, and
experience seed packs:

```bash
vllm-sr optimize recipe-learning \
  --endpoint http://localhost:8080 \
  --recipe-file config.yaml \
  --output-dir ./router-learning-report
```

`--endpoint` targets the Router management API, never the public inference
listener. Export `VSR_MGMT_TOKEN` first when management bearer auth is enabled.

For air-gapped or CI workflows, export replay JSON first and pass it with
`--replay-file`. Add `--cases-file` when eval cases include expected decisions
or models.
