---
title: Entrypoints
description: Expose stable virtual model names that select a routing recipe through the model field of supported inference APIs.
---

# Entrypoints

## Overview

An entrypoint is a public virtual model name that maps to one recipe. Clients
select it through the `model` field in the supported Chat Completions, Responses,
or Messages API, so they do not need a Router-specific API or header to select
the recipe. See [Connect an agent harness](../../installation/agent-harness)
for the client connection and session setup.

## What Problem Does It Solve?

Keep a stable name such as `company/flash` in the harness while changing
the models, thresholds, or algorithms behind it.

## When to Use

Create an entrypoint when you want to:

- publish latency, quality, cost, safety, or team-specific routing objectives;
- move a client between policy versions without exposing backend model IDs; or
- run several isolated policies in one Router deployment.

Use `vllm-sr/auto` or an explicitly declared default entrypoint when every routed
request should use the default policy. Use a concrete provider model name only
when the caller deliberately wants to bypass signals, decisions, algorithms,
and route-local plugins.

## Configuration

Each entrypoint lists one or more aliases and the recipe they select. With
several recipes, exactly one chat entrypoint is marked `default: true`; its
recipe is the default recipe:

```yaml
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
  - model_names:
      - company/flash
      - company/fast
    recipe: flash
recipes:
  - name: default
  - name: flash
    description: Low-latency routing for interactive requests.
    strategy: priority
    decisions: []
```

Both aliases select the same recipe. A client uses either name like any other
chat-completions model:

```bash
curl http://localhost:8899/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "company/flash",
    "messages": [{"role": "user", "content": "Summarize this request."}]
  }'
```

The entrypoint name never reaches a provider. After the recipe chooses a
backend, the Router rewrites the request to that backend's model name.

An entrypoint can also set `allow_lossy_translation`, the protocol losses the
Router accepts for its requests. It replaces
`global.router.allow_lossy_translation` for that entrypoint, and `[]` accepts
none, so two agent harnesses can share one gateway with different losses. See
[One gateway for Claude Code and Codex](../../installation/agent-harness-router#one-gateway-for-claude-code-and-codex).

## Request resolution

| Requested model | Router behavior |
| --- | --- |
| An `entrypoints[].model_names` value | Evaluate only the mapped recipe. |
| `vllm-sr/auto`, in a document with one recipe and no entrypoint for it | Evaluate that recipe. |
| An explicitly declared ReMoM, Fusion, or Flow entrypoint | Evaluate its recipe; the matched decision selects the looper algorithm. |
| A concrete provider model or LoRA name | Send directly to that backend without recipe routing. A LoRA name that more than one model declares is refused with `model_not_found`; a decision selects it through `model` and `lora_name`. |

`GET /v1/models` lists visible entrypoints with routing metadata. With
`global.router.list_backend_models: true` the list also names, sorted, every
model and LoRA name a direct request is served for. Successful routed
responses expose `x-vsr-selected-recipe`; Router Replay and the Dashboard's
**Requests** page can also filter records by recipe.

Set `global.router.entrypoints_only: true` to serve only the names explicitly
declared in `entrypoints` for the requested API, on every listener. A public
entrypoint needs no key. Listener model grants still apply. A listener cannot redirect a withheld name to its catch-all entrypoint.
A direct backend or LoRA name, or the built-in
`vllm-sr/auto` without an explicit declaration, cannot be used as a shortcut:
the Router refuses the request before routing, even with skip-processing enabled.
Model discovery then lists only explicit entrypoints, even if `list_backend_models`
is on. With no explicit entrypoints for an API, there are no eligible models.
The default is `false`. This setting does not change access to stored Responses.

## Protect an entrypoint

The Router can serve public and protected aliases on the same listener. This
example assumes a recipe named `default`. Set both variables in the Router
process before activating the configuration.

```yaml
global:
  router:
    entrypoints_only: true
entrypoints:
  - model_names: [company/public]
    recipe: default
    default: true
  - model_names: [company/fast, company/fast-v2]
    recipe: default
    client_auth:
      type: bearer_api_key
      api_key_envs: [FAST_CURRENT, FAST_NEXT]
```

Send `Authorization: Bearer <key>` for either fast alias. Missing or invalid
credentials return `401` before routing. The two aliases accept the same keys.
Use a separate entrypoint for a different set of keys, even when both entries
use the same recipe. Omit `client_auth` for public access. An empty policy,
`null`, a literal key, or a dollar-prefixed reference is invalid. Only put
variable **names** in `api_key_envs`. Any missing or empty value prevents activation.

`GET /v1/models` returns public names and those the caller can use. With no
visible models the result is an empty list. On the management port this route
also uses the entrypoint key and needs no management token. Both catalogs send
`Cache-Control: no-store`. In Dashboard Playground, an administrator with the
dedicated protected-model permission can use a key held by the Dashboard
server. A Router denial leaves the Dashboard session signed in.

### Migrate and rotate keys

1. Before upgrading, put any listener-wide restrictions at the deployment
   gateway. This includes `POST /v1/systemone/rules`, which has no model.
   Replace `listeners[].api_keys` and `listeners[].api_key_files`. For example,
   move a secret from a key file to the Router environment as `FAST_CURRENT`
   and add that name to the protected entrypoint's `api_key_envs`. Validation
   rejects both old fields even when empty. `vllm-sr config migrate` removes
   empty lists and stops for manual migration if credentials are present.
2. Declare every protected name. Enable `entrypoints_only` on public deployments
   to exclude direct models and implicit aliases. Keep ExtProc fail-closed.
   Clients must send a Bearer token. The Azure `api-key` header cannot unlock
   a protected alias. The Router removes the client token before forwarding.
   Configure upstream keys separately in provider auth. A `credential: caller`
   backend uses the same header for provider login and cannot share a Router
   configuration with protected entrypoints.
3. Supply keys through the process environment or Kubernetes Secret references.
   To rotate without interrupting clients, deploy both names, switch clients,
   then remove the old name and apply the configuration again. Restart pods
   when changing their environment. Verify that only the new key works.
4. Stored Responses follow their creation alias's current policy. Continue
   only through that same alias. Removing the alias denies access until the
   object expires or the alias returns. Reusing an alias or making it public
   also changes access to retained objects. Records without an origin are
   accessible only while all entrypoints are public.
5. Before rolling back, restore gateway protection and isolate retained
   history. Older binaries do not enforce these policies and may discard
   origin data when rewriting records.

## Rename the default entrypoint

To rename the default entrypoint, give the entrypoint marked `default: true`
your desired `model_names`. This replaces the built-in `vllm-sr/auto` name, so
include that name explicitly if existing clients still need it. Bare `auto` and
looper names have no implicit behavior.

For example, to publish both the namespaced default and an older client's
`auto` name:

```yaml
entrypoints:
  - model_names: [vllm-sr/auto, auto]
    recipe: default
    default: true
```

## Naming and validation rules

Set `review_model` on an entrypoint to a model name from another entrypoint in
the same API namespace. `vllm-sr connect codex` uses it for **Approve for me**
reviews and hides the review entrypoint in the Codex model picker. Without it,
Codex reviews with the session model. `memory_model` works the same way for
Codex's background memory extraction and consolidation, such as on a small
local model. Each target must exist, cannot be any of the entrypoint’s own
model names, and cannot have a `review_model` or `memory_model` itself. See the
complete [Codex review configuration](../../installation/agent-harness-features#approve-for-me-reviews)
and [Codex memories configuration](../../installation/agent-harness-features#codex-memories).

Configuration loading rejects an entrypoint when:

- `model_names` is empty or `recipe` names no configured recipe;
- several recipes are declared and not exactly one chat entrypoint is marked
  `default: true`;
- the same virtual name is claimed by more than one entrypoint; or
- a virtual name collides with a provider model, LoRA, or another effective
  entrypoint, including the built-in default name.

Choose names that describe a durable client contract, not the current backend.
Do not put tenant data or secrets in a name: entrypoints appear in model
discovery, response metadata, metrics, and operational records.

An entrypoint is a policy selector, not a security boundary. Recipes share the
Router process and configured infrastructure; use network, compute, and storage
isolation when tenants require stronger separation.

Start with [Models, Entrypoints, and Serving](models-entrypoints-serving) for
the end-to-end CLI workflow, or continue to [Recipes](recipes) for the policy
owned by an entrypoint.
