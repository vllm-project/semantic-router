---
title: Recipes
description: Define isolated routing policies that share provider models and platform services within one Semantic Router deployment.
---

# Recipes

## Overview

To start from a use case, [browse the routing recipes](https://recipes.vllm-sr.ai)
for their models, recommendation styles and supported harnesses.
`vllm-sr serve --recipe <id>` starts one and the Dashboard sets up its models;
`vllm-sr recipe export <id>` writes its configuration.

A recipe is a complete routing-policy boundary. It owns the evidence and
control flow used for one objective: signals, projections, decisions, routing
strategy, selection or looper algorithms, and route-local plugins.

## What Problem Does It Solve?

Recipes separate policy and runtime state for each objective while sharing
model endpoints and services. They control routing and bounded model workflows;
the [agent harness](../../installation/agent-harness) owns the outer loop, tools,
and task state.

## When to Use

Add recipes when consumers need different latency, quality, cost, privacy, or
safety policies. They are also useful for staging a new policy beside the
current one before moving clients to its entrypoint.

Keep one recipe when a single policy serves all traffic: a document with one
recipe needs no entrypoints, and the recipe serves `vllm-sr/auto`.

## Configuration

Provider models and the facts about them stay in `providers`, shared by every
recipe. With several recipes, `entrypoints` maps their public names and marks
exactly one default; here the empty `default` recipe keeps `vllm-sr/auto` on
the default model:

```yaml
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
  - model_names: [vllm-sr/privacy-v1]
    recipe: privacy
recipes:
  - name: default
  - name: privacy
    description: Keep prompts containing sensitive identifiers on the local model.
    strategy: priority
    signals:
      pii:
        - name: sensitive-input
          predicate: {gte: 0.5}
    decisions:
      - name: local-sensitive-route
        description: Keep detected PII on the local backend.
        priority: 200
        rules:
          operator: AND
          conditions:
            - type: pii
              name: sensitive-input
        modelRefs:
          - model: local-model
      - name: general-route
        description: Handle remaining requests with the general backend.
        priority: 100
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: general-model
providers:
  models:
    - name: local-model
    - name: general-model
```

Names resolve inside the owning recipe. Two recipes may both define a signal or
decision called `sensitive-input`; neither can reference the other recipe's
definition.

## What is isolated and what is shared

| Recipe-local | Shared by the deployment |
| --- | --- |
| Signals and their thresholds | Provider models and backend endpoints |
| Projections and dependency graph | Model facts on `providers.models` |
| Decisions, priorities, and routing strategy | The Router's decision and embedding models |
| Selection and looper policy | API, identity, observability, and transport settings |
| Route-local plugins | External stores and integration services |
| Cache, replay, learning, session, and metric namespaces; versions of one recipe can [share their sessions](#keep-sessions-across-versions) | Model files and service connections |

Shared infrastructure does not make policy global. For example, a shared PII
model can serve several recipes while each recipe defines its own PII signal,
threshold, and decision behavior.

## Keep sessions across versions {#keep-sessions-across-versions}

[Router Learning protection](../learning/protection) keeps an agent's session
on its model, and holds that state under the recipe's name. When a new version of
a recipe has a name of its own, such as `coding-v8` after `coding-v7`, a session
that moves to it starts over: its tool loop is decided again in the middle, and
may change its model. Give the versions one `session_namespace`, and the session
goes on where it was:

```yaml
recipes:
  - name: coding-v8
    session_namespace: coding
```

- **What the versions share:** the decision and model a session is held on, its
  failover and handoff notes, and the models that served it last. A decision
  goes on under its name: a loop held on `implement` stays on the next version's
  `implement`, and on its model while that decision lists it. When it does not,
  [the loop goes on with another one](../learning/protection#guards).
- **What stays apart:** Replay, metrics, the response cache and what the Router
  learns about models go by the recipe's own name, so versions can be compared.
- **Unset**, a recipe keeps its sessions under its own name, and another recipe
  can give that name: `session_namespace: coding-v7` on `coding-v8` goes on with
  the sessions of a `coding-v7` that has no namespace.
- **Only for versions of one recipe.** Unrelated recipes can share a namespace,
  but a conversation that a client moves from one to the other then counts as
  going on. It is held on the decision the other one made when both have a
  decision of that name, and protection favors the model it had.

## Update recipes safely

The management API can validate and change one recipe without replacing the
rest of the document:

| Method and path | Purpose |
| --- | --- |
| `GET /api/v1/config/recipes` | List recipes and their entrypoints; retain the response `ETag`. |
| `POST /api/v1/config/recipes/validate` | Validate a proposed recipe without writing or reloading. |
| `PUT /api/v1/config/recipes/{name}` | Create or replace a recipe and its entrypoints. |
| `DELETE /api/v1/config/recipes/{name}` | Delete an unreferenced recipe other than the default. |

Mutations require the current `ETag` in `If-Match`. A missing precondition
returns `428`; a stale value returns `412`. An accepted mutation validates the
complete configuration, writes it atomically with a backup, triggers Router
runtime activation, and returns a new `ETag`. Activation may continue after a
`202` response; poll `/api/v1/config/hash` before treating the new policy as active.

The default recipe cannot be deleted. Before deleting another recipe, remove
or move every entrypoint that refers to it. See the
[management API reference](../../api/apiserver) for endpoint details.

## Limits and security boundaries

- A recipe cannot declare provider models; all recipes share
  `providers.models` and the facts on them.
- Signal, projection, and decision references must resolve within the same
  recipe.
- If no decision matches, routing falls back to the deployment's configured
  default provider model, not to another recipe.
- Recipe isolation does not isolate the Router process, network, provider
  credentials, or backing services. Use separate deployments when those must
  be tenant boundaries.
- Route plugins and shared services may persist prompts, responses, and routing
  metadata. Apply retention, access, and encryption policies to every enabled
  store.

Browse the
[routing recipes and their Model Cards](https://github.com/vllm-project/semantic-router/tree/main/recipes/routing).
For the catalog, CLI, backend binding, and serving workflow, start with
[Models, Entrypoints, and Serving](models-entrypoints-serving).
