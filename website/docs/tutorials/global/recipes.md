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
| Cache, replay, learning, session, and metric namespaces | Model files and service connections |

Shared infrastructure does not make policy global. For example, a shared PII
model can serve several recipes while each recipe defines its own PII signal,
threshold, and decision behavior.

## Cap a session's tokens

`session_token_budget` limits the prompt plus completion tokens one session may
use in the recipe. Without it a session has no limit. It counts tokens, so it
also limits models that have no price, which a
[spend budget](./api-and-observability.md#spend-budgets) cannot.

```yaml
recipes:
  - name: default
    session_token_budget:
      limit: 5000000
      on_exhausted: refuse
```

- **Before a turn's first model call**, the Router holds the prompt tokens it
  counts and the output the turn may write: the request's own limit, else the
  model's `max_output_tokens`, else `budgets.output_reserve_tokens`. Turns of a
  session that run at once each keep their hold, so together their holds never
  pass the limit.
- **After the answer**, the usage the provider reports replaces the hold. An
  answer that ends without usage, such as a stream its client cut short, is
  charged what it held. A turn no provider answered is charged nothing.
- **A turn that does not fit** is refused with `429` and the code
  `session_budget_exceeded`. `refuse` is the default and only `on_exhausted`
  action.

What a limit covers:

- A session is one the client names (`x-vsr-session-id` or a
  `session_id_headers` header), the one a supported harness sends, or a stored
  Responses chain, from its first turn. A request without one is not limited.
- Every turn sends the conversation again, and its cached prompt tokens count
  too, so set the limit to many times the context window. An answer from the
  response cache counts as well, but is never refused.
- A subagent routes in a session of its own and has the whole limit to itself.
  `global.services.budgets.run` caps an agent run with its subagents.
- A turn whose decision calls several models holds the tokens of its largest call
  and is charged for all of them.
- A turn that uses more than it held can also end past the limit; the next one
  is refused.
- Each Router keeps its own holds, so with several replicas send a session's
  requests to one of them. A session unused for a day starts from zero.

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
