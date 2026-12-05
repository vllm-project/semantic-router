---
title: Models, Entrypoints, and Serving
description: Connect inference backends and expose programmable model entrypoints for agent harnesses.
---

# Models, Entrypoints, and Serving

## Overview

Connect models, choose a recipe, and publish an entrypoint. Use the Dashboard
for interactive setup or YAML for version-controlled deployments.

## What Problem Does It Solve?

Keep the harness's model name stable while changing providers, endpoints, or
routing policy behind it.

The topology has four user-facing objects:

| Object | What it represents |
| --- | --- |
| Model | One logical model connected to one or more inference endpoints. |
| Recipe | Reusable signals, projections, decisions, algorithms, and plugins. |
| Mixture-of-Model | A Recipe whose decisions have been assigned connected Models. |
| Entrypoint | One or more public model names that resolve to that Mixture-of-Model. |

```text
client model -> entrypoint -> recipe decision -> selected model -> inference endpoint
```

The public model name is the client contract. It does not identify a checkpoint
and is never forwarded as the selected backend model ID.

## When to Use

Use this workflow whenever one public model should route across several
connected Models, or when the routing policy must change without updating every
client. A direct Model remains the simpler choice for single-backend testing.

## Build a model path

### 1. Connect Models

Start the stack and open the Dashboard:

```bash
vllm-sr serve
vllm-sr dashboard
```

Open **Models → Backend models**, choose **Connect model**, pick a provider,
and enter the endpoint credentials.
The Dashboard saves the API key to an owner-only file beside the configuration
and writes only its path, `auth.api_key_file`, into `config.yaml`
([Keys saved from the Dashboard or the management API](../../installation/security-hardening.md#keys-saved-from-the-dashboard-or-the-management-api)).
For compatible providers the Dashboard discovers available model IDs, so you
can import several in one step. Use **Advanced settings** only when you need to
override metadata, pricing, connection behavior, or select a built-in reasoning
family. Use **Add manually** for a custom inline reasoning contract. Verify each
connection before assigning it to a Recipe. See
[Configure models](../../installation/model-configuration.md) for the YAML and
Dashboard paths and
[Model configuration patterns](../../installation/model-configuration-patterns.md)
for the supported combinations.

### 2. Choose a Recipe

Open **Routing → Recipes** and select the **Recipes** tab. A Recipe describes
the routing logic without embedding provider URLs or credentials. Review its
decisions and probes, or create a custom Recipe from the Signals, Projections,
and Decisions you already maintain. The tab also lists the maintained built-in
Recipes installed with vLLM-SR; choose **Create model** on one to publish it.

### 3. Publish a Mixture-of-Model

On the **Public models** tab, choose **New public model**, choose the Recipe, and assign eligible
connected Models to each decision. A decision can use one Model or an ordered
set when the algorithm supports multiple candidates. Add concise public aliases
and publish only after the topology and probes are complete.

### 4. Test in Playground

Select the new public model in **Playground** and send a representative request.
The response metadata shows the decision, algorithm, selected Model, latency,
TTFT, and TPOT without interrupting the conversation. Use
**Observe → Requests** for a deeper routing trace and cost comparison.

### 5. Call the OpenAI-compatible API

List the public model names exposed by the running stack:

```bash
curl -sS http://localhost:8899/v1/models
```

Then use an entrypoint through the standard `model` field:

```bash
curl http://localhost:8899/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "vllm-sr/mom-v1-flash",
    "messages": [
      {"role": "user", "content": "Summarize the release notes."}
    ]
  }'
```

The Router resolves the entrypoint, evaluates only its Recipe, selects an
eligible Model, and rewrites the upstream request to the provider-facing model
ID.

## Configuration

The Dashboard writes the same model, Recipe, and Entrypoint contract that the
Router reads from YAML. Use the Dashboard for interactive authoring and checked
in YAML for reviewed deployments; avoid splitting ownership between them.

## Operate the stack

```bash
vllm-sr status
vllm-sr logs router
vllm-sr logs envoy -f
vllm-sr dashboard
vllm-sr stop
```

`vllm-sr serve --config my-models.yaml` remains the explicit path for a
reviewed user-owned configuration. Kubernetes deployments use the same config
through Helm or the Operator:

```bash
vllm-sr serve --target k8s --config my-models.yaml --namespace semantic-router
```

Keep provider credentials in environment bindings or Kubernetes Secrets, not
in Recipe assets, ConfigMaps, shell history, or committed Helm values.

## Move a custom Recipe

Package a reviewed Recipe directory for transport:

```bash
vllm-sr recipe pack path/to/custom-recipe
```

The archive contains routing policy, not physical model credentials or runtime
dependencies. On the target host, authorize every required environment variable
by name and serve the complete configuration:

```bash
export PROVIDER_API_KEY=...
vllm-sr serve --config path/to/recipe/config.yaml \
  --recipe-env PROVIDER_API_KEY
```

For an older configuration, migrate it explicitly before serving:

```bash
vllm-sr config migrate --config old-config.yaml
```

## Next

- [Connect an agent harness](../../installation/agent-harness.md) for inference
  connection settings, budgets, tools, and session continuity.
- [Configure Models](../../installation/model-configuration.md) for model identity,
  Provider bindings, custom models, and reasoning.
- [Virtual Models](./entrypoints-and-recipes.md) for request resolution and isolation.
- [Entrypoints](./entrypoints.md) for naming and validation rules.
- [Recipes](./recipes.md) for lifecycle behavior and limitations.
- [Mixture of Models](../../overview/mom-model-family.md) for the MoM architecture.
- [Configuration Workflows](../../installation/configuration-workflows.md) for YAML, Dashboard, Helm, Operator, and DSL ownership.
