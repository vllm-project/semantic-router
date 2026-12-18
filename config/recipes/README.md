# Maintained Routing Recipes

## Overview

This directory contains complete routing examples for common deployment goals.
Each recipe is documented as a Model Card: it explains the intended use,
request-facing behavior, backend requirements, safety properties, evaluation
scope, and limitations.

A recipe selects among configured provider models. It does not install or
start those inference backends.

## Model Cards

| Recipe | Best for |
| --- | --- |
| [Accuracy](accuracy/README.md) | Direct answers by default, with bounded workflow or fusion when accuracy benefits from orchestration. |
| [Agent](agent/README.md) | Coding, research, specialist, privacy, and security work across local and frontier lanes. |
| [AMD AI PC](amd-ai-pc/README.md) | CPU-only local-first text routing on an AMD AI PC, with explicit opt-in for an external model. |
| [Balanced](balance/README.md) | General-purpose quality, latency, cost, and answer-recovery trade-offs, routed on four named decision-model questions. |
| [Feedback Recovery](feedback/README.md) | Corrections, repeated dissatisfaction, failed code, and verification requests. |
| [Knowledge](knowledge/README.md) | Evidence-based escalation from a small local model to a stronger model. |
| [Multi-Objective](multi-objective/README.md) | Five request-facing balance, speed, cost, accuracy, and privacy profiles over one shared pool. |
| [Vela AMD](vela-amd/README.md) | Explicit AMD execution of the Vela decision model and Vela 1.0 Embedding, with semantic routing and document retrieval. |
| [Privacy-First](privacy/README.md) | Local containment for sensitive and suspicious requests. |
| [Standalone Greeting](standalone-greetings/README.md) | Opt-in deterministic routing of initial greeting-only requests to a lightweight model. |

The [built-in virtual model catalog](built-in/README.md) is a separate
distribution surface. Its [MoM V1 Model
Card](built-in/latest/mom-v1/README.md) describes the virtual models bundled
with `vllm-sr`. MoM V1 Balance is the Decision Balance policy: one
decision-model call per request selects one of its ten lanes and the reasoning
effort of the models you assign to it.

## Use a recipe

Read the Model Card first, start the required provider backends, then validate
and serve the recipe's config:

```bash
vllm-sr config validate --config config/recipes/<name>/config.yaml
vllm-sr serve --config config/recipes/<name>/config.yaml
```

Single-profile recipes use their configured automatic entrypoint, such as
`vllm-sr/auto` or the Vela AMD recipe's `vela-auto`.
Multi-profile recipes expose named virtual model IDs through top-level
`entrypoints`.

## Use a built-in Recipe

Start `vllm-sr serve`, connect your Models, then open **Routing → Recipes** in
Dashboard. On the **Recipes** tab, choose **Create model** on a built-in Recipe,
enter its public model name and optional aliases,
and assign connected Models to each decision that calls one. Creating the model
adds the Recipe and its entrypoint to the active configuration. The Recipe
contains routing policy; it does not start physical model engines or embed
their credentials.

Without Dashboard, `vllm-sr recipe builtin init` writes the same composition to
a new config file. For a reviewed YAML deployment, copy the built-in source into
a user-owned configuration, validate it, and serve that complete file with
`vllm-sr serve --config mom-custom.yaml`.

See the [built-in catalog guide](built-in/README.md) for the packaged inventory
and contributor contract.

## Custom recipes and Dashboard

Keep credentials out of recipe files. Reference environment variables from the
config and authorize each required name when serving:

```bash
export PROVIDER_API_KEY=...
vllm-sr serve --config path/to/recipe/config.yaml \
  --recipe-env PROVIDER_API_KEY
```

`vllm-sr recipe pack` is available for teams that need to transport a custom
recipe as an archive. Treat the archive as public source: the packer rejects
literal credentials and unsafe package shapes, but it does not turn the recipe
into a built-in model or provision its runtime dependencies.

When a managed recipe is mounted, Dashboard shows its Model Card and probe
catalog. **Run** sends a probe to Playground, **Edit** prepares an editable
request, and **Validate** evaluates routing without generating a model answer.
See [Configuration Workflows](../../website/docs/installation/configuration-workflows.md)
for the Dashboard and probe workflow, and [Entrypoints and Recipes](../../website/docs/tutorials/global/entrypoints-and-recipes.md)
for how virtual model names resolve to recipe-scoped routing policies.

## For contributors

Every maintained recipe contains:

- `metadata.yaml` for identity and licensing;
- `config.yaml` for runtime configuration;
- `recipe.dsl` for the reviewable routing projection;
- `probes.yaml` for backend-independent routing scenarios; and
- `README.md` for the Model Card.

The conformance tools discover recipe directories automatically and generate
current coverage results. Do not copy probe inventories, pass counts, or CI
receipts into Model Cards.

Start with [Recipe authoring and conformance](CONFORMANCE.md):

```bash
make recipe-conformance-static
```

Syntax-only DSL examples such as `bounded-candidate-iteration.dsl` are not
deployable recipes and do not belong in the Model Card index.
