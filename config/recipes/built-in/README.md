# Built-in Virtual Model Catalog

## Overview

The built-in catalog contains virtual models distributed with `vllm-sr`. A
virtual model is a request-facing model ID backed by a routing recipe and a set
of physical provider models. It lets clients choose a stable behavior without
knowing which backend will handle each request.

Catalog models configure routing; they do not download or start inference
engines. Start or bind the required provider services before serving a model.

## Available model families

The latest catalog is composed from the routing recipes in [`recipes/`](../../../recipes/README.md) when
the CLI is packaged: one virtual model per recipe, such as `vllm-sr/software-engineering`. The released
snapshots stay here under `v0.4/` and `v0.5/`.

## Build a Mixture-of-Model

Run `vllm-sr serve` and open **Routing → Recipes** in Dashboard. On the
**Recipes** tab, choose **Create model** on a built-in Recipe, enter the public
names that clients will send through the OpenAI-compatible API, and
assign connected Models to its backend decisions. A decision that responds
without a backend, such as Vault's `guard`, needs none. Dashboard keeps
connection credentials on Models and routing policy in the Recipe.

## Customize a model

For a reviewed YAML workflow, copy a built-in bundle before changing provider
bindings, replicas, routing rules, or entrypoints:

```bash
vllm-sr config validate --config mom-custom.yaml
vllm-sr serve --config mom-custom.yaml
```

Recommended backends describe capabilities and pool shape, not mandatory
vendors. A modified fork is reported as custom so users can distinguish it
from the maintainer-reviewed catalog asset.

## Catalog versions

- `latest` is the catalog bundled with the installed distribution.
- `vX.Y` identifies an installed release snapshot for reproducible inspection,
  validation, and forking.
- A future family major, such as `mom-v2-blend`, uses a new public model ID and may
  coexist with MoM V1.

Compatibility is declared by catalog metadata rather than inferred from a
model name. Release snapshots remain immutable for reproducible deployments.

## Limitations

- Serving a catalog model does not prove that its provider backends can
  generate; verify those endpoints separately.
- Virtual model selection does not provide an implicit physical fallback.
- A Model Card describes each policy and its assignment requirements. Validate
  the actual capabilities and data-handling boundaries of your deployment.
- Dashboard builds user-owned Mixture-of-Models; production topology remains an
  operator responsibility.

## For contributors

Catalog source lives here under `config/recipes/built-in/`; installable package
resources are generated from it. See [Recipe authoring and
conformance](../CONFORMANCE.md) for the bundle contract.
