# Built-in Virtual Model Catalog

## Overview

The built-in catalog contains virtual models distributed with `vllm-sr`. A
virtual model is a request-facing model ID backed by a routing recipe and a set
of physical provider models. It lets clients choose a stable behavior without
knowing which backend will handle each request.

Catalog models configure routing; they do not download or start inference
engines. Start or bind the required provider services before serving a model.

## Available models

The latest catalog is composed from the routing recipes in
[`recipes/`](../../../recipes/README.md) when the CLI is packaged: one virtual
model per recipe, such as `vllm-sr/software-engineering`, each bundle under its
recipe's default recommendation style and CPU decision model.
`vllm-sr recipe builtin list` names them, and `vllm-sr recipe builtin export`
writes one bundle's five files.

## Set up a model

Start a recipe with `vllm-sr serve --recipe <id>`. The Dashboard then opens its
setup: connect a model for each of its levels, test them and activate. For
configuration as code, write the recipe's config with
`vllm-sr recipe export <id> --output config.yaml`, change the models it binds,
then validate and serve it:

```bash
vllm-sr config validate --config config.yaml
vllm-sr serve --config config.yaml
```

Recommended models describe capabilities and pool shape, not mandatory
vendors. A modified config is reported as custom so users can distinguish it
from the maintainer-reviewed catalog asset.

## Catalog versions

- `latest` is the catalog bundled with the installed distribution.
- `vX.Y` identifies a release snapshot, frozen here at release time with
  `make built-in-model-snapshot`, for reproducible inspection, validation and
  forking.

Compatibility is declared by catalog metadata rather than inferred from a
model name. Release snapshots remain immutable for reproducible deployments.

## Limitations

- Serving a catalog model does not prove that its provider backends can
  generate; verify those endpoints separately.
- Virtual model selection does not provide an implicit physical fallback.
- A recipe's Model Card describes its policy and its levels. Validate the
  actual capabilities and data-handling boundaries of your deployment.

## For contributors

The routing recipes, their styles and their decision models live in
[`recipes/`](../../../recipes/README.md); see its
[contributing guide](../../../recipes/CONTRIBUTING.md). This directory holds
only release snapshots.
