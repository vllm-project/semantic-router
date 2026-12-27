---
title: "Release note: the built-in models are the routing recipes"
description: The routing recipes in recipes/ replace the MoM V1 models and the standalone recipes under config/recipes/.
---

# Release note: the built-in models are the routing recipes

This release replaces the MoM V1 models and the standalone recipes under
`config/recipes/` with the routing recipes in
[`recipes/`](https://github.com/vllm-project/semantic-router/tree/main/recipes):
nine agent-native recipes, one per scenario, each with its models as levels
(free, fast, general, strong, max) that a recommendation style fills.
[recipes.vllm-sr.ai](https://recipes.vllm-sr.ai) lists them with their models,
styles and supported harnesses.

## What changes

- **The built-in models.** `vllm-sr/software-engineering`, `vllm-sr/research`,
  `vllm-sr/business`, `vllm-sr/hardware-engineering`,
  `vllm-sr/information-technology`, `vllm-sr/operations`,
  `vllm-sr/sales-marketing`, `vllm-sr/solutions` and
  `vllm-sr/private-assistant` replace `vllm-sr/mom-v1-blend`, `-lite`,
  `-flash`, `-ultra` and `-vault`. The catalog's default is
  `vllm-sr/software-engineering`.
- **Starting a recipe.** `vllm-sr serve --recipe <id>` starts one and the
  Dashboard's recipe setup binds its levels to your models.
  `vllm-sr recipe export <id>` writes its configuration for configuration as
  code. `vllm-sr recipe builtin list` and `export` serve the nine bundles.
- **Retired.** `vllm-sr recipe builtin init` and the Dashboard's
  Create-model flow for a built-in recipe, both of which bound a bundle's
  decisions one by one. The standalone recipes and the v0.4 and v0.5 catalog
  snapshots are removed; they stay readable at the
  [v0.5.0 tag](https://github.com/vllm-project/semantic-router/tree/v0.5.0/config/recipes).

A config or request that names a MoM V1 model, and every retired command, is
refused with the replacement. See
[Upgrade and rollback](../installation/upgrade-rollback#built-in-recipes) for
the migration and the recipe for each kind of work.
