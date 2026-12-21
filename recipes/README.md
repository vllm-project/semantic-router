# vLLM Semantic Router recipes

Validated ways to run vLLM Semantic Router, as data. [recipes.vllm-sr.ai](https://recipes.vllm-sr.ai) renders this
tree, the CLI and the Dashboard read it, and CI validates every file in it.

There are two modes:

- **Router mode** routes LLM traffic. Pick a routing recipe, a recommendation style for its models, a decision model
  and where it runs. `vllm-sr serve --recipe <link>` starts the Router with that choice and no credentials; the
  Dashboard's setup binds a model to each of the recipe's levels (keeping or replacing the style's recommendations),
  tests them and activates. Then connect an agent harness or a chat client.
- **Engine mode** serves a decision model on its own: `vllm-sr serve <model> -e --platform cpu|rocm|cuda`, and
  `POST /v1/systemone` with a judgment set's request.

## What's here

| Path | What it holds |
| --- | --- |
| `routing/<id>/` | A routing recipe: `recipe.yaml` (the policy, its models abstracted to levels), `recipe.dsl` (generated), `probes.yaml`, `README.md` (the model card) and `CHANGELOG.md` |
| `packs/<id>.yaml` | A recommendation style: the models it suggests for each level and pool, and how each is reached |
| `decision-models/<provider>/<model>.yaml` | A System One decision model, under the org that publishes it: an Engine-mode recipe, and the decision model a routing recipe can use |
| `judgments/<id>/judgment.yaml` | A judgment set: a System One request for Engine mode, the models that can answer it, and a recorded answer |
| `harnesses/<id>.yaml` | How an agent harness connects to the Router |
| `taxonomy.yaml` | The one vocabulary: levels, efforts, scenarios, deployments, decision-model families, platforms, hardware, harness ids |
| `tools/` | `compose.py` (a recipe and a style into a Router config), `build.py` (what the tree generates) and `check.py` (CI's checks) |

[SCHEMA.md](SCHEMA.md) defines every file; [CONTRIBUTING.md](CONTRIBUTING.md) says how to add or change one.

## Routing recipes

| Recipe | For |
| --- | --- |
| [Software Engineering](routing/software-engineering/README.md) | Coding agents and developer chat |
| [Hardware Engineering](routing/hardware-engineering/README.md) | Chip design and verification |
| [IT](routing/information-technology/README.md) | Infrastructure and the service desk |
| [Research](routing/research/README.md) | Papers, experiments and ML engineering |
| [Solutions & Field](routing/solutions/README.md) | Solution architects and field engineers |
| [Sales & Marketing](routing/sales-marketing/README.md) | Proposals, campaigns, copy and customer email |
| [Operations](routing/operations/README.md) | Manufacturing and supply chain |
| [Business](routing/business/README.md) | Finance, legal, HR and administration |
| [Private Assistant](routing/private-assistant/README.md) | Personal AI and on-prem teams: private work stays on local models |

Every recipe serves every harness the Router recognizes with one configuration, and supports all three styles:
[Open Weights](packs/open-weights.yaml) (open models served by vLLM, every recipe's default),
[Closed Models](packs/closed-models.yaml) (Anthropic, OpenAI and Google through their own APIs) and
[Hybrid AI](packs/hybrid-ai.yaml) (local models for everyday work, the cloud for hard work).

## Engine mode

The decision models are filed by provider, the org that publishes them. vLLM Semantic Router's own
(`decision-models/vllm-sr/`) are the current generation, the Decision 3.x and Vela 3.x families; other providers' open
decision models go beside them. Each file says which platforms are verified; its numbers (revision, parameters,
memory, question types, modalities) are read from the runtime's catalogs at build time.

The judgment sets: [agent turn reading](judgments/agent-turn-reading/judgment.yaml),
[guardrails](judgments/guardrails/judgment.yaml), [image and video moderation](judgments/image-video-moderation/judgment.yaml),
[answer scoring](judgments/scoring/judgment.yaml) and [request intent](judgments/request-intent/judgment.yaml).

## Use it from a checkout

```bash
# A Router config for a recipe, with its default style and decision model
python3 recipes/tools/compose.py software-engineering > config.yaml

# Another style, with the decision model on an AMD GPU
python3 recipes/tools/compose.py business --style open-weights --platform amd > config.yaml

# Validate it
vllm-sr config validate config.yaml
```

`compose.py` needs only PyYAML. A composed config names each provider's key by environment variable and never holds
one.

## Check it

```bash
python3 recipes/tools/check.py              # schemas, cross-references, probes reach every decision, no leaks
python3 recipes/tools/build.py dsl --check  # every recipe.dsl is current (needs bin/sr-dsl: make build-sr-dsl)
python3 recipes/tools/build.py bundles      # five-file bundles for recipe conformance's live probes
```
