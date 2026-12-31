# Recipe schemas

Every file in `recipes/` is YAML with a `schema` field naming its layer and version. The JSON Schemas are generated
from `taxonomy.yaml` and the layer definitions in `tools/build.py` (`python3 recipes/tools/build.py schema --out DIR`),
so an id outside the taxonomy fails validation. Files are written without YAML anchors.

Ids are lowercase words joined by hyphens (`software-engineering`); dates are `YYYY-MM-DD`; versions are semver.

## Taxonomy: `taxonomy.yaml`

The one vocabulary every other file draws from.

| Key | What it defines |
| --- | --- |
| `levels` | The levels a routing recipe climbs, cheapest first: `free`, `fast`, `general`, `strong`, `max` |
| `efforts` | Reasoning efforts, lowest first: `none` to `max` |
| `categories` | The groups routing recipes are listed under |
| `scenarios` | What each routing recipe is for, one per recipe |
| `deployments` | Where a style's models run: `cloud`, `self-hosted`, `hybrid` |
| `decision_model_families` | Decision-model families, each with its title and the provider that publishes it: `decision-3`, `vela-3`, `mobius` |
| `new_models` | The decision models shown as new, by slug, in this order: pinned on the Engine page, first in every list, and marked; with an empty list the section and the marks are gone |
| `precisions` | The formats a decision model comes in: `fp32`, `bf16`, `fp8`, `int4` |
| `platforms` | Where a decision model runs, with the `vllm-sr serve --platform` value and the Router's device: `cpu`, `amd` (`rocm`), `nvidia` (`cuda`) |
| `hardware` | Hardware ids, `cpu` and the GPUs from [vLLM recipes](https://github.com/vllm-project/recipes)' taxonomy, each with its platform |
| `router_harnesses` | The harness ids the Router's agent signal recognizes |
| `support_layers`, `support_checks`, `support_statuses` | The harness support contract: its twelve checks in four layers |
| `protocols` | `chat` (OpenAI Chat Completions), `responses` (OpenAI Responses), `messages` (Anthropic Messages) |
| `verification` | A platform's verification state |

## Routing recipe: `routing/<id>/`

A directory per recipe, named by its id:

| File | Content |
| --- | --- |
| `recipe.yaml` | The policy, with its models abstracted to levels |
| `recipe.dsl` | Generated: the recipe composed with its default style and decision model, in the Router's DSL (`build.py dsl`) |
| `probes.yaml` | Routing probes, recipe probe schema v1 |
| `README.md` | The model card: a title ending in "Model Card", then Overview, Model details, Intended use, Routing behavior, Requirements, Data handling and safety, Quick start, Evaluation, Limitations, References |
| `CHANGELOG.md` | `## <version> - <date>` sections, newest first, each a list of changes |

### `recipe.yaml`

```yaml
schema: vllm-sr/routing-recipe/v1
id: software-engineering
title: Software Engineering
previous_ids: [old-id]                   # optional: the ids it had before a rename, which still resolve to it
summary: One line for the recipe's card.
description: The recipe in two or three sentences; also the recipe's description in the Router config.
category: engineering                    # taxonomy.categories
scenario: software-engineering           # taxonomy.scenarios
tags: [agent-native, coding]
version: 1.0.0
date_added: "2026-12-20"
date_updated: "2026-12-20"               # equal to the newest CHANGELOG section's date
license: Apache-2.0
authors: [{name: vLLM Semantic Router Maintainers}]
entrypoint: vllm-sr/software-engineering # the model name clients send; vllm-sr/auto is served too
levels: [free, fast, general, strong, max]
packs:
  default: open-weights                  # the recommendation style the recipe opens with
  supported: [open-weights, closed-models, hybrid-ai]
decision_model:
  default: {cpu: vllm-sr/vela3.1-fast, gpu: vllm-sr/d3-flash}   # gpu covers amd and nvidia
ladder:                                  # the recipe's steps, cheapest first
  - {model: free}
  - {model: fast, failover: [fast.1]}
  - {model: general, effort: high, failover: [general.1]}
failover: {...}                          # the Router's fallback policy for a decision with several models
bindings:                                # where each decision takes its models
  titles: {pool: free-tier}
  plan: {start: strong, effort: high}
  escalate: {ladder: true}
router: {...}                            # merged into the config's global.router: learning, routing input
recipe:                                  # a vLLM-SR recipe in the canonical config, without modelRefs
  name: software-engineering             # equal to id
  signals: {...}
  decisions: [...]
```

A renamed recipe keeps its old ids in `previous_ids`. `vllm-sr serve --recipe`, `vllm-sr recipe export` and the
site's `/r/<old id>` links resolve one to the recipe, with a notice; an old id is never another recipe's id. A renamed
style does the same, for a link's `style=<old id>`.

`decision_model.default` names the decision model `serve --recipe` and the Dashboard start with: `cpu` on a CPU, `gpu`
on AMD or NVIDIA. Any decision model that answers the question types the recipe's signals ask, with a `serving` entry
for the platform, can take its place. The probes check the
recipe with the defaults; they don't rank decision models.

A **slot** names a level's model in the style: `strong` is the level's first model, `strong.1` its second, and a slot
past the end takes the level's last model. A **step** is a slot at an effort, with failover slots tried after it.

A **binding** says where a decision takes its models:

- `{start: <level>, effort: <effort>}`: the step a task starts at, the level's step at that effort, else the level's
  first step; a level without steps starts on the nearest level below that has one, else above. `failover: [<slot>]`
  adds failover slots after the step's own, for a step that names one model.
- `{ladder: true}`: the whole ladder, each step on its own rung, for decisions that move a session (up, down, keep,
  next model).
- `{pool: <name>}`: the style's named pool, such as `free-tier` or `vision`.

Every decision in `recipe.decisions` has a binding that gives it models under every supported style, and some probe
group in `probes.yaml` expects it.

### `probes.yaml`

Recipe probe schema v1 (`config/schemas/recipe-probes-v1.schema.json`), the one recipe conformance runs. A routing
recipe's probes:

- name their reader, `reader: {decision_model: vllm-sr/d3-mini, platform: cpu}`, the decision model and platform their
  expectations are written against; `build.py bundles` composes the recipe with it and leaves it out of the bundle, and
  CI's live run needs every probe to pass with it;
- leave `routing_assets` out; `build.py bundles` points it at the composed bundle;
- set `expected_recipe` to the recipe's id, `expected_decision` and `expected_algorithm` on each group, and assert the
  signals each decision reads (`expected_signals`, and `forbidden_signals` for its exclusions);
- may give a variant `agent: {harness, role, type, request_class}`, the agent facts a harness's headers carry; Preview
  reads them from `preview_context.agent`;
- declare images as `fixtures.images` and reference them as `{type: image_fixture, fixture: <name>}`.

Probes check decision selection through Preview, which is stateless; a move's effect on a session is covered by the
Router's own tests.

The probes check the recipe's rules, not a decision model. Another decision model, a recipe's default included, may
read some of them differently, and no page presents probe results as a decision model's grade.

## Recommendation style: `packs/<id>.yaml`

The models a style suggests for each level. A suggestion, not a requirement: the Dashboard's setup binds any model to
any level.

```yaml
schema: vllm-sr/model-pack/v1
id: closed-models
title: Closed Models
previous_ids: [frontier-api]             # optional: the ids it had before a rename, which still resolve to it
summary: One line.
description: A paragraph.
deployment: cloud                        # taxonomy.deployments
notes: ["<model>: why it stands in for another"]
providers:                               # the Router's provider ids; a key only as a reference
  anthropic: {api_key_env: ANTHROPIC_API_KEY}
models:                                  # every model the style names, by vLLM-SR catalog id
  anthropic/claude-haiku-5.5: {provider: anthropic, protocol: messages}
  google/gemma-4-e4b-it: {provider: vllm, protocol: chat, hf_id: google/gemma-4-E4B-it, port: 8001, local: true}
levels:                                  # first choice first
  fast: [anthropic/claude-haiku-5.5, google/gemini-3.8-flash]
pools:
  free-tier: [...]
  vision: [...]
recipes:                                 # optional, per recipe: levels and pools that differ from the defaults
  operations: {levels: {strong: [...]}}
```

A self-hosted model carries its Hugging Face id (`hf_id`, which links to its vLLM recipe) and the `port` the
composed config reaches it on; `local: true` marks a model that runs on the user's own machine.

## Composition

`tools/compose.py` turns a recipe, a style, a decision model and a platform into a Router config:

1. The levels and pools are the style's, then the style's adjustments for the recipe.
2. Each decision's binding becomes its `modelRefs`: a step's slot and failovers, each model once. A model with a
   reasoning family in vLLM-SR's catalog gets `use_reasoning: true` and the step's effort, clamped to the efforts it
   takes (that effort, else the highest it takes below it, else its lowest); a ladder's models carry their rung.
3. A decision gets the `request_params` plugin with the smallest output limit of its models, the `prompt_cache`
   plugin when one of them speaks Messages, and the recipe's `failover` policy when it has several models.
4. `providers.models` has an entry per bound model: its catalog id, its `api_format`, no total timeout (an agent's
   calls stream for minutes; the idle timeout still ends a stalled one), and a backend: the provider with its key
   reference, or `host.docker.internal:<port>` for a self-hosted model.
5. The decision model is the config's one System One deployment (`provider: model_runtime`, its artifact, and the
   platform's device; with no platform the Router picks). Unless one is named, it's the recipe's default for the
   platform: `gpu` on amd or nvidia, else `cpu` (`Recipes.default_decision_model`).
6. One listener on port 8899; the entrypoint maps the recipe's model name and `vllm-sr/auto` to the recipe.

The same inputs always give the same bytes, so the site's files, the CLI's and CI's are identical. `setup()` gives the
Dashboard what it binds: each decision with its binding, steps, slots and recommended models.

## Decision model: `decision-models/<provider>/<model>.yaml`

An Engine-mode recipe, and a routing recipe's decision model, filed under its provider: the org that publishes it,
whose Hugging Face ids it holds (`vllm-sr` for `vllm-sr/d3-mini`). vLLM-SR's own models are one provider; another's
open decision models go in a directory of their own. Field names follow vLLM recipes'.

```yaml
provider:                                # the same block in every file of the provider's directory
  id: vllm-sr                            # the directory, and the org in model_id
  name: vLLM Semantic Router
  logo: website/static/img/vllm-sr-mark.svg   # a repository path
  homepage: https://vllm-sr.ai
meta:
  title: d3-mini
  slug: d3-mini                          # the file's name, unique across providers
  provider: vLLM Semantic Router         # provider.name, as vLLM recipes' meta has it
  tagline: One line.                     # optional: what a new model's card says, with
  size: 9B                               # its size as its name gives it
  description: A paragraph.
  date_added: "2026-10-10"
  date_updated: "2026-12-20"
  tasks: [decision]
  hardware: {cpu: verified, amd: verified, nvidia: unverified}
model:
  model_id: vllm-sr/d3-mini
  family: decision-3                     # taxonomy.decision_model_families, one of the provider's
  install:
    docker: {image: ghcr.io/vllm-project/semantic-router/vllm-sr}
    pip: {command: pip install vllm-sr}
serving:                                 # per platform: the Engine command's flags
  cpu: {args: [--platform, cpu]}
  amd: {args: [--platform, rocm], device: "rocm:0", replicas: true, validated_on: [mi325x]}
variants:                                # its formats: the default is model.model_id, each other one an id of its own
  default: {precision: bf16}
  fp8: {precision: fp8, model_id: vllm-sr/d3-mini-FP8}
records:                                 # the runs behind its claims and numbers, and what each ran on
  - {source: src/model-runtime/docs/records/decision3-parity.md, platforms: [cpu, amd], hardware: [cpu, mi325x]}
  - {source: src/model-runtime/docs/records/decision3-formats.md, platforms: [amd], hardware: [mi325x], variants: [fp8]}
```

A platform is `verified` only when the runtime has reference answers for that device class and every hardware it
claims (its `validated_on`, or every hardware of the platform when it lists none) is listed by a record of a run of the
model on that hardware. A record's `platforms` and `hardware` (taxonomy ids) say what it ran on, and its text names the
model and each hardware it lists; a record on hardware outside the taxonomy names only its platform. A claim that no
record backs stays unverified.

On a given hardware id a decision model is in one of three states:

- **Verified:** its platform is `verified`, and the hardware is in that platform's `validated_on` (any hardware of the
  platform when the platform lists none, as CPU does).
- **Not yet verified:** it has a `serving` entry for the platform and fits one GPU, but nothing verified it there.
- **Not supported:** it has no `serving` entry for the platform, or needs more device memory than one GPU of that
  hardware has (`vram_gb / gpu_count`, in GB, against the facts' `device_memory_gib`, in GiB).

A model has one file and one page, whatever formats it comes in: each is a variant, once, whose model id the runtime's
catalog has. A format is in one of the same three states, by its own memory; it is verified where the model is and the
runtime has reference answers for that format, on the hardware of the records that list it. A record's `variants` are
the formats it measured, each named in its text; a record without them measured the default.

An optional `tensor_parallel` Markdown string on a variant explains how several devices share one copy of that
format. The Engine page shows it at `#tensor-parallelism` when that format is selected. Give the prerequisites,
commands and expected result for each device, and distinguish a standalone worker from an offline example.
This guide leaves the managed Engine's `serving` commands, replica count, memory checks and verification badges unchanged.

The model's facts (revision, parameters, backbone, device memory, question types, modalities, span heads) aren't
written here: `build.py facts` reads them from the runtime's catalogs, the way the Supported models pages do, and adds
`docs_page`, the model's page under `/docs/`. Under `variants` it gives each format its own revision, memory, page and
tested hardware.

Engine mode serves it with `vllm-sr serve <model_id> -e <serving args>`, adding `-dp <n> --device-ids ...` for
replicas where `replicas` is true.

## Harness: `harnesses/<id>.yaml`

```yaml
schema: vllm-sr/harness/v1
id: codex                                # the vllm-sr connect target
router_id: codex                         # taxonomy.router_harnesses, or null when the Router doesn't recognize it
title: Codex CLI
name: Codex                              # optional: its name in a sentence, when the title is longer
vendor: OpenAI
homepage: https://github.com/openai/codex
protocol: responses                      # taxonomy.protocols
identity: How the harness names its session and subagents.
connect: {command: vllm-sr connect codex --check, undo: vllm-sr connect codex --undo}
docs: https://vllm-sr.ai/docs/installation/agent-harness
verified_with: [Codex CLI 0.166.0]
router:                                  # what it needs from the Router
  logins: {openai: {}}
  identity: {session: session-id, agent: thread-id}
  lossy: [...]                           # translation losses to accept, and why
  defaults: [...]                        # request defaults, such as an output limit toward some backends
  services: [...]                        # Router services it calls, such as response_api
```

A harness that `vllm-sr connect` can't configure has `manual` steps instead of `connect`. `vllm-sr connect`'s
configuration check reads `router`, and the composer writes configs that satisfy it for every harness.

`support` declares the harness support contract, every one of `taxonomy.yaml`'s `support_checks`:

```yaml
support:
  checks:
    connect:
      status: done                       # done, open or not-applicable
      evidence:
        test: src/vllm-sr/tests/test_connect_command.py::test_codex_profile_holds_the_provider_and_undo_restores_the_old_one
        docs: https://vllm-sr.ai/docs/installation/agent-harness#claude-code-and-codex-cli
        versions: [Codex CLI 0.166.0]
    subagents: {status: not-applicable, note: Pi runs no subagents.}
```

A `done` check names its test (a repository path, with `::` and the test's name), a docs anchor and the versions
tested; a `not-applicable` one says why. A harness is **Supported** when every check is done or not applicable, and
in **Preview** when `connect` and `identity` are done (`Recipes.support_level`); below Preview the site doesn't list
it. `build.py support-matrix` writes the docs' support table from these files.

## What the tools generate

Nothing generated is committed but `recipe.dsl` and the docs' support table.

| Command | Output |
| --- | --- |
| `build.py schema --out DIR` | One JSON Schema per layer |
| `build.py facts --out FILE` | Each decision model's facts, by slug |
| `build.py index --out FILE` | Everything the site reads: the taxonomy, every layer, each recipe's card text and changelog, the facts, and each decision-model provider with its families and model count |
| `build.py dsl [--check]` | Each `recipe.dsl`, or a check that they're current |
| `build.py bundles [--out DIR]` | One five-file bundle per recipe (`config.yaml`, `metadata.yaml`, `recipe.dsl`, `probes.yaml`, `README.md`) for recipe conformance, under `.agent-harness/recipes/bundles` |
| `build.py support-matrix [--check]` | The docs' harness support table, `website/docs/installation/_harness-support-matrix.md` |

`check.py` validates every file against its schema and checks the cross-references (levels, slots, styles, decision
models), that probes reach every decision, that each default decision model runs on its platforms and answers what the
recipe asks, that a decision model sits under its provider with that provider's one block, that each of its formats is in
the runtime's catalog, listed once and without a file of its own, that each hardware a decision model claims as
verified has a record of a run on it, that every recipe composes with every style it supports, and that nothing looks
like an address, a mail address or a credential.
