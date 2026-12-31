# Contributing recipes

A recipe is data: change the YAML, run the checks, and open a pull request. [SCHEMA.md](SCHEMA.md) defines every file.
Commits are signed off (`git commit -s`), as everywhere in this repository.

## Checks to run

```bash
python3 recipes/tools/check.py              # schemas, cross-references, probes, compositions, leaks
make build-sr-dsl && python3 recipes/tools/build.py dsl   # regenerate recipe.dsl after changing a recipe or a style
python3 recipes/tools/build.py bundles      # then run recipe conformance on .agent-harness/recipes/bundles
```

CI runs all of them, validates every recipe with every style it supports (`vllm-sr config validate` and the Router's
own check), and runs each recipe's probes on CPU with their reader, the decision model they're written against.

## A routing recipe

- Copy the closest recipe's directory and give it a new id; `recipe.name`, the directory and `id` agree.
- To rename a recipe, list its old id in `previous_ids`, so `--recipe <old id>` and the site's old links keep working.
  A renamed style lists its old id the same way.
- Write the policy in `recipe:` without `modelRefs`, and give every decision a binding: a start on a level at an
  effort, the whole ladder for a decision that moves a session, or a pool.
- Write a probe for every decision in the recipe's own domain, asserting the signals it reads. Probes go through
  Preview, so a move is checked as the decision it selects.
- Name a default decision model for a CPU and one for a GPU in `decision_model.default`. Any decision model that runs
  on the platform can be chosen in their place.
- Name the probes' reader in `probes.yaml`, the decision model their expectations are written against; CI runs them
  with it. Probes check the recipe's rules, they don't rank decision models.
- The model card keeps the sections in SCHEMA.md. Describe what the recipe does, not where it came from.
- A change bumps `version` (a new route or a changed binding is a minor version; wording is a patch), adds a
  `CHANGELOG.md` section and sets `date_updated` to its date.

## A recommendation style

- Name models for every level and every pool the recipes bind (`free-tier`, `vision`), by vLLM-SR catalog id; a model
  that isn't in the catalog needs a card in `config/catalog/` first.
- Say how each model is reached: its provider and protocol, and for a self-hosted model its Hugging Face id and port.
- Keys appear only as `api_key_env` references.
- Add the style to `packs.supported` of each recipe it fits; the checks compose every recipe with every style it
  supports.

## A decision model

- Only a model the runtime ships (`src/model-runtime`), from the current generation.
- File it under its provider, the org in its model id: `decision-models/<provider>/<slug>.yaml`, with the provider
  block every file of that directory shares (name, logo, homepage). A new provider adds its directory, its logo and
  its families in `taxonomy.yaml`.
- Mark a platform `verified` only when the runtime has reference answers for that device class, and give
  `validated_on` only hardware the model ran on: list the record of that run under `records`, with the hardware and its
  platform. A claim that no record backs stays unverified. Every number links a record under
  `src/model-runtime/docs/records/`.
- A model has one file. Another format of it, FP8 or INT4, is a line under `variants` with its precision and its model
  id, which the runtime's catalog must have; it gets no file of its own. It counts as verified on the hardware of the
  records that list it under their `variants`.
- To show a model as new, add its slug to `new_models` in `taxonomy.yaml` and give it `meta.tagline` and `meta.size`; its
  picture is `site/public/covers/<slug>.webp`. When it's no longer new, take the slug out: nothing else changes.
- Don't copy facts the runtime's catalogs hold (revision, parameters, memory, question types, modalities); the build
  reads them.

## A harness

- `router_id` is the Router's id for it (`taxonomy.router_harnesses`), or `null` when the Router doesn't recognize it.
- Give `connect` commands only for a target `vllm-sr connect` has; otherwise give `manual` steps.
- Declare every support check. Mark one `done` only with its evidence: the test that proves it, the docs anchor that
  describes it and the versions tested. Then run `python3 recipes/tools/build.py support-matrix` and
  `python3 recipes/tools/check.py --evidence`.

## What never goes in

No addresses, hosts, keys, tokens or account data; no content from real users' traffic; no calibration derived from
it. `check.py` scans every file for addresses, mail addresses and credentials.
