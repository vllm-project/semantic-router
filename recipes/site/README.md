# recipes.vllm-sr.ai

The site for the recipes in this directory's parent, `recipes/`. It reads the layers at build time
(`routing/`, `packs/`, `decision-models/`, `harnesses/`, `taxonomy.yaml`; see
[`../SCHEMA.md`](../SCHEMA.md)) and writes a static site to `out/`.

- **Router mode** (`/`, `/r/<recipe>/`). The home page plays one session on every recipe: five of
  its own example prompts (`probes.yaml`), drawn as a band through the models they go to in the
  chosen style. Below it each recipe stands with its hardest and its smallest example. A recipe's
  page is a map: each example, a strand to the level or pool its decision starts on, and what the
  next turns of a session do. Beside the commands it asks for the hardware (verified, not yet
  verified or not supported for the decision model), the decision model (every one that fits that
  hardware) and the agent: `vllm-sr serve --recipe '<link>'`, the Dashboard setup, then
  `vllm-sr connect <harness> --check` or the harness's manual settings. A page's address is the
  link `--recipe` takes; a recipe's old ids (`previous_ids`) redirect to it, and a style's old id
  opens the style it became.
- **Engine mode** (`/engine/`, `/e/<model>/`). The new models pinned (`new_models` in
  `taxonomy.yaml`), then every decision model in one line, with family, size, modality and hardware
  filters. A model has one page: its format (BF16, FP8, INT4) is chosen there, and changes the model
  id, the memory, where it's verified, `vllm-sr serve <model> -e` and the request in curl, Python
  and TypeScript. The address names a format other than the model's own (`?format=fp8`).
- **Harness support** (`/harnesses/`, `/harnesses/<harness>/`): the support contract's checks for
  every harness, each with its status and evidence, from the `support:` block of
  `harnesses/<id>.yaml` and the checks in `taxonomy.yaml`. Each harness's level is the one
  `recipes/tools` derives: Supported when every applicable check is done, Preview once it
  connects and the Router identifies it. Below Preview it isn't listed anywhere on the site, and
  the build needs at least one listed harness.
- **`/changelog/`**: every routing recipe's `CHANGELOG.md`, newest first.

## Build and preview

Node 22 or newer and Python 3 with `requirements.txt` (PyYAML for `recipes/tools`, and the CLI's
dependencies for connect's matrix):

```bash
cd recipes/site
python3 -m pip install -r requirements.txt
npm ci
npm run build        # prepare (logos, index, matrix, default configs) + next build + link check
npm test             # the link format, commands, support checks and Markdown parsing
python3 -m http.server 4321 --directory out    # then open http://localhost:4321
```

`npm run dev` serves it with live reload. `RECIPES_ROOT` points the build at another `recipes/`
tree.

`scripts/prepare.mjs` copies the official logos from `website/static/img/` and each decision-model
provider's logo, writes `recipes/tools/build.py index` (the decision models' facts and each
harness's support level), `compose.py`'s `setup()` for every recipe and style (what the band
and the map draw) and connect's matrix (`recipes/tools/connect_matrix.py`, when present: a harness is shown as
verified only for the recipe and style whose cell has no finding), writes `public/_redirects` for
the recipes' old ids, and composes each recipe's `config.yaml` with its defaults into
`public/configs/`, the page's download. `vllm-sr recipe export '<link>'` writes any other
selection. Nothing it writes is committed.

## The look

The same as vLLM Semantic Router's other sites. Two typefaces: Manrope for words, Fragment Mono for
what a machine says or takes. One accent, hairlines instead of frames, and a box only around what
can be pressed or copied. The five levels keep one color each (`--lv-*` in `src/app/globals.css`),
from the light blue of the smallest model to the violet of the strongest, wherever a level is drawn:
the band (`src/lib/band.js`), the map's strands (`src/lib/diagram.js`), a recipe's two examples.
Both drawings are laid out in pure functions with tests, take every sentence, level and model from
the recipes, and stand still when a reader asks for less motion.

## The check in CI

`make recipes-site-test` builds the site and the Router binary, composes every selection a page
offers (recipe × supported style × offered decision model × platform, plus each recipe's
defaults; one config serves every harness) with `scripts/render-configs.mjs`, and runs `tests/`:
each file must pass `vllm-sr config validate` with the Router binary's own validation, one test
case per file. The `recipes-site` verification runs it for any change under `recipes/`.

## Deploying

A Netlify site of its own, linked to `vllm-project/semantic-router` with **base directory
`recipes/site`**; `netlify.toml` sets the build command, the publish directory (`out`) and the
ignore rule, which skips every push. `.github/workflows/netlify-publish.yml` builds `main` twice a
day, or when run by hand, as for the docs site. Turn off automatic Deploy Previews and branch
deploys in the site's settings.

PR previews come from a `/netlify` comment by a writer, through
`.github/workflows/recipes-site-preview.yml`: the PR is built in a job without secrets, then
uploaded as a draft deploy. It uses the repository secret `NETLIFY_AUTH_TOKEN` and the variable
`NETLIFY_RECIPES_SITE_ID`, and builds only PRs that change `recipes/`.

## Logos

`public/logos/` holds the harness, model, vendor and hardware marks, and `public/logos/SOURCES.json`
records each one's source, license and checksum. Add a mark there with its entry; never redraw one.

`public/covers/<model>.webp` is the picture on a new model's card and page, recorded the same way in
`public/covers/SOURCES.json`. A new model without one gets a plain card.

## Credits

The look and some code follow [vLLM Recipes](https://github.com/vllm-project/recipes)
(Apache-2.0); see [NOTICE](NOTICE).
