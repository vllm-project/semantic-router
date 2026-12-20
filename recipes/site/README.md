# recipes.vllm-sr.ai

The site for the recipes in this directory's parent, `recipes/`. It reads the layers at build time
(`routing/`, `packs/`, `decision-models/`, `judgments/`, `harnesses/`, `taxonomy.yaml`; see
[`../SCHEMA.md`](../SCHEMA.md)) and writes a static site to `out/`.

- **Router mode** (`/`, `/r/<recipe>/`): the routing recipes by category, and the harnesses they
  work with; each recipe page picks the recommended models, the decision model, the hardware and
  the harness, and shows the commands that start it: `vllm-sr serve --recipe '<link>'`, the
  Dashboard setup, then `vllm-sr connect <harness> --check` or the harness's manual settings. A
  page's address is the link `--recipe` takes.
- **Engine mode** (`/engine/`, `/e/<model>/`): the decision models and the judgment sets, with
  `vllm-sr serve <model> -e`, its readiness check and requests in curl, Python and TypeScript.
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

`scripts/prepare.mjs` copies the official logos from `website/static/img/`, writes
`recipes/tools/build.py index` (the decision models' facts and each harness's support level) and
connect's matrix (`recipes/tools/connect_matrix.py`, when present: a harness is shown as verified only for the
recipe and style whose cell has no finding), and composes each recipe's `config.yaml` with its
defaults into `public/configs/`, the page's download. `vllm-sr recipe export '<link>'` writes any
other selection. Nothing it writes is committed.

## The check in CI

`make recipes-site-test` builds the site and the Router binary, composes every selection a page
offers (recipe × supported style × offered decision model × platform, plus each recipe's
defaults; one config serves every harness) with `scripts/render-configs.mjs`, and runs `tests/`:
each file must pass `vllm-sr config validate` with the Router binary's own validation, one test
case per file. The `recipes-site` verification runs it for any change under `recipes/`.

## Deploying

A Netlify site of its own, linked to `vllm-project/semantic-router` with **base directory
`recipes/site`**; `netlify.toml` sets the build command, the publish directory (`out`) and the
ignore rule (production builds `main` only, when `recipes/` or the logos change). Turn off
automatic Deploy Previews and branch deploys in the site's settings, as for the docs site.

PR previews come from a `/netlify` comment by a writer, through
`.github/workflows/recipes-site-preview.yml`: the PR is built in a job without secrets, then
uploaded as a draft deploy. It uses the repository secret `NETLIFY_AUTH_TOKEN` and the variable
`NETLIFY_RECIPES_SITE_ID`, and builds only PRs that change `recipes/`.

## Credits

The look and some code follow [vLLM Recipes](https://github.com/vllm-project/recipes)
(Apache-2.0); see [NOTICE](NOTICE).
