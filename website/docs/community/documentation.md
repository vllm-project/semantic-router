---
title: Documentation Guide
description: Where docs pages belong, how to write them for the reader's task, and how to preview, lint, generate and translate them.
---

# Documentation Guide

Public documentation lives under `website/`. Write for a reader trying to
understand or operate the system, not as a record of how a change was
implemented.

## Choose the right location

| Content | Location |
|---------|----------|
| Concepts, use cases, and architecture | `website/docs/overview/` |
| First run, configuration, deployment, and operations | The matching section in `website/sidebars.ts` |
| Signals, projections, decisions, algorithms, and plugins | `website/docs/tutorials/` |
| CLI commands, HTTP APIs, or Kubernetes fields | `website/docs/api/` |
| Contributor workflow | `website/docs/community/` or canonical repository contributor docs |

Avoid creating a second source of truth for generated schemas, config
inventories, or commands already owned by code. Link to the authoritative
reference or update its generator instead.

## Write for the task

A capability page should answer, in this order:

1. What problem does this solve?
2. When should a reader use it?
3. What is the smallest valid configuration or command?
4. What are its important limits, security implications, and dependencies?

Prefer one realistic example over several near-duplicates. Do not paste local
terminal transcripts, one-off test output, unqualified benchmark numbers, or
implementation scorecards into long-lived user documentation.

Use sentence-case headings, specify a language on fenced code blocks, and use
relative links for other docs pages. Put website images under
`website/static/img/`.

## Preview and validate

```bash
cd website
python3 -m pip install -r requirements.txt
npm ci
npm run start
```

Before submitting:

```bash
cd website
npm test
npm run build:en
```

From the repository root, run the docs lint and the same changed-file path as
CI:

```bash
make docs-content-lint
make check BASE_REF=origin/main
```

The build treats broken internal links and anchors as errors. Check external
links that are important to a procedure, especially downloads, charts, and
upstream versioned guides.

## Docs lint

`make docs-content-lint` checks every page under `website/docs`, and CI runs it
on every pull request. Each finding names the page, the line and the rule:

| Rule | What it finds | How to fix it |
| --- | --- | --- |
| `length` | A page over 2,000 words or 350 lines warns; over 4,000 words or 700 lines fails. Words count prose, not code blocks. | Split the page by task, or move reference material, such as long option lists and complete examples, to a reference page and link to it. |
| `smell:process-talk` | Notes on how a change was coordinated, such as `READY FOR main`. | Delete them, and describe the product. |
| `smell:first-person-work` | Narration such as `we verified` or `I tested`. | State the behavior or the requirement. |
| `smell:timestamped` | A work log such as `checked at 14:27`. | Describe the current behavior; dates belong in release notes. |
| `smell:version-notes` | Notes such as `This was checked with Codex CLI 0.166.0`. | List supported versions once, in a support table, or leave them to the release notes. |
| `smell:pr-history` | Links to pull requests, and references such as `(#1234)`. | Describe the current behavior. Link an issue only when the reader needs its status. |
| `smell:test-names` | Internal test names, such as Go test functions, in user docs. | Describe what the test guarantees. Contributor steps belong under Contributing. |
| `smell:source-commit` | Receipts of one run, such as the source commit and digests of a smoke test. | Keep evidence with the test or fixture that produced it. |
| `frontmatter:title`, `frontmatter:description` | A page without a `title` or a `description` in its frontmatter. | Add both: the title the page shows, and one sentence for search results and link previews. |
| `headings` | More than one H1, or a heading that skips a level, such as H2 to H4. | Keep one H1, the title, and step down one level at a time. |
| `orphan` | A page no sidebar lists. | Add it to `website/sidebars.ts`, or remove it and add a redirect. |
| `link` | A link to a page or an anchor that doesn't exist, from a docs page or from code that links `https://vllm-sr.ai/docs/`. | Fix the link. When you move or remove a page, add its old path to `movedDocs` in `website/docusaurus.config.ts`. When you rename a heading other pages link to, keep its old anchor with `{#old-anchor}`. |
| `duplicate-title` | A warning: two pages with the same title. | Make each title say what its page is for. |

`tools/docs/docs_lint.yaml` holds the thresholds and patterns, and the pages a
rule doesn't apply to, such as release notes, design proposals and generated
references. `tools/docs/docs_lint_allowlist.yaml` lists findings left for a
follow-up, each with its reason and the issue that fixes it. Fix the page rather
than adding an entry: CI rejects an entry that main's list lacks, and an entry
that no longer matches a finding fails until you remove it.

## Generated references

Commit generated references together with the source change. Check commands
compare the committed output with freshly rendered content and fail without
rewriting it; running a website build does not repair stale references.

| Reference | Authoritative source | Regenerate | Check |
| --- | --- | --- | --- |
| Model Hub and built-in catalog | `config/catalog/` and built-in recipe bundles | `make model-catalog-generate` | `make model-catalog-generated-check` |
| [CLI commands](../api/cli) | Registered Click commands in `src/vllm-sr/cli/` | `make docs-cli` | `make docs-cli-check` |
| Configuration catalog | `config/fragments/` and capability guides' **Overview** | `make docs-config` | `make docs-config-check` |
| OpenAPI and endpoint index | Go API route catalog and config schema | `make api-docs-generate` | `make api-docs-check` |
| Operator field reference | Operator Go API types and comments | `make docs-crd` | `make docs-crd-check` |
| Public operations skill | `tools/agent/skills/vllm-sr-agent-operations/` | `make agent-skill-sync` | `make agent-skill-check` |
| GitHub community statistics | Generator sources, identity inputs, and the dated GitHub snapshot | `npm run contributors:rank` / `npm run committers:activity` in `website/` | `make docs-community-check` |

`make docs-generated-check` checks the catalog, CLI reference, configuration
catalog, and public skill without building the router. Every PR and main
validation runs this gate, including changes confined to source files or docs.
`npm run build` and `npm test` run the same reference checks first. They require
Python 3.10 or newer and the dependencies in `website/requirements.txt`; set
`VLLM_SR_DOCS_PYTHON` to choose a Python interpreter explicitly.

Community statistics are dated snapshots of changing external data. Their
offline gate verifies both the generating source digest and the generated body
digest, rather than comparing against live GitHub activity. Changing a generator
or its identity inputs requires a successful refresh; a network failure cannot
silently reuse a snapshot from obsolete sources.

Normal development, build, and deploy commands use the committed community
snapshots. Refresh them only with the explicit commands in the table above.

`make generated-contract-check` also checks the config schema, OpenAPI, and
Operator reference, using the normal Go build prerequisites.
`make generated-contract-generate` refreshes those public references in
dependency order. Edit the owning source or generator instead of hand-editing
generated output.

The website imports its model catalog at build time. Regenerating and committing
the catalog must be followed by a successful production website deployment.
To diagnose an outdated site, compare `/model-catalog/catalog.json` from the
deployed site with `website/static/model-catalog/catalog.json` in the intended
revision; matching source files in Git alone do not prove that revision is live.

## Localization

English source pages live in `website/docs/`. Chinese translations live in:

```text
website/i18n/zh-Hans/docusaurus-plugin-content-docs/current/
```

Keep translated paths aligned with their English source path. If a translation
cannot be updated in the same pull request, remove its current-version override
so Docusaurus serves the current English page. Keep historical `version-v*`
translations unchanged. `make docs-check-translations` treats that fallback as
coverage information while still failing on stale or invalid overrides.

For a new locale, add it to `website/docusaurus.config.ts`, generate the locale
catalog with `npm run write-translations -- --locale <locale>`, and validate a
locale-specific build.
