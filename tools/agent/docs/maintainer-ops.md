# Maintainer Ops

Maintainer ops turns an active release plan and current GitHub state into a
local review board. It is read-only unless a maintainer separately reviews and
applies a proposed action.

## Why This Exists

Release intent, architecture debt, and changing GitHub state have different
lifecycles. The local board gives maintainers one current view without copying
daily issue and pull-request state into versioned plans.

Release intent may use a focused file under `tools/agent/docs/plans/` when the
work genuinely spans sessions. Owned work and debt belong in GitHub issues;
the compact repository-only fallback is `architecture-risks.md`. Daily issue
and PR state lives only in `.agent-harness/maintainer/`.

## Local Board

Generated files live under the gitignored `.agent-harness/maintainer/`
directory:

- `current.json`: raw issue, PR, milestone, and proposed-action snapshot
- `today.md`: maintainer action brief for the current day
- `milestone-<slug>.md`: milestone-specific issue and PR grouping
- `release-readiness.md`: active release plan versus milestone progress and
  PR blocker summary
- `proposed-actions.json`: write actions that require explicit maintainer apply
- `snapshots/YYYY-MM-DD.json`: daily historical snapshots

These files are local operating artifacts. They are not canonical repo docs and
must not be committed.

## Maintainer Label View

The issue tree uses one structural path: one `wg/*` owner, then an `epic`
parent where the work belongs to a bounded outcome. `[Epic]` titles and the
`epic` label are synchronized automatically. The retired `area/*` and
`track/*` taxonomies must not be recreated.

The daily operating view is:

- `needs-acceptance`: decide whether the issue fits the roadmap, which one
  Workgroup owns it, and whether to accept, request information, backlog, or
  close it.
- `in-progress`: accepted issue work with an accountable assignee.
- `pr/needs-review`: pull requests ready for Maintainer review.
- `release-blocker`: urgent accepted work that blocks a time-bound milestone.
- `close-candidate` and `pr/close-candidate`: weekly cleanup decisions, never
  automatic Maintainer conclusions.

`ready-for-dev` is the delegation queue: accepted, sufficiently specified,
unassigned work with review capacity. `help wanted` and `good first issue` are
optional curated subsets, not additional Maintainer queues.

## Issue Groups

- `release-blocker`: accepted issue work requiring release attention
- `needs-acceptance`: the Maintainer intake queue
- `in-progress`: accepted and assigned delivery
- `ready-for-dev`: accepted and available for assignment
- `close-candidate`: explicit Maintainer cleanup decision
- `milestone-bound`: accepted work assigned to the active milestone
- `backlog`: accepted but not current-release work
- `stale`: inactive work that still needs lifecycle review

## PR Groups

- `merge-candidate`: approved and green
- `review-now`: ready for maintainer review
- `needs-author`: draft or waiting for contributor changes
- `unblock`: failing, blocked, or waiting on maintainer decision
- `needs-rebase`: dirty or stale against the base branch
- `close-candidate`: inactive or no longer aligned with current mainline

## Release Issue Creation

Seed issues should come from the release plan, not from scattered historical
notes. The default creation mode is dry-run. Public issue bodies must not
include private infrastructure paths, private hosts, local workspace paths, or
AI/tool attribution. Newly created issues receive `needs-acceptance`; issue
creation never grants `accepted`, `ready-for-dev`, `help wanted`, priority, or
release commitment implicitly.

Maintainer ops owns two release-management actions that should not appear as
active release-plan tasks:

- Sync GitHub milestone, issue, PR, label, review, and CI state into the local
  board and classify the result by lifecycle and milestone state.
- Propose missing release seed issues from the active release plan, review the
  dry-run payload, and apply only after explicit maintainer approval.

## Built-in Model Catalog Releases

`config/catalog/manifest.yaml` and `config/catalog/resources/` are the authored
catalog facts. Generation writes the distributable snapshot beside the recipe
bundles under `config/recipes/built-in/latest/`. The CLI reads that tree in a
source checkout; `make model-catalog-package-stage` creates an ignored package
mirror only while building a wheel or sdist. Never edit or commit that staging
tree.

Immediately before a stable `vX.Y.Z` tag, create the matching catalog snapshot:

```bash
make built-in-model-snapshot RELEASE_VERSION=X.Y.Z
```

The command creates `config/recipes/built-in/vX.Y/`, updates its release
metadata and bundle digests, and stages matching package resources for the
release build. It refuses to overwrite an existing snapshot. Commit the
immutable `config/recipes` snapshot, never the ignored package staging tree.

Before tagging, verify the version contract and source/package parity. Published
snapshots are release inputs and must not be rewritten; policy changes belong
in `latest` or a new catalog version. User-facing Model Cards should explain
catalog versions and compatibility without reproducing these release steps.

## Release Promotion

Stable releases are created from an explicitly reviewed candidate; nightly
artifacts are never promoted automatically.

1. Confirm the candidate commit passes the required CI and release checks,
   and compare its performance with the cycle's base (see below).
2. Point the docs at the release (the upgrade runbook and its image list) and
   create the matching built-in catalog snapshot as described above.
3. Run `make release RELEASE_VERSION=X.Y.Z` (and `NEXT_VERSION` when the next
   cycle isn't the next minor). It writes the release commit, which sets the
   CLI version and pins the source Helm chart's images to `vX.Y.Z`, checks it
   with `make release-check RELEASE_VERSION=X.Y.Z` and tags it. Then it writes
   the commit that starts the next development cycle: the next CLI version and
   the chart back on the development images (`latest`), checked by
   `make release-check`.
4. Push the branch with the reviewed `v<version>` tag
   (`git push origin HEAD --follow-tags`) to start the canonical Docker, Helm,
   Python, crate, and Operator publishers.
5. Verify every publisher before treating the GitHub release as complete.

The version contract has two modes, and `tools/release/check_version_contract.py`
enforces both:

- **Development cycle** (`main` between releases): the CLI carries the next
  version, so dev builds sort after the last release; every image the source
  chart deploys defaults to `latest`, the image `main` publishes for the same
  templates; the docs and the upgrade runbook stay on the last release.
- **Release commit** (the `vX.Y.Z` tag): the CLI is `X.Y.Z`, the chart's
  images default to `vX.Y.Z`, the docs pin `X.Y.Z`, and the `vX.Y` catalog
  snapshot exists.

The chart's images all follow its `appVersion`, so no image in `values.yaml`
pins its own tag. A pull request that changes a file the contract reads runs
the development-cycle check in the harness tests.

### Performance base

Each release compares its classify and cache benchmarks with a base that runs
the same harness on the same pinned models:

```bash
make perf-check PERF_BASE_REF="$(python3 tools/ci/ci_plan.py performance-base --version X.Y.Z)"
```

The base is the previous release unless `PERFORMANCE_BASES` in
`tools/ci/ci_plan.py` declares one for the cycle. 0.5.0 declares `4952ca055`
(#5886): v0.4.0 predates the model runtime and every earlier `main` commit
predates the decision model's preset questions, so the harness could only
record a reset against them, while #5886 answers the classify benchmarks'
signals with the decision model and its own Production Benchmarks job passed
with that harness.
From 0.5.0 on, the previous release has the model runtime. When a
cycle's previous release can't run the current harness, declare a reviewed
`main` commit whose Production Benchmarks job passed with it before the
release; resolution refuses a previous release that predates the model runtime
rather than resetting the comparison.

## Development Publication

A merge to `main` publishes its commit once the `Main` run's automatic checks
pass. A run that started qualifying finishes; a newer merge waits behind it, and
the newest waiting merge replaces an older waiting one. So when merges land
together, the run in progress and the newest publish, and the replaced commits
get no SHA images; the newest run checks their changes too.
A publication that started always finishes. A publication is:

- the six production images under the commit SHA, multi-arch where the image
  supports it;
- `latest`, moved only after that complete set exists and only forward. A
  slower run of an older commit leaves `latest` on the newer commit's images
  and keeps only its SHA tags;
- the development CLI `X.Y.Z.devYYYYMMDDHHMMSS`, which defaults to that
  commit's images. Its version is the commit time, made strictly increasing
  along `main`'s first-parent history, so each merge sorts after the one
  before it;
- the `0.0.0-latest` chart, when the merge changed the chart.

A push runs no full CPU qualification: the reviewed PR qualified the change,
and Nightly Qualification qualifies `main` every day. When a push's
publication fails, re-run its failed jobs; to publish a cancelled commit,
re-run its run. A re-run neither cancels nor is cancelled by a newer push. Dispatching `Main` with
`publish: true` qualifies `main`'s head fully and then publishes the same set,
always including the chart.

## Commands

```bash
python3 tools/agent/scripts/maintainer_board.py sync --milestone "MILESTONE_NAME"
python3 tools/agent/scripts/maintainer_board.py brief
python3 tools/agent/scripts/maintainer_board.py release-report \
  --release-plan tools/agent/docs/plans/RELEASE_PLAN.md --write
python3 tools/agent/scripts/maintainer_board.py create-issues \
  --release-plan tools/agent/docs/plans/RELEASE_PLAN.md --dry-run
```

`sync` requires the GitHub CLI to be authenticated. `brief` and
`create-issues` run from the latest local snapshot. Issue creation proposes only
release-plan tasks that do not already match an open milestone issue unless
`--include-matched` is passed explicitly.

## Automation Prompt Template

```text
Run semantic-router maintainer ops for MILESTONE_NAME. Use
tools/agent/docs/maintainer-ops.md and the maintainer-ops skill. Sync GitHub
issues, PRs, milestones, labels, review state, and CI state. Regenerate
.agent-harness/maintainer/current.json, today.md, milestone notes,
release-readiness.md, and proposed-actions.json. Compare the active release
plan with the milestone and summarize blockers, missing issues, PRs needing
review, PRs needing rebase, close candidates, and the next coding-agent tasks.
Do not mutate GitHub.
```

## Scheduled CI Workflow

`.github/workflows/maintenance.yml` runs the read-only maintainer board on its
daily cadence and can select it through `workflow_dispatch`. The lifecycle
workflow invokes the reusable `.github/workflows/maintainer-board.yml`, which calls
`tools/agent/scripts/run_maintainer_board_ci.sh`, which wraps
`maintainer_board.py sync` and publishes:

- the GitHub Actions job summary (`today.md`)
- downloadable artifacts: `today.md`, `current.json`,
  `proposed-actions.json`, and milestone notes

The scheduled workflow does not label, comment on, or close issues or pull
requests. It fetches the complete current queue by default (up to 500 issues
and 300 PRs). `proposed-actions.json` is informational only in CI; use the
local `apply` command after maintainer review when mutations are intended.

## Intake Automation

`.github/workflows/community.yml` and `tools/ci/community_lifecycle.py`
perform only deterministic intake-state normalization. They enforce this
contract without making roadmap, priority, or close decisions:

- issue forms start at `needs-acceptance` and use the proposed Workgroup only
  to seed an otherwise unowned issue; once any recognized owner exists (a
  Workgroup or `owner/maintainers`) it is the triage source of truth, so
  Maintainer reclassification is not reverted from stale form text;
- `/accept` lets a collaborator with write, maintain, or admin permission accept
  an issue that already has exactly one recognized owner: one Workgroup for
  project work or `owner/maintainers` for repository governance; each exact
  `/accept` event reconciles only that issue and refreshes the open pull
  requests that reference it. An hourly sweep in `community-labels.yml`
  revisits open `needs-acceptance` issues updated in the last three days (a
  manual dispatch sweeps all of them), reading fifty issues with their latest
  comments per GraphQL request, and stops before the Actions token's remaining
  REST budget falls below a reserve, so earlier valid decisions recover from
  queued, failed, or interrupted workflow runs;
- `accepted`, `ready-for-dev`, contributor-ready labels, priority, assignment,
  and milestones cannot bypass their prerequisites;
- assignment moves accepted work to `in-progress`;
- `/assign` and `/unassign` reconcile the commented issue in the command job
  itself, because writes made with the workflow token do not start the `issues`
  lifecycle job: an accepted issue with an assignee enters `in-progress` and
  drops contributor-ready labels, and removing the last assignee clears
  `in-progress`; command runs and manual assignment syncs for one issue are
  serialized in the same queue (`queue: max`), and a command on any comment
  line is recognized;
- title-only issue edits validate naming without changing acceptance,
  assignment, priority, milestone, or delivery state;
- non-trivial PRs must link accepted work with exactly one recognized owner.

Because `pull_request_target` is prohibited, the PR check is read-only on the
untrusted pull-request event. `.github/workflows/community-labels.yml` runs
after that check from trusted default-branch code and synchronizes one
`pr/*` state label, ownership, release-blocker status, and milestone
inheritance. Review submissions and check-suite completion refresh that state,
so `pr/needs-review`, `pr/needs-author`, `pr/needs-rebase`, `pr/blocked`, and
`pr/merge-ready` remain mutually exclusive. The workflow never executes
pull-request code with a write token. An hourly reconciliation covers status
changes that do not emit a trusted write-capable event, including the merge or
close that ends a pull request's review lifecycle.

`pr/blocked` means the PR currently fails admission, has an errored or failed
check rollup, or is approved while required check or merge signals remain
pending or unknown. An explicitly behind or dirty branch resolves to
`pr/needs-rebase` instead. The next reconciliation removes `pr/blocked` when
the PR resolves to needs-author, needs-rebase, needs-review, close-candidate,
or merge-ready. A merged or closed pull request holds no `pr/*` state label,
because no review action remains for it; ownership and milestone inheritance
are retained.

### Relationship to `stale.yml`

- `.github/workflows/stale.yml` is a reusable job invoked by
  `.github/workflows/maintenance.yml`; it mutates GitHub directly by marking inactive
  issues and pull requests as stale and closes them after the grace period.
- `.github/workflows/maintainer-board.yml` is visibility-only: it classifies
  the current queue using `tools/agent/maintainer-policy.yaml` and gives
  maintainers a daily brief without changing GitHub state.
- Accepted, in-progress, and release-blocking issues are exempt from automatic
  stale closure. PRs waiting for Maintainer review or marked merge-ready are
  also exempt; author-owned blocked/rebase work may still age normally.

Use the maintainer board to decide what needs review, rebase, unblock, or
close-candidate follow-up. Use `stale.yml` only for the automated stale/close
lifecycle.

### Assignee inactivity policy

Open `accepted` issues with at least one assignee are subject to a daily
two-stage inactivity sweep run by `maintenance.yml` →
`unassign-inactive-assignees.yml`. Each assignee moves through the stages
independently:

- **15 days** without activity from that assignee: they receive a warning
  comment naming them. No label is applied — the comment is the record.
- **30 days** without activity **and** at least the 15-day grace window since
  their own warning: the assignee is removed and a notice is posted. The issue
  stays open and `accepted` for anyone to pick up.

An assignee is never removed without a warning on record. An assignee first
seen well past 30 days is warned on that run and only becomes removable a full
grace window later, so a contributor cannot be dropped without notice on the
sweep's first encounter with them.

#### What counts as activity

Activity is attributed to one assignee at a time, from Timeline API events:

- their own comments and reviews on the issue;
- their own comments, reviews, and force-pushes on a pull request
  cross-referenced from the issue, plus opening such a pull request;
- commits on those pull requests whose GitHub author or committer is that
  assignee, read from the commit list rather than the timeline, which carries
  only a git identity;
- being assigned to the issue, which starts or restarts their clock.

Every cross-referenced pull request in the same repository is evaluated, not
just the most recent; the scan stops early only once activity recent enough to
settle the outcome as active has been found.

Deliberately excluded: bot writes, label and milestone churn, mentions, and
anything done by another person. A linked pull request's `updated_at` is not
used, so review traffic and CI writes on somebody else's pull request cannot
keep an inactive assignee assigned, and an active co-assignee never shields an
inactive one.

#### Recovering and overriding

- **Activity resumes.** Any qualifying event supersedes a pending warning; the
  next sweep reports the assignee as recovered and takes no action. A fresh
  warning is only posted if they go quiet for another 15 days.
- **Extending an assignment.** Reassign the contributor (`gh issue edit
  <n> --add-assignee <login>`) — the `assigned` event restarts their clock.
- **Pausing an issue entirely.** Add the `hold` label. Issues carrying any
  label listed in the workflow's `exempt_labels` input (default `hold`) are
  skipped. Locked issues are skipped too, since they cannot receive a warning.
- **Undoing a removal.** Re-assign the contributor. The removal notice from the
  previous cycle is superseded by the new `assigned` event.

#### Failure behaviour

Every read that could prove recent activity fails closed: if the timeline,
linked pull request, or comment lookup fails, that assignment is left untouched
and the run is marked failed. Every write is guarded by a per-assignee marker
comment, so a run that dies partway through resumes rather than double-posting
or re-removing; the removal notice is always posted before the assignment is
removed, and the removal is retried on the next run if it did not land. Re-run
the workflow to retry a failed sweep — it only redoes what did not complete.

Each run writes a job summary listing every transition, the days of inactivity
behind it, and any failed evaluation.

#### Running it manually

```bash
gh workflow run maintenance.yml -f task=unassign
```

That runs the standard policy with the scheduled defaults. To preview a sweep or
override a threshold, dispatch the workflow itself, which takes `dry_run`,
`warn_after_days`, `unassign_after_days`, and `exempt_labels`:

```bash
gh workflow run unassign-inactive-assignees.yml -f dry_run=true
```

A direct dispatch defaults to `dry_run=true`, so it reports the transitions it
would make and mutates nothing until you pass `-f dry_run=false`.

Sweeps are serialized repository-wide by a single concurrency group, so a manual
dispatch queues behind an in-flight scheduled sweep instead of racing it and
double-posting a warning or removal notice.

The workflow logic lives in `.github/scripts/unassign-inactive.js` and is
covered by `.github/scripts/__tests__/`, run in CI by the `github-scripts-tests`
pre-commit hook. Run it locally with `npm --prefix .github/scripts ci && npm
--prefix .github/scripts test`.

Manual trigger example:

```bash
gh workflow run maintenance.yml -f task=board -f milestone=MILESTONE_NAME
```

## Apply Policy

Roadmap, release, and cleanup decisions are never implicit. Applying proposed
labels, comments, issue creation, or close actions from the Maintainer board
requires an explicit apply command and a Maintainer review of the generated
payload. The bounded intake normalization described above is automatic.
