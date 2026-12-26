# Contributing to vLLM Semantic Router

Thank you for contributing. This guide covers the repository workflow; the
public installation guide is at <https://vllm-sr.ai/docs/installation/>.

New to the project? Start with the
[Contributor Guide](https://vllm-sr.ai/community/contributor-guide): how
vLLM Semantic Router works, which Work Group owns each area, and how to grow
from your first pull request to maintainer.

## Before you start

Install:

- Docker or Podman;
- Make;
- Git; and
- Python 3.10 or newer for the CLI and tests, and Python 3.11 or newer for the
  training projects under `src/training/`.

Clone the repository:

```bash
git clone https://github.com/vllm-project/semantic-router.git
cd semantic-router
```

There is no repository-wide Python `requirements.txt`. Install dependencies
from the subsystem you are changing, for example:

```bash
pip install -r src/vllm-sr/requirements.txt
pip install -r e2e/testing/requirements.txt
```

## Get work accepted before implementation

New feature and bug reports enter `needs-acceptance`. Opening an issue,
receiving reactions, or assigning yourself does not make the work part of the
roadmap.

The issue lifecycle is:

```text
needs-acceptance -> accepted -> ready-for-dev -> in-progress -> closed
```

- A Maintainer applies `accepted` after confirming the goal, scope, roadmap
  fit, and exactly one owning `wg/*` label.
- `accepted` work may remain in the backlog until it is sufficiently specified
  and has review capacity.
- `ready-for-dev` marks accepted, unassigned work that contributors may claim.
- To claim `ready-for-dev` work, comment `/assign` on the issue. The claim
  counts once your name appears under Assignees; comment `/unassign` to
  release it. Assignments on issues that are not yet accepted are removed.
- Assignment moves accepted work to `in-progress`.
- `help wanted` and `good first issue` are curated subsets of
  `ready-for-dev`; they are not intake or acceptance labels.
- A release milestone is a time-bound commitment and is applied only after
  acceptance.

Project work has exactly one `wg/*` owner. A bounded parent outcome uses an
`[Epic]` title and the automatically synchronized `epic` label; implementation
issues are linked below it as sub-issues. The retired `area/*` and `track/*`
taxonomies are not part of the repository contract and must not be recreated.

Do not begin a non-trivial implementation or open a PR until the tracking issue
is accepted. PRs must link an accepted issue with exactly one recognized owner label;
the Community check enforces this contract.

The Community title and linked-issue checks run when a non-draft PR is opened,
reopened, edited, or marked ready for review. They do not run on every push,
so pushing new commits does not refresh them. Draft and bot PRs skip these
checks. Community Label Sync runs trusted `main` code that reads the PR's
current linked issues and updates its `pr/*` state, `wg/*` owner, and
milestone. It runs when a Community run triggered by a PR or review event
completes, when a completed check suite identifies a PR, and in an hourly
sweep over open PRs. Admission requires at least one linked accepted issue,
and the accepted linked issues must together resolve to exactly one recognized
owner label. If the PR no longer meets these conditions, it moves to
`pr/blocked` even though an earlier Community check passed; if that single
owner changes, the PR follows the new owner.

A green Community check therefore records the result of one event. It does not
prove that the PR's admission metadata is still valid or that later commits
passed. Code qualification for each revision is reported by **PR Gate**,
described below.

## Understand the change surface

[AGENTS.md](AGENTS.md) is the short entrypoint to the repository's development
harness. The human-readable index is
[tools/agent/docs/README.md](tools/agent/docs/README.md).

For a non-trivial change, inspect the repository facts for the paths involved:

```bash
make impact ENV=cpu CHANGED_FILES="path/one path/two"
```

`impact` reports owners, minimum checks, candidate CI jobs, optional profiles,
and available tools; it does not choose a skill or prescribe a development
loop. Read the nearest `AGENTS.md` for directories you touch. Useful references
are:

- [Change surfaces](tools/agent/docs/change-surfaces.md)
- [Testing strategy](tools/agent/docs/testing-strategy.md)
- [Architecture guardrails](tools/agent/docs/architecture-guardrails.md)

If implementation and intended architecture still differ after your change,
open an owned GitHub issue. Use the compact
[architecture risk index](tools/agent/docs/architecture-risks.md) only when a
repository-local boundary must remain visible before an issue exists.

## Run the local stack

Use the repository's local image workflow:

```bash
make vllm-sr-dev
VLLM_SR_IMAGE=ghcr.io/vllm-project/semantic-router/vllm-sr:latest \
  vllm-sr serve --image-pull-policy never
```

The build tags local images as `latest`. Set `VLLM_SR_IMAGE` explicitly because
an editable CLI installation with a stable package version defaults to that
release's image tag. The CLI derives the official Dashboard image with the same
tag; `--image-pull-policy never` prevents pulling missing images.

For the AMD local image:

```bash
make vllm-sr-dev VLLM_SR_PLATFORM=rocm
VLLM_SR_IMAGE=ghcr.io/vllm-project/semantic-router/vllm-sr-rocm:latest \
  vllm-sr serve --image-pull-policy never --platform rocm
```

If you customize `DOCKER_TAG`, `DOCKER_REGISTRY`, or the Make image variables,
pass the actual built images to `serve` through `VLLM_SR_IMAGE` and, when needed,
`VLLM_SR_DASHBOARD_IMAGE`. The build's completion message prints a startup
command with the selected images.

Use `vllm-sr logs <service>`, `vllm-sr status`, and `vllm-sr stop` to inspect
and stop the stack.

## Test your change

Run the daily changed-file check first:

```bash
make check CHANGED_FILES="path/one path/two"
```

It runs formatting/lint, deterministic architecture contracts, and the owning
domains' smallest unit or static checks. Common direct targets include:

| Change | Command |
| --- | --- |
| Harness or workflows | `make harness-check` |
| Go router | `make test-semantic-router` |
| Model runtime | `make model-runtime-test` |
| Python CLI | `make vllm-sr-test` |
| Published models (the Vela 1.0 classifiers and the Vela 2.0 decision models) | `make test-models` |
| Explicit integration or E2E | `make verify DOMAIN=<domain>` or `make verify PROFILE=<profile>` |

Integration and E2E are explicit because a path classifier cannot infer all
runtime intent. Use the complete local baseline for high-risk changes or when
a reviewer asks for it:

```bash
make ci-full
```

A failed gate is part of the work: fix the cause and rerun the smallest
relevant command until it passes.

## Code quality

Install the repository hooks once:

```bash
make precommit-install
```

Run the branch check on demand with:

```bash
make check
```

Python formatting checks report trailing whitespace, file-ending, and Black
formatting issues without rewriting source. To apply the native Python formatters
deliberately, run:

```bash
.venv-agent/bin/pre-commit run python-format --hook-stage manual --files path/to/file.py
```

Pre-commit exits nonzero when a formatter changes files. Review the diff, then
rerun `make check`.

Follow the language's standard formatter and keep modules focused:

- Go: `golangci-lint fmt` (gofumpt and gci, applied by the `go-fmt` pre-commit hook), meaningful exported API comments, and `make check-go-mod-tidy`.
- Python: Black formatting, type hints where they improve the
  interface, and tests for behavior changes.

Behavior-visible config, routing, CLI, Docker, startup, or API changes require
matching E2E coverage unless they are pure refactors. Do not add a second source
of truth for schemas, test selection, or public documentation.

## Submit a pull request

Contributors without repository write access may have at most six open pull
requests at a time, including drafts.

1. Link the change to an accepted issue with exactly one `wg/*` owner.
2. Create a focused branch and make one coherent change.
3. Update tests, examples, and public docs for behavior the user can observe.
4. Run the relevant checks and record the commands and outcomes in the
   PR template.
5. Commit with a Developer Certificate of Origin sign-off:

   ```bash
   git commit -s -m "describe the change"
   ```

6. Open a PR using the module prefixes and sections in
   [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md).

Keep commits reviewable and avoid unrelated cleanup. A PR should explain why
the change is needed, which modules it affects, and how its user-visible
behavior was verified.

### Understand CI authorization

Affected source and component checks start automatically. Expensive image,
model, service, and deployment checks need a committer's authorization. When
only that authorization is missing, the qualification check stays pending with
**Waiting for committer approval**. A single bot comment on the PR lists the
remaining checks and the command to authorize them; it is updated as the PR
changes. Waiting does not occupy a runner. Actual test or evidence failures
remain failures. **PR Qualification** succeeds once all required evidence passes.

Contributors without repository write permission do not need to authorize CI
and cannot do so. A committer with current `write`, `maintain`, or `admin`
permission can post a new, unedited comment:

```text
/ci run
```

This authorizes the affected work and reruns the original PR workflow.
`/ci run full` requests the complete CPU inventory. Narrower scopes are
documented in the [testing strategy](tools/agent/docs/testing-strategy.md#product-layers-and-execution-policy).
Valid scopes accumulate for the same revision; partial authorization does not
waive the remaining checks. A new head revision requires fresh
authorization.

GitHub may regenerate a synthetic merge commit without changing its base and
PR head. The existing Plan and authorization remain usable when the original
merge's ordered parents can be verified against those inputs and both merge
commits have the same verifiable tree. A different merge SHA alone does not
require another push. The existing ancestor-base policy also allows main to
advance while the planned base remains in its history; that path does not require
equal trees across different bases.

If the original planned merge commit is no longer readable, CI stays blocked
with **CI source evidence unavailable**. Diagnostics identify this boundary as
`planned_merge_unavailable`. Retain the Plan and run evidence for investigation;
an unavailable object does not prove that qualification succeeded.

The command handler reacts with 👀 when it receives a request and 🚀 after it
successfully triggers the PR workflow. **PR Qualification** reports the final
result. Rejected requests receive 😕
and a short bot reply explaining the reason and next step, including when the
requester lacks permission. Feedback appears when the command handler starts.

Branches based on main before the status publisher was introduced retain the
strict legacy PR Gate during bootstrap. Update the branch after the publisher
lands on main to use the pending state and bot guidance.

Mergify places a pull request in the merge queue only after at least two
reviewers with `write`, `maintain`, or `admin` repository permission approve
it, all required checks pass, and all review conversations are resolved.

GitHub requests the repository-wide reviewers in `.github/CODEOWNERS` when a
non-draft PR is ready for review. After the linked issue is accepted and its
single `wg/*` owner is synchronized to the PR, Community Label Sync requests
one Lead of that Working Group, rotating among the group's Leads by PR number.
It skips the PR author and the repository-wide reviewers, and requests no one
while a Lead of the group is already requested or has reviewed. With each
request it keeps one PR comment that names the requested Lead and up to two
other Leads of the group; mention them in a reply to speed up the review. Only
Leads who are Maintainers or Committers with write access are requested,
because only their approvals count toward the two the merge queue needs. The
rosters are maintained in `tools/ci/community_reviewers.py`; update them when
a Lead joins or leaves a group or their repository access changes.
Cross-Workgroup changes may need additional specialist reviewers. Working
Group membership alone does not grant repository review or merge authority.

### Troubleshoot a PR workflow with no jobs

When **PR Gate** is missing, open the PR's **Pull Request** Actions run before
diagnosing Mergify. A run that remains **Queued** with zero jobs has not reached
the CI planner or a runner; `/ci run` and queue retries cannot qualify that
revision while its workflow has not started.

For a fork PR, **Action required** on the Actions run can indicate an approval
hold. Check **Files changed** for GitHub's **Awaiting approval** control. A
maintainer may need to inspect the diff and approve the workflow run separately
from approving the code review. If there is no approval hold,
compare other workflow runs created at the same time, including unrelated
issues or PRs, and check [GitHub Status][github-status]. A cluster of unstarted
runs across event types points to Actions admission rather than this PR's CI
plan or Mergify configuration.

If runs remain queued with zero jobs after GitHub reports recovery, record the
run URLs, creation times, head SHA, and zero-job result, then escalate through
[GitHub Support][github-actions-troubleshooting]. Do not push a no-op commit or
update a queued branch merely to provoke CI: a new head can dismiss reviews
and restart qualification. Before treating a replacement run as recovery,
verify that **PR Gate** is present on the current PR head and reports the
result of the required work.

[github-status]: https://www.githubstatus.com/
[github-actions-troubleshooting]: https://docs.github.com/en/actions/how-tos/troubleshoot-workflows

### Troubleshoot the merge queue

Check the **Mergify Merge Queue** check or Mergify's **Merge Queue Status**
comment on the PR. The **Reason** and **Hint** explain whether the PR is
waiting or was dequeued because its branch could not be updated.

If the PR is approved and PR Gate is green but no **Merge Queue Status**
comment appears, open Mergify's **Summary** check and inspect the unmet
conditions under **queue approved pull requests**. The Summary check can
succeed while that rule's conditions remain unmet. Items marked
**🛡 GitHub branch protection** are inherited from branch protection.
[.mergify.yml](.mergify.yml) defines the repository's queue rules, while the
Summary check shows the effective conditions, including inherited requirements.

- **Waiting in the queue:** the queue processes PRs serially, so a long wait
  can be normal. Mergify checks each PR on a draft pull request that merges it
  onto current `main`, and that run needs no new `/ci run`.
  Avoid pushing while queued: a push restarts PR Gate, which the queue requires.
- **Draft CI passed and `PR Gate` is still missing.** Open the queue draft
  linked in the Mergify status and confirm its `Pull Request` run succeeded.
  In the repository's **Actions** tab, look for `PR CI Status` runs created
  around that time. When the resolver log is available, match its `run_id`
  to the draft's `Pull Request` run. Check whether **Resolve qualification
  identity** or **Publish PR qualification status** is still queued or
  pending.

  If Mergify reports **Checks timed out**, keep the original PR and draft
  links, the draft head SHA, the qualification run and attempt, and the
  queue deadline. Include any matching publisher runs and their job start
  times, if available. If publication finished without a Gate, keep the
  publisher's logs for diagnosis.

  Once Gate publication is making progress again, a maintainer can consider
  requeueing the original PR. First confirm its current head has a green
  `PR Gate`, the required approvals still hold, and all review conversations
  are resolved.
- **Unresolved review conversation:** every review thread must be resolved,
  including threads marked **Outdated** after a push or branch update. Use
  the **Conversations** menu on **Files changed** to find them. The PR author
  can resolve a thread once it is addressed, including on a fork PR; reviewers
  should resolve their own addressed threads when approving. See
  [GitHub's conversation-resolution guidance][review-conversations].
  `@mergifyio queue` does not bypass this requirement.
- **Workflow permission refusal:** until
  [#3902](https://github.com/vllm-project/semantic-router/issues/3902) is resolved,
  Mergify cannot update a branch when the update includes workflow changes
  requiring its pending `workflows` permission. An organization owner must
  accept that permission in the Mergify dashboard. Contributors can use the
  manual branch update below; requeueing without updating repeats the failure.
- **Fork cannot be queued:** on a personal-account fork containing workflows,
  GitHub offers **Allow edits and access to secrets by maintainers**. Enabling
  it lets maintainers update the branch, including workflows, which can expose
  fork secrets and allow access to other branches. This is optional; if you
  leave it off, update the branch yourself after a dequeue. See
  [GitHub's explanation of fork permissions][fork-permissions].

- **Conflicting `PR Gate` results:** a successful publisher check does not
  necessarily supersede a failed native Actions check on the same head. Inspect
  both `filter=all` and `filter=latest`, the check suites, and GitHub's required
  flags rather than choosing the highest check ID. From a trusted checkout,
  collect a read-only diagnostic with explicit identities:

  ```bash
  GITHUB_REPOSITORY=vllm-project/semantic-router python3 tools/ci/pr_ci_status.py \
    --diagnose --pr <number> --head <full-head-sha> \
    --run-id <replacement-run-id> --attempt <replacement-attempt>
  ```

  This command reports evidence; it does not update checks, authorize CI, or
  requeue the PR. Unavailable requiredness or provenance is unknown, not proof
  of a recoverable failure. Save the diagnostic and the queue's refusal before
  recovery. Do not rerun a cancelled sibling or repeatedly requeue the same
  head to try to erase a required failure.

  The diagnostic separates successful qualification from check visibility,
  suite conclusions, and the commit rollup. A required green publisher Gate
  in an unsuccessful suite reports `suite_mismatch`; an unsuccessful rollup
  reports `rollup_blocked`. A successful sibling suite is valid even when its
  ID differs from the qualification run's suite. Missing or changing evidence
  cannot establish a healthy state. These reports never authorize cleanup or
  claim that GitHub's final merge evaluation will succeed.

  Any fresh-head recovery needs the author's or maintainer's explicit consent
  and confirmation that the PR is no longer queued. Use a normal merge from
  upstream `main` or **Update branch**, not a default rebase/force-push. Confirm
  that the head actually changed, the new Plan matches the current head/base/
  merge revision, and affected qualification passes with fresh authorization
  where needed. Recheck required checks, valid approvals and resolved threads,
  then observe requeue/merge eligibility. A new green check alone is not proof
  of recovery. If no new head is produced or the new head is still refused,
  stop and retain the evidence; do not change native failures to success or
  neutral. This is a controlled recovery path, not a guarantee that every
  branch update resolves every check conflict.

- **Waiting Gate disappears after a Community rerun:** the trusted publisher
  can restore a verified current-attempt pending Gate without another branch
  push or manual Actions rerun. It keeps the check pending and preserves the
  existing `/ci run` guidance; it does not authorize CI, publish success, or
  replace a completed verdict. Recovery must confirm the replacement in the
  latest check set before retiring the original pending check. An uncertain
  write or visibility result stops repeated creation. Retain the qualification
  run/attempt and check IDs for Maintainer investigation of #5866.

To recover from a branch-update failure, merge upstream `main` into your PR
branch and push it, or use GitHub's **Update branch** button when available.

If that merge includes workflow changes, an HTTPS push using an OAuth token
or personal access token (classic) without the `workflow` scope can also be
refused. Use **Update branch**, push over SSH, or use GitHub's **Sync fork**
to update your fork's `main` before retrying the push. GitHub permits workflow
files without that scope when the same paths and contents already exist on
another branch in the fork. See [GitHub's scope documentation][oauth-scopes].

Once the checks required by the queue pass on the new head, the required
approvals still hold, and all review conversations are resolved, the rule
requeues the PR automatically.
The `@mergifyio queue` command and
**Requeue** checkbox require write permission by default; contributors do not
need them for this recovery.

[fork-permissions]: https://docs.github.com/en/pull-requests/how-tos/work-with-forks/allowing-changes-to-a-pull-request-branch-created-from-a-fork
[oauth-scopes]: https://docs.github.com/en/apps/oauth-apps/building-oauth-apps/scopes-for-oauth-apps
[review-conversations]: https://docs.github.com/en/pull-requests/how-tos/review-pull-requests/commenting-on-a-pull-request#resolving-conversations

## Repository map

| Path | Responsibility |
| --- | --- |
| `src/semantic-router/` | Go router, config, routing, APIs, and Envoy ExtProc service |
| `src/vllm-sr/` | Python CLI and local stack orchestration |
| `src/model-runtime/` | Model runtime that serves every classifier, embedding, and decision model |
| `config/` | Canonical reference, fragments, runtime examples, and Recipes |
| `dashboard/` | Web console frontend and management backend |
| `deploy/` | Helm, operator, Kubernetes, OpenShift, and local deployment assets |
| `e2e/` | End-to-end framework and profiles |
| `src/training/` | Training and evaluation utilities |
| `tools/` | Build, release, CI, smoke, and agent tooling |
| `website/` | Public documentation |

## Get help

Use the [documentation](https://vllm-sr.ai/), GitHub Discussions, or an issue
with a minimal reproduction. Security reports follow
[SECURITY.md](SECURITY.md), not the public issue tracker.

By contributing, you agree that your work is licensed under Apache 2.0.
