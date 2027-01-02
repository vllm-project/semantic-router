from __future__ import annotations

import copy
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tools" / "ci"))

from manual_ci import MERGIFY_BOT_ID  # noqa: E402
from workflow_policy_validation import validate_main_latest  # noqa: E402

UPSTREAM = "vllm-project/semantic-router"
CHART = "deploy/helm/semantic-router"


def evaluate(expression: str, values: dict[str, object]) -> object:
    """Evaluate a GitHub expression of comparisons joined by && and ||."""
    python = expression.removeprefix("${{").removesuffix("}}").strip()
    for key, value in values.items():
        python = python.replace(key, repr(value))
    python = python.replace("&&", " and ").replace("||", " or ")
    return eval(python, {"__builtins__": {}}, {})


def git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        env={
            **os.environ,
            "GIT_AUTHOR_NAME": "ci",
            "GIT_AUTHOR_EMAIL": "ci@example.com",
            "GIT_COMMITTER_NAME": "ci",
            "GIT_COMMITTER_EMAIL": "ci@example.com",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
        },
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


class MainPublicationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.workflow = yaml.safe_load(
            (REPO_ROOT / ".github/workflows/main.yml").read_text(encoding="utf-8")
        )
        self.jobs = self.workflow["jobs"]

    def test_every_upstream_push_publishes_and_a_dispatch_qualifies_fully_first(
        self,
    ) -> None:
        call = self.jobs["ci"]["with"]
        for event, repository, ref, requested, publish, full in (
            ("push", UPSTREAM, "refs/heads/main", None, True, False),
            ("push", "fork/semantic-router", "refs/heads/main", None, False, False),
            ("workflow_dispatch", UPSTREAM, "refs/heads/main", True, True, True),
            ("workflow_dispatch", UPSTREAM, "refs/heads/main", False, False, False),
            ("workflow_dispatch", UPSTREAM, "refs/heads/feature", True, False, False),
        ):
            with self.subTest(event=event, repository=repository, ref=ref):
                values = {
                    "github.event_name": event,
                    "github.repository": repository,
                    "github.ref": ref,
                    "inputs.publish": requested,
                }
                self.assertEqual(bool(evaluate(call["publish"], values)), publish)
                self.assertEqual(bool(evaluate(call["full"], values)), full)

    def test_latest_moves_after_the_complete_image_set_one_run_at_a_time(
        self,
    ) -> None:
        self.assertNotIn("publish_latest", self.jobs["images"]["with"])
        latest = self.jobs["latest"]
        self.assertEqual(set(latest["needs"]), {"ci", "images"})
        self.assertIn("needs.images.result == 'success'", latest["if"])
        self.assertEqual(
            latest["concurrency"], {"group": "main-latest", "cancel-in-progress": False}
        )
        move = latest["steps"][-1]
        self.assertIn("tools/ci/latest_tags.py", move["run"])
        self.assertIn('--source "$GITHUB_SHA"', move["run"])
        self.assertEqual(
            move["env"]["IMAGES"], "${{ needs.ci.outputs.publish_images }}"
        )
        # The development CLI pins its own commit's images, never latest.
        self.assertEqual(set(self.jobs["pypi"]["needs"]), {"ci", "images"})
        workflow = SimpleNamespace(jobs=self.jobs)
        errors: list[str] = []
        validate_main_latest({"main.yml": workflow}, errors)
        self.assertEqual(errors, [])
        for name, change in (
            ("latest with the images", ("images", "with", "publish_latest", True)),
            ("before the images", ("latest", "needs", None, ["ci"])),
            ("a cancelled move", ("latest", "concurrency", "cancel-in-progress", True)),
            ("runs in parallel", ("latest", "concurrency", "group", "main-{0}")),
        ):
            with self.subTest(name):
                jobs = copy.deepcopy(self.jobs)
                job, field, key, value = change
                if key is None:
                    jobs[job][field] = value
                else:
                    jobs[job][field][key] = value
                errors = []
                validate_main_latest({"main.yml": SimpleNamespace(jobs=jobs)}, errors)
                self.assertEqual(len(errors), 1)


class DevelopmentChartTests(unittest.TestCase):
    def setUp(self) -> None:
        workflow = yaml.safe_load(
            (REPO_ROOT / ".github/workflows/helm-publish.yml").read_text(
                encoding="utf-8"
            )
        )
        self.jobs = workflow["jobs"]
        self.step = next(
            step
            for step in self.jobs["package"]["steps"]
            if step.get("id") == "current"
        )

    def test_packaging_ships_the_locked_dependency_charts(self) -> None:
        package = next(
            step
            for step in self.jobs["package"]["steps"]
            if step.get("id") == "package"
        )["run"]
        self.assertIn("helm package", package)
        self.assertNotIn("package -u", package)
        self.assertNotIn("dependency update", package)

    def test_publishes_only_the_chart_mains_head_carries(self) -> None:
        self.assertEqual(self.step["if"], "inputs.mode == 'main'")
        self.assertIn(
            "needs.package.outputs.current != 'false'", self.jobs["publish"]["if"]
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            upstream, work = root / "upstream", root / "work"
            upstream.mkdir()
            git(upstream, "init", "-q", "-b", "main")
            (upstream / CHART).mkdir(parents=True)
            (upstream / CHART / "values.yaml").write_text("replicas: 1\n")
            git(upstream, "add", "-A")
            git(upstream, "commit", "-q", "-m", "chart")
            git(root, "clone", "-q", "--depth=1", f"file://{upstream}", str(work))
            for change, current in (
                ("", "true"),
                ("README.md", "true"),
                (f"{CHART}/values.yaml", "false"),
            ):
                with self.subTest(newer_main_change=change):
                    if change:
                        (upstream / change).write_text(f"{change} changed\n")
                        git(upstream, "add", "-A")
                        git(upstream, "commit", "-q", "-m", change)
                    output = root / "output"
                    output.write_text("")
                    subprocess.run(
                        ["bash", "-e", "-c", self.step["run"]],
                        cwd=work,
                        env={
                            **os.environ,
                            "CHART_PATH": CHART,
                            "GITHUB_OUTPUT": str(output),
                            "GIT_CONFIG_GLOBAL": os.devnull,
                            "GIT_CONFIG_NOSYSTEM": "1",
                        },
                        check=True,
                        capture_output=True,
                    )
                    self.assertEqual(output.read_text(), f"current={current}\n")


# Every job that packages or renders the chart: workflow, job, checkout path.
CHART_DEPENDENCY_JOBS = (
    ("helm-publish.yml", "package", ""),
    ("security-scan.yml", "security", "pr-code/"),
    ("test-and-build.yml", "test-and-build", ""),
)


class ChartDependencyTests(unittest.TestCase):
    def test_chart_jobs_fetch_through_the_lock_keyed_cache_and_retries(self) -> None:
        for name, job, prefix in CHART_DEPENDENCY_JOBS:
            with self.subTest(workflow=name):
                steps = yaml.safe_load(
                    (REPO_ROOT / ".github/workflows" / name).read_text(encoding="utf-8")
                )["jobs"][job]["steps"]
                cache_at, cache = next(
                    (index, step)
                    for index, step in enumerate(steps)
                    if step.get("uses", "").startswith("actions/cache@")
                )
                self.assertEqual(cache["with"]["path"], f"{prefix}{CHART}/charts/*.tgz")
                self.assertEqual(
                    cache["with"]["key"],
                    f"helm-dependencies-${{{{ hashFiles('{prefix}{CHART}/Chart.lock') }}}}",
                )
                fetch_at, fetch = next(
                    (index, step)
                    for index, step in enumerate(steps)
                    if "HELM_DEPENDENCIES_CACHED" in step.get("env", {})
                )
                self.assertLess(cache_at, fetch_at)
                self.assertEqual(
                    fetch["env"]["HELM_DEPENDENCIES_CACHED"],
                    f"${{{{ steps.{cache['id']}.outputs.cache-hit }}}}",
                )
                self.assertRegex(
                    fetch["run"],
                    r"deploy/helm/fetch-dependencies\.sh|make helm-ci-(setup|validate)",
                )

    def test_make_fetches_through_the_retrying_script(self) -> None:
        helm_mk = (REPO_ROOT / "tools/make/helm.mk").read_text(encoding="utf-8")
        setup = helm_mk.split("\nhelm-ci-setup:\n", 1)[1].split("\n\n", 1)[0]
        self.assertIn("deploy/helm/fetch-dependencies.sh", setup)
        self.assertIn('HELM_DEPENDENCIES_CACHED="$(HELM_DEPENDENCIES_CACHED)"', setup)
        self.assertNotIn("helm dependency", setup)
        self.assertIn("\nhelm-package: helm-ci-setup\n", helm_mk)


class MainWorkflowContractTests(unittest.TestCase):
    def test_a_newer_push_cancels_neither_started_qualification_nor_publication(
        self,
    ) -> None:
        workflow = yaml.safe_load(
            (REPO_ROOT / ".github" / "workflows" / "main.yml").read_text(
                encoding="utf-8"
            )
        )

        self.assertNotIn(
            "concurrency",
            workflow,
            "a workflow-level group would cancel publications that started",
        )
        group = workflow["jobs"]["ci"]["concurrency"]["group"]
        expression = group.removeprefix("${{").removesuffix("}}").strip()
        for event, publish, attempt, expected in (
            ("push", None, "1", "main-push"),
            # Re-running a cancelled push must not cancel the newest push.
            ("push", None, "2", "main-7"),
            ("workflow_dispatch", False, "1", "main-7"),
            ("workflow_dispatch", True, "1", "main-publication"),
        ):
            with self.subTest(event=event, publish=publish, attempt=attempt):
                python = (
                    expression.replace("github.event_name", repr(event))
                    .replace("inputs.publish", repr(publish))
                    .replace("github.run_attempt", repr(attempt))
                    .replace("github.run_id", "'7'")
                    .replace("&&", " and ")
                    .replace("||", " or ")
                )
                actual = eval(
                    python,
                    {"__builtins__": {}},
                    {"format": lambda text, value: text.replace("{0}", value)},
                )
                self.assertEqual(actual, expected)
        # A push's qualification that started finishes and publishes its commit;
        # a newer push only replaces a waiting one. A newer publication dispatch
        # still cancels an older one's.
        cancel = workflow["jobs"]["ci"]["concurrency"]["cancel-in-progress"]
        cancel = cancel.removeprefix("${{").removesuffix("}}").strip()
        for event, expected in (("push", False), ("workflow_dispatch", True)):
            with self.subTest(event=event, cancel=cancel):
                python = cancel.replace("github.event_name", repr(event))
                self.assertIs(eval(python, {"__builtins__": {}}), expected)
        # Publication queues in groups of its own; a newer push cannot cancel it.
        for job in ("images", "latest", "helm", "pypi"):
            with self.subTest(job=job):
                concurrency = workflow["jobs"][job]["concurrency"]
                self.assertIs(concurrency["cancel-in-progress"], False)
                self.assertNotIn("main-push", concurrency["group"])
        errors: list[str] = []
        validate_main_latest(
            {"main.yml": SimpleNamespace(jobs=workflow["jobs"])}, errors
        )
        self.assertEqual(errors, [])
        jobs = copy.deepcopy(workflow["jobs"])
        jobs["pypi"]["concurrency"]["cancel-in-progress"] = True
        validate_main_latest({"main.yml": SimpleNamespace(jobs=jobs)}, errors)
        self.assertEqual(len(errors), 1)
        # The newest push checks the replaced commits' changes too.
        base = yaml.safe_load(
            (REPO_ROOT / ".github/workflows/ci-changes.yml").read_text(encoding="utf-8")
        )["jobs"]["plan"]["steps"]
        script = next(step for step in base if step.get("id") == "base")["run"]
        self.assertIn("tools/ci/main_push_base.py", script)

    def test_pypi_accepts_only_qualified_main_publication_or_stable_tag(self) -> None:
        workflow = yaml.safe_load(
            (REPO_ROOT / ".github/workflows/pypi-publish.yml").read_text()
        )
        condition = workflow["jobs"]["pypi"]["if"]
        # Evaluate the workflow's actual guard across publication boundaries.
        for event, ref, channel, prebuilt, allowed in (
            ("workflow_dispatch", "refs/heads/main", "dev", True, True),
            ("workflow_dispatch", "refs/heads/main", "dev", False, False),
            ("workflow_dispatch", "refs/heads/feature", "dev", True, False),
            ("push", "refs/heads/main", "dev", True, True),
            ("push", "refs/heads/main", "dev", False, False),
            ("push", "refs/heads/feature", "dev", True, False),
            ("pull_request", "refs/heads/main", "dev", True, False),
            ("push", "refs/tags/v0.5.0", "stable", True, True),
            ("workflow_dispatch", "refs/tags/v0.5.0", "stable", True, False),
        ):
            with self.subTest(event=event, ref=ref, channel=channel, prebuilt=prebuilt):
                expression = condition
                for key, value in {
                    "inputs.build-only": False,
                    "inputs.prebuilt-dist": prebuilt,
                    "inputs.channel": channel,
                    "needs.build.result": "success",
                    "github.repository": "vllm-project/semantic-router",
                    "github.event_name": event,
                    "github.ref": ref,
                }.items():
                    expression = expression.replace(key, repr(value))
                expression = expression.replace("&&", " and ").replace("||", " or ")
                expression = expression.replace("!", "not ")
                self.assertEqual(
                    eval(
                        expression,
                        {"__builtins__": {}},
                        {
                            "always": lambda: True,
                            "cancelled": lambda: False,
                            "failure": lambda: False,
                            "startsWith": lambda value, prefix: value.startswith(
                                prefix
                            ),
                        },
                    ),
                    allowed,
                )


class PullRequestGateContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.workflow = yaml.safe_load(
            (REPO_ROOT / ".github" / "workflows" / "pr.yml").read_text(encoding="utf-8")
        )
        self.gate = self.workflow["jobs"]["pr-gate"]

    def test_gates_reconcile_failures_but_stop_when_the_workflow_is_cancelled(
        self,
    ) -> None:
        for filename, job in (
            ("pr.yml", "pr-gate"),
            ("ci.yml", "gate"),
        ):
            with self.subTest(workflow=filename):
                workflow = yaml.safe_load(
                    (REPO_ROOT / ".github" / "workflows" / filename).read_text(
                        encoding="utf-8"
                    )
                )
                expression = (
                    workflow["jobs"][job]["if"]
                    .removeprefix("${{")
                    .removesuffix("}}")
                    .strip()
                    .replace("!", "not ")
                )
                for cancelled in (False, True):
                    for result in ("success", "failure", "skipped"):
                        with self.subTest(cancelled=cancelled, prerequisite=result):
                            allowed = eval(
                                expression,
                                {"__builtins__": {}},
                                {
                                    "always": lambda: True,
                                    "cancelled": lambda cancelled=cancelled: cancelled,
                                    "success": lambda result=result: result
                                    == "success",
                                    "failure": lambda result=result: result
                                    == "failure",
                                },
                            )
                            self.assertEqual(allowed, not cancelled)
        self.assertTrue(self.workflow["concurrency"]["cancel-in-progress"])

    def test_only_trusted_queue_drafts_run_full_qualification(self) -> None:
        self.assertEqual(
            self.gate["steps"][0]["env"]["EXPECTED_DRAFT"],
            self.workflow["jobs"]["ci"]["with"]["draft"],
        )
        self.assertEqual(
            " ".join(self.workflow["jobs"]["ci"]["with"]["draft"].split()),
            "${{ github.event.pull_request.draft"
            f" && !(github.event.pull_request.user.id == {MERGIFY_BOT_ID}"
            " && github.event.pull_request.user.login == 'mergify[bot]'"
            " && github.event.pull_request.user.type == 'Bot'"
            " && github.event.pull_request.head.repo.full_name == github.repository"
            " && startsWith(github.head_ref, 'mergify/merge-queue/')) }}",
        )

    def test_draft_never_uses_a_required_check_name(self) -> None:
        for publisher, draft, expected in (
            ("true", True, "Draft CI"),
            ("false", True, "Draft CI"),
            ("true", False, "CI Execution"),
            ("false", False, "PR Gate"),
        ):
            with self.subTest(publisher=publisher, draft=draft):
                name = evaluate(
                    self.gate["name"],
                    {
                        "fromJSON(needs.ci.outputs.plan || '{}').draft": draft,
                        "needs.ci.outputs.publisher_ready": publisher,
                    },
                )
                self.assertEqual(name, expected)

    def test_only_current_draft_evidence_can_defer_qualification(self) -> None:
        head, source = "a" * 40, "b" * 40
        identity = f"{head}:{source}:10:2"
        env = {
            **os.environ,
            "PR_HEAD_SHA": head,
            "GITHUB_SHA": source,
            "GITHUB_RUN_ID": "10",
            "GITHUB_RUN_ATTEMPT": "2",
            "RESULT": "success",
            "EXPECTED_DRAFT": "true",
            "DRAFT_PLAN": "true",
            "RECONCILED_DRAFT": identity,
            "RECONCILED_REVISION": "",
        }
        for strict in ("true", "false"):
            for overrides in (
                {},
                {"RECONCILED_DRAFT": ""},
                {"RECONCILED_DRAFT": f"{head}:{source}:10:1"},
                {"RECONCILED_DRAFT": f"{head}:{source}:11:2"},
                {"RECONCILED_DRAFT": f"{source}:{source}:10:2"},
                {"RECONCILED_DRAFT": f"{head}:{head}:10:2"},
                {"RECONCILED_REVISION": identity},
                {"EXPECTED_DRAFT": "false"},
                {"DRAFT_PLAN": "false"},
                {"DRAFT_PLAN": "null"},
                {"RESULT": "failure"},
                {"RESULT": "skipped"},
                {"RESULT": "cancelled"},
            ):
                with (
                    self.subTest(strict=strict, change=overrides),
                    tempfile.TemporaryDirectory() as directory,
                ):
                    summary = Path(directory) / "summary"
                    result = subprocess.run(
                        ["bash", "-e", "-c", self.gate["steps"][0]["run"]],
                        env={
                            **env,
                            "GITHUB_STEP_SUMMARY": str(summary),
                            "STRICT_CI_EXECUTION": strict,
                            **overrides,
                        },
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if overrides:
                        self.assertNotEqual(result.returncode, 0)
                    else:
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertIn("ready for review", summary.read_text().lower())

    def test_stable_gate_requires_current_reconciliation(self) -> None:
        step = self.gate["steps"][0]
        self.assertEqual(self.gate["needs"], "ci")
        self.assertEqual(
            step["env"]["DRAFT_PLAN"],
            "${{ toJSON(fromJSON(needs.ci.outputs.plan || '{}').draft) }}",
        )
        head, source = "a" * 40, "b" * 40
        reconciled = f"{head}:{source}:10:2"
        cases = (
            ("true", "false", "success", reconciled, 0),
            ("true", "false", "success", "", 1),  # No current Gate evidence.
            ("true", "true", "success", "", 1),  # Missing draft receipt.
            ("true", "false", "success", f"{head}:{source}:10:1", 1),
            ("true", "false", "success", f"{head}:{source}:11:2", 1),
            ("true", "false", "success", f"{source}:{source}:10:2", 1),
            ("true", "false", "success", f"{head}:{head}:10:2", 1),
            ("true", "false", "skipped", reconciled, 1),
            ("true", "false", "failure", reconciled, 1),
            ("true", "false", "cancelled", reconciled, 1),
            ("false", "true", "success", "", 1),  # No legacy draft receipt.
            ("false", "null", "success", "", 1),
            # The legacy PR Gate must also prove the current revision and attempt.
            ("false", "false", "success", reconciled, 0),
            ("false", "false", "success", "", 1),
            ("false", "false", "success", f"{head}:{source}:10:1", 1),
            ("false", "false", "success", f"{head}:{source}:11:2", 1),
            ("false", "false", "success", f"{source}:{source}:10:2", 1),
            ("false", "false", "success", f"{head}:{head}:10:2", 1),
            ("false", "false", "failure", "", 1),
        )
        for strict, draft_plan, result, revision, expected_exit in cases:
            with self.subTest(
                strict=strict,
                draft_plan=draft_plan,
                result=result,
                revision=revision,
            ):
                actual = subprocess.run(
                    ["bash", "-e", "-c", step["run"]],
                    env={
                        **os.environ,
                        "STRICT_CI_EXECUTION": strict,
                        "DRAFT_PLAN": draft_plan,
                        "EXPECTED_DRAFT": "true" if draft_plan == "true" else "false",
                        "RECONCILED_DRAFT": "",
                        "RESULT": result,
                        "PR_HEAD_SHA": head,
                        "GITHUB_SHA": source,
                        "GITHUB_RUN_ID": "10",
                        "GITHUB_RUN_ATTEMPT": "2",
                        "RECONCILED_REVISION": revision,
                    },
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(actual.returncode, expected_exit, actual.stderr)


if __name__ == "__main__":
    unittest.main()
