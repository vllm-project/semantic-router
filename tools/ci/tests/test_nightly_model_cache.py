"""Scheduled Nightly runs and ordinary PRs restore models without uploading (#9955, #10290)."""

import re
import unittest
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
CI = "./.github/workflows/ci.yml"
POLICY = "model-cache-restore-only"
# Caller in ci.yml, reusable workflow, worker job and cached directory.
MODEL_CACHES = (
    ("platform", "test-platform.yml", "contracts", "models/"),
    (
        "performance",
        "performance-test.yml",
        "component-benchmarks",
        ".cache/model-runtime",
    ),
)


def load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def triggers(workflow: dict) -> set[str]:
    # PyYAML reads the bare key `on` as True.
    found = workflow.get("on", workflow.get(True))
    return {found} if isinstance(found, str) else set(found)


def ci_callers() -> dict[str, set[str]]:
    """The triggers of every workflow whose jobs call ci.yml."""
    callers = {}
    for path in sorted(WORKFLOWS.glob("*.yml")):
        workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
        if any(job.get("uses") == CI for job in workflow["jobs"].values()):
            callers[path.name] = triggers(workflow)
    return callers


def ci_events() -> set[str]:
    """Every event that can start a run of ci.yml and so of these jobs.

    github.event_name in a called workflow is the event of the run that
    called it, so these are the values the cache conditions can see.
    """
    events = triggers(load("ci.yml")) - {"workflow_call"}
    for caller in ci_callers().values():
        events |= caller
    return events


def cache_steps(steps: list[dict]) -> list[tuple[int, dict]]:
    return [
        (index, step)
        for index, step in enumerate(steps)
        if str(step.get("uses", "")).startswith("actions/cache")
    ]


class NightlyModelCacheTests(unittest.TestCase):
    def test_workers_use_complementary_steps_with_the_same_lookup(self) -> None:
        for _, name, job, path in MODEL_CACHES:
            with self.subTest(workflow=name):
                workflow = load(name)
                events = workflow.get("on", workflow.get(True))
                self.assertEqual(
                    events["workflow_call"]["inputs"][POLICY],
                    {"type": "boolean", "default": False},
                )
                steps = workflow["jobs"][job]["steps"]
                caches = [
                    (index, step)
                    for index, step in cache_steps(steps)
                    if step["with"]["path"] == path
                ]
                self.assertEqual(len(caches), 2, caches)
                (saved_at, saved), (restored_at, restored) = caches

                self.assertEqual(saved["uses"], "actions/cache@v4")
                self.assertEqual(saved["if"], "${{ !inputs.model-cache-restore-only }}")
                self.assertEqual(restored["uses"], "actions/cache/restore@v4")
                self.assertEqual(restored["if"], "inputs.model-cache-restore-only")
                # The same models, found the same way, at the same point in the job.
                self.assertEqual(restored["with"], saved["with"])
                self.assertIn("hashFiles(", restored["with"]["key"])
                self.assertTrue(restored["with"]["restore-keys"].strip())
                self.assertEqual(
                    restored.get("continue-on-error"), saved.get("continue-on-error")
                )
                self.assertEqual(restored_at, saved_at + 1)
                install = steps[restored_at + 1]
                self.assertIn("model-runtime-install", install["run"])
                self.assertNotIn("if", install)

    def test_only_scheduled_runs_and_ordinary_prs_skip_uploads(self) -> None:
        events = ci_events()
        self.assertTrue({"schedule", "pull_request", "push"} <= events, events)
        jobs = load("ci.yml")["jobs"]
        # Use the same trusted queue identity as the PR gate, not just a branch prefix.
        draft = " ".join(load("pr.yml")["jobs"]["ci"]["with"]["draft"].split())
        for caller, name, job, _ in MODEL_CACHES:
            self.assertEqual(jobs[caller]["uses"], f"./.github/workflows/{name}")
            policy = " ".join(jobs[caller]["with"][POLICY].split())
            match = re.fullmatch(
                r"\$\{\{ github\.event_name == '([a-z_]+)' \|\| "
                r"\(github\.event_name == '([a-z_]+)' && (!\(.+\))\) \}\}",
                policy,
            )
            self.assertIsNotNone(match, policy)
            scheduled, pr, queue_guard = match.groups()
            self.assertEqual(
                draft, "${{ github.event.pull_request.draft && " + queue_guard + " }}"
            )
            steps = load(name)["jobs"][job]["steps"]
            cases = [
                (event, False) for event in sorted(events | {"merge_group", "release"})
            ]
            cases.append(("pull_request", True))
            for event, queue in cases:
                with self.subTest(workflow=name, event=event, queue=queue):
                    restore = event == scheduled or (event == pr and not queue)
                    enabled = {
                        None: True,
                        "inputs.model-cache-restore-only": restore,
                        "${{ !inputs.model-cache-restore-only }}": not restore,
                    }
                    active = [
                        s["uses"] for _, s in cache_steps(steps) if enabled[s.get("if")]
                    ]
                    if event in {"schedule", "pull_request"} and not queue:
                        self.assertEqual(active, ["actions/cache/restore@v4"])
                    else:
                        self.assertEqual(active, ["actions/cache@v4"])

    def test_only_the_nightly_caller_of_ci_runs_on_a_schedule(self) -> None:
        callers = ci_callers()
        self.assertEqual(
            {name for name, on in callers.items() if "schedule" in on},
            {"nightly-build.yml"},
        )
        self.assertNotIn("schedule", triggers(load("ci.yml")))
        # A manual Nightly run keeps saving its caches.
        self.assertIn("workflow_dispatch", callers["nightly-build.yml"])

    def test_ci_is_the_only_caller_of_both_jobs(self) -> None:
        for _, name, _, _ in MODEL_CACHES:
            with self.subTest(workflow=name):
                callers = [
                    path.name
                    for path in sorted(WORKFLOWS.glob("*.yml"))
                    for job in yaml.safe_load(path.read_text(encoding="utf-8"))[
                        "jobs"
                    ].values()
                    if job.get("uses") == f"./.github/workflows/{name}"
                ]
                self.assertEqual(callers, ["ci.yml"])


if __name__ == "__main__":
    unittest.main()
