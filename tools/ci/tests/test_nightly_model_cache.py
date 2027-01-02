"""Scheduled Nightly runs restore the model caches but never upload them (#9955)."""

import re
import unittest
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
CI = "./.github/workflows/ci.yml"
SCHEDULED = "github.event_name == 'schedule'"
NOT_SCHEDULED = "github.event_name != 'schedule'"
# The model cache of each Nightly job: workflow, job and cached directory.
MODEL_CACHES = (
    ("test-platform.yml", "contracts", "models/"),
    ("performance-test.yml", "component-benchmarks", ".cache/model-runtime"),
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


def runs_on(condition: str | None, event: str) -> bool:
    """Whether a step guarded by one event_name comparison runs for an event."""
    if condition is None:
        return True
    match = re.fullmatch(r"github\.event_name (==|!=) '([a-z_]+)'", condition.strip())
    if match is None:
        raise AssertionError(f"unexpected step condition: {condition!r}")
    operator, value = match.groups()
    return (event == value) == (operator == "==")


def cache_steps(steps: list[dict]) -> list[tuple[int, dict]]:
    return [
        (index, step)
        for index, step in enumerate(steps)
        if str(step.get("uses", "")).startswith("actions/cache")
    ]


class NightlyModelCacheTests(unittest.TestCase):
    def test_each_job_restores_on_schedule_and_saves_otherwise(self) -> None:
        for name, job, path in MODEL_CACHES:
            with self.subTest(workflow=name):
                steps = load(name)["jobs"][job]["steps"]
                caches = [
                    (index, step)
                    for index, step in cache_steps(steps)
                    if step["with"]["path"] == path
                ]
                self.assertEqual(len(caches), 2, caches)
                (saved_at, saved), (restored_at, restored) = caches

                self.assertEqual(saved["uses"], "actions/cache@v4")
                self.assertEqual(saved["if"], NOT_SCHEDULED)
                self.assertEqual(restored["uses"], "actions/cache/restore@v4")
                self.assertEqual(restored["if"], SCHEDULED)
                # The same models, found the same way, at the same point in the job.
                self.assertEqual(restored["with"], saved["with"])
                self.assertEqual(
                    restored.get("continue-on-error"), saved.get("continue-on-error")
                )
                self.assertEqual(restored_at, saved_at + 1)

    def test_exactly_one_cache_step_runs_and_only_a_scheduled_run_skips_the_save(
        self,
    ) -> None:
        events = ci_events()
        self.assertTrue({"schedule", "pull_request", "push"} <= events, events)
        for name, job, _ in MODEL_CACHES:
            steps = load(name)["jobs"][job]["steps"]
            for event in sorted(events):
                with self.subTest(workflow=name, event=event):
                    running = [
                        step
                        for _, step in cache_steps(steps)
                        if runs_on(step.get("if"), event)
                    ]
                    self.assertEqual(len(running), 1, running)
                    saves = running[0]["uses"] != "actions/cache/restore@v4"
                    self.assertEqual(saves, event != "schedule")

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
        for name, _, _ in MODEL_CACHES:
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
