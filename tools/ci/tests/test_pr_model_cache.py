"""Ordinary PRs may restore pinned models without uploading the large directories."""

import re
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = ROOT / ".github/workflows"
POLICY = "model-cache-restore-only"
CACHES = (
    ("platform", "test-platform.yml", "contracts", "models/"),
    (
        "performance",
        "performance-test.yml",
        "component-benchmarks",
        ".cache/model-runtime",
    ),
)


def load(filename: str) -> dict:
    return yaml.safe_load((WORKFLOWS / filename).read_text(encoding="utf-8"))


def cache_steps(job: dict, path: str) -> list[dict]:
    return [
        step
        for step in job["steps"]
        if step.get("uses", "").startswith("actions/cache")
        and step["with"]["path"] == path
    ]


class PullRequestModelCacheTests(unittest.TestCase):
    def test_workers_default_to_the_existing_cache_policy(self):
        for _, filename, _, _ in CACHES:
            with self.subTest(workflow=filename):
                workflow = load(filename)
                events = workflow.get("on", workflow.get(True))
                self.assertEqual(
                    events["workflow_call"]["inputs"][POLICY],
                    {"type": "boolean", "default": False},
                )

    def test_ordinary_prs_and_scheduled_runs_skip_cache_uploads(self):
        # A branch prefix alone cannot identify a Mergify queue PR.
        draft = " ".join(load("pr.yml")["jobs"]["ci"]["with"]["draft"].split())
        jobs = load("ci.yml")["jobs"]
        for caller, filename, name, path in CACHES:
            self.assertEqual(jobs[caller]["uses"], f"./.github/workflows/{filename}")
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
            caches = cache_steps(load(filename)["jobs"][name], path)
            for event, queue, expected in (
                ("pull_request", False, "actions/cache/restore@v4"),
                ("pull_request", True, "actions/cache@v4"),
                ("merge_group", False, "actions/cache@v4"),
                ("push", False, "actions/cache@v4"),
                ("schedule", False, "actions/cache/restore@v4"),
                ("workflow_dispatch", False, "actions/cache@v4"),
                ("release", False, "actions/cache@v4"),
            ):
                with self.subTest(workflow=filename, event=event, queue=queue):
                    restore = event == scheduled or (event == pr and not queue)
                    enabled = {
                        None: True,
                        "inputs.model-cache-restore-only": restore,
                        "${{ !inputs.model-cache-restore-only }}": not restore,
                    }
                    active = [step for step in caches if enabled[step.get("if")]]
                    self.assertEqual([s["uses"] for s in active], [expected])

    def test_cache_lookup_and_failure_policy_are_independent_of_uploads(self):
        for _, filename, name, path in CACHES:
            with self.subTest(workflow=filename):
                job = load(filename)["jobs"][name]
                caches = cache_steps(job, path)
                self.assertEqual(len(caches), 2)
                save, restore = caches
                self.assertEqual(restore["with"], save["with"])
                self.assertIn("hashFiles(", restore["with"]["key"])
                self.assertTrue(restore["with"]["restore-keys"].strip())
                self.assertEqual(
                    restore.get("continue-on-error"), save.get("continue-on-error")
                )
                steps = job["steps"]
                self.assertEqual(steps.index(restore), steps.index(save) + 1)
                install = steps[steps.index(restore) + 1]
                self.assertIn("model-runtime-install", install["run"])
                self.assertNotIn("if", install)

    def test_platform_contracts_run_on_both_hits_and_misses(self):
        steps = load("test-platform.yml")["jobs"]["contracts"]["steps"]
        (run,) = (s for s in steps if "run_platform_batch.py" in s.get("run", ""))
        self.assertNotIn("if", run)

    def test_base_and_current_benchmarks_share_the_restored_directory(self):
        job = load("performance-test.yml")["jobs"]["component-benchmarks"]
        cache = "VLLM_SRUN_CACHE_DIR"
        self.assertEqual(
            job["env"][cache], "${{ github.workspace }}/.cache/model-runtime"
        )
        for command in ("make perf-model-baseline", "make perf-bench-quick"):
            with self.subTest(command=command):
                (step,) = (s for s in job["steps"] if command in s.get("run", ""))
                self.assertNotIn(cache, step.get("env", {}))
                self.assertNotIn("if", step)
