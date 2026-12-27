"""Check the cache boundaries of the shared setup-go-ci action."""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
ACTION = "./.github/actions/setup-go-ci"
BATCH_ID = "${{ fromJSON(inputs.batch).id }}"
SUMS = (
    "src/semantic-router/go.sum",
    "deploy/operator/go.sum",
    "dashboard/backend/go.sum",
    "e2e/go.sum",
    "perf/go.sum",
)


def file_hash(contents):
    """setup-go v5 combines the individual file digests, excluding filenames."""
    hashes = (hashlib.sha256(data).digest() for data in contents)
    return hashlib.sha256(b"".join(hashes)).hexdigest()


class GoCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.action = yaml.safe_load((ROOT / ACTION / "action.yml").read_text())
        cls.steps = cls.action["runs"]["steps"]
        cls.calls = []
        for path in sorted((ROOT / ".github/workflows").glob("*.y*ml")):
            jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
            for job_id, job in jobs.items():
                for step in job.get("steps", []):
                    if step.get("uses") == ACTION:
                        cls.calls.append((path.name, job_id, step.get("with", {}), job))

    def test_each_workload_owns_a_separate_cache(self):
        self.assertCountEqual(
            [name for name, *_ in self.calls],
            [
                "check-generated.yml",
                "dashboard-test.yml",
                "operator-source.yml",
                "pre-commit.yml",
                "recipe-conformance.yml",
                "test-and-build.yml",
                "test-storage.yml",
                "test-tools.yml",
            ],
        )
        scopes = set()
        for name, job_id, inputs, _ in self.calls:
            with self.subTest(workflow=name):
                if name == "operator-source.yml":
                    self.assertEqual(
                        inputs, {"cache-dependency-path": "deploy/operator/go.sum"}
                    )
                    continue
                self.assertNotIn("cache-dependency-path", inputs)
                if name != "pre-commit.yml":
                    self.assertNotIn("cache", inputs)
                if name == "recipe-conformance.yml":
                    self.assertEqual(inputs, {})
                    self.assertEqual(job_id, "inventory")
                else:
                    self.assertTrue(inputs.get("cache-scope"))
                scope = inputs.get("cache-scope") or job_id
                if name == "test-tools.yml":
                    self.assertEqual(scope, f"tools-{BATCH_ID}")
                else:
                    self.assertRegex(scope, r"^[a-z][a-z-]+$")
                    self.assertFalse(scope.startswith("tools-"))
                self.assertNotIn(scope, scopes)
                scopes.add(scope)

    def test_setup_go_is_the_only_go_cache_owner(self):
        scope, setup, cleanup = self.steps
        self.assertEqual(scope["id"], "scope")
        self.assertEqual(
            scope["if"],
            "inputs.cache == 'true' && (inputs.cache-scope != '' || inputs.cache-dependency-path == '')",
        )
        self.assertEqual(scope["env"]["CACHE_SCOPE"], "${{ inputs.cache-scope }}")
        self.assertEqual(cleanup["if"], "always() && steps.scope.outputs.path != ''")
        self.assertEqual(cleanup["env"]["MARKER"], "${{ steps.scope.outputs.path }}")
        self.assertEqual(setup["uses"], "actions/setup-go@v5")
        self.assertEqual(setup["with"]["go-version"], "1.25")
        self.assertEqual(setup["with"]["cache"], "${{ inputs.cache }}")
        inputs = self.action["inputs"]
        self.assertEqual(inputs["cache"]["default"], "true")
        self.assertEqual(inputs["cache-scope"]["default"], "")
        self.assertEqual(inputs["cache-dependency-path"]["default"], "")
        self.assertEqual(setup["env"]["DEFAULT_GO_SUMS"].splitlines(), list(SUMS))
        self.assertEqual(
            setup["with"]["cache-dependency-path"].splitlines(),
            [
                "${{ inputs.cache-dependency-path || env.DEFAULT_GO_SUMS }}",
                "${{ steps.scope.outputs.path }}",
            ],
        )
        for name, _, _, job in self.calls:
            with self.subTest(workflow=name):
                for step in job["steps"]:
                    uses = step.get("uses", "")
                    self.assertFalse(uses.startswith("actions/setup-go@"))
                    if uses.startswith("actions/cache"):
                        self.assertNotIn("go/pkg/mod", step["with"]["path"])
                        self.assertNotIn("go-build", step["with"]["path"])

    def scope_file(self, workload, job_id):
        scope, _, cleanup = self.steps
        with tempfile.TemporaryDirectory(prefix="go cache ") as directory:
            root = Path(directory).resolve()
            output = root / "outputs"
            env = {
                "PATH": os.defpath,
                "GITHUB_WORKSPACE": str(root),
                "GITHUB_OUTPUT": str(output),
                "GITHUB_JOB": job_id,
                "CACHE_SCOPE": workload,
            }
            subprocess.run(
                ["bash", "-euc", scope["run"]], cwd=root, env=env, check=True
            )
            marker = Path(output.read_text().strip().removeprefix("path="))
            # The Actions glob library silently ignores files outside the workspace.
            self.assertEqual(marker.parent, root)
            contents = marker.read_bytes()
            subprocess.run(
                ["bash", "-euc", cleanup["run"]],
                cwd=root,
                env={**env, "MARKER": str(marker)},
                check=True,
            )
            self.assertFalse(marker.exists())
            return contents

    @unittest.skipUnless(os.name == "posix", "The composite runs Bash on Linux")
    def test_default_scope_uses_the_job_id_and_respects_an_override(self):
        self.assertEqual(self.scope_file("", "inventory"), b"inventory\n")
        self.assertEqual(self.scope_file("", "other-job"), b"other-job\n")
        self.assertEqual(
            self.scope_file("source-checks", "quality"), b"source-checks\n"
        )

    def workload_scopes(self):
        for name, job_id, inputs, _ in self.calls:
            if name == "test-tools.yml":
                for batch in ("e2e-unit", "mock-provider"):
                    yield inputs["cache-scope"].replace(BATCH_ID, batch), job_id
            elif "cache-dependency-path" not in inputs:
                yield inputs.get("cache-scope", ""), job_id

    @unittest.skipUnless(os.name == "posix", "The composite runs Bash on Linux")
    def test_cache_keys_survive_reruns_and_change_with_each_dependency(self):
        sums = [(ROOT / path).read_bytes() for path in SUMS]
        keys = {file_hash(sums)}
        for scope, job_id in self.workload_scopes():
            marker = self.scope_file(scope, job_id)
            self.assertEqual(marker, f"{scope or job_id}\n".encode())
            key = file_hash([*sums, marker])
            self.assertNotIn(key, keys, scope or job_id)
            keys.add(key)
            self.assertEqual(file_hash([*sums, self.scope_file(scope, job_id)]), key)
            for i, path in enumerate(SUMS):
                with self.subTest(scope=scope or job_id, changed=path):
                    changed = sums.copy()
                    changed[i] += b"\n"
                    self.assertNotEqual(file_hash([*changed, marker]), key)
