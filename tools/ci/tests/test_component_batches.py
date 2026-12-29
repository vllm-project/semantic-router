"""Worker batching preserves each selected contract's discovery and failure boundary."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/ci"))
import run_component_batch as runner  # noqa: E402
from check_ci_gate import evaluate_gate  # noqa: E402
from ci_plan import digest, github_outputs, make_plan  # noqa: E402
from execution_batches import component_batches, validate_component_batch  # noqa: E402
from validate_workflows import load_workflows  # noqa: E402

SHA = "a" * 40


class ComponentBatchTests(unittest.TestCase):
    def test_component_workers_have_bounded_inventory_and_reject_metadata_changes(self):
        row = make_plan([], source_sha=SHA, requested=("cli-unit",))["verifications"][0]
        row = {**row, "batch_policy": "shared-components"}
        workers = {"cli": {"display_name": "CLI", "go": False}}
        records = [{**row, "id": f"cli-{index}"} for index in range(9)]
        batches = component_batches(records, workers)
        self.assertEqual([len(batch["verifications"]) for batch in batches], [4, 4, 1])
        self.assertEqual(batches, component_batches(list(reversed(records)), workers))
        for batch in batches:
            validate_component_batch(batch, workers)
        changed = copy.deepcopy(batches[0])
        changed["job_timeout_minutes"] = 1
        with self.assertRaises(ValueError):
            validate_component_batch(changed, workers)

    def test_component_contracts_default_to_independent_workers_without_changing_selection(
        self,
    ):
        full = make_plan([], source_sha=SHA, full=True)
        batches = full["component_batches"]
        rows = [row for batch in batches for row in batch["verifications"]]
        selected = [row for row in full["verifications"] if row["executor"] == "tools"]
        self.assertEqual(len(batches), len(selected))
        for batch in batches:
            self.assertGreaterEqual(len(batch["verifications"]), 1)
            self.assertEqual(len(batch["verifications"]), 1)
        self.assertEqual(
            sorted(row["id"] for row in rows), sorted(row["id"] for row in selected)
        )
        self.assertTrue(
            all(
                len({row["worker"] for row in batch["verifications"]}) == 1
                for batch in batches
            )
        )
        self.assertEqual(json.loads(github_outputs(full)["component_batches"]), batches)
        for batch in batches:
            runner.validate_batch(batch)
        partial = make_plan([], source_sha=SHA, requested=("model-runtime", "training"))
        self.assertEqual(len(partial["component_batches"]), 2)
        self.assertTrue(
            all(
                len(batch["verifications"]) == 1
                for batch in partial["component_batches"]
            )
        )
        self.assertNotIn("generated_contracts", full["quality_context"])
        self.assertNotIn("soak", full["quality_context"])

    def test_each_contract_keeps_its_own_events_and_source_bound_receipt(self):
        passed, plan, receipts, raw, calls = self.run_contracts(
            ("onnx-artifacts", "training")
        )
        self.assertTrue(passed)
        self.assertEqual(
            {row["id"] for row in receipts}, {"onnx-artifacts", "training"}
        )
        self.assertTrue(evaluate_gate(plan, receipts).passed)
        event_paths = {
            env["CI_PYTHON_TEST_EVENTS"]
            for _, env in calls
            if "CI_PYTHON_TEST_EVENTS" in env
        }
        self.assertEqual(len(event_paths), 2)
        for row in receipts:
            self.assertEqual(row["source_sha"], SHA)
            self.assertEqual(len(row["evidence"]["cases"]), 1)
            self.assertIn(row["id"] + "/python-events.jsonl", raw)

    def test_real_subprocess_observers_do_not_leak_between_contracts(self):
        plan = make_plan(
            [], source_sha=SHA, requested=("harness-tools", "mock-provider")
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tools").mkdir()
            (root / "tools/ci").symlink_to(ROOT / "tools/ci", target_is_directory=True)
            (root / "bin").mkdir()
            executable = root / "bin/make"
            executable.write_text(
                f"#!{sys.executable}\n"
                "import unittest\n"
                "class ObservedContract(unittest.TestCase):\n"
                "    def test_actual_process(self): self.assertEqual(2 + 2, 4)\n"
                "result = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(ObservedContract))\n"
                "raise SystemExit(not result.wasSuccessful())\n"
            )
            executable.chmod(0o755)
            with patch.object(runner, "ROOT", root), patch.object(
                runner.subprocess, "check_output", return_value=SHA
            ), patch.object(
                runner, "actual_platform", return_value="linux/amd64"
            ), patch.dict(
                os.environ,
                {"PATH": str(root / "bin") + os.pathsep + os.environ["PATH"]},
            ), contextlib.redirect_stdout(
                io.StringIO()
            ):
                receipts = []
                for batch in plan["component_batches"]:
                    output = root / batch["id"]
                    self.assertTrue(runner.run_batch(batch, output))
                    receipts.extend(
                        json.loads(path.read_text())
                        for path in (output / "results").glob("*.json")
                    )
            self.assertTrue(evaluate_gate(plan, receipts).passed)
            self.assertEqual(len(receipts), 2)
            self.assertTrue(all(len(row["evidence"]["cases"]) == 1 for row in receipts))

    def test_evalscope_make_target_preserves_component_observers(self) -> None:
        batch: dict[str, Any] = make_plan(
            [], source_sha=SHA, requested=("bench-tools",)
        )["component_batches"][0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tools").mkdir()
            (root / "tools/ci").symlink_to(ROOT / "tools/ci", target_is_directory=True)
            test = root / "bench/router_flow/real_eval/test_evalscope_gpqa_contracts.py"
            test.parent.mkdir(parents=True)
            test.write_text(
                "import sys\n"
                "import python_test_evidence\n"
                "def test_observers_are_loaded() -> None:\n"
                "    assert 'sitecustomize' in sys.modules\n"
                "    assert python_test_evidence._UNITTEST_STATE['installed']\n"
            )
            command = [
                "make",
                "--no-print-directory",
                "-f",
                str(ROOT / "tools/make/tooling.mk"),
                "-o",
                "router-flow-evalscope-deps",
                "test-router-flow-evalscope",
                f"AGENT_PYTHON={sys.executable}",
                f"ROUTER_FLOW_EVALSCOPE_PYTHON={sys.executable}",
            ]
            output = root / "component"
            captured = io.StringIO()
            with (
                patch.object(runner, "ROOT", root),
                patch.object(runner.subprocess, "check_output", return_value=SHA),
                patch.object(runner, "actual_platform", return_value="linux/amd64"),
                patch.object(runner, "commands", return_value=[command]),
                contextlib.redirect_stdout(captured),
            ):
                passed: bool = runner.run_batch(batch=batch, output=output)
            self.assertTrue(passed, captured.getvalue())
            receipt: dict[str, Any] = json.loads(
                (output / "results/bench-tools.json").read_text()
            )
            self.assertEqual(len(receipt["evidence"]["cases"]), 1)
            self.assertEqual(receipt["evidence"]["cases"][0]["status"], "passed")

    def test_failed_command_does_not_hide_successful_sibling_or_write_receipt(self):
        passed, plan, receipts, raw, calls = self.run_contracts(
            ("onnx-artifacts", "training"), failure="onnx-artifact-test"
        )
        self.assertFalse(passed)
        self.assertEqual([row["id"] for row in receipts], ["training"])
        self.assertFalse(evaluate_gate(plan, receipts).passed)
        self.assertIn("onnx-artifacts/failure.txt", raw)
        self.assertEqual(
            [self.stage(command) for command, _ in calls],
            ["onnx-artifact-test", "torch", "training-deps", "test-training-contracts"],
        )

    def test_timeout_fails_only_its_contract_and_setup_uses_the_same_deadline(self):
        passed, _, receipts, raw, _ = self.run_contracts(
            ("onnx-artifacts", "training"),
            failure="onnx-artifact-test",
            timeout=True,
        )
        self.assertFalse(passed)
        self.assertEqual([row["id"] for row in receipts], ["training"])
        self.assertIn("timed out", raw["onnx-artifacts/failure.txt"])
        budgets = []
        with patch.object(runner.time, "monotonic", side_effect=[0, 10, 20, 30]):
            passed, _, _, _, _ = self.run_contracts(("training",), budgets=budgets)
        self.assertTrue(passed)
        self.assertEqual(budgets, [2690, 2680, 2670])

    def test_missing_skipped_or_wrong_source_evidence_cannot_qualify(self):
        for outcome in ("missing", "skipped", "failed", "wrong-source"):
            with self.subTest(outcome=outcome):
                passed, _, receipts, raw, _ = self.run_contracts(
                    ("cli-unit",), outcome=outcome
                )
                self.assertFalse(passed)
                self.assertEqual(receipts, [])
                self.assertIn("cli-unit/failure.txt", raw)

    def test_maintained_entrypoints_all_run_and_each_failure_propagates(self):
        stages = {
            "model-runtime": [
                "model-runtime-install",
                "model-runtime-test",
                "model-runtime-fresh-check",
            ],
            "learning-tools": ["test-learning-tools", "test-calibration"],
            "bench-tools": ["test-bench-tools"],
            "soak-tools": ["soak-test", "proxy-tests"],
            "mock-provider": ["test-provider-mocker"],
            "client-matrix": ["test-client-matrix"],
            "e2e-unit": ["test-e2e-unit"],
            "training": ["torch", "training-deps", "test-training-contracts"],
        }
        for identity, expected in stages.items():
            passed, _, receipts, _, calls = self.run_contracts((identity,))
            with self.subTest(identity=identity):
                self.assertTrue(passed)
                self.assertEqual(len(receipts), 1)
                self.assertEqual(
                    [self.stage(command) for command, _ in calls], expected
                )
            for index, failure in enumerate(expected):
                passed, _, receipts, _, calls = self.run_contracts(
                    (identity,), failure=failure
                )
                with self.subTest(identity=identity, failure=failure):
                    self.assertFalse(passed)
                    self.assertEqual(receipts, [])
                    self.assertEqual(
                        [self.stage(command) for command, _ in calls],
                        expected[: index + 1],
                    )

    def test_model_reuse_still_requires_a_successful_fresh_install(self):
        identity = ("model-runtime",)
        fresh = "model-runtime-fresh-check"
        with tempfile.TemporaryDirectory() as temp, patch.dict(
            os.environ,
            GITHUB_ACTIONS="true",
            CI_RUNNER_ENVIRONMENT="github-hosted",
            RUNNER_TEMP=temp,
        ):
            _, plan, original, _, calls = self.run_contracts(identity)
            full = ["model-runtime-install", "model-runtime-test", fresh]
            self.assertEqual([self.stage(cmd) for cmd, _ in calls], full)
            path = Path(temp) / "model-runtime-reuse/evidence.json"
            path.parent.mkdir()
            path.write_text(json.dumps(original[0]["evidence"]))
            os.environ["CI_MODEL_RUNTIME_RECEIPT_SHA256"] = digest(original[0])
            passed, _, receipts, raw, calls = self.run_contracts(identity)
            self.assertTrue(passed)
            self.assertEqual([self.stage(cmd) for cmd, _ in calls], [fresh])
            self.assertEqual(receipts, original)
            self.assertEqual(
                json.loads(raw["model-runtime/evidence.json"]), original[0]["evidence"]
            )
            self.assertNotIn("model-runtime/python-events.jsonl", raw)
            self.assertTrue(evaluate_gate(plan, receipts, require_actions=True).passed)
            passed, _, receipts, _, calls = self.run_contracts(identity, failure=fresh)
            self.assertFalse(passed)
            self.assertEqual([self.stage(cmd) for cmd, _ in calls], [fresh])
            self.assertEqual(receipts, [])
            self.assertFalse(evaluate_gate(plan, receipts, require_actions=True).passed)

    def test_missing_or_changed_model_input_runs_the_whole_contract(self):
        identity = ("model-runtime",)
        with tempfile.TemporaryDirectory() as temp, patch.dict(
            os.environ,
            GITHUB_ACTIONS="true",
            CI_RUNNER_ENVIRONMENT="github-hosted",
            RUNNER_TEMP=temp,
        ):
            _, _, (original,), _, _ = self.run_contracts(identity)
            path = Path(temp) / "model-runtime-reuse/evidence.json"
            path.parent.mkdir()
            os.environ["CI_MODEL_RUNTIME_RECEIPT_SHA256"] = digest(original)
            for value in (
                None,
                "invalid",
                "{}",
                json.dumps({**original["evidence"], "extra": True}),
            ):
                with self.subTest(value=value):
                    if value is not None:
                        path.write_text(value)
                    passed, _, receipts, _, calls = self.run_contracts(identity)
                    self.assertTrue(passed)
                    self.assertEqual(receipts, [original])
                    self.assertEqual(
                        [self.stage(cmd) for cmd, _ in calls],
                        [
                            "model-runtime-install",
                            "model-runtime-test",
                            "model-runtime-fresh-check",
                        ],
                    )

    def test_go_and_soak_reports_are_isolated_without_python_observer(self):
        passed, _, receipts, raw, calls = self.run_contracts(("e2e-unit", "soak-tools"))
        self.assertTrue(passed)
        self.assertEqual(len(receipts), 2)
        self.assertTrue(all("CI_PYTHON_TEST_EVENTS" not in env for _, env in calls))
        self.assertIn("e2e-unit/evidence.json", raw)
        self.assertIn("soak-tools/proxy.xml", raw)
        self.assertIn("soak-tools/inventory.jsonl", raw)
        self.assertEqual(
            len(
                next(row for row in receipts if row["id"] == "soak-tools")["evidence"][
                    "cases"
                ]
            ),
            2,
        )

    def test_tampered_or_duplicate_worker_contracts_are_rejected(self):
        batch = make_plan([], source_sha=SHA, requested=("cli-unit",))[
            "component_batches"
        ][0]
        for field, value in (("worker", "model"), ("target", "other-command")):
            changed = copy.deepcopy(batch)
            changed["verifications"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                runner.validate_batch(changed)
        batch["verifications"] *= 2
        with self.assertRaises(ValueError):
            runner.validate_batch(batch)
        with self.assertRaises(ValueError):
            runner.commands("arbitrary-target", Path("output"))

    def test_model_input_is_optional_and_separate_from_gate_receipts(self):
        errors = []
        workflows = load_workflows(errors)
        self.assertEqual(errors, [])
        planner = workflows["ci-changes.yml"].jobs["plan"]
        worker = workflows["test-tools.yml"].jobs["tests"]
        key = "model_runtime_receipt_sha256"
        self.assertIn(f"steps.plan.outputs.{key}", planner["outputs"][key])
        self.assertIn(
            f"needs.plan.outputs.{key}", workflows["ci.yml"].jobs["tools"]["with"][key]
        )
        upload = next(
            step for step in planner["steps"] if step.get("id") == "model_runtime"
        )
        download = next(
            step for step in worker["steps"] if step.get("id") == "model_runtime"
        )
        for step in (upload, download):
            self.assertTrue(step["continue-on-error"])
        self.assertIn(key, upload["if"])
        self.assertIn("model-runtime", download["if"])
        self.assertIn(key, download["if"])
        self.assertEqual(upload["with"]["name"], download["with"]["name"])
        self.assertIn("github.run_attempt", upload["with"]["name"])
        self.assertFalse(upload["with"]["name"].startswith("ci-result-"))
        self.assertTrue(
            upload["with"]["path"].endswith("/reused/model-runtime/evidence.json")
        )
        self.assertTrue(download["with"]["path"].endswith("/model-runtime-reuse"))
        execute = next(
            step
            for step in worker["steps"]
            if "run_component_batch.py" in step.get("run", "")
        )
        binding = execute["env"]["CI_MODEL_RUNTIME_RECEIPT_SHA256"]
        self.assertIn("steps.model_runtime.outcome == 'success'", binding)
        self.assertIn(f"inputs.{key}", binding)

    def test_workflow_preserves_result_uploads_and_gate_dependencies(
        self,
    ):
        data = yaml.safe_load((ROOT / ".github/workflows/test-tools.yml").read_text())
        job = data["jobs"]["tests"]
        self.assertEqual(job["name"], "Execute Contracts")
        go = next(
            step
            for step in job["steps"]
            if step.get("uses") == "./.github/actions/setup-go-ci"
        )
        self.assertEqual(go["if"], "fromJSON(inputs.batch).go")
        uploads = [
            step
            for step in job["steps"]
            if step.get("uses") == "actions/upload-artifact@v4"
        ]
        self.assertTrue(all(step["if"] == "always()" for step in uploads))
        self.assertTrue(uploads[0]["with"]["path"].endswith("/results/*.json"))
        parent = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())["jobs"]
        self.assertEqual(
            parent["tools"]["strategy"]["matrix"]["label"],
            "${{ fromJSON(needs.plan.outputs.worker_labels)['tools'] }}",
        )
        self.assertEqual(parent["gate"]["if"], "${{ !cancelled() }}")
        self.assertIn("tools", parent["gate"]["needs"])

    @staticmethod
    def stage(command):
        if command[0] == "make":
            return command[1]
        if "pip" in command:
            return "torch" if "torch==2.10.0" in command else "training-deps"
        return "proxy-tests"

    def run_contracts(
        self, identities, *, failure="", outcome="passed", timeout=False, budgets=None
    ):
        plan = make_plan([], source_sha=SHA, requested=identities)
        calls = []

        def process(command, *, env, stdout, **_kwargs):
            calls.append((command, env))
            if budgets is not None:
                budgets.append(_kwargs["timeout"])
            raw = Path(stdout.name).parent
            stage = self.stage(command)
            if stage == failure:
                if timeout:
                    raise subprocess.TimeoutExpired(command, _kwargs["timeout"])
                return subprocess.CompletedProcess(command, 37)
            if stage == "test-e2e-unit":
                (raw / "evidence.json").write_text(
                    json.dumps(
                        {
                            "runtime": "none",
                            "device": "none",
                            "platform": "linux/amd64",
                            "cases": [{"id": "TestFramework", "status": "passed"}],
                            "expected_cases": ["TestFramework"],
                        }
                    )
                )
            elif stage == "soak-test":
                (raw / "inventory.jsonl").write_text(
                    json.dumps({"Package": "soak", "Output": "TestSoak\n"}) + "\n"
                )
                (raw / "tests.jsonl").write_text(
                    json.dumps(
                        {"Package": "soak", "Test": "TestSoak", "Action": "pass"}
                    )
                    + "\n"
                )
            elif stage == "proxy-tests":
                (raw / "proxy.xml").write_text(
                    '<testsuite><testcase classname="proxy" name="test_fault"/></testsuite>'
                )
            elif "CI_PYTHON_TEST_EVENTS" in env and stage not in {
                "model-runtime-install",
                "model-runtime-fresh-check",
            }:
                events = [{"kind": "expected", "id": stage}]
                if outcome != "missing":
                    events.append(
                        {
                            "kind": "case",
                            "id": stage,
                            "status": (
                                "passed" if outcome == "wrong-source" else outcome
                            ),
                        }
                    )
                with Path(env["CI_PYTHON_TEST_EVENTS"]).open("a") as stream:
                    stream.write("\n".join(map(json.dumps, events)) + "\n")
            return subprocess.CompletedProcess(command, 0)

        with tempfile.TemporaryDirectory() as directory, patch.object(
            runner, "run_isolated_command", side_effect=process
        ), patch.object(
            runner.subprocess,
            "check_output",
            return_value="b" * 40 if outcome == "wrong-source" else SHA,
        ), patch.object(
            runner, "actual_platform", return_value="linux/amd64"
        ), contextlib.redirect_stdout(
            io.StringIO()
        ):
            outputs = [
                Path(directory) / batch["id"] for batch in plan["component_batches"]
            ]
            outcomes = [
                runner.run_batch(batch, output)
                for batch, output in zip(
                    plan["component_batches"], outputs, strict=True
                )
            ]
            passed = all(outcomes)
            receipts = [
                json.loads(path.read_text())
                for output in outputs
                for path in sorted((output / "results").glob("*.json"))
            ]
            raw = {
                path.relative_to(output / "raw").as_posix(): path.read_text()
                for output in outputs
                for path in (output / "raw").rglob("*")
                if path.is_file()
            }
            for batch, output in zip(plan["component_batches"], outputs, strict=True):
                with self.assertRaises(FileExistsError):
                    runner.run_batch(batch, output)
            return passed, plan, receipts, raw, calls


if __name__ == "__main__":
    unittest.main()
