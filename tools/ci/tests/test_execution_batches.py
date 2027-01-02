"""Batched execution preserves source-bound contracts and actual dependencies."""

from __future__ import annotations

import copy
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/ci"))
from ci_plan import digest, display_dispatch, make_plan  # noqa: E402
from execution_batches import (  # noqa: E402
    e2e_batches,
    platform_batches,
    validate_execution_batch,
)
from run_platform_batch import run_batch, run_command  # noqa: E402

MODELS = "platform.models-cpu"


def platform_contracts() -> list[dict]:
    """The published-model contract and a compatible contract planned before it."""
    plan = make_plan([], source_sha="a" * 40, requested=(MODELS,))
    record = plan["verifications"][0]
    fixture = {**record, "id": "platform.fixture-cpu", "target": "test-fixture"}
    fixture["contract_sha256"] = digest(
        {key: value for key, value in fixture.items() if key != "contract_sha256"}
    )
    return [fixture, record]


class ExecutionBatchTests(unittest.TestCase):
    def test_timed_out_worker_command_cannot_leave_a_listener(self):
        command = (
            "import pathlib,socket,sys,time; "
            "s=socket.socket(); s.bind(('127.0.0.1',0)); s.listen(); "
            "pathlib.Path(sys.argv[1]).write_text(str(s.getsockname()[1])); time.sleep(60)"
        )
        with tempfile.TemporaryDirectory() as directory:
            port_file = Path(directory) / "port"
            with self.assertRaises(subprocess.TimeoutExpired):
                run_command(
                    [sys.executable, "-c", command, str(port_file)],
                    cwd=ROOT,
                    env=os.environ.copy(),
                    check=False,
                    timeout=1,
                )
            self.assertTrue(port_file.exists())
            with self.assertRaises(OSError):
                socket.create_connection(
                    ("127.0.0.1", int(port_file.read_text())), timeout=0.1
                )

    def test_completed_platform_command_cannot_leave_a_listener_for_the_next_contract(
        self,
    ):
        # Exiting the parent lets run_command kill the child. Wait for the
        # complete line, since the file can exist before the port is written.
        child = (
            "import pathlib,socket,sys,time; "
            "s=socket.socket(); s.bind(('127.0.0.1',0)); s.listen(); "
            "pathlib.Path(sys.argv[1]).write_text(str(s.getsockname()[1]) + '\\n'); "
            "time.sleep(60)"
        )
        parent = r"""
import pathlib, subprocess, sys, time

port = pathlib.Path(sys.argv[2])
subprocess.Popen([sys.executable, "-c", sys.argv[1], port])
deadline = time.monotonic() + 5
while time.monotonic() < deadline:
    if port.exists() and port.read_text().endswith("\n"):
        sys.exit(int(sys.argv[3]))
    time.sleep(0.01)
sys.exit(2)
"""
        for code, delayed in ((0, False), (1, False), (0, True), (1, True)):
            with tempfile.TemporaryDirectory() as directory, self.subTest(
                code=code, delayed=delayed
            ):
                port_file = Path(directory) / "port"
                if delayed:
                    # Model a writer paused between open and write without a sleep.
                    port_file.touch()
                result = run_command(
                    [sys.executable, "-c", parent, child, str(port_file), str(code)],
                    cwd=ROOT,
                    env=os.environ.copy(),
                    check=False,
                    timeout=10,
                )
                self.assertEqual(result.returncode, code)
                port = int(port_file.read_text())
                deadline = time.monotonic() + 2
                while True:
                    try:
                        connection = socket.create_connection(
                            ("127.0.0.1", port), timeout=0.1
                        )
                    except OSError:
                        break
                    connection.close()
                    if time.monotonic() >= deadline:
                        self.fail(
                            "completed platform contract left a live descendant listener"
                        )
                    time.sleep(0.01)

    def test_metadata_stages_use_the_same_contract_deadline(self):
        batch = make_plan([], source_sha="a" * 40, requested=(MODELS,))[
            "platform_batches"
        ][0]
        budgets = []

        def process(_command, **kwargs):
            budgets.append(kwargs["timeout"])
            return SimpleNamespace(returncode=0)

        with tempfile.TemporaryDirectory() as directory, patch(
            "run_platform_batch.time.monotonic", side_effect=[0, 10, 20, 30]
        ), patch(
            "run_platform_batch.actual_platform",
            return_value=batch["verifications"][0]["platform"],
        ):
            self.assertTrue(run_batch(batch, Path(directory), run=process))
        self.assertEqual(budgets, [7190, 7180, 7170])

    def test_platform_contracts_share_setup_and_keep_distinct_contracts(self):
        batches = platform_batches(platform_contracts())
        self.assertEqual(len(batches), 1)
        for batch in batches:
            validate_execution_batch(batch, "platform")
            self.assertEqual(batch["dispatch_job"], "platform")
            self.assertEqual(batch["runtime"], "model-runtime")
        self.assertEqual(len(batches[0]["verifications"]), 2)
        self.assertEqual(batches[0]["timeout_minutes"], 240)

    def test_e2e_profiles_preserve_all_contracts_once_with_bounded_cost(self):
        plan = make_plan([], source_sha="a" * 40, full=True)
        records = [row for row in plan["verifications"] if row["executor"] == "e2e"]
        self.assertLess(len(plan["e2e_batches"]), len(records))
        seen = []
        for batch in plan["e2e_batches"]:
            validate_execution_batch(batch, "e2e")
            self.assertLessEqual(batch["timeout_minutes"] + 30, 360)
            self.assertLessEqual(len(batch["verifications"]), 3)
            for record in batch["verifications"]:
                self.assertEqual(sorted(record["images"]), batch["images"])
                self.assertEqual(record["runtime"], batch["runtime"])
                seen.append(record["id"])
        self.assertEqual(sorted(seen), sorted(row["id"] for row in records))

    def test_extra_fixture_profiles_keep_unique_matrix_labels(self):
        plan = make_plan(
            [],
            source_sha="a" * 40,
            requested=("e2e.envoy-ai-gateway", "e2e.model-runtime"),
        )
        lane = [
            row for row in plan["e2e_batches"] if row["dispatch_job"] == "e2e-fixtures"
        ]
        labels = [row["display_name"] for row in lane]
        self.assertEqual(len(lane), 2)
        self.assertEqual(len(set(labels)), 2)
        self.assertTrue(any(label.endswith(" / model-runtime") for label in labels))
        display_dispatch(plan)

    def test_explicit_exclusive_profiles_get_separate_workers(self):
        plan = make_plan([], source_sha="a" * 40, requested=("e2e.envoy-ai-gateway",))
        # Presentation metadata does not decide packing policy.
        record = {
            **plan["verifications"][0],
            "batch_policy": "exclusive",
            "resource_class": "standard",
        }
        records = []
        for i in range(3):
            candidate = {**record, "id": f"e2e.model-{i}", "profile": f"model-{i}"}
            candidate["contract_sha256"] = digest(
                {
                    key: value
                    for key, value in candidate.items()
                    if key != "contract_sha256"
                }
            )
            records.append(candidate)
        batches = e2e_batches(records)
        self.assertEqual([len(row["verifications"]) for row in batches], [1, 1, 1])
        self.assertTrue(all("model-" not in row["display_name"] for row in batches))

    def test_standard_workers_obey_count_and_time_limits_deterministically(self):
        record = make_plan([], source_sha="a" * 40, requested=("e2e.standalone",))[
            "verifications"
        ][0]
        records = [
            {**record, "id": f"e2e.standard-{index}", "timeout_minutes": 90}
            for index in range(8)
        ]
        batches = e2e_batches(records)
        self.assertEqual([len(batch["verifications"]) for batch in batches], [3, 3, 2])
        self.assertEqual(batches, e2e_batches(list(reversed(records))))
        records = [{**row, "timeout_minutes": 140} for row in records[:2]]
        self.assertEqual(len(e2e_batches(records)), 2)
        for budget in (0, -1, 331):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                e2e_batches([{**record, "timeout_minutes": budget}])

    def test_tampered_duplicate_or_mixed_worker_contracts_are_rejected(self):
        original = platform_batches(platform_contracts())[0]
        variants = []
        changed = copy.deepcopy(original)
        changed["images"] = ["vllm-sr"]
        variants.append(changed)
        changed = copy.deepcopy(original)
        changed["verifications"] *= 2
        variants.append(changed)
        changed = copy.deepcopy(original)
        changed["verifications"][0]["target"] = "other"
        variants.append(changed)
        changed = copy.deepcopy(original)
        changed["timeout_minutes"] = 1
        variants.append(changed)
        for batch in variants:
            with self.assertRaises(ValueError):
                validate_execution_batch(batch, "platform")

    def test_platform_failure_does_not_hide_independent_contract_and_reports_stay_isolated(
        self,
    ):
        batches = platform_batches(platform_contracts())
        calls = []

        def process(command, **kwargs):
            calls.append((command, kwargs["env"]))
            if command[:2] == ["make", "test-fixture"]:
                return SimpleNamespace(returncode=1)
            if "--verification" in command:
                destination = Path(command[command.index("--output") + 1])
                destination.write_text("{}\n")
            return SimpleNamespace(returncode=0)

        with tempfile.TemporaryDirectory() as directory, patch(
            "run_platform_batch.actual_platform",
            return_value=batches[0]["verifications"][0]["platform"],
        ):
            self.assertEqual(len(batches), 1)
            self.assertFalse(
                run_batch(batches[0], Path(directory) / batches[0]["id"], run=process)
            )
            results = list(Path(directory).glob("*/results/*.json"))
            self.assertEqual([path.stem for path in results], [MODELS])
            make_envs = [env for command, env in calls if command[0] == "make"]
            self.assertEqual(len(make_envs), 2)
            self.assertNotEqual(
                make_envs[0]["MODEL_TEST_REPORT_DIR"],
                make_envs[1]["MODEL_TEST_REPORT_DIR"],
            )
            self.assertEqual(
                make_envs[0]["MODEL_TEST_MODELS_DIR"],
                make_envs[1]["MODEL_TEST_MODELS_DIR"],
            )


if __name__ == "__main__":
    unittest.main()
