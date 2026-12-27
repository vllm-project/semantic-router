"""Tool suites can reuse test observations, never the current dependency checks."""

import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_component_batch as runner
import worker_reuse
from check_ci_gate import evaluate_gate
from ci_plan import component_batches, digest, make_plan
from ci_reuse import reuse_automatic_results
from execution_batches import scheduled_verifications
from test_ci_reuse import archive, plans, transport
from worker_handoff import RUN, TOOLS, handoff, inputs, producer

GROUPS = {
    "harness-tools": [
        "tools/ci/tests/test_ci.py::ci",
        "tools/agent/scripts/tests/test_cli.py::cli",
        "tools/test/services/tiny-model/test_smoke.py::smoke",
    ],
    "learning-tools": [
        "/checkout/" + p + "::case"
        for p in (
            "bench/test_agentic_routing_experiment.py",
            "tools/calibration/recipe/test_one.py",
            "tools/calibration/tuning/tests/test_two.py",
            "tools/calibration/systemone_auto/tests/test_three.py",
            "tools/recipe-lab/tests/test_four.py",
        )
    ],
}

TOOL_PATHS = ["tools/agent/domains.yaml"]


class ComponentReuseTests(unittest.TestCase):
    def test_previous_artifacts_alone_cannot_replace_tool_workers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, _, env, _, client = transport(root, TOOL_PATHS)
            reuse_automatic_results(plan, root / "reused", client=client, environ=env)
            scheduled = {r["id"] for r in scheduled_verifications(plan)}
            self.assertTrue(
                {"bench-tools", "recipes-site", "learning-tools", "harness-tools"}
                <= scheduled
            )
            self.assertFalse((root / "reused/workers").exists())

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        plan = plans(TOOL_PATHS)[0]
        self.records = {r["id"]: r for r in plan["verifications"]}
        self.producers = {}
        for name, groups in GROUPS.items():
            record = self.records[name]
            job = f"CI / Tests / Components ({record['display_name']}) / Execute Contracts"
            self.producers[name] = (
                job,
                f"ci-result-components-{name}",
                producer(record, groups),
            )
        self.enter_patch(patch.dict(os.environ, RUN))
        self.enter_patch(patch.object(worker_reuse, "INPUTS", self.root / "workers"))
        self.enter_patch(
            patch.object(worker_reuse, "actual_platform", return_value="linux/amd64")
        )
        self.enter_patch(
            patch.object(runner, "actual_platform", return_value="linux/amd64")
        )
        self.environment = worker_reuse.environment
        self.enter_patch(patch.object(worker_reuse, "environment", return_value=TOOLS))

    def enter_patch(self, obj):
        obj.start()
        self.addCleanup(obj.stop)

    def test_only_verified_successful_producers_get_worker_inputs(self):
        for options, expected in (
            ({}, set(GROUPS)),
            ({"failed": ["harness-tools"]}, {"learning-tools"}),
            ({"duplicate": "learning-tools"}, {"harness-tools"}),
            ({"authorized": False}, set()),
        ):
            with self.subTest(options=options):
                plan, hashes = handoff(self.root, TOOL_PATHS, self.producers, **options)
                self.assertEqual(set(json.loads(hashes)), expected)
                self.assertFalse(
                    set(GROUPS) & set(plan.get("reused_verification_ids", []))
                )
                self.assertTrue(
                    set(GROUPS) <= {r["id"] for r in scheduled_verifications(plan)}
                )
                for name in expected:
                    staged = self.root / "reused/workers" / (name + ".json")
                    self.assertEqual(
                        json.loads(staged.read_text()), self.producers[name][2]
                    )

    def run_workers(
        self, names, receipts, *, toolchain=TOOLS, fail="", tamper=False, added=False
    ):
        plan = make_plan(
            [],
            source_sha=self.records[names[0]]["source_sha"],
            base_sha="b" * 40,
            requested=tuple(names),
        )
        rows = plan["verifications"]
        for record in rows:
            record["batch_policy"] = "shared-components"
            record["contract_sha256"] = digest(
                {k: v for k, v in record.items() if k != "contract_sha256"}
            )
        (batch,) = component_batches(rows)
        plan["component_batches"] = [batch]
        plan["plan_sha256"] = digest(
            {k: v for k, v in plan.items() if k != "plan_sha256"}
        )
        staged = []
        for record in rows:
            if record["id"] in receipts:
                old = receipts[record["id"]]
                staged.append({**old, "contract_sha256": record["contract_sha256"]})
        hashes = inputs(self.root, staged)
        if tamper:
            (self.root / "workers" / (names[0] + ".json")).write_text("{}")
        calls = []

        def run(command, env, log, deadline):
            target = command[1]
            selected = None
            if "--collect-only" in env.get("PYTEST_ADDOPTS", ""):
                selected = (
                    GROUPS["learning-tools"][:1]
                    if target == "test-learning-tools"
                    else GROUPS["learning-tools"][1:]
                )
                target = "collect:" + target
            if "--discover-unittest" in command:
                target = "collect:" + command[-1]
                selected = [
                    entry
                    for entry in GROUPS["harness-tools"]
                    if entry.startswith(command[-1])
                ]
            calls.append(target)
            if target == fail or target.removeprefix("collect:") == fail:
                raise ValueError("fresh environment failed")
            if selected is not None:
                if added and selected[0] in [items[0] for items in GROUPS.values()]:
                    selected = [*selected, selected[0] + "_new"]
                with Path(env["CI_PYTHON_TEST_EVENTS"]).open("a") as stream:
                    for entry in selected:
                        print(
                            json.dumps({"kind": "expected", "id": entry}), file=stream
                        )
            elif target in {"harness-check", "test-learning-tools", "test-calibration"}:
                with Path(env["CI_PYTHON_TEST_EVENTS"]).open("a") as stream:
                    for item in (
                        {"kind": "expected", "id": target},
                        {"kind": "case", "id": target, "status": "passed"},
                    ):
                        print(json.dumps(item), file=stream)

        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"CI_WORKER_RECEIPTS": hashes}
        ), patch.object(
            runner.subprocess, "check_output", return_value=plan["source_sha"]
        ), patch.object(
            runner, "run_command", side_effect=run
        ), patch.object(
            worker_reuse, "environment", return_value=toolchain
        ):
            dest = Path(directory) / "results"
            passed = runner.run_batch(batch, dest)
            results = [
                json.loads(p.read_text()) for p in (dest / "results").glob("*.json")
            ]
        return passed, calls, results, plan

    def test_each_reuse_keeps_the_fresh_checks_and_gate_inventory(self):
        for name, targets in (
            (
                "harness-tools",
                [
                    "harness-check-static",
                    "collect:tools/ci/tests/",
                    "collect:tools/agent/scripts/tests/",
                    "collect:tools/test/services/tiny-model/",
                ],
            ),
            (
                "learning-tools",
                ["collect:test-learning-tools", "collect:test-calibration"],
            ),
        ):
            with self.subTest(name=name):
                old = {name: self.producers[name][2]}
                passed, calls, results, plan = self.run_workers([name], old)
                self.assertTrue(passed)
                self.assertCountEqual(calls, targets)
                self.assertEqual(results[0]["evidence"]["expected_cases"], GROUPS[name])
                self.assertEqual(results[0]["evidence"]["test_origin"]["attempt"], "1")
                self.assertTrue(evaluate_gate(plan, results).passed)
                self.assertFalse(evaluate_gate(plan, []).passed)
                self.assertFalse(evaluate_gate(plan, results + results).passed)
                passed, _, results, _ = self.run_workers(
                    [name], old, fail=targets[0].removeprefix("collect:")
                )
                self.assertFalse(passed)
                self.assertFalse(results)

    def test_case_name_cannot_substitute_for_a_missing_suite(self):
        name = "harness-tools"
        cases = [
            *GROUPS[name][:-1],
            "tools/ci/tests/test_other.py::test_input[tools/test/services/tiny-model/]",
        ]
        partial = producer(self.records[name], cases)
        ok, calls, _, _ = self.run_workers([name], {name: partial})
        self.assertTrue(ok)
        self.assertEqual(calls, ["harness-check"])

    def test_gate_rejects_a_pruned_transferred_inventory(self):
        name = "learning-tools"
        passed, _, results, plan = self.run_workers(
            [name], {name: self.producers[name][2]}
        )
        self.assertTrue(passed)
        evidence = results[0]["evidence"]
        for key in ("cases", "expected_cases", "discovered_cases"):
            evidence[key] = evidence[key][:-1]
        results[0]["evidence_sha256"] = digest(evidence)
        self.assertFalse(evaluate_gate(plan, results).passed)

    def test_mixed_batch_reuses_one_and_runs_the_other(self):
        name = "learning-tools"
        passed, calls, results, _ = self.run_workers(
            list(GROUPS), {name: self.producers[name][2]}
        )
        self.assertTrue(passed)
        self.assertCountEqual(
            calls,
            [
                "collect:test-learning-tools",
                "collect:test-calibration",
                "harness-check",
            ],
        )
        self.assertCountEqual([r["id"] for r in results], list(GROUPS))

    def test_newly_discovered_case_runs_the_whole_suite_with_clean_events(self):
        for name, fresh in (
            ("learning-tools", ["test-learning-tools", "test-calibration"]),
            ("harness-tools", ["harness-check"]),
        ):
            with self.subTest(name=name):
                passed, calls, results, _ = self.run_workers(
                    [name], {name: self.producers[name][2]}, added=True
                )
                self.assertTrue(passed)
                self.assertEqual(calls[-len(fresh) :], fresh)
                self.assertEqual(results[0]["evidence"]["expected_cases"], fresh)

    def test_unusable_evidence_runs_the_original_suite(self):
        name = "learning-tools"
        old = self.producers[name][2]
        partial = producer(self.records[name], GROUPS[name][:-1])
        for prior, opts in (
            (old, {"toolchain": "other"}),
            (old, {"fail": "collect:test-calibration"}),
            (old, {"tamper": True}),
            (partial, {}),
            ({**old, "result": "failed"}, {}),
        ):
            with self.subTest(opts=opts):
                ok, calls, _, _ = self.run_workers([name], {name: prior}, **opts)
                self.assertTrue(ok)
                self.assertIn("test-learning-tools", calls)
                self.assertIn("test-calibration", calls)

    def test_untrusted_origins_discovery_and_inventory_cannot_skip_tests(self):
        for field in (
            "no-discovery",
            "missing-case",
            "old-origin",
            "different-run",
            "local",
            "no-tools",
        ):
            with self.subTest(field=field):
                name = "harness-tools"
                prior = copy.deepcopy(self.producers[name][2])
                evidence = prior["evidence"]
                if field == "no-discovery":
                    del evidence["discovered_cases"]
                elif field == "missing-case":
                    evidence["cases"].pop()
                elif field == "old-origin":
                    evidence["test_origin"]["attempt"] = "0"
                elif field == "different-run":
                    evidence["test_origin"]["run"] = "12"
                elif field == "local":
                    prior["execution"]["runner_environment"] = "local"
                else:
                    evidence["test_origin"]["environment"] = ""
                prior["evidence_sha256"] = digest(evidence)
                ok, calls, _, _ = self.run_workers([name], {name: prior})
                self.assertTrue(ok)
                self.assertEqual(calls, ["harness-check"])

    def test_duplicate_physical_receipts_are_not_forwarded(self):
        name = "learning-tools"
        _, artifact, receipt = self.producers[name]
        _, hashes = handoff(
            self.root,
            TOOL_PATHS,
            self.producers,
            extra={artifact: archive({"more.json": receipt})},
        )
        self.assertEqual(set(json.loads(hashes)), {"harness-tools"})

    def test_preparation_is_not_skipped_by_an_unusable_plan(self):
        name = "learning-tools"
        passed, _, results, plan = self.run_workers(
            [name], {name: self.producers[name][2]}
        )
        self.assertTrue(passed)
        plan["reused_verification_ids"] = [name]
        plan["plan_sha256"] = digest(
            {k: v for k, v in plan.items() if k != "plan_sha256"}
        )
        self.assertTrue(
            any(
                "fresh checks" in error for error in evaluate_gate(plan, results).errors
            )
        )

    def test_worker_image_and_installed_versions_are_part_of_the_match(self):
        with patch.object(
            worker_reuse.subprocess, "check_output", return_value="stable"
        ), patch.object(worker_reuse, "distributions", return_value=[]), patch.dict(
            os.environ, {"ImageOS": "ubuntu24", "ImageVersion": "image-1"}
        ):
            fingerprint = self.environment()
            self.assertTrue(fingerprint)
            with patch.dict(os.environ, {"ImageVersion": "image-2"}):
                self.assertNotEqual(fingerprint, self.environment())
            with patch.dict(os.environ, {"ImageVersion": ""}):
                self.assertIsNone(self.environment())
            with patch.object(
                worker_reuse.subprocess, "check_output", side_effect=OSError("missing")
            ):
                self.assertIsNone(self.environment())
