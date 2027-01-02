"""Dashboard reuse never replaces the worker or fresh production checks."""

import copy
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dashboard_reuse as dashboard
import worker_reuse
from check_ci_gate import evaluate_gate
from ci_plan import digest, make_plan
from ci_results import make_receipt
from ci_reuse import reuse_automatic_results
from execution_batches import scheduled_verifications
from test_ci_reuse import ENVIRONMENT, plans, transport
from worker_handoff import RUN, TOOLS, handoff, inputs, producer

GO = "github.com/vllm-project/semantic-router/dashboard/backend/api/TestRoutes"
IDS = [
    GO,
    "dashboard:vitest:1",
    "wasm:go-js-wasm:pkg/TestRun",
    "wasm:node-wasm:bind",
    "browser:suite::test",
]
JOB = "CI / Tests / Components / Dashboard / Application Contracts"


def package(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as stream:
        for name, data in files.items():
            stream.writestr(name, data)
    return buffer.getvalue()


class DashboardReuseTests(unittest.TestCase):
    def test_previous_artifacts_alone_cannot_replace_the_dashboard_job(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, _, env, _, client = transport(root)
            reuse_automatic_results(plan, root / "reused", client=client, environ=env)
            self.assertIn("dashboard", [r["id"] for r in scheduled_verifications(plan)])
            self.assertFalse((root / "reused/workers").exists())

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.inputs = self.root / "workers"
        self.report = self.root / "reports"
        self.source = self.root / "source"
        self.start_patch(patch.dict(os.environ, RUN))
        self.start_patch(
            patch.object(worker_reuse, "actual_platform", return_value="linux/amd64")
        )
        self.start_patch(patch.object(worker_reuse, "environment", return_value=TOOLS))
        self.start_patch(patch.object(worker_reuse, "INPUTS", self.inputs))
        self.plan = make_plan(
            [], source_sha="a" * 40, base_sha="b" * 40, requested=("dashboard",)
        )
        self.record = self.plan["verifications"][0]
        self.files = {name: ("original " + name).encode() for name in dashboard.REPORTS}
        for name, data in self.files.items():
            p = self.source / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        self.receipt = self.fresh(IDS)
        self.files["result.json"] = json.dumps(self.receipt).encode()

    def start_patch(self, obj):
        obj.start()
        self.addCleanup(obj.stop)

    def fresh(self, ids):
        evidence = producer(self.record, ids)["evidence"]
        del evidence["discovered_cases"], evidence["test_origin"]
        with patch.dict(os.environ, {"GITHUB_RUN_ATTEMPT": "1"}):
            dashboard.annotate(evidence, self.source)
        return make_receipt(
            self.record,
            evidence,
            source_sha=self.plan["source_sha"],
            execution_platform="linux/amd64",
            environ=ENVIRONMENT,
        )

    def stage(self, receipt=None, files=None):
        receipt = receipt or self.receipt
        os.environ["CI_WORKER_RECEIPTS"] = inputs(self.root, [receipt])
        (self.inputs / "dashboard.zip").write_bytes(package(files or self.files))

    def restore(self):
        return dashboard.restore(self.record, self.plan["source_sha"], self.report)

    def test_must_have_a_successful_dashboard_job_and_reports(self):
        before = plans()[0]
        self.record = next(v for v in before["verifications"] if v["id"] == "dashboard")
        self.receipt = self.fresh(IDS)
        self.files["result.json"] = json.dumps(self.receipt).encode()
        jobs = {"dashboard": (JOB, "ci-result-dashboard", self.receipt)}
        for options, available in (
            ({}, True),
            ({"failed": ["dashboard"]}, False),
            ({"duplicate": "dashboard"}, False),
            ({"authorized": False}, False),
            ({"extra": None}, False),
        ):
            with self.subTest(options=options):
                plan, hashes = handoff(
                    self.root,
                    None,
                    jobs,
                    **{
                        "extra": {"dashboard-framework-evidence": package(self.files)},
                        **options,
                    }
                )
                self.assertEqual("dashboard" in json.loads(hashes), available)
                self.assertIn(
                    "dashboard", [r["id"] for r in scheduled_verifications(plan)]
                )
                if available:
                    os.environ["CI_WORKER_RECEIPTS"] = hashes
                    with patch.object(
                        worker_reuse, "INPUTS", self.root / "reused/workers"
                    ):
                        self.assertTrue(self.restore())

    def test_only_offline_reports_are_restored_and_browser_must_run(self):
        self.stage()
        self.assertTrue(self.restore())
        for name in self.files:
            if name not in {"result.json", "browser.xml"}:
                self.assertEqual((self.report / name).read_bytes(), self.files[name])
        self.assertFalse((self.report / "browser.xml").exists())
        self.assertFalse((self.report / "result.json").exists())
        with patch.dict(
            os.environ,
            {
                "DASHBOARD_TEST_SOURCE": "1",
                "DASHBOARD_TEST_INVENTORY": digest(sorted(IDS)),
            },
        ):
            evidence = dict(self.receipt["evidence"])
            del evidence["test_origin"]
            dashboard.annotate(evidence, self.report)
        self.assertNotIn("test_origin", evidence)
        self.assertEqual(evidence["reused_dashboard_attempt"], "1")
        result = make_receipt(
            self.record,
            evidence,
            source_sha=self.plan["source_sha"],
            execution_platform="linux/amd64",
            environ=ENVIRONMENT,
        )
        self.assertTrue(evaluate_gate(self.plan, [result]).passed)
        self.assertFalse(evaluate_gate(self.plan, [result, result]).passed)
        self.assertFalse(evaluate_gate(self.plan, []).passed)

    def test_lost_reports_or_worker_drift_require_full_execution(self):
        for key in dashboard.REPORTS:
            with self.subTest(missing=key):
                self.stage(files={k: v for k, v in self.files.items() if k != key})
                self.assertFalse(self.restore())
        self.stage(files={**self.files, "frontend.json": b"changed"})
        self.assertFalse(self.restore())
        self.stage()
        with patch.object(worker_reuse, "environment", return_value="changed"):
            self.assertFalse(self.restore())
        for env in (
            {"GITHUB_RUN_ATTEMPT": "3"},
            {"GITHUB_RUN_ID": "91"},
            {"CI_WORKER_RECEIPTS": "{}"},
        ):
            with patch.dict(os.environ, env):
                self.assertFalse(self.restore())
        self.assertFalse(
            dashboard.restore(
                {**self.record, "inventory": "new"},
                self.plan["source_sha"],
                self.report,
            )
        )
        self.assertFalse(dashboard.restore(self.record, "b" * 40, self.report))
        (self.inputs / "dashboard.zip").write_bytes(b"truncated")
        self.assertFalse(self.restore())
        self.assertFalse(self.report.exists())

    def test_all_frameworks_must_be_present_and_successful(self):
        for removed in IDS:
            with self.subTest(removed=removed):
                prior = self.fresh([item for item in IDS if item != removed])
                self.assertNotIn("test_origin", prior["evidence"])
                self.stage(prior)
                self.assertFalse(self.restore())
        for status in ("skipped", "failed"):
            prior = copy.deepcopy(self.receipt)
            prior["evidence"]["cases"][0]["status"] = status
            prior["evidence_sha256"] = digest(prior["evidence"])
            self.stage(prior)
            self.assertFalse(self.restore())

    def test_skipping_a_complete_dashboard_worker_never_qualifies(self):
        plan = self.plan
        plan["reused_verification_ids"] = ["dashboard"]
        plan["plan_sha256"] = digest(
            {k: v for k, v in plan.items() if k != "plan_sha256"}
        )
        errors = evaluate_gate(plan, [self.receipt]).errors
        self.assertTrue(any("fresh checks" in error for error in errors))

    def test_changed_contract_and_missing_required_browser_results_fail_closed(self):
        self.stage()
        self.assertFalse(
            dashboard.restore(
                {**self.record, "contract_sha256": "d" * 64},
                self.plan["source_sha"],
                self.report,
            )
        )
        damaged = copy.deepcopy(self.receipt)
        evidence = damaged["evidence"]
        del evidence["test_origin"]
        evidence["reused_dashboard_attempt"] = "1"
        evidence["cases"].pop()
        evidence["expected_cases"].pop()
        damaged["evidence_sha256"] = digest(evidence)
        self.assertFalse(evaluate_gate(self.plan, [damaged]).passed)

    def test_one_missing_playwright_case_cannot_qualify_on_a_hit(self):
        expected = digest(sorted([*IDS, "browser:suite::another"]))
        partial = copy.deepcopy(self.receipt)
        evidence = partial["evidence"]
        del evidence["test_origin"]
        with patch.dict(
            os.environ,
            {"DASHBOARD_TEST_SOURCE": "1", "DASHBOARD_TEST_INVENTORY": expected},
        ), self.assertRaisesRegex(ValueError, "incomplete Dashboard"):
            dashboard.annotate(evidence, self.report)
        evidence.update(
            reused_dashboard_attempt="1", reused_dashboard_inventory=expected
        )
        partial["evidence_sha256"] = digest(evidence)
        self.assertFalse(evaluate_gate(self.plan, [partial]).passed)

    def test_workflow_keeps_build_browser_and_validation_on_hits(self):
        root = Path(__file__).resolve().parents[3]
        steps = yaml.safe_load(
            (root / ".github/workflows/dashboard-test.yml").read_text()
        )["jobs"]["dashboard-test"]["steps"]
        script = next(s["run"] for s in steps if "targets=(" in s.get("run", ""))
        self.assertIn("targets=(dashboard-check dashboard-test-wasm)", script)
        self.assertIn(
            "targets=(dashboard-lint dashboard-type-check dashboard-go-mod-tidy dashboard-build-wasm)",
            script,
        )
        self.assertIn(
            'make "${targets[@]}" dashboard-test-e2e-evaluation dashboard-build',
            script.split("fi\n")[-1],
        )
        install = next(s for s in steps if s.get("id") == "prior")
        self.assertIn("make vllm-sr-install-cli", install["run"])
        self.assertNotIn("continue-on-error", install)
        record = next(s for s in steps if "workflow_evidence.py" in s.get("run", ""))
        self.assertIn("--junit .agent-harness/dashboard/browser.xml", record["run"])
        self.assertEqual(
            record["env"]["DASHBOARD_TEST_INVENTORY"],
            "${{ steps.prior.outputs.inventory }}",
        )
        self.assertEqual(
            record["env"]["DASHBOARD_TEST_SOURCE"], "${{ steps.prior.outputs.attempt }}"
        )
