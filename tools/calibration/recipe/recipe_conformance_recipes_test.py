"""Live conformance runs the routing recipes' composed bundles as bound configurations."""

import argparse
import importlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from threading import Barrier
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.response import addinfourl

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
conformance = importlib.import_module("recipe_conformance")
runtime = importlib.import_module("recipe_conformance_runtime")
sources = importlib.import_module("recipe_conformance_sources")
http = importlib.import_module("router_calibration_http")
recipe_bundles = importlib.import_module("recipe_bundle_testing")


class RoutingRecipeConformanceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = recipe_bundles.scratch_directory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.recipes_root = recipe_bundles.write_bundles(Path(cls.temporary.name))
        cls.name = recipe_bundles.bundle_name()
        bundle = cls.recipes_root / cls.name
        cls.config = conformance.load_yaml_mapping(bundle / "config.yaml")
        cls.manifest, probes = conformance.load_probe_manifest(bundle / "probes.yaml")
        cls.probes = conformance.bind_default_entrypoints(cls.config, probes)

    def test_prepare_runtime_writes_the_bundle_with_its_probe_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "runtime/config.yaml"
            args = argparse.Namespace(
                recipes_root=self.recipes_root, recipe=self.name, config=output
            )
            self.assertEqual(conformance.command_prepare_runtime(args), 0)
            self.assertEqual(
                yaml.safe_load(output.read_text()),
                runtime.with_runtime_preview_budget(self.config, self.manifest),
            )
            self.assertIn("providers", self.config)

    def test_prepare_runtime_refuses_a_bundle_that_binds_no_models(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "runtime/config.yaml"
            args = argparse.Namespace(
                recipes_root=self.recipes_root, recipe=self.name, config=output
            )
            with (
                patch.object(conformance, "is_portable_bundle", return_value=True),
                self.assertRaisesRegex(ValueError, "binds no models"),
            ):
                conformance.command_prepare_runtime(args)
            self.assertFalse(output.exists())

    def test_declared_auth_reaches_readiness_and_evaluation_transport(self):
        config = {
            "global": {
                "services": {
                    "management_api": {
                        "auth": {
                            "mode": "bearer",
                            "tokens": [
                                {"env": "VLLM_SR_CONFORMANCE_TOKEN", "role": "admin"}
                            ],
                        }
                    }
                }
            }
        }
        self.assertEqual(
            runtime.management_auth_bindings(config),
            [("VLLM_SR_CONFORMANCE_TOKEN", True)],
        )
        with (
            patch.dict("os.environ", {"VSR_MGMT_TOKEN": "test-token"}),
            patch("urllib.request.urlopen") as urlopen,
        ):
            response = urlopen.return_value.__enter__.return_value
            response.getcode.return_value = 200
            response.read.return_value = b"{}"
            http.http_json("POST", "http://localhost/api/v1/routing/preview", {})
            self.assertEqual(
                urlopen.call_args.args[0].get_header("Authorization"),
                "Bearer test-token",
            )
        reader = config["global"]["services"]["management_api"]["auth"]
        reader["roles"] = {"reader": ["config.read"]}
        reader["tokens"] = [{"env": "TOKEN", "role": "reader"}]
        with self.assertRaisesRegex(ValueError, "ready.read"):
            runtime.management_auth_bindings(config)

    def test_the_source_is_the_composed_routing_recipes(self):
        self.assertEqual(
            conformance.DEFAULT_RECIPE_ROOT,
            conformance.REPO_ROOT / sources.RECIPE_BUNDLES_SUBDIR,
        )
        self.assertEqual(
            [
                (source.name, source.recipes_root, source.report_subdir.as_posix())
                for source in sources.discover_recipe_sources(self.recipes_root)
            ],
            [("recipes", self.recipes_root, "recipes")],
        )

    def test_no_live_job_holds_more_than_forty_minutes_of_probes(self):
        # A probe takes 3 to 3.4 minutes per unit of cost on the slowest hosted runners,
        # and a job 7 to 11 more. evaluation.shards splits a recipe that needs longer.
        for recipe in conformance.discover_inventory(self.recipes_root):
            _, probes = conformance.load_probe_manifest(
                self.recipes_root / recipe.name / "probes.yaml"
            )
            costs = {
                probe.probe_id: sources.probe_cost(conformance.probe_text_bytes(probe))
                for probe in probes
            }
            shards = max(1, len(recipe.probe_shard_sizes))
            for shard in conformance.shard_probes(probes, shards):
                with self.subTest(recipe=recipe.name, shard=shard):
                    self.assertLessEqual(sum(costs[probe] for probe in shard), 9)

    def test_cpu_plan_runs_each_eligible_recipe_by_source(self):
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(
                recipes_root=self.recipes_root,
                output_dir=Path(directory),
                shards=None,
                github_output=None,
            )
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(conformance.command_plan_all(args), 0)
            matrix = json.loads(output.getvalue())["include"]
            inventories = conformance.cpu_sources(args)
            expected = {
                (item.source.name, recipe.name): (
                    sources.repo_relative_path(
                        item.source.recipes_root, conformance.REPO_ROOT
                    ),
                    item.source.report_subdir.as_posix(),
                    recipe,
                )
                for item in inventories
                for recipe in item.recipes
            }
            self.assertEqual(len({row["shard"] for row in matrix}), len(matrix))
            self.assertEqual(
                {(row["source"], row["recipes"]) for row in matrix}, set(expected)
            )
            for row in matrix:
                root, report_dir, recipe = expected[(row["source"], row["recipes"])]
                self.assertEqual(
                    (row["recipes_root"], row["report_dir"]), (root, report_dir)
                )
                if len(recipe.probe_shard_sizes) <= 1:
                    self.assertEqual(row["shard"], f"{row['source']}-{row['recipes']}")
                    self.assertEqual(row["variants"], recipe.variants)
            self.assertEqual({row["source"] for row in matrix}, {"recipes"})
            hardware = {
                recipe.name
                for recipe in conformance.discover_inventory(self.recipes_root)
                if recipe.required_devices
            }
            self.assertTrue(
                all(not hardware & set(row["recipes"].split(",")) for row in matrix)
            )
            receipt = json.loads(
                (
                    Path(directory)
                    / sources.RECIPES_REPORT_SUBDIR
                    / "cpu-eligibility.json"
                ).read_text()
            )
            self.assertEqual(
                {excluded["recipe"] for excluded in receipt["excluded"]}, hardware
            )

    def test_eval_rejects_zero_or_partial_probe_execution(self):
        total = len(self.probes)
        for count in (0, total - 1, total):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as directory:
                evaluation = {
                    "passed": True,
                    "matched": count,
                    "total": count,
                    "results": [
                        {"id": probe.probe_id, "model": probe.model}
                        for probe in self.probes[:count]
                    ],
                }
                args = argparse.Namespace(
                    recipes_root=self.recipes_root,
                    recipe=self.name,
                    output_dir=Path(directory),
                    runtime_config=None,
                    router_url="http://unused",
                    scope="policy",
                )
                with (
                    patch.object(
                        conformance, "evaluate_probes", return_value=evaluation
                    ),
                    patch.object(
                        conformance,
                        "evaluate_live_tag_policy",
                        return_value={"passed": True},
                    ),
                    patch.object(
                        conformance, "render_markdown_summary", return_value="summary"
                    ),
                    patch.object(
                        conformance,
                        "render_tag_acceptance_markdown",
                        return_value="tags",
                    ),
                    redirect_stdout(io.StringIO()),
                ):
                    result = conformance.command_eval(args)
                self.assertEqual(result, 0 if count == total else 1)
                receipt = json.loads(
                    (Path(directory) / self.name / "eval-report.json").read_text()
                )
                self.assertEqual(
                    receipt["evaluation"]["execution"]["complete"], count == total
                )

    def test_consolidation_fails_missing_partial_or_empty_results(self):
        total = len(self.probes)
        for count in (None, 0, total - 1, total):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "inventory.json").write_text(
                    json.dumps({"recipes": [{"name": self.name, "variants": total}]})
                )
                if count is not None:
                    (root / self.name).mkdir()
                    (root / self.name / "eval-report.json").write_text(
                        json.dumps(
                            {
                                "inventory": {"name": self.name},
                                "evaluation": {
                                    "passed": True,
                                    "matched": count,
                                    "total": count,
                                    "execution": {"complete": True},
                                },
                            }
                        )
                    )
                summary = conformance.build_consolidated_report(root)["summary"]
                self.assertEqual(summary["cpu_compatible_passed"], count == total)


class PreviewRecoveryTest(unittest.TestCase):
    """Drive the live evaluator with a virtual clock and a lagging Router."""

    def setUp(self):
        self.now = 0.0
        self.ready_at = 340.0
        self.first_seconds = 339
        self.inventory_status = 200
        self.wrong_route = None
        self.parallel = None
        self.posts = []
        self.reads = []
        self.deployment = {"provider": "model_runtime", "device": "cpu"}
        self.config = {
            "global": {
                "model_catalog": {
                    "system": {"decision_model": {"deployment": "reader"}},
                    "deployments": {"reader": self.deployment},
                }
            },
            "recipes": [{"name": "default", "decisions": [{"name": "direct"}]}],
        }
        self.manifest = {
            "evaluation": {"request_timeout_seconds": 1200, "concurrency": 1},
            "acceptance": {"min_probe_pass_rate": 100, "min_decision_pass_rate": 100},
        }

    def advance(self, seconds):
        self.now += seconds

    def request(self, req, timeout):
        self.assertEqual(req.get_header("Authorization"), "Bearer preview-token")
        if req.get_method() == "GET":
            self.assertEqual(
                req.full_url, "http://router/api/v1/inventory/model-runtime"
            )
            self.reads.append((self.now, timeout))
            if self.inventory_status != HTTPStatus.OK:
                raise HTTPError(
                    req.full_url, self.inventory_status, "", {}, io.BytesIO(b"private")
                )
            body = {
                "deployments": [
                    {"name": "primary", "ready": True},
                    {
                        "name": "reader",
                        "ready": self.now >= self.ready_at,
                        "state": "degraded",
                    },
                    {"name": "other", "ready": False},
                ]
            }
        else:
            self.assertEqual(
                req.full_url, "http://router/api/v1/routing/preview?trace=true"
            )
            self.assertEqual(timeout, 1200)
            text = json.loads(req.data)["text"]
            self.posts.append(text)
            if self.parallel:
                self.parallel.wait(timeout=2)
            available = text == "0" or self.now >= self.ready_at
            self.advance(self.first_seconds if text == "0" else 0.01)
            body = {
                "recipe": "default",
                "requested_model": "vllm-sr/auto",
                "routing_decision": "wrong" if text == self.wrong_route else "direct",
                "eval_trace": [{"decision_name": "direct", "matched": True}],
                "selection_status": "selected",
                "selection_method": "static",
                "recommended_models": ["worker"],
                "selected_model": "worker",
            }
            if not available:
                body["signal_errors"] = {"route": "systemone_unavailable"}
        return addinfourl(io.BytesIO(json.dumps(body).encode()), {}, req.full_url, 200)

    def evaluate(self, count=3, *, live=True, raw=False):
        @dataclass
        class Inventory:
            name: str = "test"

        probes = [
            conformance.Probe("direct", str(i), f"direct:{i}", "direct", query=str(i))
            for i in range(count)
        ]
        errors = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(
                conformance, "build_recipe_inventory", return_value=Inventory()
            ),
            patch.object(conformance, "load_yaml_mapping", return_value=self.config),
            patch.object(
                conformance, "load_probe_manifest", return_value=(self.manifest, probes)
            ),
            patch.dict("os.environ", {"VSR_MGMT_TOKEN": "preview-token"}),
            patch("urllib.request.urlopen", self.request),
            patch("time.perf_counter", lambda: self.now),
            patch("time.monotonic", lambda: self.now),
            patch("time.sleep", self.advance),
            redirect_stdout(io.StringIO()),
            redirect_stderr(errors),
        ):
            args = argparse.Namespace(
                recipes_root=Path(directory),
                recipe="test",
                output_dir=Path(directory),
                runtime_config=Path("runtime.yaml") if live else None,
                router_url="http://router/api/v1/routing/preview",
            )
            if raw:
                return conformance.evaluate_probes(
                    args.router_url,
                    probes,
                    self.manifest,
                    before_next_probe=runtime.preview_recovery_check(
                        args.router_url, self.config
                    ),
                )
            self.exit_code = conformance.command_eval(args)
            self.stderr = errors.getvalue()
            self.summary = (Path(directory) / "test" / "summary.md").read_text()
            report = Path(directory) / "test" / "eval-report.json"
            return json.loads(report.read_text())["evaluation"]

    def test_slow_preview_waits_for_bound_deployment_without_replaying(self):
        result = self.evaluate(23)
        self.assertEqual(result["matched"], 23)
        self.assertEqual(self.exit_code, 0)
        self.assertEqual(self.posts, [str(i) for i in range(23)])
        self.assertGreaterEqual(len(self.reads), 2)
        self.assertEqual(result["results"][0]["latency_ms"], 339000)
        self.assertEqual(result["results"][1]["latency_ms"], 10)
        check = result["results"][0]["runtime_recovery"]
        self.assertEqual(check["deployment"], "reader")
        self.assertEqual(check["status"], "ready")
        self.assertEqual(check["wait_ms"], 1000)
        self.assertGreaterEqual(result["performance"]["wall_time_seconds"], 340)

    def test_persistent_unavailability_preserves_an_incomplete_failed_report(self):
        self.ready_at = float("inf")
        result = self.evaluate()
        self.assertEqual(self.posts, ["0"])
        self.assertEqual(self.exit_code, 1)
        self.assertFalse(result["passed"])
        self.assertFalse(result["execution"]["complete"])
        self.assertEqual(result["execution"]["expected_probes"], 3)
        self.assertEqual(result["execution"]["executed_probes"], 1)
        self.assertTrue(result["results"][0]["matched"])
        self.assertFalse(any(item["passed"] for item in result["scopes"].values()))
        self.assertEqual(result["results"][0]["runtime_recovery"]["status"], "timeout")
        self.assertIn("unavailable", self.summary)
        self.assertIn("reader", self.stderr)
        self.assertIn("unavailable", self.stderr)
        self.assertGreater(self.now, 339)
        self.assertLessEqual(self.now, 344)
        for start, timeout in self.reads:
            self.assertGreater(timeout, 0)
            self.assertLessEqual(start + timeout, 344)

    def test_interrupted_batch_fails_even_before_report_finalization(self):
        self.ready_at = float("inf")
        result = self.evaluate(raw=True)
        self.assertEqual(result["matched"], 1)
        self.assertFalse(result["passed"])
        self.assertFalse(any(item["passed"] for item in result["scopes"].values()))

    def test_recovery_does_not_hide_or_retry_a_wrong_decision(self):
        self.wrong_route = "1"
        result = self.evaluate()
        self.assertEqual(self.posts, ["0", "1", "2"])
        self.assertEqual(result["matched"], 2)
        self.assertEqual(self.exit_code, 1)
        self.assertEqual(result["results"][1]["actual_decision"], "wrong")

    def test_preview_does_not_require_inventory_permission(self):
        self.ready_at = 0
        for status in (401, 403, 404):
            with self.subTest(status=status):
                self.inventory_status = status
                self.reads.clear()
                result = self.evaluate()
                self.assertTrue(result["passed"])
                self.assertEqual(len(self.reads), 1)
                self.assertEqual(
                    result["results"][0]["runtime_recovery"]["status"], "unverified"
                )
                self.assertNotIn("private", json.dumps(result) + self.stderr)
                self.assertNotIn("preview-token", json.dumps(result) + self.stderr)

    def test_forbidden_inventory_never_excuses_real_signal_errors(self):
        self.inventory_status = 403
        result = self.evaluate()
        self.assertEqual(self.exit_code, 1)
        self.assertEqual(self.posts, ["0", "1", "2"])
        self.assertEqual(result["matched"], 1)
        self.assertTrue(result["execution"]["complete"])
        self.assertEqual(
            result["results"][1]["signal_errors"], {"route": "systemone_unavailable"}
        )

    def test_concurrent_batch_still_overlaps_and_keeps_manifest_order(self):
        self.ready_at = 0
        self.parallel = Barrier(2)
        self.manifest["evaluation"]["concurrency"] = 2
        result = self.evaluate(2)
        self.assertTrue(result["passed"])
        self.assertEqual([r["id"] for r in result["results"]], ["direct:0", "direct:1"])
        self.assertEqual(self.reads, [])

    def test_only_between_slow_live_cpu_previews(self):
        self.ready_at = 0
        self.evaluate(count=1)
        self.evaluate(live=False)
        self.deployment["device"] = "cuda:0"
        self.evaluate()
        self.deployment["device"] = "cpu"
        self.first_seconds = 299
        self.evaluate()
        self.assertEqual(self.reads, [])

    def test_late_inventory_response_cannot_extend_the_recovery_deadline(self):
        request = self.request

        def slow_read(req, timeout):
            if req.get_method() == "GET" and self.reads:
                self.advance(5)
            return request(req, timeout)

        self.request = slow_read
        result = self.evaluate()
        self.assertFalse(result["passed"])
        self.assertEqual(self.posts, ["0"])


if __name__ == "__main__":
    unittest.main()
