"""Live conformance runs the routing recipes' composed bundles as bound configurations."""

import argparse
import importlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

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


if __name__ == "__main__":
    unittest.main()
