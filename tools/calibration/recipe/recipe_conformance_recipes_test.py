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
RECIPE_TOOLS = conformance.REPO_ROOT / "recipes" / "tools"
if str(RECIPE_TOOLS) not in sys.path:
    sys.path.insert(0, str(RECIPE_TOOLS))
recipe_build = importlib.import_module("build")
recipe_compose = importlib.import_module("compose")

RECIPE = "software-engineering"


class RoutingRecipeConformanceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Conformance reads a bundle's assets by repository path.
        scratch = conformance.REPO_ROOT / ".agent-harness"
        scratch.mkdir(exist_ok=True)
        cls.temporary = tempfile.TemporaryDirectory(dir=scratch)
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.recipes_root = Path(cls.temporary.name) / "bundles"
        tree = recipe_compose.Recipes()
        style = tree.recipe(RECIPE)["packs"]["default"]
        cls.name = f"{RECIPE}-{style}"
        bundle = cls.recipes_root / cls.name
        recipe_build.write_bundle(
            tree,
            RECIPE,
            style,
            bundle,
            name=cls.name,
            assets=bundle.relative_to(conformance.REPO_ROOT).as_posix(),
            platform="cpu",
        )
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

    def test_sources_are_the_standalone_and_the_composed_routing_recipes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "built-in/v0.4").mkdir(parents=True)
            (root / "built-in/v0.5").mkdir()
            self.assertEqual(
                [source.name for source in sources.discover_recipe_sources(root)],
                ["standalone"],
            )
            bundled = sources.discover_recipe_sources(root, root / "bundles")
            self.assertEqual(
                [(source.name, source.report_subdir.as_posix()) for source in bundled],
                [("standalone", "."), ("recipes", "recipes")],
            )

    def test_default_cpu_plan_runs_each_eligible_recipe_by_source(self):
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(
                recipes_root=conformance.DEFAULT_RECIPE_ROOT,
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
            self.assertNotIn("built-in-latest", {row["source"] for row in matrix})
            hardware = {
                recipe.name
                for recipe in conformance.discover_inventory(
                    conformance.DEFAULT_RECIPE_ROOT
                )
                if recipe.required_devices
            }
            self.assertNotIn(("standalone", "vela-amd"), expected)
            self.assertTrue(
                all(not hardware & set(row["recipes"].split(",")) for row in matrix)
            )
            receipt = json.loads((Path(directory) / "cpu-eligibility.json").read_text())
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
