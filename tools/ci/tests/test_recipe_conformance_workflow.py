from __future__ import annotations

import fnmatch
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tools" / "ci"))
sys.path.insert(0, str(REPO_ROOT / "tools/calibration/recipe"))

from ci_plan import make_plan  # noqa: E402
from domain_registry import domain_records, matching_domains  # noqa: E402
from recipe_conformance_sources import CI_SHARDS_PER_SOURCE  # noqa: E402
from run_component_batch import commands  # noqa: E402
from validate_workflows import Workflow, load_workflows, needs  # noqa: E402


class RecipeConformanceWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        errors: list[str] = []
        workflows = load_workflows(errors)
        self.assertEqual(errors, [])
        self.workflow: Workflow = workflows["recipe-conformance.yml"]
        self.text = self.workflow.path.read_text(encoding="utf-8")
        self.makefile = (
            REPO_ROOT / "tools" / "make" / "recipe-conformance.mk"
        ).read_text(encoding="utf-8")
        self.runner = (
            REPO_ROOT / "e2e" / "testing" / "run_recipe_conformance.sh"
        ).read_text(encoding="utf-8")

    def test_all_recipe_sources_share_one_live_matrix(self) -> None:
        self.assertEqual(
            set(self.workflow.jobs),
            {"inventory", "live-cpu", "report"},
        )
        self.assertIn("plan-all", self.text)
        self.assertNotIn("--shards", self.text)
        self.assertIn("matrix.recipes_root", self.text)
        self.assertIn("matrix.report_dir", self.text)
        self.assertNotIn("live-cpu-built-in", self.text)
        self.assertIn("static-all", self.makefile)
        self.assertIn("report-all", self.makefile)
        self.assertIn("sources --format pipe", self.makefile)
        self.assertIn('RECIPES_ROOT="${RECIPES_ROOT:-', self.runner)
        self.assertIn('--recipes-root "${RECIPES_ROOT}"', self.runner)
        self.assertIn("runtime-auth", self.runner)
        self.assertIn('--recipe "${recipe}"', self.runner)
        self.assertIn("VSR_MGMT_TOKEN", self.runner)

    def test_plan_and_evidence_share_one_job_per_recipe(self) -> None:
        plan = next(
            step
            for step in self.workflow.jobs["inventory"]["steps"]
            if step.get("id") == "plan"
        )
        self.assertIsNone(CI_SHARDS_PER_SOURCE)
        self.assertNotIn("--shards", plan["run"])
        self.assertIn("image-$SHARD.json", self.text)

    def test_live_jobs_add_swap_before_the_probes(self) -> None:
        steps = self.workflow.jobs["live-cpu"]["steps"]
        names = [step.get("name") for step in steps]
        swap = names.index("Add swap for the decision model")
        self.assertLess(swap, names.index("Run maintained recipe probes"))
        self.assertIn("swapon", steps[swap]["run"])
        self.assertEqual(steps[swap]["if"], "runner.environment == 'github-hosted'")

    def test_report_fails_closed_on_the_source_aware_live_matrix(self) -> None:
        report_needs = needs(self.workflow.jobs["report"])

        self.assertEqual(report_needs, {"inventory", "live-cpu"})
        self.assertEqual(
            self.workflow.jobs["report"]["if"],
            "${{ !cancelled() && needs.inventory.result == 'success' }}",
            "report failed probes without keeping a superseded run alive",
        )
        self.assertIn("make recipe-conformance-report", self.text)
        self.assertIn("**/conformance-report.md", self.text)
        self.assertIn("if-no-files-found: error", self.text)

    def test_rerun_report_cannot_reimport_a_stale_aggregate(self) -> None:
        artifacts = {
            "recipe-conformance-inventory",
            "recipe-conformance-live-recipes-0",
            "recipe-conformance-live-recipes-1",
            "recipe-conformance-report",
        }
        selected = set()
        for step in self.workflow.jobs["report"]["steps"]:
            if step.get("uses") != "actions/download-artifact@v4":
                continue
            settings = step["with"]
            selected.update(
                name
                for name in artifacts
                if name == settings.get("name")
                or fnmatch.fnmatch(name, settings.get("pattern", ""))
            )
        self.assertEqual(selected, artifacts - {"recipe-conformance-report"})

    def test_inventory_validates_assets_without_repeating_authoring_units(self) -> None:
        steps = self.workflow.jobs["inventory"]["steps"]
        validation = next(
            step
            for step in steps
            if step.get("name") == "Validate maintained recipe contracts"
        )
        self.assertIn("recipe_conformance.py", validation["run"])
        self.assertIn(
            "--output-dir .agent-harness/recipe-conformance static-all",
            validation["run"],
        )
        self.assertNotIn("recipe-conformance-assets", validation["run"])
        self.assertNotIn("unittest", validation["run"])
        self.assertNotIn("if", validation)
        self.assertFalse(validation.get("continue-on-error", False))
        self.assertIn(
            ["make", "test-calibration"],
            commands("test-learning-tools", Path("reports")),
        )

    def test_recipe_assets_keep_static_and_live_checks_without_a_tool_worker(
        self,
    ) -> None:
        for path in (
            "recipes/routing/software-engineering/recipe.yaml",
            "recipes/routing/software-engineering/probes.yaml",
            "tools/make/recipe-conformance.mk",
            "e2e/testing/run_recipe_conformance.sh",
        ):
            with self.subTest(path=path):
                plan = make_plan([path], source_sha="a" * 40)
                ids = plan["expected_verification_ids"]
                self.assertEqual(ids.count("recipe-conformance"), 1)
                self.assertNotIn("learning-tools", ids)

    def test_only_files_the_bundles_read_start_the_live_previews(self) -> None:
        # recipes/tools/bundles_test.py composes the bundles without these.
        unread = (
            "recipes/decision-models/",
            "recipes/harnesses/",
            "recipes/site/",
            "recipes/tools/bundles_test.py",
            "recipes/tools/check.py",
            "recipes/tools/connect_matrix.py",
            "recipes/tools/tools_test.py",
            "recipes/CONTRIBUTING.md",
            "recipes/README.md",
            "recipes/SCHEMA.md",
        )
        tracked = subprocess.run(
            ["git", "ls-files", "recipes"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        self.assertTrue(tracked)
        domains = domain_records()
        for path in tracked:
            selected = {
                verification
                for name in matching_domains([path])
                for verification in domains[name].get("verifications", [])
            }
            with self.subTest(path=path):
                self.assertEqual(
                    "recipe-conformance" in selected, not path.startswith(unread)
                )

    def test_a_decision_model_beside_a_runtime_change_keeps_the_previews(self) -> None:
        fact = "recipes/decision-models/vllm-sr/d3-mini.yaml"
        for path in (
            "recipes/routing/software-engineering/recipe.yaml",
            "config/catalog/resources/new-model.yaml",
            "src/model-runtime/vllm_srun/registry/tables/decision3.py",
            "src/model-runtime/vllm_srun/families/decision3/family.py",
            "src/model-runtime/vllm_srun/placement.py",
        ):
            with self.subTest(path=path):
                plan = make_plan([fact, path], source_sha="a" * 40)
                self.assertIn("recipe-conformance", plan["expected_verification_ids"])
        # Recorded GPU answers and kernel choices come with such facts.
        recorded = "src/model-runtime/vllm_srun/registry/golden_answers_decision3.json"
        for paths in ([fact], [fact, recorded]):
            with self.subTest(paths=paths):
                plan = make_plan(paths, source_sha="a" * 40)
                self.assertNotIn(
                    "recipe-conformance", plan["expected_verification_ids"]
                )

    def test_a_change_that_starts_no_preview_still_checks_the_recipes(self) -> None:
        for path in (
            "recipes/decision-models/vllm-sr/d3-mini.yaml",
            "recipes/harnesses/codex.yaml",
        ):
            with self.subTest(path=path):
                plan = make_plan([path], source_sha="a" * 40)
                self.assertIn("recipes-site", plan["expected_verification_ids"])
                self.assertEqual(plan["images"], [])
        self.assertIn(
            ["make", "recipes-check"], commands("recipes-site-test", Path("reports"))
        )

    def test_recipe_tools_and_schema_contracts_select_the_single_unit_owner(
        self,
    ) -> None:
        for path in (
            "tools/calibration/recipe/recipe_conformance.py",
            "tools/calibration/recipe/router_calibration_fixture_test.py",
            "config/schemas/recipe-metadata-v1.schema.json",
            "config/schemas/recipe-metadata-v1.contract.yaml",
            "config/schemas/recipe-probes-v1.schema.json",
            "tools/calibration/tuning/tests/test_patterns.py",
            "tools/make/tooling.mk",
        ):
            with self.subTest(path=path):
                plan = make_plan([path], source_sha="a" * 40)
                ids = plan["expected_verification_ids"]
                self.assertEqual(ids.count("learning-tools"), 1)
                self.assertEqual(
                    sum(
                        record["id"] == "learning-tools"
                        for batch in plan["component_batches"]
                        for record in batch["verifications"]
                    ),
                    1,
                )

    def test_runner_owns_stack_cleanup_and_uses_source_image(self) -> None:
        self.assertIn("VLLM_SR_STACK_NAME=", self.runner)
        self.assertIn("VLLM_SR_STATE_ROOT_DIR=", self.runner)
        self.assertIn("resolve_runtime_stack", self.runner)
        self.assertIn('--router-image "${ROUTER_IMAGE}"', self.runner)
        self.assertIn('--runtime-config "${config}"', self.runner)
        self.assertNotIn("docker system prune", self.text)
        self.assertNotIn("vllm-sr stop", self.text)

    def test_hosted_probes_limit_the_router_memory(self) -> None:
        steps = self.workflow.jobs["live-cpu"]["steps"]
        probes = next(
            step for step in steps if step.get("name") == "Run maintained recipe probes"
        )
        self.assertEqual(
            probes["env"]["ROUTER_MEMORY"],
            "${{ runner.environment == 'github-hosted' && '13g' || '' }}",
        )

    def test_the_memory_limit_goes_on_while_serve_waits_for_the_model(self) -> None:
        for memory in ("13g", ""):
            with self.subTest(memory=memory), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                runner = root / "e2e" / "testing" / "run_recipe_conformance.sh"
                runner.parent.mkdir(parents=True)
                runner.symlink_to(
                    REPO_ROOT / "e2e" / "testing" / "run_recipe_conformance.sh"
                )
                # The container appears during serve, which returns once its limit is on.
                for name, script in {
                    "vllm-sr": """
                        [ "$1" = serve ] || exit 0
                        touch "$STATE/created"
                        [ -n "$ROUTER_MEMORY" ] || exit 0
                        for i in $(seq 100); do
                          [ -e "$STATE/limited" ] && exit 0
                          sleep 0.1
                        done
                        exit 1""",
                    "docker": """
                        [ "$1" = update ] || exit 0
                        [ -e "$STATE/created" ] || exit 1
                        echo "$*" > "$STATE/limited" """,
                    "python3": '[ "$*" != - ] || echo router envoy dashboard',
                    "curl": "exit 0",
                }.items():
                    command = root / name
                    command.write_text(f"#!/bin/sh\n{script}\n", encoding="utf-8")
                    command.chmod(0o755)
                result = subprocess.run(
                    ["bash", str(runner)],
                    env={
                        "PATH": f"{root}:{os.defpath}",
                        "STATE": str(root),
                        "RECIPES": "fixture",
                        "ROUTER_IMAGE": "test-router",
                        "ROUTER_MEMORY": memory,
                    },
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                limited = root / "limited"
                if memory:
                    self.assertEqual(
                        limited.read_text(encoding="utf-8").split(),
                        ["update", "--memory", "13g", "--memory-swap", "-1", "router"],
                    )
                else:
                    self.assertFalse(limited.exists())

    def test_plan_keeps_envoy_external_and_requires_the_candidate_router(self) -> None:
        plan = make_plan([], source_sha="a" * 40, requested=("recipe-conformance",))
        self.assertEqual(plan["images"], ["vllm-sr"])
        self.assertEqual(len(plan["verifications"]), 1)
        self.assertIn("envoy", plan["verifications"][0]["services"])


if __name__ == "__main__":
    unittest.main()
