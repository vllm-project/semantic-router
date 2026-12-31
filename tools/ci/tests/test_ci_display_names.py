"""Readable check paths do not define contracts, workers, or dependencies."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/ci"))
import verification_catalog as catalog  # noqa: E402
from ci_plan import github_outputs, make_plan, render_plan_summary  # noqa: E402
from domain_registry import load_domain_registry  # noqa: E402
from execution_batches import ALL_DISPATCH_JOBS, EXECUTOR_JOBS  # noqa: E402


def workflow(filename):
    return yaml.load(
        (ROOT / ".github/workflows" / filename).read_text(), Loader=yaml.BaseLoader
    )


class DisplayNameTests(unittest.TestCase):
    def test_categories_do_not_change_execution_or_verification_identity(self):
        records = catalog.verification_records(load_domain_registry())
        models = records["platform.models-cpu"]
        self.assertEqual(models["category"], "runtime")
        self.assertEqual(models["executor"], "platform")
        self.assertEqual(models["runtime"], "model-runtime")
        recipes = records["recipe-conformance"]
        self.assertEqual(recipes["category"], "conformance")
        self.assertEqual(recipes["executor"], "recipes")
        self.assertEqual(recipes["runtime"], "model-runtime")
        self.assertEqual(records["e2e.model-runtime"]["category"], "e2e")
        self.assertEqual(catalog.catalog_errors(load_domain_registry()), [])
        modified = copy.deepcopy(catalog.load_catalog())
        modified["verifications"]["core"].pop("category")
        with patch.object(catalog, "load_catalog", return_value=modified):
            self.assertTrue(
                any(
                    "category" in error
                    for error in catalog.catalog_errors(load_domain_registry())
                )
            )

    def test_contract_labels_remain_readable_and_unique(self):
        records = catalog.verification_records(load_domain_registry())
        labels = [record["display_name"] for record in records.values()]
        self.assertEqual(len(labels), len(set(labels)))
        self.assertTrue(all(label and label[0].isupper() for label in labels))
        for name, profile in load_domain_registry()["profiles"].items():
            self.assertEqual(
                records["e2e." + name]["display_name"], profile["display_name"]
            )

    def test_optional_callers_are_static_and_matrix_axes_only_hold_worker_labels(self):
        jobs = workflow("ci.yml")["jobs"]
        self.assertEqual(set(jobs), {*ALL_DISPATCH_JOBS, "gate"})
        for identity, job in jobs.items():
            self.assertTrue(job["name"].strip())
            self.assertNotIn("${{", job["name"])
            self.assertIn(
                job["name"].split(" / ")[0],
                {"Plan", "Quality", "Artifacts", "Tests", "Gate"},
            )
            if "strategy" in job:
                self.assertEqual(
                    job["strategy"]["matrix"],
                    {
                        "label": "${{ fromJSON(needs.plan.outputs.worker_labels)['"
                        + identity
                        + "'] }}"
                    },
                )
        for identity in (
            "security",
            "core",
            "storage",
            "dashboard",
            "operator",
            "recipes",
            "performance",
            "package",
        ):
            self.assertNotIn("strategy", jobs[identity], "one contract is not a matrix")

    def test_dispatch_preserves_every_contract_exactly_once(self):
        for plan in (
            make_plan([], source_sha="a" * 40, full=True),
            make_plan([], source_sha="a" * 40, draft=True),
            make_plan(
                [],
                source_sha="a" * 40,
                requested=(
                    "platform.models-cpu",
                    "local.memory",
                    "cli-unit",
                    "e2e.envoy-ai-gateway",
                ),
            ),
        ):
            before = copy.deepcopy(plan)
            output = {
                key: json.loads(value) for key, value in github_outputs(plan).items()
            }
            self.assertEqual(plan, before)
            self.assertEqual(
                output["plan"],
                {
                    "profile": plan["profile"],
                    "draft": plan["draft"],
                    "base_sha": plan["base_sha"],
                    "quality_context": plan["quality_context"],
                },
            )
            self.assertEqual(set(output["dispatch"]), set(EXECUTOR_JOBS))
            actual = []
            for job, rows in output["dispatch"].items():
                self.assertEqual(list(rows), output["worker_labels"][job])
                for row in rows.values():
                    actual.extend(row.get("verifications", [row]))
            self.assertEqual(
                sorted(actual, key=lambda row: row["id"]),
                sorted(plan["verifications"], key=lambda row: row["id"]),
            )
            self.assertEqual(output["build_images"], plan["build_images"])
            self.assertEqual(output["publish_images"], plan["publish_images"])
            acquired = [
                image
                for row in output["image_producers"].values()
                for image in row["images"]
            ]
            self.assertEqual(sorted(acquired), plan["images"])
            rebuilt = [
                image
                for row in output["image_producers"].values()
                for image in row["build_images"]
            ]
            self.assertEqual(sorted(rebuilt), plan["build_images"])

    def test_release_job_outputs_fit_github_limit(self):
        plan = make_plan([], source_sha="a" * 40, profile="release")
        outputs = github_outputs(plan)
        encoded_size = sum(
            len(f"{key}={value}\n".encode("utf-16-le"))
            for key, value in outputs.items()
        )
        self.assertLess(encoded_size, 1_048_576)

    def test_local_contracts_use_environment_shards_and_platform_labels_name_the_runtime(
        self,
    ):
        plan = make_plan([], source_sha="a" * 40, full=True)
        output = {key: json.loads(value) for key, value in github_outputs(plan).items()}
        self.assertEqual(output["worker_labels"]["local"], ["Shard 1", "Shard 2"])
        self.assertTrue(
            all(
                label.startswith("Model Runtime / CPU / ")
                for label in output["worker_labels"]["platform"]
            )
        )
        summary = render_plan_summary(plan)
        self.assertIn("Tests / Runtime | Published Models", summary)
        self.assertIn("Tests / Conformance | Recipe Preview", summary)
        for filename, job in (
            ("test-platform.yml", "contracts"),
            ("test-local.yml", "integration"),
            ("test-tools.yml", "tests"),
        ):
            self.assertEqual(
                workflow(filename)["jobs"][job]["name"], "Execute Contracts"
            )

    def test_consumers_wait_only_for_actual_dependency_lanes(self):
        jobs = workflow("ci.yml")["jobs"]
        self.assertEqual(jobs["recipes"]["needs"], ["plan", "image-router"])
        self.assertEqual(
            jobs["local"]["needs"],
            ["plan", "image-router", "image-dashboard", "image-fixtures"],
        )
        self.assertEqual(jobs["e2e-router"]["needs"], ["plan", "image-router"])
        self.assertEqual(
            jobs["e2e-fixtures"]["needs"], ["plan", "image-router", "image-fixtures"]
        )
        self.assertEqual(jobs["platform"]["needs"], ["plan"])
        for name, job in jobs.items():
            if name != "gate":
                self.assertNotIn("image-distribution", job.get("needs", []))
        # Accelerator builds wait for the cheap source checks, never for tests.
        self.assertEqual(
            jobs["image-distribution"]["needs"], ["plan", "quality", "generated"]
        )


if __name__ == "__main__":
    unittest.main()
