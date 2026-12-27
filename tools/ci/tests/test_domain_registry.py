from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tools" / "ci"))

from classify_pr_changes import classify, select_profiles  # noqa: E402
from domain_registry import (  # noqa: E402
    commands_for_domains,
    domain_records,
    job_records,
    matching_domains,
    path_matches,
    profile_paths,
    registry_schema_errors,
)


class DomainRegistryTests(unittest.TestCase):
    def test_registry_schema_is_complete(self) -> None:
        self.assertEqual(registry_schema_errors(), [])

    def test_registry_is_the_only_changed_path_source(self) -> None:
        self.assertTrue((REPO_ROOT / "tools/agent/domains.yaml").is_file())
        self.assertFalse((REPO_ROOT / "tools/agent/test-domain-registry.yaml").exists())
        self.assertFalse((REPO_ROOT / "tools/agent/task-matrix.yaml").exists())

    def test_experimental_gateway_examples_keep_only_static_checks(self) -> None:
        for directory in (
            "agentgateway",
            "aibrix",
            "dynamo",
            "istio",
            "llm-d",
            "llmd-base",
        ):
            path = f"deploy/kubernetes/{directory}/values.yaml"
            with self.subTest(path=path):
                selected = classify([path])
                self.assertIn(
                    "experimental-gateway-examples", matching_domains((path,))
                )
                self.assertEqual(set(selected.selected_jobs), {"quality", "security"})
                self.assertEqual(selected.profiles, ())
                self.assertEqual(selected.pr_images, ())

    def test_path_matching_distinguishes_one_level_from_recursive(self) -> None:
        self.assertTrue(path_matches("e2e/root.go", "e2e/*.go"))
        self.assertFalse(path_matches("e2e/testcases/root.go", "e2e/*.go"))
        self.assertTrue(path_matches("e2e/testcases/root.go", "e2e/**/*.go"))
        self.assertTrue(path_matches("src/file.py", "src/**/*.py"))

    def test_pr_profile_paths_are_used_directly_by_classifier(self) -> None:
        paths = profile_paths("pr")
        for name, patterns in paths.items():
            with self.subTest(profile=name):
                concrete = patterns[0].replace("**", "case").replace("*", "case")
                self.assertIn(
                    name,
                    select_profiles((concrete,), full=False, suppress_expensive=False),
                )

    def test_domain_matching_can_report_overlapping_owners(self) -> None:
        self.assertEqual(
            matching_domains(("config/recipes/example/probes.yaml",)),
            ("router-core", "dashboard", "maintained-recipes"),
        )

    def test_memory_implementation_and_split_suite_select_live_integration(
        self,
    ) -> None:
        for path in (
            "src/semantic-router/pkg/memory/store.go",
            "src/semantic-router/pkg/memory/retrieval/store.go",
            "e2e/testing/memory_tests/test_retrieval.py",
            "e2e/testing/memory_tests/helpers/client.py",
            "e2e/testing/run_memory_integration.sh",
            "tools/make/milvus.mk",
        ):
            with self.subTest(path=path):
                self.assertIn("memory", matching_domains((path,)))
                self.assertIn(
                    "local.memory",
                    classify((path,)).selected_jobs,
                )

    def test_domain_commands_are_deduplicated_in_registry_order(self) -> None:
        commands = commands_for_domains(
            ("router-core", "dashboard", "maintained-recipes"), "checks"
        )
        self.assertEqual(
            commands,
            (
                "make test-semantic-router",
                "make config-schema-check",
                "make dashboard-check",
                "make recipe-conformance-static",
            ),
        )

    def test_every_domain_job_is_declared_once(self) -> None:
        jobs = job_records()
        for name, domain in domain_records().items():
            with self.subTest(domain=name):
                self.assertTrue(set(domain["verifications"]).issubset(jobs))

    def test_performance_checks_do_not_repeat_the_integration_gate(self) -> None:
        for path in (
            "perf/pkg/benchmark/model_identity.go",
            "perf/benchmarks/cache_bench_test.go",
            "tools/make/performance.mk",
            "tools/make/models.mk",
        ):
            with self.subTest(path=path):
                result = classify([path])
                checks = commands_for_domains(result.domains, "checks")
                self.assertIn("make perf-test-unit", checks)
                self.assertNotIn("make perf-check", checks)
                self.assertIn(
                    "make perf-check",
                    commands_for_domains(result.domains, "verify"),
                )
                self.assertIn("performance", result.selected_jobs)

    def test_shared_model_inputs_select_every_artifact_consumer(self) -> None:
        for path in (
            "src/semantic-router/pkg/config/registry.go",
            "src/semantic-router/pkg/config/canonical_defaults.go",
            "src/semantic-router/pkg/config/canonical_global.go",
            "src/semantic-router/pkg/modeldownload/downloader.go",
            "src/semantic-router/pkg/modeldownload/revision_receipt.go",
            "src/semantic-router/pkg/modeldownload/validator.go",
        ):
            with self.subTest(path=path):
                result = classify([path])
                self.assertIn("model-artifacts", result.domains)
                self.assertTrue(
                    {"local.cli", "performance"} <= set(result.selected_jobs)
                )
                self.assertNotIn(
                    "make perf-check", commands_for_domains(result.domains, "checks")
                )

    def test_shared_model_inputs_do_not_expand_unrelated_or_unit_only_changes(
        self,
    ) -> None:
        for path in (
            "src/semantic-router/pkg/config/tools_plugin.go",
            "src/semantic-router/pkg/config/vela_defaults_test.go",
        ):
            with self.subTest(path=path):
                self.assertFalse(
                    {"local.cli", "performance"} & set(classify([path]).selected_jobs)
                )

    def test_generated_contract_sources_and_outputs_select_the_drift_gate(self) -> None:
        for path in (
            "src/semantic-router/pkg/apiserver/route_config.go",
            "src/semantic-router/pkg/catalog/catalog.go",
            "src/semantic-router/pkg/config/canonical.go",
            "src/semantic-router/pkg/configschema/router-config-v0.5.schema.json",
            "src/semantic-router/pkg/routerreplay/store/store.go",
            "dashboard/frontend/src/generated/routerConfigContract.ts",
            "dashboard/frontend/scripts/generate-decision-runtime-catalog.py",
            "dashboard/frontend/src/pages/decisionRuntimeCatalog.generated.json",
            "src/model-runtime/vllm_srun/registry/tables/decision1.py",
            "src/model-runtime/vllm_srun/registry/tables/decision2.py",
            "src/model-runtime/vllm_srun/registry/tables/vela2.py",
            "src/model-runtime/vllm_srun/families/vela2/request.py",
            "src/semantic-router/pkg/config/decision_catalog.generated.json",
            "src/model-runtime/vllm_srun/registry/tables/common.py",
            "src/model-runtime/vllm_srun/systemone.py",
            "src/model-runtime/vllm_srun/families/decision1/family.py",
            "src/model-runtime/vllm_srun/families/decision1/questions.py",
            "src/model-runtime/vllm_srun/families/decision2/family.py",
            "src/model-runtime/vllm_srun/families/decision3/family.py",
            "src/model-runtime/vllm_srun/registry/golden_answers_decision3.json",
            "src/model-runtime/docs/records/d3-cpu-goldens-pytorch-2.14.md",
            "src/semantic-router/pkg/presets/bindings.go",
            "tools/docs/generate_model_pages.py",
            "tools/docs/supported_models.yaml",
            "website/docs/model-runtime/supported-models/decision-3/d3-edge.md",
            "tools/codegen/configschema/main.go",
            "tools/codegen/openapi/main.go",
            "tools/codegen/embed_generated_index.py",
            "tools/make/docs.mk",
            "tools/make/golang.mk",
            "website/static/openapi/apiserver/apiserver.openapi.json",
            "website/docs/api/apiserver.md",
        ):
            with self.subTest(path=path):
                domains = matching_domains((path,))
                self.assertIn(
                    "make generated-contract-check",
                    commands_for_domains(domains, "checks"),
                )
                self.assertIn(
                    "generated-contracts",
                    commands_for_domains(domains, "verifications"),
                )
                self.assertIn("generated-contracts", classify((path,)).selected_jobs)

    def test_router_configs_the_cli_suite_parses_select_it(self) -> None:
        for path in (
            "config/config.yaml",
            "config/recipes/built-in/v9.9/software-engineering/config.yaml",
            "e2e/config/config.memory-user.yaml",
            "src/semantic-router/pkg/configschema/router-config-v0.5.schema.json",
        ):
            with self.subTest(path=path):
                result = classify([path])
                self.assertIn(
                    "make vllm-sr-test", commands_for_domains(result.domains, "checks")
                )
                self.assertIn("cli-unit", result.selected_jobs)
                self.assertNotIn("vllm-sr-cli", result.domains)

    def test_dashboard_image_files_the_cli_suite_checks_select_it(self) -> None:
        for path in (
            "dashboard/backend/Dockerfile",
            "dashboard/backend/entrypoint.sh",
            "dashboard/backend/entrypoint_permissions.py",
            "dashboard/backend/handlers/logs.go",
        ):
            with self.subTest(path=path):
                result = classify([path])
                self.assertIn(
                    "make vllm-sr-test", commands_for_domains(result.domains, "checks")
                )
                self.assertIn("cli-unit", result.selected_jobs)
                self.assertNotIn("vllm-sr-cli", result.domains)

    def test_docs_whose_snippets_the_cli_suite_checks_select_it(self) -> None:
        translated = "website/i18n/zh-Hans/docusaurus-plugin-content-docs/current"
        for path in (
            "website/docs/model-runtime/reference/http-api.md",
            "website/docs/model-runtime/guides/embeddings.md",
            "website/docs/tutorials/signal/systemone.md",
            f"{translated}/model-runtime/deploy/connect-the-router.md",
            f"{translated}/model-runtime/guides/embeddings.md",
            f"{translated}/tutorials/algorithm/selection/systemone.md",
        ):
            with self.subTest(path=path):
                result = classify([path])
                self.assertIn(
                    "make vllm-sr-test", commands_for_domains(result.domains, "checks")
                )
                self.assertIn("cli-unit", result.selected_jobs)
                self.assertIn("documentation", result.domains)
                self.assertNotIn("vllm-sr-cli", result.domains)
        self.assertNotIn(
            "cli-unit",
            classify([f"{translated}/installation/global-settings.md"]).selected_jobs,
        )

    def test_model_resolution_selects_the_published_model_contract(self) -> None:
        for path in (
            "src/semantic-router/pkg/config/registry.go",
            "src/semantic-router/pkg/config/canonical_defaults.go",
            "src/semantic-router/pkg/presets/calibration.go",
            "src/semantic-router/pkg/config/decision_model.go",
        ):
            with self.subTest(path=path):
                result = classify([path])
                self.assertIn("published-model-tests", result.domains)
                self.assertIn("platform.models-cpu", result.selected_jobs)

    def test_default_signal_model_changes_select_recipes_and_signal_e2e(self) -> None:
        for path in (
            "src/semantic-router/pkg/config/canonical_defaults.go",
            "src/semantic-router/pkg/presets/calibration.go",
            "src/semantic-router/pkg/config/model_runtime_implicit.go",
            "src/semantic-router/pkg/config/registry.go",
            "src/model-runtime/vllm_srun/registry/releases.generated.json",
            "src/model-runtime/vllm_srun/registry/tables/vela3.py",
        ):
            with self.subTest(path=path):
                selected = classify([path]).selected_jobs
                for job in (
                    "recipe-conformance",
                    "e2e.envoy-ai-gateway",
                ):
                    self.assertIn(job, selected)
        self.assertNotIn(
            "recipe-conformance",
            classify(
                ["src/semantic-router/pkg/config/vela_defaults_test.go"]
            ).selected_jobs,
        )

    def test_vela2_serving_and_fusion_select_the_published_model_contract(self) -> None:
        for path in (
            "src/model-runtime/vllm_srun/families/vela2/encoder_layout.py",
            "src/model-runtime/vllm_srun/registry/tables/vela2.py",
            "src/model-runtime/vllm_srun/registry/golden_answers_vela2.json",
            "src/model-runtime/vllm_srun/plugins/decisions.py",
            "src/semantic-router/pkg/config/model_runtime_implicit.go",
            "src/semantic-router/pkg/modelruntime/serving/signal_question.go",
            "src/semantic-router/pkg/modelservice/bundle.go",
            "src/semantic-router/pkg/modelservice/fusion_decisions.go",
            "src/semantic-router/pkg/classification/vela2_systemone_parity_test.go",
            "src/semantic-router/pkg/classification/testdata/vela2_published_answers.json",
        ):
            with self.subTest(path=path):
                result = classify([path])
                self.assertIn("published-model-tests", result.domains)
                self.assertIn("platform.models-cpu", result.selected_jobs)

    def test_skill_changes_run_the_skill_checks_without_the_generated_contracts(
        self,
    ) -> None:
        domains = matching_domains(
            (
                "tools/agent/skills/vllm-sr-agent-operations/references/configuration-loop.md",
                "website/static/install/agent/vllm-sr/references/configuration-loop.md",
            )
        )
        checks = commands_for_domains(domains, "checks")
        # The mirror sync, the Router loading the skill's YAML, and the CLI
        # parsing its command lines.
        for command in (
            "make harness-check",
            "make test-semantic-router",
            "make vllm-sr-test",
        ):
            self.assertIn(command, checks)
        self.assertNotIn("make generated-contract-check", checks)

    def test_relocated_tools_retain_unit_check_ownership(self) -> None:
        cases = {
            "tools/dev/dsl/main.go": "make go-tools-test",
            "tools/models/classifier-operating-point/main.go": "make go-tools-test",
            "bench/grounded_fusion/fusioneval/main.go": "make go-tools-test",
            "tools/calibration/tuning/engine.py": "make test-calibration",
            "tools/test/services/provider-mocker/provider_mocker/app.py": "make test-provider-mocker",
        }
        for path, command in cases.items():
            with self.subTest(path=path):
                domains = matching_domains((path,))
                self.assertIn(command, commands_for_domains(domains, "checks"))
                verification = {
                    "make test-calibration": "learning-tools",
                    "make test-provider-mocker": "mock-provider",
                }.get(command, "core")
                self.assertIn(
                    verification, commands_for_domains(domains, "verifications")
                )

    def test_reference_sources_select_checks_without_editing_outputs(self) -> None:
        cases = {
            "config/recipes/built-in/v9.9/software-engineering/recipe.dsl": "make model-catalog-generated-check",
            "config/catalog/resources/models/virtual/vllm-sr.yaml": "make model-catalog-generated-check",
            "website/static/model-catalog/catalog.json": "make model-catalog-generated-check",
            "src/vllm-sr/cli/commands/request.py": "make docs-cli-check",
            "website/docs/api/cli.md": "make docs-cli-check",
            "config/fragments/signals/heuristic/keyword.yaml": "make docs-config-check",
            "website/docs/tutorials/signal/heuristic/keyword.md": "make docs-config-check",
            "deploy/operator/api/v1alpha1/semanticrouter_types.go": "make docs-crd-check",
            "website/docs/api/crd-reference.md": "make docs-crd-check",
            "website/scripts/generate-contributor-rank.mjs": "make docs-community-check",
            "website/src/data/teamMembers.tsx": "make docs-community-check",
            "website/src/data/committerActivity.generated.ts": "make docs-community-check",
        }
        for path, command in cases.items():
            with self.subTest(path=path):
                self.assertIn(
                    command, commands_for_domains(matching_domains((path,)), "checks")
                )

    def test_shipped_recipes_and_packs_select_multiturn_router_checks(self) -> None:
        for path in (
            "recipes/routing/software-engineering/recipe.yaml",
            "recipes/packs/closed-models.yaml",
            "recipes/tools/compose.py",
            "recipes/taxonomy.yaml",
            "config/catalog/resources/models/single/anthropic.yaml",
        ):
            with self.subTest(path=path):
                result = classify((path,))
                self.assertIn("router-checked-recipes", result.domains)
                self.assertIn(
                    "make recipes-multiturn-check",
                    commands_for_domains(result.domains, "checks"),
                )
                self.assertIn("core", result.selected_jobs)
                self.assertIn("recipe-conformance", result.selected_jobs)
        site_result = classify(("recipes/site/src/lib/diagram.js",))
        self.assertNotIn("router-checked-recipes", site_result.domains)
        self.assertNotIn("core", site_result.selected_jobs)


if __name__ == "__main__":
    unittest.main()
