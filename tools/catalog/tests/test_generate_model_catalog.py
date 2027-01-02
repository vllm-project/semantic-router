from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

MODULE_PATH = Path(__file__).resolve().parents[1] / "generate_model_catalog.py"
SPEC = importlib.util.spec_from_file_location("generate_model_catalog", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
catalog = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = catalog
SPEC.loader.exec_module(catalog)

from catalog_evaluations import evaluation_coverage  # noqa: E402

DEFAULT_INDEX_COMPONENT_COUNT = 6
DEFAULT_INDEX_ID = "vllm-sr/intelligence@1.0.0"
MINIMUM_RANKABLE_MODEL_COUNT = 21
OPENAI_LONG_CONTEXT_TOKENS = 1_050_000


def _evaluation_benchmarks_by_bucket(
    resources: dict[str, Any], model_ids: set[str]
) -> dict[tuple[str, str, str], set[str]]:
    buckets: dict[tuple[str, str, str], set[str]] = {}
    for evaluation in resources["evaluations"]:
        if evaluation["model"] not in model_ids:
            continue
        key = (
            evaluation["model"],
            evaluation["reasoning_effort"],
            evaluation["evidence"]["provenance"],
        )
        buckets.setdefault(key, set()).add(evaluation["benchmark"])
    return buckets


class ModelCatalogCompilerTests(unittest.TestCase):
    _validated = None

    @classmethod
    def _repository_catalog(
        cls,
    ) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], list[dict[str, str]]]:
        # Compile only for repository assertions. Render and negative tests use
        # the real compiler directly, and every reader gets its own nested data.
        if cls._validated is None:
            cls._validated = catalog.load_and_validate()
            cls.addClassCleanup(setattr, cls, "_validated", None)
        return deepcopy(cls._validated)

    def test_dashboard_image_context_includes_the_shared_public_snapshot(self) -> None:
        dockerignore = (catalog.REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
        self.assertIn(
            "!website/static/model-catalog/catalog.json",
            dockerignore,
        )

    def test_repository_catalog_validates_and_renders_every_projection(self) -> None:
        outputs, cli_manifest = catalog._render()
        self.assertEqual(set(outputs), {catalog.GO_OUTPUT, catalog.WEBSITE_OUTPUT})
        self.assertEqual(catalog.check(outputs), 0)
        public_snapshot = json.loads(outputs[catalog.WEBSITE_OUTPUT])
        self.assertNotIn("inventory", public_snapshot)
        self.assertNotIn("evaluation_coverage", public_snapshot)
        statuses = {result["status"] for result in public_snapshot["index_results"]}
        self.assertEqual(statuses, {"available", "partial", "missing"})
        self.assertTrue(
            all(
                (result["score"] is not None) == (result["status"] == "available")
                for result in public_snapshot["index_results"]
            )
        )
        runtime_manifest = yaml.safe_load(cli_manifest)
        self.assertNotIn("inventory", runtime_manifest)
        self.assertNotIn("evaluation_coverage", runtime_manifest)
        self.assertTrue(
            all(
                result["status"] == "available"
                for result in runtime_manifest["index_results"]
            )
        )
        self.assertLess(
            len(runtime_manifest["index_results"]),
            len(public_snapshot["index_results"]),
        )

    def test_default_intelligence_index_is_public_and_complete_case(self) -> None:
        _, resources, _ = self._repository_catalog()
        indices = {item["id"]: item for item in resources["indices"]}
        index = indices[DEFAULT_INDEX_ID]
        self.assertEqual(index["missing"], {"policy": "require_all"})
        self.assertEqual(
            index["domains"],
            {
                "general": 0.20,
                "reasoning": 0.40,
                "coding": 0.20,
                "agentic": 0.20,
            },
        )
        self.assertEqual(
            {
                component["index"]: component["weight"]
                for component in index["components"]
            },
            {
                "vllm-sr/general@1.0.0": 0.20,
                "vllm-sr/reasoning@1.0.0": 0.40,
                "vllm-sr/coding@1.0.0": 0.20,
                "vllm-sr/agentic@1.0.0": 0.20,
            },
        )
        expected_capabilities = {
            "vllm-sr/general@1.0.0": {
                "tiger-ai-lab/mmlu-pro@1.0.0#accuracy": 1.0,
            },
            "vllm-sr/reasoning@1.0.0": {
                "idavidrein/gpqa-diamond@1.0.0#accuracy": 0.5,
                "cais/humanitys-last-exam@1.0.0#accuracy": 0.5,
            },
            "vllm-sr/coding@1.0.0": {
                "livecodebench/livecodebench@6.0.0#pass_at_1": 0.5,
                "scicode-bench/scicode@1.0.0#score": 0.5,
            },
            "vllm-sr/agentic@1.0.0": {
                "harbor/terminal-bench@2.1.0#resolved": 1.0,
            },
        }
        for index_id, expected_components in expected_capabilities.items():
            capability = indices[index_id]
            self.assertEqual(capability["missing"], {"policy": "require_all"})
            self.assertEqual(
                {
                    f"{component['benchmark']}#{component['metric']}": component[
                        "weight"
                    ]
                    for component in capability["components"]
                },
                expected_components,
            )
        self.assertTrue(
            all(
                component["normalization"] == {"type": "identity"}
                for definition in [index]
                + [indices[index_id] for index_id in expected_capabilities]
                for component in definition["components"]
            )
        )

    def test_default_intelligence_index_has_a_broad_unique_model_cohort(self) -> None:
        outputs = catalog.render_outputs()
        snapshot = json.loads(outputs[catalog.WEBSITE_OUTPUT])
        rankable_models = {
            result["model"]
            for result in snapshot["index_results"]
            if result["index"] == DEFAULT_INDEX_ID and result["status"] == "available"
        }

        self.assertGreaterEqual(
            len(rankable_models),
            MINIMUM_RANKABLE_MODEL_COUNT,
            "the core index must retain more than 20 uniquely rankable models",
        )
        self.assertTrue(
            {
                "deepseek/deepseek-v3.1-terminus",
                "google/gemma-3-27b-it",
                "meta/llama-4-maverick-17b-128e-instruct",
                "minimax/minimax-m2.7",
                "mistral/mistral-small-3.2-24b-instruct",
                "moonshot/kimi-k2.6",
                "nvidia/nemotron-3-nano-30b-a3b",
                "openai/gpt-oss-20b",
                "qwen/qwen3.5-397b-a17b",
                "zai/glm-5.1",
            }.issubset(rankable_models)
        )

    def test_benchmark_display_contract_is_percentage_ready_and_core_is_curated(
        self,
    ) -> None:
        _, resources, _ = self._repository_catalog()
        benchmarks = {item["id"]: item for item in resources["benchmarks"]}
        self.assertEqual(
            {
                benchmark_id
                for benchmark_id, benchmark in benchmarks.items()
                if "core" in benchmark.get("tags", [])
            },
            {
                "tiger-ai-lab/mmlu-pro@1.0.0",
                "idavidrein/gpqa-diamond@1.0.0",
                "cais/humanitys-last-exam@1.0.0",
                "harbor/terminal-bench@2.1.0",
                "livecodebench/livecodebench@6.0.0",
                "scicode-bench/scicode@1.0.0",
            },
        )
        for benchmark in benchmarks.values():
            for metric in benchmark["metrics"]:
                if metric["unit"] in {"proportion", "fraction"}:
                    continue
                self.assertIn(
                    "normalization",
                    metric,
                    f"{benchmark['id']}#{metric['id']} needs a percentage display scale",
                )

        for benchmark_id in (
            "artificial-analysis/gdpval-aa@2.0.0",
            "artificial-analysis/briefcase@1.0.0",
            "artificial-analysis/briefcase@1.1.0",
        ):
            elo = next(
                metric
                for metric in benchmarks[benchmark_id]["metrics"]
                if metric["id"] == "elo"
            )
            self.assertEqual(
                elo["normalization"],
                {"type": "linear_clamp", "min": 500, "max": 2500},
            )

    def test_physical_inventory_is_the_curated_mainstream_creator_set(self) -> None:
        manifest, resources, _ = self._repository_catalog()
        physical_models = {
            item["id"]: item
            for item in resources["models"]
            if item["kind"] == "physical"
        }
        physical_policy = manifest["inventory"]["physical"]
        default_minimum = physical_policy["default_min_representatives"]
        minimum_by_creator = {
            creator["publisher"]: creator.get("min_representatives", default_minimum)
            for creator in physical_policy["creators"]
        }
        representatives_by_creator = {
            creator["publisher"]: creator["representative_models"]
            for creator in physical_policy["creators"]
        }
        self.assertGreaterEqual(len(minimum_by_creator), 20)
        self.assertGreaterEqual(
            len(physical_models),
            sum(minimum_by_creator.values()),
            "the curated inventory may grow without changing a snapshot count",
        )
        self.assertEqual(
            {model["publisher"] for model in physical_models.values()},
            set(minimum_by_creator),
        )
        for creator, minimum in minimum_by_creator.items():
            self.assertGreaterEqual(
                len(representatives_by_creator[creator]),
                minimum,
                f"{creator} must retain its current representative model depth",
            )
            for model_id in representatives_by_creator[creator]:
                self.assertEqual(physical_models[model_id]["publisher"], creator)
                self.assertIn(
                    physical_models[model_id]["lifecycle"], {"active", "experimental"}
                )
        self.assertIn("openai/gpt-6-astra", physical_models)

    def test_gpt_6_astra_day_zero_contract_is_complete(self) -> None:
        manifest, resources, _ = self._repository_catalog()
        models = {model["id"]: model for model in resources["models"]}
        astra = models["openai/gpt-6-astra"]
        self.assertEqual(
            astra["limits"],
            {
                "context_window_size": 1_050_000,
                "max_output_tokens": 128_000,
            },
        )
        self.assertEqual(astra["knowledge_cutoff"], "2026-04-30")
        self.assertEqual(astra["reasoning_family"], "gpt-6-astra")
        self.assertTrue(
            {"chat", "reasoning", "tools", "structured_output", "vision"}.issubset(
                astra["capabilities"]
            )
        )

        families = {family["id"]: family for family in resources["reasoning_families"]}
        reasoning = families["gpt-6-astra"]
        self.assertEqual(reasoning["levels"], ["low", "medium", "high", "xhigh", "max"])
        self.assertEqual(reasoning["modes"], ["enabled"])
        self.assertNotIn("disabled", reasoning)
        self.assertNotIn(
            "default",
            reasoning,
            "the official Astra model page does not publish a default effort",
        )

        providers = {provider["id"]: provider for provider in resources["providers"]}
        binding = next(
            item
            for item in providers["openai"]["models"]
            if item["catalog"] == "openai/gpt-6-astra"
        )
        self.assertEqual(binding["id"], "gpt-6-astra")
        self.assertEqual(
            binding["protocols"],
            ["openai/chat-completions@1", "openai/responses@1"],
        )
        self.assertEqual(binding["reasoning_modes"], ["enabled"])
        self.assertEqual(binding["reasoning_efforts"], reasoning["levels"])
        self.assertEqual(
            binding["reasoning_efforts_by_protocol"],
            {
                "openai/chat-completions@1": [
                    "low",
                    "medium",
                    "high",
                    "xhigh",
                ]
            },
        )
        self.assertEqual(
            binding["pricing"],
            {
                "currency": "USD",
                "prompt_per_1m": 10.0,
                "cached_input_per_1m": 1.0,
                "cache_write_per_1m": 12.5,
                "completion_per_1m": 50.0,
            },
        )
        self.assertEqual(
            binding["restrictions"],
            {
                "tools_protocols": ["openai/responses@1"],
                "long_context_pricing": {
                    "input_threshold_tokens": 272000,
                    "prompt_multiplier": 2.0,
                    "cached_input_multiplier": 2.0,
                    "cache_write_multiplier": 2.0,
                    "completion_multiplier": 1.5,
                },
                "unsupported_request_fields": {
                    "openai/chat-completions@1": [
                        "temperature",
                        "top_p",
                        "top_logprobs",
                        "logprobs",
                    ],
                    "openai/responses@1": [
                        "temperature",
                        "top_p",
                        "top_logprobs",
                    ],
                },
                "unsupported_include_values": ["message.output_text.logprobs"],
            },
        )

        evaluations = [
            item
            for item in resources["evaluations"]
            if item["model"] == "openai/gpt-6-astra"
        ]
        launch_evaluations = [
            item
            for item in evaluations
            if item["id"].startswith("openai/gpt-6-astra-launch-")
        ]
        self.assertEqual(len(launch_evaluations), 5)
        self.assertEqual(
            {item["benchmark"] for item in launch_evaluations},
            {
                "idavidrein/gpqa-diamond@1.0.0",
                "cais/humanitys-last-exam@1.0.0",
                "datacurve/deep-swe@1.1.0",
                "arc-prize/arc-agi-1@1.0.0",
                "arc-prize/arc-agi-2@1.0.0",
            },
        )
        self.assertTrue(
            all(
                item["reasoning_effort"] == "unspecified" for item in launch_evaluations
            )
        )
        self.assertTrue(
            all(
                item["subject"]["result_selection"]
                == "maximum_across_supported_efforts"
                for item in launch_evaluations
            )
        )
        self.assertTrue(
            all(
                item["evidence"]["provenance"] == "vendor_claimed"
                for item in launch_evaluations
            )
        )

        independent_evaluations = [
            item
            for item in evaluations
            if item["id"].startswith("independent/gpt-6-astra-")
        ]
        independent_efforts = {"low", "medium", "high", "xhigh", "max"}
        independent_benchmarks = {
            "idavidrein/gpqa-diamond@1.0.0",
            "cais/humanitys-last-exam@1.0.0",
            "harbor/terminal-bench@2.1.0",
            "scicode-bench/scicode@1.0.0",
        }
        self.assertEqual(len(independent_evaluations), 20)
        self.assertEqual(
            {
                (item["reasoning_effort"], item["benchmark"])
                for item in independent_evaluations
            },
            {
                (effort, benchmark)
                for effort in independent_efforts
                for benchmark in independent_benchmarks
            },
        )
        self.assertTrue(
            all(
                item["evidence"]["provenance"] == "third_party"
                and item["evidence"]["verification"] == "imported"
                and item["subject"]["run_kind"] == "independent"
                for item in independent_evaluations
            )
        )

        openai_inventory = next(
            creator
            for creator in manifest["inventory"]["physical"]["creators"]
            if creator["publisher"] == "OpenAI"
        )
        self.assertEqual(
            openai_inventory["representative_models"],
            ["openai/gpt-6.2-astra", "openai/gpt-6.2-sol", "openai/gpt-6.1-terra"],
        )

    def test_baidu_creator_has_exact_evidence_buckets_and_real_bindings(self) -> None:
        manifest, resources, _ = self._repository_catalog()
        baidu_models = {
            "baidu/ernie-5.1",
            "baidu/ernie-5.0",
            "baidu/ernie-4.5-300b-a47b",
        }
        creators = {
            creator["publisher"]: creator["representative_models"]
            for creator in manifest["inventory"]["physical"]["creators"]
        }
        self.assertEqual(set(creators["Baidu"]), baidu_models)

        models = {model["id"]: model for model in resources["models"]}
        self.assertEqual(
            models["baidu/ernie-4.5-300b-a47b"]["released_at"],
            "2025-06-30",
        )

        buckets = _evaluation_benchmarks_by_bucket(resources, baidu_models)
        self.assertGreaterEqual(
            len(buckets[("baidu/ernie-5.1", "unspecified", "vendor_claimed")]),
            5,
        )
        self.assertGreaterEqual(
            len(buckets[("baidu/ernie-5.0", "unspecified", "vendor_claimed")]),
            5,
        )
        self.assertGreaterEqual(
            len(buckets[("baidu/ernie-4.5-300b-a47b", "disabled", "third_party")]),
            5,
        )

        providers = {provider["id"]: provider for provider in resources["providers"]}
        ai_studio = providers["baidu-ai-studio"]
        self.assertEqual(
            ai_studio["default_base_url"],
            "https://aistudio.baidu.com/llm/lmapi/v3",
        )
        self.assertEqual(ai_studio["auth"]["strategy"], "bearer")
        self.assertEqual(
            ai_studio["path_overrides"]["openai/chat-completions@1#create"],
            "/chat/completions",
        )
        self.assertNotIn("featured", ai_studio["presentation"])
        expected_bindings = {
            ("baidu-ai-studio", "baidu/ernie-5.1", "ernie-5.1", "first_party"),
            ("baidu-qianfan", "baidu/ernie-5.0", "ernie-5.0", "first_party"),
            (
                "vllm",
                "baidu/ernie-4.5-300b-a47b",
                "baidu/ERNIE-4.5-300B-A47B-PT",
                "self_hosted",
            ),
            (
                "sglang",
                "baidu/ernie-4.5-300b-a47b",
                "baidu/ERNIE-4.5-300B-A47B-PT",
                "self_hosted",
            ),
        }
        actual_bindings = {
            (
                provider["id"],
                binding["catalog"],
                binding["id"],
                binding["relationship"],
            )
            for provider in resources["providers"]
            for binding in provider.get("models", [])
            if binding["catalog"] in baidu_models
        }
        self.assertTrue(expected_bindings.issubset(actual_bindings))

        evaluations = {
            evaluation["id"]: evaluation for evaluation in resources["evaluations"]
        }
        self.assertEqual(
            evaluations["baidu/ernie-5.1-release-deepsearchqa@1.0.0"]["metrics"],
            {"f1": 0.773},
        )
        self.assertEqual(
            evaluations["baidu/ernie-5.0-paper-simpleqa@1.0.0"]["metrics"],
            {"accuracy": 0.7401},
        )
        self.assertEqual(
            evaluations["independent/ernie-4.5-300b-a47b-critpt@1.0.0"]["metrics"],
            {"score": 0},
        )

    def test_tencent_hy4_cards_keep_published_harness_evidence(self) -> None:
        _, resources, _ = self._repository_catalog()
        hy4_models = {"tencent/hy4", "tencent/hy4-flash"}
        published_benchmarks = {
            "datacurve/deep-swe@1.1.0",
            "harbor/terminal-bench@4.0.0",
            "mercor/apex-agents@1.1.0",
            "zapier/automation-bench@1.0.6",
            "cais/humanitys-last-exam@1.0.0",
        }

        buckets = _evaluation_benchmarks_by_bucket(resources, hy4_models)
        self.assertEqual(
            buckets,
            {
                ("tencent/hy4", "high", "vendor_claimed"): published_benchmarks,
                ("tencent/hy4-flash", "enabled", "vendor_claimed"): (
                    published_benchmarks
                ),
            },
        )
        apex_records = [
            evaluation
            for evaluation in resources["evaluations"]
            if evaluation["model"] in hy4_models
            and evaluation["benchmark"] == "mercor/apex-agents@1.1.0"
        ]
        self.assertEqual(len(apex_records), 2)
        for evaluation in apex_records:
            self.assertEqual(
                evaluation["benchmark_profile"], "published-loop-250-steps"
            )
            self.assertEqual(evaluation["subject"]["max_steps"], 250)
            self.assertEqual(
                evaluation["subject"]["benchmark_revision"], "unspecified_by_source"
            )

        providers = {provider["id"]: provider for provider in resources["providers"]}
        openrouter_ids = {
            binding["catalog"]: binding["id"]
            for binding in providers["openrouter"]["models"]
            if binding.get("catalog") in hy4_models
        }
        self.assertEqual(
            openrouter_ids,
            {"tencent/hy4": "tencent/hy4", "tencent/hy4-flash": "tencent/hy4-flash"},
        )

    def test_nemotron_3_5_bf16_cards_bind_exact_checkpoint_evidence(self) -> None:
        _, resources, _ = self._repository_catalog()
        checkpoints = {
            "nvidia/nemotron-3.5-super-vl": (
                "NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"
            ),
            "nvidia/nemotron-3.5-bolt": "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16",
        }
        expected_benchmarks = {
            "nvidia/nemotron-3.5-super-vl": {
                "idavidrein/gpqa-diamond@1.0.0",
                "livecodebench/livecodebench@6.0.0",
                "swe-bench/verified@1.0.0",
                "swe-bench/pro@1.0.0",
                "harbor/terminal-bench@2.1.0",
            },
            "nvidia/nemotron-3.5-bolt": {
                "idavidrein/gpqa-diamond@1.0.0",
                "cais/humanitys-last-exam@1.0.0",
                "scicode-bench/scicode@1.0.0",
                "harbor/terminal-bench@2.1.0",
                "scale/mcp-atlas@1.0.0",
            },
        }

        buckets = _evaluation_benchmarks_by_bucket(resources, set(checkpoints))
        self.assertEqual(
            buckets,
            {
                ("nvidia/nemotron-3.5-super-vl", "high", "vendor_claimed"): (
                    expected_benchmarks["nvidia/nemotron-3.5-super-vl"]
                ),
                ("nvidia/nemotron-3.5-bolt", "unspecified", "vendor_claimed"): (
                    expected_benchmarks["nvidia/nemotron-3.5-bolt"]
                ),
            },
        )
        for evaluation in resources["evaluations"]:
            if evaluation["model"] in checkpoints:
                self.assertEqual(
                    evaluation["subject"]["variant"], checkpoints[evaluation["model"]]
                )
                self.assertEqual(evaluation["subject"]["precision"], "BF16")

        providers = {provider["id"]: provider for provider in resources["providers"]}
        vllm_bindings = {
            binding["catalog"]: binding
            for binding in providers["vllm"]["models"]
            if binding.get("catalog") in checkpoints
        }
        self.assertEqual(
            {model_id: binding["id"] for model_id, binding in vllm_bindings.items()},
            {
                model_id: f"nvidia/{checkpoint}"
                for model_id, checkpoint in checkpoints.items()
            },
        )
        for binding in vllm_bindings.values():
            self.assertEqual(binding["relationship"], "self_hosted")

    def test_meta_muse_evidence_matches_the_api_variants(self) -> None:
        _, resources, _ = self._repository_catalog()
        cases = [
            (
                "meta/muse-wonder-1.0",
                "muse-wonder",
                "max",
                {
                    "scicode-bench/scicode@1.0.0": ("score", 0.603009259259259),
                    "cais/humanitys-last-exam@1.0.0": ("accuracy", 0.500926784059314),
                    "artificial-analysis/gdp-pdf@1.0.0": ("all_pass", 0.306),
                    "artificial-analysis/critpt@1.0.0": ("score", 0.282857142857143),
                    "artificial-analysis/lcr@1.1.0": ("score", 0.806666666666667),
                },
            ),
            (
                "meta/muse-ember-1.0",
                "muse-ember-xhigh",
                "xhigh",
                {
                    "artificial-analysis/gdp-pdf@1.0.0": ("all_pass", 0.224),
                    "harbor/terminal-bench@4.0.0": ("resolved", 0.353535353535354),
                    "artificial-analysis/briefcase@1.1.0": ("elo", 1524.47),
                    "artificial-analysis/omniscience@1.1.0": (
                        "accuracy",
                        0.21366666666666667,
                    ),
                    "cais/hle-diamond@1.0.0": ("accuracy", 0.236),
                },
            ),
        ]
        for model, slug, effort, expected in cases:
            with self.subTest(model=model):
                records = [
                    r
                    for r in resources["evaluations"]
                    if r["model"] == model
                    and r["subject"].get("source_model_slug") == slug
                ]
                self.assertEqual({r["benchmark"] for r in records}, set(expected))
                for record in records:
                    self.assertEqual(record["reasoning_effort"], effort)
                    self.assertEqual(record["evidence"]["provenance"], "third_party")
                    metric, score = expected[record["benchmark"]]
                    self.assertEqual(record["metrics"][metric], score)

    def test_reflection_holds_a_reviewed_one_representative_exception(self) -> None:
        manifest, resources, _ = self._repository_catalog()
        creators = {
            creator["publisher"]: creator
            for creator in manifest["inventory"]["physical"]["creators"]
        }
        self.assertEqual(creators["Reflection"]["min_representatives"], 1)
        self.assertEqual(
            creators["Reflection"]["representative_models"], ["reflection/beam-1.0"]
        )

        buckets = _evaluation_benchmarks_by_bucket(resources, {"reflection/beam-1.0"})
        self.assertEqual(
            buckets,
            {
                ("reflection/beam-1.0", "max", "vendor_claimed"): {
                    "datacurve/deep-swe@1.1.0",
                    "swe-bench/pro@1.0.0",
                    "harbor/terminal-bench@2.1.0",
                    "swe-bench/verified@1.0.0",
                    "idavidrein/gpqa-diamond@1.0.0",
                }
            },
        )

        providers = {provider["id"]: provider for provider in resources["providers"]}
        reflection = providers["reflection"]
        self.assertEqual(
            reflection["default_base_url"], "https://api.reflection.ai/openai/v1"
        )
        self.assertEqual(reflection["reasoning_transport"], "top_level_effort")
        self.assertEqual(
            [
                (binding["catalog"], binding["id"], binding["relationship"])
                for binding in reflection["models"]
            ],
            [("reflection/beam-1.0", "Beam-1.0-501B-A23B", "first_party")],
        )

    def test_inclusionai_creator_lands_three_self_hosted_representatives(
        self,
    ) -> None:
        manifest, resources, _ = self._repository_catalog()
        ling_models = {
            "inclusionai/ling-3.1-flash",
            "inclusionai/ling-3.0-flash",
            "inclusionai/ling-3.0-flash-vl",
        }
        creators = {
            creator["publisher"]: creator
            for creator in manifest["inventory"]["physical"]["creators"]
        }
        self.assertEqual(
            set(creators["InclusionAI"]["representative_models"]), ling_models
        )
        self.assertNotIn("min_representatives", creators["InclusionAI"])

        buckets = _evaluation_benchmarks_by_bucket(resources, ling_models)
        self.assertEqual(
            buckets,
            {
                ("inclusionai/ling-3.1-flash", "unspecified", "vendor_claimed"): {
                    "harbor/terminal-bench@2.1.0",
                    "harbor/terminal-bench@4.0.0",
                    "swe-bench/pro@1.0.0",
                    "cais/humanitys-last-exam@1.0.0",
                    "scale/mcp-atlas@1.0.0",
                },
                ("inclusionai/ling-3.0-flash", "enabled", "vendor_claimed"): {
                    "swe-bench/pro@1.0.0",
                    "harbor/terminal-bench@2.1.0",
                    "scale/mcp-atlas@1.0.0",
                    "livecodebench/livecodebench@6.0.0",
                    "cais/humanitys-last-exam@1.0.0",
                },
                ("inclusionai/ling-3.0-flash-vl", "enabled", "vendor_claimed"): {
                    "mmmu-benchmark/mmmu-pro@1.0.0",
                    "mathllm/math-vision@1.0.0",
                    "google/countbench@1.0.0",
                    "moonshotai/worldvqa@1.0.0",
                    "minorjerry/webvoyager@1.0.0",
                },
            },
        )

        providers = {provider["id"]: provider for provider in resources["providers"]}
        bindings = {
            (provider_id, binding["catalog"]): binding
            for provider_id in ("sglang", "vllm", "openrouter")
            for binding in providers[provider_id]["models"]
            if binding.get("catalog") in ling_models
        }
        self.assertEqual(
            set(bindings),
            {
                ("sglang", "inclusionai/ling-3.1-flash"),
                ("sglang", "inclusionai/ling-3.0-flash"),
                ("sglang", "inclusionai/ling-3.0-flash-vl"),
                ("vllm", "inclusionai/ling-3.0-flash"),
                ("vllm", "inclusionai/ling-3.0-flash-vl"),
            },
        )
        for binding in bindings.values():
            self.assertEqual(binding["relationship"], "self_hosted")
        self.assertEqual(
            bindings[("sglang", "inclusionai/ling-3.1-flash")]["id"],
            "inclusionAI/Ling-3.1-flash",
        )

    def test_mistral_large_4_binding_distribution_and_high_evidence(self) -> None:
        _, resources, _ = self._repository_catalog()
        models = {item["id"]: item for item in resources["models"]}
        providers = {item["id"]: item for item in resources["providers"]}

        card = models["mistral/mistral-large-4"]
        self.assertEqual(
            card["distribution"],
            {
                "type": "open_weights",
                "source": "https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B",
                "license": "Mistral Ecosystem Open-Weight License",
            },
        )
        mistral_bindings = {
            binding["catalog"]: binding for binding in providers["mistral"]["models"]
        }
        binding = mistral_bindings["mistral/mistral-large-4"]
        self.assertEqual(binding["id"], "mistral-large-4-0")
        self.assertEqual(binding["relationship"], "first_party")
        self.assertEqual(binding["reasoning_transport"], "top_level_effort")

        expected = {
            "artificial-analysis/gdp-pdf@1.0.0": ("all_pass", 0.176),
            "harbor/terminal-bench@4.0.0": ("resolved", 0.247474747474747),
            "artificial-analysis/briefcase@1.1.0": ("elo", 1347.08),
            "artificial-analysis/omniscience@1.1.0": ("accuracy", 0.26),
            "cais/hle-diamond@1.0.0": ("accuracy", 0.173),
        }
        records = [
            r
            for r in resources["evaluations"]
            if r["model"] == "mistral/mistral-large-4"
            and r["subject"].get("source_model_slug") == "mistral-large-4"
        ]
        self.assertEqual({r["benchmark"] for r in records}, set(expected))
        for record in records:
            self.assertEqual(record["reasoning_effort"], "high")
            self.assertEqual(record["evidence"]["provenance"], "third_party")
            metric, score = expected[record["benchmark"]]
            self.assertEqual(record["metrics"][metric], score)

    def test_stepfun_creator_has_exact_efforts_and_real_bindings(self) -> None:
        manifest, resources, _ = self._repository_catalog()
        stepfun_models = {
            "stepfun/step-5",
            "stepfun/step-3.7-flash",
            "stepfun/step3-vl-10b",
        }
        creators = {
            creator["publisher"]: creator["representative_models"]
            for creator in manifest["inventory"]["physical"]["creators"]
        }
        self.assertEqual(set(creators["StepFun"]), stepfun_models)

        buckets = _evaluation_benchmarks_by_bucket(resources, stepfun_models)
        self.assertGreaterEqual(
            len(buckets[("stepfun/step-5", "unspecified", "third_party")]),
            5,
        )
        self.assertGreaterEqual(
            len(buckets[("stepfun/step-3.7-flash", "high", "third_party")]),
            5,
        )
        self.assertGreaterEqual(
            len(buckets[("stepfun/step3-vl-10b", "enabled", "third_party")]),
            5,
        )

        reasoning_families = {
            family["id"]: family for family in resources["reasoning_families"]
        }
        self.assertEqual(
            reasoning_families["step-3.7"]["levels"],
            ["low", "medium", "high"],
        )
        self.assertEqual(
            reasoning_families["step-5"]["levels"],
            ["low", "medium", "high", "xhigh", "max"],
        )
        self.assertNotIn("default", reasoning_families["step-5"])
        models = {model["id"]: model for model in resources["models"]}
        self.assertEqual(
            models["stepfun/step-5"]["limits"],
            {"context_window_size": 1_000_000, "max_output_tokens": 65_536},
        )
        providers = {provider["id"]: provider for provider in resources["providers"]}
        self.assertEqual(
            providers["stepfun"]["default_base_url"],
            "https://api.stepfun.ai/v1",
        )
        self.assertNotIn("featured", providers["stepfun"]["presentation"])
        vllm_bindings = {
            binding["catalog"]: binding
            for binding in providers["vllm"]["models"]
            if "catalog" in binding
        }
        self.assertEqual(
            vllm_bindings["stepfun/step3-vl-10b"]["restrictions"],
            {
                "minimum_vllm_version": "0.14.0rc2.dev143+gc0a350ca7",
                "trust_remote_code": True,
            },
        )
        expected_bindings = {
            (
                "stepfun",
                "stepfun/step-5",
                "step-5",
                "first_party",
            ),
            (
                "stepfun",
                "stepfun/step-5-preview",
                "step-5-preview",
                "first_party",
            ),
            (
                "stepfun",
                "stepfun/step-3.7-flash",
                "step-3.7-flash",
                "first_party",
            ),
            (
                "stepfun",
                "stepfun/step-3.5-flash",
                "step-3.5-flash",
                "first_party",
            ),
            (
                "vllm",
                "stepfun/step3-vl-10b",
                "stepfun-ai/Step3-VL-10B",
                "self_hosted",
            ),
            (
                "sglang",
                "stepfun/step3-vl-10b",
                "stepfun-ai/Step3-VL-10B",
                "self_hosted",
            ),
        }
        bound_stepfun_models = stepfun_models | {
            "stepfun/step-5-preview",
            "stepfun/step-3.5-flash",
        }
        actual_bindings = {
            (
                provider["id"],
                binding["catalog"],
                binding["id"],
                binding["relationship"],
            )
            for provider in resources["providers"]
            for binding in provider.get("models", [])
            if binding["catalog"] in bound_stepfun_models
        }
        self.assertTrue(expected_bindings.issubset(actual_bindings))

        evaluations = {
            evaluation["id"]: evaluation for evaluation in resources["evaluations"]
        }
        expected_step_5_metrics = {
            "independent/step-5-unspecified-gdp-pdf@1.1.0": {"all_pass": 0.332},
            "independent/step-5-unspecified-terminal-bench@4.1.0": {
                "resolved": 0.444444444444444
            },
            "independent/step-5-unspecified-briefcase@1.1.0": {
                "elo": 1475.46,
                "elo_lower": 1464.42,
                "elo_upper": 1487.06,
            },
            "independent/step-5-unspecified-omniscience@1.1.0": {
                "accuracy": 0.5013333333333333,
                "net_score": 32.13333333333333,
                "hallucination_rate": 0.3609625668449198,
            },
            "independent/step-5-unspecified-hle-diamond@1.0.0": {"accuracy": 0.435},
        }
        for evaluation_id, metrics in expected_step_5_metrics.items():
            evaluation = evaluations[evaluation_id]
            self.assertEqual(evaluation["reasoning_effort"], "unspecified")
            self.assertEqual(evaluation["evidence"]["provenance"], "third_party")
            self.assertEqual(evaluation["metrics"], metrics)
        self.assertEqual(
            evaluations["independent/step3-vl-10b-enabled-lcr@1.1.0"]["metrics"],
            {"score": 0},
        )

    def test_step_5_public_catalog_preserves_video_and_gdp_v11_methodology(
        self,
    ) -> None:
        _, resources, _ = catalog.load_and_validate()
        public = json.loads(catalog.WEBSITE_OUTPUT.read_text(encoding="utf-8"))
        for snapshot in (resources, public):
            models = {model["id"]: model for model in snapshot["models"]}
            step_5 = models["stepfun/step-5"]
            self.assertIn("video", step_5["capabilities"])
            self.assertIn("video", step_5["modalities"]["input"])

            evaluations = {
                evaluation["id"]: evaluation for evaluation in snapshot["evaluations"]
            }
            historical_snapshot = (
                "https://thelatent.co/score/releases/"
                "tli-2026-v1.0-2026-12-16-refresh-103/step-5"
            )
            for evaluation_id in (
                "independent/step-5-unspecified-terminal-bench@4.1.0",
                "independent/step-5-unspecified-briefcase@1.1.0",
            ):
                self.assertEqual(
                    evaluations[evaluation_id]["subject"]["corroborating_snapshot"],
                    historical_snapshot,
                )
            gdp = evaluations["independent/step-5-unspecified-gdp-pdf@1.1.0"]
            self.assertEqual(gdp["benchmark"], "artificial-analysis/gdp-pdf@1.1.0")
            self.assertEqual(
                gdp["subject"],
                {
                    "source_model": "Step 5",
                    "source_model_slug": "step-5",
                    "run_kind": "independent",
                    "methodology_source": "https://artificialanalysis.ai/evaluations/gdp-pdf",
                    "agent_harness": "Stirrup",
                    "task_count": 100,
                    "repeats": 5,
                    "document_input": "Original PDF",
                    "document_preparation": (
                        "Agent extracts text, runs OCR, or renders pages with tools "
                        "in the sandbox"
                    ),
                    "image_viewing_tool": "Available to models supporting image input",
                    "sandbox_network_access": False,
                    "judge": "GPT-6 Luna (medium)",
                    "judge_sessions_per_attempt": 5,
                    "grading": (
                        "Majority verdict per criterion across five agentic judge sessions; "
                        "all criteria must pass for all-pass"
                    ),
                },
            )

    def test_catalog_inventory_is_bound_and_includes_provider_baseline(self) -> None:
        _, resources, _ = self._repository_catalog()
        physical_models = {
            item["id"]: item
            for item in resources["models"]
            if item["kind"] == "physical"
        }
        provider_bindings = [
            {**binding, "provider": provider["id"]}
            for provider in resources["providers"]
            for binding in provider.get("models", [])
        ]
        self.assertGreaterEqual(len(provider_bindings), len(physical_models))

        bound_models = {item["catalog"] for item in provider_bindings}
        self.assertTrue(set(physical_models).issubset(bound_models))

        provider_ids = {provider["id"] for provider in resources["providers"]}
        self.assertTrue(
            {
                "agnes",
                "apodex",
                "baidu-ai-studio",
                "baidu-qianfan",
                "compactifai",
                "perplexity",
                "sarvam",
                "stepfun",
                "vllm",
                "sglang",
            }.issubset(provider_ids)
        )

    def test_provider_owns_its_model_bindings(self) -> None:
        resources_root = catalog.SOURCE_ROOT / "resources"
        self.assertTrue((resources_root / "providers").is_dir())
        self.assertFalse((resources_root / "offerings").exists())
        self.assertFalse((resources_root / "provider-models").exists())

        _, resources, _ = self._repository_catalog()
        physical_model_ids = {
            model["id"] for model in resources["models"] if model["kind"] == "physical"
        }
        self.assertTrue(
            all(
                {"catalog", "relationship", "id", "protocols"}.issubset(binding)
                for provider in resources["providers"]
                for binding in provider.get("models", [])
            )
        )
        relationships = {
            provider["id"]: {
                binding["relationship"] for binding in provider.get("models", [])
            }
            for provider in resources["providers"]
            if provider.get("models")
        }
        providers = {provider["id"]: provider for provider in resources["providers"]}
        self.assertEqual(providers["bedrock"]["models"], [])
        self.assertFalse(providers["bedrock"]["presentation"]["featured"])
        self.assertNotIn(
            "moonshot/kimi-k2.5",
            {binding["catalog"] for binding in providers["moonshot"]["models"]},
        )
        self.assertIn(
            "moonshot/kimi-k2.5",
            {binding["catalog"] for binding in providers["vllm"]["models"]},
        )
        self.assertEqual(
            next(
                binding
                for binding in providers["openrouter"]["models"]
                if binding["catalog"] == "amazon/nova-2-lite"
            )["id"],
            "amazon/nova-2-lite-v1",
        )
        self.assertEqual(
            relationships["baidu-qianfan"], {"first_party", "managed_cloud"}
        )
        self.assertEqual(relationships["baidu-ai-studio"], {"first_party"})
        for provider_id in ("openrouter", "compactifai", "deepinfra", "novita"):
            self.assertEqual(relationships[provider_id], {"gateway"})
        for provider_id in ("vllm", "sglang"):
            self.assertEqual(relationships[provider_id], {"self_hosted"})

        self.assertEqual(
            providers["perplexity"]["path_overrides"][
                "openai/chat-completions@1#create"
            ],
            "/v1/sonar",
        )
        self.assertEqual(
            next(
                binding
                for binding in providers["dashscope"]["models"]
                if binding["catalog"] == "qwen/qwen3.7-max"
            )["reasoning_transport"],
            "top_level_boolean",
        )
        for runtime in ("vllm", "sglang"):
            self.assertTrue(
                all(
                    binding["catalog"] in physical_model_ids
                    for binding in providers[runtime]["models"]
                )
            )

    def test_cloudflare_workers_ai_provider_contract_is_complete(self) -> None:
        _, resources, _ = self._repository_catalog()
        providers = {provider["id"]: provider for provider in resources["providers"]}
        provider = providers["cloudflare-workers-ai"]

        self.assertEqual(provider["display_name"], "Cloudflare Workers AI")
        self.assertEqual(provider["category"], "model_api")
        self.assertEqual(provider["support_tier"], "compatible")
        self.assertNotIn("default_base_url", provider)
        self.assertEqual(provider["protocols"], ["openai/chat-completions@1"])
        self.assertEqual(provider["default_protocol"], "openai/chat-completions@1")
        self.assertEqual(
            provider["supported_operations"],
            ["openai/chat-completions@1#create"],
        )
        self.assertEqual(
            provider["auth"],
            {
                "strategy": "bearer",
                "header": "Authorization",
                "prefix": "Bearer",
                "injected_header": "x-user-cloudflare-workers-ai-key",
            },
        )
        self.assertEqual(
            provider["presentation"],
            {"logo": "package:cloudflare", "monogram": "Cf", "monochrome": False},
        )
        self.assertEqual(
            provider["conformance"],
            {"status": "live_verified", "verified_at": "2026-09-19"},
        )
        self.assertNotIn("models", provider)

    def test_core_reasoning_families_match_native_control_surfaces(self) -> None:
        _, resources, _ = self._repository_catalog()
        families = {item["id"]: item for item in resources["reasoning_families"]}
        self.assertEqual(
            families["grok-4.6"]["levels"], ["low", "medium", "high", "xhigh"]
        )
        self.assertEqual(families["grok-4.6"]["default"], "high")
        self.assertEqual(families["grok-4.6"]["modes"], ["enabled"])
        self.assertEqual(families["claude-effort-always-on"]["modes"], ["adaptive"])
        self.assertEqual(
            families["claude-effort-adaptive"]["modes"],
            ["adaptive", "disabled"],
        )
        self.assertEqual(families["claude-effort-opt-in"]["default_mode"], "disabled")
        self.assertEqual(families["claude-effort-adaptive-medium"]["default"], "medium")
        self.assertEqual(
            families["claude-effort-adaptive-medium"]["modes"],
            ["adaptive", "disabled"],
        )
        for family, default_mode in (
            ("longcat-2.0", "enabled"),
            ("longcat-2.5", "disabled"),
        ):
            self.assertEqual(families[family]["type"], "chat_template_kwargs")
            self.assertEqual(families[family]["parameter"], "enable_thinking")
            self.assertEqual(families[family]["modes"], ["enabled", "disabled"])
            self.assertEqual(families[family]["default_mode"], default_mode)
        self.assertEqual(families["kimi-k3"]["levels"], ["low", "high", "max"])
        self.assertEqual(families["kimi-k3"]["default"], "max")
        self.assertEqual(families["hunyuan-hy4"]["levels"], ["high"])
        self.assertEqual(families["hunyuan-hy4"]["disabled"], "no_think")
        self.assertEqual(families["qwen3.8"]["activation_parameter"], "enable_thinking")
        self.assertEqual(families["qwen3.8"]["levels"], ["low", "medium", "xhigh"])
        self.assertEqual(families["qwen3.8"]["modes"], ["enabled", "disabled"])
        self.assertEqual(families["qwen3.8-always-on"]["modes"], ["enabled"])
        self.assertEqual(
            families["inkling"]["levels"],
            ["minimal", "low", "medium", "high", "xhigh", "max"],
        )
        self.assertEqual(families["glm"]["modes"], ["enabled", "disabled"])
        self.assertEqual(families["glm"]["default_mode"], "enabled")
        self.assertEqual(
            families["glm-5.2"],
            {
                "id": "glm-5.2",
                "type": "reasoning_effort",
                "parameter": "reasoning_effort",
                "activation_parameter": "enable_thinking",
                "levels": ["high", "max"],
                "default": "max",
                "modes": ["enabled", "disabled"],
                "default_mode": "enabled",
            },
        )
        self.assertEqual(
            families["minimax-m3"]["modes"],
            ["disabled", "adaptive", "enabled"],
        )
        self.assertEqual(families["minimax-m3"]["default_mode"], "adaptive")
        self.assertEqual(
            families["nemotron-super"]["effort_flags"], {"low": "low_effort"}
        )
        self.assertEqual(
            families["nemotron-ultra"]["effort_flags"],
            {"medium": "medium_effort"},
        )
        self.assertEqual(families["kimi-k2-always-on"]["modes"], ["enabled"])
        self.assertEqual(
            families["muse-glimmer"]["levels"],
            ["low", "medium", "high", "xhigh"],
        )
        self.assertEqual(families["mistral-none-high"]["levels"], ["high"])
        self.assertEqual(families["mistral-none-high"]["disabled"], "none")
        self.assertEqual(
            families["mistral-large-4"]["levels"], ["low", "medium", "high"]
        )
        self.assertEqual(families["mistral-large-4"]["default"], "high")
        self.assertEqual(families["mistral-large-4"]["modes"], ["enabled"])
        self.assertEqual(
            families["gemini-flash-four-level-minimal"]["levels"],
            ["minimal", "low", "medium", "high"],
        )
        self.assertEqual(
            families["gemini-flash-four-level-minimal"]["default"], "minimal"
        )

    def test_core_reasoning_model_and_provider_bindings(self) -> None:
        _, resources, _ = self._repository_catalog()
        models = {item["id"]: item for item in resources["models"]}
        providers = {item["id"]: item for item in resources["providers"]}

        expected_models = {
            "xai/grok-4.6": "grok-4.6",
            "xai/grok-4.7": "grok-4.6",
            "tencent/hy4-preview": "hunyuan-hy4",
            "tencent/hy4": "hunyuan-hy4",
            "tencent/hy4-flash": "hunyuan",
            "moonshot/kimi-k3": "kimi-k3",
            "moonshot/kimi-k3.1-pro": "kimi-k3",
            "moonshot/kimi-k2.7-code": "kimi-k2-always-on",
            "minimax/minimax-m3": "minimax-m3",
            "meituan/longcat-2.5": "longcat-2.5",
            "meituan/longcat-2.0": "longcat-2.0",
            "meta/muse-glimmer-30b": "muse-glimmer",
            "mistral/mistral-large-4": "mistral-large-4",
            "mistral/mistral-medium-3.5": "mistral-none-high",
            "mistral/mistral-small-4": "mistral-none-high",
            "qwen/qwen3.8-27b": "qwen3.8",
            "qwen/qwen3.8-2.4t-a95b": "qwen3.8-always-on",
            "zai/glm-5.2": "glm-5.2",
            "anthropic/claude-fable-5": "claude-effort-always-on",
            "anthropic/claude-fable-5.1": "claude-effort-always-on",
            "anthropic/claude-sonnet-5": "claude-effort-adaptive",
            "anthropic/claude-opus-4.8": "claude-effort-opt-in",
            "anthropic/claude-opus-5": "claude-effort-adaptive",
            "anthropic/claude-haiku-5.5": "claude-effort-adaptive-medium",
            "nvidia/nemotron-3.5-lightning": "nemotron-thinking-toggle",
            "nvidia/nemotron-3-super": "nemotron-super",
            "nvidia/nemotron-3-ultra": "nemotron-ultra",
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning": "nemotron-thinking-toggle",
            "nvidia/nemotron-cascade-2-30b-a3b": "nemotron-thinking-toggle",
            "nvidia/nemotron-cascade-8b": "nemotron-thinking-toggle",
            "nvidia/nemotron-3.5-super-vl": "nemotron-ultra",
            "nvidia/nemotron-3.5-bolt": "nemotron-ultra",
            "google/gemini-3.5-flash-lite": "gemini-flash-four-level-minimal",
            "inclusionai/ling-3.1-flash": "ling",
            "inclusionai/ling-3.0-flash": "ling",
            "inclusionai/ling-3.0-flash-vl": "ling",
            "reflection/beam-1.0": "reflection-beam",
        }
        self.assertEqual(
            {
                model_id: models[model_id].get("reasoning_family")
                for model_id in expected_models
            },
            expected_models,
        )
        self.assertEqual(
            providers["anthropic"]["reasoning_transport"], "output_config_effort"
        )
        self.assertEqual(providers["xai"]["reasoning_transport"], "top_level_effort")
        self.assertEqual(providers["longcat"]["reasoning_transport"], "thinking_object")
        self.assertEqual(providers["gemini"]["reasoning_transport"], "top_level_effort")
        gemini_bindings = {
            binding["catalog"]: binding for binding in providers["gemini"]["models"]
        }
        self.assertEqual(
            gemini_bindings["google/gemini-3.5-flash-lite"]["id"],
            "gemini-3.5-flash-lite",
        )
        zai_bindings = {
            binding["catalog"]: binding for binding in providers["zai"]["models"]
        }
        for model_id in (
            "zai/glm-5.2",
            "zai/glm-5.3",
            "zai/glm-5.3-flash",
            "zai/glm-5.4",
        ):
            self.assertEqual(
                zai_bindings[model_id]["reasoning_transport"],
                "thinking_object_effort",
            )
        moonshot_bindings = {
            binding["catalog"]: binding for binding in providers["moonshot"]["models"]
        }
        self.assertEqual(
            moonshot_bindings["moonshot/kimi-k2.7-code"]["reasoning_transport"],
            "thinking_object",
        )
        minimax_binding = next(
            binding
            for binding in providers["minimax"]["models"]
            if binding["catalog"] == "minimax/minimax-m3"
        )
        self.assertEqual(
            minimax_binding["reasoning_modes"], ["disabled", "adaptive", "enabled"]
        )
        for runtime in ("vllm", "sglang"):
            qwen_binding = next(
                binding
                for binding in providers[runtime]["models"]
                if binding["catalog"] == "qwen/qwen3.8-27b"
            )
            self.assertEqual(
                qwen_binding["reasoning_transport"],
                "top_level_effort_template_switch",
            )
        dashscope_qwen = next(
            binding
            for binding in providers["dashscope"]["models"]
            if binding["catalog"] == "qwen/qwen3.8-max"
        )
        self.assertEqual(
            dashscope_qwen["reasoning_transport"],
            "top_level_effort_boolean_switch",
        )
        self.assertIn("openai/responses@1", dashscope_qwen["protocols"])

    def test_frontier_context_limits_keep_exact_published_units(self) -> None:
        _, resources, _ = self._repository_catalog()
        models = {item["id"]: item for item in resources["models"]}

        openai_1050k = {
            model_id
            for model_id, model in models.items()
            if model.get("limits", {}).get("context_window_size")
            == OPENAI_LONG_CONTEXT_TOKENS
        }
        self.assertEqual(
            openai_1050k,
            {
                "openai/gpt-5.4",
                "openai/gpt-5.5",
                "openai/gpt-6-astra",
                "openai/gpt-6.2-astra",
                "openai/gpt-6.2-sol",
                "openai/gpt-6.1-terra",
                "openai/gpt-5.6-luna",
                "openai/gpt-5.6-sol",
                "openai/gpt-5.6-terra",
            },
            "1.05M is an exact published limit, not a rounded 1M display value",
        )
        self.assertEqual(
            models["zai/glm-5.1"]["limits"]["context_window_size"], 200_000
        )
        self.assertEqual(
            models["nvidia/nemotron-3-super"]["limits"]["context_window_size"],
            1_048_576,
        )
        self.assertEqual(
            models["nvidia/nemotron-3-ultra"]["limits"]["context_window_size"],
            1_048_576,
        )
        for model_id in (
            "zai/glm-5.2",
            "zai/glm-5.3",
            "zai/glm-5.3-flash",
            "zai/glm-5.4",
        ):
            self.assertEqual(
                models[model_id]["limits"]["context_window_size"],
                1_048_576,
            )
        for model_id in ("qwen/qwen3.8-max", "qwen/qwen3.7-max"):
            self.assertEqual(
                models[model_id]["limits"]["context_window_size"],
                1_000_000,
            )
        self.assertEqual(
            models["amazon/nova-premier-v1"]["limits"],
            {"context_window_size": 1_000_000, "max_output_tokens": 25_000},
        )
        self.assertEqual(
            models["amazon/nova-pro-v1"]["limits"],
            {"context_window_size": 300_000, "max_output_tokens": 5_000},
        )

    def test_every_model_reasoning_mode_materializes_default_slots_including_missing(
        self,
    ) -> None:
        manifest, resources, _ = self._repository_catalog()
        coverage = evaluation_coverage(
            resources, manifest["defaults"]["intelligence_index"]
        )
        slots: dict[tuple[str, str], list[dict[str, object]]] = {}
        for row in coverage:
            slots.setdefault((row["model"], row["reasoning_effort"]), []).append(row)
        self.assertTrue(slots)
        self.assertTrue(
            all(len(rows) == DEFAULT_INDEX_COMPONENT_COUNT for rows in slots.values())
        )
        self.assertTrue(
            all(
                len(
                    {
                        (
                            row["benchmark"],
                            tuple(row["benchmark_profiles"]),
                            row["metric"],
                        )
                        for row in rows
                    }
                )
                == DEFAULT_INDEX_COMPONENT_COUNT
                for rows in slots.values()
            )
        )
        self.assertEqual(
            {model["id"] for model in resources["models"]},
            {model for model, _ in slots},
        )
        qwen_low = slots[("qwen/qwen3.8-27b", "low")]
        self.assertEqual(len(qwen_low), DEFAULT_INDEX_COMPONENT_COUNT)
        self.assertEqual(
            {row["status"] for row in qwen_low},
            {"available", "missing"},
        )
        self.assertTrue(
            any(row["status"] == "available" for rows in slots.values() for row in rows)
        )

    def test_frontier_evaluation_coverage_keeps_unspecified_values_and_gaps(
        self,
    ) -> None:
        manifest, resources, _ = self._repository_catalog()
        coverage = evaluation_coverage(
            resources, manifest["defaults"]["intelligence_index"]
        )
        available: dict[tuple[str, str], set[str]] = {}
        for row in coverage:
            if row["status"] == "available":
                available.setdefault(
                    (row["model"], row["reasoning_effort"]), set()
                ).add(row["benchmark"])

        expected_counts = {
            ("deepseek/deepseek-v4-flash", "max"): 6,
            ("deepseek/deepseek-v4-pro", "max"): 6,
            ("zai/glm-5.3-flash", "max"): 4,
            ("qwen/qwen3.8-27b", "xhigh"): 5,
            ("tencent/hy3", "high"): 3,
            ("thinking-machines/inkling", "max"): 4,
            ("microsoft/mai-thinking-1", "unspecified"): 3,
            ("cohere/tiny-aya-global", "unspecified"): 1,
        }
        self.assertEqual(
            {key: len(available.get(key, set())) for key in expected_counts},
            expected_counts,
        )
        self.assertNotIn(
            "tiger-ai-lab/mmlu-pro@1.0.0",
            available[("zai/glm-5.3-flash", "max")],
        )
        self.assertNotIn(("qwen/qwen3.8-27b", "none"), available)
        for effort in ("low", "medium", "xhigh"):
            self.assertNotIn(
                "tiger-ai-lab/mmlu-pro@1.0.0",
                available[("qwen/qwen3.8-27b", effort)],
            )

    def test_glm_5_2_independent_max_runs_keep_their_exact_effort(self) -> None:
        _, resources, _ = self._repository_catalog()
        max_runs = [
            record
            for record in resources["evaluations"]
            if record["model"] == "zai/glm-5.2"
            and record.get("subject", {}).get("source_model") == "GLM-5.2 (max)"
        ]
        disabled_runs = [
            record
            for record in resources["evaluations"]
            if record["model"] == "zai/glm-5.2"
            and record.get("subject", {}).get("source_model")
            == "GLM-5.2 (Non-reasoning)"
        ]

        self.assertEqual(len(max_runs), 9)
        self.assertEqual(
            {record["reasoning_effort"] for record in max_runs},
            {"max"},
        )
        self.assertEqual(len(disabled_runs), 8)
        self.assertEqual(
            {record["reasoning_effort"] for record in disabled_runs},
            {"disabled"},
        )

    def test_third_party_measurements_have_an_auditable_run_identity(
        self,
    ) -> None:
        _, resources, _ = self._repository_catalog()
        third_party = [
            record
            for record in resources["evaluations"]
            if record["evidence"]["provenance"] == "third_party"
        ]
        self.assertTrue(third_party)
        official_source_kinds = {
            "official_vendor_republication",
            "official_cross-vendor_comparison",
            "official_model_card",
        }
        for record in third_party:
            self.assertTrue(record["evidence"]["source"].startswith("https://"))
            subject = record["subject"]
            if subject.get("source_kind") in official_source_kinds:
                continue
            self.assertEqual(subject.get("run_kind"), "independent")
            self.assertTrue(subject.get("source_model"))
            self.assertRegex(subject.get("source_model_slug", ""), catalog.SLUG)

    def test_fireworks_serverless_model_ids_are_not_stale(self) -> None:
        _, resources, _ = self._repository_catalog()
        providers = {provider["id"]: provider for provider in resources["providers"]}
        fireworks = providers["fireworks"]
        expected_mappings = {
            "meta/muse-glimmer-30b": "accounts/fireworks/models/muse-glimmer-30b",
            "meta/muse-spark-open": "accounts/fireworks/models/muse-spark-open",
            "moonshot/kimi-k3": "accounts/fireworks/models/kimi-k3",
            "thinking-machines/inkling": "accounts/fireworks/models/inkling",
        }
        actual_mappings = {
            binding["catalog"]: binding["id"] for binding in fireworks["models"]
        }
        self.assertEqual(actual_mappings, expected_mappings)

    def test_fireworks_serverless_mappings_have_no_duplicates(self) -> None:
        _, resources, _ = self._repository_catalog()
        providers = {provider["id"]: provider for provider in resources["providers"]}
        fireworks = providers["fireworks"]
        bindings = fireworks["models"]
        native_ids = [binding["id"] for binding in bindings]
        self.assertEqual(len(native_ids), len(set(native_ids)))
        model_protocol_pairs = [
            (binding["catalog"], protocol)
            for binding in bindings
            for protocol in binding["protocols"]
        ]
        self.assertEqual(len(model_protocol_pairs), len(set(model_protocol_pairs)))

    def test_fireworks_models_use_supported_protocols(self) -> None:
        _, resources, _ = self._repository_catalog()
        providers = {provider["id"]: provider for provider in resources["providers"]}
        fireworks = providers["fireworks"]
        expected_protocols = {"openai/chat-completions@1"}
        self.assertEqual(expected_protocols, set(fireworks["protocols"]))
        for binding in fireworks["models"]:
            self.assertEqual(set(binding["protocols"]), expected_protocols)

    def test_together_serverless_mappings_match_the_dated_catalog(self) -> None:
        _, resources, _ = self._repository_catalog()
        together = next(
            provider
            for provider in resources["providers"]
            if provider["id"] == "together"
        )
        models = {model["id"]: model for model in resources["models"]}
        expected: dict[str, tuple[str, float, float, float, int, str | None]] = {
            "minimax/minimax-m3": (
                "MiniMaxAI/MiniMax-M3",
                0.30,
                0.06,
                1.20,
                524288,
                "FP4",
            ),
            "moonshot/kimi-k3": (
                "moonshotai/Kimi-K3",
                3.00,
                0.30,
                15.00,
                1048576,
                None,
            ),
            "zai/glm-5.2": ("zai-org/GLM-5.2", 1.40, 0.26, 4.40, 1048575, "FP4"),
        }
        bindings = together["models"]
        self.assertEqual(len(bindings), 3)
        self.assertEqual(
            {binding["catalog"]: binding["id"] for binding in bindings},
            {model_id: facts[0] for model_id, facts in expected.items()},
        )
        self.assertEqual(len({binding["id"] for binding in bindings}), 3)
        self.assertEqual(
            len({models[binding["catalog"]]["publisher"] for binding in bindings}), 3
        )
        for binding in bindings:
            with self.subTest(model=binding["catalog"]):
                _, prompt, cached, completion, context, quantization = expected[
                    binding["catalog"]
                ]
                self.assertEqual(binding["relationship"], "managed_cloud")
                self.assertEqual(binding["lifecycle"], "active")
                self.assertIn("chat", models[binding["catalog"]]["capabilities"])
                self.assertEqual(
                    binding["pricing"],
                    {
                        "currency": "USD",
                        "prompt_per_1m": prompt,
                        "cached_input_per_1m": cached,
                        "completion_per_1m": completion,
                    },
                )
                restrictions: dict[str, int | str] = {"context_window_size": context}
                if quantization is not None:
                    restrictions["quantization"] = quantization
                self.assertEqual(binding["restrictions"], restrictions)
                self.assertEqual(
                    binding["verification"],
                    {
                        "status": "claimed",
                        "verified_at": "2026-09-16",
                        "source": "https://docs.together.ai/docs/serverless/models",
                    },
                )

    def test_together_mappings_claim_only_supported_chat_operations(self) -> None:
        _, resources, _ = self._repository_catalog()
        together = next(
            provider
            for provider in resources["providers"]
            if provider["id"] == "together"
        )
        protocol = "openai/chat-completions@1"
        self.assertEqual(together["default_base_url"], "https://api.together.ai/v1")
        self.assertEqual(together["protocols"], [protocol])
        self.assertEqual(together["default_protocol"], protocol)
        self.assertEqual(
            together["supported_operations"],
            [f"{protocol}#create", f"{protocol}#list_models"],
        )
        for binding in together["models"]:
            self.assertEqual(binding["protocols"], [protocol])


if __name__ == "__main__":
    unittest.main()
