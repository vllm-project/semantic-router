"""Qwen4 evidence stays on exact effort and benchmark-version buckets."""

from __future__ import annotations

import json
import unittest

from test_generate_model_catalog import DEFAULT_INDEX_ID, catalog

EXPECTED_EVALUATIONS = {
    "qwen/qwen4-max": {
        "artificial-analysis/gdp-pdf@1.0.0": (
            "published-standard",
            {"all_pass": 0.262},
        ),
        "harbor/terminal-bench@4.0.0": (
            "independent-agent",
            {"resolved": 0.484848484848485},
        ),
        "artificial-analysis/briefcase@1.1.0": (
            "independent-agent",
            {"elo": 1686.07, "elo_lower": 1675.59, "elo_upper": 1696.55},
        ),
        "artificial-analysis/omniscience@1.1.0": (
            "independent-standard",
            {
                "accuracy": 0.437,
                "net_score": 27.7,
                "hallucination_rate": 0.2841918294849023,
            },
        ),
        "cais/hle-diamond@1.0.0": (
            "independent-full-1000-no-tools",
            {"accuracy": 0.449},
        ),
    },
    "qwen/qwen4-35b-a3b": {
        "artificial-analysis/gdp-pdf@1.0.0": (
            "published-standard",
            {"all_pass": 0.156},
        ),
        "harbor/terminal-bench@4.1.0": (
            "independent-agent",
            {"resolved": 0.212121212121212},
        ),
        "artificial-analysis/briefcase@1.1.0": (
            "independent-agent",
            {"elo": 1485.85, "elo_lower": 1475.5, "elo_upper": 1497.09},
        ),
        "artificial-analysis/omniscience@1.1.0": (
            "independent-standard",
            {
                "accuracy": 0.18933333333333333,
                "net_score": 2.3666666666666667,
                "hallucination_rate": 0.20435855263157895,
            },
        ),
        "cais/hle-diamond@1.0.0": (
            "independent-full-1000-no-tools",
            {"accuracy": 0.111},
        ),
    },
}


class Qwen4CatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.snapshot = json.loads(catalog.render_outputs()[catalog.WEBSITE_OUTPUT])

    def test_dashscope_mappings_use_native_ids_and_provider_transport(self) -> None:
        providers = {item["id"]: item for item in self.snapshot["providers"]}
        dashscope = providers["dashscope"]
        self.assertEqual(
            dashscope["default_base_url"],
            "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        )
        self.assertEqual(dashscope["reasoning_transport"], "top_level_effort")
        bindings = {item["catalog"]: item for item in dashscope["models"]}
        for model, native_id in {
            "qwen/qwen4-max": "qwen4-max",
            "qwen/qwen4-35b-a3b": "qwen4-35b-a3b",
        }.items():
            with self.subTest(model=model):
                binding = bindings[model]
                self.assertEqual(binding["id"], native_id)
                self.assertEqual(binding["protocols"], ["openai/chat-completions@1"])
                self.assertEqual(
                    binding["reasoning_transport"],
                    "top_level_effort_boolean_switch",
                )

    def test_qwen4_family_and_model_cards(self) -> None:
        families = {item["id"]: item for item in self.snapshot["reasoning_families"]}
        self.assertEqual(families["qwen4"]["activation_parameter"], "enable_thinking")
        self.assertEqual(families["qwen4"]["levels"], ["low", "high", "xhigh"])
        self.assertEqual(families["qwen4"]["default"], "high")
        self.assertEqual(families["qwen4"]["modes"], ["enabled", "disabled"])
        models = {item["id"]: item for item in self.snapshot["models"]}
        for model in EXPECTED_EVALUATIONS:
            with self.subTest(model=model):
                self.assertEqual(models[model]["reasoning_family"], "qwen4")
                self.assertEqual(
                    models[model]["limits"]["context_window_size"], 1_000_000
                )
                self.assertEqual(models[model]["limits"]["max_output_tokens"], 262_144)
        qwen4_35b = models["qwen/qwen4-35b-a3b"]
        self.assertIn("video", qwen4_35b["modalities"]["input"])
        self.assertIn("video", qwen4_35b["capabilities"])
        self.assertEqual(qwen4_35b["distribution"]["type"], "open_weights")
        self.assertEqual(
            qwen4_35b["distribution"]["source"],
            "https://huggingface.co/Qwen/Qwen4-35B-A3B",
        )
        self.assertEqual(qwen4_35b["distribution"]["license"], "Apache-2.0")

    def test_published_xhigh_records_use_exact_benchmark_definitions(self) -> None:
        for model, expected in EXPECTED_EVALUATIONS.items():
            with self.subTest(model=model):
                records = [
                    item
                    for item in self.snapshot["evaluations"]
                    if item["model"] == model
                ]
                self.assertEqual(
                    {item["benchmark"]: item["benchmark_profile"] for item in records},
                    {
                        benchmark: profile
                        for benchmark, (profile, _) in expected.items()
                    },
                )
                for record in records:
                    profile, metrics = expected[record["benchmark"]]
                    self.assertEqual(record["benchmark_profile"], profile)
                    self.assertEqual(record["reasoning_effort"], "xhigh")
                    self.assertEqual(record["metrics"], metrics)
                    self.assertEqual(record["subject"]["run_kind"], "independent")
                    slug = model.removeprefix("qwen/")
                    self.assertEqual(record["subject"]["source_model_slug"], slug)
                    self.assertEqual(record["evidence"]["provenance"], "third_party")
                    self.assertEqual(record["evidence"]["verification"], "imported")
                    self.assertEqual(
                        record["evidence"]["source"],
                        f"https://artificialanalysis.ai/models/{slug}",
                    )

    def test_xhigh_records_do_not_fill_the_default_index(self) -> None:
        for model in EXPECTED_EVALUATIONS:
            with self.subTest(model=model):
                rows = [
                    item
                    for item in self.snapshot["index_results"]
                    if item["model"] == model and item["index"] == DEFAULT_INDEX_ID
                ]
                self.assertEqual(
                    {row["reasoning_effort"] for row in rows},
                    {"low", "high", "xhigh"},
                )
                for row in rows:
                    self.assertEqual(row["status"], "missing")
                    self.assertIsNone(row["score"])
                    self.assertEqual(row["coverage"], 0)


if __name__ == "__main__":
    unittest.main()
