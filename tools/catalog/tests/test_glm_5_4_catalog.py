"""GLM-5.4 keeps its Z.ai thinking controls and published max evaluations exact."""

from __future__ import annotations

import json
import unittest

from test_generate_model_catalog import DEFAULT_INDEX_ID, catalog


class GLM54CatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.snapshot = json.loads(catalog.render_outputs()[catalog.WEBSITE_OUTPUT])

    def test_zai_mapping_exposes_enabled_only_thinking_and_three_efforts(self) -> None:
        providers = {item["id"]: item for item in self.snapshot["providers"]}
        zai = providers["zai"]
        self.assertEqual(zai["default_base_url"], "https://api.z.ai/api/paas/v4")
        self.assertEqual(zai["reasoning_transport"], "thinking_object")
        binding = next(
            item for item in zai["models"] if item["catalog"] == "zai/glm-5.4"
        )
        self.assertEqual(binding["id"], "glm-5.4")
        self.assertEqual(binding["protocols"], ["openai/chat-completions@1"])
        self.assertEqual(binding["reasoning_transport"], "thinking_object_effort")
        self.assertEqual(
            binding["pricing"],
            {
                "currency": "USD",
                "prompt_per_1m": 1.4,
                "cached_input_per_1m": 0.26,
                "completion_per_1m": 4.4,
            },
        )

        families = {item["id"]: item for item in self.snapshot["reasoning_families"]}
        family = families["glm-5.3"]
        self.assertEqual(family["type"], "reasoning_effort")
        self.assertEqual(family["parameter"], "reasoning_effort")
        self.assertEqual(family["levels"], ["low", "high", "max"])
        self.assertEqual(family["default"], "max")
        self.assertEqual(family["modes"], ["enabled"])
        self.assertEqual(family["default_mode"], "enabled")
        self.assertNotIn("disabled", family)

        model = next(
            item for item in self.snapshot["models"] if item["id"] == "zai/glm-5.4"
        )
        self.assertEqual(model["reasoning_family"], "glm-5.3")
        self.assertEqual(model["distribution"]["type"], "proprietary_api")
        self.assertEqual(model["limits"]["context_window_size"], 1_048_576)
        self.assertEqual(model["limits"]["max_output_tokens"], 131_072)

    def test_published_max_records_preserve_original_metrics_and_provenance(
        self,
    ) -> None:
        expected = {
            "artificial-analysis/gdp-pdf@1.0.0": (
                "published-standard",
                {"all_pass": 0.216},
            ),
            "harbor/terminal-bench@4.1.0": (
                "independent-agent",
                {"resolved": 0.464646464646465},
            ),
            "artificial-analysis/briefcase@1.1.0": (
                "independent-agent",
                {"elo": 1653.01, "elo_lower": 1642.77, "elo_upper": 1664.34},
            ),
            "artificial-analysis/omniscience@1.1.0": (
                "independent-standard",
                {
                    "accuracy": 0.26033333333333336,
                    "net_score": 17.2,
                    "hallucination_rate": 0.11942316358720144,
                },
            ),
            "cais/hle-diamond@1.0.0": (
                "independent-full-1000-no-tools",
                {"accuracy": 0.369},
            ),
        }
        records = [
            item
            for item in self.snapshot["evaluations"]
            if item["model"] == "zai/glm-5.4"
        ]
        self.assertEqual(len(records), 5)
        self.assertEqual(
            {item["benchmark"]: item["benchmark_profile"] for item in records},
            {benchmark: profile for benchmark, (profile, _) in expected.items()},
        )
        for record in records:
            profile, metrics = expected[record["benchmark"]]
            self.assertEqual(record["benchmark_profile"], profile)
            self.assertEqual(record["reasoning_effort"], "max")
            self.assertEqual(record["metrics"], metrics)
            self.assertEqual(record["subject"]["run_kind"], "independent")
            self.assertEqual(record["subject"]["source_model"], "GLM-5.4 (Max)")
            self.assertEqual(record["subject"]["source_model_slug"], "glm-5-4")
            self.assertEqual(record["evidence"]["provenance"], "third_party")
            self.assertEqual(record["evidence"]["verification"], "imported")
            self.assertEqual(
                record["evidence"]["source"],
                "https://artificialanalysis.ai/models/glm-5-4",
            )

    def test_max_records_do_not_fill_the_default_index(self) -> None:
        rows = [
            item
            for item in self.snapshot["index_results"]
            if item["model"] == "zai/glm-5.4" and item["index"] == DEFAULT_INDEX_ID
        ]
        self.assertEqual(
            {row["reasoning_effort"] for row in rows},
            {"low", "high", "max"},
        )
        for row in rows:
            self.assertEqual(row["status"], "missing")
            self.assertIsNone(row["score"])
            self.assertEqual(row["coverage"], 0)


if __name__ == "__main__":
    unittest.main()
