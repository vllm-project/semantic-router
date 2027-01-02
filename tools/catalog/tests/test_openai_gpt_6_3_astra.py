"""GPT-6.3 Astra keeps its provider contract and fixed-xhigh evidence exact."""

from __future__ import annotations

import json
import unittest

from test_generate_model_catalog import catalog


class GPT63AstraCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.snapshot = json.loads(catalog.render_outputs()[catalog.WEBSITE_OUTPUT])

    def test_openai_mapping_uses_the_native_id_and_fixed_efforts(self) -> None:
        provider = next(
            item for item in self.snapshot["providers"] if item["id"] == "openai"
        )
        binding = next(
            item
            for item in provider["models"]
            if item["catalog"] == "openai/gpt-6.3-astra"
        )
        self.assertEqual(binding["id"], "gpt-6.3-astra")
        self.assertEqual(
            binding["protocols"],
            ["openai/chat-completions@1", "openai/responses@1"],
        )
        self.assertEqual(
            binding["reasoning_efforts"],
            ["low", "medium", "high", "xhigh", "max"],
        )
        self.assertEqual(
            binding["reasoning_efforts_by_protocol"],
            {"openai/chat-completions@1": ["low", "medium", "high", "xhigh"]},
        )
        self.assertEqual(provider["reasoning_transport"], "top_level_effort")

    def test_published_xhigh_records_keep_exact_versions_and_metrics(self) -> None:
        expected = {
            "artificial-analysis/gdp-pdf@1.1.0": (
                "published-standard",
                {"all_pass": 0.47},
            ),
            "harbor/terminal-bench@4.1.0": (
                "independent-agent",
                {"resolved": 0.666666666666667},
            ),
            "artificial-analysis/briefcase@1.1.0": (
                "independent-agent",
                {"elo": 1689.2, "elo_lower": 1678.3, "elo_upper": 1701.05},
            ),
            "artificial-analysis/omniscience@1.1.0": (
                "independent-standard",
                {
                    "accuracy": 0.6516666666666666,
                    "net_score": 44.9,
                    "hallucination_rate": 0.5818181818181818,
                },
            ),
            "cais/hle-diamond@1.0.0": (
                "independent-full-1000-no-tools",
                {"accuracy": 0.691},
            ),
        }
        records = [
            item
            for item in self.snapshot["evaluations"]
            if item["model"] == "openai/gpt-6.3-astra"
        ]
        self.assertEqual(
            {item["benchmark"]: item["benchmark_profile"] for item in records},
            {benchmark: profile for benchmark, (profile, _) in expected.items()},
        )
        for record in records:
            profile, metrics = expected[record["benchmark"]]
            self.assertEqual(record["benchmark_profile"], profile)
            self.assertEqual(record["reasoning_effort"], "xhigh")
            self.assertEqual(record["metrics"], metrics)
            self.assertEqual(record["subject"]["run_kind"], "independent")
            self.assertEqual(
                record["subject"]["source_model_slug"], "gpt-6-3-astra-xhigh"
            )
            self.assertEqual(record["evidence"]["provenance"], "third_party")
            self.assertEqual(record["evidence"]["verification"], "imported")
            self.assertEqual(
                record["evidence"]["source"],
                "https://artificialanalysis.ai/models/gpt-6-3-astra",
            )

    def test_terminal_bench_41_keeps_the_published_agent_methodology(self) -> None:
        record = next(
            item
            for item in self.snapshot["evaluations"]
            if item["model"] == "openai/gpt-6.3-astra"
            and item["benchmark"] == "harbor/terminal-bench@4.1.0"
        )
        self.assertEqual(
            {
                key: record["subject"][key]
                for key in (
                    "agent_harness",
                    "task_count",
                    "repeats",
                    "scoring",
                    "max_steps",
                    "context_compaction",
                )
            },
            {
                "agent_harness": "mini-swe-agent",
                "task_count": 66,
                "repeats": 3,
                "scoring": "pass@1",
                "max_steps": 500,
                "context_compaction": False,
            },
        )


if __name__ == "__main__":
    unittest.main()
