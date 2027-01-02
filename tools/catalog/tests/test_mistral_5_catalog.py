"""Mistral 5 Nano and Flash keep their first-party controls and max evaluations exact."""

from __future__ import annotations

import json
import unittest

from test_generate_model_catalog import DEFAULT_INDEX_ID, catalog

MODELS = {
    "mistral/mistral-5-nano": {
        "native_id": "mistral-5-0-nano",
        "source_model": "Mistral 5 Nano (Max)",
        "weights": "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "pricing": (0.105, 0.0125, 0.30),
        "metrics": {
            "artificial-analysis/gdp-pdf@1.1.0": {"all_pass": 0.456},
            "harbor/terminal-bench@4.1.0": {"resolved": 0.328282828282828},
            "artificial-analysis/briefcase@1.1.0": {
                "elo": 1590.17,
                "elo_lower": 1580.26,
                "elo_upper": 1601.04,
            },
            "artificial-analysis/omniscience@1.1.0": {
                "accuracy": 0.19666666666666666,
                "net_score": 5.5,
                "hallucination_rate": 0.17634854771784234,
            },
            "cais/hle-diamond@1.0.0": {"accuracy": 0.246},
        },
    },
    "mistral/mistral-5-flash": {
        "native_id": "mistral-5-0-flash",
        "source_model": "Mistral 5 Flash (Max)",
        "weights": "https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview",
        "pricing": (0.21, 0.025, 0.60),
        "metrics": {
            "artificial-analysis/gdp-pdf@1.1.0": {"all_pass": 0.478},
            "harbor/terminal-bench@4.1.0": {"resolved": 0.444444444444444},
            "artificial-analysis/briefcase@1.1.0": {
                "elo": 1672.71,
                "elo_lower": 1661.42,
                "elo_upper": 1685.27,
            },
            "artificial-analysis/omniscience@1.1.0": {
                "accuracy": 0.36733333333333335,
                "net_score": 8.2,
                "hallucination_rate": 0.45100105374077976,
            },
            "cais/hle-diamond@1.0.0": {"accuracy": 0.327},
        },
    },
}


class Mistral5CatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.snapshot = json.loads(catalog.render_outputs()[catalog.WEBSITE_OUTPUT])

    def test_family_is_always_on_with_three_efforts(self) -> None:
        families = {item["id"]: item for item in self.snapshot["reasoning_families"]}
        family = families["mistral-5"]
        self.assertEqual(family["type"], "reasoning_effort")
        self.assertEqual(family["parameter"], "reasoning_effort")
        self.assertEqual(family["levels"], ["low", "high", "max"])
        self.assertEqual(family["default"], "high")
        self.assertEqual(family["modes"], ["enabled"])
        self.assertEqual(family["default_mode"], "enabled")
        self.assertNotIn("disabled", family)

    def test_cards_and_bindings_match_the_release(self) -> None:
        models = {item["id"]: item for item in self.snapshot["models"]}
        providers = {item["id"]: item for item in self.snapshot["providers"]}
        bindings = {item["catalog"]: item for item in providers["mistral"]["models"]}
        for model_id, expected in MODELS.items():
            with self.subTest(model=model_id):
                card = models[model_id]
                self.assertEqual(card["reasoning_family"], "mistral-5")
                self.assertEqual(card["lifecycle"], "experimental")
                self.assertEqual(card["limits"]["context_window_size"], 1_048_576)
                self.assertEqual(card["limits"]["max_output_tokens"], 262_144)
                self.assertEqual(card["modalities"]["input"], ["text", "image"])
                self.assertEqual(card["distribution"]["source"], expected["weights"])
                binding = bindings[model_id]
                self.assertEqual(binding["id"], expected["native_id"])
                self.assertEqual(binding["relationship"], "first_party")
                self.assertEqual(binding["protocols"], ["openai/chat-completions@1"])
                self.assertEqual(binding["reasoning_transport"], "top_level_effort")
                prompt, cached, completion = expected["pricing"]
                self.assertEqual(
                    binding["pricing"],
                    {
                        "currency": "USD",
                        "prompt_per_1m": prompt,
                        "cached_input_per_1m": cached,
                        "completion_per_1m": completion,
                    },
                )

    def test_max_records_preserve_published_metrics(self) -> None:
        for model_id, expected in MODELS.items():
            with self.subTest(model=model_id):
                records = [
                    item
                    for item in self.snapshot["evaluations"]
                    if item["model"] == model_id
                ]
                self.assertEqual(len(records), len(expected["metrics"]))
                self.assertEqual(
                    {item["benchmark"]: item["metrics"] for item in records},
                    expected["metrics"],
                )
                for record in records:
                    self.assertEqual(record["reasoning_effort"], "max")
                    self.assertEqual(
                        record["subject"]["source_model"], expected["source_model"]
                    )
                    self.assertEqual(record["subject"]["run_kind"], "independent")
                    self.assertEqual(
                        record["subject"]["source_model_slug"], expected["native_id"]
                    )
                    self.assertEqual(record["evidence"]["provenance"], "third_party")
                    self.assertEqual(
                        record["evidence"]["source"],
                        f"https://artificialanalysis.ai/models/{expected['native_id']}",
                    )

    def test_max_records_do_not_fill_the_default_index(self) -> None:
        for model_id in MODELS:
            rows = [
                item
                for item in self.snapshot["index_results"]
                if item["model"] == model_id and item["index"] == DEFAULT_INDEX_ID
            ]
            self.assertEqual(
                {row["reasoning_effort"] for row in rows}, {"low", "high", "max"}
            )
            for row in rows:
                self.assertEqual(row["status"], "missing")
                self.assertIsNone(row["score"])


if __name__ == "__main__":
    unittest.main()
