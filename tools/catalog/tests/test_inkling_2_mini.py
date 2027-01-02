import json
import unittest
from pathlib import Path


class Inkling2MiniTests(unittest.TestCase):
    model_id = "thinking-machines/inkling-2-mini"

    @classmethod
    def setUpClass(cls) -> None:
        root = Path(__file__).resolve().parents[3]
        cls.catalog = json.loads(
            (root / "website/static/model-catalog/catalog.json").read_text()
        )

    def test_deepinfra_chat_binding(self) -> None:
        models = {m["id"]: m for m in self.catalog["models"]}
        model = models[self.model_id]
        self.assertEqual(model["distribution"]["license"], "Apache-2.0")
        self.assertEqual(
            model["distribution"]["source"],
            "https://huggingface.co/thinkingmachines/Inkling-2-Mini",
        )
        self.assertEqual(
            model["modalities"], {"input": ["text", "image"], "output": ["text"]}
        )
        self.assertEqual(model["limits"]["context_window_size"], 1048576)
        self.assertTrue(
            {"chat", "vision", "reasoning", "tools", "structured_output"}.issubset(
                model["capabilities"]
            )
        )
        families = {f["id"]: f for f in self.catalog["reasoning_families"]}
        family = families[model["reasoning_family"]]
        self.assertEqual(family["levels"], ["none", "low", "medium", "high", "xhigh"])
        self.assertEqual(family["default"], "high")
        self.assertEqual(family["modes"], ["enabled"])
        self.assertNotIn("disabled", family)

        providers = {p["id"]: p for p in self.catalog["providers"]}
        deepinfra = providers["deepinfra"]
        self.assertEqual(deepinfra["reasoning_transport"], "reasoning_object")
        bindings = {b["catalog"]: b for b in deepinfra["models"]}
        binding = bindings[self.model_id]
        self.assertEqual(binding["relationship"], "gateway")
        self.assertEqual(binding["id"], "thinkingmachines/Inkling-2-Mini")
        self.assertEqual(binding["protocols"], ["openai/chat-completions@1"])
        self.assertEqual(binding["reasoning_transport"], "top_level_effort")

    def test_one_independent_evaluation_group(self) -> None:
        expected = {
            "artificial-analysis/briefcase@1.1.0": (
                "independent-agent",
                {"elo": 1263.39},
            ),
            "artificial-analysis/omniscience@1.1.0": (
                "independent-standard",
                {
                    "accuracy": 0.20533333333333334,
                    "net_score": -8.566666666666666,
                    "hallucination_rate": 0.3661912751677852,
                },
            ),
            "artificial-analysis/gdp-pdf@1.0.0": (
                "published-standard",
                {"all_pass": 0.168},
            ),
            "cais/hle-diamond@1.0.0": (
                "independent-full-1000-no-tools",
                {"accuracy": 0.152},
            ),
            "harbor/terminal-bench@4.1.0": (
                "independent-agent",
                {"resolved": 0.0555555555555556},
            ),
        }
        records = [
            r for r in self.catalog["evaluations"] if r["model"] == self.model_id
        ]
        self.assertCountEqual([r["benchmark"] for r in records], expected)
        for record in records:
            with self.subTest(benchmark=record["benchmark"]):
                profile, metrics = expected[record["benchmark"]]
                self.assertEqual(record["benchmark_profile"], profile)
                self.assertEqual(record["metrics"], metrics)
                self.assertEqual(record["status"], "available")
                self.assertEqual(record["reasoning_effort"], "unspecified")
                self.assertIn("observed_at", record)
                self.assertNotIn("measured_at", record)
                subject = record["subject"]
                self.assertEqual(subject["source_model"], "Inkling 2 Mini")
                self.assertEqual(subject["source_model_slug"], "inkling-2-mini")
                self.assertEqual(
                    subject["source_model_id"], "da3ba2f4-f4f1-43b6-95dc-8e9fa2a48402"
                )
                self.assertEqual(subject["run_kind"], "independent")
                self.assertTrue(subject["reasoning_model"])
                self.assertEqual(subject["loop_count"], 3)
                evidence = record["evidence"]
                self.assertEqual(evidence["provenance"], "third_party")
                self.assertEqual(evidence["verification"], "imported")
                self.assertEqual(
                    evidence["source"],
                    "https://artificialanalysis.ai/models/inkling-2-mini",
                )

        subjects = {r["benchmark"]: r["subject"] for r in records}
        terminal = subjects["harbor/terminal-bench@4.1.0"]
        self.assertEqual(terminal["agent_harness"], "mini-swe-agent")
        self.assertEqual(terminal["task_count"], 66)
        self.assertEqual(terminal["repeats"], 3)
        self.assertEqual(terminal["scoring"], "pass@1")
        self.assertEqual(subjects["artificial-analysis/gdp-pdf@1.0.0"]["repeats"], 5)
