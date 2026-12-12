from __future__ import annotations

import unittest
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
PROVIDER_PATH = REPO_ROOT / "config/catalog/resources/providers/baseten.yaml"
MODELS_ROOT = REPO_ROOT / "config/catalog/resources/models"
PRICING_SOURCE = "https://www.baseten.co/pricing"
OBSERVED_AT = "2026-12-12"

EXPECTED_MAPPINGS = {
    "deepseek/deepseek-v4.1-flash": {
        "id": "deepseek-ai/DeepSeek-V4.1-Flash",
        "prompt_per_1m": 0.30,
        "cached_input_per_1m": 0.007,
        "completion_per_1m": 1.20,
        "reasoning_efforts": ["low", "high", "max"],
        "reasoning_modes": None,
        "restrictions": None,
    },
    "deepseek/deepseek-v4-pro": {
        "id": "deepseek-ai/DeepSeek-V4-Pro-0813",
        "prompt_per_1m": 1.32,
        "cached_input_per_1m": 0.132,
        "completion_per_1m": 3.96,
        "reasoning_efforts": ["low", "high", "max"],
        "reasoning_modes": None,
        "restrictions": None,
    },
    "deepseek/deepseek-v4-flash": {
        "id": "deepseek-ai/DeepSeek-V4-Flash-0731",
        "prompt_per_1m": 0.13,
        "cached_input_per_1m": 0.028,
        "completion_per_1m": 0.26,
        "reasoning_efforts": ["low", "high", "max"],
        "reasoning_modes": None,
        "restrictions": None,
    },
    "zai/glm-5.2": {
        "id": "zai-org/GLM-5.2",
        "prompt_per_1m": 1.40,
        "cached_input_per_1m": 0.14,
        "completion_per_1m": 4.40,
        "reasoning_efforts": ["high", "max"],
        "reasoning_modes": ["enabled"],
        "restrictions": None,
    },
    "zai/glm-5.3": {
        "id": "zai-org/GLM-5.3",
        "prompt_per_1m": 1.40,
        "cached_input_per_1m": 0.14,
        "completion_per_1m": 4.40,
        "reasoning_efforts": ["low", "high", "max"],
        "reasoning_modes": None,
        "restrictions": None,
    },
    "zai/glm-5.3-flash": {
        "id": "zai-org/GLM-5.3-Flash",
        "prompt_per_1m": 0.15,
        "cached_input_per_1m": 0.03,
        "completion_per_1m": 0.50,
        "reasoning_efforts": ["low", "high", "max"],
        "reasoning_modes": None,
        "restrictions": None,
    },
    "moonshot/kimi-k3": {
        "id": "moonshotai/Kimi-K3",
        "prompt_per_1m": 3.00,
        "cached_input_per_1m": 0.30,
        "completion_per_1m": 15.00,
        "reasoning_efforts": ["low", "high", "max"],
        "reasoning_modes": None,
        "restrictions": {"input_modalities": ["text", "image"]},
    },
    "moonshot/kimi-k3.1-pro": {
        "id": "moonshotai/Kimi-K3.1-Pro",
        "prompt_per_1m": 2.00,
        "cached_input_per_1m": 0.20,
        "completion_per_1m": 10.00,
        "reasoning_efforts": ["low", "high", "max"],
        "reasoning_modes": None,
        "restrictions": {"input_modalities": ["text", "image"]},
    },
    "meta/muse-spark-open": {
        "id": "meta-models/muse-spark-open",
        "prompt_per_1m": 1.25,
        "cached_input_per_1m": 0.15,
        "completion_per_1m": 4.25,
        "reasoning_efforts": ["low", "medium", "high", "xhigh"],
        "reasoning_modes": None,
        "restrictions": {"input_modalities": ["text", "image", "audio"]},
    },
    "nvidia/nemotron-3.5-super-vl": {
        "id": "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B",
        "prompt_per_1m": 0.20,
        "cached_input_per_1m": 0.04,
        "completion_per_1m": 0.50,
        "reasoning_efforts": ["high"],
        "reasoning_modes": ["enabled"],
        "restrictions": {"input_modalities": ["text", "image"]},
    },
    "nvidia/nemotron-3-ultra": {
        "id": "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B",
        "prompt_per_1m": 0.60,
        "cached_input_per_1m": 0.12,
        "completion_per_1m": 2.40,
        "reasoning_efforts": ["high"],
        "reasoning_modes": ["enabled"],
        "restrictions": {"context_window_size": 262144},
    },
    "openai/gpt-oss-120b": {
        "id": "openai/gpt-oss-120b",
        "prompt_per_1m": 0.10,
        "cached_input_per_1m": None,
        "completion_per_1m": 0.50,
        "reasoning_efforts": ["low", "medium", "high"],
        "reasoning_modes": None,
        "restrictions": None,
    },
    "reflection/beam-1.0": {
        "id": "reflection/Beam-1.0",
        "prompt_per_1m": 0.40,
        "cached_input_per_1m": 0.04,
        "completion_per_1m": 1.20,
        "reasoning_efforts": ["low", "medium", "high", "xhigh", "max"],
        "reasoning_modes": None,
        "restrictions": None,
    },
}


def _physical_card_ids() -> set[str]:
    ids: set[str] = set()
    for path in MODELS_ROOT.rglob("*.yaml"):
        documents = yaml.safe_load(path.read_text())
        if not isinstance(documents, list):
            documents = [documents]
        for document in documents:
            if isinstance(document, dict) and document.get("kind") == "physical":
                ids.add(document["id"])
    return ids


class BasetenProviderMappingsTests(unittest.TestCase):
    def test_provider_contract(self) -> None:
        provider = yaml.safe_load(PROVIDER_PATH.read_text())

        self.assertEqual(provider["id"], "baseten")
        self.assertEqual(provider["display_name"], "Baseten")
        self.assertEqual(provider["category"], "model_api")
        self.assertEqual(provider["support_tier"], "compatible")
        self.assertEqual(
            provider["default_base_url"], "https://inference.baseten.co/v1"
        )
        self.assertEqual(provider["protocols"], ["openai/chat-completions@1"])
        self.assertEqual(provider["default_protocol"], "openai/chat-completions@1")
        self.assertEqual(
            provider["supported_operations"],
            [
                "openai/chat-completions@1#create",
                "openai/chat-completions@1#list_models",
            ],
        )
        self.assertEqual(provider["reasoning_transport"], "top_level_effort")
        self.assertEqual(
            provider["auth"],
            {"strategy": "bearer", "header": "Authorization", "prefix": "Bearer"},
        )
        self.assertEqual(provider["presentation"]["logo"], "monogram")
        self.assertEqual(provider["presentation"]["monogram"], "B")
        self.assertTrue(provider["presentation"]["monochrome"])
        self.assertFalse(provider["presentation"].get("featured", False))
        self.assertEqual(provider["conformance"], {"status": "unverified"})

    def test_mappings_match_the_dated_baseten_catalog_snapshot(self) -> None:
        provider = yaml.safe_load(PROVIDER_PATH.read_text())
        mappings = provider["models"]

        self.assertEqual(len(mappings), len(EXPECTED_MAPPINGS))
        self.assertEqual(
            {mapping["catalog"] for mapping in mappings}, set(EXPECTED_MAPPINGS)
        )
        self.assertEqual(
            {mapping["id"] for mapping in mappings},
            {expected["id"] for expected in EXPECTED_MAPPINGS.values()},
        )
        self.assertLessEqual(set(EXPECTED_MAPPINGS), _physical_card_ids())

        for mapping in mappings:
            with self.subTest(catalog=mapping["catalog"]):
                expected = EXPECTED_MAPPINGS[mapping["catalog"]]
                self.assertEqual(mapping["relationship"], "managed_cloud")
                self.assertEqual(mapping["id"], expected["id"])
                self.assertEqual(mapping["protocols"], ["openai/chat-completions@1"])
                self.assertEqual(mapping["lifecycle"], "active")
                self.assertEqual(
                    mapping["reasoning_efforts"], expected["reasoning_efforts"]
                )
                self.assertEqual(
                    mapping.get("reasoning_modes"), expected["reasoning_modes"]
                )
                self.assertEqual(mapping.get("restrictions"), expected["restrictions"])
                self.assertEqual(mapping["pricing"]["currency"], "USD")
                self.assertEqual(
                    mapping["pricing"]["prompt_per_1m"], expected["prompt_per_1m"]
                )
                self.assertEqual(
                    mapping["pricing"]["completion_per_1m"],
                    expected["completion_per_1m"],
                )
                if expected["cached_input_per_1m"] is None:
                    self.assertNotIn("cached_input_per_1m", mapping["pricing"])
                else:
                    self.assertEqual(
                        mapping["pricing"]["cached_input_per_1m"],
                        expected["cached_input_per_1m"],
                    )
                self.assertEqual(mapping["verification"]["status"], "claimed")
                self.assertEqual(
                    str(mapping["verification"]["verified_at"]), OBSERVED_AT
                )
                self.assertEqual(mapping["verification"]["source"], PRICING_SOURCE)


if __name__ == "__main__":
    unittest.main()
