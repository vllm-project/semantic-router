from __future__ import annotations

import unittest
from pathlib import Path

import yaml

PROVIDER_PATH = (
    Path(__file__).resolve().parents[3]
    / "config/catalog/resources/providers/publicai.yaml"
)
PRICE_LIST = {
    "swiss-ai/apertus-v1.5-8b": (0.10, 0.20, "2026-12-16"),
    "swiss-ai/apertus-v1.5-8b-thinking": (0.10, 0.20, "2026-12-16"),
    "swiss-ai/apertus-v1.5-70b": (0.82, 2.92, "2026-12-16"),
    "swiss-ai/apertus-v1.5-70b-thinking": (0.82, 2.92, "2026-12-16"),
    "swiss-ai/apertus-8b-instruct": (0.10, 0.20, "2026-12-22"),
    "swiss-ai/apertus-70b-instruct": (0.82, 2.92, "2026-12-22"),
}


class PublicAIProviderTests(unittest.TestCase):
    def test_provider_contract(self) -> None:
        provider = yaml.safe_load(PROVIDER_PATH.read_text())

        self.assertEqual(provider["id"], "publicai")
        self.assertEqual(provider["display_name"], "Public AI")
        self.assertEqual(provider["category"], "model_api")
        self.assertEqual(provider["support_tier"], "compatible")
        self.assertEqual(provider["default_base_url"], "https://api.publicai.co/v1")
        self.assertEqual(provider["protocols"], ["openai/chat-completions@1"])
        self.assertEqual(provider["default_protocol"], "openai/chat-completions@1")
        self.assertEqual(
            provider["supported_operations"],
            [
                "openai/chat-completions@1#create",
                "openai/chat-completions@1#list_models",
            ],
        )
        self.assertEqual(
            provider["auth"],
            {"strategy": "bearer", "header": "Authorization", "prefix": "Bearer"},
        )
        self.assertEqual(provider["presentation"]["logo"], "package:publicai")
        self.assertFalse(provider["presentation"]["featured"])
        self.assertEqual(provider["conformance"]["status"], "unverified")
        self.assertEqual(provider["models"], [])
        self.assertNotIn("reasoning_transport", provider)

    def test_apertus_price_list(self) -> None:
        provider = yaml.safe_load(PROVIDER_PATH.read_text())
        entries = {entry["id"]: entry for entry in provider["price_list"]}

        self.assertEqual(set(entries), set(PRICE_LIST))
        for model_id, (prompt, completion, verified_at) in PRICE_LIST.items():
            with self.subTest(model=model_id):
                entry = entries[model_id]
                self.assertEqual(
                    entry["pricing"],
                    {
                        "currency": "USD",
                        "prompt_per_1m": prompt,
                        "completion_per_1m": completion,
                    },
                )
                self.assertEqual(entry["verification"]["status"], "claimed")
                self.assertEqual(
                    str(entry["verification"]["verified_at"]), verified_at
                )
                self.assertEqual(
                    entry["verification"]["source"],
                    "https://platform.publicai.co/models",
                )
