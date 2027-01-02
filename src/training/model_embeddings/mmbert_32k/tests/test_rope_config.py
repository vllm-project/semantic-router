"""Standard-library tests for config-first, fail-closed ModernBERT YaRN."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path
from typing import ClassVar

from src.training.model_embeddings.mmbert_32k.rope_config import (
    assert_yarn_config,
    configure_modernbert_yarn,
    verify_loaded_modernbert_yarn,
)

ROOT = Path(__file__).resolve().parents[1]
LAYER_TYPES = ("full_attention", "sliding_attention")


class FakeConfig:
    model_type = "modernbert"
    max_position_embeddings = 8192
    num_hidden_layers = 2
    layer_types: ClassVar[list[str]] = ["full_attention", "sliding_attention"]
    _attn_implementation = "sdpa"
    rope_parameters: ClassVar[dict[str, dict[str, float | str]]] = {
        "full_attention": {"rope_type": "default", "rope_theta": 160000.0},
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
    }


class FakeFreq:
    def __init__(self):
        self.shape = (4,)
        self.device = None


class FakeRotary:
    def __init__(self, config):
        self.config = copy.deepcopy(config)
        self.rope_type = {
            layer_type: config.rope_parameters[layer_type]["rope_type"]
            for layer_type in LAYER_TYPES
        }
        self.full_attention_inv_freq = FakeFreq()
        self.sliding_attention_inv_freq = FakeFreq()


class FakeModel:
    def __init__(self, config):
        self.config = config
        self.rotary_emb = FakeRotary(config)
        self.layers = [object(), object()]

    def named_modules(self):
        yield "", self
        yield "rotary_emb", self.rotary_emb


def configured_model() -> FakeModel:
    config = configure_modernbert_yarn(
        FakeConfig(),
        original_max_position_embeddings=8192,
        target_max_position_embeddings=32768,
        beta_fast=32.0,
        beta_slow=1.0,
        attention_implementation="sdpa",
    )
    return FakeModel(config)


class RopeConfigurationTest(unittest.TestCase):
    def test_config_is_complete_and_json_persistent(self) -> None:
        model = configured_model()
        expected = {
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 8192,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
        }
        self.assertEqual(model.config.max_position_embeddings, 32768)
        for layer_type in LAYER_TYPES:
            observed = model.config.rope_parameters[layer_type]
            for field, value in expected.items():
                self.assertEqual(observed[field], value)
        serialized = json.loads(
            json.dumps(
                {
                    "max_position_embeddings": model.config.max_position_embeddings,
                    "rope_parameters": model.config.rope_parameters,
                }
            )
        )
        self.assertEqual(
            serialized["rope_parameters"]["full_attention"]["rope_type"], "yarn"
        )
        assert_yarn_config(
            model.config,
            original_max_position_embeddings=8192,
            target_max_position_embeddings=32768,
            beta_fast=32.0,
            beta_slow=1.0,
        )

    def test_shared_rotary_module_is_validated(self) -> None:
        self.assertEqual(
            verify_loaded_modernbert_yarn(
                configured_model(),
                original_max_position_embeddings=8192,
                target_max_position_embeddings=32768,
                beta_fast=32.0,
                beta_slow=1.0,
                attention_implementation="sdpa",
            ),
            2,
        )

    def test_missing_yarn_and_partial_attention_types_fail_closed(self) -> None:
        model = configured_model()
        model.rotary_emb = None
        with self.assertRaisesRegex(RuntimeError, "no ModernBERT shared rotary"):
            verify_loaded_modernbert_yarn(
                model,
                original_max_position_embeddings=8192,
                target_max_position_embeddings=32768,
                beta_fast=32.0,
                beta_slow=1.0,
                attention_implementation="sdpa",
            )

        model = configured_model()
        model.rotary_emb.rope_type["full_attention"] = "default"
        with self.assertRaisesRegex(RuntimeError, "does not use config-driven YaRN"):
            verify_loaded_modernbert_yarn(
                model,
                original_max_position_embeddings=8192,
                target_max_position_embeddings=32768,
                beta_fast=32.0,
                beta_slow=1.0,
                attention_implementation="sdpa",
            )

        model = configured_model()
        model.config.rope_parameters["sliding_attention"]["rope_type"] = "default"
        model.rotary_emb.config.rope_parameters["sliding_attention"]["rope_type"] = (
            "default"
        )
        with self.assertRaisesRegex(RuntimeError, "sliding_attention"):
            verify_loaded_modernbert_yarn(
                model,
                original_max_position_embeddings=8192,
                target_max_position_embeddings=32768,
                beta_fast=32.0,
                beta_slow=1.0,
                attention_implementation="sdpa",
            )

    def test_incorrect_scaling_is_rejected(self) -> None:
        model = configured_model()
        model.config.rope_parameters["full_attention"]["factor"] = 2.0
        with self.assertRaisesRegex(RuntimeError, "exact Transformers YaRN"):
            assert_yarn_config(
                model.config,
                original_max_position_embeddings=8192,
                target_max_position_embeddings=32768,
                beta_fast=32.0,
                beta_slow=1.0,
            )

    def test_flash_attention_and_wrong_architecture_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires an attention implementation"):
            configure_modernbert_yarn(
                FakeConfig(),
                original_max_position_embeddings=8192,
                target_max_position_embeddings=32768,
                beta_fast=32.0,
                beta_slow=1.0,
                attention_implementation="flash_attention_2",
            )

        config = FakeConfig()
        config.model_type = "bert"
        with self.assertRaisesRegex(TypeError, "requires a ModernBERT"):
            configure_modernbert_yarn(
                config,
                original_max_position_embeddings=8192,
                target_max_position_embeddings=32768,
                beta_fast=32.0,
                beta_slow=1.0,
                attention_implementation="sdpa",
            )

    def test_trainer_configures_yarn_before_loading_weights(self) -> None:
        source = (ROOT / "foundation_training.py").read_text(encoding="utf-8")
        configure_call = source.index("\n        configure_modernbert_yarn(")
        weights_load = source.index(
            "\n    model = AutoModelForMaskedLM.from_pretrained("
        )
        self.assertLess(configure_call, weights_load)
        self.assertNotIn("patched_count", source)
        self.assertNotIn('register_buffer("inv_freq"', source)


if __name__ == "__main__":
    unittest.main()
