"""Tiny ModernBERT checks against the installed Transformers YaRN layout."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from src.training.model_embeddings.mmbert_32k.representation_outputs import (
    preserve_modernbert_pre_norm_hidden_states,
)
from src.training.model_embeddings.mmbert_32k.rope_config import (
    assert_yarn_config,
    configure_modernbert_yarn,
    verify_loaded_modernbert_yarn,
)

try:
    import torch
    from transformers import (
        AutoModelForMaskedLM,
        ModernBertConfig,
        ModernBertForMaskedLM,
    )
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
except ImportError:
    torch = None


YARN = {
    "original_max_position_embeddings": 8192,
    "target_max_position_embeddings": 32768,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
}


def tiny_config() -> ModernBertConfig:
    config = ModernBertConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        max_position_embeddings=8192,
        global_attn_every_n_layers=2,
        local_attention=8,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        cls_token_id=1,
        sep_token_id=2,
        reference_compile=False,
        attention_dropout=0.0,
    )
    return preserve_modernbert_pre_norm_hidden_states(config)


@unittest.skipIf(torch is None, "requires torch and transformers")
class TransformersYarnTest(unittest.TestCase):
    def configure(self, attention_implementation: str) -> ModernBertConfig:
        config = configure_modernbert_yarn(
            tiny_config(),
            attention_implementation=attention_implementation,
            **YARN,
        )
        config._attn_implementation = attention_implementation
        config.validate_rope()
        return config

    def test_yarn_layout_frequencies_and_save_reload(self) -> None:
        for attention_implementation in ("sdpa", "eager"):
            with self.subTest(attention=attention_implementation):
                config = self.configure(attention_implementation)
                model = ModernBertForMaskedLM(config).eval()
                self.assertEqual(
                    verify_loaded_modernbert_yarn(
                        model,
                        attention_implementation=attention_implementation,
                        **YARN,
                    ),
                    4,
                )
                rotary = model.model.rotary_emb
                self.assertEqual(
                    set(rotary.rope_type),
                    {"full_attention", "sliding_attention"},
                )
                for layer_type in rotary.layer_types:
                    expected, _scale = ROPE_INIT_FUNCTIONS["yarn"](
                        model.config, layer_type=layer_type
                    )
                    observed = getattr(rotary, f"{layer_type}_inv_freq")
                    torch.testing.assert_close(observed.float(), expected.float())
                    default = 1.0 / (
                        model.config.rope_parameters[layer_type]["rope_theta"]
                        ** (torch.arange(0, 8, 2, dtype=torch.float) / 8)
                    )
                    self.assertFalse(torch.allclose(observed.float(), default))

                with tempfile.TemporaryDirectory() as directory:
                    model.save_pretrained(directory)
                    reloaded = AutoModelForMaskedLM.from_pretrained(
                        directory,
                        attn_implementation=attention_implementation,
                    ).eval()
                    assert_yarn_config(reloaded.config, **YARN)
                    verify_loaded_modernbert_yarn(
                        reloaded,
                        attention_implementation=attention_implementation,
                        **YARN,
                    )
                    saved = Path(directory, "config.json").read_text(encoding="utf-8")
                    self.assertIn('"rope_type": "yarn"', saved)

    def test_missing_yarn_incorrect_scaling_and_partial_types_fail(self) -> None:
        config = self.configure("sdpa")
        model = ModernBertForMaskedLM(config).eval()

        missing_config = tiny_config()
        missing_config.max_position_embeddings = 32768
        missing_config._attn_implementation = "sdpa"
        missing = ModernBertForMaskedLM(missing_config).eval()
        with self.assertRaisesRegex(RuntimeError, "YaRN"):
            verify_loaded_modernbert_yarn(
                missing, attention_implementation="sdpa", **YARN
            )

        model.config.rope_parameters["full_attention"]["factor"] = 2.0
        with self.assertRaisesRegex(RuntimeError, "exact Transformers YaRN"):
            verify_loaded_modernbert_yarn(
                model, attention_implementation="sdpa", **YARN
            )

        partial = self.configure("sdpa")
        partial.rope_parameters["sliding_attention"]["rope_type"] = "default"
        with self.assertRaisesRegex(RuntimeError, "sliding_attention"):
            assert_yarn_config(partial, **YARN)

    def test_cpu_train_step_beyond_original_context(self) -> None:
        config = self.configure("sdpa")
        model = ModernBertForMaskedLM(config).train()
        sequence = 32
        input_ids = torch.randint(3, 32, (1, sequence))
        attention_mask = torch.ones_like(input_ids)
        labels = input_ids.clone()
        labels[:, 0] = -100
        position_ids = torch.arange(8192, 8192 + sequence).unsqueeze(0)
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            position_ids=position_ids,
        )
        self.assertTrue(torch.isfinite(outputs.loss))
        outputs.loss.backward()
        grads = [
            parameter.grad
            for parameter in model.parameters()
            if parameter.grad is not None
        ]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(grad).all() for grad in grads))
        self.assertGreater(int(position_ids.max()), 8192)
        self.assertTrue(math.isfinite(float(outputs.loss.detach())))


if __name__ == "__main__":
    unittest.main()
