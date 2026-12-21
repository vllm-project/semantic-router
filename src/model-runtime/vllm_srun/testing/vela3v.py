"""Tiny random-weight vela3-fast-vision packages, and the test images the recorded reference cases use.

The package has the release's layout for its decision task: a two-layer
UltraBERT under a one-layer SigLIP at the release's tile and patch size, the
release's processor config, a small BPE tokenizer with the Idefics3 image
tokens, a span task whose files are not shipped, and package Python that
raises on import.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..families.vela3.package import VELA3V_CONFIG_FILE, VELA3V_ENCODER
from ..families.vela3.vision_package import backbone_layout, head_layout
from ..registry.artifacts import sha256_file
from .fixtures import CORPUS, save

TEXT = [
    *CORPUS,
    "Invoice #4417 from Acme Corp, due 2026-12-01. Total: $1,250.00",
    "Which document type does this show? Does the image contain a table?",
    "No / false Yes / true invoice contract other receipt letter",
]
IMAGE_TOKENS = (
    "<global-img>",
    *(f"<row_{row}_col_{col}>" for row in range(1, 7) for col in range(1, 7)),
    "<end_of_utterance>",
    "<fake_token_around_image>",
    "<image>",
)
PROCESSOR_CONFIG = {
    "image_processor": {
        "do_convert_rgb": True,
        "do_image_splitting": True,
        "do_normalize": True,
        "do_pad": True,
        "do_rescale": True,
        "do_resize": True,
        "image_mean": [0.5, 0.5, 0.5],
        "image_processor_type": "UltraVBertImageProcessor",
        "image_std": [0.5, 0.5, 0.5],
        "max_image_size": {"longest_edge": 512},
        "max_image_tiles": 27,
        "resample": 1,
        "rescale_factor": 0.00392156862745098,
        "size": {"longest_edge": 3072},
    },
    "image_seq_len": 64,
    "processor_class": "Idefics3Processor",
}
MAX_STATE_TOKENS = 64
MAX_POSITIONS = 2048


def _tokenizer(root: Path) -> tuple[int, int]:
    """The fixture tokenizer; its base vocabulary and full vocabulary sizes."""
    from tokenizers import (
        Tokenizer,
        decoders,
        models,
        pre_tokenizers,
        processors,
        trainers,
    )

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=True
    )
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=320,
        special_tokens=["<|endoftext|>", "<|sep|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(TEXT * 4, trainer=trainer)
    base = tokenizer.get_vocab_size(with_added_tokens=False)
    tokenizer.add_special_tokens(list(IMAGE_TOKENS))
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<|endoftext|> $A", special_tokens=[("<|endoftext|>", 0)]
    )
    tokenizer.save(str(root / "tokenizer.json"))
    return base, tokenizer.get_vocab_size(with_added_tokens=True)


def ultravbert_config(vocab: int, image_token_id: int) -> dict[str, Any]:
    return {
        "model_type": "ultravbert",
        "connector_norm": True,
        "image_token_id": image_token_id,
        "pixel_shuffle_factor": 4,
        "text_config": {
            "model_type": "ultrabert",
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "num_hidden_layers": 2,
            "layer_types": ["sliding_attention", "full_attention"],
            "sliding_window": 4,
            # The release's rotary bases, in its spelling.
            "rope_parameters": {
                "full_attention": {"rope_theta": 2560000.0, "rope_type": "default"},
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
            },
            "rms_norm_eps": 1e-6,
            "hidden_act": "silu",
            "attention_bias": False,
            "mlp_bias": False,
            "vocab_size": vocab,
            "max_position_embeddings": MAX_POSITIONS,
            "pad_token_id": 0,
        },
        "vision_config": {
            "model_type": "siglip_vision_model",
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_attention_heads": 2,
            "num_hidden_layers": 1,
            "num_channels": 3,
            "image_size": 512,
            "patch_size": 16,
            "layer_norm_eps": 1e-6,
            "hidden_act": "gelu_pytorch_tanh",
        },
    }


def vela3v_config() -> dict[str, Any]:
    return {
        "name": "vela3v-tiny",
        "format": VELA3V_ENCODER,
        "backbone": {"model": "model.safetensors", "kind": "raw"},
        "tasks": {
            "span": {
                "file": "span_adapter.safetensors",
                "lora_rank": 4,
                "lora_alpha": 8,
                "edge": 1024,
                "backbone": "raw",
            },
            "decision": {
                "file": "decision_adapter.safetensors",
                "lora_rank": 0,
                "lora_alpha": 0,
                "edge": 1024,
                "max_state_tokens": MAX_STATE_TOKENS,
                "max_images": 3,
                "backbone": "decision-h2",
                "backbone_file": "backbone_h2.safetensors",
            },
        },
    }


def _random(layout: dict[str, list[int]], seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return {
        name: torch.randn(shape, generator=generator) * 0.05
        for name, shape in sorted(layout.items())
    }


def write_sums(root: Path) -> None:
    """``SHA256SUMS`` over every file of the package."""
    names = sorted(
        path.name
        for path in root.iterdir()
        if path.is_file() and path.name != "SHA256SUMS"
    )
    (root / "SHA256SUMS").write_text(
        "".join(f"{sha256_file(root / name)}  {name}\n" for name in names),
        encoding="utf-8",
    )


def write_vision_package(output: str | Path, *, seed: int = 0) -> Path:
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    base, vocab = _tokenizer(root)
    image_token = base + IMAGE_TOKENS.index("<image>")
    config = ultravbert_config(vocab, image_token)
    save(_random(backbone_layout(config), seed), root / "backbone_h2.safetensors")
    save(
        _random(head_layout(config["text_config"]["hidden_size"]), seed + 1),
        root / "decision_adapter.safetensors",
    )
    (root / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (root / VELA3V_CONFIG_FILE).write_text(json.dumps(vela3v_config(), indent=2) + "\n")
    (root / "processor_config.json").write_text(
        json.dumps(PROCESSOR_CONFIG, indent=2) + "\n"
    )
    (root / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token": "<|endoftext|>",
                "eos_token": "<|endoftext|>",
                "pad_token": "<|endoftext|>",
                "sep_token": "<|sep|>",
                "extra_special_tokens": [
                    "<fake_token_around_image>",
                    "<image>",
                    "<end_of_utterance>",
                ],
                "processor_class": "Idefics3Processor",
                "vocab_size": base,
            },
            indent=2,
        )
        + "\n"
    )
    for name in ("uvb_core.py", "vela3v_encoder.py", "image_processing_ultravbert.py"):
        (root / name).write_text(
            'raise RuntimeError("vllm_srun must never import package code")\n',
            encoding="utf-8",
        )
    write_sums(root)
    return root


def pattern_image(width: int, height: int, mode: str = "RGB", salt: int = 0) -> Any:
    """An integer-only test image, identical on every platform; ``RGBA`` adds an alpha ramp, ``P`` is a 16-color palette."""
    from PIL import Image

    y, x = np.mgrid[0:height, 0:width].astype(np.int64)
    rgb = np.stack(
        [
            (
                x * x // 37
                + y * (3 + c)
                + c * 85
                + salt * 17
                + ((x // 8 + y // 8) % 2) * 60
            )
            % 256
            for c in range(3)
        ],
        -1,
    ).astype(np.uint8)
    if mode == "RGB":
        return Image.fromarray(rgb, "RGB")
    if mode == "RGBA":
        alpha = ((x * y + salt) % 256).astype(np.uint8)
        return Image.fromarray(np.dstack([rgb, alpha]), "RGBA")
    if mode == "P":
        image = Image.fromarray((rgb[..., 0] // 16).astype(np.uint8), "P")
        image.putpalette([(i * 37 + c * 91) % 256 for i in range(16) for c in range(3)])
        return image
    raise ValueError(f"unknown test image mode {mode!r}")


def data_url(image: Any, image_format: str = "PNG") -> str:
    """An image as the base64 data URL a request carries."""
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    subtype = {"PNG": "png", "JPEG": "jpeg", "WEBP": "webp", "GIF": "gif"}[image_format]
    return (
        f"data:image/{subtype};base64," + base64.b64encode(buffer.getvalue()).decode()
    )
