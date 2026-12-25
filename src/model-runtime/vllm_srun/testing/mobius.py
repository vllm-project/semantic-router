"""Tiny random-weight MOBIUS packages for tests.

A package follows ``d4-code-readout-v1`` as the release ships it: a
``muse_glimmer`` checkpoint whose text model sits under
``model.language_model.`` in BF16, the FP32 255-code readout
(``readout.safetensors``) with its digest in ``FINGERPRINT.json``,
``decision_config.json`` (``prefix_bidir``, the light header, the codes and
their token IDs, the base's logit transform), a byte-level BPE tokenizer in
which every answer code is one token, Muse Glimmer 1.5's chat template, and
remote code that raises on import: the runtime must never execute package
code. A package that reads images also holds a vision pack (a tiny Muse
Glimmer vision tower under ``vision/``, its record) and
``processor_config.json``.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import string
from importlib.resources import files
from pathlib import Path
from typing import Any

import torch

from .fixtures import save

VARIANTS = ("prefix_bidir", "causal")
SPECIALS = (
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|finetune_right_pad|>",
    "<|start|>",
    "<|message|>",
    "<|eot|>",
    "<|patch|>",
    "<|image|>",
    "<|video|>",
)
IMAGE_SPECIALS = ("<|image_start|>", "<|image_end|>")
SKIPPED = frozenset(
    [
        "BQ",
        "BZ",
        "CJ",
        "CQ",
        "CZ",
        "DQ",
        "DZ",
        "EJ",
        "EY",
        "FJ",
        "FQ",
        "FV",
        "FZ",
        "GJ",
        "GK",
        "GQ",
        "GZ",
        "HJ",
        "IY",
        "JF",
        "JG",
        "JH",
        "JL",
        "JN",
        "JQ",
    ]
)
# A tiny vision tower: grids that are not multiples of its 4-patch window are cut at the borders.
VISION = {
    "model_type": "muse_glimmer_vision",
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_attention_heads": 4,
    "num_hidden_layers": 4,
    "layer_types": [
        "window_attention",
        "full_attention",
        "window_attention",
        "full_attention",
    ],
    "hidden_act": "gelu",
    "layer_norm_eps": 1e-5,
    "patch_size": 2,
    "patch_temporal": 2,
    "pos_emb_height": 4,
    "pos_emb_width": 4,
    "merge_size": 2,
    "max_position_embeddings": 64,
    "rope_parameters": {"rope_theta": 10000.0, "rope_type": "axial"},
    "use_ij_pos_encoding": True,
    "video_compression_ratio": 4,
}
VISION_COMPOSITE = {
    "out_hidden_size": 128,
    "projector_hidden_size": 24,
    "projector_hidden_act": "gelu",
}
MAX_IMAGE_TOKENS = 16


def answer_codes() -> list[str]:
    """d3's 255 answer codes (A..Z, then AA..JT without the 25 that are not single tokens in d3's tokenizer)."""
    letters = string.ascii_uppercase
    two = ("".join(pair) for pair in itertools.product(letters, repeat=2))
    return [code for code in itertools.chain(letters, two) if code not in SKIPPED][:255]


def write_tokenizer(root: Path, extra: tuple[str, ...] = ()) -> list[int]:
    """A byte-level BPE in which each answer code is one token (``extra``: more special tokens); returns the codes'
    token IDs."""
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {symbol: index for index, symbol in enumerate(alphabet)}
    merges: list[tuple[str, str]] = []
    codes = answer_codes()
    for code in codes:
        current = code[0]
        for char in code[1:]:
            merged = current + char
            if merged not in vocab:
                merges.append((current, char))
                vocab[merged] = len(vocab)
            current = merged
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(
        [
            AddedToken(token, special=True, normalized=False)
            for token in (*SPECIALS, *extra)
        ]
    )
    tokenizer.save(str(root / "tokenizer.json"))
    ids = [tokenizer.token_to_id(code) for code in codes]
    return [int(i) for i in ids if i is not None]


def text_config(vocab: int, **overrides: Any) -> dict[str, Any]:
    layers = [
        "sliding_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
    ]
    config: dict[str, Any] = {
        "model_type": "muse_glimmer_text",
        "vocab_size": vocab,
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": len(layers),
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "layer_types": layers,
        "layer_rope_theta": [
            500000.0 if kind == "sliding_attention" else 0 for kind in layers
        ],
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "sliding_window": 16,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "qk_scale_factor": 3.87,
        "hidden_activation": "silu",
        "attention_bias": False,
        "final_logit_softcapping": 20.0,
        "output_multiplier": 0.25,
        "tie_word_embeddings": False,
        "pad_token_id": 0,
        "max_position_embeddings": 1_048_576,
    }
    config.update(overrides)
    return config


def write_fixture(
    output: Path, variant: str | None = None, seed: int = 0, vision: bool = False
) -> Path:
    """A tiny MOBIUS package in ``output`` (``variant``: its attention mode; ``vision``: it reads images)."""
    from ..engines.native.models.muse_glimmer import MuseGlimmerBackbone

    variant = variant or VARIANTS[0]
    if variant not in VARIANTS:
        raise ValueError(f"unknown mobius fixture variant {variant!r}")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    code_ids = write_tokenizer(root, IMAGE_SPECIALS if vision else ())
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    vocab = tokenizer.get_vocab_size()
    text = text_config(vocab)
    config: dict[str, Any] = {
        "model_type": "muse_glimmer",
        "text_config": text,
        "image_token_id": tokenizer.token_to_id("<|patch|>"),
    }
    if vision:
        config.update(vision_config=VISION, **VISION_COMPOSITE)
        write_vision(root, text, seed)
    (root / "config.json").write_text(json.dumps(config, indent=1))
    data = files("vllm_srun.testing") / "data"
    template = (data / "muse_glimmer_chat_template.jinja").read_bytes()
    (root / "chat_template.jinja").write_bytes(template)
    torch.manual_seed(seed)
    with torch.device("meta"):
        backbone = MuseGlimmerBackbone(text)
    tensors = {}
    for name, parameter in backbone.named_parameters():
        value = torch.randn(parameter.shape) * 0.05
        if name.endswith("norm.weight") and not name.startswith("layers"):
            value = value + 1.0
        tensors[f"model.language_model.{name}"] = value.to(torch.bfloat16)
    shard = "model-00001-of-00001.safetensors"
    save(tensors, root / shard)
    (root / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {}, "weight_map": dict.fromkeys(sorted(tensors), shard)},
            indent=1,
        )
    )
    readout = torch.randn(255, int(text["hidden_size"])) * 0.5
    save({"readout": readout}, root / "readout.safetensors")
    digest = hashlib.sha256(readout.contiguous().numpy().tobytes()).hexdigest()
    (root / "FINGERPRINT.json").write_text(
        json.dumps({"format": "d4-start-fp/1", "readout": digest}, indent=1)
    )
    decision = {
        "format_id": "d4-code-readout-v1",
        "member": "mg15",
        "mode": variant,
        "header": "light",
        "codes": answer_codes(),
        "code_token_ids": code_ids,
        "max_options": 255,
        "readout_dtype": "float32",
        "base_family": "muse_glimmer",
        "logit_transform": {
            "multiplier": text["output_multiplier"],
            "softcap": text["final_logit_softcapping"],
        },
        "temperature": {"default": 1.0},
    }
    (root / "decision_config.json").write_text(json.dumps(decision, indent=1))
    (root / "modeling_mobius.py").write_text(
        "raise RuntimeError('package code must never be imported')\n"
    )
    return root


def write_vision(root: Path, text: dict[str, Any], seed: int) -> None:
    """The vision pack as the release ships it (``vision/model.safetensors``, its digest in ``vision/VISION.json``)
    and ``processor_config.json``'s image processor, sized for the tiny tower."""
    from ..engines.native.models.muse_glimmer_vision import MuseGlimmerVisionBackbone
    from ..families.mobius.images import IMAGE_PROCESSOR

    torch.manual_seed(seed + 1)
    with torch.device("meta"):
        tower = MuseGlimmerVisionBackbone(
            {
                **VISION,
                **VISION_COMPOSITE,
                "text_hidden_size": text["hidden_size"],
                "text_rms_norm_eps": text["rms_norm_eps"],
            }
        )
    tensors = {}
    for name, parameter in tower.named_parameters():
        value = torch.randn(parameter.shape) * 0.2
        if value.dim() == 1 and name.endswith("weight"):
            value = value + 1.0
        tensors[f"model.{name}"] = value.to(torch.bfloat16)
    (root / "vision").mkdir(exist_ok=True)
    pack = root / "vision" / "model.safetensors"
    save(tensors, pack)
    digest = hashlib.sha256(pack.read_bytes()).hexdigest()
    (root / "vision" / "VISION.json").write_text(
        json.dumps({"file_sha256": digest}, indent=1)
    )
    processor = {
        **IMAGE_PROCESSOR,
        "patch_size": VISION["patch_size"],
        "temporal_patch_size": VISION["patch_temporal"],
        "merge_size": VISION["merge_size"],
        "max_image_tokens": MAX_IMAGE_TOKENS,
    }
    (root / "processor_config.json").write_text(
        json.dumps({"image_processor": processor}, indent=1)
    )


EXTENSIONS = ("verify", "extract", "relation")
RELATIONS = (
    {"name": "founded_by", "description": "founded by"},
    {"name": "employer", "description": "employer"},
    {
        "name": "no_relation",
        "description": "none of these relations holds between the two",
    },
)


def write_extensions(
    root: Path,
    kinds: tuple[str, ...] = EXTENSIONS,
    seed: int = 0,
    rank: int = 4,
    fork: int = 0,
    fork_kinds: tuple[str, ...] = ("span",),
    extract_decode: dict[str, Any] | None = None,
) -> Path:
    """Random ``d4-ext/1`` packages beside a tiny MOBIUS package (``write_fixture``): FP32 adapters on every
    decoder projection, FP32 heads, the release's core fingerprint and their tensors' digests. A package of
    ``fork_kinds`` forks its top ``fork`` layers (the release's span package; extract v2's), and a span package
    decodes word units; an extract package decodes with ``extract_decode`` and reads word targets, as extract v2
    does (else with the release's v1 decode); a box or track package also holds the release's layout and
    calibration knots.
    """
    from ..families.mobius.extensions import (
        BOXES,
        CORE_FINGERPRINT,
        LAYOUT,
        tensors_sha256,
    )

    text = json.loads((root / "config.json").read_text())["text_config"]
    hidden, inner = int(text["hidden_size"]), int(text["intermediate_size"])
    width = int(text["num_attention_heads"]) * int(text["head_dim"])
    kv = int(text["num_key_value_heads"]) * int(text["head_dim"])
    shapes = {
        "self_attn.q_proj": (hidden, width),
        "self_attn.k_proj": (hidden, kv),
        "self_attn.v_proj": (hidden, kv),
        "self_attn.o_proj": (width, hidden),
        "self_attn.gate_proj": (hidden, width),
        "mlp.gate_proj": (hidden, inner),
        "mlp.up_proj": (hidden, inner),
        "mlp.down_proj": (inner, hidden),
    }
    for index, kind in enumerate(kinds):
        folder = Path(root) / "extensions" / kind
        generator = torch.Generator().manual_seed(seed * 100 + index)
        adapter = {}
        for layer in range(int(text["num_hidden_layers"])):
            for module, (fan_in, fan_out) in shapes.items():
                name = f"text.layers.{layer}.{module}"
                adapter[f"{name}.lora_a"] = (
                    torch.randn(rank, fan_in, generator=generator) * 0.3
                )
                adapter[f"{name}.lora_b"] = (
                    torch.randn(fan_out, rank, generator=generator) * 0.3
                )
        save(adapter, folder / "adapter.safetensors")
        heads = {
            "readout.weight": torch.randn(255, hidden, generator=generator) * 0.5,
            "pointer.U": torch.randn(hidden, 8, generator=generator),
            "pointer.V": torch.randn(hidden, 8, generator=generator),
            "pointer.s": torch.tensor([4.0]),
            "pointer.b": torch.tensor([0.0]),
        }
        if kind in BOXES:
            # As the release's box and track heads: a rank-1 pointer they never read, with no scale.
            heads = {
                "readout.weight": heads["readout.weight"],
                "pointer.U": torch.zeros(hidden, 1),
                "pointer.V": torch.zeros(hidden, 1),
                "pointer.b": torch.zeros(1),
            }
        save(heads, folder / "heads.safetensors")
        spec: dict[str, Any] = {
            "format": "d4-ext/1",
            "name": kind,
            "type": kind,
            "adapter": kind,
            "adapter_spec": {
                "rank": rank,
                "alpha": 2.0 * rank,
                "seed": 0,
                "layers": None,
                "fork": fork if kind in fork_kinds else 0,
            },
            "targets": sorted({m.rsplit(".", 1)[1] for m in shapes}),
            "pointer_rank": 1 if kind in BOXES else 8,
            "fork_k": fork if kind in fork_kinds else 0,
            "core_fingerprint": CORE_FINGERPRINT,
            "adapter_sha256": tensors_sha256(folder / "adapter.safetensors"),
            "heads_sha256": tensors_sha256(folder / "heads.safetensors"),
            "temperature": 0.87 if kind == "verify" else None,
        }
        if kind == "extract":
            spec["decode"] = extract_decode or {"high": 0.5, "low": 0.05}
            if extract_decode:
                spec["word_targets"] = True
        if kind == "relation":
            spec["relations"] = [dict(r) for r in RELATIONS]
            spec["none"] = "no_relation"
        if kind == "span":
            spec.update(decode=None, temperature=1.07, word_targets=True)
        if kind in BOXES:
            spec["layout"] = dict(LAYOUT)
            spec["box_calibration"] = [[0.0, 0.1], [0.5, 0.4], [1.0, 0.9]]
        (folder / "extension.json").write_text(json.dumps(spec, indent=1) + "\n")
    return root
