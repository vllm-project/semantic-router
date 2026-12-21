"""The vela3-fast-vision image package (``vela3v-encoder/1``), read for its decision task alone.

The decision task is a whole UltraVBERT backbone (``tasks.decision.backbone_file``)
and a rank-0 head (``tasks.decision.file``). Those two weight files and
``config.json``, ``vela3v_config.json``, ``processor_config.json``,
``tokenizer.json`` and ``tokenizer_config.json`` must match the built-in pin and
``SHA256SUMS``; the package's other task networks and its Python are never
read. The weights are checked by their safetensors headers against the layout
``config.json`` implies, the processor against what ``vision_images``
reproduces, and the tokenizer for the tokens the sequences use. The identity is
the SHA-256 of the two weight files' digests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...errors import PackageError
from ...registry.artifacts import (
    SUMS_FILE,
    named_files,
    package_file,
    read_json,
    read_sums,
    safetensors_header,
    sha256_json,
)
from .package import VELA3V_CONFIG_FILE, VELA3V_ENCODER, member_of_vision
from .vision_images import ImageSettings
from .vision_render import NO_IMAGE_PREFIX, Specials, VisionTokenizer

DECISION_TASK = "decision"
PROCESSOR_FILE = "processor_config.json"
TOKENIZER_FILE = "tokenizer.json"
TOKENIZER_CONFIG_FILE = "tokenizer_config.json"
CONFIGS = (
    "config.json",
    VELA3V_CONFIG_FILE,
    PROCESSOR_FILE,
    TOKENIZER_FILE,
    TOKENIZER_CONFIG_FILE,
)
PROCESSOR_CLASS = "Idefics3Processor"
IMAGE_PROCESSOR_TYPE = "UltraVBertImageProcessor"
PROCESSOR_FLAGS = (
    "do_convert_rgb",
    "do_image_splitting",
    "do_normalize",
    "do_pad",
    "do_rescale",
    "do_resize",
)
LANCZOS = 1
RGB_CHANNELS = 3
# Idefics3's bound on a resized side.
MAX_IMAGE_SIZE = 4096
IMAGE_TOKEN = "<image>"
FAKE_TOKEN = "<fake_token_around_image>"
GLOBAL_TOKEN = "<global-img>"
QUESTION_MARK = "?"
WEIGHT_DTYPE = "F32"
# UltraBERT's layer types: global attention, and the local band of ``sliding_window``.
FULL, SLIDING = "full_attention", "sliding_attention"
LAYER_TYPES = (FULL, SLIDING)


@dataclass(frozen=True)
class DecisionTask:
    """``vela3v_config.json``'s decision task: its files, image edge and input limits."""

    file: str
    backbone_file: str
    edge: int
    max_images: int
    max_state_tokens: int


@dataclass(frozen=True)
class Vela3VPackage:
    """A verified vela3-fast-vision package, read for its decision task."""

    root: Path
    config: dict[str, Any]
    task: DecisionTask
    images: ImageSettings
    specials: Specials
    files: dict[str, str]
    model_sha256: str
    parameters: int

    @property
    def max_input_tokens(self) -> int:
        """The most tokens of one question's sequence: the text backbone's positions."""
        return int(self.config["text_config"]["max_position_embeddings"])


def _integer(value: Any, where: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise PackageError(f"{where} must be an integer of at least {minimum}")
    return value


def _mapping(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise PackageError(f"{where} must be an object")
    return value


def decision_task(vela3v: dict[str, Any]) -> DecisionTask:
    """The decision task of a ``vela3v_config.json``; it must be a rank-0 head over its own backbone."""
    where = f"{VELA3V_CONFIG_FILE}: tasks.{DECISION_TASK}"
    task = _mapping(
        _mapping(vela3v.get("tasks"), f"{VELA3V_CONFIG_FILE}: tasks").get(
            DECISION_TASK
        ),
        where,
    )
    if task.get("lora_rank") != 0 or task.get("lora_alpha") != 0:
        raise PackageError(
            f"{where} must be a rank-0 head (lora_rank and lora_alpha 0)"
        )
    file = package_file(task.get("file"), f"{where}.file")
    backbone = package_file(task.get("backbone_file"), f"{where}.backbone_file")
    if not file.endswith(".safetensors") or not backbone.endswith(".safetensors"):
        raise PackageError(f"{where} must name safetensors files")
    return DecisionTask(
        file=file,
        backbone_file=backbone,
        edge=_integer(task.get("edge"), f"{where}.edge"),
        max_images=_integer(task.get("max_images"), f"{where}.max_images"),
        max_state_tokens=_integer(
            task.get("max_state_tokens"), f"{where}.max_state_tokens"
        ),
    )


def check_config(config: dict[str, Any]) -> None:
    """``config.json`` must describe an UltraVBERT: a SigLIP vision encoder, a pixel shuffle and UltraBERT."""
    text = _mapping(config.get("text_config"), "config.json: text_config")
    vision = _mapping(config.get("vision_config"), "config.json: vision_config")
    if (
        config.get("model_type") != "ultravbert"
        or text.get("model_type") != "ultrabert"
        or vision.get("model_type") != "siglip_vision_model"
    ):
        raise PackageError("config.json does not describe the UltraVBERT backbone")
    if text.get("attention_bias") or text.get("mlp_bias"):
        raise PackageError(
            "config.json: the UltraBERT text encoder must have no biases"
        )
    if vision.get("num_channels", RGB_CHANNELS) != RGB_CHANNELS:
        raise PackageError("config.json: the vision encoder must read RGB images")
    if not isinstance(config.get("connector_norm"), bool):
        raise PackageError("config.json: connector_norm must be true or false")
    _integer(config.get("image_token_id"), "config.json: image_token_id", 0)
    factor = _integer(
        config.get("pixel_shuffle_factor"), "config.json: pixel_shuffle_factor"
    )
    side = _integer(
        vision.get("image_size"), "config.json: vision_config.image_size"
    ) // _integer(vision.get("patch_size"), "config.json: vision_config.patch_size")
    if side % factor:
        raise PackageError(
            "config.json: the pixel shuffle must divide the vision encoder's patch grid"
        )
    for key in (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "vocab_size",
        "max_position_embeddings",
    ):
        _integer(text.get(key), f"config.json: text_config.{key}")
    for key in ("hidden_size", "intermediate_size", "num_hidden_layers"):
        _integer(vision.get(key), f"config.json: vision_config.{key}")
    check_text_layers(text)
    if text["num_key_value_heads"] != text["num_attention_heads"]:
        raise PackageError(
            "config.json: the UltraBERT text encoder must have as many key and value heads as query heads"
        )
    if text.get("hidden_act", "silu") != "silu":
        raise PackageError("config.json: the UltraBERT text encoder must use SiLU")
    if not vision.get("vision_use_head", True):
        raise PackageError(
            "config.json: the vision encoder must have its attention pooling head"
        )


def check_text_layers(text: dict[str, Any]) -> None:
    """The text layers the native UltraBERT reproduces: full or sliding attention, each with default rotary embeddings."""
    kinds = text.get("layer_types")
    if (
        not isinstance(kinds, list)
        or len(kinds) != text["num_hidden_layers"]
        or not set(kinds) <= set(LAYER_TYPES)
    ):
        raise PackageError(
            "config.json: text_config.layer_types must give every layer full_attention or sliding_attention"
        )
    if SLIDING in kinds:
        _integer(text.get("sliding_window"), "config.json: text_config.sliding_window")
    rope = _mapping(
        text.get("rope_parameters"), "config.json: text_config.rope_parameters"
    )
    for kind in sorted(set(kinds)):
        where = f"config.json: text_config.rope_parameters.{kind}"
        entry = _mapping(rope.get(kind), where)
        if entry.get("rope_type", "default") != "default":
            raise PackageError(f"{where} must be default rotary embeddings")
        theta = entry.get("rope_theta")
        if (
            isinstance(theta, bool)
            or not isinstance(theta, (int, float))
            or not theta > 0
        ):
            raise PackageError(f"{where}.rope_theta must be a positive number")


def backbone_layout(config: dict[str, Any]) -> dict[str, list[int]]:
    """Every tensor of the UltraVBERT backbone file ``config.json`` describes, with its shape."""
    text, vision = config["text_config"], config["vision_config"]
    hidden, inner = text["hidden_size"], text["intermediate_size"]
    queries = text["num_attention_heads"] * text["head_dim"]
    keys = text["num_key_value_heads"] * text["head_dim"]
    width, wide = vision["hidden_size"], vision["intermediate_size"]
    patch = vision["patch_size"]
    positions = (vision["image_size"] // patch) ** 2
    layout: dict[str, list[int]] = {
        "connector.modality_projection.weight": [
            hidden,
            width * config["pixel_shuffle_factor"] ** 2,
        ],
        "text_model.embed_tokens.weight": [text["vocab_size"], hidden],
        "text_model.norm.weight": [hidden],
        "vision_model.embeddings.patch_embedding.weight": [
            width,
            RGB_CHANNELS,
            patch,
            patch,
        ],
        "vision_model.embeddings.patch_embedding.bias": [width],
        "vision_model.embeddings.position_embedding.weight": [positions, width],
        "vision_model.post_layernorm.weight": [width],
        "vision_model.post_layernorm.bias": [width],
    }
    if config["connector_norm"]:
        layout["connector.norm.weight"] = [hidden]
    for index in range(text["num_hidden_layers"]):
        layer = f"text_model.layers.{index}"
        layout.update(
            {
                f"{layer}.input_layernorm.weight": [hidden],
                f"{layer}.post_attention_layernorm.weight": [hidden],
                f"{layer}.self_attn.q_proj.weight": [queries, hidden],
                f"{layer}.self_attn.k_proj.weight": [keys, hidden],
                f"{layer}.self_attn.v_proj.weight": [keys, hidden],
                f"{layer}.self_attn.o_proj.weight": [hidden, queries],
                f"{layer}.mlp.gate_proj.weight": [inner, hidden],
                f"{layer}.mlp.up_proj.weight": [inner, hidden],
                f"{layer}.mlp.down_proj.weight": [hidden, inner],
            }
        )
    for index in range(vision["num_hidden_layers"]):
        layer = f"vision_model.encoder.layers.{index}"
        for norm in ("layer_norm1", "layer_norm2"):
            layout[f"{layer}.{norm}.weight"] = [width]
            layout[f"{layer}.{norm}.bias"] = [width]
        for projection in ("q_proj", "k_proj", "v_proj", "out_proj"):
            layout[f"{layer}.self_attn.{projection}.weight"] = [width, width]
            layout[f"{layer}.self_attn.{projection}.bias"] = [width]
        layout[f"{layer}.mlp.fc1.weight"] = [wide, width]
        layout[f"{layer}.mlp.fc1.bias"] = [wide]
        layout[f"{layer}.mlp.fc2.weight"] = [width, wide]
        layout[f"{layer}.mlp.fc2.bias"] = [width]
    if vision.get("vision_use_head", True):
        head = "vision_model.head"
        layout.update(
            {
                f"{head}.probe": [1, 1, width],
                f"{head}.attention.in_proj_weight": [3 * width, width],
                f"{head}.attention.in_proj_bias": [3 * width],
                f"{head}.attention.out_proj.weight": [width, width],
                f"{head}.attention.out_proj.bias": [width],
                f"{head}.layernorm.weight": [width],
                f"{head}.layernorm.bias": [width],
                f"{head}.mlp.fc1.weight": [wide, width],
                f"{head}.mlp.fc1.bias": [wide],
                f"{head}.mlp.fc2.weight": [width, wide],
                f"{head}.mlp.fc2.bias": [width],
            }
        )
    return layout


def head_layout(hidden: int) -> dict[str, list[int]]:
    """The decision head's six tensors: ``Linear(h, h)``, ``LayerNorm(h)`` and ``Linear(h, 1)``."""
    return {
        "head.net.0.weight": [hidden, hidden],
        "head.net.0.bias": [hidden],
        "head.net.2.weight": [hidden],
        "head.net.2.bias": [hidden],
        "head.net.3.weight": [1, hidden],
        "head.net.3.bias": [1],
    }


def check_tensors(path: Path, expected: dict[str, list[int]]) -> int:
    """A weight file's header against its expected tensors (names, shapes, FP32); its element count."""
    header = {
        name: meta
        for name, meta in safetensors_header(path).items()
        if name != "__metadata__"
    }
    missing = sorted(set(expected) - set(header))
    extra = sorted(set(header) - set(expected))
    if missing or extra:
        raise PackageError(
            f"{path.name} does not hold the expected tensors (missing {missing[:3]}, unexpected {extra[:3]})"
        )
    for name, shape in expected.items():
        meta = header[name]
        if (
            not isinstance(meta, dict)
            or meta.get("shape") != shape
            or meta.get("dtype") != WEIGHT_DTYPE
        ):
            raise PackageError(f"{path.name}: {name} must be {WEIGHT_DTYPE} {shape}")
    return sum(math.prod(shape) for shape in expected.values())


def image_settings(
    processor: dict[str, Any], task: DecisionTask, config: dict[str, Any]
) -> ImageSettings:
    """The image processor at the decision edge; another processor or path is refused."""
    if processor.get("processor_class") != PROCESSOR_CLASS:
        raise PackageError(f"{PROCESSOR_FILE}: the processor must be {PROCESSOR_CLASS}")
    images = _mapping(
        processor.get("image_processor"), f"{PROCESSOR_FILE}: image_processor"
    )
    if images.get("image_processor_type") != IMAGE_PROCESSOR_TYPE:
        raise PackageError(
            f"{PROCESSOR_FILE}: the image processor must be {IMAGE_PROCESSOR_TYPE}"
        )
    unset = [flag for flag in PROCESSOR_FLAGS if images.get(flag) is not True]
    if unset:
        raise PackageError(
            f"{PROCESSOR_FILE}: unsupported image processor settings {unset}"
        )
    if images.get("resample") != LANCZOS:
        raise PackageError(
            f"{PROCESSOR_FILE}: the image processor must resample with Lanczos (1)"
        )
    tile = _integer(
        _mapping(images.get("max_image_size"), f"{PROCESSOR_FILE}: max_image_size").get(
            "longest_edge"
        ),
        f"{PROCESSOR_FILE}: max_image_size.longest_edge",
    )
    vision = config["vision_config"]
    if vision["image_size"] != tile:
        raise PackageError(
            f"{PROCESSOR_FILE}: the tile must be the vision encoder's image size"
        )
    if not tile < task.edge <= MAX_IMAGE_SIZE:
        raise PackageError(
            f"{VELA3V_CONFIG_FILE}: the decision edge must be larger than one tile"
            f" and at most {MAX_IMAGE_SIZE}"
        )
    side = math.ceil(task.edge / tile)
    if side * side > _integer(
        images.get("max_image_tiles"), f"{PROCESSOR_FILE}: max_image_tiles"
    ):
        raise PackageError(
            f"{PROCESSOR_FILE}: max_image_tiles must allow the decision edge's {side} x {side} tiles"
        )
    seq_len = _integer(
        processor.get("image_seq_len"), f"{PROCESSOR_FILE}: image_seq_len"
    )
    if (
        seq_len * config["pixel_shuffle_factor"] ** 2
        != (tile // vision["patch_size"]) ** 2
    ):
        raise PackageError(
            f"{PROCESSOR_FILE}: image_seq_len does not match the vision encoder and pixel shuffle"
        )
    factor = images.get("rescale_factor")
    if isinstance(factor, bool) or not isinstance(factor, (int, float)) or factor <= 0:
        raise PackageError(
            f"{PROCESSOR_FILE}: rescale_factor must be a positive number"
        )
    return ImageSettings(
        edge=task.edge,
        tile=tile,
        image_seq_len=seq_len,
        image_mean=_per_channel(images.get("image_mean"), "image_mean"),
        image_std=_per_channel(images.get("image_std"), "image_std", positive=True),
        rescale_factor=float(factor),
    )


def _per_channel(
    values: Any, name: str, *, positive: bool = False
) -> tuple[float, ...]:
    if (
        not isinstance(values, list)
        or len(values) != RGB_CHANNELS
        or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in values
        )
        or (positive and any(v <= 0 for v in values))
    ):
        raise PackageError(
            f"{PROCESSOR_FILE}: {name} must hold one number per RGB channel"
        )
    return tuple(float(v) for v in values)


def specials(
    tokenizer: VisionTokenizer,
    tokenizer_config: dict[str, Any],
    config: dict[str, Any],
    task: DecisionTask,
    tile: int,
) -> Specials:
    """The tokens the sequences use, checked against the tokenizer, its config and ``config.json``."""
    vocab = config["text_config"]["vocab_size"]

    def token(name: Any, where: str) -> int:
        found = tokenizer.token_id(name) if isinstance(name, str) else None
        if found is None or found >= vocab:
            raise PackageError(
                f"{TOKENIZER_FILE} has no {where} token inside the backbone's vocabulary"
            )
        return found

    if tokenizer.id_token(NO_IMAGE_PREFIX) != tokenizer_config.get("bos_token"):
        raise PackageError(
            f"{TOKENIZER_FILE}: token {NO_IMAGE_PREFIX} must be the beginning-of-text token"
        )
    if token(IMAGE_TOKEN, "image") != config["image_token_id"]:
        raise PackageError(
            f"{TOKENIZER_FILE}: {IMAGE_TOKEN} is not config.json's image_token_id"
        )
    token(FAKE_TOKEN, "image boundary")
    token(GLOBAL_TOKEN, "global image")
    most = math.ceil(task.edge / tile)
    for row in range(1, most + 1):
        for col in range(1, most + 1):
            token(f"<row_{row}_col_{col}>", "tile position")
    base = tokenizer.base_vocab
    if tokenizer_config.get("vocab_size") != base:
        raise PackageError(
            f"{TOKENIZER_CONFIG_FILE}: vocab_size is not the tokenizer's base vocabulary"
        )
    question_mark = token(QUESTION_MARK, "question mark")
    if question_mark >= base:
        raise PackageError(f"{TOKENIZER_FILE}: the question mark must be a base token")
    return Specials(
        sep=token(tokenizer_config.get("sep_token"), "separator"),
        question_mark=question_mark,
        base_vocab=base,
    )


def verify(root: Path, expected: dict[str, str] | None) -> Vela3VPackage:
    """Check every file the decision task reads; ``expected`` is the built-in table's digests for a pinned revision."""
    root = Path(root)
    if member_of_vision(root) is None:
        raise PackageError(
            f"{VELA3V_CONFIG_FILE} does not describe a {VELA3V_ENCODER} package"
        )
    task = decision_task(read_json(root / VELA3V_CONFIG_FILE, mapping=True))
    weights = sorted({task.backbone_file, task.file})
    files = named_files(root, [*CONFIGS, *weights])
    if expected is not None:
        wrong = sorted(
            name
            for name in set(expected) | set(files)
            if expected.get(name) != files.get(name)
        )
        if wrong:
            raise PackageError(f"files differ from the pinned revision: {wrong[:5]}")
    # A Hub snapshot of a pinned revision holds only the pinned files, checked
    # above; an unpinned package's SHA256SUMS must list every file read here.
    sums = read_sums(root, required=expected is None)
    if expected is None:
        unlisted = sorted(name for name in files if name not in sums)
        if unlisted:
            raise PackageError(f"{SUMS_FILE} does not list {unlisted[:5]}")
    mismatched = sorted(
        name for name, digest in files.items() if name in sums and sums[name] != digest
    )
    if mismatched:
        raise PackageError(f"files differ from {SUMS_FILE}: {mismatched[:5]}")
    config = read_json(root / "config.json", mapping=True)
    check_config(config)
    images = image_settings(
        read_json(root / PROCESSOR_FILE, mapping=True), task, config
    )
    tokenizer = VisionTokenizer(root / TOKENIZER_FILE)
    tokens = specials(
        tokenizer,
        read_json(root / TOKENIZER_CONFIG_FILE, mapping=True),
        config,
        task,
        images.tile,
    )
    parameters = check_tensors(
        root / task.backbone_file, backbone_layout(config)
    ) + check_tensors(
        root / task.file, head_layout(config["text_config"]["hidden_size"])
    )
    return Vela3VPackage(
        root=root,
        config=config,
        task=task,
        images=images,
        specials=tokens,
        files=files,
        model_sha256=sha256_json({name: files[name] for name in weights}),
        parameters=parameters,
    )
