"""UltraVBERT in the native engine: the vision tower, image features in UltraBERT rows, and the encoder batch contract."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from safetensors.torch import load_file
from vllm_srun.accel.cpu import CPUAccelerator
from vllm_srun.accel.kernels import reference_kernels
from vllm_srun.engines.native.engine import NativeEngine, load_tower
from vllm_srun.engines.native.models.ultravbert_vision import pixel_shuffle
from vllm_srun.engines.native.weights import iter_tensors, load_backbone
from vllm_srun.plugins.base import (
    BackboneSpec,
    DeviceInfo,
    DtypePolicy,
    EncoderBatch,
    EngineOptions,
    ImageInputs,
    ModelSpec,
)
from vllm_srun.testing.fixtures import save
from vllm_srun.testing.vela3v import IMAGE_TOKENS, write_vision_package

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

CPU = DeviceInfo(accelerator="cpu", index=None, name="cpu")
BACKBONE = "backbone_h2.safetensors"
# The release's rotary bases per layer type.
THETAS = {"sliding_attention": 10_000.0, "full_attention": 2_560_000.0}
MODERNVBERT = "transformers.models.modernvbert.modeling_modernvbert"
ULTRABERT = "transformers.models.ultrabert.modeling_ultrabert"


@pytest.fixture(scope="module")
def package(tmp_path_factory) -> Path:
    return write_vision_package(tmp_path_factory.mktemp("ultravbert") / "vision")


@pytest.fixture(scope="module")
def config(package) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((package / "config.json").read_text())
    return loaded


def native_text(text: dict[str, Any]) -> dict[str, Any]:
    """The text config in the native module's spelling: per-layer windows and rotary bases."""
    kinds = text["layer_types"]
    return {
        **text,
        "attention_windows": [
            text["sliding_window"] if kind == "sliding_attention" else None
            for kind in kinds
        ],
        "rope_theta": [THETAS[kind] for kind in kinds],
    }


def model_spec(package: Path, config: dict[str, Any]) -> ModelSpec:
    files = (package / BACKBONE,)
    return ModelSpec(
        name="ultravbert",
        backbone=BackboneSpec(
            "ultrabert", native_text(config["text_config"]), files, "text_model."
        ),
        dtype=DtypePolicy(autocast=None, bf16_resident=False),
        max_input_tokens=2048,
        encoder=True,
        towers={"vision": BackboneSpec("ultravbert_vision", config, files)},
    )


@pytest.fixture(scope="module")
def loaded(package, config):
    return NativeEngine().load(
        model_spec(package, config), CPUAccelerator(), CPU, EngineOptions(threads=2)
    )


def frames(
    count: int, seed: int = 0
) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
    """``count`` normalized 512 px frames and their tile grids."""
    generator = torch.Generator().manual_seed(seed)
    pixels = torch.randn(count, 3, 512, 512, generator=generator)
    return pixels, [(1, 32, 32)] * count


def row(config: dict[str, Any], count: int, seed: int = 0) -> torch.Tensor:
    """One ``[1, L]`` row: text, ``count`` frames' 64 placeholders each, then more text than the window."""
    generator = torch.Generator().manual_seed(seed)
    text_vocab = config["image_token_id"] - IMAGE_TOKENS.index("<image>")
    before = torch.randint(1, text_vocab, (9,), generator=generator)
    after = torch.randint(1, text_vocab, (30,), generator=generator)
    image = torch.full((64 * count,), config["image_token_id"])
    return torch.cat([before, image, after])[None]


def stock(path: str, name: str) -> Any:
    """A Transformers class, or a skip: the test extra allows any 5.x, which may predate it."""
    found = getattr(pytest.importorskip(path), name, None)
    if found is None:
        pytest.skip(f"this Transformers has no {name}")
    return found


def stock_features(
    config: dict[str, Any], tensors: dict[str, torch.Tensor], pixels: torch.Tensor
) -> torch.Tensor:
    """``ModernVBertModel.get_image_features`` composed from stock classes, plus the package's connector norm."""
    vision_config = stock("transformers", "SiglipVisionConfig")
    vision_model = stock("transformers", "SiglipVisionModel")
    connector_class = stock(MODERNVBERT, "ModernVBertConnector")
    norm_class = stock(ULTRABERT, "UltrabertRMSNorm")
    vision = {k: v for k, v in config["vision_config"].items() if k != "model_type"}
    text = config["text_config"]
    trunk = vision_model(vision_config(**vision, attn_implementation="sdpa")).eval()
    # Some 5.x releases name the trunk's tensors without the checkpoint's prefix.
    named = any(key.startswith("vision_model.") for key in trunk.state_dict())
    trunk.load_state_dict(
        {
            name if named else name.removeprefix("vision_model."): tensor
            for name, tensor in tensors.items()
            if name.startswith("vision_model.")
        },
        strict=True,
    )
    connector = connector_class(
        SimpleNamespace(
            pixel_shuffle_factor=config["pixel_shuffle_factor"],
            vision_config=SimpleNamespace(hidden_size=vision["hidden_size"]),
            text_config=SimpleNamespace(hidden_size=text["hidden_size"]),
        )
    ).eval()
    connector.load_state_dict(
        {"modality_projection.weight": tensors["connector.modality_projection.weight"]}
    )
    with torch.inference_mode():
        features = connector(trunk(pixel_values=pixels).last_hidden_state)
        if config["connector_norm"]:
            norm = norm_class(text["hidden_size"], eps=text["rms_norm_eps"])
            norm.load_state_dict({"weight": tensors["connector.norm.weight"]})
            features = norm(features)
    return features.reshape(-1, features.shape[-1])


@pytest.mark.reference
@pytest.mark.parametrize("connector_norm", [True, False])
@pytest.mark.parametrize("count", [1, 3])
def test_the_tower_matches_stock_siglip_and_the_modernvbert_connector(
    package, config, tmp_path, connector_norm, count
):
    tensors = load_file(str(package / BACKBONE))
    config = {**config, "connector_norm": connector_norm}
    if not connector_norm:
        del tensors["connector.norm.weight"]
    save(tensors, tmp_path / BACKBONE)
    tower = load_tower(
        BackboneSpec("ultravbert_vision", config, (tmp_path / BACKBONE,))
    )
    tower.kernels = reference_kernels("cpu")
    pixels, grids = frames(count)
    with torch.inference_mode():
        features = tower(pixels, grids)
    assert features.shape == (64 * count, config["text_config"]["hidden_size"])
    assert torch.equal(features, stock_features(config, tensors, pixels))


def test_pixel_shuffle_concatenates_each_block_of_patches_row_major():
    side, factor, dim = 8, 2, 3
    hidden = torch.arange(side * side * dim, dtype=torch.float32).view(1, -1, dim)
    shuffled = pixel_shuffle(hidden, factor)
    blocks = side // factor
    assert shuffled.shape == (1, blocks * blocks, dim * factor * factor)
    patches = hidden.view(side, side, dim)
    for block_row in range(blocks):
        for block_col in range(blocks):
            expected = torch.cat(
                [
                    patches[block_row * factor + r, block_col * factor + c]
                    for r in range(factor)
                    for c in range(factor)
                ]
            )
            assert torch.equal(shuffled[0, block_row * blocks + block_col], expected)


def test_the_pooling_head_is_loaded_and_never_run(loaded, package):
    tower = loaded.towers["vision"]
    head = tower.vision_model.head
    assert not any(parameter.is_meta for parameter in head.parameters())
    assert tower.vision_model.kernels is loaded.kernels
    calls: list[Any] = []
    handle = head.register_forward_hook(lambda *args: calls.append(args))
    try:
        loaded.tower_features("vision", *frames(1))
    finally:
        handle.remove()
    assert calls == []
    # Every tensor of the shared file: the text stack, the trunk with its head, the connector.
    tensors = load_file(str(package / BACKBONE))
    assert loaded.parameter_count() == sum(t.numel() for t in tensors.values())


def test_each_frame_needs_one_tile_grid(loaded):
    pixels, grids = frames(2)
    with pytest.raises(ValueError, match="grid"):
        loaded.tower_features("vision", pixels, grids[:1])
    with pytest.raises(ValueError, match="grid"):
        loaded.tower_features("vision", pixels, [(1, 32, 32), (1, 16, 64)])


def test_unread_prefixes_skip_only_what_they_name(tmp_path):
    class Owner(torch.nn.Module):
        unread_prefixes = ("text_model.",)

        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(2))

    shared = tmp_path / "shared.safetensors"
    save({"weight": torch.ones(2), "text_model.weight": torch.ones(5)}, shared)
    assert [name for name, _ in iter_tensors([shared], skip=("text_model.",))] == [
        "weight"
    ]
    module = Owner()
    load_backbone(module, [shared], strict=True)
    assert torch.equal(module.weight, torch.ones(2))
    stray = tmp_path / "stray.safetensors"
    save({"weight": torch.ones(2), "text_modelx.weight": torch.ones(1)}, stray)
    with pytest.raises(ValueError, match="text_modelx"):
        load_backbone(Owner(), [stray], strict=True)


def test_embeddings_without_images_leave_the_text_path_unchanged(loaded, config):
    backbone = loaded.backbone
    ids = row(config, 0)
    layout = backbone.padded(None, 1, ids.shape[1], "cpu")
    with torch.inference_mode():
        assert torch.equal(backbone.embed(ids), backbone.embed_tokens(ids))
        plain = backbone.encode(ids, layout, (1, 2))
        embedded = backbone.encode(
            ids, layout, (1, 2), inputs_embeds=backbone.embed(ids)
        )
        text_only = loaded.encode(EncoderBatch(ids, None)).hidden[2]
    assert all(torch.equal(plain[exit], embedded[exit]) for exit in (1, 2))
    assert torch.equal(text_only, plain[2])


@pytest.mark.reference
@pytest.mark.parametrize("count", [1, 3])
def test_image_rows_match_stock_ultrabert_over_the_merged_embeddings(
    loaded, package, config, count
):
    text = {k: v for k, v in config["text_config"].items() if k != "model_type"}
    reference = stock(ULTRABERT, "UltrabertModel")(
        stock("transformers", "UltrabertConfig")(
            **text,
            rope_parameters={
                kind: {"rope_type": "default", "rope_theta": theta}
                for kind, theta in THETAS.items()
            },
            attn_implementation="sdpa",
        )
    ).eval()
    tensors = load_file(str(package / BACKBONE))
    reference.load_state_dict(
        {
            name.removeprefix("text_model."): tensor
            for name, tensor in tensors.items()
            if name.startswith("text_model.")
        },
        strict=True,
    )
    pixels, grids = frames(count)
    ids = row(config, count)
    assert ids.shape[1] > text["sliding_window"]
    token = config["image_token_id"]
    with torch.inference_mode():
        features = stock_features(config, tensors, pixels)
        embeds = reference.embed_tokens(ids)
        embeds[ids == token] = features
        expected = reference(
            inputs_embeds=embeds, attention_mask=torch.ones_like(ids)
        ).last_hidden_state
    batch = EncoderBatch(ids, None, images=ImageInputs(pixels, grids, token))
    assert torch.equal(loaded.encode(batch).hidden[2], expected)


def test_image_features_from_pixels_or_precomputed_give_the_same_states(loaded, config):
    pixels, grids = frames(2, seed=3)
    ids = row(config, 2)
    token = config["image_token_id"]
    features = loaded.tower_features("vision", pixels, grids)
    from_pixels = loaded.encode(
        EncoderBatch(ids, None, layers=(0, 2), images=ImageInputs(pixels, grids, token))
    ).hidden
    from_features = loaded.encode(
        EncoderBatch(
            ids,
            torch.ones_like(ids),
            layers=(0, 2),
            images=ImageInputs(None, grids, token, features=features),
        )
    ).hidden
    assert torch.equal(from_pixels[2], from_features[2])
    # Exit 0 is the merged embeddings: the features sit on the placeholders, in order.
    assert torch.equal(from_pixels[0][ids == token], features)
    assert torch.equal(
        from_pixels[0][ids != token], loaded.backbone.embed_tokens(ids[ids != token])
    )


@pytest.mark.parametrize(
    "change",
    [{"lengths": "packed"}, {"branch": "other"}, {"reduced": True}],
    ids=["packed", "branched", "reduced"],
)
def test_an_image_batch_runs_padded_rows_on_the_backbones_own_stack(
    loaded, config, change
):
    pixels, grids = frames(1)
    ids = row(config, 1)
    if "lengths" in change:
        change = {"lengths": [ids.shape[1]]}
        ids = ids[0]
    images = ImageInputs(pixels, grids, config["image_token_id"])
    with pytest.raises(ValueError, match="never packed, branched or reduced"):
        loaded.encode(EncoderBatch(ids, None, images=images, **change))


def test_placeholders_must_match_the_image_features(loaded, config):
    token = config["image_token_id"]
    pixels, grids = frames(2)
    with pytest.raises(ValueError, match="64 image tokens but 128 image features"):
        loaded.encode(
            EncoderBatch(row(config, 1), None, images=ImageInputs(pixels, grids, token))
        )
    one = loaded.tower_features("vision", *frames(1))
    with pytest.raises(ValueError, match="128 image tokens but the features hold 64"):
        loaded.encode(
            EncoderBatch(
                row(config, 2),
                None,
                images=ImageInputs(None, grids, token, features=one),
            )
        )
