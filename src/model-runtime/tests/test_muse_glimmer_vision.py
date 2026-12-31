"""The native Muse Glimmer vision tower against Transformers' modules, as the release's remote code runs them (FP64)."""

from __future__ import annotations

from itertools import pairwise

import pytest
import torch
from vllm_srun.engines.native.models.muse_glimmer_vision import (
    MuseGlimmerVisionBackbone,
    interpolation,
    windows,
)

transformers = pytest.importorskip("transformers")
pytest.importorskip("transformers.models.muse_glimmer")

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
COMPOSITE = {
    "out_hidden_size": 128,
    "projector_hidden_size": 24,
    "projector_hidden_act": "gelu",
}
TEXT_HIDDEN, TEXT_EPS = 16, 1e-5
# Two images whose grids are not multiples of the 4-patch window, so windows are cut at the borders.
GRIDS = [(1, 6, 10), (1, 8, 4)]


def reference_modules() -> dict[str, torch.nn.Module]:
    from transformers.models.muse_glimmer.configuration_muse_glimmer import (
        MuseGlimmerVisionConfig,
    )
    from transformers.models.muse_glimmer.modeling_muse_glimmer import (
        MuseGlimmerRMSNorm,
        MuseGlimmerVisionAdapter,
        MuseGlimmerVisionModel,
    )

    vision = MuseGlimmerVisionConfig(
        **{k: v for k, v in VISION.items() if k != "model_type"}
    )
    vision._attn_implementation = "sdpa"
    composite = type("Composite", (), COMPOSITE)()
    torch.manual_seed(0)
    modules = {
        "vision_tower": MuseGlimmerVisionModel(vision),
        "vision_adapter": MuseGlimmerVisionAdapter(composite),
        "vision_projection": torch.nn.Linear(
            COMPOSITE["projector_hidden_size"], TEXT_HIDDEN, bias=False
        ),
        "vision_norm": MuseGlimmerRMSNorm(eps=TEXT_EPS, with_scale=False),
    }
    with torch.no_grad():
        for module in modules.values():
            for parameter in module.parameters():
                parameter.normal_(0.0, 0.2)
            module.double().eval()
    return modules


def native(reference: dict[str, torch.nn.Module]) -> MuseGlimmerVisionBackbone:
    config = {
        **VISION,
        **COMPOSITE,
        "text_hidden_size": TEXT_HIDDEN,
        "text_rms_norm_eps": TEXT_EPS,
    }
    module = MuseGlimmerVisionBackbone(config)
    module.computed_buffers()
    state = {
        f"{name}.{key}": value
        for name, part in reference.items()
        for key, value in part.state_dict().items()
    }
    missing, unexpected = module.load_state_dict(state, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    return module.double().eval()


def test_the_tower_matches_transformers_as_the_remote_code_runs_it() -> None:
    reference = reference_modules()
    module = native(reference)
    patches = sum(t * h * w for t, h, w in GRIDS)
    torch.manual_seed(1)
    pixels = torch.randn(patches, 2 * 3 * 2 * 2, dtype=torch.float64)
    grid_thw = torch.tensor(GRIDS)
    indices, weights = interpolation(GRIDS, 4, 4, True)
    with torch.no_grad():
        tower = reference["vision_tower"](
            pixel_values=pixels,
            grid_thw=grid_thw,
            interp_indices=indices,
            interp_weights=weights,
        ).last_hidden_state
        expected = reference["vision_norm"](
            reference["vision_projection"](reference["vision_adapter"](tower))
        )
        got = module(pixels, GRIDS)
    assert got.shape == (patches // 4, TEXT_HIDDEN)
    assert torch.allclose(got, expected, rtol=0, atol=1e-12), (
        (got - expected).abs().max().item()
    )


def test_windows_cover_every_patch_once() -> None:
    order, bounds = windows(GRIDS, 4)
    assert sorted(order.tolist()) == list(range(sum(h * w for _, h, w in GRIDS)))
    assert bounds[0] == 0 and bounds[-1] == len(order)
    assert all(b > a for a, b in pairwise(bounds))
