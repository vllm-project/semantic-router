"""A branched forward can hand back each state's cache entry, equal to a separate encode."""

from __future__ import annotations

import pytest
import torch
from vllm_srun.engines.native.models.branch import PREFIX_BIDIR, Branches
from vllm_srun.engines.native.models.common import ALL_KEYS
from vllm_srun.families.decision3 import package as pkg
from vllm_srun.testing.decision3 import write_fixture

from .test_state_cache import native_model, start
from .test_state_once import FP32_TOLERANCE


def encode_state(model, tokens, device):
    """Read just the state, saving each layer's rotary K/V or convolution and delta state."""
    assert model.kernels is not None
    ids = torch.tensor([tokens], device=device, dtype=torch.long)
    hidden = model.embed_tokens(ids)
    positions = torch.arange(len(tokens), device=device)[None, None].expand(3, 1, -1)
    rotary = model.rotary_emb(hidden, positions)
    mask = ALL_KEYS if model.layout == PREFIX_BIDIR else None
    layers = []
    for layer in model.layers:
        hidden, state = layer.forward_cached(
            hidden, rotary, mask, None, model.kernels, None
        )
        layers.append(state)
    return tuple(layers)


@pytest.mark.parametrize("layout", pkg.STATE_ONCE_MODES)
def test_branched_forward_captures_each_state_as_encode_state(tmp_path, layout):
    package = write_fixture(tmp_path / "fixture", layout, seed=31)
    runtime = start(package, 0)
    try:
        model = native_model(runtime)
        backbone = model._state_once()
        device = model.device
        vocab = backbone.embed_tokens.num_embeddings
        generator = torch.Generator().manual_seed(7)
        # One state longer than the convolution window, one shorter, each with its own block.
        states = [
            torch.randint(vocab, (37,), generator=generator).tolist(),
            torch.randint(vocab, (3,), generator=generator).tolist(),
        ]
        blocks = [
            torch.randint(vocab, (5,), generator=generator).tolist(),
            torch.randint(vocab, (4,), generator=generator).tolist(),
        ]
        owners = [0, 1]
        ids = torch.tensor(
            [[t for seq in (*states, *blocks) for t in seq]], device=device
        )
        positions = [torch.arange(len(s)).expand(3, -1) for s in states]
        positions += [
            torch.arange(len(states[o]), len(states[o]) + len(b)).expand(3, -1)
            for o, b in zip(owners, blocks, strict=True)
        ]
        layout_ = Branches(
            [len(s) for s in states],
            [len(b) for b in blocks],
            owners,
            backbone.layout,
            device,
        )
        layout_.capture = []
        with torch.inference_mode():
            backbone.forward_branches(
                backbone.embed_tokens(ids),
                torch.cat(positions, dim=1).to(device),
                layout_,
            )
            encoded = [encode_state(backbone, tuple(s), device) for s in states]
        assert len(layout_.capture) == len(backbone.layers)
        for index, layer in enumerate(layout_.capture):
            assert len(layer) == len(states)
            for state, (first, second) in enumerate(layer):
                expected = encoded[state][index]
                for got, want in ((first, expected[0]), (second, expected[1])):
                    assert got.shape == want.shape, (index, state)
                    torch.testing.assert_close(
                        got.float(), want.float(), atol=FP32_TOLERANCE, rtol=0
                    )
    finally:
        runtime.stop()
