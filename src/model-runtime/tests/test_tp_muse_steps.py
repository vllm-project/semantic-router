"""Muse's CPU payload, packed text positions and committed prefix semantics."""

from dataclasses import replace

import pytest
import torch
from vllm_srun.engines.native.models.muse_glimmer import MuseGlimmerBackbone
from vllm_srun.engines.native.parallel.muse_steps import MuseInput

from .test_tp_muse import CONFIG

PREFIX = (0, 1, 2, 3, 4)
BLOCKS = ((5, 6), (7, 8, 9))


def test_bounded_muse_payload():
    fresh = MuseInput(PREFIX, BLOCKS)
    continued = MuseInput((), BLOCKS, len(PREFIX))
    for step in (fresh, continued):
        data = step.to_bytes()
        assert MuseInput.from_bytes(data) == step
        for bad in (b"", b"bad!" + data[4:], data[:-1], data + b"\0"):
            with pytest.raises(ValueError, match="payload"):
                MuseInput.from_bytes(bad)
    assert fresh.token_count == 10
    assert continued.token_count == 5
    with pytest.raises(ValueError, match="token ID"):
        fresh.validate(9)


@pytest.mark.parametrize(
    "step",
    [
        MuseInput((), BLOCKS),
        MuseInput(PREFIX, BLOCKS, 5),
        MuseInput(PREFIX, ()),
        MuseInput(PREFIX, ((),)),
        MuseInput((), BLOCKS, 65_535),
        MuseInput(PREFIX, ((1,),) * 4_097),
        MuseInput(PREFIX, ((-1,),)),
        MuseInput(PREFIX, ((True,),)),
        MuseInput(PREFIX, ((1 << 32,),)),
    ],
)
def test_invalid_muse_inputs(step):
    with pytest.raises(ValueError, match="Muse"):
        step.to_bytes()


@torch.no_grad()
def test_prefix_reuse_matches_independent_questions():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        model = MuseGlimmerBackbone(dict(CONFIG)).eval()
    model.computed_buffers()

    # Single-question native reference, with no packing or saved contexts.
    expected = []
    for block in BLOCKS:
        ids = torch.tensor([PREFIX + block])
        hidden = model.forward_rows(
            model.embed(ids),
            torch.ones_like(ids),
            [len(PREFIX)],
            torch.arange(ids.numel())[None, None],
            padded=False,
        )
        expected.append(hidden[0, -1])
    fresh = MuseInput(PREFIX, BLOCKS)
    actual, state = fresh.forward(model, context=None, save=True)
    torch.testing.assert_close(actual, torch.stack(expected), atol=1e-5, rtol=1e-5)
    assert state is not None
    before = state.keys.clone(), state.values.clone()
    resumed = MuseInput((), BLOCKS[::-1], len(PREFIX))
    reads, pending = resumed.forward(model, context=state, save=False)
    assert pending is None
    torch.testing.assert_close(reads, actual.flip(0), atol=1e-5, rtol=1e-5)
    assert torch.equal(state.keys, before[0]) and torch.equal(state.values, before[1])

    # Equal prefix lengths alone do not make full and local KV interchangeable.
    for incompatible in (
        replace(state, keys=state.keys[:, :, :1]),
        replace(state, values=state.values[:-1]),
        replace(state, values=state.values.half()),
        replace(state, keys=state.keys.to("meta")),
    ):
        with pytest.raises(ValueError, match="context"):
            resumed.forward(model, context=incompatible, save=False)

    wrong = MuseInput((), BLOCKS, len(PREFIX) - 1)
    with pytest.raises(ValueError, match="context"):
        wrong.forward(model, context=state, save=False)
    with pytest.raises(ValueError, match="context"):
        resumed.forward(model, context=None, save=False)
    with pytest.raises(ValueError, match="context"):
        resumed.forward(model, context=state, save=True)
