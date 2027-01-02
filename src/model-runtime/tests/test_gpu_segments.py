"""GPU: segments behind kept states on random backbones at d3-edge's dimensions (ROCm gfx942, gfx1201, gfx1151).

The fused layers must give the same bits whether or not a forward keeps its states, plain and looped; and rows that
run behind a kept state, eager and without the state's rows, must answer as the branched forward does within BF16
rounding.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from vllm_srun.engines.native.models.branch import (  # noqa: E402
    PREFIX_BIDIR,
    StaticBranches,
    pack_layout,
    static_layout,
)
from vllm_srun.engines.native.models.segments import (  # noqa: E402
    Kept,
    Level,
    StaticKeeper,
    copied,
    keep_layout,
)

from . import test_gpu_state_once as once  # noqa: E402
from .test_gpu_recurrence import looped  # noqa: E402

pytestmark = pytest.mark.gpu

LOOPS = ("plain", "all", "questions")


def backbone_of(loop: str):
    if loop != "plain":
        return looped(loop, fused=True)
    accelerator, device = once._device()
    return once.build(PREFIX_BIDIR, accelerator, device, fused=True, variants=True)


def forward(backbone, loop, states, blocks, owners, keeps=False):
    """The blocks' last rows in the static layout, as the engine runs them, and the states that forward kept."""
    device = backbone.embed_tokens.weight.device
    questions = loop == "questions"
    shape, values = static_layout(
        states, blocks, owners, 4, gaps=False, merged=not questions, questions=questions
    )
    ints32, ints64 = (t.to(device) for t in pack_layout(shape, values))
    view = StaticBranches(shape, backbone.layout, ints32, ints64, values)
    starts, lengths = values["cu_states"], [len(state) for state in states]
    extra = {}
    if keeps:
        taken, picks = keep_layout(
            shape,
            starts,
            lengths,
            [len(block) for block in blocks],
            owners,
            range(len(states)),
        )
        extra["keeper"] = StaticKeeper(shape, taken, torch.from_numpy(picks).to(device))
    with torch.inference_mode():
        hidden = backbone.forward_branches(
            backbone.embed(view.ids[None]),
            view.positions.expand(3, -1),
            view,
            view.last,
            **extra,
        )[0, : len(blocks)].clone()
        if not keeps:
            return hidden, None
        spans = [(a, a + n) for a, n in zip(starts, lengths, strict=False)]
        return hidden, Kept.joined(copied(extra["keeper"].stores, spans, lengths))


@pytest.mark.parametrize("loop", LOOPS)
def test_a_fused_forward_that_keeps_its_states_gives_the_same_bits(loop):
    states, blocks, owners = once.tokens()
    backbone = backbone_of(loop)

    alone, _ = forward(backbone, loop, states, blocks, owners)
    kept_too, kept = forward(backbone, loop, states, blocks, owners, keeps=True)
    assert torch.equal(kept_too, alone)

    # The same blocks behind what that forward left, in one level of their own.
    device = backbone.embed_tokens.weight.device
    level = Level(
        kept,
        [len(block) for block in blocks],
        owners,
        [False] * len(blocks),
        [len(states[o]) + len(b) for o, b in zip(owners, blocks, strict=True)],
        device,
    )
    ids = torch.tensor([t for block in blocks for t in block], device=device)
    place = torch.cat(
        [
            len(states[o]) + torch.arange(len(b))
            for o, b in zip(owners, blocks, strict=True)
        ]
    ).to(device)
    with torch.inference_mode():
        behind, _ = backbone.forward_level(
            backbone.embed(ids[None]),
            place[None].expand(3, -1),
            level,
            kept,
            level.last,
        )
    gap = once.probabilities(behind.float()) - once.probabilities(alone.float())
    assert gap.abs().max() < once.BF16_TOLERANCE
