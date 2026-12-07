"""GPU: a forward that yields between its layers answers what it answers without yielding.

A long request runs eagerly through the state-once branched forward while, at
every layer boundary, a short request replays its captured graph on the same
backbone (``scheduler.yielding``). In the static layout the long request's rows
must equal its graph replay bit for bit, as the engine runs it with yields off
(``engine._branch_static``), and the branched forward's must equal an
uninterrupted run; the short request's must equal its own eager forward: the
interleaved forwards share no state the other one reads.

A batch with images or readouts takes the branched forward too (``engine.branch``),
with image features in its embeddings, three distinct position axes and rows
read back from its blocks' ends; it pauses and answers the same.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from vllm_srun.accel.cuda import CUDAAccelerator  # noqa: E402
from vllm_srun.accel.rocm import ROCmAccelerator  # noqa: E402
from vllm_srun.engines.native import fast  # noqa: E402
from vllm_srun.engines.native.models.branch import (  # noqa: E402
    PREFIX_BIDIR,
    Branches,
)
from vllm_srun.scheduler import yielding  # noqa: E402

from .test_gpu_state_once import build, run_branched, run_static  # noqa: E402

pytestmark = pytest.mark.gpu


def _device():
    for accelerator in (CUDAAccelerator(), ROCmAccelerator()):
        if accelerator.available():
            return accelerator, accelerator.devices()[0]
    pytest.skip("needs a CUDA or ROCm GPU")


def _requests():
    generator = torch.Generator().manual_seed(5)

    def ids(n):
        return torch.randint(10, 4000, (n,), generator=generator).tolist()

    long = ([ids(2000)], [ids(80), ids(64), ids(90)], [0, 0, 0])
    short = ([ids(37)], [ids(24)], [0])
    return long, short


@pytest.mark.parametrize("fused", [False, True], ids=["eager-layers", "fused-layers"])
@pytest.mark.parametrize("static", [True, False], ids=["static", "branches"])
def test_a_yielding_forward_answers_as_an_uninterrupted_one(static, fused):
    accelerator, device = _device()
    backbone = build(PREFIX_BIDIR, accelerator, device, fused=False, variants=False)
    if fused:
        reason = fast.fused_unavailable(backbone, backbone.kernels)
        if reason is not None:
            pytest.skip(reason)
        fast.install_fused(backbone)
    long, short = _requests()
    graphs = fast.Graphs(backbone, None, max_tokens=4096, first_capture_tokens=4096)
    # Unfused gated-delta layers read their convolution window from gaps in the layout.
    short_shape, short_inputs, short_forward = run_static(
        backbone, *short, gaps=not fused
    )

    def replay_short():
        return graphs.run(
            ("branch", short_shape), short_inputs, short_forward, short_shape.rows
        )[: len(short[1])].clone()

    # The bucket's layout, as the engine lays out a batch within the graphs' token limit.
    long_shape, long_inputs, long_forward = run_static(backbone, *long, gaps=not fused)

    def long_rows():
        if static:
            return long_forward(*long_inputs)[: len(long[1])].float()
        return run_branched(backbone, *long)

    with torch.inference_mode():
        expected_short = short_forward(*short_inputs)[: len(short[1])].clone()
        if static:
            expected_long = graphs.run(
                ("branch", long_shape), long_inputs, long_forward, long_shape.rows
            )[: len(long[1])].float()
        else:
            expected_long = long_rows()
        replay_short()  # captures the short request's graph
        replays = []

        def between(settle):
            if settle is not None:
                settle()
            with yielding.suspended():
                assert not yielding.active()
                replays.append(replay_short())
            return True

        with yielding.yielding(between):
            yielded_long = long_rows()

    layers = len(backbone.layers)
    assert len(replays) == layers - 1
    assert graphs.receipt()["captures"] == (2 if static else 1)
    assert torch.equal(yielded_long, expected_long)
    assert all(torch.equal(rows, expected_short) for rows in replays)


IMAGE_TOKEN = 5


def _media_rows(backbone, states, blocks, owners, features, readouts):
    """``engine.branch``'s non-static forward: image features in the first state, readout rows."""
    device = backbone.embed_tokens.weight.device
    ids = torch.tensor([t for s in (*states, *blocks) for t in s], device=device)
    where = torch.zeros(len(ids), dtype=torch.bool, device=device)
    where[: len(states[0])] = True
    grid = int(len(features) ** 0.5)
    start = states[0].index(IMAGE_TOKEN)
    positions = []
    for state in states:
        place = torch.arange(len(state)).expand(3, -1).clone()
        if state is states[0]:
            # An image's height and width axes run over its grid; its time axis stays put.
            span = slice(start, start + len(features))
            place[0, span] = start
            place[1, span] = start + torch.arange(grid).repeat_interleave(grid)
            place[2, span] = start + torch.arange(grid).repeat(grid)
            place[:, span.stop :] += grid - len(features)
        positions.append(place)
    ends = [int(place[0, -1]) + 1 for place in positions]
    positions += [
        torch.arange(ends[o], ends[o] + len(b)).expand(3, -1)
        for o, b in zip(owners, blocks, strict=True)
    ]
    layout = Branches(
        [len(s) for s in states],
        [len(b) for b in blocks],
        owners,
        backbone.layout,
        device,
    )
    with torch.inference_mode():
        embeds = backbone.embed(ids[None], (features, IMAGE_TOKEN), None, where[None])
        hidden = backbone.forward_branches(
            embeds, torch.cat(positions, dim=1).to(device), layout
        )
        last = torch.as_tensor(layout.last).tolist()
        rows = [
            last[slot] - offset for slot in range(len(blocks)) for offset in readouts
        ]
        return hidden[0, rows].float()


@pytest.mark.parametrize("fused", [False, True], ids=["eager-layers", "fused-layers"])
def test_a_yielding_forward_with_an_image_and_readouts_answers_as_an_uninterrupted_one(
    fused,
):
    accelerator, device = _device()
    backbone = build(PREFIX_BIDIR, accelerator, device, fused=False, variants=False)
    if fused:
        reason = fast.fused_unavailable(backbone, backbone.kernels)
        if reason is not None:
            pytest.skip(reason)
        fast.install_fused(backbone)
    (states, blocks, owners), short = _requests()
    # A 16x16 image in the middle of the long request's state.
    states = [states[0][:500] + [IMAGE_TOKEN] * 256 + states[0][756:]]
    generator = torch.Generator().manual_seed(9)
    hidden = backbone.embed_tokens.weight.shape[1]
    features = 0.02 * torch.randn(256, hidden, generator=generator)
    readouts = [0, 1, 3]

    with torch.inference_mode():
        expected = _media_rows(backbone, states, blocks, owners, features, readouts)
        expected_short = run_branched(backbone, *short)
        shorts = []

        def between(settle):
            if settle is not None:
                settle()
            with yielding.suspended():
                shorts.append(run_branched(backbone, *short))
            return True

        with yielding.yielding(between):
            yielded = _media_rows(backbone, states, blocks, owners, features, readouts)

    assert len(shorts) == len(backbone.layers) - 1
    assert torch.equal(yielded, expected)
    assert all(torch.equal(rows, expected_short) for rows in shorts)
