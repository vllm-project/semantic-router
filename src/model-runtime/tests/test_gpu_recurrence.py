"""GPU: recurrent depth on random backbones at d3-edge's dimensions (ROCm gfx942, gfx1201, gfx1151).

A looped forward must hold the runtime's bar for its fast path: the fused layers write the eager layers' bits,
in the question passes too; a static layout answers as the branches do and replays from a graph; and a question
answers as its row does within BF16 rounding.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from vllm_srun.engines.native import fast  # noqa: E402
from vllm_srun.engines.native.models.branch import PREFIX_BIDIR  # noqa: E402
from vllm_srun.recurrence import SCOPES, Recurrence  # noqa: E402

from . import test_gpu_state_once as once  # noqa: E402

pytestmark = pytest.mark.gpu


def looped(scope: str, *, fused: bool, steps=(0.5, 0.5)):
    accelerator, device = once._device()
    backbone = once.build(PREFIX_BIDIR, accelerator, device, fused=fused, variants=True)
    backbone.recurrence = Recurrence.read(
        {"blocks": [[1, 4], [5, 8]], "steps": list(steps), "scope": scope},
        len(backbone.layers),
    )
    return backbone


def options(scope: str) -> dict:
    """How the engine lays out a looped model's requests (``NativeEngineModel._branch_static``)."""
    return {"merged": scope == "all", "questions": scope == "questions"}


@pytest.mark.parametrize("scope", SCOPES)
def test_fused_loops_reproduce_the_eager_loops(scope):
    request = once.tokens()
    eager = once.run_branched(looped(scope, fused=False), *request)
    assert torch.equal(eager, once.run_branched(looped(scope, fused=True), *request))


@pytest.mark.parametrize("scope", SCOPES)
def test_looped_branches_match_rows_on_the_gpu(scope):
    request = once.tokens()
    backbone = looped(scope, fused=True)
    branched = once.probabilities(once.run_branched(backbone, *request))
    rows = once.probabilities(once.run_rows(backbone, *request))
    assert (branched - rows).abs().max() < once.BF16_TOLERANCE


@pytest.mark.parametrize("exact", [False, True], ids=["bucket", "exact"])
@pytest.mark.parametrize("scope", SCOPES)
def test_static_loops_answer_as_the_branches(scope, exact):
    request = once.tokens()
    backbone = looped(scope, fused=True)
    static = once.static_hidden(backbone, *request, exact=exact, **options(scope))
    gap = once.probabilities(static) - once.probabilities(
        once.run_branched(backbone, *request)
    )
    assert gap.abs().max() < once.BF16_TOLERANCE


@pytest.mark.parametrize("scope", SCOPES)
def test_a_captured_loop_replays_its_eager_bits(scope):
    states, blocks, owners = once.tokens()
    request = states[:2], blocks[:5], owners[:5]
    backbone = looped(scope, fused=True)
    graphs = fast.Graphs(backbone, None, max_tokens=4096, first_capture_tokens=4096)
    shape, inputs, forward = once.run_static(backbone, *request, **options(scope))
    with torch.inference_mode():
        eager = forward(*inputs).clone()
        replays = [
            graphs.run(("branch", shape), inputs, forward, shape.rows).clone()
            for _ in range(3)
        ]
    assert graphs.receipt()["captures"] == 1
    assert all(torch.equal(out, eager) for out in replays)
