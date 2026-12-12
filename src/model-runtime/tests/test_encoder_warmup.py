"""Bounds and failure handling of the post-reference startup replay."""

from concurrent.futures import Future
from types import SimpleNamespace

import pytest
from vllm_srun.plugins.base import SurfacePlan
from vllm_srun.runtime import ServedModel
from vllm_srun.supervision.readiness import Health


def replay(sizes, *, outcome="answered", submit_error=None):
    planned, calls = [], []

    def plan(surface, request):
        size = request.body["tokens"]
        planned.append(size)
        return SurfacePlan(surface, [size] if size else [], size)

    def submit(items, deadlines, **kwargs):
        assert deadlines == [None] and kwargs == {"alone": True}
        calls.append(items[0][0])
        future = Future()
        if submit_error:
            future.set_exception(submit_error)
        else:
            future.set_result(items[0])
        return [future]

    served = SimpleNamespace(
        label="fixture",
        health=Health(),
        submit_items_group=submit,
        model=SimpleNamespace(
            plan_surface=plan,
            finish_surface=lambda plan, results: results,
            outcomes=lambda surface, answer: [("choice", outcome)],
        ),
    )
    goldens = [
        {"surface": "decisions", "body": {"tokens": size}, "expected": {}}
        for size in sizes
    ]
    ServedModel._warm_encoder(served, goldens)
    assert served.health.state == "warming"  # Only the outer loader grants readiness.
    return planned, calls


def test_warmup_caps_requests_and_skips_empty_or_oversized_inputs():
    planned, calls = replay([0, 4097] + [100] * 12)
    assert len(calls) == 8 and planned == [0, 4097] + [100] * 8


def test_warmup_caps_total_tokens_without_truncating_inputs():
    _, calls = replay([4096] * 5 + [1])
    assert calls == [4096] * 4


def test_no_golden_inputs_does_not_invent_shapes():
    assert replay([]) == ([], [])


def test_warmup_does_not_hide_forward_or_per_item_errors():
    with pytest.raises(RuntimeError, match="compiler failed"):
        replay([100], submit_error=RuntimeError("compiler failed"))
    with pytest.raises(RuntimeError, match="encoder warmup failed"):
        replay([100], outcome="unsupported")
