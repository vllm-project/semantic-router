"""The in-process plan has no family-specific scheduling requirements."""

from __future__ import annotations

import pytest
from vllm_srun.execution.local import LocalExecutor
from vllm_srun.execution.planned import PlannedExecutor
from vllm_srun.execution.steps import Step, StepResult, execute_steps
from vllm_srun.plugins.execution import BatchInput


@pytest.mark.parametrize("nested", [False, True])
def test_plan_uses_device_context_and_restores_slots_once(nested):
    events = []

    class Control:
        def wrap(self, work):
            def wrapped():
                events.append("enter")
                try:
                    return work()
                finally:
                    events.append("leave")

            return wrapped

    control = Control()
    control.nested = nested

    def dispatch(work):
        events.append("dispatch")
        return work()

    def plan(batch):
        assert events[-1] == "enter"
        assert batch.shared_prefix == 1 and batch.reference and batch.exact
        assert batch.lane == "text"
        result = yield Step(batch.items[2], (2, 0))
        assert result[0] is result[1]
        yield Step(sum(result[0]), (1,))

    def run(payload):
        events.append(payload)
        if payload == "common":
            vector = [1, 2]
            return StepResult([(2, vector), (0, vector)], (vector, vector))
        return StepResult([(1, [payload])], None)

    items = ["common", "other", "common"]
    batch = BatchInput(items, True, 1, "text", True)
    executor = PlannedExecutor(LocalExecutor(object(), dispatch), plan, run)
    assert executor.run(batch, control) == [[1, 2], [3], [1, 2]]
    assert events == ([] if nested else ["dispatch"]) + ["enter", "common", 3, "leave"]
    assert items == ["common", "other", "common"]


@pytest.mark.parametrize(
    "slots, rows",
    [
        ((0, 1), [(1, 2), (0, 3)]),
        ((0, 1), [(0, 2), (0, 3)]),
        ((0, 1), [(0, 2)]),
        ((0,), [(0, 2), (1, 3)]),
        ((0,), [(False, 2)]),
        ((0,), [(0.0, 2)]),
    ],
)
def test_bad_result_cannot_advance_plan(slots, rows):
    closed = []

    def plan():
        try:
            yield Step("first", slots)
            pytest.fail("invalid results were passed to the next step")
        finally:
            closed.append(True)

    with pytest.raises(ValueError, match="runner output slots"):
        execute_steps(2, plan(), lambda _: StepResult(rows, None))
    assert closed == [True]


@pytest.mark.parametrize("bad", [(-1,), (2,), (0, 0), (1,), (False,), (0.5,)])
def test_invalid_slots_rejected_before_running_step(bad):
    def plan():
        yield Step("first", (1,))
        yield Step("bad", bad)

    def run(label):
        assert label == "first"
        return StepResult([(1, None)], None)

    with pytest.raises(ValueError, match="repeated output slot"):
        execute_steps(2, plan(), run)


def test_completion_is_distinct_from_a_none_value():
    def plan():
        yield Step(None, (0,))

    assert execute_steps(1, plan(), lambda _: StepResult([(0, None)], None)) == [None]
    with pytest.raises(ValueError, match="every input"):
        execute_steps(2, plan(), lambda _: StepResult([(0, None)], None))


def test_runner_failure_closes_plan_without_publishing_partial_results():
    def plan():
        yield Step(0, (0,))
        yield Step(1, (1,))

    def run(index):
        if index:
            raise RuntimeError("read failed")
        return StepResult([(0, 5)], None)

    with pytest.raises(RuntimeError, match="read failed"):
        execute_steps(2, plan(), run)


def test_runner_buffer_is_read_once():
    class Buffer(list):
        def __iter__(self):
            yield from super().__iter__()
            self.clear()

    def plan():
        yield Step("first", (0, 1))

    rows = Buffer([(0, "alpha"), (1, "beta")])
    assert execute_steps(2, plan(), lambda _: StepResult(rows, None)) == [
        "alpha",
        "beta",
    ]


def test_feedback_without_completing_an_item():
    def plan():
        selected = yield Step("route", ())
        yield Step(selected, (0,))

    def run(payload):
        if payload == "route":
            return StepResult((), "vector")
        assert payload == "vector"
        return StepResult([(0, [1, 2])], None)

    assert execute_steps(1, plan(), run) == [[1, 2]]


@pytest.mark.parametrize(
    "failure", [RuntimeError("device fault"), BaseException("stop")]
)
def test_cleanup_cannot_mask_runner_failure(failure):
    def plan():
        try:
            yield Step("first", (0,))
        finally:
            raise ValueError("cleanup")

    def run(payload):
        raise failure

    with pytest.raises(type(failure)) as caught:
        execute_steps(1, plan(), run)
    assert caught.value is failure
    assert isinstance(failure.__cause__, ValueError)
