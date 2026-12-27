"""The in-process plan has no family-specific scheduling requirements."""

from __future__ import annotations

import pytest
from vllm_srun.execution.local import LocalExecutor
from vllm_srun.execution.planned import PlannedExecutor
from vllm_srun.execution.steps import Step, execute_steps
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
            return [(2, vector), (0, vector)]
        return [(1, [payload])]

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
        execute_steps(2, plan(), lambda _: rows)
    assert closed == [True]


@pytest.mark.parametrize("bad", [(-1,), (2,), (0, 0), (1,)])
def test_invalid_slots_rejected_before_running_step(bad):
    def plan():
        yield Step("first", (1,))
        yield Step("bad", bad)

    def run(label):
        assert label == "first"
        return [(1, None)]

    with pytest.raises(ValueError, match="repeated output slot"):
        execute_steps(2, plan(), run)


def test_completion_is_distinct_from_a_none_value():
    def plan():
        yield Step(None, (0,))

    assert execute_steps(1, plan(), lambda _: [(0, None)]) == [None]
    with pytest.raises(ValueError, match="every input"):
        execute_steps(2, plan(), lambda _: [(0, None)])


def test_runner_failure_closes_plan_without_publishing_partial_results():
    def plan():
        yield Step(0, (0,))
        yield Step(1, (1,))

    def run(index):
        if index:
            raise RuntimeError("read failed")
        return [(0, 5)]

    with pytest.raises(RuntimeError, match="read failed"):
        execute_steps(2, plan(), run)


def test_runner_buffer_is_read_once():
    class Buffer(list):
        def __iter__(self):
            yield from super().__iter__()
            self.clear()

    def plan():
        previous = yield Step("first", (0, 1))
        assert previous == ("alpha", "beta")

    rows = Buffer([(0, "alpha"), (1, "beta")])
    assert execute_steps(2, plan(), lambda _: rows) == ["alpha", "beta"]
