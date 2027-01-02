"""Managed steps share the loaded model and its existing device callbacks."""

from asyncio import CancelledError
from types import SimpleNamespace

import pytest
from vllm_srun.execution.local import ManagedLocalExecutor
from vllm_srun.execution.planned import LocalSteps
from vllm_srun.execution.steps import Step, StepResult
from vllm_srun.heads.task import answers_alike
from vllm_srun.plugins.execution import BatchInput


def _unexpected(work):
    pytest.fail("unexpected device dispatch")


def _executor(model, steps, dispatch=_unexpected):
    return ManagedLocalExecutor(
        model,
        dispatch=dispatch,
        batch_dispatch=_unexpected,
        compare=answers_alike,
        steps=steps,
    )


def _echo(row):
    return StepResult([row], None)


def _steps(model, events, run_step=_echo):
    def plan(batch):
        events.append(batch)
        for slot, item in enumerate(batch.items):
            yield Step((slot, item), (slot,))

    return LocalSteps(model, plan, run_step)


def test_probe_and_calibration_use_steps_inside_the_full_device_callback():
    events = []
    model = SimpleNamespace()

    def dispatch(work):
        events.append("enter")
        result = work()
        events.append("leave")
        return result

    executor = _executor(model, _steps(model, events), dispatch)
    assert not executor.probe_invariance([])
    assert not model.batch_invariant and not events
    assert executor.probe_invariance([1, 2])
    assert model.batch_invariant
    executor.run_calibration([3, 4])
    assert events == [
        "enter",
        BatchInput([1], True, 0, "text", False),
        BatchInput([2], True, 0, "text", False),
        BatchInput([2, 1], False, 0, "text", False),
        "leave",
        "enter",
        BatchInput([3, 4], False, 0, "text", False),
        "leave",
    ]


@pytest.mark.parametrize("nested", [False, True])
def test_steps_wrap_the_whole_batch_and_use_the_current_callback(nested):
    events = []
    model = SimpleNamespace()

    def dispatch(work):
        events.append("dispatch")
        return work()

    def wrap(work):
        def watched():
            events.append("enter")
            result = work()
            events.append("leave")
            return result

        return watched

    def run_step(row):
        events.append(row)
        return _echo(row)

    executor = _executor(model, _steps(model, events, run_step))
    executor.execute = dispatch
    control = SimpleNamespace(nested=nested, wrap=wrap)
    batch = BatchInput([4, 7], True, 3, "media", True)
    assert executor.run(batch, control) == [4, 7]
    assert events == ([] if nested else ["dispatch"]) + [
        "enter",
        BatchInput([4, 7], True, 3, "media", True),
        (0, 4),
        (1, 7),
        "leave",
    ]


@pytest.mark.parametrize("failure", [CancelledError(), RuntimeError("device fault")])
def test_managed_steps_propagate_cancellation_and_failure(failure):
    model = SimpleNamespace()

    def fail(row):
        raise failure

    executor = _executor(model, _steps(model, [], fail))
    control = SimpleNamespace(nested=True, wrap=lambda work: work)
    with pytest.raises(type(failure)) as caught:
        executor.run(BatchInput([1], False, 0, "text", False), control)
    assert caught.value is failure


def test_steps_must_belong_to_the_same_model_even_when_models_compare_equal():
    steps = _steps(SimpleNamespace(), [])
    with pytest.raises(ValueError, match="same model"):
        _executor(SimpleNamespace(), steps)
