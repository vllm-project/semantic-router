"""Service-owned execution keeps startup work on the original device callback."""

from types import SimpleNamespace

import pytest
from vllm_srun.execution.local import ManagedLocalExecutor
from vllm_srun.heads.task import answers_alike
from vllm_srun.scheduler import calibration


def no_batch_dispatch(work):
    pytest.fail("startup work entered the batch callback")


@pytest.mark.parametrize("single", [True, False])
@pytest.mark.parametrize("extra", [True, False])
def test_invariance_probe_rejects_missing_and_extra_rows(single, extra):
    def forward(items):
        if (len(items) == 1) == single:
            # The batch is passed in reverse order. Keep the compared prefix
            # identical, so a truncated comparison would miss the extra row.
            return [items[-1], *items] if extra else items[1:]
        return items

    assert not answers_alike([1, 2], forward, forward)


def test_invariance_probe_dispatches_once_and_updates_the_live_policy():
    calls = []

    def dispatch(work):
        calls.append("device")
        return work()

    def forward(items):
        calls.append(items)
        return items

    model = SimpleNamespace(run=forward, run_approximate=forward)
    executor = ManagedLocalExecutor(
        model,
        dispatch=dispatch,
        batch_dispatch=no_batch_dispatch,
        compare=answers_alike,
    )
    assert not executor.probe_invariance([])
    assert not model.batch_invariant and not calls
    assert executor.probe_invariance([1, 2])
    assert model.batch_invariant
    assert calls == ["device", [1], [2], [2, 1]]


def test_report_needs_no_optional_engine_capabilities_and_memory_is_live():
    engine = SimpleNamespace(supports_shared_context=True)
    executor = ManagedLocalExecutor(
        SimpleNamespace(engine_model=engine),
        dispatch=lambda work: work(),
        batch_dispatch=None,
        compare=answers_alike,
    )
    report = executor.start(
        engine="test",
        accelerator="cpu",
        device_label="cpu",
        accelerator_validated=True,
        precision="float32",
    )
    assert report.supports_shared_context
    engine.spec, engine.replays_graphs = None, True
    assert executor.shared_context_inputs() == ({}, True)
    engine.memory_bytes = iter([10, 12]).__next__
    assert executor.memory_bytes() == 10
    assert executor.memory_bytes() == 12


def test_close_failure_propagates_without_retrying_the_same_model():
    calls = []

    def close():
        calls.append("close")
        raise RuntimeError("plugin failed to close")

    executor = ManagedLocalExecutor(
        SimpleNamespace(close=close),
        dispatch=lambda work: work(),
        batch_dispatch=None,
        compare=answers_alike,
    )
    with pytest.raises(RuntimeError, match="plugin failed to close"):
        executor.close(deadline=0)
    executor.close(deadline=0)
    assert calls == ["close"]


def test_calibration_keeps_the_legacy_timing_and_memory_probe_order():
    def measure(bound):
        calls = []
        now = 0.0

        def dispatch(work):
            calls.append("device")
            return work()

        def forward(items):
            nonlocal now
            calls.append(sum(items))
            now += sum(items) / 100_000
            return items

        def memory():
            calls.append("memory")
            samples = iter([None, 128])
            return 1024, samples.__next__

        policy = SimpleNamespace(calibration_items=lambda n, size: [size] * n)
        if bound:
            executor = ManagedLocalExecutor(
                SimpleNamespace(run_approximate=forward),
                dispatch=dispatch,
                batch_dispatch=no_batch_dispatch,
                compare=answers_alike,
            )
            chosen = calibration.calibrate_bound(
                policy, executor.run_calibration, 2048, memory, lambda: now
            )
        else:
            policy.run_approximate = forward
            chosen = calibration.calibrate(policy, dispatch, 2048, memory, lambda: now)
        return chosen, calls

    chosen, calls = measure(True)
    assert (chosen, calls) == measure(False)
    assert [sample.peak_bytes for sample in chosen.forwards] == [128, 128]
    assert calls[:7] == ["device", 1024, "memory", "device", 1024, "device", 1024]
