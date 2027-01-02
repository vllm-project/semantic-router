"""The scheduler submits physical batches and still owns the jobs and their results."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from vllm_srun.config import EngineArgs
from vllm_srun.execution.local import LocalExecutor
from vllm_srun.plugins.base import Batch
from vllm_srun.scheduler import yielding
from vllm_srun.scheduler.batching import Batcher
from vllm_srun.scheduler.scheduler import Scheduler, SchedulerLimits


def model():
    # Like a third-party plugin, this knows nothing about executors or device hooks.
    return SimpleNamespace(
        device_thread=False,
        forward_token_budget=lambda: None,
        exact_batches=lambda items: [[1, 0]],
    )


def rows():
    return [SimpleNamespace(ids=[1]), SimpleNamespace(ids=[2, 3])]


@pytest.mark.parametrize(
    ("exact", "prefix", "expected"),
    [
        (True, 0, "exact"),
        (False, 0, "merged"),
        (True, 1, "shared"),
        (False, 1, "shared"),
    ],
)
def test_local_dispatch_preserves_mode_thread_and_row_order(exact, prefix, expected):
    loaded = model()
    batcher = Batcher(EngineArgs())

    def plan(jobs, budget):
        return [Batch([(jobs[0], [1, 0])], shared_prefix=prefix, exact=exact)]

    batcher.plan = plan
    items = rows()
    calls = []
    with ThreadPoolExecutor(max_workers=1) as device:
        device_thread = device.submit(threading.get_ident).result(timeout=5)

        def execute(work):
            calls.append("device")
            return device.submit(work).result(timeout=5)

        scheduler = Scheduler(loaded, batcher, execute=execute)

        # Plugins and parity tools can replace a method after construction.
        def record(mode, values, shared=0):
            assert threading.get_ident() == device_thread
            assert isinstance(values, list)
            assert values[0] is items[1] and values[1] is items[0]
            calls.append((mode, shared))
            return [row.ids[0] for row in values]

        loaded.run = lambda values: record("exact", values)
        loaded.run_approximate = lambda values: record("merged", values)
        loaded.run_shared = lambda values, size: record("shared", values, size)
        scheduler.start()
        try:
            result = scheduler.submit(items, deadline=None).result(timeout=5)
            assert result == [1, 2]
            assert calls == ["device", (expected, prefix)]
        finally:
            assert scheduler.stop()


def test_run_now_yields_without_reentering_the_device_callback():
    loaded = model()
    short, long = rows()
    caller = threading.get_ident()
    calls = []

    def execute(work):
        calls.append("execute")
        return work()

    def run(items):
        assert threading.get_ident() == caller
        if items[0] is long:
            assert yielding.active()
            nested = scheduler.submit([short], deadline=None)
            yielding.between_layers()
            assert nested.result(timeout=0) == [1]
            assert yielding.active()
        else:
            assert not yielding.active()
        calls.append(items[0].ids[0])
        return [items[0].ids[0]]

    loaded.run = loaded.run_approximate = run
    scheduler = Scheduler(
        loaded,
        Batcher(EngineArgs(max_num_seqs=1)),
        SchedulerLimits(batch_window_ms=0, layer_yield_tokens=1),
        execute=execute,
    )
    # Give the shorter job an earlier expected finish without a timing race.
    scheduler._token_cost["text"] = 10.0
    scheduler.start()
    try:
        (outer,) = scheduler.run_now([[long]], deadlines=[None])
        assert outer.result(timeout=0) == [2]
        assert calls == ["execute", 1, 2]
        assert not yielding.active()
        assert scheduler.forward is None
    finally:
        assert scheduler.stop()


def test_injected_executor_sees_each_lane_and_the_released_reference_split():
    seen = []

    class RecordingExecutor:
        def run(self, batch, control):
            seen.append(
                (
                    batch.lane,
                    batch.reference,
                    batch.exact,
                    batch.shared_prefix,
                    [item.ids[0] for item in batch.items],
                    control.nested,
                )
            )
            return [item.ids[0] for item in batch.items]

    def plan(jobs, budget):
        parts = [
            Batch([(jobs[0], [1])], exact=False, lane="media"),
            Batch([(jobs[0], [0])], shared_prefix=1),
        ]
        return [Batch([(jobs[0], [0, 1])], sub=tuple(parts))]

    batcher = Batcher(EngineArgs())
    batcher.plan = plan
    scheduler = Scheduler(model(), batcher, executor=RecordingExecutor())
    scheduler.start()
    try:
        result = scheduler.submit_group([rows()], deadlines=[None], alone=True)
        assert result[0].result(timeout=5) == [1, 2]
        golden = scheduler.submit(rows(), deadline=None, reference=True)
        assert golden.result(timeout=5) == [1, 2]
        assert seen == [
            ("text", False, True, 1, [1], False),
            ("media", False, False, 0, [2], False),
            ("text", True, True, 0, [2, 1], False),
        ]
    finally:
        assert scheduler.stop()


def test_executor_failure_or_wrong_row_count_fails_only_the_current_batch():
    class Executor:
        def run(self, batch, control):
            outcome = next(outcomes)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    outcomes = iter([ValueError("bad row"), [1], [2, 1]])
    scheduler = Scheduler(model(), Batcher(EngineArgs()), executor=Executor())
    scheduler.start()
    try:
        with pytest.raises(ValueError, match="bad row"):
            scheduler.submit(rows(), deadline=None, reference=True).result(timeout=5)
        with pytest.raises(RuntimeError, match="model result count mismatch"):
            scheduler.submit(rows(), deadline=None, reference=True).result(timeout=5)
        assert scheduler.failure is None
        valid = scheduler.submit(rows(), deadline=None, reference=True)
        assert valid.result(timeout=5) == [1, 2]
    finally:
        assert scheduler.stop()


def test_local_executor_rejects_a_different_model_before_installing_hooks():
    loaded = model()
    loaded.engine_model = SimpleNamespace(
        stop_points=lambda: pytest.fail("installed hooks before checking the model")
    )
    other = LocalExecutor(model(), lambda work: work())
    with pytest.raises(ValueError, match="same model instance"):
        Scheduler(loaded, Batcher(EngineArgs()), executor=other)


def test_scheduler_cannot_rebind_the_model_behind_the_local_executor():
    loaded = model()
    scheduler = Scheduler(loaded, Batcher(EngineArgs()))
    with pytest.raises(AttributeError):
        scheduler.model = model()
    assert scheduler.model is loaded


def test_device_callback_and_executor_are_mutually_exclusive():
    with pytest.raises(ValueError, match="either execute or executor"):
        Scheduler(
            model(),
            Batcher(EngineArgs()),
            execute=lambda work: work(),
            executor=object(),
        )


@pytest.mark.parametrize("dispatch", ["submit_group", "run_now"])
@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("shrink_both", "expected 2, got 1"),
        ("shrink_input", "executor changed the input row count"),
        ("mapping", "ordered list"),
        ("reorder", "replaced or reordered"),
        ("replace", "replaced or reordered"),
    ],
)
def test_invalid_batch_cannot_publish_partial_results_or_kill_worker(
    dispatch, fault, message
):
    class Executor:
        def run(self, batch, control):
            values = [row.ids[0] for row in batch.items]
            if len(batch.items) == 2:
                if fault == "mapping":
                    return {0: "first", 5: "bad"}
                if fault == "reorder":
                    batch.items.reverse()
                elif fault == "replace":
                    batch.items[0] = rows()[0]  # Equal, but a different row.
                else:
                    batch.items.pop()
                    if fault == "shrink_both":
                        values.pop()
            return values

    batcher = Batcher(EngineArgs())
    batcher.plan = lambda jobs, budget: [Batch([(job, [0]) for job in jobs])]
    scheduler = Scheduler(model(), batcher, executor=Executor())
    first, second = rows()
    scheduler.start()
    try:
        submit = getattr(scheduler, dispatch)
        futures = submit([[first], [second]], deadlines=[None, None])
        assert len(futures) == 2
        for future in futures:
            with pytest.raises(RuntimeError, match=message):
                future.result(timeout=5)
        assert scheduler.failure is None
        assert scheduler.submit([second], deadline=None).result(timeout=5) == [2]
    finally:
        assert scheduler.stop()


@pytest.mark.parametrize("explicit", [False, True])
def test_direct_and_scheduled_work_share_the_rebindable_device_callback(explicit):
    loaded = model()
    calls = []
    with ThreadPoolExecutor(max_workers=1) as device:
        thread = device.submit(threading.get_ident).result(timeout=5)

        def original(work):
            calls.append("original")
            return device.submit(work).result(timeout=5)

        def replacement(work):
            calls.append("replacement")
            return device.submit(work).result(timeout=5)

        def run(items):
            assert threading.get_ident() == thread
            return [row.ids[0] for row in items]

        loaded.run = run
        batcher = Batcher(EngineArgs())
        if explicit:
            local = LocalExecutor(loaded, original)
            scheduler = Scheduler(loaded, batcher, executor=local)
        else:
            scheduler = Scheduler(loaded, batcher, execute=original)
        scheduler.start()
        try:
            assert scheduler.execute(threading.get_ident) == thread
            scheduler.execute = replacement
            assert scheduler.execute(threading.get_ident) == thread
            future = scheduler.submit(rows(), deadline=None, reference=True)
            assert future.result(timeout=5) == [1, 2]
            assert calls == ["original", "replacement", "replacement"]
        finally:
            assert scheduler.stop()


def test_custom_executor_cannot_silently_run_direct_device_work_on_the_caller():
    executor = SimpleNamespace(run=lambda batch, control: [])
    scheduler = Scheduler(model(), Batcher(EngineArgs()), executor=executor)
    with pytest.raises(RuntimeError, match="LocalExecutor"):
        scheduler.execute(lambda: pytest.fail("ran on the caller"))
    with pytest.raises(RuntimeError, match="LocalExecutor"):
        scheduler.execute = lambda work: work()
