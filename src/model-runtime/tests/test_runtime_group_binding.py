"""Exercise a weightless binding through the actual service and scheduler."""

import asyncio
from types import SimpleNamespace

import pytest
from vllm_srun.config import ModelConfig, ServeConfig
from vllm_srun.plugins.base import ModelInfo, SurfacePlan
from vllm_srun.plugins.binding import ExecutionReport, GroupBinding
from vllm_srun.runtime import Runtime
from vllm_srun.timing import ServerTiming

from .test_execution_binding import Policy

PAIR = {"input": [1, 2]}


class PairFrontend:
    info = ModelInfo(
        id="pair",
        family="fixture",
        repo=None,
        revision=None,
        model_sha256="",
        manifest_sha256="",
        surfaces=("classify",),
        question_types=(),
        limits={},
        licence=None,
        parameters=0,
        dtype="int64",
    )
    plans_run_forwards = False
    reads_assets = False
    request_options = frozenset()

    def plan_surface(self, surface, request):
        items = [
            SimpleNamespace(ids=[i], lane="text", cache_key=str(i))
            for i in request.body["input"]
        ]
        return SurfacePlan(surface, items, len(items))

    def plan_cached_surface(self, surface, request, lookup):
        return self.plan_surface(surface, request)

    def finish_surface(self, plan, results):
        return {"results": results}

    def outcomes(self, surface, body):
        return ()


class PairPolicy(Policy):
    device_thread = True
    batch_invariant = True

    def exact_batches(self, items):
        return [list(range(len(items)))]


def verify_pair(reference):
    assert reference("classify", PAIR)["results"] == [11, 22]


def pair_binding(executor, verify=verify_pair):
    return GroupBinding(
        PairFrontend(),
        PairPolicy(),
        executor,
        ExecutionReport("fixture", "cpu", "group", False, "int64", False),
        verify,
    )


def group_runtime(factory, *, verify=verify_pair):
    config = ModelConfig(model="no-local-package", name="pair")
    return Runtime(
        ServeConfig(models=(config,), offline=True, exit_on_device_error=False),
        group_bindings={"pair": lambda: pair_binding(factory(), verify)},
    )


def call_pair(runtime):
    status, response = asyncio.run(runtime.call("classify", PAIR, size=1))
    return status, response.get("results")


class Replica:
    capacity = 32
    closed = False
    failure = None

    def __init__(self):
        self.events = []

    def set_failure_handler(self, handler):
        self.notify = handler

    def start(self, **kwargs):
        self.events.append("start")
        return ExecutionReport(supports_shared_context=False, **kwargs)

    def run(self, batch, control):
        self.events.append("reference" if batch.reference else "run")
        return control.wrap(lambda: [item.ids[0] * 11 for item in batch.items])()

    def approximate_kernels(self):
        return False

    def begin_traffic(self):
        self.events.append("traffic")

    def memory_bytes(self):
        return 0

    def check_alive(self):
        if self.failure:
            raise self.failure
        assert not self.closed

    def publish_cache(self, write):
        if not self.failure and not self.closed:
            write()

    def close(self, deadline):
        assert not self.closed
        self.closed = True
        self.events.append("close")


def test_weightless_binding_verifies_before_traffic_and_reloads_after_cleanup():
    first, second = Replica(), Replica()
    runtime = group_runtime(iter([first, second]).__next__)
    served = runtime.lookup(None)
    try:
        runtime.load()
        assert served.model is served.placement is served.package is None
        assert served.card([])["engine_args"]["max_num_batched_tokens"] == 32
        assert first.events == ["start", "reference", "traffic"]
        assert call_pair(runtime) == call_pair(runtime) == (200, [11, 22])
        assert first.events.count("run") == 1
        stale = runtime.prepare("classify", PAIR)
        assert served.stop() is None
        assert first.closed and not served.health.ready
        runtime.load()
        first.notify(RuntimeError("late notification"))
        outcomes = [None]
        asyncio.run(runtime._run_group([(0, stale)], outcomes, ServerTiming()))
        assert outcomes[0][0] == 503
        assert call_pair(runtime) == (200, [11, 22])
        assert second.events.count("run") == 1
    finally:
        assert not runtime.stop()
    assert second.closed


def test_result_returned_before_failure_cannot_fill_a_later_cache():
    first, second = Replica(), Replica()
    runtime = group_runtime(iter([first, second]).__next__)
    served = runtime.lookup(None)
    put = first.publish_cache

    def delayed(write):
        if not first.closed:
            first.failure = RuntimeError("worker lost")
            first.notify(first.failure)
            assert served.stop() is None
            runtime.load()
        put(write)

    first.publish_cache = delayed
    try:
        runtime.load()
        original = served.cache
        assert call_pair(runtime) == (200, [11, 22])
        assert served.cache is not original
        for key in ("1", "2"):
            assert not original.get(key)[0] and not served.cache.get(key)[0]
        assert call_pair(runtime) == (200, [11, 22])
        assert second.events.count("run") == 1
    finally:
        assert not runtime.stop()


def test_explicit_recovery_does_not_restart_healthy_sibling():
    first, second, sibling = Replica(), Replica(), Replica()
    generations = iter([first, second])
    models = tuple(ModelConfig(model=name, name=name) for name in ("pair", "other"))
    runtime = Runtime(
        ServeConfig(models=models, offline=True, exit_on_device_error=False),
        group_bindings={
            "pair": lambda: pair_binding(next(generations)),
            "other": lambda: pair_binding(sibling),
        },
    )
    try:
        runtime.load()
        with pytest.raises(RuntimeError, match="has not failed"):
            runtime._recover_group("other")
        served = runtime.lookup("pair")
        first.failure = RuntimeError("lost worker")
        first.notify(first.failure)
        assert served.scheduler.stop(5)
        assert not served.health.ready
        runtime._recover_group("pair")
        assert first.closed and served.health.ready
        assert served.binding.executor is second
        assert sibling.events == second.events == ["start", "reference", "traffic"]
        for name in ("pair", "other"):
            status, body = asyncio.run(runtime.call("classify", dict(PAIR, model=name)))
            assert status == 200 and body["results"] == [11, 22]
    finally:
        assert not runtime.stop()


def test_failed_verification_retains_owner_until_close_is_confirmed(monkeypatch):
    owner = Replica()
    runtime = group_runtime(lambda: owner, verify=lambda reference: None)
    served = runtime.lookup(None)

    def timeout(deadline):
        raise TimeoutError("still reaping")

    with monkeypatch.context() as patch:
        patch.setattr(owner, "close", timeout)
        with pytest.raises(RuntimeError, match="still reaping"):
            runtime.load()
        assert not served.health.ready and "traffic" not in owner.events
        assert served.binding.executor is owner
        with pytest.raises(RuntimeError, match="already owns"):
            runtime.load()
    assert not runtime.stop()
    assert owner.closed and served.binding is None


def test_failed_recovery_can_retry_and_reports_the_same_error_in_a_new_generation():
    first, last = Replica(), Replica()
    error = RuntimeError("worker lost")

    attempts = iter([first, None, last])

    def build():
        owner = next(attempts)
        if owner is None:
            raise RuntimeError("cannot construct workers")
        return owner

    runtime = group_runtime(build)
    served = runtime.lookup(None)
    try:
        runtime.load()
        first.notify(error)
        assert served.scheduler.stop(5)
        with pytest.raises(RuntimeError, match="cannot construct workers"):
            runtime._recover_group("pair")
        assert first.closed and served.health.state == "failed"
        assert "cannot construct workers" in served.health.reason
        assert call_pair(runtime)[0] == 503
        runtime._recover_group("pair")
        assert call_pair(runtime) == (200, [11, 22])
        last.notify(error)
        assert served.scheduler.stop(5)
        assert served.health.state == "degraded"
    finally:
        assert not runtime.stop()


def test_watchdog_cannot_degrade_a_replacement_from_a_retired_sample():
    first, second = Replica(), Replica()
    runtime = group_runtime(iter([first, second]).__next__)
    served = runtime.lookup(None)

    def replace_while_sampling():
        first.notify(RuntimeError("lost worker"))
        assert served.scheduler.stop(5)
        runtime._recover_group("pair")
        return "old forward"

    try:
        runtime.load()
        served.scheduler._forward = SimpleNamespace(
            started=0, describe=replace_while_sampling
        )
        served.watch(1, 3)
        assert first.closed and served.binding.executor is second
        assert served.health.ready and served.stalled is None
        assert call_pair(runtime) == (200, [11, 22])
    finally:
        assert not runtime.stop()


def test_a_returned_stall_is_not_a_worker_failure_while_waiting_for_watchdog():
    owner = Replica()
    runtime = group_runtime(lambda: owner)
    served = runtime.lookup(None)
    try:
        runtime.load()
        served.scheduler._forward = SimpleNamespace(started=0, describe=lambda: "slow")
        served.watch(1, 3)
        served.scheduler._forward = None
        assert served.health.state == "degraded" and served.stalled is None
        with pytest.raises(RuntimeError, match="has not failed"):
            runtime._recover_group("pair")
        served.watch(1, 4)
        assert served.health.ready and not owner.closed
    finally:
        assert not runtime.stop()


@pytest.mark.parametrize("bad", ["planning", "inline"])
def test_unsupported_policy_rejected_before_start(monkeypatch, bad):
    if bad == "planning":
        monkeypatch.setattr(PairFrontend, "plans_run_forwards", True)
    else:
        monkeypatch.setattr(PairPolicy, "device_thread", False)
    owner = Replica()
    runtime = group_runtime(lambda: owner)
    with pytest.raises(ValueError, match="host planning"):
        runtime.load()
    assert owner.events == ["close"]
    assert not runtime.stop()
