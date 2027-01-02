"""Ownership of a single CPU model across startup, failure, retry and shutdown."""

from __future__ import annotations

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest
from vllm_srun import runtime as rt
from vllm_srun.accel.cpu import CPUAccelerator
from vllm_srun.config import ModelConfig, ServeConfig
from vllm_srun.engines.native.engine import NativeEngine, NativeEngineModel
from vllm_srun.errors import PlacementError, RuntimeServiceError
from vllm_srun.execution.local import ManagedLocalExecutor
from vllm_srun.families.decision2.family import Decision2Family, Decision2Model
from vllm_srun.families.decision2.package import MANIFEST_NAME
from vllm_srun.placement import ACTIVATION_RESERVE, GIB, RESIDENT_HEADROOM
from vllm_srun.scheduler import calibration
from vllm_srun.scheduler.scheduler import Scheduler
from vllm_srun.supervision.readiness import GoldenResult

from .conftest import QUESTIONS, STATE

WAIT = 30


def local_runtime(package, **options):
    model = ModelConfig(model=str(package), device="cpu", engine="native", **options)
    return rt.Runtime(
        ServeConfig(
            models=(model,),
            offline=True,
            media_workers=0,
            forward_timeout_seconds=0,
            load_attempts=2,
            load_retry_seconds=0,
        )
    )


# On CPU NativeEngine.read returns the load method as the device work.
STARTUP = {
    "read": (NativeEngine, "read"),
    "engine": (NativeEngine, "load"),
    "family": (Decision2Family, "load"),
    "executor": (ManagedLocalExecutor, "__init__"),
    "report": (ManagedLocalExecutor, "start"),
    "probe": (ManagedLocalExecutor, "probe_invariance"),
    "scheduler": (Scheduler, "start"),
    "golden": (rt, "golden_check"),
    "calibrate": (calibration, "calibrate_bound"),
    "traffic": (NativeEngineModel, "begin_traffic"),
    "memory": (NativeEngineModel, "memory_bytes"),
}


@pytest.mark.parametrize("fail_at", [*STARTUP, None])
def test_startup_releases_only_acquired_resources(qwen3_package, monkeypatch, fail_at):
    runtime = local_runtime(qwen3_package, batch_invariant=True)
    served = runtime.lookup(None)
    events = []

    # Exercise the optional calibration branch without GPU timings on a CPU.
    monkeypatch.setattr(
        calibration, "device_class", lambda _: calibration.DEVICE_CLASSES[-1]
    )
    monkeypatch.setattr(calibration, "calibrate_bound", lambda *args, **kwargs: None)
    monkeypatch.setattr(rt, "answers_alike", lambda *args: True)

    def watch(stage, owner, method):
        original = getattr(owner, method)

        def invoke(*args, **kwargs):
            events.append(stage)
            if stage == fail_at:
                raise RuntimeError(f"injected failure at {stage}")
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, method, invoke)

    for stage, (owner, method) in STARTUP.items():
        watch(stage, owner, method)
    watch("close_executor", ManagedLocalExecutor, "close")
    watch("close_model", Decision2Model, "close")
    watch("close_engine", NativeEngineModel, "close")
    try:
        if fail_at is None:
            runtime.load()
            assert served.health.ready
            assert served.binding.frontend is served.model
            assert served.binding.policy is served.model
        else:
            with pytest.raises(RuntimeError, match=f"injected failure at {fail_at}"):
                runtime.load()
            assert not served.health.ready
            assert served.binding is served.model is served.scheduler is None
    finally:
        runtime.stop()
        runtime.stop()

    expected = list(STARTUP)
    if fail_at is not None:
        expected = expected[: expected.index(fail_at) + 1]
    # Each next stage starts only after the preceding acquisition returned.
    if "report" in expected:
        expected.append("close_executor")
    if "executor" in expected:
        expected.append("close_model")
    if "family" in expected:
        expected.append("close_engine")
    assert events == expected


def enable_cpu_bf16(monkeypatch):
    # Make the tiny model eligible for automatic BF16 on any CPU. The first
    # check fails before arithmetic, so no native BF16 hardware is needed.
    monkeypatch.setattr("vllm_srun.accel.cpu.native_bf16", lambda: True)
    monkeypatch.setattr(CPUAccelerator, "golden_reference", lambda *_: "cpu:test")
    monkeypatch.setattr(rt.dtypes, "referenced", lambda *_: True)


def test_bf16_fallback_must_fit_the_original_budget(qwen3_package, monkeypatch):
    enable_cpu_bf16(monkeypatch)
    manifest = json.loads((qwen3_package / MANIFEST_NAME).read_text(encoding="utf-8"))
    # Fit exactly the BF16 placement. FP32 can keep stored BF16 linears,
    # but needs more memory for the remaining parameters of this model.
    weights = 2 * manifest["parameters"]["loaded"]
    budget = (ACTIVATION_RESERVE + weights + int(weights * RESIDENT_HEADROOM)) / GIB
    runtime = local_runtime(qwen3_package, memory_budget_gib=budget)
    served = runtime.lookup(None)
    mismatch = GoldenResult(status="failed", detail="injected mismatch")
    check = Mock(return_value=mismatch)
    monkeypatch.setattr(rt, "golden_check", check)
    try:
        with pytest.raises(PlacementError, match="above --memory-budget"):
            runtime.load()
        check.assert_called_once()
        assert "injected mismatch" in served.bf16_refused
        assert not served.health.ready
        assert served.binding is served.model is served.scheduler is None
    finally:
        runtime.stop()


@pytest.mark.parametrize("fallback", [False, True], ids=["retry", "bf16-fallback"])
@pytest.mark.parametrize("busy", [False, True], ids=["idle", "in-flight"])
def test_startup_cannot_replace_a_running_model(
    qwen3_package, monkeypatch, fallback, busy
):
    if fallback:
        enable_cpu_bf16(monkeypatch)
    runtime = local_runtime(qwen3_package)
    served = runtime.lookup(None)
    checking, entered, release = (threading.Event() for _ in range(3))
    golden, read = rt.golden_check, NativeEngine.read
    loads = []

    def read_weights(*args, **kwargs):
        loads.append(served.model)
        # Catch a premature retry before it waits on the occupied CPU thread.
        if len(loads) > 1:
            assert not busy
            close.assert_called_once_with()
        return read(*args, **kwargs)

    def fail_once(*args, **kwargs):
        if checking.is_set():
            return golden(*args, **kwargs)
        checking.set()
        assert entered.wait(WAIT)
        if fallback:
            assert served.golden_dtype == "bfloat16"
            return GoldenResult(status="failed", detail="injected mismatch")
        raise RuntimeError("injected startup failure")

    def blocked(items):
        entered.set()
        assert release.wait(2 * WAIT)
        return [1] * len(items)

    monkeypatch.setattr(NativeEngine, "read", read_weights)
    monkeypatch.setattr(rt, "golden_check", fail_once)
    runtime.start()
    try:
        assert checking.wait(WAIT)
        with pytest.raises(RuntimeServiceError) as denied:
            runtime.prepare("decisions", {})
        assert denied.value.code == "not_ready"
        model, scheduler, binding = served.model, served.scheduler, served.binding
        close = Mock(wraps=model.close)
        monkeypatch.setattr(model, "close", close)
        if busy:
            # Only an internal caller can submit while startup is checking.
            row = model.plan(STATE, QUESTIONS).items[0]
            monkeypatch.setattr(model, "run", blocked)
            stop = served.stop

            def stop_now(timeout=0):
                return stop(timeout if release.is_set() else 0)

            monkeypatch.setattr(served, "stop", stop_now)
            result = served.submit_items([row], None, reference=True)
            assert entered.wait(WAIT)
            assert not runtime.wait(WAIT)
            assert served.health.state == "failed"
            assert "injected" in served.health.reason
            assert "forward" in served.health.reason
            assert loads == [None]
            assert served.binding is binding and served.model is model
            assert served.scheduler is scheduler and scheduler.forward is not None
            close.assert_not_called()
            release.set()
            assert result.result(timeout=WAIT) == [1]
        else:
            entered.set()
            assert runtime.wait(WAIT)
            assert loads == [None, None]
            assert served.model is not model
            assert (served.bf16_refused is not None) == fallback
            close.assert_called_once_with()
    finally:
        entered.set()
        release.set()
        runtime.stop(WAIT)

    assert runtime.stop(0) == []
    close.assert_called_once_with()
    assert served.binding is served.model is None


def test_stop_revokes_readiness_before_loader_releases_model(
    qwen3_package, monkeypatch
):
    runtime = local_runtime(qwen3_package)
    served = runtime.lookup(None)
    loaded, release = threading.Event(), threading.Event()
    load = served.load

    def pause_after_publish():
        load()
        loaded.set()
        assert release.wait(WAIT)

    monkeypatch.setattr(served, "load", pause_after_publish)
    runtime.start()
    try:
        assert loaded.wait(WAIT)
        assert runtime.health.ready
        assert runtime.stop(0) == [f"{served.label}: its load has not finished"]
        assert served.binding is not None
        assert not served.card([])["ready"]
        with pytest.raises(RuntimeServiceError) as exc:
            runtime.prepare("decisions", {"state": STATE, "questions": QUESTIONS})
        assert exc.value.code == "not_ready"
        release.set()
        assert not runtime.wait(WAIT)
        assert served.binding is None
    finally:
        release.set()
        runtime.stop(WAIT)


@pytest.mark.parametrize("entries", [0, 16])
def test_stop_drains_device_planning_before_close(qwen3_package, monkeypatch, entries):
    runtime = local_runtime(qwen3_package)
    runtime.load()
    served = runtime.lookup(None)
    binding = served.binding
    entered, release = threading.Event(), threading.Event()
    body = {"state": STATE, "questions": QUESTIONS}
    close = Mock(wraps=served.model.close)

    def blocked(surface, request):
        # Like Vela3-D3 generating a label definition before submitting any jobs.
        assert not entered.is_set()
        entered.set()
        assert release.wait(WAIT)
        raise ValueError("injected planning failure")

    monkeypatch.setattr(served.cache, "entries", entries)
    monkeypatch.setattr(served.model, "plans_run_forwards", True)
    monkeypatch.setattr(served.model, "plan_surface", blocked)
    monkeypatch.setattr(served.model, "close", close)
    with ThreadPoolExecutor(max_workers=1) as pool:
        planning = pool.submit(runtime.prepare, "decisions", body)
        try:
            assert entered.wait(WAIT)
            # A worker still exiting could mask a premature close on stop(0).
            assert served.scheduler.stop(WAIT)
            assert runtime.stop(0)
            assert served.binding is binding
            close.assert_not_called()
            with pytest.raises(RuntimeServiceError) as denied:
                runtime.prepare("decisions", body)
            assert denied.value.code == "not_ready"
            release.set()
            with pytest.raises(RuntimeServiceError) as failed:
                planning.result(timeout=WAIT)
            assert failed.value.code == "invalid_request"
            assert runtime.stop(0) == []
        finally:
            release.set()
            runtime.stop(WAIT)
    close.assert_called_once_with()


def test_completed_request_can_finish_after_shutdown(qwen3_package, monkeypatch):
    runtime = local_runtime(qwen3_package)
    runtime.load()
    served = runtime.lookup(None)
    info = served.model.info
    entered, release = threading.Event(), threading.Event()
    finish = runtime.finish

    def before_finish(*args):
        entered.set()
        assert release.wait(WAIT)
        return finish(*args)

    monkeypatch.setattr(runtime, "finish", before_finish)
    body = {"state": STATE, "questions": QUESTIONS, "options": {"return_meta": True}}
    with ThreadPoolExecutor(max_workers=1) as pool:
        call = pool.submit(asyncio.run, runtime.call("decisions", body, size=1))
        try:
            assert entered.wait(WAIT)
            assert runtime.stop(WAIT) == []
            assert served.binding is None
            release.set()
            status, response = call.result(timeout=WAIT)
            assert status == 200
            assert response["model"] == info.id
            assert response["meta"]["model_id"] == (info.repo or info.id)
            assert response["meta"]["device"] == "cpu"
            assert response["answers"].keys() == QUESTIONS.keys()
        finally:
            release.set()
            runtime.stop(WAIT)


def test_report_and_cleanup_failure_prevent_retry(qwen3_package, monkeypatch):
    runtime = local_runtime(qwen3_package)
    served = runtime.lookup(None)
    report = Mock(side_effect=RuntimeError("report failure"))
    close = Mock(side_effect=RuntimeError("cleanup failure"))
    monkeypatch.setattr(ManagedLocalExecutor, "start", report)
    monkeypatch.setattr(ManagedLocalExecutor, "close", close)
    runtime.start()
    try:
        assert not runtime.wait(WAIT)
        assert served.health.state == "failed"
        assert "report failure" in served.health.reason
        assert "cleanup failure" in served.health.reason
    finally:
        runtime.stop()
    report.assert_called_once()
    close.assert_called_once()


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("step", ["begin_traffic", "memory_bytes", "bf16"])
def test_shutdown_during_startup_never_publishes_ready(
    qwen3_package, monkeypatch, background, step
):
    runtime = local_runtime(qwen3_package)
    served = runtime.lookup(None)
    activating, release = threading.Event(), threading.Event()

    read = NativeEngine.read
    reads = []

    def read_weights(*args, **kwargs):
        reads.append(True)
        return read(*args, **kwargs)

    def pause(*args, **kwargs):
        activating.set()
        assert release.wait(WAIT)
        if step == "bf16":
            assert served.golden_dtype == "bfloat16"
            return GoldenResult(status="failed", detail="injected mismatch")
        return 0 if step == "memory_bytes" else None

    memory = Mock(return_value=0)
    if step == "begin_traffic":
        monkeypatch.setattr(NativeEngineModel, "memory_bytes", memory)
    health = Mock(wraps=served.health.set)
    monkeypatch.setattr(served.health, "set", health)
    monkeypatch.setattr(NativeEngine, "read", read_weights)
    if step == "bf16":
        enable_cpu_bf16(monkeypatch)
        monkeypatch.setattr(rt, "golden_check", pause)
    else:
        monkeypatch.setattr(NativeEngineModel, step, pause)
    with ThreadPoolExecutor(max_workers=1) as pool:
        loading = None
        if background:
            runtime.start()
        else:
            loading = pool.submit(runtime.load)
        try:
            assert activating.wait(WAIT)
            close = Mock(wraps=served.model.close)
            monkeypatch.setattr(served.model, "close", close)
            assert runtime.stop(0) == [f"{served.label}: its load has not finished"]
            close.assert_not_called()
            release.set()
            if loading is not None:
                with pytest.raises(rt._RuntimeStoppingError):
                    loading.result(timeout=WAIT)
            assert not runtime.wait(WAIT)
            assert len(reads) == 1
            if step == "begin_traffic":
                memory.assert_not_called()
            assert all(call.args[0] != "ready" for call in health.call_args_list)
            assert served.binding is served.model is served.scheduler is None
            close.assert_called_once_with()
        finally:
            release.set()
            runtime.stop(WAIT)
    close.assert_called_once_with()
