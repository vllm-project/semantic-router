"""A forward stopped at a layer leaves nothing behind, on every family.

Every installed family's fixture variants that run torch layers, and
vela3-fast-vision (whose image forward runs its tower first), serve each
golden request of their package. The request's deadline passes at the first
layer its forward runs, so the forward stops before the next one: the request
is answered ``deadline_exceeded``, the worker is not failed, and the same
request is then answered exactly as before. A client that leaves mid-forward
through the app stops the forward too, and a request run on its planning
thread runs none of its remaining batches.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import threading
import time

import pytest
from vllm_srun.api.app import create_app
from vllm_srun.config import ModelConfig, ServeConfig
from vllm_srun.families.decision3.family import Decision3Model
from vllm_srun.families.multimodal_embedding.model import GraphOmniModel
from vllm_srun.plugins import registry
from vllm_srun.runtime import INLINE_PLAN_BYTES, Runtime
from vllm_srun.scheduler import scheduler as scheduler_module
from vllm_srun.testing import omni
from vllm_srun.testing.fixtures import write_fixture
from vllm_srun.testing.vela3v import write_vision_package

from .conftest import needs_lanczos, start_runtime

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")
# Fixtures that run a prepared graph, not torch layers: no forward to stop at a layer.
RUNS_A_GRAPH = {
    ("multimodal_embedding", "nano-bundle"),
    ("multimodal_embedding", "mini-bundle"),
}


def fixtures() -> list:
    params = []
    for name in registry.names("families"):
        family = registry.plugin("families", name).load()
        if not family.fixture_writer:
            skip = pytest.mark.skip(reason=f"{name} names no fixture writer")
            params.append(pytest.param((name, None), id=name, marks=skip))
            continue
        variants = importlib.import_module(family.fixture_writer).VARIANTS
        params += [
            pytest.param((name, v), id=f"{name}-{v}")
            for v in variants
            if (name, v) not in RUNS_A_GRAPH
        ]
    vision = ("vela3", "vela3v")
    return [*params, pytest.param(vision, id="vela3-vision", marks=needs_lanczos)]


@pytest.fixture(params=fixtures())
def package(request, tmp_path):
    family, variant = request.param
    if variant == "vela3v":
        return write_vision_package(tmp_path / "vela3v")
    return write_fixture(
        tmp_path / f"{family}-{variant}", family=family, variant=variant
    )


def test_a_stopped_forward_leaves_nothing_behind(package):
    base = package.parent / f"{package.name}-base"
    overrides = {"base_path": str(base)} if base.is_dir() else {}
    runtime = start_runtime(package, result_cache_entries=0, **overrides)
    try:
        served = runtime.lookup(None)
        points = served.model.engine_model.stop_points()
        assert points, f"{package.name} runs no torch layers: add it to RUNS_A_GRAPH"
        ran = []

        def deadline_passes(module, args):
            ran.append(module)
            for pending in scheduler_module._running.members:
                pending.job.deadline = time.monotonic() - 1

        for golden in served.family.golden(served.package):
            surface, body = golden["surface"], golden["body"]
            model = served.model
            costs = (
                dict(model._token_seconds)
                if isinstance(model, Decision3Model)
                else None
            )
            status, before = asyncio.run(runtime.call(surface, body))
            assert status == 200, before
            # The baseline's timing can change the next batch shape and its rounding.
            # Undo only that measurement, before the forward we are testing.
            if costs is not None:
                model._token_seconds.update(costs)
            ran.clear()
            handles = [
                point.register_forward_pre_hook(deadline_passes) for point in points
            ]
            try:
                status, stopped = asyncio.run(runtime.call(surface, body))
            finally:
                for handle in handles:
                    handle.remove()
            assert len(ran) == 1, "the forward ran past the layer after its deadline"
            assert "deadline_exceeded" in str(stopped), stopped
            assert served.scheduler.failure is None
            if costs is not None:
                assert model._token_seconds == costs
            status, after = asyncio.run(runtime.call(surface, body))
            assert status == 200, after
            assert served.model.golden_values(
                surface, after
            ) == served.model.golden_values(surface, before)
    finally:
        runtime.stop()


def leave_mid_forward(runtime, path: str, body: bytes, entered: threading.Event) -> int:
    """POST ``body`` through the app and leave once ``entered`` is set; the response status."""
    sent = []

    async def scenario():
        delivered = False

        async def receive():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}
            await asyncio.to_thread(entered.wait, 10)
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)

        scope = {
            "type": "http",
            "method": "POST",
            "path": path,
            "headers": [(b"content-type", b"application/json")],
            "query_string": b"",
            "root_path": "",
        }
        await create_app(runtime)(scope, receive, send)

    asyncio.run(scenario())
    return next(m["status"] for m in sent if m["type"] == "http.response.start")


def wait_until(condition, timeout=10.0):
    stop = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < stop, "condition not reached"
        time.sleep(0.001)


def test_a_client_that_leaves_mid_forward_stops_it(tmp_path):
    package = write_fixture(tmp_path / "decision2", family="decision2", variant="qwen3")
    runtime = start_runtime(package, result_cache_entries=0)
    try:
        served = runtime.lookup(None)
        golden = served.family.golden(served.package)[0]
        entered, release = threading.Event(), threading.Event()
        ran = []

        def hold(module, args):
            ran.append(module)
            if len(ran) == 1:
                entered.set()
                release.wait(10)

        points = served.model.engine_model.stop_points()
        handles = [point.register_forward_pre_hook(hold) for point in points]
        try:
            body = json.dumps(golden["body"]).encode()
            status = leave_mid_forward(
                runtime, f"/v1/{golden['surface']}", body, entered
            )
            release.set()
            wait_until(lambda: served.scheduler.forward is None)
        finally:
            release.set()
            for handle in handles:
                handle.remove()
        assert status == 499 and len(ran) == 1
        assert served.scheduler.failure is None
        assert asyncio.run(runtime.call(golden["surface"], golden["body"]))[0] == 200
    finally:
        runtime.stop()


def test_a_client_that_leaves_a_request_run_on_its_planning_thread_stops_its_batches(
    tmp_path, monkeypatch
):
    bundle = omni.write_bundle(
        tmp_path / "omni", source={"repo_id": "example/omni", "revision": "0" * 40}
    )
    model = ModelConfig(
        model=str(bundle),
        name="omni",
        device="cpu",
        max_num_seqs=1,
        max_num_batched_tokens=8,
    )
    # This checks cancellation on the planner, independently of CPU pool sizing.
    runtime = Runtime(ServeConfig(models=(model,), result_cache_entries=0, threads=1))
    runtime.start(background=False)
    entered, release = threading.Event(), threading.Event()
    threads = []
    run = GraphOmniModel.run

    def held(self, items):
        threads.append(threading.current_thread().name)
        entered.set()
        release.wait(10)
        return run(self, items)

    monkeypatch.setattr(GraphOmniModel, "run", held)
    try:
        scheduler = runtime.lookup(None).scheduler
        # Five inputs of different lengths, one batch each; over INLINE_PLAN_BYTES, so planned off the loop.
        inputs = [" ".join(["hello"] * (n + 1)) for n in range(5)]
        body = json.dumps({"model": "omni", "input": inputs})
        body += " " * INLINE_PLAN_BYTES
        status = leave_mid_forward(runtime, "/v1/embeddings", body.encode(), entered)
        release.set()
        wait_until(lambda: not scheduler._owned and scheduler._pending_jobs == 0)
        assert status == 499
        assert len(threads) == 1 and threads[0] != "vllm-srun-worker"
    finally:
        release.set()
        runtime.stop()
