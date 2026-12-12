"""The out-of-tree example plugin, installed through entry points, in a process serving two models.

The example's wheel is built by its own build backend and installed into a
fresh directory, so discovery reads the entry points its ``pyproject.toml``
declares. The tests exercise every surface beyond decisions, bundles across
models, the per-model result cache, bundle fusion and per-model readiness.
"""

from __future__ import annotations

import asyncio
import json
import math
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import httpx
import pytest
from starlette.testclient import TestClient
from vllm_srun.api.app import create_app
from vllm_srun.config import ModelConfig, ServeConfig
from vllm_srun.errors import PlacementError, VerificationError
from vllm_srun.placement import auto_order, place
from vllm_srun.plugins import registry
from vllm_srun.plugins.base import BackboneSpec, DtypePolicy, ModelSpec
from vllm_srun.runtime import Runtime

from .conftest import QUESTIONS, STATE
from .test_api_contract import check

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "third_party_plugin"
BUILD_WHEEL = (
    "import setuptools.build_meta as backend, sys; backend.build_wheel(sys.argv[1])"
)
KEYWORDS = {
    "format": "vllm-sr-example/1",
    "labels": ["billing", "shipping", "other"],
    "keywords": {
        "billing": ["refund", "invoice", "charge"],
        "shipping": ["parcel", "delivery"],
    },
}


@pytest.fixture(scope="module")
def example_plugin(tmp_path_factory):
    root = tmp_path_factory.mktemp("example-plugin")
    source = root / "source"
    shutil.copytree(
        EXAMPLE,
        source,
        ignore=shutil.ignore_patterns("build", "*.egg-info", "__pycache__"),
    )
    subprocess.run(
        [sys.executable, "-c", BUILD_WHEEL, str(root)],
        cwd=source,
        check=True,
        capture_output=True,
    )
    (wheel,) = root.glob("*.whl")
    site = root / "site"
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(site)
    patch = pytest.MonkeyPatch()
    patch.syspath_prepend(str(site))
    registry.discover.cache_clear()
    yield
    patch.undo()
    registry.discover.cache_clear()


@pytest.fixture(scope="module")
def keyword_package(tmp_path_factory):
    root = tmp_path_factory.mktemp("keywords") / "keywords"
    root.mkdir()
    (root / "example_model.json").write_text(json.dumps(KEYWORDS))
    return root


@pytest.fixture(scope="module")
def runtime(example_plugin, keyword_package, qwen3_package):
    runtime = Runtime(
        ServeConfig(
            models=(
                ModelConfig(
                    model=str(keyword_package),
                    name="keywords",
                    device="cpu",
                    engine="example_counts",
                ),
                ModelConfig(model=str(qwen3_package), name="kai", device="cpu"),
            )
        )
    )
    runtime.start(background=False)
    yield runtime
    runtime.stop()


@pytest.fixture(scope="module")
def client(runtime):
    return TestClient(create_app(runtime))


def keyword_model(runtime):
    return runtime.lookup("keywords").model


def test_models_describe_both_models_and_the_plugins(client):
    body = client.get("/v1/models").json()
    check("ModelList", body)
    cards = {card["id"]: card for card in body["data"]}
    assert set(cards) == {"keywords", "kai"} and all(
        card["ready"] for card in cards.values()
    )
    keywords = cards["keywords"]
    assert (
        keywords["family"] == "example_keywords"
        and keywords["engine"] == "example_counts"
    )
    assert keywords["heads"][0]["labels"] == KEYWORDS["labels"]
    assert keywords["embedding"]["dimensions"] == [3]
    assert keywords["rerank"]["default"] == {"layer": 1, "dimension": 3}
    plugins = {(p["group"], p["name"]): p for p in keywords["plugins"]}
    assert plugins[("vllm_srun.families", "example_keywords")]["capabilities"] == {
        "surfaces": ["classify", "embeddings", "rerank"],
        "formats": ["vllm-sr-example/1"],
    }
    engines = {
        name: entry["capabilities"]
        for (group, name), entry in plugins.items()
        if group == "vllm_srun.engines"
    }
    assert engines["example_counts"]["outputs"] == ["hidden"]
    assert {name: card["auto_priority"] for name, card in engines.items()} == {
        "example_counts": None,
        "native": 0,
        "onnxruntime": None,
        "vllm": None,
    }
    health = client.get("/health").json()
    check("Health", health)
    assert health["status"] == "ready" and set(health["models"]) == {"keywords", "kai"}


def test_a_third_party_accelerator_serves_a_model_with_its_engine_arguments(
    example_plugin, keyword_package
):
    assert "example_host" in registry.names("accelerators")
    assert "example_host" not in auto_order()
    config = ModelConfig(
        model=str(keyword_package),
        name="keywords",
        device="example_host",
        engine="example_counts",
        max_num_seqs=1,
    )
    runtime = Runtime(ServeConfig(models=(config,)))
    runtime.start(background=False)
    try:
        client = TestClient(create_app(runtime))
        (card,) = client.get("/v1/models").json()["data"]
        assert (
            card["accelerator"] == "example_host" and card["device"] == "example_host"
        )
        assert card["engine_args"]["max_num_seqs"] == 1
        assert card["engine_args"]["dtype"] == "auto"
        plugins = {(p["group"], p["name"]): p for p in card["plugins"]}
        assert plugins[("vllm_srun.accelerators", "example_host")]["capabilities"] == {
            "validated": False,
            "auto_priority": None,
        }
        assert plugins[("vllm_srun.engines", "example_counts")]["capabilities"][
            "dtypes"
        ] == ["auto"]
        body = client.post(
            "/v1/classify",
            json={
                "input": ["Please refund the invoice", "Where is my parcel?"],
                "options": {"return_meta": True},
            },
        ).json()
        assert [result["label"] for result in body["results"]] == [
            "billing",
            "shipping",
        ]
        assert body["meta"]["accelerator"] == "example_host"
        assert body["meta"]["dtype"] == "float32"
    finally:
        runtime.stop()


@pytest.mark.parametrize(
    ("dtype", "weight_bytes"),
    [("auto", 4_000_000), ("float32", 4_000_000), ("bfloat16", 2_200_000)],
)
def test_cpu_plugin_placement_uses_its_execution_device(
    example_plugin, dtype, weight_bytes
):
    spec = ModelSpec(
        "cpu-plugin",
        BackboneSpec("qwen3", {}, ()),
        DtypePolicy(autocast=None, bf16_resident=False, gpu_weights="bfloat16"),
        1024,
    )
    placement = place(spec, "example_host", parameters=1_000_000, dtype=dtype)
    assert placement.device.accelerator == "example_host"
    assert placement.accelerator.torch_device(placement.device).type == "cpu"
    assert placement.estimated_bytes == weight_bytes + (2 << 30)
    with pytest.raises(PlacementError, match="memory-budget"):
        place(
            spec, "example_host", parameters=1_000_000, dtype=dtype, memory_budget_gib=1
        )


def test_an_engine_that_runs_only_the_published_precision_refuses_another_dtype(
    example_plugin, keyword_package
):
    config = ModelConfig(
        model=str(keyword_package),
        name="keywords",
        device="example_host",
        engine="example_counts",
        dtype="bfloat16",
    )
    runtime = Runtime(ServeConfig(models=(config,)))
    with pytest.raises(RuntimeError, match="example_counts: runs --dtype auto only"):
        runtime.start(background=False)
    runtime.stop()


def test_shared_context_is_refused_on_an_engine_without_a_shared_forward(
    example_plugin, keyword_package
):
    config = ModelConfig(
        model=str(keyword_package),
        name="keywords",
        device="example_host",
        engine="example_counts",
        enable_shared_context=True,
    )
    runtime = Runtime(ServeConfig(models=(config,)))
    with pytest.raises(
        RuntimeError,
        match="enable_shared_context: the loaded engine model has no shared-context forward",
    ):
        runtime.start(background=False)
    runtime.stop()


@pytest.mark.parametrize("device_thread", [True, False])
def test_batches_off_the_cpu_run_through_the_accelerators_execute(
    example_plugin, keyword_package, monkeypatch, device_thread
):
    from vllm_sr_example.accelerator import HostAccelerator
    from vllm_sr_example.family import KeywordModel

    executed = []
    execute = HostAccelerator.execute

    def recording(self, device, work):
        executed.append(device.label)
        return execute(self, device, work)

    monkeypatch.setattr(HostAccelerator, "execute", recording)
    monkeypatch.setattr(KeywordModel, "device_thread", device_thread)
    config = ModelConfig(
        model=str(keyword_package),
        name="keywords",
        device="example_host",
        engine="example_counts",
    )
    runtime = Runtime(ServeConfig(models=(config,), result_cache_entries=0))
    runtime.start(background=False)
    try:
        loaded = len(executed)
        client = TestClient(create_app(runtime))
        for text in ("Please refund the invoice", "Where is my parcel?"):
            answer = client.post("/v1/classify", json={"input": [text]})
            assert answer.status_code == 200
    finally:
        runtime.stop()
    assert executed[loaded:] == ["example_host", "example_host"]


def test_classify_embeddings_and_rerank_answer_by_contract(client):
    classified = client.post(
        "/v1/classify",
        json={
            "model": "keywords",
            "input": ["Please refund the invoice", "Where is my parcel?"],
            "options": {"return_meta": True},
        },
    )
    assert classified.status_code == 200
    body = classified.json()
    check("ClassifyResponse", body)
    assert [result["label"] for result in body["results"]] == ["billing", "shipping"]
    assert body["meta"]["engine"] == "example_counts"

    embedded = client.post(
        "/v1/embeddings",
        json={"model": "keywords", "input": ["refund", "parcel delivery"]},
    ).json()
    check("EmbeddingsResponse", embedded)
    vectors = [item["embedding"] for item in embedded["data"]]
    assert all(abs(sum(v * v for v in vector) - 1) < 1e-9 for vector in vectors)
    assert embedded["meta"] == {"representation": embedded["meta"]["representation"]}
    assert embedded["meta"]["representation"]["dimension"] == 3

    ranked = client.post(
        "/v1/rerank",
        json={
            "model": "keywords",
            "query": "refund my charge",
            "documents": ["parcel", "invoice refund"],
        },
    ).json()
    check("RerankResponse", ranked)
    assert [result["index"] for result in ranked["results"]] == [1, 0]


def test_requests_name_their_model_and_surface(client):
    missing = client.post("/v1/classify", json={"input": ["refund"]})
    assert (
        missing.status_code == 400
        and "model is required" in missing.json()["error"]["message"]
    )
    unknown = client.post("/v1/classify", json={"model": "nobody", "input": ["refund"]})
    assert unknown.status_code == 404
    unsupported = client.post(
        "/v1/rerank", json={"model": "kai", "query": "q", "documents": ["d"]}
    )
    assert unsupported.status_code == 422
    check("ErrorResponse", unsupported.json())
    assert unsupported.json()["error"]["code"] == "unsupported_surface"


def test_a_bundle_serves_every_surface_and_model_in_task_order(client):
    alone = client.post(
        "/v1/decisions", json={"model": "kai", "state": STATE, "questions": QUESTIONS}
    ).json()
    bundle = client.post(
        "/v1/bundle",
        json={
            "tasks": [
                {
                    "id": "route",
                    "decisions": {
                        "model": "kai",
                        "state": STATE,
                        "questions": QUESTIONS,
                    },
                },
                {
                    "id": "topic",
                    "classify": {"model": "keywords", "input": ["refund please"]},
                },
                {
                    "id": "vector",
                    "embeddings": {"model": "keywords", "input": "parcel"},
                },
                {
                    "id": "rank",
                    "rerank": {
                        "model": "keywords",
                        "query": "parcel",
                        "documents": ["parcel"],
                    },
                },
                {"id": "lost", "classify": {"model": "nobody", "input": ["x"]}},
            ]
        },
    )
    assert bundle.status_code == 200
    body = bundle.json()
    check("BundleResponse", body)
    results = body["results"]
    assert [result["id"] for result in results] == [
        "route",
        "topic",
        "vector",
        "rank",
        "lost",
    ]
    assert [result["status"] for result in results] == [200, 200, 200, 200, 404]
    assert results[0]["decisions"]["answers"] == alone["answers"]
    assert results[1]["classify"]["results"][0]["label"] == "billing"
    assert results[4]["error"]["code"] == "model_not_found"


@pytest.mark.parametrize(
    "fillers, bundle_options, task_deadlines",
    [
        (11, {}, (None, None)),
        (12, {"deadline_ms": 5000}, (None, None)),
        (13, {}, (4000, 5000)),
    ],
    ids=["no deadline", "bundle deadline", "task deadlines"],
)
def test_bundled_tasks_for_one_model_share_one_forward(
    client, runtime, fillers, bundle_options, task_deadlines
):
    model = keyword_model(runtime)
    before = model.forwards
    tasks = []
    for task_id, text, deadline in zip(
        ("a", "b"), ("one charge", "two parcels, delivery"), task_deadlines, strict=True
    ):
        # The example caches by token IDs, so each case differs in length.
        classify = {"model": "keywords", "input": [text + " fused" * fillers]}
        if deadline is not None:
            classify["options"] = {"deadline_ms": deadline}
        tasks.append({"id": task_id, "classify": classify})
    body = client.post(
        "/v1/bundle", json={"tasks": tasks, "options": bundle_options}
    ).json()
    assert [result["status"] for result in body["results"]] == [200, 200]
    assert model.forwards == before + 1


def test_a_forward_error_fails_only_its_request(client, runtime, monkeypatch):
    model = keyword_model(runtime)
    run = model.run
    failed = []

    def fail_once(items, **options):
        if not failed:
            failed.append(items)
            raise ValueError("a readout bug")
        return run(items, **options)

    monkeypatch.setattr(model, "run", fail_once)
    broken = client.post(
        "/v1/classify", json={"model": "keywords", "input": ["a refund that fails"]}
    )
    assert broken.status_code == 500
    assert broken.json()["error"]["code"] == "internal_error"
    served = client.post(
        "/v1/classify", json={"model": "keywords", "input": ["a refund that works"]}
    )
    assert served.status_code == 200
    assert client.get("/health").status_code == 200


@pytest.mark.parametrize("extra", [-1, 1], ids=["short", "long"])
def test_wrong_result_count_fails_the_bundle_and_keeps_serving(
    example_plugin, keyword_package, monkeypatch, extra
):
    runtime = Runtime(
        ServeConfig(
            models=(
                ModelConfig(
                    model=str(keyword_package),
                    name="keywords",
                    device="cpu",
                    engine="example_counts",
                ),
            ),
            result_cache_entries=0,
        )
    )
    runtime.start(background=False)
    try:
        model = keyword_model(runtime)
        run = model.run
        calls = []

        def wrong_once(items):
            values = run(items)
            calls.append(len(items))
            if len(calls) == 1:
                return (values + values)[: len(items) + extra]
            return values

        monkeypatch.setattr(model, "run", wrong_once)
        body = {
            "tasks": [
                {"id": name, "classify": {"model": "keywords", "input": [text]}}
                for name, text in (("a", "refund invoice"), ("b", "parcel delivery"))
            ]
        }

        async def scenario():
            transport = httpx.ASGITransport(app=create_app(runtime))
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                broken = await asyncio.wait_for(
                    client.post("/v1/bundle", json=body), timeout=5
                )
                assert broken.status_code == 200
                check("BundleResponse", broken.json())
                results = broken.json()["results"]
                assert [result["status"] for result in results] == [500, 500]
                for result in results:
                    assert result["error"]["code"] == "internal_error"
                    assert (
                        f"model result count mismatch: expected 2, got {2 + extra}"
                        in result["error"]["message"]
                    )
                served = await asyncio.wait_for(
                    client.post("/v1/bundle", json=body), timeout=5
                )
                assert served.status_code == 200
                check("BundleResponse", served.json())
                results = served.json()["results"]
                assert [result["status"] for result in results] == [200, 200]
                assert [
                    result["classify"]["results"][0]["label"] for result in results
                ] == [
                    "billing",
                    "shipping",
                ]
                assert (await client.get("/health")).status_code == 200

        asyncio.run(scenario())
        assert calls == [2, 2]
    finally:
        runtime.stop()


def test_a_non_finite_answer_fails_only_its_task(client, runtime, monkeypatch):
    model = keyword_model(runtime)
    run = model.run
    poisoned = 9

    def poison(items, **options):
        rows = run(items, **options)
        return [
            [math.nan] * len(row) if len(item.ids) == poisoned else row
            for item, row in zip(items, rows, strict=True)
        ]

    monkeypatch.setattr(model, "run", poison)
    text = "a refund" + " nan" * (poisoned - 2)
    alone = client.post("/v1/classify", json={"model": "keywords", "input": [text]})
    assert alone.status_code == 500
    assert alone.json()["error"]["code"] == "internal_error"
    body = client.post(
        "/v1/bundle",
        json={
            "tasks": [
                {"id": "bad", "classify": {"model": "keywords", "input": [text]}},
                {
                    "id": "good",
                    "classify": {"model": "keywords", "input": ["a parcel delivered"]},
                },
            ]
        },
    )
    assert body.status_code == 200
    results = body.json()["results"]
    assert [result["status"] for result in results] == [500, 200]
    assert results[0]["error"]["code"] == "internal_error"


def test_repeated_items_are_answered_from_the_result_cache(client, runtime):
    model = keyword_model(runtime)
    request = {"model": "keywords", "input": ["an invoice for the cache"]}
    first = client.post("/v1/classify", json=request).json()
    forwards = model.forwards
    second = client.post("/v1/classify", json=request).json()
    assert model.forwards == forwards
    assert second["results"] == first["results"]
    assert (
        'vllm_srun_result_cache_total{model="keywords",outcome="hit"}'
        in client.get("/metrics").text
    )


def test_a_bundle_deadline_reaches_every_task(client):
    body = client.post(
        "/v1/bundle",
        json={
            "tasks": [
                {
                    "id": "late",
                    "classify": {
                        "model": "keywords",
                        "input": ["unique words, never cached"],
                    },
                },
                {
                    "id": "route",
                    "decisions": {
                        "model": "kai",
                        "state": STATE,
                        "questions": QUESTIONS,
                    },
                },
            ],
            "options": {"deadline_ms": 0.001},
        },
    ).json()
    check("BundleResponse", body)
    late, route = body["results"]
    assert late["classify"]["results"][0]["error"] == "deadline_exceeded"
    assert {answer["error"] for answer in route["decisions"]["answers"].values()} == {
        "deadline_exceeded"
    }


@pytest.mark.parametrize(
    "body,status",
    [
        ({"tasks": []}, 400),
        ({"tasks": [{"id": "a"}]}, 400),
        ({"tasks": [{"id": "a", "classify": {}, "rerank": {}}]}, 400),
        (
            {
                "tasks": [
                    {"id": "a", "classify": {"input": "x"}},
                    {"id": "a", "classify": {"input": "y"}},
                ]
            },
            400,
        ),
        (
            {"tasks": [{"id": str(i), "classify": {"input": "x"}} for i in range(65)]},
            413,
        ),
        (
            {
                "tasks": [{"id": "a", "classify": {"input": "x"}}],
                "options": {"deadline_ms": -1},
            },
            400,
        ),
    ],
)
def test_malformed_bundles_are_rejected(client, body, status):
    response = client.post("/v1/bundle", json=body)
    assert response.status_code == status
    check("ErrorResponse", response.json())


def test_a_model_that_fails_to_load_leaves_the_others_serving(
    example_plugin, keyword_package, tmp_path
):
    runtime = Runtime(
        ServeConfig(
            models=(
                ModelConfig(
                    model=str(keyword_package),
                    name="keywords",
                    device="cpu",
                    engine="example_counts",
                ),
                ModelConfig(
                    model=str(tmp_path / "missing"), name="broken", device="cpu"
                ),
            )
        )
    )
    runtime.start(background=True)
    runtime.wait(timeout=60)
    try:
        client = TestClient(create_app(runtime))
        health = client.get("/health")
        assert health.status_code == 503 and health.json()["status"] == "degraded"
        assert health.json()["models"]["broken"]["status"] == "failed"
        served = client.post(
            "/v1/classify", json={"model": "keywords", "input": ["refund"]}
        )
        assert served.status_code == 200
        broken = client.post(
            "/v1/classify", json={"model": "broken", "input": ["refund"]}
        )
        assert broken.status_code == 503
        cards = {card["id"]: card for card in client.get("/v1/models").json()["data"]}
        assert cards["broken"]["status"] == "failed" and not cards["broken"]["ready"]
    finally:
        runtime.stop()


@pytest.mark.parametrize("disconnect", [False, True])
def test_worker_failure_updates_health_and_isolates_the_model(
    example_plugin, keyword_package, monkeypatch, disconnect
):
    runtime = Runtime(
        ServeConfig(
            models=tuple(
                ModelConfig(
                    model=str(keyword_package),
                    name=name,
                    device="cpu",
                    engine="example_counts",
                )
                for name in ("broken", "healthy")
            ),
            exit_on_device_error=False,
        )
    )
    runtime.start(background=False)
    entered, release = threading.Event(), threading.Event()
    served = runtime.lookup("broken")

    def fail_budget():
        entered.set()
        assert release.wait(5)
        raise RuntimeError("injected worker planning failure")

    async def scenario():
        transport = httpx.ASGITransport(app=create_app(runtime))
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            assert (await client.get("/health")).status_code == 200
            monkeypatch.setattr(served.model, "forward_token_budget", fail_budget)
            request = asyncio.create_task(
                client.post(
                    "/v1/classify", json={"model": "broken", "input": ["refund"]}
                )
            )
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                if disconnect:
                    request.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await request
                release.set()
                if not disconnect:
                    response = await asyncio.wait_for(request, 2)
                    assert response.status_code == 500
                    check("ErrorResponse", response.json())
                    assert response.json()["error"]["code"] == "internal_error"
                await asyncio.to_thread(served.scheduler._thread.join, 2)
                assert not served.scheduler._thread.is_alive()
                health = await client.get("/health")
                assert health.status_code == 503
                check("Health", health.json())
                assert health.json()["models"]["broken"]["status"] == "degraded"
                assert health.json()["reason"] == (
                    "broken: model worker failed: "
                    "RuntimeError: injected worker planning failure"
                )
                assert (await client.get("/health/live")).status_code == 200
                refused = await client.post(
                    "/v1/classify", json={"model": "broken", "input": ["refund"]}
                )
                assert refused.status_code == 503
                assert refused.json()["error"]["code"] == "not_ready"
                healthy = await client.post(
                    "/v1/classify", json={"model": "healthy", "input": ["refund"]}
                )
                assert healthy.status_code == 200
                check("ClassifyResponse", healthy.json())
            finally:
                release.set()
                if not request.done():
                    request.cancel()
                    await asyncio.gather(request, return_exceptions=True)

    try:
        asyncio.run(scenario())
    finally:
        release.set()
        runtime.stop()


@pytest.mark.parametrize(
    ("failure", "loads", "state"),
    [
        (PlacementError("rocm:0: 1.0 GiB free"), 3, "ready"),
        (VerificationError("golden mismatch"), 1, "failed"),
    ],
)
def test_a_failed_load_is_retried_unless_the_answers_are_wrong(
    example_plugin, keyword_package, monkeypatch, failure, loads, state
):
    import vllm_srun.runtime as runtime_module

    load = runtime_module.ServedModel.load
    seen = []

    def flaky(self):
        if self.label == "flaky":
            seen.append((self.health.state, self.health.reason))
            if len(seen) < 3:
                raise failure
        return load(self)

    monkeypatch.setattr(runtime_module.ServedModel, "load", flaky)
    models = tuple(
        ModelConfig(
            model=str(keyword_package), name=name, device="cpu", engine="example_counts"
        )
        for name in ("keywords", "flaky")
    )
    runtime = Runtime(ServeConfig(models=models, load_retry_seconds=0.01))
    runtime.start(background=True)
    try:
        runtime.wait(timeout=60)
        assert len(seen) == loads
        assert runtime.lookup("keywords").health.ready
        flaky_health = runtime.lookup("flaky").health
        assert flaky_health.state == state
        if state == "ready":
            assert seen[1] == (
                "loading",
                "retrying after PlacementError: rocm:0: 1.0 GiB free (attempt 1 of 5)",
            )
        else:
            assert flaky_health.reason == "VerificationError: golden mismatch"
    finally:
        runtime.stop()


def test_a_retry_first_returns_the_failed_attempts_cached_gpu_memory(
    example_plugin, keyword_package, monkeypatch
):
    import torch
    import vllm_srun.runtime as runtime_module

    load = runtime_module.ServedModel.load
    events = []

    def flaky(self):
        events.append("load")
        if len(events) == 1:
            # the attempt's tensors are freed, but PyTorch keeps their blocks cached
            raise RuntimeError("out of memory in the golden check")
        return load(self)

    monkeypatch.setattr(runtime_module.ServedModel, "load", flaky)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty"))
    models = (
        ModelConfig(
            model=str(keyword_package),
            name="flaky",
            device="cpu",
            engine="example_counts",
        ),
    )
    runtime = Runtime(ServeConfig(models=models, load_retry_seconds=0.01))
    runtime.start(background=True)
    try:
        runtime.wait(timeout=60)
        assert runtime.lookup("flaky").health.ready
        assert events[:3] == ["load", "empty", "load"]
    finally:
        runtime.stop()


@pytest.mark.parametrize("background", [False, True])
def test_loading_freezes_the_heap(example_plugin, keyword_package, background):
    import gc

    models = (
        ModelConfig(
            model=str(keyword_package),
            name="keywords",
            device="cpu",
            engine="example_counts",
        ),
    )
    gc.unfreeze()
    runtime = Runtime(ServeConfig(models=models))
    try:
        runtime.start(background=background)
        assert runtime.wait(timeout=60)
        assert gc.get_freeze_count() > 0
    finally:
        runtime.stop()
        gc.unfreeze()


def test_stopping_runtime_during_load_prevents_late_activation(
    example_plugin, keyword_package, monkeypatch
):
    from vllm_sr_example.engine import CountsEngine
    from vllm_srun.scheduler.scheduler import Scheduler

    load_started = threading.Event()
    release_load = threading.Event()
    scheduler_started = threading.Event()

    original_load = CountsEngine.load
    original_scheduler_start = Scheduler.start

    def blocked_load(self, *args, **kwargs):
        load_started.set()
        if not release_load.wait(timeout=10):
            raise TimeoutError("test did not release the blocked engine load")
        return original_load(self, *args, **kwargs)

    def observed_scheduler_start(self):
        scheduler_started.set()
        return original_scheduler_start(self)

    monkeypatch.setattr(CountsEngine, "load", blocked_load)
    monkeypatch.setattr(Scheduler, "start", observed_scheduler_start)

    runtime = Runtime(
        ServeConfig(
            models=(
                ModelConfig(
                    model=str(keyword_package),
                    name="keywords",
                    device="cpu",
                    engine="example_counts",
                ),
            ),
        )
    )

    stop_thread = None

    try:
        runtime.start(background=True)

        assert load_started.wait(
            timeout=5
        ), "background loader never reached the engine load"

        stop_thread = threading.Thread(target=runtime.stop)
        stop_thread.start()

        assert runtime._stopping.wait(timeout=5), "runtime shutdown signal was not set"

        # Shutdown has begun while the engine is still blocked.
        release_load.set()

        stop_thread.join(timeout=15)
        assert not stop_thread.is_alive(), "Runtime.stop() did not finish"

        if runtime._thread is not None:
            runtime._thread.join(timeout=10)
            assert not runtime._thread.is_alive(), "background loader did not finish"

        assert (
            not scheduler_started.is_set()
        ), "scheduler started after runtime shutdown began"

        assert (
            runtime.served[0].scheduler is None
        ), "served model retained a scheduler after shutdown"

        assert not runtime.health.ready, "runtime became ready after shutdown began"

    finally:
        release_load.set()
        runtime.stop()

        if stop_thread is not None:
            stop_thread.join(timeout=15)


def test_stop_waits_for_a_load_in_flight_within_its_timeout(
    example_plugin, keyword_package, monkeypatch
):
    from vllm_sr_example.engine import CountsEngine

    load_started = threading.Event()
    release_load = threading.Event()
    original_load = CountsEngine.load

    def blocked_load(self, *args, **kwargs):
        load_started.set()
        release_load.wait(timeout=30)
        return original_load(self, *args, **kwargs)

    monkeypatch.setattr(CountsEngine, "load", blocked_load)
    runtime = Runtime(
        ServeConfig(
            models=(
                ModelConfig(
                    model=str(keyword_package),
                    name="keywords",
                    device="cpu",
                    engine="example_counts",
                ),
            ),
        )
    )
    try:
        runtime.start(background=True)
        assert load_started.wait(timeout=5)
        began = time.monotonic()
        # The server exits at once on this entry, as for a forward past the grace.
        assert runtime.stop(0.2) == ["keywords: its load has not finished"]
        assert time.monotonic() - began < 5
        release_load.set()
        assert runtime._thread is not None
        runtime._thread.join(timeout=10)
        assert not runtime._thread.is_alive()
        served = runtime.served[0]
        assert served.scheduler is None and served.model is None
        assert not runtime.health.ready
    finally:
        release_load.set()
        runtime.stop()


def test_runtime_stop_stops_model_when_load_finishes_after_shutdown(
    example_plugin, keyword_package, monkeypatch
):
    from vllm_srun.runtime import ServedModel

    load_completed = threading.Event()
    release_loader = threading.Event()
    stop_called = threading.Event()

    original_load = ServedModel.load
    original_stop = ServedModel.stop

    def controlled_load(self):
        # Run the real model loading and initialization.
        original_load(self)

        # The model is fully loaded, but _load_all() hasn't returned
        # from served.load(), so self._loading still references it.
        load_completed.set()

        if not release_loader.wait(timeout=15):
            raise TimeoutError("test did not release loader")

    def observed_stop(self, timeout=10):
        stop_called.set()
        return original_stop(self, timeout)

    monkeypatch.setattr(ServedModel, "load", controlled_load)
    monkeypatch.setattr(ServedModel, "stop", observed_stop)

    runtime = Runtime(
        ServeConfig(
            models=(
                ModelConfig(
                    model=str(keyword_package),
                    name="keywords",
                    device="cpu",
                    engine="example_counts",
                ),
            ),
        )
    )

    try:
        runtime.start(background=True)

        assert load_completed.wait(timeout=15), "model did not finish loading"

        served = runtime.served[0]

        assert served.model is not None, "model was not fully initialized"
        assert served.scheduler is not None, "scheduler was not initialized"

        # Loader is deliberately paused after successful load, while
        # Runtime._loading still points to this model.
        abandoned = runtime.stop(timeout=0.1)

        assert abandoned == ["keywords: its load has not finished"]

        # Runtime.stop() skipped the model because it considered it loading.
        assert not stop_called.is_set(), "Runtime.stop() unexpectedly stopped the model"

        # Now let _load_all() continue and exit.
        release_loader.set()

        assert runtime._thread is not None
        runtime._thread.join(timeout=10)

        assert not runtime._thread.is_alive(), "loader did not finish"

        # The loader must release the model after shutdown.
        assert stop_called.is_set(), (
            "Model load completed successfully during shutdown, "
            "but ServedModel.stop() was never called"
        )

        assert served.model is None, "model was not released after shutdown"
        assert served.scheduler is None, "scheduler was not released after shutdown"

    finally:
        release_loader.set()

        # Ensure the runtime is fully stopped after the test.
        runtime.stop(timeout=10)

        if runtime._thread is not None:
            runtime._thread.join(timeout=10)
