"""Decision3 image requests can opt into released batches under serving limits."""

import asyncio
from dataclasses import replace

import pytest
from vllm_srun.config import ModelConfig, ServeConfig
from vllm_srun.errors import PackageError, RuntimeServiceError
from vllm_srun.families.decision3.family import BATCH_SIZE, Decision3Family
from vllm_srun.plugins.base import Job, PackageRef, RegistryOptions
from vllm_srun.runtime import Runtime
from vllm_srun.scheduler.planner import padded


@pytest.fixture(scope="module")
def strict_runtime(d3_package):
    config = ModelConfig(
        model=str(d3_package),
        device="cpu",
        options={"strict_image_batches": True},
        max_num_seqs=BATCH_SIZE,
        max_num_batched_tokens=16384,
    )
    runtime = Runtime(ServeConfig(models=(config,), media_workers=0))
    try:
        runtime.start(background=False)
        yield runtime
    finally:
        runtime.stop()


def request(count, image=None):
    body = {
        "state": "What is shown?",
        "questions": {
            f"q{i}": {"type": "noul", "instructions": "Is it red?"}
            for i in range(count)
        },
    }
    if image:
        body["images"] = [image]
    return body


def bundle(runtime, *bodies):
    tasks = [{"id": str(i), "decisions": body} for i, body in enumerate(bodies)]
    status, response = asyncio.run(runtime.bundle({"tasks": tasks}))
    assert status == 200
    return response["results"]


def test_images_keep_released_forwards_and_cache_by_copies(
    strict_runtime, png_url, monkeypatch
):
    served = strict_runtime.lookup(None)
    model = served.model
    body = request(BATCH_SIZE + 1, png_url(64, 64, 1))
    expected = served.golden_surface("decisions", body)
    model.feature_cache = type(model.feature_cache)(model.feature_cache.max_bytes)
    copies = []
    rows = []
    tower = model.engine_model.tower_features
    run = model.run

    def record_tower(name, pixels, grids, **kwargs):
        copies.append(len(grids))
        return tower(name, pixels, grids, **kwargs)

    def record_rows(items):
        rows.append([i.question_id for i in items])
        return run(items)

    monkeypatch.setattr(model.engine_model, "tower_features", record_tower)
    monkeypatch.setattr(model, "run", record_rows)
    for _ in range(2):
        status, result = asyncio.run(strict_runtime.call("decisions", body))
        assert status == 200
        assert result["answers"] == expected
        assert list(result["answers"]) == list(body["questions"])
    assert copies == [BATCH_SIZE, 1]
    assert (
        rows
        == [
            list(body["questions"])[:BATCH_SIZE],
            [f"q{BATCH_SIZE}"],
        ]
        * 2
    )


def test_strict_jobs_stay_separate_when_planned_together(strict_runtime, png_url):
    served = strict_runtime.lookup(None)
    model = served.model
    body = request(2, png_url(64, 64, 2))
    assert not model.strict_batches([])
    jobs = [
        Job(
            list(model.plan_images(**body).items),
            deadline=None,
            enqueued=0.0,
            strict=True,
        )
        for _ in range(2)
    ]
    batches = served.scheduler.batcher.plan(jobs, model.forward_token_budget())
    assert len(batches) == 2
    for batch, job in zip(batches, jobs, strict=True):
        assert batch.exact and batch.lane == "media"
        ((owner, indices),) = batch.parts
        assert owner is job and indices == [0, 1]


def test_reject_only_the_oversized_request_in_a_mixed_bundle(
    strict_runtime, png_url, monkeypatch
):
    served = strict_runtime.lookup(None)
    model = served.model
    small = request(1, png_url(64, 64, 2))
    large = request(2, png_url(64, 64, 3))
    monkeypatch.setattr(served.scheduler.batcher, "max_num_seqs", 1)
    # Readiness always keeps its released shape, independent of serving limits.
    assert len(served.golden_surface("decisions", large)) == 2
    merged = []
    approximate = model.run_approximate

    def record(items):
        merged.append([model.lane(item) for item in items])
        return approximate(items)

    monkeypatch.setattr(model, "run_approximate", record)
    a, b, c = bundle(strict_runtime, small, large, request(1))
    assert [a["status"], b["status"], c["status"]] == [200, 413, 200]
    assert b["error"]["code"] == "request_too_large"
    assert merged == [["text"]]


def test_padded_budget_and_dynamic_lane_limit(strict_runtime, png_url, monkeypatch):
    served = strict_runtime.lookup(None)
    model = served.model
    body = request(2, png_url(64, 64, 4))
    items = model.plan_images(body["state"], body["questions"], body["images"]).items
    need = 2 * padded(max(len(i.ids) for i in items))
    batcher = served.scheduler.batcher
    monkeypatch.setattr(batcher, "max_num_batched_tokens", need - 1)
    assert asyncio.run(strict_runtime.call("decisions", body))[0] == 413
    monkeypatch.setattr(batcher, "max_num_batched_tokens", need)
    assert asyncio.run(strict_runtime.call("decisions", body))[0] == 200
    monkeypatch.setattr(
        model,
        "coalesced_token_budget",
        lambda lane="text": need - 1 if lane == "media" else None,
    )
    assert asyncio.run(strict_runtime.call("decisions", body))[0] == 413


def test_reject_an_oversized_tail_before_running_any_forward(
    strict_runtime, png_url, monkeypatch
):
    served = strict_runtime.lookup(None)
    model = served.model
    items = model.plan_images(**request(BATCH_SIZE + 1, png_url(64, 64, 6))).items
    # The first eight rows fit exactly. The last row alone needs 72 tokens.
    rows = [replace(item, ids=[0] * 8) for item in items]
    rows[-1] = replace(rows[-1], ids=[0] * 65)
    monkeypatch.setattr(served.scheduler.batcher, "max_num_batched_tokens", 64)
    calls = []
    monkeypatch.setattr(model, "run", calls.append)
    future = served.scheduler.submit(rows, deadline=None)
    with pytest.raises(RuntimeServiceError) as error:
        future.result(timeout=5)
    assert error.value.status == 413
    assert not calls


def test_video_and_mixed_media_keep_their_existing_planner(strict_runtime, png_url):
    model = strict_runtime.lookup(None).model
    row = model.plan_images(**request(1, png_url(64, 64, 7))).items[0]
    assert model.strict_batches([row])
    # The policy only inspects which media were provided. No video codec needed.
    for images in ((), row.media.images):
        media = replace(row.media, images=images, videos=(object(),))
        assert not model.strict_batches([replace(row, media=media)])


def test_normal_images_still_merge_by_default(d3_runtime, png_url, monkeypatch):
    model = d3_runtime.lookup(None).model
    images = []
    mixed = model._mixed_pass

    def record(items):
        images.extend(items)
        return mixed(items)

    monkeypatch.setattr(model, "_mixed_pass", record)
    body = request(2, png_url(64, 64, 5))
    assert asyncio.run(d3_runtime.call("decisions", body))[0] == 200
    assert len(images) == 2


@pytest.mark.parametrize("value", ["false", 1, True])
def test_refuse_invalid_option_or_text_model(d3_text_package, value):
    options = RegistryOptions(model_options={"strict_image_batches": value})
    family = Decision3Family(options)
    package = family.verify(PackageRef(d3_text_package))
    with pytest.raises(PackageError, match="strict_image_batches"):
        family.load(package, family.describe(package), None)
