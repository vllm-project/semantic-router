"""The mobius family's batching: requests run whole, so every forward encodes each state it reads once."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path

import pytest

from vllm_srun.accel.cpu import on_device_thread
from vllm_srun.config import EngineArgs, ModelConfig, ServeConfig
from vllm_srun.plugins.base import BranchBatch, Job
from vllm_srun.runtime import Runtime
from vllm_srun.scheduler.batching import Batcher, SharedContext, coalesced
from vllm_srun.scheduler.planner import cost, padded
from vllm_srun.testing.mobius import write_fixture

QUESTIONS = {
    "team": {
        "type": "choice",
        "instructions": "Which team handles this?",
        "criteria": {"billing": "Payments and refunds", "tech": None, "sales": None},
    },
    "urgent": {"type": "noul", "instructions": "Does this need an answer today?"},
    "anger": {
        "type": "score",
        "instructions": "How angry is the customer?",
        "criteria": ["calm", "annoyed", "angry"],
    },
}


@pytest.fixture(scope="module")
def package(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_fixture(tmp_path_factory.mktemp("mobius-batching") / "mobius-tiny")


@pytest.fixture(scope="module")
def runtime(package: Path):
    runtime = Runtime(
        ServeConfig(models=(ModelConfig(model=str(package), device="cpu"),))
    )
    runtime.start(background=False)
    yield runtime
    runtime.stop()


def _jobs(model, count: int) -> list[Job]:
    plans = [
        model.plan(
            f"Order {index}: charged twice. " + "More detail. " * (8 * index), QUESTIONS
        )
        for index in range(count)
    ]
    return [Job(items=list(plan.items), deadline=None, enqueued=0.0) for plan in plans]


def _holders(batches, job: Job) -> list[list[int]]:
    return [
        indices for batch in batches for held, indices in batch.parts if held is job
    ]


def test_shared_context_is_on_by_default(runtime: Runtime) -> None:
    assert runtime.lookup(None).card([])["engine_args"]["enable_shared_context"] is True


def test_a_request_shares_its_state_and_packs_by_it(runtime: Runtime) -> None:
    model = runtime.lookup(None).model
    items = _jobs(model, 1)[0].items
    state = items[0].state
    assert model.shared_context(items, None) == len(state.ids) > 0
    assert {model.packing_key(item) for item in items} == {state.key}


def test_the_batcher_keeps_requests_whole(runtime: Runtime) -> None:
    """Planned row by row, a request split over forwards encodes its state in each; shared, it runs whole."""
    model = runtime.lookup(None).model
    jobs = _jobs(model, 4)
    sizes = [sum(cost(item) for item in job.items) for job in jobs]
    # Room for the first request and one row of the second: rows in arrival order split the second.
    budget = sum(padded(cost(item)) for item in jobs[0].items) + padded(
        cost(jobs[1].items[0])
    )
    rows = coalesced(jobs, budget, 64, packed=model.packs_merged_rows)
    assert len(_holders(rows, jobs[1])) > 1
    for tokens in (budget, 2 * max(sizes) + 8):
        batcher = Batcher(
            EngineArgs(max_num_seqs=64, max_num_batched_tokens=tokens), SharedContext()
        )
        batcher.bind(model)
        batches = batcher.plan(jobs, None)
        assert all(batch.shared_prefix > 0 for batch in batches)
        for job in jobs:
            assert _holders(batches, job) == [list(range(len(job.items)))]
        for batch in batches:
            parts = len(batch.parts)
            assert parts == 1 or sum(cost(item) for item in batch.items()) <= tokens
    assert any(len(batch.parts) > 1 for batch in batches)


def test_a_shared_batch_encodes_each_state_once(
    runtime: Runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = runtime.lookup(None).model
    jobs = _jobs(model, 3)
    items = [item for job in jobs for item in job.items]
    branched: list[BranchBatch] = []
    branch = model.engine_model.branch

    def recorded(batch: BranchBatch):
        branched.append(batch)
        return branch(batch)

    monkeypatch.setattr(model.engine_model, "branch", recorded)
    values = model.run_shared(items, model.shared_context(items, None))
    assert len(values) == len(items)
    assert len(branched) == 1
    assert [tuple(ids) for ids in branched[0].states] == [
        job.items[0].state.ids for job in jobs
    ]
    assert len(branched[0].blocks) == len(items)


def test_a_request_alone_answers_as_its_released_forward(runtime: Runtime) -> None:
    """Served alone, a request runs the one forward the golden check runs (``run``): the same bits.

    The reference runs on the CPU device thread, as served forwards do, so both read the same OpenMP team.
    """
    model = runtime.lookup(None).model
    body = {"state": "Order 7: charged twice, refund please.", "questions": QUESTIONS}
    status, served = asyncio.run(runtime.call("decisions", body))
    assert status == 200
    plan = model.plan(body["state"], QUESTIONS)
    values = on_device_thread(lambda: model.run(list(plan.items)))
    for item, value in zip(plan.items, values, strict=True):
        assert served["answers"][item.question_id] == model.answer(item, value)


def test_requests_in_one_forward_answer_as_alone(runtime: Runtime) -> None:
    model = runtime.lookup(None).model
    jobs = _jobs(model, 3)
    items = [item for job in jobs for item in job.items]
    together = model.run_shared(items, model.shared_context(items, None))
    alone = [value for job in jobs for value in model.run(list(job.items))]
    for item, mine, reference in zip(items, together, alone, strict=True):
        a, b = model.answer(item, mine), model.answer(item, reference)
        # Other requests in the row change GEMM shapes: rounding only.
        assert a.get("choice") == b.get("choice")
        for key, p in a.get("probabilities", {}).items():
            assert math.isclose(p, b["probabilities"][key], abs_tol=1e-5)
        if "noul" in a:
            assert math.isclose(a["noul"], b["noul"], abs_tol=1e-5)
