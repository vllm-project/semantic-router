"""Compare the local MOBIUS step runner and the default entry on identical packages."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace

import pytest
import torch
from vllm_srun.config import ModelConfig, ServeConfig
from vllm_srun.families.mobius.execution import (
    local_steps,
    planned_executor,
    run_planned,
)
from vllm_srun.families.mobius.images import lanczos_available
from vllm_srun.plugins.base import SurfaceRequest
from vllm_srun.runtime import Runtime
from vllm_srun.testing.mobius import (
    write_extensions,
    write_fixture,
    write_qwen_fixture,
    write_segment_extensions,
)

from .test_mobius_boxes import BOXES, image_body
from .test_mobius_extensions import QUESTIONS, ROLES, STATE
from .test_mobius_family import _asked
from .test_mobius_qwen import LOOPS, call, plain, start


@pytest.fixture(scope="module", params=["muse", *LOOPS])
def models(request, tmp_path_factory):
    root = tmp_path_factory.mktemp("steps") / request.param
    if request.param == "muse":
        package = write_extensions(write_fixture(root))
    else:
        loop = LOOPS[request.param]
        package = write_segment_extensions(write_qwen_fixture(root, loop))
    # Each path has its own engine and cache, even when both process the same text.
    with ExitStack() as stack:
        default = start(package)
        stack.callback(default.stop)
        planned = start(package)
        stack.callback(planned.stop)
        yield default.lookup(None).model, planned.lookup(None).model


def _plan(model, questions):
    body = {"state": STATE, "roles": ROLES, "questions": questions}
    request = SurfaceRequest("decisions", body, None, False, 0.0)
    return model.plan_surface("decisions", request)


def test_local_steps_selected_before_golden_and_only_for_one_label(tmp_path):
    package = write_segment_extensions(write_qwen_fixture(tmp_path))
    default = ModelConfig(model=str(package), name="direct", device="cpu")
    selected = replace(default, name="steps")
    calls = []

    def bind(model):
        steps = local_steps(model)

        def observed(batch):
            calls.append((model, batch.reference))
            return steps.plan(batch)

        return replace(steps, plan=observed)

    factories = {"steps": bind}
    runtime = Runtime(
        ServeConfig(models=(default, selected), result_cache_entries=0),
        local_steps=factories,
    )
    factories.clear()
    try:
        runtime.start(background=False)
        served = runtime.lookup("steps")
        assert served.scheduler._executor is served.binding.executor
        assert calls and all(model is served.model and ref for model, ref in calls)
        calls.clear()
        body = {"state": STATE, "roles": ROLES, "questions": QUESTIONS}
        expected = call(runtime, dict(body, model="direct"))
        assert not calls
        actual = call(runtime, dict(body, model="steps"))
        assert calls and all(model is served.model and not ref for model, ref in calls)
        for key in ("answers", "thresholds", "usage"):
            assert actual[key] == expected[key]
    finally:
        assert not runtime.stop()


def test_failed_step_binding_closes_once_and_retry_binds_a_fresh_model(
    tmp_path, monkeypatch
):
    package = write_fixture(tmp_path)
    config = ModelConfig(model=str(package), device="cpu", name="steps")
    loaded = []
    closed = []

    def bind(model):
        loaded.append(model)
        close = model.close

        def tracked_close():
            closed.append(model)
            close()

        monkeypatch.setattr(model, "close", tracked_close)
        if len(loaded) == 1:
            raise RuntimeError("step binding failed")
        return local_steps(model)

    runtime = Runtime(ServeConfig(models=(config,)), local_steps={"steps": bind})
    served = runtime.lookup(None)
    try:
        with pytest.raises(RuntimeError, match="step binding failed"):
            runtime.load()
        assert served.binding is served.model is served.scheduler is None
        assert not served.health.ready and closed == loaded
        runtime.load()
        assert served.health.ready and len(loaded) == 2
        assert loaded[0] is not loaded[1] and served.model is loaded[1]
        assert closed == loaded[:1]
    finally:
        assert not runtime.stop()
        assert not runtime.stop()
    assert closed == loaded


def test_unknown_local_steps_label_does_not_silently_select_default():
    config = ServeConfig(models=(ModelConfig(model="test", name="direct"),))
    with pytest.raises(ValueError, match="unknown model for local steps"):
        Runtime(config, local_steps={"typo": local_steps})


def test_scheduler_can_borrow_steps_without_replacing_the_binding(
    tmp_path, monkeypatch
):
    package = write_segment_extensions(write_qwen_fixture(tmp_path))
    runtime = start(package)
    try:
        served = runtime.lookup(None)
        original = served.scheduler._executor
        injected = planned_executor(original)
        body = {"state": STATE, "roles": ROLES, "questions": QUESTIONS}
        calls = []
        execute = injected.execute

        def dispatch(work):
            calls.append("batch")
            return execute(work)

        def unexpected(*args):
            pytest.fail("the original model entry was called")

        with monkeypatch.context() as patch:
            patch.setattr(served.scheduler, "_executor", injected)
            patch.setattr(injected, "execute", dispatch)
            patch.setattr(served.model, "run", unexpected)
            result = call(runtime, body)
            assert calls and list(result["answers"]) == list(QUESTIONS)
            assert served.binding.executor is original
        assert served.scheduler._executor is original
    finally:
        assert not runtime.stop()


def _run(model, items, planned):
    """Normalize each request-local state serial by first occurrence in this batch."""
    serials = dict.fromkeys(item.state.serial for item in items)
    order = {serial: index for index, serial in enumerate(serials)}
    trace = []

    def keys(values):
        return [order[key] if isinstance(key, int) else key for key in values]

    engine = model.engine_model
    identities = list(map(id, items))
    with pytest.MonkeyPatch.context() as patch:
        for name in ("branch", "branch_reads", "segments", "release"):
            call = getattr(engine, name)

            def record(arg, method=call, op=name):
                if op == "release":
                    trace.append((op, keys(arg)))
                else:
                    normalized = None if arg.keys is None else keys(arg.keys)
                    trace.append((op, replace(arg, keys=normalized)))
                return method(arg)

            patch.setattr(engine, name, record)
        result = run_planned(model, items) if planned else model.run(items)
    assert list(map(id, items)) == identities
    assert len(result) == len(items) and all(read is not None for read in result)
    return result, trace


def test_interleaved_requests_with_the_same_question_name(models):
    def run(model, planned):
        asked = {key: QUESTIONS[key] for key in ("topic", "urgent")}
        a, c = model.plan("Order placed.", asked).items
        (b,) = model.plan("Order cancelled.", {"topic": QUESTIONS["topic"]}).items
        reads, trace = _run(model, [a, b, c], planned)
        (call,) = trace
        assert call[0] == "branch"
        assert call[1].owners == [0, 0, 1]
        assert call[1].blocks == [a.block, c.block, b.block]
        # Keep a separate oracle for inverse order if the two paths share grouping.
        first, last, middle = model.run([a, c, b])
        assert reads == [first, middle, last]
        return reads, trace

    assert run(models[1], True) == run(models[0], False)


def test_first_state_larger_than_the_budget_stays_with_its_block(models, monkeypatch):
    def run(model, planned):
        monkeypatch.setattr(model, "forward_token_budget", lambda: 1)
        items = model.plan("An oversized state.", _asked(3)).items
        reads, trace = _run(model, items, planned)
        assert [op for op, _ in trace] == ["branch"] * len(items)
        key = 0 if model.engine_model.supports_segments else items[0].state.key
        assert [batch.keys for _, batch in trace] == [[key]] * len(items)
        return reads, trace

    assert run(models[1], True) == run(models[0], False)


@pytest.mark.parametrize("mixed", [False, True])
def test_extension_reads_and_release_order(models, mixed):
    questions = QUESTIONS if mixed else {"grounded": QUESTIONS["grounded"]}

    def run(model, planned):
        plan = _plan(model, questions)
        reads, trace = _run(model, plan.items, planned)
        assert any(
            item.pointer and read[1] is not None
            for item, read in zip(plan.items, reads, strict=True)
        )
        if model.segmented:
            calls = ["branch"] if mixed else []
            assert [op for op, _ in trace] == [*calls, "segments", "release"]
            roots = {item.state.serial for item in plan.items}
            assert trace[-1][1] == list(range(len(roots)))
        else:
            assert [op for op, _ in trace] == ["branch_reads"]
        body = model.finish_surface(plan, reads)
        assert list(body["answers"]) == list(questions)
        assert not any("error" in answer for answer in body["answers"].values())
        if mixed and model.segmented:
            # A core item and the first of verify's two branches share this state.
            pair = {key: QUESTIONS[key] for key in ("topic", "grounded")}
            items = _plan(model, pair).items
            assert len(items) == 3
            _, partial = _run(model, items[:2], planned)
            assert partial[-1] == ("release", [])
        return plain(reads), trace, body

    assert run(models[1], True) == run(models[0], False)


def test_invalid_question_has_no_device_row(models):
    questions = {
        "invalid": {"type": "choice", "instructions": "Which team?", "criteria": {}},
        "urgent": QUESTIONS["urgent"],
    }

    def run(model, planned):
        plan = _plan(model, questions)
        assert [item.question_id for item in plan.items] == ["urgent"]
        reads, trace = _run(model, plan.items, planned)
        body = model.finish_surface(plan, reads)
        assert list(body["answers"]) == ["invalid", "urgent"]
        assert body["answers"]["invalid"]["reason"] == "question_malformed"
        return body, trace

    assert run(models[1], True) == run(models[0], False)


@pytest.mark.parametrize("count", [128, 129, 127])
def test_question_list_boundary_and_set_expansion(models, monkeypatch, count):
    questions = _asked(count)
    if count == 127:
        questions["topics"] = {
            "type": "set",
            "instructions": "Which topics are mentioned?",
            "criteria": {"billing": None, "shipping": None},
        }

    def run(model, planned):
        # Check the actual layout without running attention on a 20k-token fixture.
        def branch(batch):
            return torch.zeros(len(batch.blocks), model.readout.shape[1])

        monkeypatch.setattr(model.engine_model, "branch", branch)
        plan = _plan(model, questions)
        reads, trace = _run(model, plan.items, planned)
        size = 128 if count == 128 else 129
        assert len(reads) == size
        groups = {item.state.serial for item in plan.items}
        assert len(groups) == (2 if size == 129 and model.lists_lines else 1)
        if count == 127:
            assert [item.question_id for item in plan.items[-2:]] == [
                "topics.billing",
                "topics.shipping",
            ]
        return reads, trace, model.finish_surface(plan, reads)

    assert run(models[1], True) == run(models[0], False)


@pytest.mark.skipif(not lanczos_available(), reason="MOBIUS images require Lanczos")
def test_a_box_keeps_all_four_readouts(tmp_path):
    package = write_extensions(write_fixture(tmp_path, vision=True), kinds=("box",))
    runtime = start(package)
    try:
        model = runtime.lookup(None).model
        body = image_body({"topic": QUESTIONS["topic"], **BOXES})
        request = SurfaceRequest("decisions", body, None, False, 0.0)
        plan = model.plan_surface("decisions", request)
        expected = model.run(plan.items)
        actual = run_planned(model, plan.items)
        assert [len(read) for read in actual[1:]] == [4, 4]
        assert plain(actual) == plain(expected)
        reference = model.finish_surface(plan, expected)
        assert model.finish_surface(plan, actual) == reference
    finally:
        runtime.stop()


def test_steps_run_without_the_original_request_list(models):
    baseline, model = models
    expected = baseline.run(_plan(baseline, QUESTIONS).items)
    items = _plan(model, QUESTIONS).items
    steps = list(model.forwards(items))
    items.clear()
    out = {}
    for step in steps:
        model.runner.run_into(step, out)
    assert sorted(out) == list(range(len(expected)))
    assert plain([out[i] for i in range(len(expected))]) == plain(expected)


def test_reject_extra_engine_rows_before_readout(models, monkeypatch):
    model = models[1]
    engine = model.engine_model
    items = _plan(model, QUESTIONS).items
    if model.segmented:
        segments = engine.segments

        def extra_segment(batch):
            rows = segments(batch)
            return [*rows, rows[-1]]

        monkeypatch.setattr(engine, "segments", extra_segment)
    else:
        branch_reads = engine.branch_reads

        def extra_block(batch):
            result = branch_reads(batch)
            return replace(result, blocks=torch.cat([result.blocks[:1], result.blocks]))

        monkeypatch.setattr(engine, "branch_reads", extra_block)
    with pytest.raises(ValueError, match="unexpected number of MOBIUS"):
        run_planned(model, items)


@pytest.mark.parametrize("fault", ["missing", "short", "extra"])
def test_pointer_readouts_match_each_state_or_segment(models, monkeypatch, fault):
    model = models[1]
    engine = model.engine_model
    items = _plan(model, {"grounded": QUESTIONS["grounded"]}).items
    (step,) = model.forwards(items)
    if model.segmented:
        index = next(text for item, _, text in step.reads if item.pointer)
        rows = engine.segments(step.batch)
    else:
        index = next(i for i, wanted in enumerate(step.batch.state_reads) if wanted)
        result = engine.branch_reads(step.batch)
        rows = result.states

    # Keep the outer list and every block intact. Only one pointer is wrong.
    original = rows[index]
    assert original.shape[0] > 0
    if fault == "missing":
        rows[index] = None
    elif fault == "short":
        rows[index] = original[:-1]
    else:
        rows[index] = torch.cat([original, original[:1]])
    if model.segmented:
        monkeypatch.setattr(engine, "segments", lambda batch: rows)
    else:
        monkeypatch.setattr(engine, "branch_reads", lambda batch: result)

    for run in (model.run, lambda batch: run_planned(model, batch)):
        with pytest.raises(ValueError, match="unexpected number of MOBIUS"):
            run(items)
