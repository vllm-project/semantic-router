"""Planning borrows policy and the scheduler borrows execution for one load."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest
from vllm_srun.config import EngineArgs
from vllm_srun.execution.local import LocalExecutor, ManagedLocalExecutor
from vllm_srun.scheduler.batching import Batcher, SharedContext, SharePolicy
from vllm_srun.scheduler.scheduler import Scheduler

from .conftest import QUESTIONS, STATE, start_runtime


@pytest.mark.parametrize("cache", [0, 16])
def test_requests_only_borrow_the_frontend(qwen3_package, monkeypatch, cache):
    runtime = start_runtime(qwen3_package, result_cache_entries=cache)
    served = runtime.lookup(None)
    model = served.model
    # Expose no engine or execution methods. Allow one option on the new
    # frontend only, so accidentally reading the local model would reject it.
    frontend = SimpleNamespace(
        info=model.info,
        reads_assets=model.reads_assets,
        plans_run_forwards=model.plans_run_forwards,
        request_options=frozenset({"fixture"}),
        plan_surface=model.plan_surface,
        plan_cached_surface=model.plan_cached_surface,
        finish_surface=model.finish_surface,
        outcomes=model.outcomes,
        golden_values=model.golden_values,
    )
    served.binding = replace(served.binding, frontend=frontend)
    body = {
        "state": STATE,
        "questions": QUESTIONS,
        "options": {"fixture": True, "return_meta": True},
    }
    try:
        with monkeypatch.context() as patch:
            patch.setattr(served, "model", object())
            assert runtime.lookup(frontend.info.id) is served
            assert served.card([])["ready"]
            status, first = asyncio.run(runtime.call("decisions", body, size=1))
            assert status == 200 and first["meta"]["device"] == "cpu"
            status, second = asyncio.run(runtime.call("decisions", body, size=1))
            assert status == 200 and first["answers"] == second["answers"]
            bad = dict(body, options={"unknown": 1})
            assert asyncio.run(runtime.call("decisions", bad))[0] == 400
    finally:
        assert not runtime.stop()


def test_card_keeps_its_model_id_when_shutdown_detaches_the_binding(qwen3_package):
    runtime = start_runtime(qwen3_package)
    served = runtime.lookup(None)
    info = served.model.info

    class Frontend:
        @property
        def info(self):
            assert not runtime.stop()
            return info

    try:
        served.binding = replace(served.binding, frontend=Frontend())
        card = served.card([])
        assert served.binding is None
        assert card["id"] == info.id
        assert not card["ready"]
    finally:
        runtime.stop()


def test_finish_keeps_model_id_and_meta_during_shutdown(qwen3_package, monkeypatch):
    runtime = start_runtime(qwen3_package)
    served = runtime.lookup(None)
    info = served.model.info

    def outcomes(surface, body):
        assert not runtime.stop()
        return ()

    monkeypatch.setattr(served.model, "outcomes", outcomes)
    body = {"state": STATE, "questions": QUESTIONS, "options": {"return_meta": True}}
    try:
        status, response = asyncio.run(runtime.call("decisions", body, size=1))
        assert served.binding is None
        assert status == 200
        assert response["model"] == info.id
        assert response["meta"]["model_id"] == (info.repo or info.id)
        assert response["meta"]["device"] == "cpu"
    finally:
        runtime.stop()


class Policy:
    """Deliberately has neither an engine nor a run method."""

    device_thread = False
    batch_invariant = False
    shared_context_default = False
    packs_rows = False
    packs_merged_rows = False
    merges_shared_batches = False
    splits_forwards = False
    length_cut_tokens = None
    text_budget = 16
    prefix = 0

    def forward_token_budget(self):
        return 64

    def lane(self, item):
        return item.lane

    def coalesced_token_budget(self, lane="text"):
        return self.text_budget if lane == "text" else 16

    def shared_context(self, items, token_budget):
        return self.prefix

    def context_split(self, items, token_budget):
        return None

    def packing_key(self, item):
        return None

    def exact_batches(self, items):
        return [list(reversed(range(len(items))))]

    def calibration_items(self, rows, row_tokens):
        return None


def test_policy_only_scheduler_reads_live_budgets_and_preserves_row_order():
    policy = Policy()
    shared = SharedContext()
    assert shared.unavailable(policy, supports_shared_context=True) is None
    assert shared.unavailable(policy, supports_shared_context=False) is not None
    batcher = Batcher(EngineArgs(max_num_seqs=4), shared)
    batcher.bind(policy, shared_threshold=0)
    assert shared.threshold == 0
    seen = []

    class Executor:
        def run(self, batch, control):
            values = [item.ids[0] for item in batch.items]
            seen.append((batch.lane, values, batch.shared_prefix, batch.reference))
            return control.wrap(lambda: values)()

    items = [
        SimpleNamespace(ids=[i], lane="media" if i % 2 else "text") for i in range(4)
    ]
    scheduler = Scheduler(policy, batcher, executor=Executor())

    def submit(reference=False):
        seen.clear()
        future = scheduler.submit(items, deadline=None, reference=reference)
        assert future.result(timeout=5) == [0, 1, 2, 3]
        # Lanes can execute in either order as their measured costs change.
        return sorted(seen)

    scheduler.start()
    try:
        assert submit() == [
            ("media", [1, 3], 0, False),
            ("text", [0, 2], 0, False),
        ]
        policy.text_budget = 8
        assert submit() == [
            ("media", [1, 3], 0, False),
            ("text", [0], 0, False),
            ("text", [2], 0, False),
        ]
        policy.prefix = 1
        assert submit() == [("text", [0, 1, 2, 3], 1, False)]
        assert submit(reference=True) == [("text", [3, 2, 1, 0], 0, True)]
    finally:
        assert scheduler.stop()


def test_explicit_threshold_and_disabled_policy_override_engine_defaults():
    policy = Policy()
    sharing = SharedContext(SharePolicy(mode="off", min_shared_tokens=7))
    assert sharing.unavailable(policy, supports_shared_context=True) is not None
    sharing.bind(policy, shared_threshold=99)
    assert sharing.threshold == 7


def test_injected_executor_never_discovers_stop_points_on_the_policy():
    class PlanningOnly(Policy):
        @property
        def engine_model(self):
            pytest.fail("a policy cannot supply the executor's stop points")

    executor = SimpleNamespace(run=lambda batch, control: control.wrap(lambda: [7])())
    scheduler = Scheduler(PlanningOnly(), Batcher(EngineArgs()), executor=executor)
    scheduler.start()
    try:
        items = [SimpleNamespace(ids=[1], lane="text")]
        assert scheduler.submit(items, deadline=None).result(timeout=5) == [7]
    finally:
        assert scheduler.stop()


@pytest.mark.parametrize("explicit", [False, True])
def test_local_executor_installs_the_engines_stop_points_once(explicit):
    hooks = []
    layer = SimpleNamespace(register_forward_pre_hook=hooks.append)
    model = Policy()
    model.engine_model = SimpleNamespace(stop_points=lambda: [layer])
    executor = LocalExecutor(model, lambda work: work()) if explicit else None
    Scheduler(model, Batcher(EngineArgs()), executor=executor)
    assert len(hooks) == 1


def test_managed_executor_supplies_stop_points_once_and_shares_direct_callback():
    hooks = []
    calls = []

    class Managed(ManagedLocalExecutor):
        def stop_points(self):
            return [SimpleNamespace(register_forward_pre_hook=hooks.append)]

    def dispatch(work):
        calls.append("batch")
        return work()

    model = Policy()
    model.run = lambda items: [row.ids[0] for row in items]
    model.engine_model = SimpleNamespace(
        stop_points=lambda: pytest.fail("scheduler reached through the policy")
    )
    executor = Managed(
        model,
        dispatch=lambda work: pytest.fail("startup dispatch during a batch"),
        batch_dispatch=None,
        compare=lambda *args: True,
    )
    scheduler = Scheduler(model, Batcher(EngineArgs()), executor=executor)
    scheduler.execute = dispatch
    scheduler.start()
    try:
        assert scheduler.execute(lambda: 7) == 7
        items = [SimpleNamespace(ids=[42], lane="text")]
        result = scheduler.submit(items, deadline=None, reference=True)
        assert result.result(timeout=5) == [42]
        assert calls == ["batch", "batch"]
        assert len(hooks) == 1
    finally:
        assert scheduler.stop()
