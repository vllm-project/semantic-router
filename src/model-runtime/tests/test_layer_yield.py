import threading
import time
import types
from functools import partial

import torch
from vllm_srun.config import EngineArgs
from vllm_srun.errors import RuntimeServiceError
from vllm_srun.plugins.base import DEADLINE
from vllm_srun.plugins.decisions import DecisionModel, RenderedItem
from vllm_srun.scheduler import scheduler as scheduler_module
from vllm_srun.scheduler import yielding
from vllm_srun.scheduler.batching import Batcher
from vllm_srun.scheduler.scheduler import Scheduler, SchedulerLimits
from vllm_srun.timing import RunTiming

LAYERS = 6


def item(name, length):
    return RenderedItem(
        name,
        "noul",
        list(range(length)),
        [length - 3, length - 2],
        length - 1,
        ["false", "true"],
        ["No", "Yes"],
    )


class OutOfMemoryError(RuntimeError):
    """Named as torch's, which the scheduler recognises by name."""


class DeviceLostError(RuntimeError):
    """A fault the test scheduler classes as the device's."""


class LayeredModel(DecisionModel):
    """Runs a ``long*`` row as LAYERS layers, calling ``yielding.between_layers`` between them.

    ``log`` records each forward's start and end, and whether it may yield;
    the first layer of a long forward waits for ``hold`` so a test can queue
    work behind it. ``slow`` rows take ``slow_s`` seconds; ``bad`` rows raise.
    """

    def __init__(self, layer_s=0.02, slow_s=0.0, settle_s=0.0):
        self.layer_s = layer_s
        self.slow_s = slow_s
        self.settle_s = settle_s
        self.log = []
        self.entered = threading.Event()
        self.hold = threading.Event()
        self.scheduler = None
        self.budget_fails = False
        self.forwards = []

    def plan(self, state, questions):
        raise NotImplementedError

    def forward_token_budget(self):
        if self.budget_fails:
            raise RuntimeError("no budget")

    def lane(self, item):
        return "media" if item.question_id.startswith("img") else "text"

    def run(self, items):
        names = [row.question_id for row in items]
        self.log.append(("start", names, yielding.active()))
        if any(name.startswith("bad") for name in names):
            raise RuntimeError("a nested batch failed")
        if any(name.startswith("oom") for name in names):
            raise OutOfMemoryError("out of device memory")
        if any(name.startswith("fault") for name in names):
            raise DeviceLostError("the device is gone")
        if any(name.startswith("long") for name in names):
            for layer in range(LAYERS):
                if layer == 0:
                    self.entered.set()
                    self.hold.wait(5)
                time.sleep(self.layer_s)
                if self.scheduler is not None:
                    self.forwards.append(self.scheduler.forward)
                if layer != LAYERS - 1:
                    yielding.between_layers(
                        partial(time.sleep, self.settle_s) if self.settle_s else None
                    )
        elif any(name.startswith("slow") for name in names):
            time.sleep(self.slow_s)
        self.log.append(("end", names))
        return [[0.0, float(len(row.ids))] for row in items]

    def answer(self, item, logits):
        return {}


def started(
    model, layer_yield_tokens, token_cost=1e-3, max_num_seqs=1, media_cost=None
):
    scheduler = Scheduler(
        model,
        Batcher(EngineArgs(max_num_seqs=max_num_seqs)),
        SchedulerLimits(batch_window_ms=0.0, layer_yield_tokens=layer_yield_tokens),
        device_fault=lambda error: isinstance(error, DeviceLostError),
    )
    scheduler.batcher.bind(model)
    scheduler._token_cost = {
        "text": token_cost,
        "media": token_cost if media_cost is None else media_cost,
    }
    model.scheduler = scheduler
    scheduler.start()
    return scheduler


def order(model):
    return [(event[0], event[1][0]) for event in model.log]


def test_a_long_forward_runs_waiting_requests_between_its_layers():
    # 64 tokens are above the limit and may yield; 8 are not.
    model = LayeredModel()
    scheduler = started(model, layer_yield_tokens=16)
    try:
        long = scheduler.submit([item("long", 64)], deadline=None)
        assert model.entered.wait(5)
        short = scheduler.submit([item("short", 8)], deadline=None)
        time.sleep(0.02)
        model.hold.set()
        assert short.result(timeout=5) == [[0.0, 8.0]]
        assert not long.done()
        assert long.result(timeout=5) == [[0.0, 64.0]]
        assert order(model) == [
            ("start", "long"),
            ("start", "short"),
            ("end", "short"),
            ("end", "long"),
        ]
        # The long forward may yield; the batch it runs inside never does.
        assert [event[2] for event in model.log if event[0] == "start"] == [True, False]
    finally:
        model.hold.set()
        scheduler.stop()


def test_off_by_default_a_long_forward_runs_to_its_end():
    model = LayeredModel()
    scheduler = started(model, layer_yield_tokens=0)
    try:
        long = scheduler.submit([item("long", 64)], deadline=None)
        assert model.entered.wait(5)
        short = scheduler.submit([item("short", 8)], deadline=None)
        model.hold.set()
        short.result(timeout=5)
        long.result(timeout=5)
        assert order(model) == [
            ("start", "long"),
            ("end", "long"),
            ("start", "short"),
            ("end", "short"),
        ]
        assert model.log[0][2] is False
    finally:
        model.hold.set()
        scheduler.stop()


def test_a_batch_within_the_limit_never_yields():
    model = LayeredModel()
    scheduler = started(model, layer_yield_tokens=64)
    try:
        long = scheduler.submit([item("long", 64)], deadline=None)
        assert model.entered.wait(5)
        model.hold.set()
        long.result(timeout=5)
        assert model.log[0][2] is False
    finally:
        model.hold.set()
        scheduler.stop()


def test_work_queued_after_the_forwards_expected_finish_waits_for_it():
    model = LayeredModel()
    # The long forward is expected to take 0.64 ms; a request queued 20 ms
    # later is expected to finish after it, so it does not overtake it.
    scheduler = started(model, layer_yield_tokens=16, token_cost=1e-5)
    try:
        long = scheduler.submit([item("long", 64)], deadline=None)
        assert model.entered.wait(5)
        time.sleep(0.02)
        late = scheduler.submit([item("late", 8)], deadline=None)
        model.hold.set()
        late.result(timeout=5)
        long.result(timeout=5)
        assert order(model)[:2] == [("start", "long"), ("end", "long")]
    finally:
        model.hold.set()
        scheduler.stop()


def test_a_paused_forward_never_runs_a_batch_that_would_yield():
    model = LayeredModel()
    scheduler = started(model, layer_yield_tokens=16)
    try:
        first = scheduler.submit([item("long-a", 64)], deadline=None)
        assert model.entered.wait(5)
        second = scheduler.submit([item("long-b", 64)], deadline=None)
        time.sleep(0.02)
        model.hold.set()
        first.result(timeout=5)
        second.result(timeout=5)
        assert order(model) == [
            ("start", "long-a"),
            ("end", "long-a"),
            ("start", "long-b"),
            ("end", "long-b"),
        ]
    finally:
        model.hold.set()
        scheduler.stop()


def test_strict_tail_cannot_overtake_its_first_pass_during_a_pause():
    model = LayeredModel()
    planned = []

    def split(items):
        planned.append(items[0].question_id)
        return [list(range(len(items)))[i : i + 8] for i in range(0, len(items), 8)]

    model.strict_batches = lambda items: items[0].question_id.startswith("img")
    model.exact_batches = split
    scheduler = started(model, layer_yield_tokens=16, max_num_seqs=8, token_cost=0.01)
    try:
        outer = scheduler.submit([item("long", 512)], deadline=None)
        assert model.entered.wait(5)
        # Eight rows exceed the yield limit but the last row fits in a pause.
        rows = [item(f"img{i}", 8) for i in range(9)]
        image = scheduler.submit(rows, deadline=None)
        other = scheduler.submit([item("img-next", 88)], deadline=None)
        short = scheduler.submit([item("short", 8)], deadline=None)
        model.hold.set()
        for future in (outer, image, other, short):
            future.result(timeout=5)
        assert [names for event, names, *_ in model.log if event == "start"] == [
            ["long"],
            ["short"],
            [f"img{i}" for i in range(8)],
            ["img8"],
            ["img-next"],
        ]
        # Even a single strict batch stays planned when the worker resumes.
        assert planned == ["img0", "img-next"]
    finally:
        model.hold.set()
        scheduler.stop()


def test_an_unrelated_boolean_plugin_attribute_does_not_enable_strict_batches():
    model = LayeredModel()
    model.strict_batches = True
    model.device_thread = False
    scheduler = Scheduler(model, Batcher(EngineArgs(max_num_seqs=1)))
    scheduler.batcher.bind(model)
    (future,) = scheduler.run_now(
        [[item("a", 8), item("b", 8)]], deadlines=[None]
    )
    assert future.result(timeout=5) == [[0.0, 8.0], [0.0, 8.0]]


def test_a_turn_runs_its_small_batches_and_leaves_its_large_ones_queued():
    model = LayeredModel()
    scheduler = started(model, layer_yield_tokens=16, max_num_seqs=256)
    try:
        long = scheduler.submit([item("long", 64)], deadline=None)
        assert model.entered.wait(5)
        # Planned together, the two lanes form one turn: an 8-token text batch
        # that may overtake, and a 48-token media batch that may not.
        image = scheduler.submit([item("img", 48)], deadline=None)
        short = scheduler.submit([item("short", 8)], deadline=None)
        time.sleep(0.02)
        model.hold.set()
        short.result(timeout=5)
        image.result(timeout=5)
        long.result(timeout=5)
        assert order(model) == [
            ("start", "long"),
            ("start", "short"),
            ("end", "short"),
            ("end", "long"),
            ("start", "img"),
            ("end", "img"),
        ]
    finally:
        model.hold.set()
        scheduler.stop()


def test_time_spent_on_nested_work_is_not_the_forwards_own(monkeypatch):
    monkeypatch.setattr(scheduler_module, "COST_SMOOTHING", 1.0)
    model = LayeredModel(layer_s=0.01, slow_s=0.3)
    scheduler = started(model, layer_yield_tokens=16)
    try:
        timing = RunTiming()
        (long,) = scheduler.submit_group(
            [[item("long", 64)]], deadlines=[None], timing=timing
        )
        assert model.entered.wait(5)
        slow = scheduler.submit([item("slow", 8)], deadline=None)
        time.sleep(0.02)
        model.hold.set()
        slow.result(timeout=5)
        long.result(timeout=5)
        assert order(model)[1] == ("start", "slow")
        # The long forward's own time is its layers (~0.06 s), not the nested 0.3 s:
        # it is what its group's timing records and what the lane's token cost learns.
        assert timing.forward < 0.2
        assert scheduler._token_cost["text"] < 0.2 / 64
    finally:
        model.hold.set()
        scheduler.stop()


def test_a_resumed_forward_is_timed_afresh_for_the_watchdog():
    model = LayeredModel(layer_s=0.01, slow_s=0.1)
    scheduler = started(model, layer_yield_tokens=16)
    try:
        long = scheduler.submit([item("long", 64)], deadline=None)
        assert model.entered.wait(5)
        slow = scheduler.submit([item("slow", 8)], deadline=None)
        time.sleep(0.02)
        model.hold.set()
        slow.result(timeout=5)
        long.result(timeout=5)
        forwards = model.forwards
        assert all(forward is not None and forward.rows == 1 for forward in forwards)
        assert forwards[0].started < forwards[-1].started
        assert scheduler.forward is None
    finally:
        model.hold.set()
        scheduler.stop()


def test_a_failed_nested_batch_fails_only_its_own_request():
    model = LayeredModel()
    scheduler = started(model, layer_yield_tokens=16)
    try:
        long = scheduler.submit([item("long", 64)], deadline=None)
        assert model.entered.wait(5)
        bad = scheduler.submit([item("bad", 8)], deadline=None)
        time.sleep(0.02)
        model.hold.set()
        error = bad.exception(timeout=5)
        assert isinstance(error, RuntimeError)
        assert long.result(timeout=5) == [[0.0, 64.0]]
        assert scheduler.failure is None
        assert order(model)[1] == ("start", "bad")
    finally:
        model.hold.set()
        scheduler.stop()


def test_a_nested_batch_out_of_memory_is_overloaded_and_ends_the_pauses():
    model = LayeredModel()
    scheduler = started(model, layer_yield_tokens=16)
    try:
        long = scheduler.submit([item("long", 64)], deadline=None)
        assert model.entered.wait(5)
        oom = scheduler.submit([item("oom", 8)], deadline=None)
        time.sleep(0.02)
        model.hold.set()
        error = oom.exception(timeout=5)
        # Alone the request would fit: it is retried, not refused as too large.
        assert isinstance(error, RuntimeServiceError) and error.code == "overloaded"
        after = scheduler.submit([item("after", 8)], deadline=None)
        assert long.result(timeout=5) == [[0.0, 64.0]]
        after.result(timeout=5)
        assert order(model) == [
            ("start", "long"),
            ("start", "oom"),
            ("end", "long"),
            ("start", "after"),
            ("end", "after"),
        ]
    finally:
        model.hold.set()
        scheduler.stop()


def test_a_turns_batch_overtakes_only_when_its_own_jobs_are_expected_first():
    model = LayeredModel()
    # 12 media tokens at 1 s each are expected long after the paused forward.
    scheduler = started(model, layer_yield_tokens=16, max_num_seqs=256, media_cost=1.0)
    try:
        long = scheduler.submit([item("long", 64)], deadline=None)
        assert model.entered.wait(5)
        short = scheduler.submit([item("short", 4)], deadline=None)
        image = scheduler.submit([item("img", 12)], deadline=None)
        time.sleep(0.02)
        model.hold.set()
        short.result(timeout=5)
        image.result(timeout=5)
        long.result(timeout=5)
        assert order(model)[:4] == [
            ("start", "long"),
            ("start", "short"),
            ("end", "short"),
            ("end", "long"),
        ]
    finally:
        model.hold.set()
        scheduler.stop()


def test_each_batch_of_a_turn_checks_its_deadline_when_it_starts():
    model = LayeredModel(slow_s=0.3)
    # One job, two lanes: its text batch pauses for a slow request, after
    # which the job's deadline has passed before its media batch starts.
    scheduler = started(model, layer_yield_tokens=16, max_num_seqs=256, media_cost=1e-2)
    try:
        both = scheduler.submit(
            [item("long", 64), item("img", 8)], deadline=time.monotonic() + 0.15
        )
        assert model.entered.wait(5)
        slow = scheduler.submit([item("slow", 8)], deadline=None)
        time.sleep(0.02)
        model.hold.set()
        slow.result(timeout=5)
        assert both.result(timeout=5) is DEADLINE
        assert ("start", "img") not in order(model)
    finally:
        model.hold.set()
        scheduler.stop()


def test_after_a_nested_out_of_memory_the_turns_other_batches_wait():
    model = LayeredModel()
    scheduler = started(model, layer_yield_tokens=16, max_num_seqs=256)
    try:
        long = scheduler.submit([item("long", 64)], deadline=None)
        assert model.entered.wait(5)
        oom = scheduler.submit([item("oom", 4)], deadline=None)
        image = scheduler.submit([item("img", 8)], deadline=None)
        time.sleep(0.02)
        model.hold.set()
        assert oom.exception(timeout=5) is not None
        image.result(timeout=5)
        long.result(timeout=5)
        assert order(model) == [
            ("start", "long"),
            ("start", "oom"),
            ("end", "long"),
            ("start", "img"),
            ("end", "img"),
        ]
    finally:
        model.hold.set()
        scheduler.stop()


def test_paused_counts_the_work_a_pause_ran_after_settling():
    def hook(settle, ran):
        settle()
        if ran:
            time.sleep(0.03)
        return ran

    before = yielding.paused()
    with yielding.yielding(lambda settle: hook(settle, False)):
        yielding.between_layers(lambda: time.sleep(0.03))
    assert yielding.paused() == before
    with yielding.yielding(lambda settle: hook(settle, True)):
        # The settle is the forward's own layers, not the pause's work.
        yielding.between_layers(lambda: time.sleep(0.2))
    assert 0.03 <= yielding.paused() - before < 0.2


def test_a_lane_batch_is_overtaken_up_to_its_own_jobs_expected_finish():
    model = LayeredModel()
    scheduler = started(model, layer_yield_tokens=16, max_num_seqs=256)
    try:
        # One turn: a 4-token media job, expected at once and run first, then
        # a 64-token text job expected 64 ms after it arrived.
        image, long = scheduler.submit_group(
            [[item("img", 4)], [item("long", 64)]], deadlines=[None, None]
        )
        assert model.entered.wait(5)
        time.sleep(0.01)
        short = scheduler.submit([item("short", 8)], deadline=None)
        time.sleep(0.02)
        model.hold.set()
        image.result(timeout=5)
        short.result(timeout=5)
        long.result(timeout=5)
        assert order(model)[2:6] == [
            ("start", "long"),
            ("start", "short"),
            ("end", "short"),
            ("end", "long"),
        ]
    finally:
        model.hold.set()
        scheduler.stop()


def test_requests_that_wait_out_a_paused_forward_still_share_a_forward():
    model = LayeredModel()
    # The long forward is expected within 0.64 ms: what arrives later waits for it.
    scheduler = started(model, layer_yield_tokens=16, token_cost=1e-5, max_num_seqs=256)
    try:
        long = scheduler.submit([item("long", 64)], deadline=None)
        assert model.entered.wait(5)
        model.hold.set()
        time.sleep(0.01)
        first = scheduler.submit([item("first", 8)], deadline=None)
        time.sleep(0.05)
        second = scheduler.submit([item("second", 8)], deadline=None)
        long.result(timeout=5)
        first.result(timeout=5)
        second.result(timeout=5)
        assert [event for event in model.log if event[0] == "start"][1][1] == [
            "first",
            "second",
        ]
    finally:
        model.hold.set()
        scheduler.stop()


def test_a_pause_whose_work_expired_meanwhile_is_not_a_yield():
    # The forward's launched layers take 50 ms to settle; the waiting request's
    # deadline passes meanwhile, so nothing runs inside the pause.
    model = LayeredModel(settle_s=0.05)
    scheduler = started(model, layer_yield_tokens=16)
    events = []
    observe = scheduler.observe
    scheduler.observe = lambda event, data: (events.append(event), observe(event, data))
    try:
        long = scheduler.submit([item("long", 64)], deadline=None)
        assert model.entered.wait(5)
        late = scheduler.submit([item("late", 8)], deadline=time.monotonic() + 0.03)
        model.hold.set()
        assert late.result(timeout=5) is DEADLINE
        long.result(timeout=5)
        assert "yield" not in events
        assert [event[1] for event in model.log if event[0] == "start"] == [["long"]]
        # Nothing ran beside it, so the watchdog keeps timing the same forward.
        assert all(forward is model.forwards[0] for forward in model.forwards)
    finally:
        model.hold.set()
        scheduler.stop()


def test_a_device_fault_inside_a_pause_ends_the_paused_forward():
    model = LayeredModel()
    scheduler = started(model, layer_yield_tokens=16)
    try:
        long = scheduler.submit([item("long", 64)], deadline=None)
        assert model.entered.wait(5)
        fault = scheduler.submit([item("fault", 8)], deadline=None)
        time.sleep(0.02)
        model.hold.set()
        assert isinstance(fault.exception(timeout=5), DeviceLostError)
        assert isinstance(long.exception(timeout=5), DeviceLostError)
        assert isinstance(scheduler.failure, DeviceLostError)
        assert ("end", "long") not in order(model)
    finally:
        model.hold.set()
        scheduler.stop()


def test_a_pause_starts_no_more_work_once_the_scheduler_stops():
    model = LayeredModel(slow_s=0.2)
    scheduler = started(model, layer_yield_tokens=16)
    try:
        long = scheduler.submit([item("long", 64)], deadline=None)
        assert model.entered.wait(5)
        slow = scheduler.submit([item("slow", 8)], deadline=None)
        after = scheduler.submit([item("after", 8)], deadline=None)
        time.sleep(0.02)
        model.hold.set()
        time.sleep(0.1)  # the slow request runs inside the pause
        scheduler.stop(0)
        slow.result(timeout=5)
        long.result(timeout=5)
        assert after.exception(timeout=5) is not None
        assert ("start", "after") not in order(model)
    finally:
        model.hold.set()
        scheduler.stop()


def test_a_pause_that_fails_to_plan_fails_the_worker_as_planning_does():
    model = LayeredModel()
    scheduler = started(model, layer_yield_tokens=16)
    try:
        long = scheduler.submit([item("long", 64)], deadline=None)
        assert model.entered.wait(5)
        model.budget_fails = True
        short = scheduler.submit([item("short", 8)], deadline=None)
        time.sleep(0.02)
        model.hold.set()
        assert str(short.exception(timeout=5)) == "no budget"
        assert str(long.exception(timeout=5)) == "no budget"
        assert str(scheduler.failure) == "no budget"
    finally:
        model.hold.set()
        scheduler.stop()


class StopPoint(torch.nn.Module):
    """A layer of ``StoppableModel``: records the row that ran it; a short row's first calls ``reached``."""

    def __init__(self, owner, index):
        super().__init__()
        self.owner, self.index = owner, index

    def forward(self, name):
        self.owner.ran.append((name, self.index))
        if self.index == 0 and name.startswith("short") and self.owner.reached:
            self.owner.reached()
        return name


class StoppableModel(LayeredModel):
    """Every row runs LAYERS torch layers, which its engine declares as stop points; a long row pauses between them."""

    def __init__(self):
        super().__init__()
        self.ran = []
        self.reached = None
        self.layers = torch.nn.ModuleList(StopPoint(self, i) for i in range(LAYERS))
        self.engine_model = types.SimpleNamespace(stop_points=lambda: self.layers)

    def run(self, items):
        names = [row.question_id for row in items]
        long = names[0].startswith("long")
        self.log.append(("start", names, yielding.active()))
        for index, layer in enumerate(self.layers):
            if long and index == 0:
                self.entered.set()
                self.hold.wait(5)
            layer(names[0])
            if long and index != LAYERS - 1:
                yielding.between_layers()
        self.log.append(("end", names))
        return [[0.0, float(len(row.ids))] for row in items]

    def layers_of(self, name):
        return [index for row, index in self.ran if row == name]


def test_a_paused_forward_whose_jobs_left_stops_after_the_work_it_ran():
    model = StoppableModel()
    scheduler = started(model, layer_yield_tokens=16)
    try:
        long = scheduler.submit([item("long", 64)], deadline=None)
        assert model.entered.wait(5)
        short = scheduler.submit([item("short", 8)], deadline=None)
        time.sleep(0.02)
        # The long request's client leaves while its forward is paused.
        model.reached = long.cancel
        model.hold.set()
        # The batch the pause ran still has a job that wants it.
        assert short.result(timeout=5) == [[0.0, 8.0]]
        after = scheduler.submit([item("after", 8)], deadline=None)
        assert after.result(timeout=5) == [[0.0, 8.0]]
        assert long.cancelled()
        assert model.layers_of("short") == list(range(LAYERS))
        assert model.layers_of("long") == [0]
        assert scheduler.failure is None
    finally:
        model.hold.set()
        scheduler.stop()


def test_a_batch_run_in_a_pause_stops_on_its_own_jobs_and_the_forward_runs_on():
    model = StoppableModel()
    scheduler = started(model, layer_yield_tokens=16)
    try:
        long = scheduler.submit([item("long", 64)], deadline=None)
        assert model.entered.wait(5)
        short = scheduler.submit([item("short", 8)], deadline=None)
        time.sleep(0.02)
        # The short request's client leaves during the batch the pause runs.
        model.reached = short.cancel
        model.hold.set()
        assert long.result(timeout=5) == [[0.0, 64.0]]
        assert short.cancelled()
        assert model.layers_of("short") == [0]
        assert model.layers_of("long") == list(range(LAYERS))
        assert scheduler.failure is None
    finally:
        model.hold.set()
        scheduler.stop()


def test_a_forward_stopped_at_its_deadline_records_its_own_time():
    model = StoppableModel()
    scheduler = started(model, layer_yield_tokens=16)
    try:
        timing = RunTiming()
        deadline = time.monotonic() + 0.5
        (long,) = scheduler.submit_group(
            [[item("long", 64)]], deadlines=[deadline], timing=timing
        )
        assert model.entered.wait(5)
        short = scheduler.submit([item("short", 8)], deadline=None)
        time.sleep(0.02)
        # The long request's deadline passes while its forward is paused.
        model.reached = lambda: time.sleep(max(0.0, deadline - time.monotonic()) + 0.05)
        model.hold.set()
        assert short.result(timeout=5) == [[0.0, 8.0]]
        assert long.result(timeout=5) is DEADLINE
        assert model.layers_of("long") == [0]
        # Its time is its one layer, not the pause it waited through.
        assert 0.0 < timing.forward < 0.3
    finally:
        model.hold.set()
        scheduler.stop()
