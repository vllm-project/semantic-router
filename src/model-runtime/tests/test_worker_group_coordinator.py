"""Inject phase failures without relying on OS timing or a live collective."""

import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
from vllm_srun.execution.coordinator import ReservationError, Work
from vllm_srun.execution.protocol import (
    Access,
    Frame,
    Phase,
    ProtocolError,
    RankStep,
    Refusal,
    RunFailure,
)
from vllm_srun.execution.steps import Step
from vllm_srun.execution.worker import Completion, Worker
from vllm_srun.supervision.group import recv_frame, send_frame

from .test_worker_group_gloo import group, pair_batch

CONTROL = SimpleNamespace(nested=False, wrap=lambda fn: fn)


class Runner:
    def __init__(self, rank, channel):
        self.capacity = 12 + rank
        self.rank = rank
        self.channel = channel

    def prepare(self, step):
        if self.channel.fault == "refuse" and self.rank == 1:
            return None
        return step

    def run(self, step, slots, state):
        if step.operation == 1:
            return Completion(feedback=5 if self.rank else None, state=5)
        if step.operation == 2:
            assert state == 5
        else:
            assert state is None and step.operation == 3
        rows = ((1, 22), (0, 11)) if self.rank else ()
        return Completion(rows)


class Members:
    def __init__(self, replica):
        self.replica = replica
        self.workers = [Worker(Runner(i, self), output=i == 1) for i in range(2)]
        self.fault = None
        self.trace = []

    def exchange(self, messages, deadline, *, discard):
        replies = []
        for rank, msg in enumerate(messages):
            cmd = Frame.decode(msg, self.replica, rank)
            phase = cmd.phase
            if not rank:
                self.trace.append((cmd.seq, phase, deadline))
            elif self.fault == "partial" and phase == Phase.RUN:
                raise BrokenPipeError("rank zero has already received RUN")
            reply = self.workers[rank].accept(cmd)
            if phase == Phase.RUN and self.fault == ("failure", rank):
                reply = replace(reply, data=RunFailure.MEMORY.value)
            if rank and phase == Phase.PREPARE and self.fault == "identity":
                reply = replace(reply, data=(1, 1, 88))
            if rank and phase == Phase.PREPARE and self.fault == "unknown_refusal":
                reply = replace(reply, data=(0, 99))
            if (
                rank
                and phase == Phase.RUN
                and self.fault == "slots"
                and len(reply.data) > 2
            ):
                reply = replace(reply, data=(0, 0, 0, 22, 1, 11))
            replies.append(reply.encode(self.replica, rank, reply=True))
        if phase == Phase.COMMIT:
            if self.fault == "ack":
                return replies[:1]
            if self.fault == "duplicate":
                return replies[:1] * 2
            if self.fault == "miss":
                self.workers[1].states.clear()
        return replies

    @property
    def phases(self):
        return [phase for _, phase, _ in self.trace]


@pytest.fixture
def simulated():
    owner = group()
    channel = Members(owner.replica)
    owner._control.channel = channel
    try:
        owner._control.start(100)
        owner.begin_traffic()
        yield owner, channel
    finally:
        owner.close(100)


def test_traffic_barrier_cannot_interrupt_reference_dispatch():
    owner = group()
    members = Members(owner.replica)
    owner._control.channel = members
    commit = owner._control._commit

    def interrupted_commit():
        with pytest.raises(RuntimeError, match="during dispatch"):
            owner.begin_traffic()
        commit()

    try:
        owner._control.start(100)
        owner._control._commit = interrupted_commit
        reference = replace(pair_batch(), reference=True)
        assert owner.run(reference, CONTROL) == [11, 22]
        assert Phase.TRAFFIC not in members.phases
        owner.begin_traffic()
        assert members.phases[-1] == Phase.TRAFFIC
    finally:
        owner.close(100)


def test_two_steps_confirm_before_feedback_and_clear(simulated):
    owner, members = simulated
    assert owner.run(pair_batch(), CONTROL) == [11, 22]
    assert members.phases == [
        Phase.START,
        Phase.TRAFFIC,
        Phase.PREPARE,
        Phase.RUN,
        Phase.COMMIT,
        Phase.PROBE,
        Phase.PREPARE,
        Phase.RUN,
        Phase.COMMIT,
        Phase.CLEAR,
    ]
    assert len({deadline for _, _, deadline in members.trace[5:9]}) == 1
    assert all(not w.states and w.pinned is None for w in members.workers)


@pytest.mark.parametrize("slots", [(0, 0), (2,), None])
def test_bad_host_slots_clear_committed_state_and_allow_retry(simulated, slots):
    owner, members = simulated
    default = owner._plan

    def plan(batch):
        seed = RankStep(1, ((9, 1),), 1, Access.SAVE, 7, 1)
        assert (yield Step(Work((seed, seed)), ())) == 5
        if slots is not None:
            yield Step(Work((seed, seed)), slots)

    owner._plan = plan
    with pytest.raises(ReservationError, match="execution plan"):
        owner.run(pair_batch(), CONTROL)
    assert members.phases[2:] == [Phase.PREPARE, Phase.RUN, Phase.COMMIT, Phase.CLEAR]
    assert all(not w.states and w.pinned is None for w in members.workers)
    owner._plan = default
    assert owner.run(pair_batch(), CONTROL) == [11, 22]


def test_bad_first_slot_cannot_mask_failed_clear(simulated, monkeypatch):
    owner, members = simulated

    def plan(batch):
        yield Step(Work(()), (-1,))

    def fail(messages, deadline, *, discard):
        assert Frame.decode(messages[0], owner.replica, 0).phase == Phase.CLEAR
        raise BrokenPipeError("lost CLEAR")

    owner._plan = plan
    monkeypatch.setattr(members, "exchange", fail)
    with pytest.raises(BrokenPipeError, match="lost CLEAR"):
        owner.run(pair_batch(), CONTROL)
    with pytest.raises(RuntimeError, match="failed"):
        owner.check_alive()


@pytest.mark.parametrize("units", [12, 13])
def test_one_miss_requires_common_recompute_and_new_capacity_check(simulated, units):
    owner, members = simulated
    default = owner._plan

    def plan(batch):
        original = default(batch)
        seed = next(original)
        feedback = yield seed
        step = original.send(feedback)
        fallback = tuple(RankStep(3, r.inputs, units) for r in step.payload.ranks)
        yield Step(Work(step.payload.ranks, fallback), step.slots)
        original.close()

    owner._plan = plan
    members.fault = "miss"
    if units == 13:
        with pytest.raises(ReservationError, match="PREPARE on rank 0") as error:
            owner.run(pair_batch(), CONTROL)
        assert error.value.exceeds_limit
        assert members.phases.count(Phase.RUN) == 1
        assert members.phases[-2:] == [Phase.ABORT, Phase.CLEAR]
    else:
        assert owner.run(pair_batch(), CONTROL) == [11, 22]
    probe = members.phases.index(Phase.PROBE)
    assert members.phases[probe + 1 : probe + 4] == [
        Phase.ABORT,
        Phase.DROP,
        Phase.PREPARE,
    ]
    assert members.trace[probe][0] + 2 == members.trace[probe + 3][0]
    assert all(not w.states and w.pinned is None for w in members.workers)
    owner.check_alive()


@pytest.mark.parametrize("fault", ["miss", "refuse"])
def test_acknowledged_abort_allows_later_request(simulated, fault):
    owner, members = simulated
    members.fault = fault
    with pytest.raises(ReservationError):
        owner.run(pair_batch(), CONTROL)
    assert Phase.ABORT in members.phases
    assert members.phases[-1] == Phase.CLEAR
    members.fault = None
    assert owner.run(pair_batch(), CONTROL) == [11, 22]


@pytest.mark.parametrize("decision", [False, Refusal.LIMIT])
@pytest.mark.parametrize("access", [Access.SAVE, Access.RELEASE])
def test_rank_refusal_releases_the_group_before_retry(simulated, decision, access):
    owner, members = simulated

    def admit(step, states):
        return decision if step.access == access else True

    members.workers[1].admits = admit
    with pytest.raises(ReservationError, match="PREPARE on rank 1") as error:
        owner.run(pair_batch(), CONTROL)
    assert error.value.exceeds_limit is (decision is Refusal.LIMIT)
    assert members.phases[-3:] == [Phase.PREPARE, Phase.ABORT, Phase.CLEAR]
    assert members.phases.count(Phase.RUN) == int(access == Access.RELEASE)
    for worker in members.workers:
        assert worker.pinned is worker.prepared is worker.pending is None
        assert not worker.states and not worker.slots
    members.workers[1].admits = None
    assert owner.run(pair_batch(), CONTROL) == [11, 22]


@pytest.mark.parametrize("rank", [0, 1])
def test_execution_breach_fences_group_without_commit(simulated, rank):
    owner, members = simulated
    members.fault = ("failure", rank)
    with pytest.raises(RuntimeError, match=f"RUN on rank {rank} .*memory"):
        owner.run(pair_batch(), CONTROL)
    assert members.phases[-1] == Phase.RUN
    with pytest.raises(RuntimeError):
        owner.check_alive()
    owner.publish_cache(lambda: pytest.fail("published after worker failure"))


def _blocked_forward(sock, replica, rank):
    command = Frame.decode(recv_frame(sock), replica, rank)
    if rank == 1:
        # A stale failure cannot take precedence over the current one.
        stale = Frame(command.seq, Phase.RUN, RunFailure.EXECUTION.value)
        failure = Frame(command.seq, Phase.RUN, RunFailure.MEMORY.value)
        send_frame(sock, stale.encode(replace(replica), rank, reply=True))
        send_frame(sock, failure.encode(replica, rank, reply=True))
    # Rank zero is waiting in a collective, rank one in communicator teardown.
    sock.recv(1)


def test_fatal_run_reply_does_not_wait_for_a_stalled_lower_rank():
    owner = group()
    deadline = time.monotonic() + 30
    try:
        replica = owner.replica
        owner._group.start(_blocked_forward, [(replica, 0), (replica, 1)], deadline)
        owner._control.deadline = deadline
        with pytest.raises(RuntimeError, match=r"RUN on rank 1 \(memory\)") as error:
            owner._control._frames(Phase.RUN)
        assert owner._group.failure is error.value
        with pytest.raises(RuntimeError, match="failed"):
            owner.check_alive()
    finally:
        owner.close(time.monotonic() + 10)
    assert not owner._group._children


def test_one_hard_limit_takes_precedence_over_temporary_pressure(simulated):
    owner, members = simulated
    members.workers[0].admits = lambda *_: Refusal.LIMIT
    members.workers[1].admits = lambda *_: False
    with pytest.raises(ReservationError, match="PREPARE on rank 0") as error:
        owner.run(pair_batch(), CONTROL)
    assert error.value.exceeds_limit
    assert Phase.RUN not in members.phases


def test_refusal_does_not_hide_an_invalid_peer_reply(simulated):
    owner, members = simulated
    members.workers[0].admits = lambda *_: Refusal.LIMIT
    members.fault = "unknown_refusal"
    with pytest.raises(ProtocolError, match="rank 1"):
        owner.run(pair_batch(), CONTROL)
    assert members.phases[-1] == Phase.PREPARE
    with pytest.raises(RuntimeError, match="failed"):
        owner.check_alive()


@pytest.mark.parametrize("overflow", ["inputs", "slots", "recompute"])
def test_frame_limit_declines_only_this_batch(simulated, overflow):
    owner, members = simulated
    default = owner._plan
    width = owner.max_batch_rows + 1
    expanded = tuple((i, 1) for i in range(width))
    count = width if overflow == "slots" else 1
    batch = replace(pair_batch(), items=[object() for _ in range(count)])

    def plan(batch):
        if overflow == "recompute":
            seed = RankStep(1, ((9, 1),), 1, Access.SAVE, 7, 1)
            yield Step(Work((seed, seed)), ())
        inputs = expanded if overflow == "inputs" else ((9, 1),)
        read = RankStep(2, inputs, 1, Access.RELEASE, 7, 1)
        fallback = RankStep(3, expanded, 1)
        yield Step(Work((read, read), (fallback, fallback)), tuple(range(count)))

    owner._plan = plan
    members.fault = "miss"
    with pytest.raises(ReservationError, match="frame row limit"):
        owner.run(batch, CONTROL)
    if overflow == "recompute":
        assert members.phases.count(Phase.RUN) == 1
        assert members.phases[-4:] == [
            Phase.PROBE,
            Phase.ABORT,
            Phase.DROP,
            Phase.CLEAR,
        ]
    else:
        assert members.phases == [Phase.START, Phase.TRAFFIC, Phase.CLEAR]
    assert all(not w.states and w.pinned is None for w in members.workers)
    owner._plan = default
    members.fault = None
    assert owner.run(pair_batch(), CONTROL) == [11, 22]


def test_oversized_plan_cannot_hide_malformed_rank(simulated):
    owner, members = simulated

    def plan(batch):
        rows = tuple((i, 1) for i in range(owner.max_batch_rows + 1))
        valid = RankStep(1, rows, 1)
        yield Step(Work((valid, replace(valid, units=0))), ())

    owner._plan = plan
    with pytest.raises(ValueError, match="invalid rank step"):
        owner.run(pair_batch(), CONTROL)
    assert members.phases == [Phase.START, Phase.TRAFFIC]
    with pytest.raises(RuntimeError, match="failed"):
        owner.check_alive()


@pytest.mark.parametrize(
    ("fault", "error", "last_phase"),
    [
        ("identity", ProtocolError, Phase.PREPARE),
        ("slots", ValueError, Phase.RUN),
        ("partial", BrokenPipeError, Phase.RUN),
        ("duplicate", ProtocolError, Phase.COMMIT),
        ("ack", ProtocolError, Phase.COMMIT),
    ],
)
def test_ambiguous_or_invalid_reply_fences_generation(
    simulated, fault, error, last_phase
):
    owner, members = simulated
    failures = []
    owner.set_failure_handler(failures.append)
    members.fault = fault
    with pytest.raises(error):
        owner.run(pair_batch(), CONTROL)
    assert members.phases[-1] == last_phase
    assert len(failures) == 1
    owner.publish_cache(lambda: pytest.fail("published failed batch"))
    with pytest.raises(RuntimeError, match="failed"):
        owner.run(pair_batch(), CONTROL)
    assert members.phases[-1] == last_phase


def test_different_row_order_rejected_before_compute(simulated):
    owner, members = simulated

    def reordered(batch):
        left = RankStep(1, ((9, 1), (3, 2)), 1, Access.NONE)
        right = replace(left, inputs=left.inputs[::-1])
        yield Step(Work((left, right)), (0, 1))

    owner._plan = reordered
    with pytest.raises(ProtocolError, match="incompatible"):
        owner.run(pair_batch(), CONTROL)
    assert Phase.RUN not in members.phases


def test_failure_fences_cache_before_notification_arrives(simulated, monkeypatch):
    owner, _ = simulated
    notices = []
    monkeypatch.setattr(owner._group, "_on_failure", notices.append)
    lost = RuntimeError("member exited")
    owner._group.fail(lost)
    owner.publish_cache(lambda: pytest.fail("late cache write"))
    with pytest.raises(RuntimeError) as exc:
        owner.check_alive()
    assert exc.value.__cause__ is lost
    assert notices == [lost]


@pytest.mark.parametrize("after", [Phase.RUN, Phase.COMMIT, Phase.CLEAR])
def test_failure_before_final_publish_suppresses_rows(simulated, after):
    owner, members = simulated
    exchange = members.exchange

    def fail_on_return(*args, **kwargs):
        replies = exchange(*args, **kwargs)
        if members.phases.count(Phase.RUN) == 2 and members.phases[-1] == after:
            owner._group.fail(RuntimeError("member exited"))
        return replies

    members.exchange = fail_on_return
    with pytest.raises(RuntimeError, match="failed"):
        owner.run(pair_batch(), CONTROL)
