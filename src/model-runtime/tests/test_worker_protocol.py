"""Exercise the wire format and one worker without spawning processes."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
from vllm_srun.distributed.topology import MAX_WORKERS, Replica
from vllm_srun.execution import worker as worker_module
from vllm_srun.execution.protocol import (
    MAX_ROWS,
    Access,
    Frame,
    Phase,
    ProtocolError,
    RankStep,
    RunFailure,
    stale,
)
from vllm_srun.execution.worker import Completion, Worker

STEP = RankStep(1, ((91, 3), (86, -2)), units=9)
SAVE = replace(STEP, access=Access.SAVE, key=7, version=3)
KEY = (SAVE.key, SAVE.version)


@pytest.mark.parametrize(
    "membership",
    [(-1, 2, 1), (0, 0, 0), (0, MAX_WORKERS + 1, 0), (0, 2, 2), (0, 2, True)],
)
def test_invalid_replica_membership(membership):
    with pytest.raises(ValueError):
        Replica(*membership)


def test_reply_is_bound_to_generation_direction_and_peer():
    group = Replica(4, 2, 1)
    frame = Frame(8, Phase.RUN, (-(1 << 63), (1 << 63) - 1))
    raw = frame.encode(group, 0, reply=True)
    assert Frame.decode(raw, group, 0, reply=True) == frame
    assert not stale(raw, group)
    successor = Replica(4, 2, 1)
    assert stale(raw, successor)
    assert not stale(raw[:-1], successor)
    assert not stale(frame.encode(group, 0), successor)
    assert not stale(raw, Replica(5, 2, 1))
    for replica, rank, reply in (
        (successor, 0, True),
        (group, False, True),
        (group, 1, True),
        (group, 0, False),
        (Replica(5, 2, 1), 0, True),
    ):
        with pytest.raises(ProtocolError):
            Frame.decode(raw, replica, rank, reply=reply)


def test_bad_header_phase_or_payload_length_is_rejected():
    group = Replica(4, 2, 1)
    raw = Frame(1, Phase.CLEAR).encode(group, 1)
    # The phase byte immediately precedes the final four-byte word count.
    unknown_phase = raw[:-5] + b"\x7f" + raw[-4:]
    for bad in (raw[:3], raw + b"x", b"\x00" + raw[1:], unknown_phase):
        with pytest.raises(ProtocolError):
            Frame.decode(bad, group, 1)
    data = Frame(1, Phase.PROBE, KEY).encode(group, 1)
    with pytest.raises(ProtocolError):
        Frame.decode(data[:-1], group, 1)


@pytest.mark.parametrize(
    ("frame", "rank"),
    [
        (Frame(1, Phase.RUN), 2),
        (Frame(1, Phase.RUN), True),
        (Frame(True, Phase.RUN), 1),
        (Frame(1, 133), 1),
        (Frame(1, Phase.RUN, (True,)), 1),
        (Frame(1, Phase.RUN, (1 << 63,)), 1),
        (Frame(1, Phase.RUN, (0,) * 65536), 1),
    ],
)
def test_frame_rejects_invalid_identity_or_words(frame, rank):
    with pytest.raises(ProtocolError):
        frame.encode(Replica(4, 2, 1), rank)


def test_rank_step_keeps_materialized_row_ids_separate_from_result_slots():
    words = SAVE.pack((1, 0))
    assert RankStep.unpack(words) == (SAVE, (1, 0))
    assert SAVE.rows == (91, 86)
    for slots in ((-1,), (0, 0)):
        with pytest.raises(ValueError):
            SAVE.pack(slots)
    for step in (
        replace(SAVE, key=0),
        replace(STEP, version=1),
        replace(STEP, inputs=((2, 1), (2, 3))),
    ):
        with pytest.raises(ValueError):
            step.pack(())
    for bad in (
        words[:3],
        words[:-1],
        (*words[:2], 99, *words[3:]),
        (*words[:7], 0, 0, *words[9:]),
        (*words[:-2], 91, -2),
    ):
        with pytest.raises(ProtocolError):
            RankStep.unpack(bad)


def test_largest_step_round_trips_and_oversized_wire_data_stays_invalid():
    replica = Replica(4, 2, 1)
    slots = tuple(range(MAX_ROWS))
    step = replace(STEP, inputs=tuple((i, -i) for i in slots))
    raw = Frame(1, Phase.PREPARE, step.pack(slots)).encode(replica, 0)
    assert RankStep.unpack(Frame.decode(raw, replica, 0).data) == (step, slots)
    with pytest.raises(ValueError, match="frame row limit"):
        step.pack((*slots, MAX_ROWS))
    data = step.pack(slots)
    with pytest.raises(ProtocolError, match="invalid preparation length"):
        RankStep.unpack((*data[:6], MAX_ROWS + 1, *data[7:], MAX_ROWS))


def _worker(*, output=True):
    runner = SimpleNamespace(capacity=12, prepare=lambda step: step)
    worker = Worker(runner, output=output)
    assert worker.accept(Frame(0, Phase.START)) == Frame(0, Phase.START, (12,))
    return worker


def _save(worker):
    marker = object()
    worker.runner.run = lambda *_: Completion(state=marker)
    ready = worker.accept(Frame(1, Phase.PREPARE, SAVE.pack(())))
    assert ready.data == (1, 9, 91, 86)
    worker.accept(Frame(1, Phase.RUN))
    assert not worker.states
    worker.accept(Frame(1, Phase.COMMIT))
    assert worker.states == {KEY: marker}
    assert worker.pending is None
    return marker


def test_a_worker_requires_a_single_handshake_before_accepting_commands():
    worker = Worker(SimpleNamespace(capacity=12), output=False)
    with pytest.raises(ProtocolError):
        worker.accept(Frame(0, Phase.TRAFFIC))
    worker = _worker()
    with pytest.raises(ProtocolError):
        worker.accept(Frame(1, Phase.START))


def test_only_committed_versions_are_visible_and_release_requires_commit():
    worker = _worker()
    marker = _save(worker)
    assert worker.accept(Frame(2, Phase.PROBE, (7, 4))).data == (0,)
    worker.accept(Frame(2, Phase.ABORT))
    assert worker.pinned is None

    def run(step, slots, state):
        assert state is marker
        assert slots == (1, 0)
        return Completion(rows=((1, 22), (0, 11)), feedback=0)

    worker.runner.run = run
    for seq, access in ((3, Access.READ), (4, Access.RELEASE)):
        assert worker.accept(Frame(seq, Phase.PROBE, KEY)).data == (1,)
        read = replace(SAVE, access=access)
        worker.accept(Frame(seq, Phase.PREPARE, read.pack((1, 0))))
        result = worker.accept(Frame(seq, Phase.RUN))
        assert result.data == (1, 0, 1, 22, 0, 11)
        assert worker.states == {KEY: marker}
        worker.accept(Frame(seq, Phase.COMMIT))
        assert worker.pinned is worker.prepared is None
    assert not worker.states


def test_abort_and_clear_release_distinct_resources():
    worker = _worker()
    marker = _save(worker)
    read = replace(SAVE, access=Access.READ)
    worker.accept(Frame(2, Phase.PROBE, KEY))
    worker.accept(Frame(2, Phase.PREPARE, read.pack((0,))))
    worker.accept(Frame(2, Phase.ABORT))
    assert worker.pinned is worker.prepared is None
    assert worker.slots == ()
    assert worker.states == {KEY: marker}
    worker.accept(Frame(3, Phase.CLEAR))
    assert not worker.states
    worker.accept(Frame(4, Phase.TRAFFIC))


def test_pinned_version_cannot_be_swapped_for_a_different_one():
    worker = _worker()
    marker = _save(worker)
    assert worker.accept(Frame(2, Phase.PROBE, (7, 4))).data == (0,)
    read = replace(SAVE, access=Access.READ)
    with pytest.raises(ProtocolError):
        worker.accept(Frame(2, Phase.PREPARE, read.pack(())))
    assert worker.states == {KEY: marker}


@pytest.mark.parametrize("capacity", [True, False])
def test_refused_preparation_can_be_aborted_and_retried(capacity):
    worker = _worker()
    if not capacity:
        worker.runner.prepare = lambda step: None
    step = replace(STEP, units=13 if capacity else 9)
    assert worker.accept(Frame(1, Phase.PREPARE, step.pack(()))).data == (0,)
    assert worker.prepared is None
    worker.accept(Frame(1, Phase.ABORT))
    worker.runner.prepare = lambda step: step
    assert worker.accept(Frame(2, Phase.PREPARE, STEP.pack(()))).data[0] == 1


@pytest.mark.parametrize("invalid", [0, 1, None, (0, 1)])
def test_invalid_admission_decision_never_runs(invalid):
    worker = _worker()
    worker.admits = lambda *_: invalid
    with pytest.raises(ProtocolError, match="invalid PREPARE admission decision"):
        worker.accept(Frame(1, Phase.PREPARE, STEP.pack(())))
    assert worker.prepared is None


def test_refused_work_cannot_run():
    worker = _worker()
    large = replace(STEP, units=13)
    assert worker.accept(Frame(1, Phase.PREPARE, large.pack(()))).data == (0,)
    with pytest.raises(ProtocolError):
        worker.accept(Frame(1, Phase.RUN))


def test_worker_failure_identifies_rank_and_phase_without_input(monkeypatch):
    replica = Replica(4, 2, 1)
    commands = iter(
        [
            Frame(0, Phase.START),
            Frame(1, Phase.PREPARE, STEP.pack(())),
            Frame(1, Phase.RUN),
        ]
    )
    monkeypatch.setattr(worker_module, "cpu_group", lambda *_: nullcontext())
    replies = []
    monkeypatch.setattr(worker_module, "send_frame", lambda _, raw: replies.append(raw))
    monkeypatch.setattr(
        worker_module, "recv_frame", lambda _: next(commands).encode(replica, 1)
    )

    def fail(*_):
        raise MemoryError("private input")

    runner = SimpleNamespace(capacity=12, prepare=lambda step: step, run=fail)
    with pytest.raises(RuntimeError, match="RUN on rank 1") as error:
        worker_module.worker_main(None, replica, 1, "", 1, lambda *_: runner)
    assert "MemoryError" in str(error.value) and "private input" not in str(error.value)
    assert error.value.__suppress_context__
    assert Frame.decode(replies[-1], replica, 1, reply=True) == Frame(
        1, Phase.RUN, RunFailure.MEMORY.value
    )


def test_reordered_materialized_rows_rejected_before_run():
    worker = _worker()
    worker.runner.prepare = lambda step: replace(step, inputs=step.inputs[::-1])
    with pytest.raises(ProtocolError):
        worker.accept(Frame(1, Phase.PREPARE, STEP.pack((1, 0))))


@pytest.mark.parametrize(
    "invalid",
    [
        Frame(1, Phase.RUN),
        Frame(3, Phase.CLEAR),
        Frame(2, Phase.TRAFFIC),
        Frame(2, Phase.RUN),
        Frame(2, Phase.COMMIT),
        Frame(2, Phase.PROBE, (7,)),
        Frame(2, Phase.PROBE, (7, 0)),
        Frame(2, Phase.PREPARE, SAVE.pack(())),
        Frame(2, Phase.PREPARE, replace(SAVE, access=Access.READ).pack(())),
    ],
)
def test_committed_state_cannot_be_overwritten_or_read_without_pinning(invalid):
    worker = _worker()
    marker = _save(worker)
    with pytest.raises(ProtocolError):
        worker.accept(invalid)
    assert worker.states == {KEY: marker}


@pytest.mark.parametrize("phase", [Phase.ABORT, Phase.CLEAR, Phase.RUN, Phase.PROBE])
def test_run_cannot_be_replayed_aborted_or_cleared_before_commit(phase):
    worker = _worker()
    worker.runner.run = lambda *_: Completion(state=object())
    worker.accept(Frame(1, Phase.PREPARE, SAVE.pack(())))
    worker.accept(Frame(1, Phase.RUN))
    with pytest.raises(ProtocolError):
        worker.accept(Frame(1, phase))
    assert not worker.states


@pytest.mark.parametrize(
    ("output", "step", "result"),
    [
        (False, STEP, Completion(rows=((0, 1),))),
        (False, STEP, Completion(feedback=0)),
        (True, STEP, Completion(state=1)),
        (True, SAVE, Completion()),
        (True, STEP, Completion(rows=((0,), (11, 1, 22)))),
    ],
)
def test_invalid_completion_is_never_committed(output, step, result):
    worker = _worker(output=output)
    worker.runner.run = lambda *_: result
    worker.accept(Frame(1, Phase.PREPARE, step.pack((0, 1))))
    with pytest.raises(ProtocolError):
        worker.accept(Frame(1, Phase.RUN))
    assert not worker.states
