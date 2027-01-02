"""Bounded model data uses the same worker lifecycle as integer examples."""

import struct
from dataclasses import replace

import pytest
from vllm_srun.distributed.topology import Replica
from vllm_srun.execution.coordinator import Coordinator, ReservationError, Work
from vllm_srun.execution.payload import pack_rows
from vllm_srun.execution.protocol import (
    MAX_PAYLOAD,
    MAX_ROWS,
    Access,
    Frame,
    Phase,
    ProtocolError,
    RankStep,
    stale,
)
from vllm_srun.execution.steps import Step
from vllm_srun.execution.worker import Completion
from vllm_srun.supervision.group import MAX_FRAME

from .test_worker_group_coordinator import Members

STEP = RankStep(4, ((31, 0), (17, 1)), 2, payload=b"\x00input", width=2)
SLOTS = (1, 0)
ROWS = ((1, (0.25, -1.5)), (0, (2.0, 0.0)))


def test_preparation_stays_within_transport_limit_and_checks_length():
    group = Replica(7, 2, 1)
    slots = tuple(range(MAX_ROWS))
    step = replace(
        STEP, inputs=tuple((i, 0) for i in slots), payload=bytes(MAX_PAYLOAD)
    )
    frame = Frame(11, Phase.PREPARE, step.pack(slots), step.payload)
    raw = frame.encode(group, 1)
    assert len(raw) <= MAX_FRAME
    decoded = Frame.decode(raw, group, 1)
    assert RankStep.unpack(decoded.data, decoded.payload) == (step, slots)
    with pytest.raises(ProtocolError):
        RankStep.unpack(decoded.data)
    for bad in (raw[:-1], raw + b"x", b"\x01" + raw[1:]):
        with pytest.raises(ProtocolError):
            Frame.decode(bad, group, 1)


def test_readout_cannot_arrive_from_another_rank_or_generation():
    group = Replica(7, 2, 1)
    words, data = pack_rows(ROWS, SLOTS, 2)
    assert data == struct.pack("!4f", 0.25, -1.5, 2.0, 0.0)
    frame = Frame(2, Phase.RUN, (0, 0, *words), data)
    raw = frame.encode(group, 1, reply=True)
    assert stale(raw, Replica(7, 2, 1))
    assert not stale(raw[:-1], Replica(7, 2, 1))
    with pytest.raises(ProtocolError):
        frame.encode(group, 0, reply=True)
    with pytest.raises(ProtocolError):
        frame.encode(group, 1)
    with pytest.raises(ProtocolError):
        replace(frame, phase=Phase.COMMIT).encode(group, 1, reply=True)


@pytest.mark.parametrize(
    "bad",
    [1, (2.0,), (1, 2), (1.0, float("inf")), (1.0, 1e55), (1.0, float("nan"))],
)
def test_wrong_vector_or_out_of_range_values_are_rejected(bad):
    with pytest.raises(ProtocolError):
        pack_rows(((0, bad),), (0,), 2)


@pytest.mark.parametrize(
    "step",
    [
        replace(STEP, width=0),
        replace(STEP, width=-1),
        replace(STEP, width=True),
        replace(STEP, payload=b""),
        replace(STEP, payload=bytearray(b"x")),
    ],
)
def test_vector_descriptor_is_explicit(step):
    with pytest.raises(ValueError):
        step.pack(SLOTS)


@pytest.fixture
def simulated():
    replica = Replica(7, 2, 1)
    members = Members(replica)
    coordinator = Coordinator(replica, members, 15)
    coordinator.start(100)
    members.workers[0].runner.run = lambda *_: Completion()

    def output(step, slots, state):
        assert step == STEP and slots == SLOTS
        return Completion(rows=ROWS, feedback=0)

    members.workers[1].runner.run = output
    return coordinator, members


def plan(left=STEP, right=STEP):
    feedback = yield Step(Work((left, right)), SLOTS)
    assert feedback == 0


def test_vector_rows_restore_input_order_after_commit(simulated):
    coordinator, members = simulated
    assert coordinator.execute(2, plan()) == [(2.0, 0.0), (0.25, -1.5)]
    assert members.phases[-3:] == [Phase.RUN, Phase.COMMIT, Phase.CLEAR]


@pytest.mark.parametrize(
    "other", [replace(STEP, width=3), replace(STEP, payload=b"other")]
)
def test_mismatched_input_or_shape_never_reaches_prepare(simulated, other):
    coordinator, members = simulated
    with pytest.raises(ProtocolError, match="incompatible"):
        coordinator.execute(2, plan(right=other))
    assert members.phases == [Phase.START]


@pytest.mark.parametrize(
    "large",
    [
        replace(STEP, payload=bytes(MAX_PAYLOAD + 1)),
        replace(STEP, width=MAX_PAYLOAD // 8 + 1),
    ],
)
def test_oversize_input_or_result_declines_only_the_batch(simulated, large):
    coordinator, members = simulated
    with pytest.raises(ReservationError, match="payload budget"):
        coordinator.execute(2, plan(large, large))
    assert members.phases == [Phase.START, Phase.CLEAR]
    assert coordinator.execute(2, plan()) == [(2.0, 0.0), (0.25, -1.5)]


@pytest.mark.parametrize(("key", "version"), [(8, 2), (7, 1)])
def test_rebuilt_prefix_needs_same_key_and_new_version(simulated, key, version):
    coordinator, members = simulated

    def missing():
        read = replace(STEP, access=Access.READ, key=7, version=1)
        retry = replace(STEP, access=Access.SAVE, key=key, version=version)
        yield Step(Work((read, read), (retry, retry)), SLOTS)

    with pytest.raises(ProtocolError, match="replacement state"):
        coordinator.execute(2, missing())
    assert Phase.DROP not in members.phases and Phase.RUN not in members.phases


def test_missing_state_cannot_switch_readout_type(simulated):
    coordinator, members = simulated

    def missing():
        read = replace(STEP, access=Access.READ, key=7, version=1)
        retry = replace(STEP, payload=b"", width=0)
        yield Step(Work((read, read), (retry, retry)), SLOTS)

    with pytest.raises(ProtocolError, match="result shape"):
        coordinator.execute(2, missing())
    assert Phase.RUN not in members.phases


@pytest.mark.parametrize("inputs", [((17, 0), (31, 1)), ((31, 0), (99, 1))])
def test_recomputation_preserves_logical_rows_across_all_ranks(simulated, inputs):
    coordinator, members = simulated

    def missing():
        read = replace(STEP, access=Access.READ, key=7, version=1)
        retry = replace(STEP, inputs=inputs)
        yield Step(Work((read, read), (retry, retry)), SLOTS)

    with pytest.raises(ProtocolError, match="logical rows"):
        coordinator.execute(2, missing())
    assert Phase.PREPARE not in members.phases and Phase.RUN not in members.phases


@pytest.mark.parametrize("damage", ["truncate", "nan", "slots"])
def test_malformed_result_cannot_commit(simulated, damage):
    coordinator, members = simulated
    exchange = members.exchange

    def corrupt(*args, **kwargs):
        replies = exchange(*args, **kwargs)
        if members.phases[-1] == Phase.RUN:
            frame = Frame.decode(replies[1], members.replica, 1, reply=True)
            if damage == "truncate":
                frame = replace(frame, payload=frame.payload[:-1])
            elif damage == "nan":
                frame = replace(frame, payload=struct.pack("!4f", *[float("nan")] * 4))
            else:
                frame = replace(frame, data=(*frame.data[:-2], 0, 1))
            replies[1] = frame.encode(members.replica, 1, reply=True)
        return replies

    members.exchange = corrupt
    with pytest.raises(ProtocolError):
        coordinator.execute(2, plan())
    assert members.phases[-1] == Phase.RUN
