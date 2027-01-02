"""Exercise supervision independently of the model and collective backend."""

import multiprocessing
import os
import signal
import socket
import struct
import threading
import time

import pytest
from vllm_srun.supervision import group
from vllm_srun.supervision.group import (
    MAX_FRAME,
    GroupSupervisor,
    recv_frame,
    send_frame,
)


def _deadline():
    return time.monotonic() + 30


def _echo(sock, label):
    while True:
        try:
            msg = recv_frame(sock)
        except EOFError:
            return
        if msg == b"stall":
            send_frame(sock, b"stalled")
            time.sleep(60)
            return
        if msg == b"stale":
            send_frame(sock, b"old")
        send_frame(sock, label + msg)


def test_reject_large_or_incomplete_frames_before_accepting_a_reply():
    tx, rx = socket.socketpair()
    with tx, rx:
        with pytest.raises(ValueError, match="too large"):
            send_frame(tx, b"a" * (MAX_FRAME + 1))
        tx.sendall(struct.pack("!I", MAX_FRAME + 1))
        with pytest.raises(ValueError, match="too large"):
            recv_frame(rx, _deadline())
        tx.sendall(struct.pack("!I", MAX_FRAME) + b"truncated")
        tx.shutdown(socket.SHUT_WR)
        with pytest.raises(EOFError):
            recv_frame(rx, _deadline())


def test_fresh_channels_order_replies_and_discard_stale_frames():
    failures = []
    supervisor = GroupSupervisor(failures.append)
    try:
        supervisor.start(_echo, [(b"A",), (b"B",)], _deadline())
        assert supervisor.exchange(
            [b"stale", b"next"],
            _deadline(),
            discard=lambda rank, data: rank == 0 and data == b"old",
        ) == [b"Astale", b"Bnext"]
    finally:
        supervisor.close(_deadline())
        supervisor.close(_deadline())
    assert not failures


@pytest.mark.parametrize("partial", [b"\0", struct.pack("!I", 2) + b"x"])
def test_partial_reply_never_blocks_a_ready_peer(partial):
    left, a = socket.socketpair()
    right, b = socket.socketpair()

    def inspect(rank, data):
        assert (rank, data) == (1, b"error")
        raise RuntimeError("peer failed")

    with left, a, right, b:
        a.sendall(partial)
        send_frame(b, b"error")
        with pytest.raises(RuntimeError, match="peer failed"):
            group._replies([left, right], time.monotonic() + 2, inspect)


def test_idle_death_notifies_once_and_shutdown_can_retry():
    entered = threading.Event()
    release = threading.Event()
    failures = []

    def notify(error):
        failures.append(error)
        entered.set()
        release.wait(30)

    supervisor = GroupSupervisor(notify)
    try:
        supervisor.start(_echo, [(b"",)], _deadline())
        assert supervisor.exchange([b"ready"], _deadline()) == [b"ready"]
        os.kill(supervisor.pids[0], signal.SIGKILL)
        assert entered.wait(30)
        with pytest.raises(RuntimeError, match="failed"):
            supervisor.exchange([b"new"], _deadline())
        supervisor.fail(RuntimeError("later failure"))
        with pytest.raises(TimeoutError):
            supervisor.close(time.monotonic())
    finally:
        release.set()
        supervisor.close(_deadline())
    assert len(failures) == 1 and "worker 0" in str(failures[0])


def test_failure_interrupts_a_send_to_a_stalled_worker(monkeypatch):
    failures = []
    supervisor = GroupSupervisor(failures.append)
    sending = threading.Event()
    errors = []

    def signal_send(sock, data):
        sending.set()
        send_frame(sock, data)

    def attempt():
        try:
            supervisor.exchange([b"x" * MAX_FRAME], _deadline())
        except Exception as exc:
            errors.append(exc)

    try:
        supervisor.start(_echo, [(b"",)], _deadline())
        assert supervisor.exchange([b"stall"], _deadline()) == [b"stalled"]
        supervisor._channels[0].setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        monkeypatch.setattr(group, "send_frame", signal_send)
        thread = threading.Thread(target=attempt, daemon=True)
        thread.start()
        assert sending.wait(10)
        error = RuntimeError("peer lost")
        supervisor.fail(error)
        thread.join(5)
        assert not thread.is_alive()
        assert len(errors) == 1 and failures == [error]
    finally:
        supervisor.close(_deadline())


def test_reply_deadline_is_fatal():
    failures = []
    supervisor = GroupSupervisor(failures.append)
    try:
        supervisor.start(_echo, [(b"",)], _deadline())
        assert supervisor.exchange([b"stall"], _deadline()) == [b"stalled"]
        with pytest.raises(TimeoutError):
            supervisor.exchange([b"no reply"], time.monotonic() + 0.1)
        assert len(failures) == 1 and isinstance(failures[0], TimeoutError)
    finally:
        supervisor.close(_deadline())


def _in_collective(sock, probe):
    recv_frame(sock)
    probe.sendall(b"x")
    send_frame(sock, b"entered")
    time.sleep(60)


def _exit_during_collective(probe, abrupt):
    supervisor = GroupSupervisor(lambda _: None)
    supervisor.start(_in_collective, [(probe,)], _deadline())
    assert supervisor.exchange([b"run"], _deadline()) == [b"entered"]
    if abrupt:
        os._exit(0)


@pytest.mark.parametrize("abrupt", [False, True])
def test_parent_death_stops_worker_even_outside_command_loop(abrupt):
    # Only the launcher and its worker inherit the other endpoint. EOF after
    # the handshake proves the worker exited without polling its group socket.
    peer, probe = socket.socketpair()
    with probe, peer:
        probe.settimeout(30)
        launcher = multiprocessing.get_context("spawn").Process(
            target=_exit_during_collective, args=(peer, abrupt)
        )
        launcher.start()
        peer.close()
        try:
            assert probe.recv(1) == b"x"
            launcher.join(30)
            assert launcher.exitcode == 0
            assert probe.recv(1) == b""
        finally:
            if launcher.is_alive():
                launcher.kill()
                launcher.join(10)
            launcher.close()
