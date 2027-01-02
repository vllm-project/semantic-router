"""Bounded byte transport and process lifetime for one worker generation."""

from __future__ import annotations

import logging
import multiprocessing
import os
import selectors
import socket
import struct
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from multiprocessing.connection import wait
from multiprocessing.process import BaseProcess
from typing import Any

MAX_FRAME = 1 << 20
_SIZE = struct.Struct("!I")


def _remaining(deadline: float) -> float:
    budget = deadline - time.monotonic()
    if budget <= 0:
        raise TimeoutError("worker group deadline expired")
    return budget


def _read(sock: socket.socket, size: int, deadline: float | None) -> bytes:
    data = bytearray(size)
    view = memoryview(data)
    while view:
        if deadline is not None:
            sock.settimeout(_remaining(deadline))
        count = sock.recv_into(view)
        if not count:
            raise EOFError("worker channel closed")
        view = view[count:]
    return bytes(data)


def _frame_size(header: bytes | bytearray) -> int:
    (size,) = _SIZE.unpack(header)
    if size > MAX_FRAME:
        raise ValueError("worker frame too large")
    return int(size)


def recv_frame(sock: socket.socket, deadline: float | None = None) -> bytes:
    """Check the length before allocating. Partial reads consume the same budget."""
    size = _frame_size(_read(sock, _SIZE.size, deadline))
    return _read(sock, size, deadline)


def send_frame(sock: socket.socket, data: bytes) -> None:
    if len(data) > MAX_FRAME:
        raise ValueError("worker frame too large")
    sock.sendall(_SIZE.pack(len(data)) + data)


def _replies(
    channels: list[socket.socket],
    deadline: float,
    discard: Callable[[int, bytes], bool] | None,
) -> list[bytes]:
    """Observe failed peers even if another rank stalls halfway through a frame."""
    replies = [b""] * len(channels)
    buffers = [bytearray() for _ in channels]
    ends = [_SIZE.size] * len(channels)
    with selectors.DefaultSelector() as poll:
        for rank, channel in enumerate(channels):
            channel.setblocking(False)
            poll.register(channel, selectors.EVENT_READ, rank)
        while poll.get_map():
            for key, _ in poll.select(_remaining(deadline)):
                rank = key.data
                channel, data = channels[rank], buffers[rank]
                try:
                    chunk = channel.recv(ends[rank] - len(data))
                except BlockingIOError:
                    continue
                if not chunk:
                    raise EOFError("worker channel closed")
                data.extend(chunk)
                if len(data) == _SIZE.size:
                    ends[rank] += _frame_size(data)
                if len(data) < ends[rank]:
                    continue
                reply = bytes(data[_SIZE.size :])
                data.clear()
                if discard is not None and discard(rank, reply):
                    ends[rank] = _SIZE.size
                    continue
                replies[rank] = reply
                poll.unregister(channel)
    return replies


def _watch_parent(sentinel: int) -> None:
    # A worker blocked in a collective cannot read EOF on its command channel.
    wait([sentinel])
    os._exit(1)


def _run(
    sock: socket.socket, target: Callable[..., None], args: tuple[Any, ...]
) -> None:
    parent = multiprocessing.parent_process()
    if parent is None:
        raise RuntimeError("worker requires a parent")
    with sock:
        threading.Thread(
            target=_watch_parent, args=(parent.sentinel,), daemon=True
        ).start()
        target(sock, *args)


class GroupSupervisor:
    """One coordinator owns start, exchange and close. Anyone may report failure."""

    def __init__(self, on_failure: Callable[[Exception], None]) -> None:
        self._on_failure = on_failure
        self._lock = threading.Lock()
        self._close_deadline: float | None = None
        self._failure: Exception | None = None
        self._channels: list[socket.socket] = []
        self._children: list[BaseProcess] = []
        self._watch: threading.Thread | None = None
        self._reader, self._wake = socket.socketpair()
        self._pids: tuple[int, ...] = ()

    @property
    def pids(self) -> tuple[int, ...]:
        return self._pids

    @property
    def failure(self) -> Exception | None:
        with self._lock:
            return self._failure

    def publish_if_live(self, write: Callable[[], None]) -> None:
        """Serialize a bounded in-memory cache write with failure registration."""
        with self._lock:
            if self._failure is None and self._close_deadline is None:
                write()

    def check_alive(self) -> None:
        with self._lock:
            if self._failure is not None:
                raise RuntimeError("worker group failed") from self._failure
            if self._close_deadline is not None:
                raise RuntimeError("worker group closed")

    def start(
        self,
        target: Callable[..., None],
        args: list[tuple[Any, ...]],
        deadline: float,
    ) -> None:
        self.check_alive()
        if self._watch is not None or not args:
            raise RuntimeError("expected a fresh group and at least one worker")
        ctx = multiprocessing.get_context("spawn")
        try:
            for rank, entry in enumerate(args):
                self.check_alive()
                _remaining(deadline)
                channel, peer = socket.socketpair()
                self._channels.append(channel)
                with peer:
                    child = ctx.Process(
                        target=_run,
                        args=(peer, target, entry),
                        name=f"worker-{rank}",
                        daemon=True,
                    )
                    child.start()
                    self._children.append(child)
            self._pids = tuple(p.pid for p in self._children if p.pid is not None)
            self.check_alive()
            _remaining(deadline)
            watch = threading.Thread(
                target=self._monitor, name="vllm-srun-group-monitor", daemon=True
            )
            watch.start()
            self._watch = watch
        except BaseException as exc:
            self.fail(
                exc if isinstance(exc, Exception) else RuntimeError("startup cancelled")
            )
            self._reap(deadline)
            raise

    def exchange(
        self,
        messages: list[bytes],
        deadline: float,
        *,
        discard: Callable[[int, bytes], bool] | None = None,
    ) -> list[bytes]:
        """Each rank has its own channel. A send or reply failure fences all ranks."""
        self.check_alive()
        try:
            if self._watch is None or len(messages) != len(self._channels):
                raise ValueError("expected one message per active worker")
            for channel, data in zip(self._channels, messages, strict=True):
                # Socket timeout mode uses nonblocking I/O. sendall accounts for
                # the whole frame, including retries when the peer stops reading.
                channel.settimeout(_remaining(deadline))
                send_frame(channel, data)
            replies = _replies(self._channels, deadline, discard)
            _remaining(deadline)
            self.check_alive()
            return replies
        except Exception as exc:
            self.fail(exc)
            raise

    def _interrupt(self) -> None:
        # Closing an fd alone need not interrupt a concurrent send or recv.
        for channel in [*self._channels, self._wake]:
            with suppress(OSError):
                channel.shutdown(socket.SHUT_RDWR)

    def fail(self, error: Exception) -> None:
        with self._lock:
            if self._close_deadline is not None or self._failure is not None:
                return
            self._failure = error
            self._interrupt()
        try:
            self._on_failure(error)
        except Exception:
            logging.getLogger(__name__).exception("worker failure notification failed")

    def _monitor(self) -> None:
        try:
            sentinels = [p.sentinel for p in self._children]
            ready = wait([self._reader, *sentinels])
            for rank, sentinel in enumerate(sentinels):
                if sentinel in ready:
                    self.fail(RuntimeError(f"worker {rank} exited"))
                    break
        except Exception as exc:
            self.fail(exc)
        finally:
            # Let shutdown interrupt all blocked I/O before closing descriptors.
            # Even an expired close must drive escalation without another caller.
            with self._lock:
                deadline = self._close_deadline
            self._reap(time.monotonic() + 10 if deadline is None else deadline)

    def _join(self, deadline: float) -> None:
        pending = []
        for child in self._children:
            child.join(max(0.0, deadline - time.monotonic()))
            if child.is_alive():
                pending.append(child)
            else:
                child.close()
        self._children = pending

    def _reap(self, deadline: float) -> None:
        for channel in [self._reader, self._wake, *self._channels]:
            channel.close()
        # Reserve part of the common deadline for escalation. Keep handles to
        # unconfirmed children so close can retry instead of permitting reuse.
        if self._failure is None:
            now = time.monotonic()
            self._join(min(now + 5, (now + deadline) / 2))
        for child in self._children:
            child.terminate()
        now = time.monotonic()
        self._join(min(now + 1, (now + deadline) / 2))
        for child in self._children:
            child.kill()
        self._join(deadline)

    def close(self, deadline: float) -> None:
        with self._lock:
            if self._close_deadline is None:
                self._close_deadline = deadline
                if self._failure is None:
                    self._interrupt()
        if self._watch is not None:
            self._watch.join(max(0.0, deadline - time.monotonic()))
            if self._watch.is_alive():
                raise TimeoutError("worker group monitor did not stop")
        self._reap(deadline)
        if self._children:
            raise TimeoutError("worker processes did not exit")
