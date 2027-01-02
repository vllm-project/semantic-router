"""Parent-side ownership of physical devices across private worker groups."""

from __future__ import annotations

import threading

_lock = threading.Lock()
_claimed: set[tuple[str, bytes]] = set()


class DeviceClaim:
    """Claim the whole replica or none. Hold through failure until all workers exit."""

    def __init__(self) -> None:
        self._keys: set[tuple[str, bytes]] = set()

    def acquire(
        self, kind: str, devices: tuple[int, ...], reports: list[tuple[int, ...]]
    ) -> None:
        keys = set()
        for ordinal, report in zip(devices, reports, strict=True):
            if not report or report[0] != ordinal or not any(report[1:]):
                raise ValueError("invalid physical device report")
            keys.add((kind, bytes(report[1:])))
        if not devices or len(keys) != len(devices):
            raise ValueError("expected distinct physical devices")
        with _lock:
            if self._keys or not _claimed.isdisjoint(keys):
                raise RuntimeError("device already held by a worker group")
            _claimed.update(keys)
            self._keys = keys

    def release(self) -> None:
        with _lock:
            _claimed.difference_update(self._keys)
            self._keys.clear()
