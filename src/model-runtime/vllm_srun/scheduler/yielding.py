"""Layer yields: a long forward lets waiting work run between its backbone layers.

The scheduler installs a hook around a batch of more tokens than
``EngineArgs.layer_yield_tokens``; a backbone that supports it calls
``between_layers`` after each layer, and the hook may run other batches there
before the forward continues. Pausing at a layer boundary leaves the forward's
answer unchanged: every layer still runs once, on the same inputs.

A forward that may yield runs eagerly, never from a captured graph (a
replay cannot stop between layers). Work the hook runs is ``suspended``: it
never yields itself, so pauses nest one level deep at most.
The hook lives in a thread-local, so it reaches the backbone on whichever
thread runs the forward.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager

# A hook takes the backbone's ``settle`` (it waits until the layers launched so far have run)
# and answers whether it ran other work.
Hook = Callable[[Callable[[], None] | None], bool]

__all__ = ["active", "between_layers", "paused", "suspended", "yielding"]

_local = threading.local()


def _hook() -> Hook | None:
    hook: Hook | None = getattr(_local, "hook", None)
    return hook


@contextmanager
def _installed(hook: Hook | None) -> Iterator[None]:
    outer = _hook()
    _local.hook = hook
    try:
        yield
    finally:
        _local.hook = outer


def yielding(hook: Hook) -> AbstractContextManager[None]:
    """Run the forwards inside the block with ``hook`` called between their layers."""
    return _installed(hook)


def suspended() -> AbstractContextManager[None]:
    """Run the forwards inside the block without yielding (the work a hook runs)."""
    return _installed(None)


def active() -> bool:
    """Whether a forward started now may yield between its layers."""
    return _hook() is not None


def between_layers(settle: Callable[[], None] | None = None) -> None:
    """Called by a backbone after a layer: let the installed hook run waiting work.

    ``settle`` waits for the layers already launched, so the hook can time the
    work it runs apart from them; None when nothing runs asynchronously.
    """
    hook = _hook()
    if hook is None:
        return
    settled = time.perf_counter()

    def settled_then_timed() -> None:
        nonlocal settled
        if settle is not None:
            settle()
        settled = time.perf_counter()

    if hook(settled_then_timed):
        _local.paused = paused() + time.perf_counter() - settled


def paused() -> float:
    """Seconds this thread's forwards spent running other work in their pauses.

    A forward subtracts the change over its run from its time to get its own.
    """
    seconds: float = getattr(_local, "paused", 0.0)
    return seconds
