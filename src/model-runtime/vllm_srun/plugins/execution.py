"""Reference execution scope, set inside the accelerator's execution thread."""

from collections.abc import Callable
from contextvars import ContextVar
from typing import TypeVar

_REFERENCE = ContextVar("vllm_srun_reference_execution", default=False)
_T = TypeVar("_T")


def is_reference() -> bool:
    """Whether this forward must retain the released reference implementation."""
    return _REFERENCE.get()


def run_reference(work: Callable[[], _T]) -> _T:
    """Run reference work without leaking its scope to the next device job."""
    token = _REFERENCE.set(True)
    try:
        return work()
    finally:
        _REFERENCE.reset(token)
