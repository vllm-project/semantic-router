"""Execute a scheduled batch on an already loaded model."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Generic, Protocol, TypeVar

from ..plugins.base import ItemT, LoadedModel, ResultT
from ..plugins.execution import BatchInput, RunControl


T = TypeVar("T")


class _DeviceExecute(Protocol):
    def __call__(self, work: Callable[[], T], /) -> T: ...


class LocalExecutor(Generic[ItemT, ResultT]):
    """Borrow the model and its device callback for the scheduler's lifetime."""

    def __init__(
        self,
        model: LoadedModel[ItemT, ResultT],
        execute: _DeviceExecute,
    ):
        self._model = model
        self.execute = execute

    @property
    def model(self) -> LoadedModel[ItemT, ResultT]:
        """The model whose execution methods this adapter calls."""
        return self._model

    def run(self, batch: BatchInput[ItemT], control: RunControl) -> list[ResultT]:
        if batch.shared_prefix:
            work = partial(self._model.run_shared, batch.items, batch.shared_prefix)
        elif not batch.exact:
            work = partial(self._model.run_approximate, batch.items)
        else:
            work = partial(self._model.run, batch.items)
        watched = control.wrap(work)
        # A nested batch is already inside the paused forward's device callback.
        return watched() if control.nested else self.execute(watched)
