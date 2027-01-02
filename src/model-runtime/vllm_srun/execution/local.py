"""Execute a scheduled batch on an already loaded model."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar

from ..plugins.base import ItemT, LoadedModel, ResultT
from ..plugins.binding import ExecutionReport
from ..plugins.execution import BatchInput, RunControl

if TYPE_CHECKING:
    import torch

    from ..plugins.base import EngineModel
    from .planned import LocalSteps


T = TypeVar("T")


class _DeviceExecute(Protocol):
    def __call__(self, work: Callable[[], T], /) -> T: ...


class LocalExecutor(Generic[ItemT, ResultT]):
    """Borrow the model and its device callback for the scheduler's lifetime."""

    def __init__(
        self,
        model: LoadedModel[ItemT, ResultT],
        execute: _DeviceExecute,
        *,
        steps: LocalSteps[ItemT, ResultT, Any, Any] | None = None,
    ):
        if steps is not None and steps.model is not model:
            raise ValueError(
                "Local steps and executor must use the same model instance"
            )
        self._model = model
        self._steps = steps
        self.execute = execute

    @property
    def model(self) -> LoadedModel[ItemT, ResultT]:
        """The model whose execution methods this adapter calls."""
        return self._model

    def stop_points(self) -> Sequence[torch.nn.Module]:
        """Direct scheduler callers can supply a local model without an engine."""
        engine: EngineModel | None = getattr(self._model, "engine_model", None)
        return engine.stop_points() if engine is not None else ()

    def run(self, batch: BatchInput[ItemT], control: RunControl) -> list[ResultT]:
        if self._steps is not None:
            work = partial(self._steps.run, batch)
        elif batch.shared_prefix:
            work = partial(self._model.run_shared, batch.items, batch.shared_prefix)
        elif not batch.exact:
            work = partial(self._model.run_approximate, batch.items)
        else:
            work = partial(self._model.run, batch.items)
        watched = control.wrap(work)
        # A nested batch is already inside the paused forward's device callback.
        return watched() if control.nested else self.execute(watched)


def _inline(work: Callable[[], T]) -> T:
    return work()


class ManagedLocalExecutor(LocalExecutor[ItemT, ResultT]):
    """Own one local model. Startup work always uses the full device callback."""

    def __init__(
        self,
        model: LoadedModel[ItemT, ResultT],
        *,
        dispatch: _DeviceExecute,
        batch_dispatch: _DeviceExecute | None,
        compare: Callable[
            [
                list[ItemT],
                Callable[[list[ItemT]], list[ResultT]],
                Callable[[list[ItemT]], list[ResultT]],
            ],
            bool,
        ],
        steps: LocalSteps[ItemT, ResultT, Any, Any] | None = None,
    ):
        super().__init__(model, batch_dispatch or _inline, steps=steps)
        self._dispatch = dispatch
        self._compare = compare
        self._closed = False

    def start(
        self,
        *,
        engine: str,
        accelerator: str,
        device_label: str,
        accelerator_validated: bool,
        precision: str,
    ) -> ExecutionReport:
        return ExecutionReport(
            engine=engine,
            accelerator=accelerator,
            device_label=device_label,
            accelerator_validated=accelerator_validated,
            precision=precision,
            supports_shared_context=self.model.engine_model.supports_shared_context,
        )

    def _startup_forward(
        self, *, exact: bool
    ) -> Callable[[list[ItemT]], list[ResultT]]:
        """Probes and calibration run inside _dispatch, outside the scheduler."""
        steps = self._steps
        if steps is None:
            return self.model.run if exact else self.model.run_approximate

        def forward(items: list[ItemT]) -> list[ResultT]:
            return steps.run(
                BatchInput(
                    items, exact=exact, shared_prefix=0, lane="text", reference=False
                )
            )

        return forward

    def probe_invariance(self, items: list[ItemT]) -> bool:
        model = self.model
        model.batch_invariant = bool(items) and bool(
            self._dispatch(
                partial(
                    self._compare,
                    items,
                    self._startup_forward(exact=True),
                    self._startup_forward(exact=False),
                )
            )
        )
        return model.batch_invariant

    def invariant_gaps(self) -> tuple[str, ...]:
        return self.model.engine_model.invariant_gaps

    def shared_context_inputs(self) -> tuple[dict[str, Any], bool]:
        engine = self.model.engine_model
        spec = engine.spec
        return (spec.backbone.config if spec is not None else {}), engine.replays_graphs

    def approximate_kernels(self) -> bool:
        return self.model.engine_model.approximate_kernels

    def run_calibration(self, items: list[ItemT]) -> None:
        self._dispatch(partial(self._startup_forward(exact=False), items))

    def begin_traffic(self) -> None:
        self.model.engine_model.begin_traffic()

    def memory_bytes(self) -> int:
        return self.model.engine_model.memory_bytes()

    def close(self, deadline: float) -> None:
        """Shutdown is serialized. The plugin's synchronous close has no timeout."""
        if not self._closed:
            self._closed = True
            self.model.close()
