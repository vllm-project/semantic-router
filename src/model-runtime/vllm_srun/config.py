"""Every engine-mode option in one typed object.

``ServeConfig`` holds the process options. A process serves one or more
models, each described by a ``ModelConfig``. ``EngineArgs`` are the engine
arguments of one served model: the process's, unless its ``ModelConfig``
sets its own.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

DEFAULT_PORT = 8100
# libgomp's spin count for a process with an ONNX Runtime model on the CPU:
# PyTorch's idle OpenMP threads spin that long after a native forward, and
# libgomp's default (300,000) spins long enough to slow an ONNX Runtime run
# that follows on the same cores.
ONNX_RUNTIME_SPIN_COUNT = "10000"
DTYPES = ("auto", "float32", "bfloat16", "float16")
# Public placements that have passed deployment tests. Internal backends
# can support more widths without making them available to the CLI.
TP_WIDTHS = {"cuda": (2,), "npu": (2, 4)}
TENSOR_PARALLEL_SIZES = (
    1,
    *sorted({n for widths in TP_WIDTHS.values() for n in widths}),
)
# The batch limits of a model that leaves them to the runtime on a device
# without a class of its own (the CPU); GPUs take theirs from
# ``scheduler.calibration.DEVICE_CLASSES``.
DEFAULT_MAX_NUM_BATCHED_TOKENS = 65_536
# Every row costs at least this many padded tokens (planner.padded).
MIN_ROW_TOKENS = 8
# At the default token budget no forward can hold more rows: this default
# never binds there.
DEFAULT_MAX_NUM_SEQS = DEFAULT_MAX_NUM_BATCHED_TOKENS // MIN_ROW_TOKENS
DEFAULT_BATCH_WINDOW_MS = 2.0
MAX_BATCH_WINDOW_MS = 1000.0
# A removed per-model field, and what replaced it.
REMOVED_MODEL_FIELDS = {
    "profile": (
        "batching is on by default; set max_num_seqs, max_num_batched_tokens, "
        "batch_window_ms, enable_shared_context or dtype instead"
    ),
}


@dataclass(frozen=True)
class EngineArgs:
    """How one served model batches requests and which precision it computes in.

    ``max_num_seqs`` is the most rows one forward holds, across requests: a
    decision request takes one row per question, the other surfaces one per
    input or window; 1 runs every row alone. ``max_num_batched_tokens`` bounds
    a forward in tokens: the sum of its rows (each rounded up to 8) for a
    model that packs merged rows into one sequence, else its rows times its
    longest row. None leaves either to the runtime, which picks it by the
    device's class and, on a GPU, adjusts it with a short startup calibration
    (``scheduler.calibration``). ``batch_window_ms`` is how long the scheduler
    waits after the first request to collect more (``max_num_seqs`` above 1
    only). ``dtype`` is the precision the backbone computes in; ``auto`` is
    the one the model was published in. ``enable_shared_context`` runs the
    shared state of a multi-question request once; None leaves it to the
    model's family. ``max_model_len`` is the most input tokens one question of
    a Decision model may have: it lowers the package's limit, never raises it,
    and a longer question fails with ``max_length_exceeded`` before any
    forward; None keeps the package's limit. ``layer_yield_tokens`` lets a batch of
    more tokens than that pause between its backbone layers, so waiting
    batches within it whose requests are expected to finish first run before
    it continues (``scheduler.yielding``); 0 never pauses. ``batch_invariant``
    answers every row the same alone or in any batch: the kernels run their
    ``invariant`` variants where the device has them, and a model that still
    answers a row differently in a batch runs each row alone. It runs at
    ``dtype`` auto without shared context.
    """

    max_num_seqs: int | None = None
    max_num_batched_tokens: int | None = None
    batch_window_ms: float = DEFAULT_BATCH_WINDOW_MS
    dtype: str = "auto"
    enable_shared_context: bool | None = None
    max_model_len: int | None = None
    layer_yield_tokens: int = 0
    batch_invariant: bool = False

    def __post_init__(self) -> None:
        if self.max_num_seqs is not None:
            if isinstance(self.max_num_seqs, bool) or not isinstance(
                self.max_num_seqs, int
            ):
                raise ValueError("max_num_seqs must be an integer")
            if self.max_num_seqs < 1:
                raise ValueError("max_num_seqs must be at least 1")
        if self.max_num_batched_tokens is not None:
            if isinstance(self.max_num_batched_tokens, bool) or not isinstance(
                self.max_num_batched_tokens, int
            ):
                raise ValueError("max_num_batched_tokens must be an integer")
            if self.max_num_batched_tokens < MIN_ROW_TOKENS:
                raise ValueError(
                    f"max_num_batched_tokens must be at least {MIN_ROW_TOKENS}"
                )
        if isinstance(self.batch_window_ms, bool) or not isinstance(
            self.batch_window_ms, (int, float)
        ):
            raise ValueError("batch_window_ms must be a number")
        if not 0 <= self.batch_window_ms <= MAX_BATCH_WINDOW_MS:
            raise ValueError(
                f"batch_window_ms must be between 0 and {MAX_BATCH_WINDOW_MS:g}"
            )
        if self.dtype not in DTYPES:
            raise ValueError(f"dtype must be one of {', '.join(DTYPES)}")
        if self.enable_shared_context is not None and not isinstance(
            self.enable_shared_context, bool
        ):
            raise ValueError("enable_shared_context must be a boolean")
        if self.max_model_len is not None:
            if isinstance(self.max_model_len, bool) or not isinstance(
                self.max_model_len, int
            ):
                raise ValueError("max_model_len must be an integer")
            if self.max_model_len < 1:
                raise ValueError("max_model_len must be at least 1")
        if isinstance(self.layer_yield_tokens, bool) or not isinstance(
            self.layer_yield_tokens, int
        ):
            raise ValueError("layer_yield_tokens must be an integer")
        if self.layer_yield_tokens < 0:
            raise ValueError("layer_yield_tokens must be at least 0")
        if not isinstance(self.batch_invariant, bool):
            raise ValueError("batch_invariant must be a boolean")
        if self.batch_invariant and self.enable_shared_context:
            raise ValueError("batch_invariant runs without enable_shared_context")
        if self.batch_invariant and self.dtype != "auto":
            raise ValueError("batch_invariant runs at dtype auto only")

    def describe(self, shared_context: bool) -> dict[str, Any]:
        """The arguments as ``/v1/models`` reports them, with shared context resolved."""
        return {
            "max_num_seqs": self.max_num_seqs,
            "max_num_batched_tokens": self.max_num_batched_tokens,
            "batch_window_ms": float(self.batch_window_ms),
            "dtype": self.dtype,
            "enable_shared_context": shared_context,
            "max_model_len": self.max_model_len,
            "layer_yield_tokens": self.layer_yield_tokens,
            "batch_invariant": self.batch_invariant,
        }


ENGINE_ARG_FIELDS = tuple(item.name for item in fields(EngineArgs))
MODEL_FIELDS = {
    "model",
    "revision",
    "name",
    "device",
    "engine",
    "family",
    "memory_budget_gib",
    "tensor_parallel_size",
    "options",
    *ENGINE_ARG_FIELDS,
}


def _valid_memory_budget(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value > 0
    return isinstance(value, float) and math.isfinite(value) and value > 0


@dataclass(frozen=True)
class ModelConfig:
    """One served model: its artifact, served name, placement, family options and engine arguments.

    ``memory_budget_gib`` and any engine argument left None take the process's
    (``ServeConfig.memory_budget_gib`` and ``ServeConfig.engine_args``).
    ``tensor_parallel_size`` counts the members of one replica, in device order.
    """

    model: str
    revision: str | None = None
    name: str | None = None
    device: str = "auto"
    engine: str = "auto"
    family: str | None = None
    memory_budget_gib: float | None = None
    options: Mapping[str, Any] = field(default_factory=dict)
    max_num_seqs: int | None = None
    max_num_batched_tokens: int | None = None
    batch_window_ms: float | None = None
    dtype: str | None = None
    enable_shared_context: bool | None = None
    max_model_len: int | None = None
    layer_yield_tokens: int | None = None
    batch_invariant: bool | None = None
    tensor_parallel_size: int = 1

    def validate_parallelism(self, defaults: EngineArgs | None = None) -> None:
        """Validate the requested width and precision before loading a package."""
        size = self.tensor_parallel_size
        if type(size) is not int or size not in TENSOR_PARALLEL_SIZES:
            raise ValueError(
                f"tensor_parallel_size must be an integer in {TENSOR_PARALLEL_SIZES}"
            )
        if size == 1:
            return
        if self.engine not in ("auto", "native"):
            raise ValueError("tensor parallelism requires engine auto or native")
        args = self.engine_args(defaults or EngineArgs())
        if args.dtype not in ("auto", "bfloat16"):
            raise ValueError("tensor parallelism requires dtype auto or bfloat16")
        if (
            args.batch_invariant
            or args.enable_shared_context
            or args.layer_yield_tokens
        ):
            raise ValueError(
                "TP does not support batch_invariant, enable_shared_context "
                "or layer_yield_tokens"
            )

    def engine_args(self, defaults: EngineArgs) -> EngineArgs:
        """This model's engine arguments: its own where it sets them, else ``defaults``."""
        own = {
            name: getattr(self, name)
            for name in ENGINE_ARG_FIELDS
            if getattr(self, name) is not None
        }
        return replace(defaults, **own)


class OptionError(ValueError):
    """A ``ServeConfig`` field outside its range: ``field`` names it, ``requirement`` says what it must be."""

    def __init__(self, name: str, requirement: str) -> None:
        super().__init__(f"{name} {requirement}")
        self.field = name
        self.requirement = requirement


@dataclass(frozen=True)
class ServeConfig:
    """Process options; ``memory_budget_gib`` and ``engine_args`` apply to the models that set none.

    ``media_workers`` is how many worker processes decode and resize request
    images and videos for the process's models, off the threads that plan
    requests next to the device worker; 0 decodes in the planning threads, None
    picks a count from the CPUs the process may use (``media.auto_workers``).
    A model whose forward has run longer than ``forward_timeout_seconds`` is
    stalled: the process is neither live nor ready until the forward returns
    (0 turns the watchdog off). A stopping server waits up to
    ``shutdown_grace_seconds`` for requests and forwards in flight, then exits
    even if a forward is still running.
    """

    models: tuple[ModelConfig, ...] = ()
    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT
    uds: str | None = None
    threads: int | None = None
    memory_budget_gib: float | None = None
    max_queue: int = 256
    max_queued_tokens: int = 1 << 22
    engine_args: EngineArgs = field(default_factory=EngineArgs)
    max_request_bytes: int = 32 << 20
    # The System One schema /v1/systemone and /v1/systemone/batch speak:
    # vllm-sr/5.0, or vllm-sr/4.0 for clients of the earlier contract.
    systemone_schema: str = "vllm-sr/5.0"
    max_bundle_tasks: int = 64
    load_attempts: int = 5
    load_retry_seconds: float = 5.0
    result_cache_entries: int = 16_384
    cache_dir: str | None = None
    offline: bool = False
    base_path: str | None = None
    accept_licences: tuple[str, ...] = ()
    log_level: str = "info"
    autotune_cache: str | None = None
    digest_cache: str | None = None
    exit_on_device_error: bool = True
    media_workers: int | None = None
    forward_timeout_seconds: float = 300.0
    shutdown_grace_seconds: float = 8.0

    def __post_init__(self) -> None:
        if self.systemone_schema not in ("vllm-sr/5.0", "vllm-sr/4.0"):
            raise ValueError(
                f"systemone_schema is vllm-sr/5.0 or vllm-sr/4.0, not {self.systemone_schema!r}"
            )
        # Each integer option with its least value. 0 is a setting of its own
        # where it is allowed: max_queue and max_queued_tokens then admit a
        # request only while none is queued, and result_cache_entries keeps
        # no results.
        for name, least in (
            ("max_request_bytes", 1),
            ("max_bundle_tasks", 1),
            ("threads", 1),
            ("max_queue", 0),
            ("max_queued_tokens", 0),
            ("result_cache_entries", 0),
            ("media_workers", 0),
        ):
            value = getattr(self, name)
            if value is None and name in ("threads", "media_workers"):
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < least:
                kind = "positive" if least else "non-negative"
                raise OptionError(name, f"must be a {kind} integer")
        if self.memory_budget_gib is not None and not _valid_memory_budget(
            self.memory_budget_gib
        ):
            raise OptionError("memory_budget_gib", "must be a positive number of GiB")
        for index, model in enumerate(self.models):
            try:
                model.validate_parallelism(self.engine_args)
            except ValueError as exc:
                raise ValueError(f"models[{index}]: {exc}") from exc
            if model.memory_budget_gib is not None and not _valid_memory_budget(
                model.memory_budget_gib
            ):
                raise ValueError(
                    f"models[{index}].memory_budget_gib must be a positive number of GiB"
                )
        for name in (
            "load_retry_seconds",
            "forward_timeout_seconds",
            "shutdown_grace_seconds",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise OptionError(name, "must be a non-negative number of seconds")

    def served_models(self) -> tuple[ModelConfig, ...]:
        """The models this process serves, in load order."""
        if not self.models:
            raise ValueError("a runtime needs at least one model")
        return self.models


def spin_count(models: Sequence[ModelConfig]) -> str | None:
    """``GOMP_SPINCOUNT`` for a process that serves ``models``; None keeps libgomp's default.

    libgomp reads it when PyTorch loads, so the process chooses it from its
    configuration alone. 10,000 when a model may run ONNX Runtime on the CPU
    (``engine: onnxruntime`` on a ``cpu`` or ``auto`` device); native CPU
    forwards run fastest on the default. ``engine: auto`` counts as native:
    it tries ``native`` first, which runs every built-in model.
    """
    for model in models:
        kind = model.device.split(":", 1)[0].strip().lower()
        if model.engine == "onnxruntime" and kind in ("cpu", "auto"):
            return ONNX_RUNTIME_SPIN_COUNT
    return None


def name_of(artifact: str) -> str:
    return Path(artifact.rstrip("/")).name or artifact


def split_revision(value: str) -> tuple[str, str | None]:
    """``repo@revision`` -> (repo, revision); a local path never carries a revision."""
    model, at, revision = value.rpartition("@")
    if at and model and revision and not Path(value).exists():
        return model, revision
    return value, None


def load_models_file(
    path: str | Path,
    defaults: EngineArgs | None = None,
    placement: Mapping[str, Any] | None = None,
) -> tuple[ModelConfig, ...]:
    """Read a ``--models`` file: ``models: [{model, revision, name, device, ...}]``.

    Each entry's engine arguments are checked against ``defaults`` (the
    process's), which fill the ones it leaves out. ``placement`` (the
    process's ``device``, ``engine``, ``family`` and, for a single model,
    ``tensor_parallel_size``) likewise fills the placement fields an entry
    leaves out; a field the entry sets wins.
    A field set to null counts as left out.
    """
    import yaml

    document = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    entries = document.get("models") if isinstance(document, Mapping) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path}: expected a nonempty 'models' list")
    if "tensor_parallel_size" in document:
        raise ValueError(f"{path}: set tensor_parallel_size on each model")
    if len(entries) > 1 and placement and "tensor_parallel_size" in placement:
        raise ValueError(
            "--tensor-parallel-size applies to one model. "
            "Set tensor_parallel_size on each model in the file"
        )
    models = []
    names: set[str] = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping) or not isinstance(entry.get("model"), str):
            raise ValueError(f"{path}: models[{index}] needs a 'model' string")
        for removed, replacement in REMOVED_MODEL_FIELDS.items():
            if removed in entry:
                raise ValueError(
                    f"{path}: models[{index}].{removed} was removed; {replacement}"
                )
        unknown = set(entry) - MODEL_FIELDS
        if unknown:
            raise ValueError(
                f"{path}: models[{index}] has unknown fields {sorted(unknown)}"
            )
        options = entry.get("options") or {}
        if not isinstance(options, Mapping):
            raise ValueError(f"{path}: models[{index}].options must be a mapping")
        budget = entry.get("memory_budget_gib")
        if budget is not None and not _valid_memory_budget(budget):
            raise ValueError(
                f"{path}: models[{index}].memory_budget_gib must be a positive number of GiB"
            )
        config = ModelConfig(
            **{
                **(placement or {}),
                **{
                    key: value
                    for key, value in entry.items()
                    if key != "options" and value is not None
                },
            },
            options=dict(options),
        )
        try:
            config.engine_args(defaults or EngineArgs())
            config.validate_parallelism(defaults)
        except ValueError as exc:
            raise ValueError(f"{path}: models[{index}]: {exc}") from exc
        effective_name = config.name or name_of(config.model)
        if effective_name in names:
            raise ValueError(f"{path}: duplicate model name {effective_name!r}")
        names.add(effective_name)
        models.append(config)
    return tuple(models)
