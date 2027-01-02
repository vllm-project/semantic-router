"""The runtime process: load its models through the plugin layers, then answer requests.

A process serves one or more models (``ServeConfig.served_models``). Each
model is resolved, verified, placed and loaded in turn by a background
thread, so ``/health`` answers immediately; a model is served only after it
is verified, loaded and has passed its golden check, and a model that fails
to load does not stop the others. Every model has its own scheduler and
worker. Requests name their model (optional while a process serves one);
``/v1/bundle`` fans tasks out to their models' schedulers at once.
"""

from __future__ import annotations

import asyncio
import contextvars
import gc
import logging
import math
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from functools import partial
from http import HTTPStatus
from typing import Any

from . import assets as assetlib
from . import dtypes, media
from .accel.autotune import KernelChoices, freeze_autotune
from .accel.cpu import cap_threads
from .config import (
    MIN_ROW_TOKENS,
    ONNX_RUNTIME_SPIN_COUNT,
    ModelConfig,
    ServeConfig,
    name_of,
)
from .errors import (
    DependencyError,
    PackageError,
    RuntimeServiceError,
    UnsupportedArgumentError,
    UnsupportedDeviceError,
    VerificationError,
    with_reason,
)
from .execution.local import ManagedLocalExecutor
from .execution.planned import LocalSteps
from .heads.task import answers_alike
from .placement import (
    Placement,
    TPPlacement,
    check_device,
    device_kind,
    lands_on_cpu,
    lm_head_parameters,
    place,
    tp_targets,
)
from .plugins import registry
from .plugins.base import (
    DEADLINE,
    SURFACES,
    DeviceInfo,
    Engine,
    EngineOptions,
    Expired,
    LoadedModel,
    ModelFamily,
    ModelSpec,
    PackageRef,
    RegistryOptions,
    Results,
    SurfacePlan,
    SurfaceRequest,
    UnsupportedSurfaceError,
    VerifiedPackage,
)
from .plugins.binding import ExecutionBinding, FamilyFrontend, GroupBinding
from .plugins.decisions import join_states, split_states
from .registry import builtin
from .registry.artifacts import digest_counts, use_digest_cache
from .registry.resolve import resolve
from .scheduler import calibration
from .scheduler.batching import Batcher, SharedContext, auto_shared_tokens
from .scheduler.scheduler import STOP_SECONDS, Forward, Scheduler, SchedulerLimits
from .supervision.metrics import RuntimeMetrics
from .supervision.readiness import STATES, GoldenResult, Health, golden_check
from .systemone import IMPLICIT_ROLES, REQUEST_ROLES, normalize_presets, read_roles
from .text.tokenizer import check_tokenizers
from .timing import RunTiming, ServerTiming

log = logging.getLogger("vllm_srun")
AUTO_ENGINE = "auto"
# The families whose input limit max_model_len may lower: each reads it from package.max_input_tokens.
MAX_MODEL_LEN_FAMILIES = frozenset({"decision1", "decision2", "decision3"})
# Accelerators where a forward that pauses between its layers was run end to end (#7893);
# on ROCm an eager forward beside a large captured graph has faulted before.
LAYER_YIELD_ACCELERATORS = frozenset({"cuda"})
# The watchdog looks at the forwards in flight this often, or four times per forward timeout if shorter.
WATCH_SECONDS = 1.0


@dataclass(frozen=True)
class _Stall:
    """A forward the watchdog flagged, the health state it replaced and the reason the model reports."""

    forward: Forward
    replaced: tuple[str, str | None]
    reason: str


def _bf16_parameters(spec: ModelSpec, config: ModelConfig, dtype: str) -> int:
    """The backbone parameters the native engine holds in BF16 on a GPU at ``dtype`` (``DtypePolicy.bf16_resident``)."""
    policy = dtypes.apply(spec, dtype, True).dtype
    if (
        not policy.bf16_resident
        or policy.gpu_weights
        or config.engine not in (AUTO_ENGINE, "native")
        or device_kind(config.device) == "cpu"
    ):
        return 0
    from .engines.native.engine import bf16_resident_parameters

    return bf16_resident_parameters(spec.backbone)


def _stored_bf16_parameters(spec: ModelSpec, config: ModelConfig, dtype: str) -> int:
    """The Linear weights the native engine can keep in BF16 on a CPU that computes ``spec`` in FP32: a decoder's.

    An encoder's layers are laid out for oneDNN and copied, and a quantized package keeps its own weights.
    """
    backbone = spec.backbone
    if (
        spec.encoder
        or backbone.quantized is not None
        or backbone.branches
        or backbone.adapters
        or config.engine not in (AUTO_ENGINE, "native")
        or dtypes.published(dtypes.apply(spec, dtype, False).dtype, False) != "float32"
    ):
        return 0
    from .engines.native.engine import bf16_resident_parameters

    return bf16_resident_parameters(backbone)


def _auto_rank(engine: str, preferred: str | None) -> tuple[int, int, str]:
    """Where ``auto`` tries an engine: ``preferred``, then by ``Engine.auto_priority``, then by name.

    An engine whose plugin fails to load ranks last, so only reaching it fails.
    """
    if engine == preferred:
        return 0, 0, engine
    try:
        priority = registry.plugin("engines", engine).load().auto_priority
    except Exception:
        priority = None
    return (1, priority, engine) if priority is not None else (2, 0, engine)


def _in_auto(engine: str) -> bool:
    """Whether ``auto`` tries an engine: unless its ``Engine.auto`` is False."""
    try:
        return bool(registry.plugin("engines", engine).load().auto)
    except Exception:
        return True


def choose_engine(
    name: str,
    spec: ModelSpec,
    device: DeviceInfo,
    preferred: str | None = None,
    dtype: str = "auto",
) -> tuple[str, Any]:
    """The named engine, or for ``auto`` the first that runs the spec on the device.

    ``auto`` tries ``preferred`` (the built-in table's engine for the device
    class) first, then the engines ``_in_auto`` keeps, in ``_auto_rank``
    order. An engine runs the spec only if it runs ``dtype``
    (``Engine.dtypes``).
    """
    candidates = [name]
    if name == AUTO_ENGINE:
        candidates = sorted(
            (n for n in registry.names("engines") if _in_auto(n)),
            key=lambda n: _auto_rank(n, preferred),
        )
    reasons = []
    for candidate in candidates:
        engine = registry.instantiate("engines", candidate)
        reason = (
            None
            if dtype in engine.dtypes
            else f"runs --dtype {', '.join(engine.dtypes)} only"
        )
        reason = reason or engine.supports(spec, device)
        if reason is None:
            return candidate, engine
        reasons.append(f"{candidate}: {reason}")
    raise RuntimeError(f"no engine can run {spec.name}: {'; '.join(reasons)}")


def planned_engine(config: ModelConfig) -> str:
    """The engine a served model will run on the CPU, known before anything loads; ``auto`` if only loading can tell.

    A named engine stands. A built-in model's ``auto`` is what
    ``choose_engine`` will pick: the table's CPU engine, else its family's only
    engine (the descriptor's ``engines``).
    """
    if config.engine != AUTO_ENGINE:
        return config.engine
    known = builtin.lookup(config.model)
    if known is None:
        return AUTO_ENGINE
    if "cpu" in known.engines:
        return known.engines["cpu"]
    try:
        family = registry.plugin("families", known.family).load()
    except (KeyError, ImportError):
        return AUTO_ENGINE
    engines = family.descriptor().get("engines", [])
    return engines[0] if len(engines) == 1 else AUTO_ENGINE


def freeze_heap() -> None:
    """Collect once, then leave every object that exists now out of later collections.

    Loading leaves the frameworks', tokenizers' and models' long-lived objects
    behind. A full collection walks all of them (83-131 ms in a process that
    serves Omni Nano and Mini) and stalls whichever request triggers it; once
    they are frozen it walks only what requests allocated since.
    """
    gc.collect()
    gc.freeze()


def release_device_cache() -> None:
    """Hand a failed attempt's cached GPU blocks back to the driver, whose free memory the next placement reads."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


__all__ = [
    "DEADLINE",
    "Runtime",
    "ServedModel",
    "freeze_heap",
    "planned_engine",
    "release_device_cache",
    "with_overrides",
]

GENERIC_OPTIONS = {"deadline_ms", "return_meta"}
# Request options that were removed, and what replaced them.
REMOVED_OPTIONS = {
    "profile": (
        "options.profile was removed: batching and numerics are the deployment's "
        "engine arguments (max_num_seqs, max_num_batched_tokens, batch_window_ms, "
        "enable_shared_context, dtype)"
    ),
}
SURFACE_FIELDS = {
    "decisions": {
        "model",
        "state",
        "questions",
        "images",
        "videos",
        "assets",
        "roles",
        "options",
    },
    "classify": {"model", "input", "head", "options"},
    "embeddings": {
        "model",
        "input",
        "dimensions",
        "encoding_format",
        "layer",
        "input_type",
        "user",
        "options",
    },
    "rerank": {
        "model",
        "query",
        "documents",
        "top_n",
        "return_documents",
        "layer",
        "dimensions",
        "options",
    },
}
SURFACE_OPTIONS = {
    "decisions": {"max_tokens", "long_context"},
    "classify": {"overflow", "max_tokens", "window", "threshold", "return_tokens"},
    "embeddings": {"overflow", "max_tokens"},
    "rerank": {"overflow", "max_tokens"},
}
STATE_ORDER = {state: index for index, state in enumerate(STATES)}
# Requests up to this many encoded bytes are planned on the event loop: their
# rendering costs less than a hop to a worker thread.
INLINE_PLAN_BYTES = 16 << 10
# The call a task serves (``Runtime._serve``), until its work is submitted.
_CALL: contextvars.ContextVar[object | None] = contextvars.ContextVar(
    "vllm_srun_call", default=None
)


@dataclass
class Prepared:
    """A request planned for one model, ready to submit to its scheduler."""

    served: ServedModel
    binding: ExecutionBinding[Any, Any]
    request: SurfaceRequest
    plan: SurfacePlan[Any]


@dataclass
class _Lookup:
    """A job group's cached values and the items still to run, per member.

    An item that runs again with its ``cache_group`` is in both: its cached
    value answers it if the run expires.

    ``futures`` is set when the planning thread already ran the misses
    (``Scheduler.run_now``), ``submitted`` when it tried to. ``run`` records
    the group's forwards.
    """

    values: dict[tuple[int, int], Any]
    misses: list[list[Any]]
    slots: list[list[tuple[int, int, str | None]]]
    submitted: float | None = None
    futures: list[Future[Results[Any]]] | BaseException | None = None
    run: RunTiming = field(default_factory=RunTiming)


class ResultCache:
    """Item results of one model by content key, least recently used out first.

    Keys come from the family (``item.cache_key``); a model without cacheable
    items never touches the cache. A model's engine arguments are fixed for
    the process, so its cached results are always its own.
    """

    def __init__(self, entries: int):
        self.entries = entries
        self._values: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> tuple[bool, Any]:
        with self._lock:
            if key not in self._values:
                return False, None
            self._values.move_to_end(key)
            return True, self._values[key]

    def put(self, key: str, value: Any) -> None:
        if self.entries <= 0:
            return
        with self._lock:
            self._values[key] = value
            self._values.move_to_end(key)
            while len(self._values) > self.entries:
                self._values.popitem(last=False)


@dataclass(frozen=True)
class _LocalPlan:
    placement: Placement
    spec: ModelSpec
    engine: Engine
    options: EngineOptions


class _IncompleteShutdownError(RuntimeError):
    """A failed load still owns resources. A second load would replace them."""


def _cleanup_failed_load(error: BaseException, close: Callable[[], str | None]) -> None:
    """Only a clean handoff permits a retry, including a precision fallback."""
    try:
        running = close()
    except Exception as cleanup:
        raise _IncompleteShutdownError(
            f"{type(error).__name__}: {error}, cleanup failed: {cleanup}"
        ) from error
    if running is not None:
        raise _IncompleteShutdownError(
            f"{type(error).__name__}: {error}, {running}"
        ) from error


class ServedModel:
    """One model of the process: its configuration, loaded model, scheduler and health."""

    binding: ExecutionBinding[Any, Any] | None = None

    def __init__(self, runtime: Runtime, config: ModelConfig):
        self.runtime = runtime
        self.config = config
        self.health = Health()
        self.family: ModelFamily | None = None
        self.package: VerifiedPackage | None = None
        # Local tools borrow this instance. Once bound, only its executor closes it.
        self.model: LoadedModel[Any, Any] | None = None
        self.placement: Placement | None = None
        self.engine = config.engine
        # The engine arguments as configured, and as resolved for the model's device.
        self.requested_args = config.engine_args(runtime.config.engine_args)
        self.args = self.requested_args
        self.limits_source = "the engine arguments"
        # The dtype the model runs: "auto" (its published precision) or an explicit one.
        self.dtype = "auto"
        self.precision = "float32"
        # The dtype the golden references checking an ``auto`` model are recorded at, when not ``auto``.
        self.golden_dtype: str | None = None
        # The approximate CPU kernels a BF16 ``auto`` model's references name (dtypes.on_host).
        self.golden_kernels: tuple[str, ...] = ()
        # Why an ``auto`` model computes in FP32 on a CPU class with BF16 references.
        self.bf16_refused: str | None = None
        self.shared = False
        self.numerics = "exact"
        self.scheduler: Scheduler | None = None
        self.cache = ResultCache(runtime.config.result_cache_entries)
        self.kernel_choices: KernelChoices | None = None
        self.unpinned: str | None = None
        self._stall: _Stall | None = None
        # The scheduler failure the model was degraded for (``report_failure``).
        self._reported: BaseException | None = None
        self._reporting = threading.Lock()
        # Set only at the ready transition, independent of watchdog stalls.
        self._group_published = False
        self._stop_lock = threading.Lock()
        # Some planners generate on the device before the scheduler sees a job.
        self._planning_idle = threading.Condition()
        self._device_planners = 0
        self._draining = False

    # -- names ---------------------------------------------------------------

    @property
    def frontend(self) -> FamilyFrontend[Any, Any] | None:
        binding = self.binding
        return binding.frontend if binding is not None else None

    @property
    def _configured_id(self) -> str | None:
        return self.label if len(self.runtime.served) > 1 else self.config.name

    @property
    def served_id(self) -> str | None:
        frontend = self.frontend
        return self._configured_id or (
            frontend.info.id if frontend is not None else None
        )

    @property
    def label(self) -> str:
        return self.config.name or name_of(self.config.model)

    def names(self) -> set[str]:
        names = {self.config.name, self.config.model, name_of(self.config.model)}
        frontend = self.frontend
        if frontend is not None:
            info = frontend.info
            others = [other for other in self.runtime.served if other is not self]
            if not any(
                other.config.name == info.id
                or other.config.model == self.config.model
                or ((view := other.frontend) is not None and view.info.id == info.id)
                for other in others
            ):
                names.add(info.id)
            if info.repo and not any(
                other.config.name == info.repo
                or (
                    (view := other.frontend) is not None and view.info.repo == info.repo
                )
                for other in others
            ):
                names.add(info.repo)
        return {name for name in names if name}

    def accepts(self, name: str) -> bool:
        if self.binding is None and self.config.name is None:
            return name in self.names() or len(self.runtime.served) == 1
        return name in self.names()

    # -- lifecycle -----------------------------------------------------------

    def load(self) -> None:
        """Load the model; an ``auto`` model in BF16 on a CPU that fails its BF16 golden check loads again in FP32.

        A CPU class's BF16 references can't vouch for a later CPU that shares
        its key but rounds BF16 otherwise (#5273); FP32 answers agree on every
        CPU class, so the model serves in FP32 there instead of failing. Any
        failed check falls back (a mismatch, answers that aren't deterministic,
        malformed answers), and the reason names which. The retry is placed at
        the FP32 size, so a memory budget has to fit FP32 for it to serve.
        """
        if self.model is not None or self.binding is not None:
            raise _IncompleteShutdownError(f"{self.label} already owns a loaded model")
        group = self.runtime._group_bindings.get(self.label)
        if group is not None:
            try:
                self._load_group(group)
            except Exception as exc:
                # A foreground recovery has no background retry loop to record
                # this failure. Publish it before releasing the loader's claim.
                if not self.runtime._stopping.is_set():
                    self.health.set("failed", f"{type(exc).__name__}: {exc}")
                    self.runtime._ready_gauge()
                raise
            return
        self.bf16_refused = None
        try:
            self._load(cpu_bf16=True)
        except VerificationError as exc:
            if self.golden_dtype is None:
                raise
            if self.runtime._stopping.is_set():
                raise _RuntimeStoppingError(
                    "runtime shutdown began during verification"
                ) from exc
            golden = self.health.golden
            detail = golden.detail or "golden check failed"
            if golden.reference is not None:
                detail = f"{detail} ({golden.reference})"
            self.bf16_refused = f"BF16 {detail}; computes in FP32"
            log.warning("%s: %s", self.label, self.bf16_refused)
            self._load(cpu_bf16=False)

    def _configured_group(self, target: TPPlacement) -> GroupBinding[Any, Any]:
        """Resolve again on recovery. Never create a local backbone for a group."""
        from .parallel.deployment import create_binding

        args = self.requested_args
        family, package, spec = self._resolve_package()
        self.dtype = dtypes.resolve(args.dtype, spec.dtype, gpu=True)
        budget = self.config.memory_budget_gib
        if budget is None:
            budget = self.runtime.config.memory_budget_gib
        binding = create_binding(family, package, target, budget, self.dtype)
        self.family, self.package = family, package
        return binding

    def _load_group(self, factory: Callable[[], GroupBinding[Any, Any]]) -> None:
        """Start a fresh replica without resolving or loading a local backbone."""
        with self._reporting:
            self._reported = None
        self.health.set("loading", "starting model workers")
        self.health.golden = GoldenResult()
        binding = factory()
        if not isinstance(binding, GroupBinding):
            raise TypeError("worker group factory must return GroupBinding")
        # Retain the owner even if startup or the first cleanup attempt fails.
        self.binding = binding
        executor = binding.executor
        report = binding.report
        args = self.requested_args
        self.cache = ResultCache(self.runtime.config.result_cache_entries)
        self._draining = False

        def failed(error: Exception) -> None:
            scheduler = self.scheduler
            current = self.binding
            if scheduler and current and current.executor is executor:
                scheduler.notify_fatal(error)

        try:
            if binding.frontend.plans_run_forwards or not binding.policy.device_thread:
                raise ValueError(
                    "worker groups require host planning and queued batches"
                )
            if args.layer_yield_tokens or args.enable_shared_context:
                raise ValueError("worker groups cannot yield layers or share context")
            if args.batch_invariant and not binding.policy.batch_invariant:
                raise ValueError("worker group cannot guarantee batch invariance")
            executor.set_failure_handler(failed)
            if self.runtime._stopping.is_set():
                raise _RuntimeStoppingError("shutdown before worker startup")
            actual = executor.start(
                engine=report.engine,
                accelerator=report.accelerator,
                accelerator_validated=report.accelerator_validated,
                device_label=report.device_label,
                precision=report.precision,
            )
            executor.check_alive()
            self.binding = replace(binding, report=actual)
            self.engine, self.precision = actual.engine, actual.precision
            tokens = executor.capacity
            if args.max_num_batched_tokens is not None:
                tokens = min(tokens, args.max_num_batched_tokens)
            rows = min(tokens // MIN_ROW_TOKENS, executor.max_batch_rows)
            self.args = replace(
                args,
                max_num_batched_tokens=tokens,
                max_num_seqs=min(rows, args.max_num_seqs or rows),
                enable_shared_context=False,
            )
            self._start(self.runtime.config, None)
            self._publish_ready()
        except BaseException as exc:
            _cleanup_failed_load(exc, self.stop)
            raise

    def _load(self, cpu_bf16: bool) -> None:
        self.golden_dtype = None
        self.golden_kernels = ()
        family, package, spec = self._resolve_package()
        plan = self._plan_local(family, package, spec, cpu_bf16)
        self._load_local(family, package, plan)
        try:
            self._start(self.runtime.config, plan.placement)
            self._publish_ready()
        except BaseException as exc:
            # An unfinished stop must retain the scheduler and binding.
            _cleanup_failed_load(exc, self.stop)
            self.scheduler = None
            raise
        log.info(
            "serving %s on %s (max_num_seqs %d, max_num_batched_tokens %d from %s, "
            "batch_window_ms %g, dtype %s, shared context %s, %s numerics)",
            self.label,
            plan.placement.device.label,
            self.args.max_num_seqs,
            self.args.max_num_batched_tokens,
            self.limits_source,
            self.args.batch_window_ms,
            self.precision,
            "on" if self.shared else "off",
            self.numerics,
        )

    def _resolve_package(self) -> tuple[ModelFamily, VerifiedPackage, ModelSpec]:
        process, config = self.runtime.config, self.config
        # Group ordinals are validated together at config time. Only the
        # workers may initialize the accelerator and claim physical devices.
        if config.tensor_parallel_size == 1:
            check_device(config.model, config.device)
        check_tokenizers()
        self.health.set("loading", "resolving the model")
        options = RegistryOptions(
            cache_dir=process.cache_dir,
            offline=process.offline,
            base_path=process.base_path,
            accept_licences=process.accept_licences,
            model_options=dict(config.options),
        )
        ref = resolve(
            config.model,
            revision=config.revision,
            cache_dir=process.cache_dir,
            offline=process.offline,
        )
        family = self._family(ref, options)
        limit = self.requested_args.max_model_len
        if limit is not None and family.name not in MAX_MODEL_LEN_FAMILIES:
            raise UnsupportedArgumentError(
                f"max_model_len applies to Decision models only, not {family.name}"
            )
        ref = family.fetch(ref)
        self.health.set("loading", "verifying the package")
        hashed, reused = digest_counts()
        began = time.monotonic()
        package = family.verify(ref)
        now_hashed, now_reused = digest_counts()
        log.info(
            "verified %s in %.2f s (%d files hashed, %d digests reused)",
            self.label,
            time.monotonic() - began,
            now_hashed - hashed,
            now_reused - reused,
        )
        if limit is not None:
            if limit > package.max_input_tokens:
                raise UnsupportedArgumentError(
                    f"max_model_len {limit} is above {package.model_name}'s "
                    f"limit of {package.max_input_tokens} tokens"
                )
            package = replace(package, max_input_tokens=limit)
        return family, package, family.describe(package)

    def _plan_local(
        self,
        family: ModelFamily,
        package: VerifiedPackage,
        spec: ModelSpec,
        cpu_bf16: bool,
    ) -> _LocalPlan:
        process, config = self.runtime.config, self.config
        # A grafted LM head loads beside the backbone at the backbone's dtype.
        parameters = (package.loaded_parameters or 0) + lm_head_parameters(spec)
        budget = (
            process.memory_budget_gib
            if config.memory_budget_gib is None
            else config.memory_budget_gib
        )
        dtype = self.requested_args.dtype
        placement = place(
            spec,
            config.device,
            parameters,
            budget,
            _bf16_parameters(spec, config, dtype),
            dtype,
            cpu_bf16,
            partial(_stored_bf16_parameters, spec, config, dtype),
        )
        device = placement.device
        if (
            self.requested_args.layer_yield_tokens
            and device.accelerator not in LAYER_YIELD_ACCELERATORS
        ):
            raise UnsupportedDeviceError(
                f"layer_yield_tokens: not verified on {device.accelerator} yet; leave it at 0"
            )
        self.args, self.limits_source = calibration.resolve(self.requested_args, device)
        # The dtype policy a device follows is its torch device's, as the engines read it.
        gpu = placement.accelerator.torch_device(device).type != "cpu"
        host = (
            dtypes.on_host(spec, self.args.dtype, placement.accelerator, device)
            if cpu_bf16
            else spec
        )
        # BF16 on a CPU class with its own BF16 references, checked against them:
        # the ones that name its approximate kernels, if it runs any (dtypes.on_host).
        self.golden_dtype = "bfloat16" if host is not spec else None
        self.golden_kernels = (
            dtypes.approximate_sources(host, placement.accelerator, device)
            if host is not spec
            else ()
        )
        spec = host
        self.dtype = dtypes.resolve(self.args.dtype, spec.dtype, gpu)
        self.precision = (
            dtypes.published(spec.dtype, gpu) if self.dtype == "auto" else self.dtype
        )
        spec = dtypes.apply(spec, self.args.dtype, gpu)
        # Choices are recorded at the published precision; another dtype's kernels
        # tune their own (a BF16 block can need more shared memory than FP32 has).
        self._pin(
            (
                builtin.kernel_choices(
                    package.model_sha256, device.accelerator, device.arch
                )
                or family.kernel_choices(package, device)
            )
            if self.dtype == "auto"
            else {}
        )
        known = builtin.lookup(package.ref.repo_id or "")
        preferred = None
        if known is not None and known.revision == package.ref.revision:
            preferred = known.engines.get(placement.device.accelerator)
        self.engine, engine = choose_engine(
            config.engine, spec, placement.device, preferred, self.dtype
        )
        neighbors = frozenset(
            planned_engine(served)
            for served in process.served_models()
            if served is not config
            and served.tensor_parallel_size == 1
            and lands_on_cpu(served.device)
        )
        if (
            self.engine == "onnxruntime"
            and placement.device.accelerator == "cpu"
            and neighbors - {self.engine}
            and "GOMP_SPINCOUNT" not in os.environ
        ):
            log.warning(
                "%s runs ONNX Runtime beside other CPU models on libgomp's default spin "
                "count, which slows its runs after their forwards; name engine: onnxruntime "
                "in its configuration or set GOMP_SPINCOUNT=%s",
                self.label,
                ONNX_RUNTIME_SPIN_COUNT,
            )
        # The kernels and copies a family consents to run at its published precision.
        invariant = self.args.batch_invariant
        engine_options = EngineOptions(
            exact_kernels_only=self.dtype != "auto" or invariant,
            reduced_precision=self.dtype == "auto" and not invariant,
            threads=process.threads,
            cpu_neighbors=neighbors,
            batch_invariant=invariant,
            keep_stored=placement.keeps_stored,
        )
        return _LocalPlan(placement, spec, engine, engine_options)

    def _load_local(
        self, family: ModelFamily, package: VerifiedPackage, plan: _LocalPlan
    ) -> None:
        placement, device = plan.placement, plan.placement.device
        needed = f"needs about {placement.estimated_bytes / (1 << 30):.1f} GiB"
        free = device.free_memory
        self.health.set(
            "loading",
            f"loading weights on {device.label} ("
            + (needed if free is None else f"{needed}, {free / (1 << 30):.1f} GiB free")
            + ")",
        )
        pinned = self.kernel_choices

        def execute(work: Any) -> Any:
            if pinned is not None:
                work = partial(pinned.run, work)
            return placement.accelerator.execute(placement.device, work)

        # Keep host reads outside device dispatch so neighbouring models can run.
        engine_model = execute(
            plan.engine.read(plan.spec, placement.accelerator, device, plan.options)
        )
        try:
            model = execute(lambda: family.load(package, plan.spec, engine_model))
        except BaseException as exc:
            _cleanup_failed_load(exc, engine_model.close)
            raise

        binding = self._bind_local(model, placement, execute)
        self.family, self.package, self.placement = family, package, placement
        self.model = model
        with self._planning_idle:
            self._draining = False
            self.binding = binding

    def _bind_local(
        self,
        model: LoadedModel[Any, Any],
        placement: Placement,
        execute: Callable[[Any], Any],
    ) -> ExecutionBinding[Any, Any]:
        try:
            # Rebuild on every load attempt. Factories only borrow the loaded model.
            factory = self.runtime._local_steps.get(self.label)
            steps = None
            if factory is not None:
                steps = factory(model)
                if not isinstance(steps, LocalSteps):
                    raise TypeError("local step factory must return LocalSteps")
            executor = ManagedLocalExecutor(
                model,
                dispatch=execute,
                batch_dispatch=(
                    execute
                    if model.device_thread or placement.device.accelerator != "cpu"
                    else self._inline()
                ),
                compare=answers_alike,
                steps=steps,
            )
        except BaseException as exc:
            _cleanup_failed_load(exc, model.close)
            raise
        try:
            report = executor.start(
                engine=self.engine,
                accelerator=placement.accelerator.name,
                accelerator_validated=bool(placement.accelerator.validated),
                device_label=placement.device.label,
                precision=self.precision,
            )
            return ExecutionBinding(model, model, executor, report)
        except BaseException as exc:
            _cleanup_failed_load(
                exc, partial(executor.close, time.monotonic() + STOP_SECONDS)
            )
            raise

    def _publish_ready(self) -> None:
        binding = self.binding
        assert binding is not None
        report = binding.report
        # Skip probes after shutdown. Do not hold the lock across plugin calls,
        # and check again under the lock before publishing readiness.
        if self.runtime._stopping.is_set():
            raise _RuntimeStoppingError(
                "runtime shutdown began before readiness probes"
            )
        revision = binding.frontend.info.revision or "local"
        family = self.family.name if self.family else binding.frontend.info.family
        memory = binding.executor.memory_bytes()
        with self.runtime._lifecycle_lock:
            if self.runtime._stopping.is_set():
                raise _RuntimeStoppingError(
                    "runtime shutdown began during model initialization"
                )
            metrics = self.runtime.metrics
            metrics.model_info.labels(
                model=self.label,
                revision=revision,
                family=family,
                engine=report.engine,
                accelerator=report.accelerator,
                device=report.device_label,
                dtype=report.precision,
                numerics=self.numerics,
            ).set(1)
            metrics.model_memory.labels(model=self.label).set(memory)
            if isinstance(binding, GroupBinding):
                binding.executor.check_alive()
                failure = self.device_failure()
                if failure is not None:
                    raise RuntimeError(
                        "worker group failed during startup"
                    ) from failure
                if not self.health.set_if(("warming", None), "ready"):
                    raise RuntimeError("worker group stopped during startup")
                self._group_published = True
            else:
                self.health.set("ready", self.unpinned or self.bf16_refused)

    def _start(self, process: ServeConfig, placement: Placement | None) -> None:
        """Bind live scheduling policy, then start and verify the borrowed executor."""
        binding = self.binding
        assert binding is not None
        policy, executor = binding.policy, binding.executor
        sharing = SharedContext()
        unavailable = sharing.unavailable(
            policy, supports_shared_context=binding.report.supports_shared_context
        )
        requested = self.args.enable_shared_context
        if requested and unavailable:
            raise RuntimeError(f"enable_shared_context: {unavailable}")
        self.shared = (
            (policy.shared_context_default if requested is None else requested)
            and unavailable is None
            and not self.args.batch_invariant
        )
        if (
            self.args.batch_invariant
            and not policy.batch_invariant
            and not executor.probe_invariance(self._invariance_items(binding.frontend))
        ):
            gaps = executor.invariant_gaps()
            log.warning(
                "%s answers a row differently in a batch, so batch_invariant "
                "runs each row alone%s",
                self.label,
                f" (no invariant variant: {', '.join(gaps)})" if gaps else "",
            )
            self.args = replace(self.args, max_num_seqs=1)
        batcher = Batcher(self.args, sharing if self.shared else None)
        threshold = (
            auto_shared_tokens(*executor.shared_context_inputs())
            if self.shared and sharing.threshold is None
            else None
        )
        batcher.bind(policy, shared_threshold=threshold)
        self.numerics = (
            "exact"
            if (policy.batch_invariant or self.args.batch_invariant)
            and self.dtype == "auto"
            and not self.shared
            and not executor.approximate_kernels()
            else "approximate"
        )

        def failed(error: BaseException) -> None:
            if isinstance(binding, GroupBinding):
                # Before readiness the loader owns cleanup and retries. A worker
                # lost during verification must not exit a multi-model process.
                with self.runtime._lifecycle_lock:
                    if (
                        self.binding is not binding
                        or not self._group_published
                        or self.runtime._stopping.is_set()
                    ):
                        return
            self.report_failure(
                error, f"model worker failed: {type(error).__name__}: {error}"
            )

        scheduler = Scheduler(
            policy,
            batcher,
            SchedulerLimits(
                max_queue=process.max_queue,
                max_queued_tokens=process.max_queued_tokens,
                batch_window_ms=self.args.batch_window_ms,
                layer_yield_tokens=self.args.layer_yield_tokens,
            ),
            observe=self.runtime.metrics.observe,
            executor=executor,
            device_fault=placement.accelerator.device_fault if placement else None,
            planning=self.runtime.planning_before,
            on_failure=failed,
        )

        with self.runtime._lifecycle_lock:
            if self.runtime._stopping.is_set():
                raise _RuntimeStoppingError(
                    "runtime shutdown began during model loading"
                )
            self.scheduler = scheduler
            self.scheduler.start()
        if isinstance(binding, GroupBinding):
            self._verify_group(binding)
        else:
            assert placement is not None
            self._verify_and_calibrate(binding, placement, batcher)

    def _verify_group(self, binding: GroupBinding[Any, Any]) -> None:
        self.health.set("warming")
        binding.executor.check_alive()
        checked = 0

        def reference(surface: str, body: dict[str, Any]) -> dict[str, Any]:
            nonlocal checked
            result = self.answer_alone(surface, body)
            checked += 1
            return result

        try:
            result = binding.verify(reference)
            if isinstance(result, GoldenResult) and result.status == "failed":
                self.health.golden = result
                raise VerificationError(
                    result.detail or "worker group verification failed"
                )
            if not checked:
                raise VerificationError("worker group did not run a reference")
            if not isinstance(result, GoldenResult):
                raise VerificationError("missing worker group verification result")
            if not (
                (
                    result.status == "matched"
                    and result.reference
                    and result.checked > 0
                    and result.checked == result.matched
                )
                or (
                    result.status == "unverified"
                    and result.reference is None
                    and result.checked == result.matched == 0
                )
            ):
                raise VerificationError("invalid worker group verification result")
        except Exception as exc:
            if self.health.golden.status != "failed":
                self.health.golden = GoldenResult(status="failed", detail=str(exc))
            raise
        self.health.golden = result
        if result.status == "unverified":
            log.warning("%s: %s", self.label, result.detail or "no matching reference")
        binding.executor.begin_traffic()

    def _verify_and_calibrate(
        self,
        binding: ExecutionBinding[Any, Any],
        placement: Placement,
        batcher: Batcher,
    ) -> None:
        self.health.set("warming", "running the golden check")
        assert self.family is not None and self.package is not None
        self.health.golden = golden_check(
            self.golden_surface,
            binding.frontend.golden_compare,
            self.family.golden(self.package),
            placement.device.accelerator,
            tuple(
                dtypes.with_kernels(key, self.golden_kernels)
                for key in placement.accelerator.golden_references(placement.device)
            ),
            self.golden_dtype or self.dtype,
        )
        if self.dtype != "auto" and self.health.golden.status == "unverified":
            self.health.golden = replace(
                self.health.golden,
                detail=f"golden references are recorded at --dtype auto, not {self.dtype}",
            )
        limit = self.requested_args.max_model_len
        if self.health.golden.status == "failed" and limit is not None:
            self.health.golden = replace(
                self.health.golden,
                detail=f"{self.health.golden.detail}; max_model_len {limit} "
                "may be below the length of the model's golden questions",
            )
        if self.health.golden.status == "failed":
            raise VerificationError(self.health.golden.detail or "golden check failed")
        if self.unpinned and self.health.golden.status == "matched":
            self.health.golden = replace(
                self.health.golden, status="unverified", detail=self.unpinned
            )
        if (
            self.requested_args.max_num_batched_tokens is None
            and calibration.device_class(placement.device) is not None
        ):
            self.health.set("warming", "calibrating the token budget")
            torch_device = placement.accelerator.torch_device(placement.device)
            chosen = calibration.calibrate_bound(
                binding.policy,
                binding.executor.run_calibration,
                batcher.max_num_batched_tokens,
                calibration.gpu_memory(torch_device),
                integrated=placement.device.integrated,
            )
            if chosen is not None:
                self.args = replace(
                    self.args, max_num_batched_tokens=chosen.max_num_batched_tokens
                )
                batcher.max_num_batched_tokens = chosen.max_num_batched_tokens
                self.limits_source = f"{self.limits_source}, calibrated"
                log.info("calibrated %s: %s", self.label, chosen.describe())
        binding.executor.begin_traffic()

    def _invariance_items(self, frontend: FamilyFrontend[Any, Any]) -> list[Any]:
        """Plan the same rows as the golden requests before the scheduler starts."""
        assert self.family is not None and self.package is not None
        return [
            item
            for golden in self.family.golden(self.package)
            for item in frontend.plan_surface(
                golden["surface"],
                SurfaceRequest(
                    golden["surface"], golden["body"], None, False, time.monotonic()
                ),
            ).items
        ]

    def _inline(self) -> Callable[[Callable[[], Any]], Any] | None:
        """How a model without a device thread runs its batches on the CPU: inline, in its choice scope if pinned."""
        return self.kernel_choices.run if self.kernel_choices is not None else None

    def _pin(self, recorded: dict[str, Any]) -> None:
        """Run the model's device work on its recorded kernel choices, or record why it can't.

        A model whose choices can't be applied still loads, but its golden
        result says ``unverified``: it can't vouch for the released answers.
        """
        self.kernel_choices = self.unpinned = None
        if not recorded:
            return
        choices = KernelChoices(recorded)
        reason = choices.install()
        if reason is None:
            self.kernel_choices = choices
            return
        self.unpinned = f"kernel choices not applied: {reason}"
        log.warning(
            "%s runs without its recorded kernel choices: %s", self.label, reason
        )

    def stop(self, timeout: float = STOP_SECONDS) -> str | None:
        """Drain the worker and any device-backed planning before freeing the model.

        What still runs after ``timeout`` seconds, if anything; the model then stays open.
        """
        deadline = time.monotonic() + timeout
        with self._stop_lock:
            binding, model = self.binding, self.model
            if isinstance(binding, GroupBinding):
                self.health.set_if(
                    ("ready", self.health.reason), "degraded", "stopping"
                )
                self.runtime._ready_gauge()
            if binding is not None:
                with self._planning_idle:
                    self._draining = True
            stopped = (
                self.scheduler.stop(max(0.0, deadline - time.monotonic()))
                if self.scheduler is not None
                else True
            )
            if binding is None and model is None:
                return None
            if stopped:
                if binding is not None:
                    with self._planning_idle:
                        if not self._planning_idle.wait_for(
                            lambda: self._device_planners == 0,
                            max(0.0, deadline - time.monotonic()),
                        ):
                            return f"{self.label}: device planning has not finished"
                if isinstance(binding, GroupBinding):
                    try:
                        binding.executor.close(deadline)
                    except Exception as exc:
                        # Do not detach an owner that still has workers to reap.
                        return f"{self.label}: worker cleanup failed: {exc}"
                    with self.runtime._lifecycle_lock:
                        self._group_published = False
                        self.scheduler = None
                        self.binding = None
                        self._stall = None
                    return None
                self.binding = self.model = None
                if binding is not None:
                    binding.executor.close(deadline)
                elif model is not None:
                    model.close()
                return None
            forward = self.scheduler.forward if self.scheduler is not None else None
            running = (
                f"a forward of {forward.describe()} has run for "
                f"{time.monotonic() - forward.started:.0f} s"
                if forward is not None
                else "its worker has not stopped"
            )
            log.warning("%s: %s; the model stays open", self.label, running)
            return f"{self.label}: {running}"

    @property
    def stalled(self) -> str | None:
        """Why the model is stalled: the watchdog flagged its forward in flight, which has not returned."""
        stall, scheduler = self._stall, self.scheduler
        if stall is None or scheduler is None:
            return None
        return stall.reason if scheduler.forward is stall.forward else None

    def watch(self, timeout: float, now: float) -> None:
        """Flag the forward in flight once it has run longer than ``timeout`` seconds, until it returns.

        A stalled model reports ``degraded`` and takes no requests; once the
        forward returns, it takes back the state the flag replaced, unless
        another state was set meanwhile.
        """
        scheduler = self.scheduler
        forward = scheduler.forward if scheduler is not None else None
        stall = self._stall
        if forward is not None and now - forward.started > timeout:
            if stall is not None and stall.forward is forward:
                return
            reason = (
                f"a forward has run longer than --forward-timeout-seconds "
                f"({timeout:g} s): {forward.describe()}"
            )
            with self.runtime._lifecycle_lock:
                # The previous generation may have drained since we sampled it.
                if (
                    scheduler is None
                    or scheduler is not self.scheduler
                    or scheduler.forward is not forward
                    or self.runtime._stopping.is_set()
                ):
                    return
                replaced = self.health.exchange("degraded", reason)
                if stall is not None and replaced == ("degraded", stall.reason):
                    replaced = stall.replaced
                self._stall = _Stall(forward, replaced, reason)
            self.runtime.metrics.stalled_forwards.labels(model=self.label).inc()
            log.error(
                "%s: %s; GET /health/live and GET /health answer 503 until it returns",
                self.label,
                reason,
            )
        elif stall is not None:
            with self.runtime._lifecycle_lock:
                if self._stall is not stall:
                    return
                if not self.runtime._stopping.is_set() and not self._draining:
                    self.health.set_if(("degraded", stall.reason), *stall.replaced)
                self._stall = None
            log.warning(
                "%s: the forward that ran longer than --forward-timeout-seconds "
                "returned after %.0f s",
                self.label,
                now - stall.forward.started,
            )

    def _family(self, ref: PackageRef, options: RegistryOptions) -> ModelFamily:
        names = (
            [self.config.family] if self.config.family else registry.names("families")
        )
        for name in names:
            family: ModelFamily = registry.plugin("families", name).load()(options)
            if family.detect(ref):
                return family
        raise RuntimeError(
            f"no installed model family recognises {self.config.model!r}"
        )

    def answer_alone(self, surface: str, body: dict[str, Any]) -> dict[str, Any]:
        """A request's response body (without ``model``, ``usage`` and ``meta``), alone in its released forwards.

        The golden check's path, which the parity tools also measure: it ignores
        the engine arguments and the result cache, and runs before readiness.
        """
        binding = self.binding
        assert binding is not None
        request = SurfaceRequest(surface, body, None, False, time.monotonic())
        plan = self.plan(binding, request, cached=False)
        if isinstance(binding, GroupBinding) and not plan.items:
            raise VerificationError("worker reference has no items to execute")
        results = self.submit_items(plan.items, None, reference=True).result()
        return binding.frontend.finish_surface(plan, results)

    def golden_surface(self, surface: str, body: dict[str, Any]) -> dict[str, Any]:
        """The comparable values of a golden response (``LoadedModel.golden_values``)."""
        frontend = self.frontend
        assert frontend is not None
        return frontend.golden_values(surface, self.answer_alone(surface, body))

    # -- requests ------------------------------------------------------------

    def require_ready(self) -> ExecutionBinding[Any, Any]:
        binding = self.binding
        if not self.health.ready or binding is None:
            raise RuntimeServiceError(
                "not_ready", f"model {self.label} is {self.health.state}"
            )
        return binding

    def plan(
        self,
        binding: ExecutionBinding[Any, Any],
        request: SurfaceRequest,
        *,
        cached: bool,
    ) -> SurfacePlan[Any]:
        """Only planners that borrow the device participate in the shutdown drain."""
        frontend = binding.frontend
        device = frontend.plans_run_forwards
        if device:
            with self._planning_idle:
                if (
                    self._draining
                    or self.binding is not binding
                    or self.runtime._stopping.is_set()
                ):
                    raise RuntimeServiceError(
                        "not_ready", f"model {self.label} is stopping"
                    )
                self._device_planners += 1
        try:
            if cached:
                return frontend.plan_cached_surface(
                    request.surface, request, self.cache.get
                )
            return frontend.plan_surface(request.surface, request)
        finally:
            if device:
                with self._planning_idle:
                    self._device_planners -= 1
                    if not self._device_planners:
                        self._planning_idle.notify_all()

    def submit_items(
        self, items: list[Any], deadline: float | None, reference: bool = False
    ) -> Future[Results[Any]]:
        return self.submit_items_group([items], [deadline], reference=reference)[0]

    def submit_items_group(
        self,
        item_lists: list[list[Any]],
        deadlines: list[float | None],
        timing: RunTiming | None = None,
        reference: bool = False,
        alone: bool = False,
    ) -> list[Future[Results[Any]]]:
        scheduler = self.scheduler
        if scheduler is None:
            raise RuntimeServiceError("not_ready", f"the model is {self.health.state}")
        return scheduler.submit_group(
            item_lists,
            deadlines=deadlines,
            timing=timing,
            reference=reference,
            alone=alone,
        )

    def run_items_now(
        self,
        item_lists: list[list[Any]],
        deadlines: list[float | None],
        timing: RunTiming | None = None,
        left: threading.Event | None = None,
    ) -> list[Future[Results[Any]]] | None:
        """Run the group on this thread if the model's scheduler is idle (never on the event loop)."""
        scheduler = self.scheduler
        if scheduler is None:
            return None
        return scheduler.run_now(
            item_lists, deadlines=deadlines, timing=timing, left=left
        )

    def meta(
        self,
        queue_ms: float,
        compute_ms: float,
        *,
        binding: ExecutionBinding[Any, Any] | None = None,
    ) -> dict[str, Any]:
        if binding is None:
            binding = self.binding
        assert binding is not None
        info, report = binding.frontend.info, binding.report
        return {
            "model_id": info.repo or info.id,
            "revision": info.revision,
            "model_sha256": info.model_sha256,
            "dtype": report.precision,
            "numerics": self.numerics,
            "engine": report.engine,
            "accelerator": report.accelerator,
            "device": report.device_label,
            "queue_ms": round(queue_ms, 3),
            "compute_ms": round(compute_ms, 3),
        }

    def device_failure(self) -> BaseException | None:
        scheduler = self.scheduler
        return scheduler.failure if scheduler is not None else None

    def report_failure(self, failure: BaseException, reason: str) -> None:
        """Degrade the model for its scheduler's ``failure`` once, however many callers see it.

        Its health cannot tell a failure already reported: the watchdog also
        degrades a stalled forward, then restores the replaced state once
        that forward returns, even when it returned a device fault.
        """
        with self._reporting:
            if failure is self._reported:
                return
            self._reported = failure
        self.runtime.degrade(reason, self)

    # -- description ---------------------------------------------------------

    def card(self, plugins: list[dict[str, Any]]) -> dict[str, Any]:
        binding = self.binding
        # Retain ownership while starting or recovering, but don't advertise
        # requested (or previous) limits before the group has reported them.
        if binding is None or (
            isinstance(binding, GroupBinding)
            and self.health.state in ("starting", "loading")
        ):
            return {
                "id": self._configured_id or self.config.model,
                "object": "model",
                "family": self.family.name if self.family else "unknown",
                "surfaces": [],
                "ready": False,
                "status": self.health.state,
                "reason": self.health.reason,
                "golden": self.health.golden.describe(),
                "plugins": plugins,
            }
        info, report = binding.frontend.info, binding.report
        card: dict[str, Any] = {
            "id": self._configured_id or info.id,
            "object": "model",
            "owned_by": "vllm-sr",
            "family": info.family,
            "repo": info.repo,
            "revision": info.revision,
            "model_sha256": info.model_sha256,
            "manifest_sha256": info.manifest_sha256,
            "surfaces": list(info.surfaces),
            "question_types": list(info.question_types),
            "limits": dict(info.limits),
            "licence": info.licence,
            "engine_args": self.args.describe(self.shared),
            "numerics": self.numerics,
            "engine": report.engine,
            "accelerator": report.accelerator,
            "accelerator_validated": report.accelerator_validated,
            "device": report.device_label,
            "dtype": info.dtype if self.dtype == "auto" else self.dtype,
            "parameters": info.parameters,
            "ready": self.health.ready,
            "status": self.health.state,
            "reason": self.health.reason,
            "golden": self.health.golden.describe(),
            "plugins": plugins,
        }
        if info.heads:
            card["heads"] = [
                {
                    "name": head.name,
                    "kind": head.kind,
                    "labels": list(head.labels),
                    "inputs": list(head.inputs),
                    "default_threshold": head.default_threshold,
                    "thresholds": list(head.thresholds) if head.thresholds else None,
                    "overflow": head.overflow,
                    "window": (
                        {"tokens": head.window[0], "overlap": head.window[1]}
                        if head.window
                        else None
                    ),
                    "reduction": head.reduction,
                    "operating_point_sha256": head.operating_point_sha256,
                }
                for head in info.heads
            ]
        if info.embedding is not None:
            card["embedding"] = {
                "dimensions": list(info.embedding.dimensions),
                "layers": list(info.embedding.layers),
                "modalities": list(info.embedding.modalities),
                "normalized": info.embedding.normalized,
                "pooling": info.embedding.pooling,
                "input_types": list(info.embedding.input_types),
            }
        if info.rerank is not None:
            card["rerank"] = {
                "exits": [
                    {"layer": layer, "dimension": dim}
                    for layer, dim in info.rerank.exits
                ],
                "default": {
                    "layer": info.rerank.default[0],
                    "dimension": info.rerank.default[1],
                },
            }
        if info.presets:
            card["presets"] = list(info.presets)
        if "decisions" in info.surfaces:
            card["modalities"] = list(info.modalities)
            if "image" in info.modalities:
                card["image_placements"] = list(info.image_placements or ("state",))
            if info.usage is not None:
                card["usage"] = info.usage
        return card


class ProcessHealth:
    """The process's readiness: ready when every model is ready."""

    def __init__(self, runtime: Runtime):
        self._runtime = runtime

    @property
    def _models(self) -> list[ServedModel]:
        return self._runtime.served

    @property
    def ready(self) -> bool:
        return all(served.health.ready for served in self._models)

    @property
    def state(self) -> str:
        states = [served.health.state for served in self._models]
        if all(state == "ready" for state in states):
            return "ready"
        if any(state in ("starting", "loading", "warming") for state in states):
            return min(
                (s for s in states if s in ("starting", "loading", "warming")),
                key=STATE_ORDER.__getitem__,
            )
        if all(state == "failed" for state in states):
            return "failed"
        return "degraded"

    @property
    def reason(self) -> str | None:
        for served in self._models:
            if not served.health.ready:
                if len(self._models) == 1:
                    return served.health.reason
                return f"{served.label}: {served.health.reason or served.health.state}"
        return None

    def set(self, state: str, reason: str | None = None) -> None:
        for served in self._models:
            served.health.set(state, reason)

    def describe(self) -> dict[str, dict[str, Any]]:
        return {
            served.label: {
                "status": served.health.state,
                "reason": served.health.reason,
            }
            for served in self._models
        }


class _RuntimeStoppingError(Exception):
    """Loading was cancelled because runtime shutdown began."""


_LocalStepFactory = Callable[[LoadedModel[Any, Any]], LocalSteps[Any, Any, Any, Any]]


class Runtime:
    def __init__(
        self,
        config: ServeConfig,
        metrics: RuntimeMetrics | None = None,
        *,
        local_steps: Mapping[str, _LocalStepFactory] | None = None,
        group_bindings: (
            Mapping[str, Callable[[], GroupBinding[Any, Any]]] | None
        ) = None,
    ):
        self.config = config
        self.metrics = metrics or RuntimeMetrics()
        # Calls in ``_serve`` (on the event loop): a call serving alone submits jobs that need no window.
        self._serving = 0
        # Calls still being planned, with the time each was received: batching windows wait for them.
        self._planning: dict[object, float] = {}
        self._planning_lock = threading.Lock()
        models = config.served_models()
        targets = tp_targets(models)
        self.served = [ServedModel(self, model) for model in models]
        labels = [served.label for served in self.served]
        if len(labels) != len(set(labels)):
            raise ValueError("served model names must be unique")
        # Internal opt-in keyed by the configured label, never by a package alias.
        self._local_steps = dict(local_steps or {})
        for label, factory in self._local_steps.items():
            if label not in labels:
                raise ValueError(f"unknown model for local steps: {label}")
            if not callable(factory):
                raise TypeError(f"expected a local step factory for {label}")
        self._group_bindings = dict(group_bindings or {})
        for index, target in targets.items():
            owner = self.served[index]
            if owner.label in self._group_bindings:
                raise ValueError(f"conflicting worker group: {owner.label}")
            self._group_bindings[owner.label] = partial(owner._configured_group, target)
        for label, build in self._group_bindings.items():
            if label not in labels or label in self._local_steps:
                raise ValueError(f"unknown or conflicting worker group: {label}")
            if not callable(build):
                raise TypeError(f"expected a worker group factory for {label}")
        self._exit_pending = False
        self.health = ProcessHealth(self)
        self._thread: threading.Thread | None = None
        # A synchronous load can overlap shutdown just like a background load.
        self._loading: ServedModel | None = None
        # Held to start a model's worker or report it ready, and to set ``_stopping``.
        self._lifecycle_lock = threading.Condition(threading.Lock())
        self._loading_thread: threading.Thread | None = None
        self._stopping = threading.Event()

    # -- lifecycle -----------------------------------------------------------

    def start(self, *, background: bool = True) -> None:
        capped = cap_threads(self.config.threads)
        if capped:
            log.info(
                "PyTorch CPU threads %d -> %d (the container's CPUs)",
                capped["from"],
                capped["to"],
            )
        media.configure(self.config.media_workers)
        if self.config.forward_timeout_seconds > 0:
            threading.Thread(
                target=self._watch, name="vllm-srun-watchdog", daemon=True
            ).start()
        if background:
            self._thread = threading.Thread(
                target=self._load_all, name="vllm-srun-load", daemon=True
            )
            self._thread.start()
        else:
            self.load()

    def wait(self, timeout: float | None = None) -> bool:
        if self._thread is not None:
            self._thread.join(timeout)
        return self.health.ready

    def stop(self, timeout: float = STOP_SECONDS) -> list[str]:
        """Stop every model, sharing one timeout across loads, device planning and forwards.

        What still runs then, one entry per model; those models stay open. A
        load in flight starts no worker once stopping is set and frees its own
        model: it is waited for first, within the same ``timeout``, and if it
        is still running then, its model is left to it.
        """
        deadline = time.monotonic() + timeout
        with self._lifecycle_lock:
            self._stopping.set()
            # A loader may have published ready immediately before this handoff.
            # Revoke admission without overwriting an existing failure reason.
            for served in self.served:
                served.health.set_if(
                    ("ready", served.health.reason), "degraded", "runtime stopping"
                )
            self.metrics.ready.set(0)
        loader = self._thread
        if loader is not None and loader is not threading.current_thread():
            loader.join(max(0.0, deadline - time.monotonic()))
        with self._lifecycle_lock:
            if self._loading_thread is not threading.current_thread():
                self._lifecycle_lock.wait_for(
                    lambda: self._loading is None, max(0.0, deadline - time.monotonic())
                )
            loading = self._loading
        abandoned = (
            [] if loading is None else [f"{loading.label}: its load has not finished"]
        )
        models = [served for served in self.served if served is not loading]
        # Every worker stops taking work before any is waited for, so a hung
        # forward leaves the other models the whole timeout.
        for served in models:
            scheduler = served.scheduler
            if scheduler is not None:
                scheduler.stop(0)
        failure = None
        for served in models:
            try:
                running = served.stop(max(0.0, deadline - time.monotonic()))
                if running is not None:
                    abandoned.append(running)
            except Exception as exc:
                # One plugin's close must not strand other models' workers.
                log.exception("Failed to close model %s", served.label)
                if failure is None:
                    failure = exc
        media.stop()
        if failure is not None:
            raise failure
        return abandoned

    def stalls(self) -> list[str]:
        """Why the process is not live: each model whose forward has run past the forward timeout."""
        return [
            f"{served.label}: {reason}"
            for served in self.served
            if (reason := served.stalled) is not None
        ]

    def _watch(self) -> None:
        """Flag stalled forwards (``ServedModel.watch``) until the runtime stops."""
        timeout = self.config.forward_timeout_seconds
        while not self._stopping.wait(min(WATCH_SECONDS, timeout / 4)):
            now = time.monotonic()
            for served in self.served:
                served.watch(timeout, now)

    def load(self) -> None:
        """Load every model in order, then ``freeze_heap``; the first failure is raised (foreground start)."""
        if self.config.autotune_cache:
            freeze_autotune(self.config.autotune_cache)
        use_digest_cache(self.config.digest_cache)
        for served in self.served:
            self._load_one(served)
            self._ready_gauge()
        freeze_heap()

    def _recover_group(self, label: str, timeout: float = STOP_SECONDS) -> None:
        """Explicitly rebuild only a failed replica. Never replay previous work."""
        if label not in self._group_bindings:
            raise ValueError(f"no worker group for {label}")
        served = next(model for model in self.served if model.label == label)
        self._load_one(served, recover=timeout)
        self._ready_gauge()

    def _load_one(self, served: ServedModel, *, recover: float | None = None) -> None:
        """Hand off cleanup to stop() atomically, or finish it on the loader."""
        with self._lifecycle_lock:
            if self._stopping.is_set() or self._exit_pending:
                raise _RuntimeStoppingError("runtime shutdown began before loading")
            if self._loading is not None:
                raise RuntimeError("another model load is in progress")
            self._loading = served
            self._loading_thread = threading.current_thread()
        try:
            if recover is not None:
                # The loader owns the entire transition, including cleanup.
                state = served.health.state
                if (
                    state not in ("failed", "degraded")
                    or (state == "degraded" and served.device_failure() is None)
                    or served.stalled is not None
                    or (self._thread is not None and self._thread.is_alive())
                ):
                    raise RuntimeError("worker group has not failed")
                remaining = served.stop(recover)
                if remaining is not None:
                    raise _IncompleteShutdownError(remaining)
                if self._stopping.is_set() or self._exit_pending:
                    raise _RuntimeStoppingError("shutdown during worker recovery")
            served.load()
            with self._lifecycle_lock:
                if not self._stopping.is_set():
                    self._finish_loading()
                    return
            # stop() may have timed out and left the model to us.
            if served.stop() is None:
                served.scheduler = None
            raise _RuntimeStoppingError("runtime shutdown began during model loading")
        except BaseException:
            with self._lifecycle_lock:
                self._finish_loading()
            raise

    def _finish_loading(self) -> None:
        """Release the loader's claim under the lifecycle lock."""
        self._loading = None
        self._loading_thread = None
        self._lifecycle_lock.notify_all()

    def _load_all(self) -> None:
        """Load every model in order, then reload the ones that failed with back-off.

        A model whose package or golden answers are wrong, whose package
        cannot honour its arguments (``UnsupportedArgumentError``), whose
        ``--device`` is a wrong name, an index its accelerator does not have or
        CUDA where it is not available, or that no device it may use can serve
        (all ``UnsupportedDeviceError``), stays failed at once. Any other
        failure (another accelerator that is not available, no device with
        enough free memory, a download, a busy device) is retried
        ``load_attempts`` times in all, waiting ``load_retry_seconds`` and
        doubling up to 300 s, while the model reports ``loading``. The other
        models of its device keep serving while an attempt reads the weights
        (``Engine.read``) and wait for its device work: the copy to the device,
        the family's load and the golden check. Every pass ends with
        ``freeze_heap``.
        """
        if self.config.autotune_cache:
            freeze_autotune(self.config.autotune_cache)
        use_digest_cache(self.config.digest_cache)
        pending = list(self.served)
        attempts = max(1, self.config.load_attempts)
        for attempt in range(1, attempts + 1):
            retry = []
            for served in pending:
                try:
                    self._load_one(served)
                except _RuntimeStoppingError:
                    return
                except (
                    _IncompleteShutdownError,
                    DependencyError,
                    PackageError,
                    UnsupportedArgumentError,
                    UnsupportedDeviceError,
                    VerificationError,
                ) as exc:
                    log.error("loading %s failed: %s", served.label, exc)
                    served.health.set("failed", f"{type(exc).__name__}: {exc}")
                except Exception as exc:
                    failure = f"{type(exc).__name__}: {exc}"
                    if attempt == attempts:
                        log.error("loading %s failed: %s", served.label, failure)
                        served.health.set("failed", failure)
                    else:
                        log.warning(
                            "loading %s failed, retrying: %s", served.label, failure
                        )
                        served.health.set(
                            "loading",
                            f"retrying after {failure} (attempt {attempt} of {attempts})",
                        )
                        retry.append(served)
                self._ready_gauge()
            freeze_heap()
            if not retry:
                return
            release_device_cache()
            delay = min(self.config.load_retry_seconds * 2 ** (attempt - 1), 300.0)
            if self._stopping.wait(delay):
                return
            pending = retry

    def _ready_gauge(self) -> None:
        with self._lifecycle_lock:
            if self._stopping.is_set():
                return
            self.metrics.ready.set(1 if self.health.ready else 0)

    # -- routing -------------------------------------------------------------

    def lookup(self, name: Any) -> ServedModel:
        """The model a request names; optional while the process serves one model."""
        if name is None:
            if len(self.served) == 1:
                return self.served[0]
            raise RuntimeServiceError(
                "invalid_request",
                "model is required: this runtime serves "
                + ", ".join(sorted(served.label for served in self.served)),
            )
        if not isinstance(name, str):
            raise RuntimeServiceError("invalid_request", "model must be a string")
        for served in self.served:
            if served.served_id == name:
                return served
        for served in self.served:
            if served.accepts(name):
                return served
        raise RuntimeServiceError(
            "model_not_found",
            f"this runtime serves {', '.join(sorted(s.label for s in self.served))}, not {name}",
        )

    def _options(
        self,
        frontend: FamilyFrontend[Any, Any],
        surface: str,
        body: dict[str, Any],
        received: float | None = None,
    ) -> tuple[float | None, bool, float]:
        """Generic options; ``received`` is when the HTTP request arrived (default now).

        Every task of one bundle shares ``received``, so equal ``deadline_ms``
        values give equal deadlines.
        """
        options = body.get("options") or {}
        allowed = GENERIC_OPTIONS | SURFACE_OPTIONS[surface] | frontend.request_options
        for removed, message in REMOVED_OPTIONS.items():
            if isinstance(options, dict) and removed in options:
                raise RuntimeServiceError("invalid_request", message)
        if not isinstance(options, dict) or set(options) - allowed:
            raise RuntimeServiceError(
                "invalid_request", f"options accepts only {sorted(allowed)}"
            )
        if received is None:
            received = time.monotonic()
        deadline = None
        if "deadline_ms" in options:
            value = options["deadline_ms"]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise RuntimeServiceError(
                    "invalid_request", "options.deadline_ms must be a positive number"
                )
            deadline = received + float(value) / 1000.0
        return_meta = options.get("return_meta", False)
        if not isinstance(return_meta, bool):
            raise RuntimeServiceError(
                "invalid_request", "options.return_meta must be a boolean"
            )
        if not isinstance(options.get("long_context", False), bool):
            raise RuntimeServiceError(
                "invalid_request", "options.long_context must be a boolean"
            )
        return deadline, return_meta, received

    # -- every surface -------------------------------------------------------

    def prepare(
        self,
        surface: str,
        body: Any,
        received: float | None = None,
        part: bool = False,
    ) -> Prepared:
        """Validate a surface request and plan it for its model (runs off the event loop).

        ``part`` marks one entry of a decisions batch (``states``).
        """
        if surface not in SURFACES:
            raise RuntimeServiceError("invalid_request", f"unknown surface {surface!r}")
        if len(self.served) == 1:
            self.served[0].require_ready()
        if not isinstance(body, dict):
            raise RuntimeServiceError(
                "invalid_request", "the request body must be a JSON object"
            )
        unknown = set(body) - SURFACE_FIELDS[surface]
        if unknown:
            raise RuntimeServiceError(
                "invalid_request", f"unknown request fields: {sorted(unknown)}"
            )
        served = self.lookup(body.get("model"))
        binding = served.require_ready()
        frontend = binding.frontend
        if surface not in frontend.info.surfaces:
            raise RuntimeServiceError(
                "unsupported_surface",
                f"model {served.label} does not serve /v1/{surface}",
            )
        deadline, return_meta, received = self._options(
            frontend, surface, body, received
        )
        roles = IMPLICIT_ROLES
        if surface == "decisions":
            try:
                roles = read_roles(body)
            except ValueError as exc:
                raise RuntimeServiceError("invalid_request", str(exc)) from exc
            if isinstance(body.get("questions"), dict):
                body = {
                    **body,
                    "questions": normalize_presets(
                        body["questions"], frontend.info.presets
                    ),
                }
        request = SurfaceRequest(surface, body, deadline, return_meta, received, part)
        token = REQUEST_ROLES.set(roles)
        try:
            plan = served.plan(binding, request, cached=served.cache.entries > 0)
        except UnsupportedSurfaceError as exc:
            raise RuntimeServiceError("unsupported_surface", str(exc)) from exc
        except ValueError as exc:
            raise RuntimeServiceError.invalid(exc) from exc
        finally:
            REQUEST_ROLES.reset(token)
        return Prepared(served, binding, request, plan)

    def finish(
        self, prepared: Prepared, results: Any, queue_ms: float, compute_ms: float
    ) -> dict[str, Any]:
        served, request, plan = prepared.served, prepared.request, prepared.plan
        # Shutdown can detach the load between result delivery and this call.
        binding = prepared.binding
        frontend = binding.frontend
        body = frontend.finish_surface(plan, results)
        if request.surface == "decisions":
            for answer in body.get("answers", {}).values():
                if isinstance(answer, dict):
                    with_reason(answer)
        for kind, outcome in frontend.outcomes(request.surface, body):
            self.metrics.questions.labels(type=kind, outcome=outcome).inc()
        response: dict[str, Any] = {
            "model": served._configured_id or frontend.info.id,
            **body,
        }
        response.setdefault(
            "usage", {"input_tokens": plan.input_tokens, "output_tokens": 0}
        )
        if request.return_meta:
            response["meta"] = {
                **served.meta(queue_ms, compute_ms, binding=binding),
                **response.get("meta", {}),
            }
        self.metrics.input_tokens.inc(plan.input_tokens)
        return response

    async def call(
        self,
        surface: str,
        body: Any,
        size: int | None = None,
        timing: ServerTiming | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Serve one surface request; returns (HTTP status, body).

        ``size`` is the request's encoded size: small requests are planned on
        the event loop, larger ones on a worker thread. ``timing`` receives
        the request's phases.
        """
        return (await self._serve([(surface, body)], size, timing))[0]

    async def bundle(
        self,
        body: Any,
        size: int | None = None,
        timing: ServerTiming | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Serve every task of a bundle at once; results keep task order."""
        try:
            tasks = self._bundle_tasks(body)
        except RuntimeServiceError as exc:
            return exc.status, exc.body()
        outcomes = await self._serve(
            [(surface, task_body) for _, surface, task_body in tasks], size, timing
        )
        results = []
        for (task_id, surface, _), (status, response) in zip(
            tasks, outcomes, strict=True
        ):
            if status == HTTPStatus.OK:
                results.append({"id": task_id, "status": status, surface: response})
            else:
                results.append({"id": task_id, "status": status, **response})
        self.metrics.bundle_tasks.observe(len(tasks))
        return 200, {"results": results}

    def _prepare_outcome(
        self, surface: str, body: Any, received: float, part: bool = False
    ) -> Prepared | tuple[int, dict[str, Any]]:
        try:
            return self.prepare(surface, body, received, part)
        except Exception as exc:
            return _error_outcome(exc)

    def _prepare_and_run(
        self,
        surface: str,
        body: Any,
        part: bool,
        received: float,
        timing: ServerTiming,
        left: threading.Event,
    ) -> tuple[Prepared | tuple[int, dict[str, Any]], _Lookup | None]:
        """Plan one request off the event loop and run it here if its model is idle, until its caller ``left``."""
        prepared = self._prepare_outcome(surface, body, received, part)
        timing.tokenize = time.monotonic() - received
        if not isinstance(prepared, Prepared):
            return prepared, None
        lookup = self._lookup([(0, prepared)])
        lookup.submitted = time.monotonic()
        try:
            lookup.futures = prepared.served.run_items_now(
                lookup.misses, [prepared.request.deadline], lookup.run, left
            )
        except Exception as exc:
            lookup.futures = exc
        if lookup.futures is None:
            lookup.submitted = None
        return prepared, lookup

    async def _serve(
        self,
        requests: list[tuple[str, Any]],
        size: int | None = None,
        timing: ServerTiming | None = None,
    ) -> list[tuple[int, dict[str, Any]]]:
        """Plan every request, run each model's share as one job group, finish in order.

        A group holds a model's tasks, whatever their deadlines: each job
        keeps its own. A lone request planned off the event loop runs
        on its planning thread when its model's scheduler is idle. A decisions
        batch (``states``) runs as one request per entry, in its model's
        group, and their answers join into its response.
        """
        if timing is None:
            timing = ServerTiming()
        call = object()
        with self._planning_lock:
            self._planning[call] = time.monotonic()
        token = _CALL.set(call)
        self._serving += 1
        try:
            return await self._serve_requests(requests, size, timing)
        finally:
            self._serving -= 1
            _CALL.reset(token)
            with self._planning_lock:
                self._planning.pop(call, None)

    def planning_before(self, opened: float) -> bool:
        """Whether a call received before ``opened`` is still being planned (``Scheduler.planning``)."""
        with self._planning_lock:
            return any(received < opened for received in self._planning.values())

    def _reads_assets(self, body: dict[str, Any]) -> bool:
        """Whether the model a decisions request names reads its assets itself (``LoadedModel.reads_assets``)."""
        try:
            served = self.lookup(body.get("model"))
        except RuntimeServiceError:
            return False
        frontend = served.frontend
        return frontend is not None and frontend.reads_assets

    def _planned(self) -> None:
        """The current call's requests are planned: batching windows stop waiting for it."""
        call = _CALL.get()
        if call is not None:
            with self._planning_lock:
                self._planning.pop(call, None)

    async def _serve_requests(
        self,
        requests: list[tuple[str, Any]],
        size: int | None,
        timing: ServerTiming,
    ) -> list[tuple[int, dict[str, Any]]]:
        received = time.monotonic()
        parts: list[tuple[str, Any, bool]] = []
        # Per request: where its parts start, and its batch entries' names or
        # the error it already has.
        joins: list[tuple[int, list[str] | None, _Outcome | None]] = []
        for surface, sent in requests:
            body = sent
            try:
                if (
                    surface == "decisions"
                    and isinstance(sent, dict)
                    and not self._reads_assets(sent)
                ):
                    # Assets are checked once for the whole request: every one must be
                    # used somewhere in it, whichever of its states uses it.
                    body = assetlib.prepare(sent, self.config.max_request_bytes)
                split = split_states(body) if surface == "decisions" else None
            except ValueError as exc:
                failed = _error_outcome(RuntimeServiceError.invalid(exc))
                joins.append((len(parts), None, failed))
                continue
            if split is None:
                joins.append((len(parts), None, None))
                parts.append((surface, body, False))
                continue
            bodies, names = split
            joins.append((len(parts), names, None))
            parts.extend((surface, state_body, True) for state_body in bodies)
        outcomes = await self._serve_parts(parts, size, timing, received)
        joined = []
        for start, states, error in joins:
            if error is not None:
                joined.append(error)
            elif states is None:
                joined.append(outcomes[start])
            else:
                end = start + len(states)
                entries = [body for _, body, _ in parts[start:end]]
                joined.append(join_states(outcomes[start:end], states, entries))
        return joined

    async def _serve_parts(
        self,
        requests: list[tuple[str, Any, bool]],
        size: int | None,
        timing: ServerTiming,
        received: float,
    ) -> list[tuple[int, dict[str, Any]]]:
        if not requests:
            return []
        lookups: list[_Lookup | None] = [None] * len(requests)
        # A served model that runs forwards while planning moves every small request
        # off the event loop, whichever model it names.
        if (
            size is not None
            and size <= INLINE_PLAN_BYTES
            and not any(
                (frontend := served.frontend) is not None
                and frontend.plans_run_forwards
                for served in self.served
            )
        ):
            planned = [
                self._prepare_outcome(surface, body, received, part)
                for surface, body, part in requests
            ]
            timing.tokenize = time.monotonic() - received
        elif len(requests) == 1:
            from anyio import to_thread

            # The thread runs on when this task is cancelled (the client left); it stops between batches.
            # Starlette's run_in_threadpool would wait for it to end first, with anyio 4.17 or newer.
            left = threading.Event()
            try:
                prepared, lookups[0] = await to_thread.run_sync(
                    partial(
                        self._prepare_and_run, *requests[0], received, timing, left
                    ),
                    abandon_on_cancel=True,
                )
            except asyncio.CancelledError:
                left.set()
                raise
            planned = [prepared]
        else:
            from starlette.concurrency import run_in_threadpool

            planned = await asyncio.gather(
                *(
                    run_in_threadpool(
                        self._prepare_outcome, surface, body, received, part
                    )
                    for surface, body, part in requests
                )
            )
            timing.tokenize = time.monotonic() - received
        if lookups[0] is not None:
            first = planned[0]
            assert isinstance(first, Prepared)
            outcomes: list[tuple[int, dict[str, Any]] | None] = [None]
            await self._run_group([(0, first)], outcomes, timing, lookups[0])
            return [outcome for outcome in outcomes if outcome is not None]
        outcomes = [None] * len(requests)
        groups: dict[int, list[tuple[int, Prepared]]] = {}
        for index, prepared in enumerate(planned):
            if isinstance(prepared, Prepared):
                groups.setdefault(id(prepared.binding), []).append((index, prepared))
            else:
                outcomes[index] = prepared
        await asyncio.gather(
            *(self._run_group(members, outcomes, timing) for members in groups.values())
        )
        return [outcome for outcome in outcomes if outcome is not None]

    def _lookup(self, members: list[tuple[int, Prepared]]) -> _Lookup:
        served = members[0][1].served
        values: dict[tuple[int, int], Any] = {}
        misses: list[list[Any]] = []
        slots: list[list[tuple[int, int, str | None]]] = []
        for member, (_, prepared) in enumerate(members):
            items, member_slots = [], []
            found: list[tuple[Any, str | None, bool, Any]] = []
            for position, item in enumerate(prepared.plan.items):
                observed = prepared.plan.cache_lookups.get(position)
                key = (
                    getattr(item, "cache_key", None)
                    if served.cache.entries > 0 or observed is not None
                    else None
                )
                hit, value = (
                    (False, None) if key is None else observed or served.cache.get(key)
                )
                found.append((item, key, hit, value))
            partial = {
                getattr(item, "cache_group", None)
                for item, _, hit, _ in found
                if not hit
            } - {None}
            for position, (item, key, cached, value) in enumerate(found):
                hit = cached and getattr(item, "cache_group", None) not in partial
                if cached:
                    values[(member, position)] = value
                if key is not None:
                    self.metrics.result_cache.labels(
                        model=served.label, outcome="hit" if hit else "miss"
                    ).inc()
                if hit:
                    continue
                items.append(item)
                member_slots.append((member, position, key))
            misses.append(items)
            slots.append(member_slots)
        return _Lookup(values, misses, slots)

    async def _run_group(
        self,
        members: list[tuple[int, Prepared]],
        outcomes: list[tuple[int, dict[str, Any]] | None],
        timing: ServerTiming,
        lookup: _Lookup | None = None,
    ) -> None:
        """Run one model's job group; every member is answered from its own jobs."""
        served = members[0][1].served
        binding = members[0][1].binding
        cache = served.cache
        if lookup is None:
            lookup = self._lookup(members)
        values, slots = lookup.values, lookup.slots
        submitted = lookup.submitted or time.monotonic()
        try:
            futures = lookup.futures
            if isinstance(futures, BaseException):
                raise futures
            if isinstance(binding, GroupBinding):
                # A load may have retired between tokenization and submission.
                # Pin the scheduler before checking identity, including cache hits.
                scheduler = served.scheduler
                if scheduler is None or served.require_ready() is not binding:
                    raise RuntimeServiceError("not_ready", "worker group replaced")
                binding.executor.check_alive()
                futures = scheduler.submit_group(
                    lookup.misses,
                    deadlines=[prepared.request.deadline for _, prepared in members],
                    timing=lookup.run,
                    alone=self._serving == 1,
                )
            elif futures is None:
                futures = served.submit_items_group(
                    lookup.misses,
                    [prepared.request.deadline for _, prepared in members],
                    lookup.run,
                    alone=self._serving == 1,
                )
        except Exception as exc:
            for index, _ in members:
                outcomes[index] = _error_outcome(exc)
            return
        finally:
            # Not before its jobs are queued: a window that stops waiting for this call must find them.
            self._planned()
        results = await asyncio.gather(
            *(asyncio.wrap_future(future) for future in futures),
            return_exceptions=True,
        )
        # A supervised group reports on its own scheduler before settling jobs.
        # A later generation may already be serving by the time we resume.
        if any(
            isinstance(result, BaseException) for result in results
        ) and not isinstance(binding, GroupBinding):
            failure = served.device_failure()
            if failure is not None:
                served.report_failure(failure, f"{type(failure).__name__}: {failure}")
        finished = time.monotonic()
        compute_ms = (finished - submitted) * 1000.0
        for member, (index, prepared) in enumerate(members):
            member_results = results[member]
            if isinstance(member_results, BaseException):
                outcomes[index] = _error_outcome(member_results)
                continue
            for offset, (_, position, key) in enumerate(slots[member]):
                if isinstance(member_results, Expired):
                    # An item cached but run again with its group keeps its cached value.
                    values.setdefault((member, position), DEADLINE)
                    continue
                value = member_results[offset]
                values[(member, position)] = value
                if key is not None and value is not DEADLINE and value is not None:
                    if isinstance(binding, GroupBinding):
                        binding.executor.publish_cache(partial(cache.put, key, value))
                    else:
                        cache.put(key, value)
            count = len(prepared.plan.items)
            item_values = [values[(member, position)] for position in range(count)]
            if count and all(value is DEADLINE for value in item_values):
                results_for_member: Any = DEADLINE
            else:
                results_for_member = item_values
            queue_ms = (submitted - prepared.request.received) * 1000.0
            try:
                outcomes[index] = (
                    200,
                    self.finish(prepared, results_for_member, queue_ms, compute_ms),
                )
            except Exception as exc:
                outcomes[index] = _error_outcome(exc)
        timing.ran(lookup.run, submitted, finished, time.monotonic())

    def _bundle_tasks(self, body: Any) -> list[tuple[str, str, dict[str, Any]]]:
        if not isinstance(body, dict) or set(body) - {"tasks", "options"}:
            raise RuntimeServiceError(
                "invalid_request", "a bundle is an object with tasks and options"
            )
        tasks = body.get("tasks")
        if not isinstance(tasks, list) or not tasks:
            raise RuntimeServiceError(
                "invalid_request", "tasks must be a nonempty list"
            )
        if len(tasks) > self.config.max_bundle_tasks:
            raise RuntimeServiceError(
                "request_too_large",
                f"a bundle holds at most {self.config.max_bundle_tasks} tasks",
            )
        options = body.get("options") or {}
        if not isinstance(options, dict) or set(options) - {"deadline_ms"}:
            raise RuntimeServiceError(
                "invalid_request", "bundle options accept only deadline_ms"
            )
        bundle_deadline = options.get("deadline_ms")
        if bundle_deadline is not None and (
            isinstance(bundle_deadline, bool)
            or not isinstance(bundle_deadline, (int, float))
            or not math.isfinite(bundle_deadline)
            or bundle_deadline <= 0
        ):
            raise RuntimeServiceError(
                "invalid_request", "options.deadline_ms must be a positive number"
            )
        parsed: list[tuple[str, str, dict[str, Any]]] = []
        seen: set[str] = set()
        for index, task in enumerate(tasks):
            surfaces = (
                [key for key in task if key in SURFACES]
                if isinstance(task, dict)
                else []
            )
            task_id = task.get("id") if isinstance(task, dict) else None
            if (
                not isinstance(task_id, str)
                or not task_id
                or len(surfaces) != 1
                or set(task) - {"id", *SURFACES}
                or not isinstance(task[surfaces[0]], dict)
            ):
                raise RuntimeServiceError(
                    "invalid_request",
                    f"tasks[{index}] needs an id and exactly one surface body "
                    f"({', '.join(SURFACES)})",
                )
            if task_id in seen:
                raise RuntimeServiceError(
                    "invalid_request", f"duplicate task id {task_id!r}"
                )
            seen.add(task_id)
            surface = surfaces[0]
            task_body = dict(task[surface])
            if bundle_deadline is not None:
                task_options = task_body.get("options")
                task_options = (
                    dict(task_options) if isinstance(task_options, dict) else {}
                )
                own = task_options.get("deadline_ms")
                if (
                    not isinstance(own, (int, float))
                    or isinstance(own, bool)
                    or own > bundle_deadline
                ):
                    task_options["deadline_ms"] = bundle_deadline
                task_body["options"] = task_options
            parsed.append((task_id, surface, task_body))
        return parsed

    def device_failure(self) -> BaseException | None:
        for served in self.served:
            failure = served.device_failure()
            if failure is not None:
                return failure
        return None

    def degrade(self, reason: str, served: ServedModel) -> None:
        served.health.set("degraded", reason)
        self._ready_gauge()
        if self.config.exit_on_device_error:
            self._exit_pending = True
            log.error("device failure, exiting for a clean restart: %s", reason)
            threading.Timer(0.5, lambda: os._exit(3)).start()

    # -- description ---------------------------------------------------------

    def model_cards(self) -> list[dict[str, Any]]:
        plugins = [
            entry.describe()
            for kind in registry.GROUPS
            for entry in registry.discover()[kind].values()
        ]
        return [served.card(plugins) for served in self.served]


def with_overrides(config: ServeConfig, **changes: Any) -> ServeConfig:
    return replace(config, **changes)


_Outcome = tuple[int, dict[str, Any]]


def _error_outcome(error: BaseException) -> tuple[int, dict[str, Any]]:
    """The contract's error answer for an exception from planning or running a request."""
    if isinstance(error, RuntimeServiceError):
        return error.status, error.body()
    internal = RuntimeServiceError("internal_error", f"{type(error).__name__}: {error}")
    return 500, internal.body()
