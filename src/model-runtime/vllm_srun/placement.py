"""Choose an accelerator and device for a model under a memory budget."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from . import dtypes
from .config import TP_WIDTHS, ModelConfig
from .errors import PackageError, PlacementError, UnsupportedDeviceError
from .plugins import registry
from .plugins.base import Accelerator, DeviceInfo, ModelSpec
from .registry.artifacts import safetensors_header

DEVICE = re.compile(r"(?P<kind>[a-z][a-z0-9_]*)(?::(?P<index>\d+))?\Z")
DTYPE_BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}
FP32_BYTES = DTYPE_BYTES["float32"]
ACTIVATION_RESERVE = 2 << 30
# Weights held exactly in a 16-bit dtype get this share of their size again:
# in Engine mode on MI325X the six Decision 3.0 models peaked 1.4 to 1.7 GiB
# above their BF16 weights while loading and answering the model card's text,
# image and video requests (docs/records/decision3-device-memory.md).
RESIDENT_HEADROOM = 0.10
GIB = 1 << 30


@dataclass(frozen=True)
class Placement:
    accelerator: Accelerator
    device: DeviceInfo
    estimated_bytes: int
    # Linear weights stored in BF16 stay in BF16 on a CPU that computes FP32 (``accel.widened_linear``).
    keeps_stored: bool = False


def parse_device(value: str) -> tuple[str, int | None]:
    """``auto``, or a registered accelerator's name with an optional ``:N`` device index."""
    match = DEVICE.fullmatch(value.strip().lower())
    names = registry.names("accelerators")
    if not match or (match["kind"] != "auto" and match["kind"] not in names):
        raise UnsupportedDeviceError(
            f"--device must be auto or one of {', '.join(names)}, optionally with :N; got {value!r}"
        )
    index = match["index"]
    return match["kind"], int(index) if index is not None else None


@dataclass(frozen=True)
class TPPlacement:
    """One process-local replica slot, independent of rank and device ordinal.

    A restart keeps this slot but gets a fresh Replica.epoch. Each device
    index is local to its accelerator and listed in logical rank order.
    """

    replica_id: int
    accelerator: str
    devices: tuple[int, ...]


def _tp_placement(index: int, device: str, size: int) -> TPPlacement:
    if not isinstance(device, str):
        raise ValueError("device must be an ordered device list string")
    parts = [part.strip().lower() for part in device.split(",")]
    kind, _, _ = parts[0].partition(":")
    if len(parts) != size or size not in TP_WIDTHS.get(kind, ()):
        raise ValueError(
            f"tensor_parallel_size {size} requires {size} explicit devices "
            "(two CUDA GPUs or two or four NPUs)"
        )
    indices = [part.removeprefix(f"{kind}:") for part in parts]
    if any(not (part.isascii() and part.isdecimal()) for part in indices):
        raise ValueError("expected device indices in rank order, e.g. npu:3,npu:1")
    devices = tuple(map(int, indices))
    if len(set(devices)) != size:
        raise ValueError("tensor parallelism requires distinct devices")
    return TPPlacement(index, kind, devices)


def _local_device(device: str, grouped: set[str]) -> tuple[str, int] | None:
    """Known independent accelerators cannot occupy a grouped device. Aliases may."""
    value = device.strip().lower() if isinstance(device, str) else ""
    match = DEVICE.fullmatch(value)
    if match:
        kind = match["kind"]
        if kind in grouped:
            if match["index"] is not None:
                return kind, int(match["index"])
        elif kind in ("cpu", "cuda", "rocm", "xpu", "mps", "npu"):
            return None
    raise ValueError("an explicit, disjoint device is required alongside TP")


def tp_targets(models: Sequence[ModelConfig]) -> dict[int, TPPlacement]:
    """Resolve ownership before loading any accelerator in the parent."""
    groups: dict[int, TPPlacement] = {}
    owners: dict[tuple[str, int], int] = {}
    for index, model in enumerate(models):
        try:
            model.validate_parallelism()
            size = model.tensor_parallel_size
            if size == 1:
                continue
            target = _tp_placement(index, model.device, size)
        except ValueError as exc:
            raise ValueError(f"models[{index}]: {exc}") from exc
        groups[index] = target
        for device in target.devices:
            kind = target.accelerator
            other = owners.setdefault((kind, device), index)
            if other != index:
                raise ValueError(
                    f"models[{index}] and models[{other}] overlap on {kind}:{device}"
                )
    if not groups:
        return groups

    # Ordinary models may share a device with one another but not a TP rank.
    grouped = {target.accelerator for target in groups.values()}
    for index, model in enumerate(models):
        if index in groups:
            continue
        try:
            local = _local_device(model.device, grouped)
        except ValueError as exc:
            raise ValueError(f"models[{index}]: {exc}") from exc
        if local is not None and local in owners:
            raise ValueError(
                f"models[{index}] and models[{owners[local]}] overlap on "
                f"{local[0]}:{local[1]}"
            )
    return groups


def auto_order() -> list[str]:
    """The accelerators ``--device auto`` tries, by their ``auto_priority``."""
    ranked = []
    for name in registry.names("accelerators"):
        priority = registry.plugin("accelerators", name).load().auto_priority
        if priority is not None:
            ranked.append((priority, name))
    return [name for _, name in sorted(ranked)]


def device_kind(device: str) -> str:
    """The accelerator a ``--device`` value lands on; ``auto`` takes the first available in ``auto_order``."""
    kind, _ = parse_device(device)
    if kind != "auto":
        return kind
    for name in auto_order():
        if registry.instantiate("accelerators", name).available():
            return name
    return "cpu"


def lands_on_cpu(device: str) -> bool:
    """Whether ``device_kind`` is the CPU; a wrong device name lands nowhere."""
    try:
        return device_kind(device) == "cpu"
    except UnsupportedDeviceError:
        return False


def check_device(model: str, device: str) -> None:
    """Refuse a ``--device`` this host has no such device for, before the model is resolved.

    A wrong name, or an index the accelerator does not have, is final
    (``UnsupportedDeviceError``). An accelerator that is not available, or lists
    no device yet, may still be starting, so it is retried; except CUDA, whose
    first device count PyTorch keeps until the process exits.
    """
    kind, index = parse_device(device)
    if kind == "auto":
        return
    refused = f"no device can serve {model}: {kind}"
    absent = UnsupportedDeviceError if kind == "cuda" else PlacementError
    accelerator = registry.instantiate("accelerators", kind)
    if not accelerator.available():
        raise absent(f"{refused}: not available on this host")
    if index is None:
        return
    devices = accelerator.devices()
    if any(d.index == index for d in devices):
        return
    error = UnsupportedDeviceError if devices else absent
    raise error(f"{refused}: no device {index}")


def resident_dtype(spec: ModelSpec, accelerator: str) -> str:
    """The dtype ``accelerator`` holds the model's backbone weights in."""
    policy = spec.dtype
    if accelerator == "cpu":
        return policy.cpu_weights or policy.weights
    return policy.gpu_weights or policy.weights


def lm_head_parameters(spec: ModelSpec) -> int:
    """A grafted LM head's parameters (read from its header): held beside the backbone, outside its count."""
    head = spec.backbone.lm_head
    if head is None or head.tied or head.weight_file is None:
        return 0
    entry = safetensors_header(head.weight_file).get(head.tensor)
    if not isinstance(entry, dict) or not entry.get("shape"):
        raise PackageError(f"{head.weight_file.name} has no {head.tensor}")
    return math.prod(int(size) for size in entry["shape"])


def estimate_bytes(
    spec: ModelSpec,
    parameters: int,
    accelerator: str,
    bf16_parameters: int = 0,
    stored: int = 0,
) -> int:
    """The weights in the dtype ``accelerator`` holds them in, plus an activation reserve.

    Weights a family holds in BF16 there (``gpu_weights`` / ``cpu_weights``)
    count two bytes each plus ``RESIDENT_HEADROOM``, and so do the
    ``bf16_parameters`` a ``bf16_resident`` family holds in BF16 on a GPU, its
    BF16-stored Linear weights (docs/records/bf16-resident-device-memory.md),
    and the ``stored`` ones a CPU that computes FP32 keeps
    (``Placement.keeps_stored``); the rest count as FP32. The reserve covers
    loading and ordinary requests: inputs of tens of thousands of tokens need
    more, and a forward that runs out of device memory fails only its own
    requests. A quantized checkpoint counts its files instead.
    """
    width = DTYPE_BYTES.get(resident_dtype(spec, accelerator), FP32_BYTES)
    held = parameters if width < FP32_BYTES else 0
    if width == FP32_BYTES and accelerator != "cpu" and spec.dtype.bf16_resident:
        width, held = DTYPE_BYTES["bfloat16"], min(bf16_parameters, parameters)
    elif width == FP32_BYTES and stored:
        width, held = DTYPE_BYTES["bfloat16"], min(stored, parameters)
    weights = held * width
    if spec.backbone.quantized is not None:
        # Quantized weights load as stored; the files bound them (the rest is BF16).
        weights = sum(path.stat().st_size for path in spec.backbone.weight_files)
        held = parameters
    weights += int(weights * RESIDENT_HEADROOM)
    return weights + (parameters - held) * FP32_BYTES + ACTIVATION_RESERVE


def place(
    spec: ModelSpec,
    device: str,
    parameters: int,
    memory_budget_gib: float | None = None,
    bf16_parameters: int = 0,
    dtype: str = "auto",
    cpu_bf16: bool = True,
    stored_bf16: Callable[[], int] | None = None,
) -> Placement:
    """A device for ``spec`` at ``dtype`` (``--dtype``), which decides the dtypes its weights are held in.

    ``cpu_bf16`` lets ``auto`` hold BF16 on a CPU class with its own BF16 references (``dtypes.on_host``).
    ``stored_bf16`` counts the Linear weights a CPU can keep as stored, in BF16. It is asked only where the
    FP32 weights do not fit the CPU's free memory or the budget, and then they are kept (``keeps_stored``).
    """
    kind, index = parse_device(device)
    budget = int(memory_budget_gib * GIB) if memory_budget_gib else None
    candidates = auto_order() if kind == "auto" else [kind]
    gpu_reasons: list[str] = []
    cpu_reasons: list[str] = []
    absent: list[str] = []
    unsupported: list[str] = []
    for name in candidates:
        reasons = cpu_reasons if name == "cpu" else gpu_reasons
        try:
            accelerator = registry.instantiate("accelerators", name)
        except KeyError as exc:
            reasons.append(str(exc))
            continue
        if not accelerator.available():
            absent.append(f"{name}: not available on this host")
            continue
        devices = accelerator.devices()
        if index is not None:
            devices = [d for d in devices if d.index == index]
        required = spec.requires.get(name, ())
        for info in devices:
            # The dtypes a device holds the weights in follow its torch device, as
            # the runtime resolves --dtype and the engines read the policy.
            gpu = accelerator.torch_device(info).type != "cpu"
            held = dtypes.on_host(spec, dtype, accelerator, info) if cpu_bf16 else spec
            running = dtypes.apply(held, dtype, gpu)
            needed = estimate_bytes(
                running, parameters, name, bf16_parameters if gpu else 0
            )
            keeps_stored = False
            room = min(info.free_memory or needed, budget or needed)
            if name == "cpu" and stored_bf16 is not None and needed > room:
                kept = estimate_bytes(running, parameters, name, stored=stored_bf16())
                needed, keeps_stored = min(needed, kept), kept < needed
            if budget is not None and needed > budget:
                reasons.append(
                    f"{name}: {spec.name} needs about {needed / GIB:.1f} GiB, "
                    f"above --memory-budget {memory_budget_gib} GiB"
                )
                break
            if required:
                offered = accelerator.capabilities(info)
                lacking = [need for need in required if not offered.get(need)]
                if lacking:
                    unsupported += [accelerator.lacks(info, need) for need in lacking]
                    continue
            if gpu and not info.bf16 and running.dtype.needs_gpu_bf16:
                reasons.append(f"{info.label}: no BF16 support")
                continue
            if (
                name != "cpu"
                and info.free_memory is not None
                and info.free_memory < needed
            ):
                reasons.append(
                    f"{info.label}: {spec.name} needs about {needed / GIB:.1f} GiB, "
                    f"{info.free_memory / GIB:.1f} GiB free"
                )
                continue
            return Placement(
                accelerator=accelerator,
                device=info,
                estimated_bytes=needed,
                keeps_stored=keeps_stored,
            )
        if not devices:
            reasons.append(
                f"{name}: no device {index}"
                if index is not None
                else f"{name}: no devices"
            )
    # A host with a GPU states the GPU's reason first and leaves out the
    # accelerators it does not have; the CPU's reasons come last.
    shown = (gpu_reasons or absent) + cpu_reasons + unsupported
    message = f"no device can serve {spec.name}: " + "; ".join(shown)
    if unsupported and not (gpu_reasons or cpu_reasons or absent):
        raise UnsupportedDeviceError(message)
    raise PlacementError(message)
