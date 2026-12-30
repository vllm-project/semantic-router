"""Choose an accelerator and device for a model under a memory budget."""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import dtypes
from .errors import PackageError, PlacementError, UnsupportedDeviceError
from .plugins import registry
from .plugins.base import Accelerator, DeviceInfo, ModelSpec
from .registry.artifacts import safetensors_header
from .split import Split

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
# The backbones whose decoder layers run in stages on several devices.
SPLIT_MODEL_TYPES = ("qwen3_5_text",)
# The accelerators a --device list splits a model across.
SPLIT_ACCELERATORS = ("cuda",)
LAYER = re.compile(r"layers\.(?P<index>\d+)\.")


@dataclass(frozen=True)
class Placement:
    """A model's device. A split model (``split``) runs on every one of ``devices``.

    Its ``device`` is the first of them, where the embeddings and the towers run.
    """

    accelerator: Accelerator
    device: DeviceInfo
    estimated_bytes: int
    devices: tuple[DeviceInfo, ...] = ()
    split: Split | None = None
    # Linear weights stored in BF16 stay in BF16 on a CPU that computes FP32 (``accel.widened_linear``).
    keeps_stored: bool = False

    @property
    def label(self) -> str:
        """The device's label; a split model's lists all its devices (``cuda:0,cuda:1``)."""
        if self.split is None:
            return self.device.label
        return ",".join(device.label for device in self.devices)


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


def parse_devices(value: str) -> tuple[str, tuple[int | None, ...]]:
    """``parse_device``'s value, or a list of one accelerator's devices (``cuda:0,cuda:1``) to split a model across."""
    parts = [parse_device(part) for part in value.split(",")]
    kind = parts[0][0]
    indices = tuple(index for _, index in parts)
    if len(parts) == 1:
        return kind, indices
    kinds = {name for name, _ in parts}
    if "auto" in kinds:
        raise UnsupportedDeviceError(
            f"--device auto takes one device; name each device to split a model, "
            f"such as cuda:0,cuda:1; got {value!r}"
        )
    if len(kinds) > 1:
        raise UnsupportedDeviceError(
            f"--device lists the devices of one accelerator; got {value!r}"
        )
    if kind not in SPLIT_ACCELERATORS:
        raise UnsupportedDeviceError(
            f"--device lists split a model across {', '.join(SPLIT_ACCELERATORS)} "
            f"devices only; got {value!r}"
        )
    if None in indices or len(set(indices)) != len(indices):
        raise UnsupportedDeviceError(
            f"--device lists name distinct devices with :N, such as cuda:0,cuda:1; "
            f"got {value!r}"
        )
    return kind, indices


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
    kind, _ = parse_devices(device)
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
    kind, indices = parse_devices(device)
    if kind == "auto":
        return
    refused = f"no device can serve {model}: {kind}"
    absent = UnsupportedDeviceError if kind == "cuda" else PlacementError
    accelerator = registry.instantiate("accelerators", kind)
    if not accelerator.available():
        raise absent(f"{refused}: not available on this host")
    present = {d.index for d in accelerator.devices()}
    missing = [index for index in indices if index is not None and index not in present]
    if not missing:
        return
    error = UnsupportedDeviceError if present else absent
    raise error(f"{refused}: no device {missing[0]}")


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
    kind, indices = parse_devices(device)
    if len(indices) > 1:
        return place_split(
            spec, kind, indices, parameters, memory_budget_gib, bf16_parameters, dtype
        )
    index = indices[0]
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


def place_split(
    spec: ModelSpec,
    kind: str,
    indices: Sequence[int | None],
    parameters: int,
    memory_budget_gib: float | None = None,
    bf16_parameters: int = 0,
    dtype: str = "auto",
) -> Placement:
    """``spec`` with its decoder layers in contiguous stages on the ``indices`` devices of ``kind``.

    Each device holds about its share of the layers' weights, in proportion to
    its free memory under ``--memory-budget`` (a cap per device), next to an
    activation reserve. The first device also holds the embeddings, the towers
    and the heads.
    """
    prefix = f"no device can serve {spec.name}"
    model_type = spec.backbone.model_type
    if model_type not in SPLIT_MODEL_TYPES:
        raise PlacementError(
            f"{prefix}: a --device list splits {', '.join(SPLIT_MODEL_TYPES)} "
            f"backbones only, not {model_type}"
        )
    accelerator = registry.instantiate("accelerators", kind)
    if not accelerator.available():
        raise PlacementError(f"{prefix}: {kind}: not available on this host")
    found = {info.index: info for info in accelerator.devices()}
    missing = [index for index in indices if index not in found]
    if missing:
        raise PlacementError(f"{prefix}: {kind}: no device {missing[0]}")
    infos = tuple(found[index] for index in indices)
    running = dtypes.apply(spec, dtype, True)
    required = spec.requires.get(kind, ())
    for info in infos:
        offered = accelerator.capabilities(info) if required else {}
        lacking = [need for need in required if not offered.get(need)]
        if lacking:
            raise UnsupportedDeviceError(
                f"{prefix}: "
                + "; ".join(accelerator.lacks(info, need) for need in lacking)
            )
        if not info.bf16 and running.dtype.needs_gpu_bf16:
            raise PlacementError(f"{prefix}: {info.label}: no BF16 support")
    needed = estimate_bytes(running, parameters, kind, bf16_parameters)
    weights = needed - ACTIVATION_RESERVE
    layer_bytes = stage_weights(spec, weights)
    fixed = [ACTIVATION_RESERVE] * len(infos)
    fixed[0] += weights - sum(layer_bytes)
    budget = int(memory_budget_gib * GIB) if memory_budget_gib else None
    room = []
    for info, held in zip(infos, fixed, strict=True):
        limits = [limit for limit in (info.free_memory, budget) if limit is not None]
        room.append(min(limits) - held if limits else math.inf)
    layers = assign_layers(layer_bytes, room)
    if layers is None:
        labels = ",".join(info.label for info in infos)
        available = [r for r in room if math.isfinite(r)]
        raise PlacementError(
            f"{prefix}: its {len(layer_bytes)} decoder layers need about "
            f"{sum(layer_bytes) / GIB:.1f} GiB, and {labels} have about "
            f"{max(sum(available), 0) / GIB:.1f} GiB left for them"
            + (f" under --memory-budget {memory_budget_gib} GiB" if budget else "")
            + " (each device keeps at least one layer)"
        )
    split = Split(
        devices=tuple(accelerator.torch_device(info) for info in infos),
        layers=layers,
    )
    return Placement(
        accelerator=accelerator,
        device=infos[0],
        estimated_bytes=needed + (len(infos) - 1) * ACTIVATION_RESERVE,
        devices=infos,
        split=split,
    )


def stored_sizes(files: Sequence[Path], prefix: str) -> dict[str, int]:
    """The stored bytes of each tensor under ``prefix`` in ``files``, by name without the prefix (headers only)."""
    sizes: dict[str, int] = {}
    for path in dict.fromkeys(files):
        for name, meta in safetensors_header(path).items():
            if name == "__metadata__" or not name.startswith(prefix):
                continue
            start, end = meta["data_offsets"]
            sizes[name[len(prefix) :]] = end - start
    return sizes


def stage_weights(spec: ModelSpec, weights: int) -> list[int]:
    """``weights`` bytes shared out by stored size: each decoder layer's.

    The rest (embeddings, norms, towers, a grafted head) is ``weights`` less their sum.
    """
    backbone = spec.backbone
    layers = [0] * int(backbone.config["num_hidden_layers"])
    total = 0
    for name, size in stored_sizes(
        backbone.weight_files, backbone.weight_prefix
    ).items():
        total += size
        match = LAYER.match(name)
        if match is not None and int(match["index"]) < len(layers):
            layers[int(match["index"])] += size
    for tower in spec.towers.values():
        total += sum(stored_sizes(tower.weight_files, tower.weight_prefix).values())
    if backbone.lm_head is not None and not backbone.lm_head.tied:
        assert backbone.lm_head.weight_file is not None
        total += stored_sizes((backbone.lm_head.weight_file,), "").get(
            backbone.lm_head.tensor, 0
        )
    if not total:
        raise PackageError(f"{spec.name}: its weight files hold no tensors")
    return [weights * size // total for size in layers]


def assign_layers(
    layer_bytes: Sequence[int], room: Sequence[float]
) -> tuple[int, ...] | None:
    """Each layer's device: contiguous ranges, each device's share of the bytes in proportion to its room.

    Rooms that are not all known share the layers evenly. Every device keeps
    at least one layer, and a range moves off its share where the rooms need
    it. None when no contiguous ranges fit the rooms or there are fewer layers
    than devices.
    """
    count = len(room)
    last = len(layer_bytes)
    if last < count or any(r <= 0 for r in room):
        return None
    ends = [0, *itertools.accumulate(layer_bytes)]

    def fitting(device: int, start: int) -> list[int]:
        return [
            end
            for end in starts[device + 1]
            if end > start and ends[end] - ends[start] <= room[device]
        ]

    # The layers each device can start at with the rest fitting it and the devices after it.
    starts: list[list[int]] = [[] for _ in room] + [[last]]
    for device in reversed(range(count)):
        starts[device] = [start for start in range(last) if fitting(device, start)]
    if 0 not in starts[0]:
        return None
    shares = room if all(math.isfinite(r) for r in room) else [1.0] * count
    layers: list[int] = []
    for device, share in enumerate(itertools.accumulate(shares)):
        bound = ends[last] * share / sum(shares)
        start = len(layers)
        end = min(fitting(device, start), key=lambda at: (abs(ends[at] - bound), -at))
        layers += [device] * (end - start)
    return tuple(layers)


def stages(split: Split) -> list[dict[str, Any]]:
    """Each device of ``split`` with the first and last decoder layer it runs."""
    out = []
    for position, device in enumerate(split.devices):
        held = [layer for layer, at in enumerate(split.layers) if at == position]
        out.append(
            {"device": str(device), "layers": [held[0], held[-1]] if held else []}
        )
    return out
