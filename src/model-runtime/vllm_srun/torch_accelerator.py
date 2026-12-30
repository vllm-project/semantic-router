"""Device-agnostic PyTorch accelerator memory and cache helpers.

Prefer ``torch.accelerator`` (PyTorch >= 2.7 / 2.10) so CUDA, ROCm, Ascend NPU,
XPU, and MPS share one code path, and fall back to ``torch.<device>`` when
``torch.accelerator`` is absent or the backend's caching allocator does not yet
implement PyTorch's ``c10::DeviceAllocator`` telemetry hooks (for example,
``torch_npu`` on PyTorch 2.10 or MPS on PyTorch 2.11).

Only recognized unsupported-capability errors degrade or fall back; genuine
device faults and out-of-memory errors always propagate.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

_MEMORY_METHODS = ("memory_reserved", "memory_allocated")
_PROBE_COMMON_METHODS = (
    "memory_allocated",
    "memory_reserved",
    "max_memory_allocated",
    "reset_peak_memory_stats",
    "synchronize",
)
# Non-CUDA accelerator backends checked for cache cleanup on PyTorch < 2.6 or mixed-device hosts.
_EXTRA_BACKENDS = ("npu", "xpu", "mps")
_UNSUPPORTED_MARKERS = (
    "is not a deviceallocator",
    "not supported",
    "unsupported",
    "not implemented",
)


def is_unsupported_allocator_error(error: BaseException) -> bool:
    """Whether ``error`` indicates missing allocator telemetry/cache support rather than a device fault."""
    import torch

    if isinstance(error, NotImplementedError):
        return True
    if isinstance(error, torch.OutOfMemoryError):
        return False
    accelerator_error = getattr(torch, "AcceleratorError", None)
    if accelerator_error is not None and isinstance(error, accelerator_error):
        return False
    if isinstance(error, RuntimeError):
        text = str(error).lower()
        return any(marker in text for marker in _UNSUPPORTED_MARKERS)
    return False


def _matching_accelerator(torch_mod: Any, device_type: str) -> Any | None:
    acc = getattr(torch_mod, "accelerator", None)
    if acc is None or not acc.is_available():
        return None
    current = acc.current_accelerator()
    if current is None or current.type != device_type:
        return None
    return acc


def _backend_is_available(torch_mod: Any, name: str, mod: Any) -> bool:
    if name == "mps":
        mps_backend = getattr(getattr(torch_mod, "backends", None), "mps", None)
        is_avail = getattr(mps_backend, "is_available", None)
        return bool(callable(is_avail) and is_avail())
    is_avail = getattr(mod, "is_available", None)
    return bool(callable(is_avail) and is_avail())


def available_memory(device: Any) -> int | None:
    """Driver-free plus allocator-cached bytes on ``device``, or None when unsupported."""
    import torch

    if device.type == "cpu":
        return None
    acc = _matching_accelerator(torch, device.type)
    if (
        acc is not None
        and hasattr(acc, "get_memory_info")
        and all(hasattr(acc, name) for name in _MEMORY_METHODS)
    ):
        try:
            free, _ = acc.get_memory_info(device)
            cached = acc.memory_reserved(device) - acc.memory_allocated(device)
            return int(free) + int(cached)
        except Exception as err:
            if not is_unsupported_allocator_error(err):
                raise
    mod = getattr(torch, device.type, None)
    if (
        mod is not None
        and hasattr(mod, "mem_get_info")
        and all(hasattr(mod, name) for name in _MEMORY_METHODS)
    ):
        try:
            free, _ = mod.mem_get_info(device)
            cached = mod.memory_reserved(device) - mod.memory_allocated(device)
            return int(free) + int(cached)
        except Exception as err:
            if not is_unsupported_allocator_error(err):
                raise
    return None


def memory_probe(
    device: Any,
) -> Callable[[], tuple[int, Callable[[], int | None]]] | None:
    """Calibration memory probe ``() -> (available_bytes, peak_probe)``, or None when unsupported."""
    import torch

    if device.type == "cpu":
        return None

    backend: Any = None
    get_mem: Callable[[Any], tuple[int, int]] | None = None

    acc = _matching_accelerator(torch, device.type)
    if (
        acc is not None
        and hasattr(acc, "get_memory_info")
        and all(hasattr(acc, name) for name in _PROBE_COMMON_METHODS)
    ):
        try:
            acc.get_memory_info(device)
            acc.memory_allocated(device)
            acc.memory_reserved(device)
            acc.max_memory_allocated(device)
            backend = acc
            get_mem = acc.get_memory_info
        except Exception as err:
            if not is_unsupported_allocator_error(err):
                raise

    if backend is None:
        mod = getattr(torch, device.type, None)
        if (
            mod is not None
            and hasattr(mod, "mem_get_info")
            and all(hasattr(mod, name) for name in _PROBE_COMMON_METHODS)
        ):
            try:
                mod.mem_get_info(device)
                mod.memory_allocated(device)
                mod.memory_reserved(device)
                mod.max_memory_allocated(device)
                backend = mod
                get_mem = mod.mem_get_info
            except Exception as err:
                if not is_unsupported_allocator_error(err):
                    raise

    if backend is None or get_mem is None:
        return None

    mem_fn = get_mem

    def take() -> tuple[int, Callable[[], int | None]]:
        backend.synchronize(device)
        free, _ = mem_fn(device)
        allocated = int(backend.memory_allocated(device))
        cached = int(backend.memory_reserved(device)) - allocated
        peak_supported = True
        try:
            backend.reset_peak_memory_stats(device)
        except Exception as err:
            if not is_unsupported_allocator_error(err):
                raise
            peak_supported = False

        def peak() -> int | None:
            if not peak_supported:
                return None
            backend.synchronize(device)
            try:
                return int(backend.max_memory_allocated(device)) - allocated
            except Exception as err:
                if not is_unsupported_allocator_error(err):
                    raise
                return None

        return int(free) + cached, peak

    return take


def _empty_backend_cache(torch_mod: Any, device_type: str) -> None:
    acc = _matching_accelerator(torch_mod, device_type)
    if acc is not None and hasattr(acc, "empty_cache"):
        try:
            acc.empty_cache()
            return
        except Exception as err:
            if not is_unsupported_allocator_error(err):
                raise
    mod = getattr(torch_mod, device_type, None)
    if mod is not None and hasattr(mod, "empty_cache"):
        try:
            mod.empty_cache()
        except Exception as err:
            if not is_unsupported_allocator_error(err):
                raise


def empty_cache(device: Any | None = None) -> None:
    """Release cached allocator blocks on ``device``, or across all available accelerators when None."""
    import torch

    if device is not None:
        if device.type == "cpu":
            return
        _empty_backend_cache(torch, device.type)
        return

    cleared: set[str] = set()
    # Check torch.cuda explicitly for PyTorch < 2.7 and tests that stub torch.cuda directly.
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        cleared.add("cuda")

    acc = getattr(torch, "accelerator", None)
    if acc is not None and acc.is_available():
        current = acc.current_accelerator()
        cur_type = current.type if current is not None else None
        if cur_type is None or cur_type not in cleared:
            ran = False
            if hasattr(acc, "empty_cache"):
                try:
                    acc.empty_cache()
                    ran = True
                except Exception as err:
                    if not is_unsupported_allocator_error(err):
                        raise
            if not ran and cur_type is not None:
                mod = getattr(torch, cur_type, None)
                if mod is not None and hasattr(mod, "empty_cache"):
                    try:
                        mod.empty_cache()
                    except Exception as err:
                        if not is_unsupported_allocator_error(err):
                            raise
            if cur_type is not None:
                cleared.add(cur_type)

    # Clear any additional available backend (PyTorch < 2.6 without torch.accelerator, or mixed-device hosts).
    for name in _EXTRA_BACKENDS:
        if name in cleared:
            continue
        mod = getattr(torch, name, None)
        if (
            mod is not None
            and hasattr(mod, "empty_cache")
            and _backend_is_available(torch, name, mod)
        ):
            try:
                mod.empty_cache()
            except Exception as err:
                if not is_unsupported_allocator_error(err):
                    raise
            cleared.add(name)
