"""CPU accelerator: FP32 everywhere, pure-torch reference kernels. Validated.

For models that name them it registers the ``geglu`` slot's ``contiguous``
variant and, on x86 and ARM64, the ``linear`` slot's ``float32-packed`` one
(``onednn.py``): together they make an encoder's forward batch-invariant where
the packed products measure so at load (``onednn.invariant``). Opted in on a
measured CPU it also registers zentorch's FP32 linear (``zentorch.py``), an
approximate kernel for families that consent on CPUs.

All CPU device work of a process runs on one thread (``execute``). PyTorch's
OpenMP backend keeps one thread team per calling thread; as soon as two teams
exist (a loader thread, one worker per model) the threads outnumber the cores,
libgomp stops spin-waiting between parallel regions and every one of a
forward's hundreds of regions pays a wake-up: a 307M encoder's short-input
forward took 25 ms instead of 13 ms on 16 cores. One thread, one team.
"""

from __future__ import annotations

import os
import platform
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

import torch

from ..plugins.base import Accelerator, DeviceInfo
from . import onednn, zentorch
from .kernels import (
    CONTIGUOUS,
    Kernel,
    KernelSet,
    geglu_contiguous,
    reference_kernels,
)

X86_ARCHES = frozenset({"x86_64", "AMD64", "i386", "i686"})
_LOCK = threading.Lock()
T = TypeVar("T")
_EXECUTOR: ThreadPoolExecutor | None = None


def container_cpus() -> int | None:
    """CPUs this process may use: the cgroup CPU quota (v2, then v1), else the affinity mask."""
    try:
        with open("/sys/fs/cgroup/cpu.max", encoding="utf-8") as stream:
            quota, period = stream.read().split()[:2]
        if quota != "max":
            return max(1, int(quota) // int(period))
    except (OSError, ValueError):
        pass
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", encoding="utf-8") as stream:
            v1_quota = int(stream.read())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", encoding="utf-8") as stream:
            v1_period = int(stream.read())
        if v1_quota > 0 and v1_period > 0:
            return max(1, v1_quota // v1_period)
    except (OSError, ValueError):
        pass
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None


def cap_threads(configured: int | None) -> dict[str, int] | None:
    """Keep PyTorch's intra-op threads within the container's CPUs when neither ``--threads`` nor ``OMP_NUM_THREADS`` sets them.

    PyTorch sizes its pool by the host's cores. In a container with a smaller
    quota the extra threads oversubscribe it: a GPU model's host work (image
    preprocessing) then waits on spinning workers. Returns the change, if any.
    """
    if configured or "OMP_NUM_THREADS" in os.environ:
        return None
    limit, current = container_cpus(), torch.get_num_threads()
    if limit is None or current <= limit:
        return None
    torch.set_num_threads(limit)
    return {"from": current, "to": limit}


# oneDNN instruction sets without BF16 dot products: capped to one of these
# (ONEDNN_MAX_CPU_ISA), oneDNN converts BF16 to FP32 as on a CPU without them.
EMULATED_BF16_ISAS = frozenset(
    {
        "SSE41",
        "AVX",
        "AVX2",
        "AVX2_VNNI",
        "AVX2_VNNI_2",
        "AVX512_CORE",
        "AVX512_CORE_VNNI",
    }
)


# /proc/cpuinfo's x86 vendor_id, as a golden reference key names it.
X86_VENDORS = {"AuthenticAMD": "amd", "GenuineIntel": "intel"}


def x86_vendor() -> str | None:
    """The x86 CPU's vendor (``amd``, ``intel``), None where /proc/cpuinfo names none of them."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as stream:
            for line in stream:
                name, _, value = line.partition(":")
                if name.strip() == "vendor_id":
                    return X86_VENDORS.get(value.strip())
    except OSError:
        pass
    return None


def native_bf16() -> bool:
    """Whether BF16 is native: AArch64 BF16 or x86 BF16/AMX, respecting x86 oneDNN caps."""
    if platform.machine().lower() in ("aarch64", "arm64"):
        # Do not infer BF16 support from SVE alone.
        capabilities = getattr(torch.cpu, "get_capabilities", None)
        if capabilities is None:
            return False
        features = capabilities()
        return bool(features.get("bf16") or features.get("sve_bf16"))
    cap = os.environ.get("ONEDNN_MAX_CPU_ISA") or os.environ.get("DNNL_MAX_CPU_ISA")
    if cap and cap.upper() in EMULATED_BF16_ISAS:
        return False
    probes = ("_is_avx512_bf16_supported", "_is_amx_tile_supported")
    return any(getattr(torch.cpu, probe, lambda: False)() for probe in probes)


def native_int8() -> bool:
    """Whether the CPU has INT8 dot-product/matrix instructions, not backend availability.

    False does not mean INT8 cannot run; True does not identify the kernel
    oneDNN selects or promise a speedup over floating-point execution.
    """
    capabilities = getattr(torch.cpu, "get_capabilities", None)
    if capabilities is None:
        return bool(getattr(torch.cpu, "_is_vnni_supported", lambda: False)())
    features = capabilities()
    return any(
        features.get(feature, False)
        for feature in (
            "dot",
            "i8mm",
            "avx_vnni",
            "avx512_vnni",
            "avx_vnni_int8",
            "amx_int8",
        )
    )


def device_thread() -> ThreadPoolExecutor:
    """The process's single CPU device thread."""
    global _EXECUTOR  # noqa: PLW0603 - one executor per process, created on first use
    with _LOCK:
        if _EXECUTOR is None:
            _EXECUTOR = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="vllm-sr-cpu"
            )
        return _EXECUTOR


def on_device_thread(work: Callable[[], T]) -> T:
    """``work`` on the CPU device thread, inline when already on it."""
    if threading.current_thread().name.startswith("vllm-sr-cpu"):
        return work()
    return device_thread().submit(work).result()


class CPUAccelerator(Accelerator):
    name = "cpu"
    validated = True
    auto_priority = 100

    def available(self) -> bool:
        return True

    def devices(self) -> list[DeviceInfo]:
        total = None
        free = None
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            total = pages * page_size
            free = os.sysconf("SC_AVPHYS_PAGES") * page_size
        except (ValueError, OSError, AttributeError):
            pass
        return [
            DeviceInfo(
                accelerator="cpu",
                index=None,
                name=platform.processor() or platform.machine(),
                total_memory=total,
                free_memory=free,
                bf16=native_bf16(),
                arch=platform.machine(),
            )
        ]

    def torch_device(self, device: DeviceInfo) -> torch.device:
        return torch.device("cpu")

    def golden_reference(self, device: DeviceInfo) -> str | None:
        """``cpu:<arch>:<capability>:<bf16>``, then ``:<vendor>`` on x86.

        Two vendors' BF16 kernels round differently on one instruction set
        (Xeon AMX and EPYC AVX-512 BF16: #5273), so a BF16 reference names
        the vendor it was recorded on.
        """
        classed = self._classed(device)
        if classed is None:
            return None
        vendor = x86_vendor() if device.arch in X86_ARCHES else None
        return f"{classed}:{vendor}" if vendor else classed

    def golden_references(self, device: DeviceInfo) -> tuple[str, ...]:
        """The vendor's key, then the key without it (references recorded before keys named vendors)."""
        classed = self._classed(device)
        full = self.golden_reference(device)
        return tuple(dict.fromkeys(key for key in (full, classed) if key))

    @staticmethod
    def _classed(device: DeviceInfo) -> str | None:
        if not device.arch:
            return None
        capability = torch.backends.cpu.get_cpu_capability().lower().replace(" ", "_")
        bf16 = "bf16_native" if device.bf16 else "bf16_emulated"
        return f"cpu:{device.arch}:{capability}:{bf16}"

    def kernels(self, device: DeviceInfo) -> KernelSet:
        kernels = reference_kernels("cpu")
        kernels.register(
            Kernel("geglu", geglu_contiguous, "torch", exact=True, variant=CONTIGUOUS)
        )
        if onednn.available():
            kernels.register(
                Kernel(
                    "linear",
                    onednn.PackedLinear,
                    "onednn",
                    exact=True,
                    variant=onednn.PACKED,
                )
            )
        # zentorch's kernels: approximate, so each runs only for a family that
        # consents to its slot on CPUs, and only opted in on a measured CPU (zentorch.py).
        zentorch_slots = zentorch.enabled()
        if "linear" in zentorch_slots:
            kernels.register(
                Kernel("linear", zentorch.lay_out, "zentorch", exact=False)
            )
        if "sdpa" in zentorch_slots:
            kernels.register(Kernel("sdpa", zentorch.sdpa, "zentorch", exact=False))
        return kernels

    def capabilities(self, device: DeviceInfo) -> dict[str, bool]:
        return {
            "bf16_autocast": False,
            "native_bf16": device.bf16,
            "native_int8": native_int8(),
            "graphs": False,
            "triton": False,
            # A private flag: a PyTorch that drops it is taken to have LAPACK,
            # and a model that needs it still fails its golden check if not.
            "lapack": bool(getattr(torch._C, "has_lapack", True)),
        }

    def lacks(self, device: DeviceInfo, capability: str) -> str:
        if capability == "lapack":
            return (
                f"{device.label}: this PyTorch is built without LAPACK, which the "
                "model's CPU kernels need; serve it with a PyTorch that has LAPACK "
                "(the router's CPU image) or on a GPU device"
            )
        if capability == "nvfp4":
            return f"{device.label}: NVFP4 packages need FP4 tensor cores (a Blackwell GPU)"
        return super().lacks(device, capability)

    def execute(self, device: DeviceInfo, work: Callable[[], Any]) -> Any:
        return on_device_thread(work)
