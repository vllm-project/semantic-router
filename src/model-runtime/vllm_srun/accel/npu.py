"""Ascend NPU accelerator (``torch.npu``): reference kernels plus measured fused ops. Unvalidated."""

from __future__ import annotations

import logging
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch

from ..engines.native.encoder import graph_module
from ..plugins.base import Accelerator, DeviceInfo
from . import npu_aclnn, npu_fla, npu_fused, npu_soc
from .kernels import Kernel, KernelSet, reference_kernels

log = logging.getLogger(__name__)

# Errors after which the process's NPU context stays unusable (the gpu.py precedent).
NPU_FAULT_MARKERS = (
    "NPU error",
    "Device error",
)

_FALLBACK_NAME = "AscendNPU"


def _npu() -> Any:
    """``torch.npu`` once the ``torch_npu`` extension registered it, else ``None``."""
    npu = getattr(torch, "npu", None)
    if npu is None:
        try:
            import torch_npu  # noqa: F401  (registers torch.npu)
        except Exception:
            return None
        npu = getattr(torch, "npu", None)
    return npu


class NPUAccelerator(Accelerator):
    name = "npu"
    validated = False

    def available(self) -> bool:
        npu = _npu()
        return bool(npu is not None and npu.is_available())

    def devices(self) -> list[DeviceInfo]:
        if not self.available():
            return []
        npu = _npu()
        devices = []
        for index in range(npu.device_count()):
            properties = npu.get_device_properties(index)
            try:
                free_memory = npu.mem_get_info(index)[0]
            except Exception:
                free_memory = None
            devices.append(
                DeviceInfo(
                    accelerator="npu",
                    index=index,
                    name=getattr(properties, "name", _FALLBACK_NAME),
                    total_memory=getattr(properties, "total_memory", None),
                    free_memory=free_memory,
                    bf16=bool(npu.is_bf16_supported()),
                    arch=npu_fused.soc_name(getattr(properties, "name", None)),
                )
            )
        return devices

    def torch_device(self, device: DeviceInfo) -> torch.device:
        return torch.device("npu", device.index or 0)

    def kernel_target(self, device: DeviceInfo) -> str | None:
        """The CANN soc_version the kernel gates key on (``accel/npu_soc.py``)."""
        return npu_soc.of(device.name)

    def kernels(self, device: DeviceInfo) -> KernelSet:
        kernels = reference_kernels(device.label)
        # The gates below key on the CANN soc_version: that, not the device
        # name's family, is what CANN compiles and loads kernels for.
        soc = npu_soc.of(device.name)
        # Exact only where the fused ops were measured (the rocm.py precedent);
        # other SoCs run the reference kernels until measured. The slots measured
        # approximate never register here, even where their op ships: they stay
        # off by default behind their own measured-SoC and opt-in gate.
        if soc is not None and soc in npu_fused.MEASURED_EXACT:
            for name, fn in npu_fused.available_wrappers().items():
                if name in npu_fused.APPROXIMATE_SLOTS:
                    continue
                kernels.register(Kernel(name, fn, "torch-npu-fused", exact=True))
        # Native CANN ACLNN GDN slot: approximate (BF16 kernel with FP32 Q/K
        # L2 norm; quantized decision3 is unmeasured on 910B2), so it stays
        # off by default and registers ``exact=False`` only behind the explicit
        # ``NPU_ACLNN_APPROXIMATE`` opt-in (matching ``FLA_NPU_APPROXIMATE``).
        if soc is not None and npu_aclnn.measured(soc) and npu_aclnn.opted_in():
            problem = (
                "no torch_npu.npu_chunk_gated_delta_rule"
                if not npu_aclnn.available()
                else npu_aclnn.self_test(device.index)
            )
            if problem is None:
                kernels.register(
                    Kernel(
                        "chunk_gated_delta_rule",
                        npu_aclnn.chunk_gated_delta_rule,
                        "torch-npu-aclnn",
                        exact=False,
                    )
                )
            else:
                log.info(
                    "torch-npu-aclnn: the chunk slot stays on the reference on %s: %s",
                    device.label,
                    problem,
                )
        # The fused attention is approximate (a different accumulation order than
        # the eager reference) and only the mask-free non-causal shape is taken.
        # Registration needs the measured soc_version on top; ``select`` then
        # still needs the family's approximate consent, and the deployment opts
        # in with ``VLLM_SRUN_FUSED_ATTN``. Without all of them the slot keeps
        # the reference -- and, with it, the O(n^2) score matrix that answers
        # 413 at long inputs.
        if (
            soc is not None
            and soc in npu_fused.MEASURED_APPROXIMATE
            and npu_fused.opted_in()
        ):
            for name, fn in npu_fused.approximate_wrappers().items():
                kernels.register(Kernel(name, fn, "torch-npu-fused", exact=False))
        # The slots measured approximate on this SoC: the fused RMSNorm rounds
        # its output once where the reference normalizes in FP32 and casts
        # after. Off by default (a family's consent alone cannot tell which
        # approximation it agreed to), and the family's
        # ``DtypePolicy.approximate_kernels`` has to allow the slot too
        # (``KernelSet.select``).
        for name, fn in npu_fused.approximate(soc).items():
            kernels.register(Kernel(name, fn, "torch-npu-fused", exact=False))
        # The fla-npu Ascend C chunk: approximate (a bounded rounding path of
        # the reference; per-call divergence at the BF16 GDN floor). It
        # registers only on the explicit FLA_NPU_APPROXIMATE opt-in (off by
        # default everywhere); whether the slot is selected is the family's
        # approximate consent -- the BF16 decision3 packages consent on
        # ascend910_93 alone (docs/records/npu-fla-chunk-ascend910_93.md), the
        # 950DT verdict keeps them exact there, and vela3_d3 consents on every
        # measured npu SoC.
        if soc is not None and npu_fla.measured(soc) and npu_fla.opted_in():
            problem = (
                "no fla-npu wrapper"
                if npu_fla.available_direct() is None
                and npu_fla.available_wrapper() is None
                else npu_fla.self_test(device.index)
            )
            if problem is None:
                kernels.register(
                    Kernel(
                        "chunk_gated_delta_rule",
                        npu_fla.chunk_gated_delta_rule,
                        "fla-npu-ascendc",
                        exact=False,
                    )
                )
                conv_problem = (
                    "no fla-npu causal_conv1d"
                    if npu_fla.available_conv() is None
                    else npu_fla.self_test_conv(device.index)
                )
                if conv_problem is None:
                    kernels.register(
                        Kernel(
                            "causal_conv1d",
                            npu_fla.causal_conv1d,
                            "fla-npu-ascendc",
                            exact=False,
                        )
                    )
                else:
                    log.info(
                        "fla-npu: the causal_conv1d slot stays on the reference on %s: %s",
                        device.label,
                        conv_problem,
                    )
            else:
                # A registered slot that cannot launch would fail the first
                # request that reaches it; keep the reference and say why.
                log.info(
                    "fla-npu: the chunk slot stays on the reference on %s: %s",
                    device.label,
                    problem,
                )
        return kernels

    def capabilities(self, device: DeviceInfo) -> dict[str, bool]:
        return {
            "bf16_autocast": True,
            # Graph capture (the encoder's bucketed graphs) once torch_npu's
            # NPUGraph APIs registered; torch.cuda's are not mapped on npu.
            "graphs": _npu() is not None and graph_module("npu") is not None,
            "triton": False,
        }

    def autocast(
        self, device: DeviceInfo, dtype: str | None
    ) -> AbstractContextManager[Any]:
        if dtype is None:
            return nullcontext()
        return torch.autocast(device_type="npu", dtype=getattr(torch, dtype))

    def synchronize(self, device: DeviceInfo) -> None:
        _npu().synchronize(device.index or 0)

    def device_fault(self, error: BaseException) -> bool:
        """Device errors poison the context; running out of memory fails only the batch."""
        if isinstance(error, torch.OutOfMemoryError):
            return False
        if isinstance(error, getattr(torch, "AcceleratorError", ())):
            return True
        return isinstance(error, RuntimeError) and any(
            marker in str(error) for marker in NPU_FAULT_MARKERS
        )
