"""CUDA accelerator (hardware records: ``docs/records/cuda-*.md``).

Fused Triton kernels require Ampere and family consent; gated-delta prep also
needs FLA, but not causal-conv1d. Optional causal-conv1d is approximate on CUDA,
so exact-only/non-consenting models use the torch reference even when it is
installed. This can differ from their released package runtime; see the
convolution record below. Packed rows run PyTorch's variable-length flash
attention: ``varlen_attn`` from 2.10, the ATen op it calls before that.
With Triton on Ampere or newer, ``sdpa`` and ``varlen_attention`` also have
an ``invariant`` variant (``triton_invariant_attention``) that a model runs
only when it names it.

Evidence under ``docs/records/``: ``cuda-fused-approximate.md``,
``cuda-causal-conv1d-exactness.md`` and ``cuda-gdn-prep-without-causal-conv1d.md``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch

from ..plugins.base import DeviceInfo
from .gpu import GPUAccelerator, _flash_varlen, _optional, _wrap_varlen
from .kernels import INVARIANT, Kernel, KernelSet

# BF16 Triton kernels and PyTorch's flash attention need Ampere (compute capability 8.0) or newer.
MIN_FUSED_CAPABILITY = 80


class CUDAAccelerator(GPUAccelerator):
    name = "cuda"
    validated = True
    auto_priority = 1
    platform_attribute = "cuda"

    def available(self) -> bool:
        return not torch.version.hip and super().available()

    def arch(self, properties: Any) -> str | None:
        major = getattr(properties, "major", None)
        minor = getattr(properties, "minor", None)
        return f"sm_{major}{minor}" if major is not None else None

    def kernels(self, device: DeviceInfo) -> KernelSet:
        kernels = super().kernels(device)
        kernels.available["causal_conv1d"] = [
            replace(kernel, exact=False) if kernel.source == "causal-conv1d" else kernel
            for kernel in kernels.available.get("causal_conv1d", [])
        ]
        capability = (device.arch or "").removeprefix("sm_")
        ampere = capability.isdigit() and int(capability) >= MIN_FUSED_CAPABILITY
        flash = _optional("torch.backends.cuda", "is_flash_attention_available")
        # Before PyTorch 2.10 there is no varlen_attn, but its flash kernel is
        # there (Ampere or newer only).
        if (
            ampere
            and kernels.preferred_source("varlen_attention") == "torch-reference"
            and flash is not None
            and flash()
        ):
            kernels.register(
                Kernel(
                    "varlen_attention",
                    _wrap_varlen(_flash_varlen),
                    "aten-flash-attention",
                    exact=False,
                )
            )
        if not ampere or _optional("triton", "__version__") is None:
            return kernels
        from . import triton_gfx942 as fused
        from . import triton_invariant_attention as invariant
        from .rocm import FUSED, FUSED_GATED_DELTA
        from .triton_invariant import InvariantLinear
        from .triton_rms_norm import rms_norm

        # A variant is the reference of the models that name it, so it counts as
        # exact although it does not match rms_norm_ref bit for bit.
        kernels.register(
            Kernel("rms_norm", rms_norm, "triton", exact=True, variant=INVARIANT)
        )
        kernels.register(
            Kernel("linear", InvariantLinear, "triton", exact=True, variant=INVARIANT)
        )

        for name in ("sdpa", "varlen_attention"):
            kernels.register(
                Kernel(
                    name,
                    getattr(invariant, name),
                    "triton-invariant",
                    exact=True,
                    variant=INVARIANT,
                )
            )
        names = list(FUSED)
        if kernels.select("chunk_gated_delta_rule").source == "fla":
            names += FUSED_GATED_DELTA
        for name in names:
            kernels.register(
                Kernel(name, getattr(fused, name), "triton-gfx942", exact=False)
            )
        return kernels
