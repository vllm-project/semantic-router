"""ROCm accelerator (MI300X / MI325X, gfx942). Validated by the parity records.

On gfx942, RDNA4 (gfx1201) and RDNA3.5 (gfx1151) with Triton installed it adds
the fused element-wise kernels of ``triton_gfx942`` (bit-exact against the eager
ops under BF16 autocast; their norms follow ATen's row reduction for the device's
wavefront size) and the ``fp64_accumulate`` convolution variant of
``triton_fp64_conv``. The gated-delta prep reproduces causal-conv1d's ROCm
build, so it is registered only where the convolution and the chunked gated
delta rule come from causal-conv1d and FLA, as in the released runtime, and
only on gfx942, whose build it was checked against.
"""

from __future__ import annotations

from typing import Any

from ..plugins.base import DeviceInfo
from .gpu import GPUAccelerator, _optional
from .kernels import INVARIANT, Kernel, KernelSet

FUSED = (
    "add_rmsnorm",
    "residual_add",
    "silu_mul",
    "attn_prep",
    "gated_rmsnorm",
    "sigmoid_gate",
    "rotary_half",
)
FUSED_GATED_DELTA = ("gdn_prep",)
# Architectures whose eager ops the fused kernels were checked against bit for bit.
FUSED_ARCHS = ("gfx942", "gfx1201", "gfx1151")
# Architectures whose causal-conv1d build the fused gated-delta prep was checked
# against. It rounds every product and sum of the convolution; a build that fuses
# them into FMAs, as one for gfx1201 can, computes other values.
FUSED_GATED_DELTA_ARCHS = ("gfx942",)


class ROCmAccelerator(GPUAccelerator):
    name = "rocm"
    validated = True
    auto_priority = 0
    platform_attribute = "hip"

    def arch(self, properties: Any) -> str | None:
        name = getattr(properties, "gcnArchName", None)
        return name.split(":", 1)[0] if isinstance(name, str) else None

    def kernels(self, device: DeviceInfo) -> KernelSet:
        kernels = super().kernels(device)
        if device.arch not in FUSED_ARCHS or _optional("triton", "__version__") is None:
            return kernels
        from . import triton_gfx942 as fused

        if device.arch == "gfx942":
            from .triton_rms_norm import rms_norm

            kernels.register(
                Kernel("rms_norm", rms_norm, "triton", exact=True, variant=INVARIANT)
            )
            from . import triton_fp8 as fp8
            from .transposed_linear import TRANSPOSED, lay_out
            from .triton_branch_attention import branch_attention
            from .triton_sandwich import norm_add_rmsnorm

            # Checked against the eager ops on gfx942 only.
            kernels.register(
                Kernel("head_prep", fused.head_prep, "triton-gfx942", exact=True)
            )
            for name in ("silu_mul_codes", "sigmoid_gate_codes"):
                kernels.register(
                    Kernel(name, getattr(fp8, name), "triton-gfx942-fp8", exact=True)
                )
            # These round otherwise than what they replace: a flash call per segment, the exact fused norms,
            # ``F.linear``.
            kernels.register(
                Kernel(
                    "branch_attention",
                    branch_attention,
                    "triton-gfx942-tiles",
                    exact=False,
                )
            )
            kernels.register(
                Kernel(
                    "norm_add_rmsnorm",
                    norm_add_rmsnorm,
                    "triton-gfx942-rows",
                    exact=False,
                )
            )
            kernels.register(
                Kernel(
                    "linear",
                    lay_out,
                    "hipblaslt-transposed",
                    exact=False,
                    variant=TRANSPOSED,
                )
            )

        names = list(FUSED)
        if (
            device.arch in FUSED_GATED_DELTA_ARCHS
            and kernels.select("causal_conv1d").source == "causal-conv1d"
            and kernels.select("chunk_gated_delta_rule").source == "fla"
        ):
            names += FUSED_GATED_DELTA
        for name in names:
            kernels.register(
                Kernel(name, getattr(fused, name), "triton-gfx942", exact=True)
            )
        from .triton_fp64_conv import (
            FP64_ACCUMULATE,
            FP64_NAIVE,
            fp64_conv,
            gdn_prep_fp64,
        )

        if kernels.select("chunk_gated_delta_rule").source == "fla":
            kernels.register(
                Kernel(
                    "gdn_prep",
                    gdn_prep_fp64,
                    "triton-gfx942-fp64-naive",
                    exact=True,
                    variant=FP64_NAIVE,
                )
            )
        default = kernels.select("causal_conv1d").fn
        kernels.register(
            Kernel(
                "causal_conv1d",
                fp64_conv(default),
                "triton-gfx942-fp64",
                exact=True,
                variant=FP64_ACCUMULATE,
            )
        )
        kernels.register(
            Kernel(
                "causal_conv1d",
                fp64_conv(default, minimum=0),
                "triton-gfx942-fp64-naive",
                exact=True,
                variant=FP64_NAIVE,
            )
        )
        return kernels
