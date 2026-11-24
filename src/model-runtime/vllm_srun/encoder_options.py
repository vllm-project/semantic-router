"""Resolve CPU encoder policy on the worker's selected device, not the CLI host."""

from __future__ import annotations

from dataclasses import dataclass
from platform import system

from .config import EngineArgs
from .engines.native.encoder_support import incompatibility_reason
from .plugins.base import DeviceInfo, ModelSpec


@dataclass(frozen=True)
class EncoderPolicy:
    """Independent public selections and the effective mixed-precision choice.

    Compilation includes freezing. Selecting autocast permits BF16 only with
    native hardware support, FP32 weights and an automatic precision request;
    selection remains observable even when dtype or hardware prevents BF16.
    """

    compile: bool
    autocast: bool
    bf16_autocast: bool


def resolve(
    args: EngineArgs, spec: ModelSpec, device: DeviceInfo, engine: str
) -> EncoderPolicy:
    """Default eligible AArch64 encoders on, with compilation limited to Linux by default.

    ``spec`` already reflects the requested dtype and selected engine/device.
    Use the requested dtype, not its normalized value: explicit float32 must
    prohibit BF16 even when it names the model's published precision.
    """
    held = spec.dtype.cpu_weights or "float32"
    reason = (
        incompatibility_reason(spec, device.accelerator)
        if engine == "native"
        else "requires a native CPU encoder"
    )
    automatic = reason is None and (device.arch or "").lower() in ("aarch64", "arm64")

    def selection(name: str, default: bool = automatic) -> bool:
        requested = getattr(args, name)
        enabled = default if requested is None else bool(requested)
        if enabled and reason is not None:
            raise ValueError(f"{name} {reason}")
        return enabled

    import torch

    # Build metadata, not device availability: a CUDA wheel on a CPU worker
    # still belongs to the GPU image/toolchain path and must not opt in.
    cpu_only = not any(
        getattr(torch.version, backend, None) for backend in ("cuda", "hip", "xpu")
    )
    compile = selection(
        "encoder_enable_compile", automatic and cpu_only and system() == "Linux"
    )
    if compile:
        from .engines.native.compiled import unavailable_reason

        compiler_reason = unavailable_reason()
        if compiler_reason is not None:
            if args.encoder_enable_compile is True:
                raise ValueError(
                    f"encoder_enable_compile requires torch compiler features: {compiler_reason}"
                )
            compile = False
    autocast = selection("encoder_enable_autocast")
    return EncoderPolicy(
        compile=compile,
        autocast=autocast,
        bf16_autocast=autocast
        and held == "float32"
        and device.bf16
        and args.dtype == "auto",
    )
