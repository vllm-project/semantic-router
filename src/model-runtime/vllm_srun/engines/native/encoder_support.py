"""Structural eligibility for native CPU encoder execution options."""

from ...plugins.base import ModelSpec

_BACKBONES = ("bert", "modernbert", "ultrabert")


def incompatibility_reason(
    spec: ModelSpec, device_type: str, *, reduced_kind: str | None = None
) -> str | None:
    """Check the execution path, independently of defaults and compiler availability.

    Encoder tasks may use decoder backbones that bypass encoder compilation and
    autocast. ``reduced_kind`` also checks copies requested by direct engine callers.
    """
    if device_type != "cpu" or not spec.encoder:
        return "requires a native CPU encoder"
    if spec.backbone.model_type not in _BACKBONES:
        return (
            f"is not supported for backbone {spec.backbone.model_type!r}; "
            f"supported backbones: {', '.join(_BACKBONES)}"
        )
    if spec.backbone.quantized is not None:
        return "requires nonquantized encoder weights"
    if spec.kernel_variants.get("linear") or spec.dtype.reduced_cpu or reduced_kind:
        return "requires unpacked, unreduced encoders"
    if (spec.dtype.cpu_weights or "float32") not in ("float32", "bfloat16"):
        return "requires FP32 or BF16 encoder weights"
    return None
