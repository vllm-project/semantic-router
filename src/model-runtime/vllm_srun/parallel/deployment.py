"""Build an unstarted replica for a verified package and an explicit TP target."""

from __future__ import annotations

from typing import Any

from ..config import TP_WIDTHS
from ..distributed.cuda import CUDADevices
from ..distributed.npu import NPUDevices
from ..engines.native.parallel.devices import CUDABackend, NativeBackend
from ..engines.native.parallel.npu import NPUBackend
from ..errors import UnsupportedArgumentError
from ..families.mobius.family import MAX_POSITIONS
from ..placement import TPPlacement
from ..plugins.base import ModelFamily, VerifiedPackage
from ..plugins.binding import GroupBinding, Reference
from ..registry import builtin
from ..supervision.readiness import GoldenResult
from .mobius import text_binding
from .verification import verify_text

# The deployment matrix is narrower than the capabilities of the backend.
_ASCEND = "Ascend910B2"


def create_binding(
    family: ModelFamily,
    package: VerifiedPackage,
    target: TPPlacement,
    budget_gib: float | None,
    dtype: str,
) -> GroupBinding[Any, Any]:
    """Select only an exercised layout. Device discovery happens in the workers."""
    devices = target.devices
    accelerator = target.accelerator
    release = builtin.lookup("vllm-sr/mobius-1")
    if (
        release is None
        or family.name != release.family
        or package.model_sha256 != release.model_sha256
        or len(devices) not in TP_WIDTHS.get(accelerator, ())
        or dtype != "auto"
    ):
        raise UnsupportedArgumentError(
            "TP requires the pinned MOBIUS-1 text release, published BF16 "
            "precision, and two CUDA GPUs or two or four Ascend910B2 devices"
        )
    # No configured limit still means each member checks actual device
    # capacity and available memory, including during cache replay.
    limit = (1 << 63) - 1 if budget_gib is None else int(budget_gib * (1 << 30))
    backend: NativeBackend
    arch = None
    if accelerator == "cuda":
        backend = CUDABackend(CUDADevices(devices, require_bf16=True))
    elif accelerator == "npu":
        arch = _ASCEND
        backend = NPUBackend(NPUDevices(devices, required_arch=arch))
    else:
        raise UnsupportedArgumentError(f"unsupported TP backend: {accelerator}")

    def verify(reference: Reference) -> GoldenResult:
        return verify_text(
            family,
            package,
            frontend,
            reference,
            accelerator=accelerator,
            arch=arch,
            dtype=dtype,
        )

    binding = text_binding(
        package,
        backend,
        limits=(limit,) * len(devices),
        replica_id=target.replica_id,
        output_rank=len(devices) - 1,
        verify=verify,
        max_forward_tokens=MAX_POSITIONS,
    )
    frontend = binding.frontend
    return binding
