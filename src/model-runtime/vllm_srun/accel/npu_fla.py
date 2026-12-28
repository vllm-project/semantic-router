"""The fla-npu Ascend C chunk kernel as an NPU kernel-slot candidate.

Approximate slot: a bounded rounding path of the reference. On Ascend 950DT
the per-call divergence sits at 1-2 bf16 ulp and both implementations sit at
max 1 ulp from the FP64 reference; on Ascend 910B1 the per-call divergence is
sparse and bounded (mean 8.4e-7, max at the 2^-8 BF16 GDN rounding floor, no
compounding across the 24 GDN layers) but the 950DT round's max-1-ulp-from-FP64
result does not reproduce there (61.8% of elements beyond half an ulp), so the
registration rests on the reference-relative bounds and the serve-level label
diff within the readiness gate, not on a correctly-rounded verdict.
Measured on Ascend 950DT
(``docs/records/npu-fla-chunk-ascend950dt.md``) and Ascend 910B1
(``docs/records/npu-fla-chunk-ascend910b1.md``, the fla-npu a2 wheel): the
60-answer label-diff flips 4 of 60 requests on the 950DT (row agreement
93.3%), every flip on a borderline leaf
(two-option probability gap <= 0.02), the two flip directions opposite; the
divergence does not compound across the 24 GDN layers (measured growth 0.96x
on the 950DT, 0.50x on the 910B1) and does not grow with sequence length. On
Ascend 910B3-class (``docs/records/npu-fla-chunk-ascend910_93.md``) the BF16
d3-mini label-diff flips no decision (600 leaves, 100% agreement per answer
type; one leaf moves 0.0209, the rest at most 0.0163), so the decision3
family consents to the slot on that SoC alone
(``approximate_accelerators={"npu:ascend910_93"}``): the 950DT round's 93.3%
row agreement keeps the released BF16 packages exact there, the BF16 packages
have no 910B1 record, and the quantized d3 accuracy record for this
combination is pending (the quantized package is validated as its own model).
The slot registers approximate and stays off by default everywhere:
registering it requires the explicit ``FLA_NPU_APPROXIMATE`` opt-in on top of
the family's ``DtypePolicy.approximate_kernels`` consent, scoped to the npu
(and, for the BF16 decision packages, to ``ascend910_93``) so other
accelerators' approximate kernels keep their own consent.

fla-npu (https://github.com/flashserve/flash-linear-attention-npu) ships the
Ascend C GDN ops vllm-ascend binds for Qwen3.5. Its README documents the
wrapper (``examples/flash_gated_delta_rule.py``) as the integration entry; this
module loads it from the ``FLA_NPU_EXAMPLES`` directory (the fla-npu checkout's
``examples/``) or from the installed ``fla_npu`` package, whichever provides
``flash_gated_delta_rule``. Other SoCs and installs without it run the
reference kernels.

The same package's Ascend C causal convolution (``causal_conv1d_fn``)
registers the ``causal_conv1d`` slot on the same gate: it reads the
projection's contiguous NLC view directly and returns the output in the same
layout, dropping the transposes and the padded slice around the reference's
``F.conv1d``. Measured on Ascend 910_9362 at the served 8192 channels: without
an activation it is bit-identical to the reference, with ``silu`` it rounds at
the BF16 floor (max 0.03125, mean 2.8e-4, 75% equal). The wrapper keeps the
reference path wherever the op cannot run (other devices/dtypes/activations,
or an input that is not an NLC view of a contiguous tensor).

The chunk slot prefers the package's direct composite op
(``fla_npu.ops.ascendc.chunk_gated_delta_rule_fwd``) when it is available: the
Ascend C descriptors carry strides, so the model's ``[B, T, H, D]`` projection
slices reach the op as zero-copy head-major views, and the q/k L2 normalize
runs through ``torch_npu.npu_rms_norm`` (gamma ``D**-0.5``, eps ``1e-6 / D``)
instead of the wrapper's torch normalize chain. The op's in-kernel l2norm
flag is rejected by the CANN 9.1.0 workspace check (``161002``) on this SoC,
so the normalize stays a separate fused op; the chunk stays at
``chunk_size=64`` (128 moved the 60-request label-diff noul/score leaves by up
to 0.063, while 64 stays within 0.018 with zero flips). Measured on Ascend
910_9362 at the served 16/32 heads: the L2 normalize differs from
``F.normalize`` at the BF16 rounding floor (max 0.001953, mean 9.8e-5), and
the direct chain is ~3-5% faster per state segment than the wrapper path at
16k and ~5% at 32k. The direct path is limited to the measured
``ascend910_93`` SoC; other measured SoCs keep the wrapper path until their
direct parity is recorded. An install with only the wrapper keeps the wrapper
path; non-bf16, unaligned or unsupported shapes run the reference.
"""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Callable
from typing import Any

import torch

from . import npu_soc
from .kernels import causal_conv1d_ref, chunk_gated_delta_rule_ref

# SoCs the slot was measured on: registered (approximate) only there -- the
# rocm.py precedent of exact/approximate only where measured. Keyed by the
# CANN soc_version (``accel/npu_soc.py``), the identifier CANN compiles and
# loads kernels for. 950DT: docs/records/npu-fla-chunk-ascend950dt.md;
# 910B1 / 910B2 (ascend910b, the fla-npu a2 wheel):
# docs/records/npu-fla-chunk-ascend910b1.md,
# docs/records/npu-fla-chunk-ascend910b2.md;
# 910B3-class (ascend910_93):
# docs/records/npu-fla-chunk-ascend910_93.md.
MEASURED = frozenset({"ascend950dt", "ascend910b", "ascend910_93"})

# The default-off gate: approximate kernels change answers (the 950DT record's
# 93.3% row agreement), so the slot registers only on an explicit opt-in --
# the engine-argument-stays-off-by-default rule of the model runtime's
# AGENTS.md. The family's consent chooses which devices an opted-in serve
# selects it on; the quantized d3 combination stays behind the opt-in too,
# having no accuracy record on any SoC.
_OPT_IN = "FLA_NPU_APPROXIMATE"
_TRUTHY = frozenset({"1", "true", "yes", "on"})

_CACHE: dict[str, Any] = {}

# The self-test's shape: the served GDN dims (v_heads 32, k_heads 16, head
# 128) at one chunk, bf16, B=1 -- the shape the records' kernels were
# measured at (B, T, v_heads, k_heads, head_dim).
_PROBE = (1, 64, 32, 16, 128)

# The direct composite op's guards and knobs. K is fixed at 128 by the op,
# V is 128 or 256, GVA repeats 1-4 key heads per value head, and the L2
# normalize's row width is the 16-aligned head dim.
_L2_EPS = 1e-6
_DIRECT_CHUNK_SIZE = 64
_DIRECT_RANK = 4
_DIRECT_K_DIM = 128
_DIRECT_V_DIMS = (128, 256)
_DIRECT_MAX_GROUP = 4
_DIRECT_ALIGN = 16
# The direct path's parity record covers ascend910_93 only; the other measured
# SoCs keep the previous wrapper until their direct-path parity is recorded.
_DIRECT_MEASURED = frozenset({"ascend910_93"})


def measured(soc: str) -> bool:
    """Whether the slot was measured on ``soc`` (the gate's whitelist)."""
    return soc in MEASURED


def _device_soc(device: torch.device) -> str | None:
    """The CANN soc_version of ``device``, or ``None`` when unknown or unrecorded."""
    npu = getattr(torch, "npu", None)
    if npu is None:
        return None
    try:
        index = getattr(device, "index", None)
        if index is None:
            index = npu.current_device()
        properties = npu.get_device_properties(index)
    except Exception:
        return None
    return npu_soc.of(getattr(properties, "name", None))


def opted_in() -> bool:
    """Whether the approximate fla-npu slot is explicitly opted in (off by default)."""
    return os.environ.get(_OPT_IN, "").strip().lower() in _TRUTHY


def _load_wrapper() -> Callable[..., Any] | None:
    """``flash_gated_delta_rule`` from the installed package or the checkout's examples."""
    try:
        from fla_npu.flash_gated_delta_rule import (  # type: ignore[attr-defined]
            flash_gated_delta_rule,
        )

        return flash_gated_delta_rule
    except Exception:
        # ImportError without fla_npu; an installed package whose CANN
        # libraries do not load also counts as unavailable (the examples path
        # or None answer instead).
        pass
    path = os.environ.get("FLA_NPU_EXAMPLES")
    if not path:
        return None
    # Load the wrapper file in isolation: no sys.path mutation, no module
    # namespace of its own beyond the load.
    spec = importlib.util.spec_from_file_location(
        "fla_npu_examples.flash_gated_delta_rule",
        os.path.join(path, "flash_gated_delta_rule.py"),
    )
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except (ImportError, OSError):
        return None
    return getattr(module, "flash_gated_delta_rule", None)


def available_wrapper() -> Callable[..., Any] | None:
    """The fla-npu chunk wrapper this install provides, loaded once, else ``None``."""
    if "wrapper" not in _CACHE:
        try:
            _CACHE["wrapper"] = _load_wrapper()
        except Exception:
            _CACHE["wrapper"] = None
    return _CACHE["wrapper"]


def _load_direct() -> Callable[..., Any] | None:
    """The package's direct ``chunk_gated_delta_rule_fwd`` composite op, else ``None``."""
    try:
        from fla_npu.ops import ascendc  # type: ignore[attr-defined]
    except Exception:
        return None
    return getattr(ascendc, "chunk_gated_delta_rule_fwd", None)


def available_direct() -> Callable[..., Any] | None:
    """The direct Ascend C chunk composite this install provides, loaded once, else ``None``."""
    if "direct" not in _CACHE:
        try:
            _CACHE["direct"] = _load_direct()
        except Exception:
            _CACHE["direct"] = None
    return _CACHE["direct"]


def _l2_module() -> Any:
    """``torch_npu`` when its fused RMSNorm op is available, else ``None``."""
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return None
    import sys

    module = sys.modules.get("torch_npu")
    return module if hasattr(module, "npu_rms_norm") else None


def _l2_gamma(x: torch.Tensor) -> torch.Tensor:
    """A cached ``D**-0.5`` gamma for the fused L2 normalize of ``x``'s last dim."""
    key = (str(x.device), x.dtype, x.shape[-1])
    gamma = _CACHE.get(key)
    if gamma is None:
        gamma = torch.full(
            (x.shape[-1],), x.shape[-1] ** -0.5, dtype=x.dtype, device=x.device
        )
        _CACHE[key] = gamma
    return gamma


def _l2_normalize(x: torch.Tensor) -> torch.Tensor | None:
    """L2-normalize the last dim through ``npu_rms_norm`` (gamma ``D**-0.5``, eps ``1e-6/D``).

    ``npu_rms_norm(x, gamma, eps)`` computes ``x * gamma * rsqrt(mean(x**2) + eps)``;
    with ``gamma = D**-0.5`` and ``eps = 1e-6 / D`` this is
    ``x / sqrt(sum(x**2) + 1e-6)``, the wrapper's ``F.normalize`` target at the
    BF16 rounding floor. ``None`` when the op or a 16-aligned row width is
    missing, so the caller keeps the wrapper path.
    """
    module = _l2_module()
    if module is None or x.dtype != torch.bfloat16:
        return None
    dim = x.shape[-1]
    if dim <= 0 or dim % _DIRECT_ALIGN != 0:
        return None
    return module.npu_rms_norm(x, _l2_gamma(x), _L2_EPS / dim)[0]


def _direct_eligible(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
) -> bool:
    """Whether the direct composite op accepts these slot inputs."""
    if query.device.type != "npu" or query.dtype != torch.bfloat16:
        return False
    if key.device != query.device or value.device != query.device:
        return False
    if key.dtype != query.dtype or value.dtype != query.dtype:
        return False
    if (
        query.ndim != _DIRECT_RANK
        or key.ndim != _DIRECT_RANK
        or value.ndim != _DIRECT_RANK
    ):
        return False
    batch, tokens, k_heads, k_dim = query.shape
    if key.shape != query.shape or k_dim != _DIRECT_K_DIM:
        return False
    v_heads = value.shape[2]
    if (
        value.shape[0] != batch
        or value.shape[1] != tokens
        or value.shape[3] not in _DIRECT_V_DIMS
    ):
        return False
    if k_heads <= 0 or v_heads % k_heads != 0 or v_heads // k_heads > _DIRECT_MAX_GROUP:
        return False
    if tuple(g.shape) != (batch, tokens, v_heads) or tuple(beta.shape) != (
        batch,
        tokens,
        v_heads,
    ):
        return False
    if g.device != query.device or beta.device != query.device:
        return False
    if g.dtype not in (torch.bfloat16, torch.float32) or beta.dtype not in (
        torch.bfloat16,
        torch.float32,
    ):
        return False
    if initial_state is None:
        return True
    return initial_state.device == query.device and tuple(initial_state.shape) == (
        batch,
        v_heads,
        k_dim,
        value.shape[3],
    )


def _direct_chunk(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """The direct composite op: fused L2 normalize, head-major strided views, chunk 64.

    The L2 normalize outputs contiguous ``[B, H, T, D]``; the value keeps its
    zero-copy head-major view (the Ascend C descriptors carry strides), and the
    op returns ``[B, T, H, V]`` with the state in ``[B, H, K, V]``.
    """
    direct = available_direct()
    if (
        direct is None
        or _device_soc(query.device) not in _DIRECT_MEASURED
        or not _direct_eligible(query, key, value, g, beta, initial_state)
    ):
        return None
    query_b = _l2_normalize(query.transpose(1, 2))
    key_b = _l2_normalize(key.transpose(1, 2))
    if query_b is None or key_b is None:
        return None
    out = direct(
        query_b,
        key_b,
        value.transpose(1, 2),
        g,
        beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        chunk_size=_DIRECT_CHUNK_SIZE,
        scale=query.shape[-1] ** -0.5,
        use_qk_l2norm_in_kernel=False,
        layout="BNSD",
        disable_recompute=True,
    )
    return out[0], (out[1] if output_final_state else None)


def self_test(device: int | None) -> str | None:
    """Why the slot cannot run on ``device``, or None when it runs (cached per device).

    Registration must mean "it runs here": a wheel without this SoC's compiled
    kernels, or a driver/package mismatch, otherwise fails the first request
    that reaches the slot. One small call checks it runs and returns finite
    output of the reference's shape; a failure keeps the reference kernel.
    """
    key = f"self_test:{device}"
    if key not in _CACHE:
        _CACHE[key] = _probe(device)
    return _CACHE[key]


def _probe(device: int | None) -> str | None:
    if available_direct() is None and available_wrapper() is None:
        return "no fla-npu wrapper"
    npu = getattr(torch, "npu", None)
    available = getattr(npu, "is_available", None)
    if available is None or not available():
        # No device to test on (unit tests, or a host without torch_npu).
        return None
    batch, time, heads, key_heads, dim = _PROBE
    target = torch.device("npu", device or 0)
    generator = torch.Generator().manual_seed(0)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator).to(target, torch.bfloat16)

    def rand(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=generator).to(target, torch.bfloat16)

    try:
        # The served GDN shape: grouped key heads (16) over value heads (32),
        # the unexpanded form the slot now runs (the wrapper's GVA path), with
        # the L2 normalize the callers request so the direct path is exercised.
        query = randn(batch, time, key_heads, dim)
        key = randn(batch, time, key_heads, dim)
        value = randn(batch, time, heads, dim)
        g = -rand(batch, time, heads)
        beta = rand(batch, time, heads)
        output, _ = chunk_gated_delta_rule(
            query, key, value, g, beta, use_qk_l2norm_in_kernel=True
        )
        npu.synchronize(device or 0)
        if tuple(output.shape) != (batch, time, heads, dim):
            return f"output shape {tuple(output.shape)}"
        if not bool(torch.isfinite(output.float()).all()):
            return "non-finite output"
        return None
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


def chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fla-npu Ascend C chunk, the slot contract's ``[B, T, H, D]`` inputs.

    The wrapper reads the head-major (NTD) layout for the projections and
    returns the output already in ``[B, T, H, D]`` (measured against the
    reference at the served shape on Ascend 950DT: max |diff| 3.9e-3 — the
    BF16 GDN rounding floor — on bf16 inputs, with the recurrent state
    ``[B, H, K, V]`` as the reference's). The kernel is bf16-only — other
    dtypes fall back to the reference so the slot never breaks an fp32/fp16
    backbone.

    ``grouped_heads``: the composite Ascend C op takes fewer key heads than
    value heads directly (GVA); passing the unexpanded q/k is bit-identical to
    the repeated q/k at the served 16/32 heads on Ascend 910_9362 and skips
    the repeat, the extra normalize/copy and the duplicated kernel reads. The
    reference fallback expands them itself.
    """
    if query.dtype == torch.bfloat16 and use_qk_l2norm_in_kernel:
        direct = _direct_chunk(
            query, key, value, g, beta, initial_state, output_final_state
        )
        if direct is not None:
            return direct
    wrapper = available_wrapper()
    if wrapper is None or query.dtype != torch.bfloat16:
        repeat = value.shape[2] // query.shape[2]
        if repeat > 1:
            query = query.repeat_interleave(repeat, dim=2)
            key = key.repeat_interleave(repeat, dim=2)
        return chunk_gated_delta_rule_ref(
            query,
            key,
            value,
            g,
            beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
    out = wrapper(
        query.transpose(1, 2).contiguous(),
        key.transpose(1, 2).contiguous(),
        value.transpose(1, 2).contiguous(),
        g=g,
        beta=beta,
        scale=query.shape[-1] ** -0.5,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )
    output = out[0].to(query.dtype)
    state = out[1] if output_final_state else None
    return output, state


# The composite op takes grouped key heads directly (the callers' q/k stay at
# ``k_heads``, see ``kernels.gated_delta_heads``).
chunk_gated_delta_rule.grouped_heads = True  # type: ignore[attr-defined]


def _load_conv() -> Callable[..., Any] | None:
    """``causal_conv1d_fn`` from the installed fla_npu package, else ``None``."""
    try:
        from fla_npu.ops import ascendc  # type: ignore[attr-defined]
    except Exception:
        return None
    return getattr(ascendc, "causal_conv1d_fn", None)


def available_conv() -> Callable[..., Any] | None:
    """The fla-npu Ascend C causal convolution op this install provides, loaded once, else ``None``."""
    if "conv" not in _CACHE:
        try:
            _CACHE["conv"] = _load_conv()
        except Exception:
            _CACHE["conv"] = None
    return _CACHE["conv"]


def self_test_conv(device: int | None) -> str | None:
    """Why the causal convolution slot cannot run on ``device``, or None when it runs."""
    key = f"conv_self_test:{device}"
    if key not in _CACHE:
        _CACHE[key] = _probe_conv(device)
    return _CACHE[key]


def _probe_conv(device: int | None) -> str | None:
    conv = available_conv()
    if conv is None:
        return "no fla-npu causal_conv1d"
    npu = getattr(torch, "npu", None)
    available = getattr(npu, "is_available", None)
    if available is None or not available():
        return None
    channels, width, time = 64, 4, 64
    target = torch.device("npu", device or 0)
    generator = torch.Generator().manual_seed(0)
    try:
        x = torch.randn(1, time, channels, generator=generator).to(
            target, torch.bfloat16
        )
        weight = torch.randn(width, channels, generator=generator).to(
            target, torch.bfloat16
        )
        out = conv(x, weight, None, activation="silu")
        npu.synchronize(device or 0)
        if tuple(out.shape) != (1, time, channels):
            return f"output shape {tuple(out.shape)}"
        if not bool(torch.isfinite(out.float()).all()):
            return "non-finite output"
        return None
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


# The convolution slot's layouts: a [B, C, T] input and a [C, width] weight.
_CONV_INPUT_RANK = 3
_CONV_WEIGHT_RANK = 2
_CONV_WIDTHS = (2, 3, 4)


def _conv_eligible(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    activation: str | None,
) -> bool:
    """Whether the fla-npu convolution op can run on these slot inputs."""
    return (
        hidden_states.device.type == "npu"
        and hidden_states.dtype in (torch.bfloat16, torch.float16)
        and hidden_states.ndim == _CONV_INPUT_RANK
        and activation in (None, "silu", "swish")
        and weight.ndim == _CONV_WEIGHT_RANK
        and weight.shape[0] == hidden_states.shape[1]
        and weight.shape[1] in _CONV_WIDTHS
        and weight.shape[0] % 16 == 0
        and weight.dtype == hidden_states.dtype
        and weight.device == hidden_states.device
        and (
            bias is None
            or (
                bias.dtype == hidden_states.dtype
                and bias.device == hidden_states.device
                and bias.shape == (hidden_states.shape[1],)
            )
        )
    )


def causal_conv1d(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
) -> torch.Tensor:
    """The fla-npu Ascend C causal convolution on the slot's ``[B, C, T]`` inputs.

    Callers hand over the projection's ``[B, C, T]`` view of a contiguous
    ``[B, T, C]`` tensor; the op reads that view directly (no transpose copy)
    and this wrapper returns its ``[B, T, C]`` output as a ``[B, C, T]`` view,
    so a caller that transposes back gets a contiguous ``[B, T, C]`` result
    and joins it without another copy. ``weight`` is the slot's ``[C, width]``;
    the op takes ``[width, C]``. Off the NPU, for other dtypes/activations, or
    when the input is not such an NLC view, the reference runs unchanged.
    """
    conv = available_conv()
    if conv is None or not _conv_eligible(hidden_states, weight, bias, activation):
        return causal_conv1d_ref(
            hidden_states, weight, bias=bias, activation=activation
        )
    x = hidden_states.transpose(1, 2)
    if not x.is_contiguous():
        return causal_conv1d_ref(
            hidden_states, weight, bias=bias, activation=activation
        )
    out = conv(x, weight.transpose(0, 1).contiguous(), bias, activation=activation)
    return out.transpose(1, 2)


# The op reads and returns NLC layout: the branch convolution joins outputs in
# that layout without a transpose copy and long runs need no vendor-tiling split.
causal_conv1d.channels_last = True  # type: ignore[attr-defined]
