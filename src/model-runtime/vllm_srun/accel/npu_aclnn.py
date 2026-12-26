"""Native CANN / ``torch_npu`` GDN kernel for Ascend 910B.

Provides a measured approximate ``chunk_gated_delta_rule`` implementation on
Ascend 910B (``torch-npu-aclnn``, ``exact=False``, gated behind the explicit
``NPU_ACLNN_APPROXIMATE`` opt-in so exact callers and unmeasured quantized
``decision3`` packages stay on ``chunk_gated_delta_rule_ref`` by default).

Wraps stock CANN 9.1.0 ACLNN ``torch_npu.npu_chunk_gated_delta_rule`` in BF16
(with FP32 Q/K L2 norm, ``int32`` ``actual_seq_lengths`` for both uniform
batches and packed varlen ``cu_seqlens``, and transposed ``[B, H, V, K]`` state
layout). Measured on Ascend 910B2: 36.6x-134.1x faster than
``chunk_gated_delta_rule_ref`` (``0.74x-1.12x`` vs ``fla-npu 26.9.1``).
Non-BF16 inputs, empty inputs, and installs without the ACLNN op fall back to
``chunk_gated_delta_rule_ref``.
"""

from __future__ import annotations

import itertools
import os
import sys
from typing import Any

import torch

from .kernels import chunk_gated_delta_rule_ref, l2norm

MEASURED = frozenset({"ascend910b"})
_OPT_IN = "NPU_ACLNN_APPROXIMATE"
_TRUTHY = frozenset({"1", "true", "yes", "on"})

_CACHE: dict[str, Any] = {}
_SEQ_LEN_CACHE: dict[tuple[str, int | None, int, int], torch.Tensor] = {}
_MAX_SEQ_LEN_CACHE = 256
_DEFAULT_CHUNK_SIZE = 64
_PROBE = (1, 64, 32, 16, 128)


def _torch_npu() -> Any:
    """The ``torch_npu`` module once imported, else ``None``."""
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return None
    return sys.modules.get("torch_npu")


def measured(soc: str) -> bool:
    """Whether the native Ascend ACLNN GDN slot was measured on ``soc``."""
    return soc in MEASURED


def opted_in() -> bool:
    """Whether the caller enabled the approximate CANN ACLNN GDN slot."""
    return os.environ.get(_OPT_IN, "").strip().lower() in _TRUTHY


def _aclnn_op() -> Any:
    """``torch_npu.npu_chunk_gated_delta_rule`` when shipped by this install, else ``None``."""
    module = _torch_npu()
    return getattr(module, "npu_chunk_gated_delta_rule", None)


def available() -> bool:
    """Whether this install ships ``torch_npu.npu_chunk_gated_delta_rule``."""
    return _aclnn_op() is not None


def _uniform_seq_lengths(
    batch_size: int, seq_len: int, device: torch.device
) -> torch.Tensor:
    key = (device.type, device.index, batch_size, seq_len)
    cached = _SEQ_LEN_CACHE.get(key)
    if cached is None:
        if len(_SEQ_LEN_CACHE) >= _MAX_SEQ_LEN_CACHE:
            _SEQ_LEN_CACHE.clear()
        cached = torch.full((batch_size,), seq_len, dtype=torch.int32, device=device)
        _SEQ_LEN_CACHE[key] = cached
    return cached


def self_test(device: int | None) -> str | None:
    """Verify ``npu_chunk_gated_delta_rule`` runs and returns finite output on ``device``."""
    key = f"self_test:{device}"
    if key not in _CACHE:
        _CACHE[key] = _probe(device)
    return _CACHE[key]


def _probe(device: int | None) -> str | None:
    if not available():
        return "no torch_npu.npu_chunk_gated_delta_rule"
    npu = getattr(torch, "npu", None)
    is_available = getattr(npu, "is_available", None)
    if npu is None or is_available is None or not is_available():
        return None
    batch, time, heads, key_heads, dim = _PROBE
    target = torch.device("npu", device or 0)
    generator = torch.Generator().manual_seed(0)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator).to(target, torch.bfloat16)

    def rand(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=generator).to(target, torch.bfloat16)

    try:
        query = randn(batch, time, heads, dim)
        key = randn(batch, time, key_heads, dim).repeat_interleave(
            heads // key_heads, dim=2
        )
        value = randn(batch, time, heads, dim)
        g = -rand(batch, time, heads).float()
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


def _fallback(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if cu_seqlens is None:
        return chunk_gated_delta_rule_ref(
            query,
            key,
            value,
            g,
            beta,
            chunk_size=chunk_size,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
    if query.shape[0] != 1:
        raise ValueError(f"cu_seqlens requires batch_size == 1, got {query.shape[0]}")
    bounds = (
        cu_seqlens_cpu.tolist() if cu_seqlens_cpu is not None else cu_seqlens.tolist()
    )
    outputs: list[torch.Tensor] = []
    states: list[torch.Tensor] = []
    for index, (start, end) in enumerate(itertools.pairwise(bounds)):
        init_i = initial_state[index : index + 1] if initial_state is not None else None
        if end <= start:
            if output_final_state:
                if init_i is not None:
                    states.append(init_i.to(torch.float32))
                else:
                    states.append(
                        torch.zeros(
                            (1, value.shape[-2], key.shape[-1], value.shape[-1]),
                            dtype=torch.float32,
                            device=query.device,
                        )
                    )
            continue
        out_i, state_i = chunk_gated_delta_rule_ref(
            query[:, start:end],
            key[:, start:end],
            value[:, start:end],
            g[:, start:end],
            beta[:, start:end],
            chunk_size=chunk_size,
            initial_state=init_i,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
        outputs.append(out_i)
        if output_final_state and state_i is not None:
            states.append(state_i)
    merged_out = (
        torch.cat(outputs, dim=1)
        if outputs
        else query.new_empty((1, 0, value.shape[-2], value.shape[-1]))
    )
    merged_state = torch.cat(states, dim=0) if (output_final_state and states) else None
    return merged_out, merged_state


def chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_cpu: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Native ``torch_npu.npu_chunk_gated_delta_rule`` wrapper for ``[B, T, H, D]`` and packed varlen inputs."""
    op = _aclnn_op()
    if (
        op is None
        or query.dtype != torch.bfloat16
        or query.shape[0] == 0
        or query.shape[1] == 0
    ):
        return _fallback(
            query,
            key,
            value,
            g,
            beta,
            initial_state,
            output_final_state,
            use_qk_l2norm_in_kernel,
            cu_seqlens,
            cu_seqlens_cpu,
            chunk_size=chunk_size,
        )

    batch_size, seq_len, k_heads, k_dim = query.shape
    v_heads, v_dim = value.shape[-2], value.shape[-1]
    if cu_seqlens is not None:
        if batch_size != 1:
            raise ValueError(f"cu_seqlens requires batch_size == 1, got {batch_size}")
        if cu_seqlens_cpu is not None and bool(
            (cu_seqlens_cpu[1:] <= cu_seqlens_cpu[:-1]).any()
        ):
            return _fallback(
                query,
                key,
                value,
                g,
                beta,
                initial_state,
                output_final_state,
                use_qk_l2norm_in_kernel,
                cu_seqlens,
                cu_seqlens_cpu,
                chunk_size=chunk_size,
            )
        actual_seq_lengths = (
            (cu_seqlens[1:] - cu_seqlens[:-1]).to(dtype=torch.int32).contiguous()
        )
        num_seqs = int(actual_seq_lengths.numel())
    else:
        actual_seq_lengths = _uniform_seq_lengths(batch_size, seq_len, query.device)
        num_seqs = batch_size

    q_flat = query.reshape(-1, k_heads, k_dim)
    k_flat = key.reshape(-1, key.shape[-2], k_dim)
    if use_qk_l2norm_in_kernel:
        q_flat = l2norm(q_flat.float(), dim=-1, eps=1e-6).to(torch.bfloat16)
        k_flat = l2norm(k_flat.float(), dim=-1, eps=1e-6).to(torch.bfloat16)
    q_flat = q_flat.contiguous()
    k_flat = k_flat.contiguous()
    v_flat = value.reshape(-1, v_heads, v_dim).contiguous()
    g_flat = g.reshape(-1, v_heads).to(torch.float32).contiguous()
    beta_flat = beta.reshape(-1, v_heads).to(torch.bfloat16).contiguous()

    if initial_state is None:
        state_in = torch.zeros(
            (num_seqs, v_heads, v_dim, k_dim),
            dtype=torch.bfloat16,
            device=query.device,
        )
    else:
        state_in = initial_state.transpose(-1, -2).to(torch.bfloat16).contiguous()

    out_flat, final_state = op(
        q_flat,
        k_flat,
        v_flat,
        beta=beta_flat,
        initial_state=state_in,
        actual_seq_lengths=actual_seq_lengths,
        scale=float(k_dim**-0.5),
        g=g_flat,
    )
    out = out_flat.reshape(batch_size, seq_len, v_heads, v_dim)
    state = (
        final_state.transpose(-1, -2).to(torch.float32).contiguous()
        if output_final_state
        else None
    )
    return out, state
