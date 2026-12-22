"""Native CANN / ``torch_npu`` GDN kernels for Ascend 910B.

Provides two measured approximate ``chunk_gated_delta_rule`` implementations on
Ascend 910B (both registered ``exact=False`` and gated behind the explicit
``NPU_ACLNN_APPROXIMATE`` opt-in so exact callers and unmeasured quantized
``decision3`` packages stay on ``chunk_gated_delta_rule_ref`` by default):

1. ``chunk_gated_delta_rule_exact`` (``torch-npu-block-fp32``, ``exact=False``):
   FP32 chunked recurrence that replaces NPU-slow ``torch.linalg.solve_triangular``
   with block-recursive doubling inversion of unit lower-triangular ``(I + L)``
   (every intermediate is an actual principal subblock of ``(I + L)^{-1}``,
   avoiding high-power overflow). Measured on Ascend 910B2: 8.1x-61.9x faster
   than ``chunk_gated_delta_rule_ref`` with ``<= 4.1e-7`` relative error even on
   ill-conditioned 64x64 systems (``6.1e-5`` max abs diff on served BF16 shapes).
2. ``chunk_gated_delta_rule`` (``torch-npu-aclnn``, ``exact=False``): Native
   CANN 9.1.0 ACLNN ``torch_npu.npu_chunk_gated_delta_rule`` in BF16 (with FP32
   Q/K L2 norm and transposed ``[B, H, V, K]`` state layout). Measured on Ascend
   910B2: 36.6x-134.1x faster than ``chunk_gated_delta_rule_ref``
   (``0.74x-1.12x`` vs ``fla-npu 26.9.1``).
"""

from __future__ import annotations

import itertools
import os
import sys
from typing import Any

import torch
import torch.nn.functional as F

from .kernels import chunk_gated_delta_rule_ref, l2norm

MEASURED = frozenset({"ascend910b"})
_OPT_IN = "NPU_ACLNN_APPROXIMATE"
_TRUTHY = frozenset({"1", "true", "yes", "on"})

_CACHE: dict[str, Any] = {}
_SEQ_LEN_CACHE: dict[tuple[str, int | None, int, int], torch.Tensor] = {}
_BLOCK_CACHE: dict[
    tuple[int, str, int | None], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
] = {}
_MAX_SEQ_LEN_CACHE = 256
_MIN_BLOCK_CHUNK = 2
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
    """Whether the native Ascend GDN slots were measured on ``soc``."""
    return soc in MEASURED


def opted_in() -> bool:
    """Whether the caller enabled the approximate CANN/block-FP32 GDN slots."""
    return os.environ.get(_OPT_IN, "").strip().lower() in _TRUTHY


def available() -> bool:
    """Whether this install ships ``torch_npu.npu_chunk_gated_delta_rule``."""
    module = _torch_npu()
    return module is not None and hasattr(module, "npu_chunk_gated_delta_rule")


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


def _block_masks(
    chunk_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (chunk_size, device.type, device.index)
    cached = _BLOCK_CACHE.get(key)
    if cached is None:
        mask_upper = torch.ones(
            chunk_size, chunk_size, dtype=torch.bool, device=device
        ).triu(1)
        mask_upper_diag = torch.ones(
            chunk_size, chunk_size, dtype=torch.bool, device=device
        ).triu(0)
        eye2 = torch.eye(2, dtype=torch.float32, device=device)
        cached = (mask_upper, mask_upper_diag, eye2)
        _BLOCK_CACHE[key] = cached
    return cached


def _inv_unit_lower_block(l_strict: torch.Tensor, eye2: torch.Tensor) -> torch.Tensor:
    """Exact block-doubling inverse ``(I + L)^{-1}`` for strictly lower-triangular ``[..., N, N]`` ``L`` (power-of-two ``N``)."""
    shape = l_strict.shape[:-2]
    n = l_strict.shape[-1]
    l_flat = l_strict.reshape(-1, n, n)
    m = l_flat.shape[0]
    l2 = l_flat.view(m, n // 2, 2, n // 2, 2)
    diag2 = l2.diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2)
    inv = eye2 - diag2
    s = 2
    while s < n:
        k = n // (2 * s)
        ls = l_flat.view(m, k, 2, s, k, 2, s)
        c_blocks = ls[:, :, 1, :, :, 0, :].diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2)
        ai = inv[:, 0::2]
        bi = inv[:, 1::2]
        off = -(bi @ c_blocks @ ai)
        zero = torch.zeros_like(ai)
        inv = torch.cat(
            [torch.cat([ai, zero], dim=-1), torch.cat([off, bi], dim=-1)], dim=-2
        )
        s *= 2
    return inv.reshape(*shape, n, n)


def chunk_gated_delta_rule_exact(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact FP32 chunked gated-delta rule using block-recursive doubling inversion (no ``solve_triangular``)."""
    if (
        chunk_size < _MIN_BLOCK_CHUNK
        or (chunk_size & (chunk_size - 1)) != 0
        or query.shape[0] == 0
        or query.shape[1] == 0
    ):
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

    initial_dtype = query.dtype
    batch_size, sequence_length, _, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    mask_upper, mask_upper_diag, eye2 = _block_masks(chunk_size, query.device)

    query_f, key_f, value_f, beta_f, decay_f = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, g)
    ]
    if use_qk_l2norm_in_kernel:
        query_f = l2norm(query_f, dim=-1, eps=1e-6)
        key_f = l2norm(key_f, dim=-1, eps=1e-6)
    query_f = query_f * (k_head_dim**-0.5)

    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    if pad_size:
        query_f, key_f, value_f = (
            F.pad(x, (0, 0, 0, pad_size)) for x in (query_f, key_f, value_f)
        )
        beta_f, decay_f = (F.pad(x, (0, pad_size)) for x in (beta_f, decay_f))
    num_chunks = (sequence_length + pad_size) // chunk_size

    v_beta = value_f * beta_f.unsqueeze(-1)
    k_beta = key_f * beta_f.unsqueeze(-1)
    query_c, key_c, k_beta_c, v_beta_c = [
        x.reshape(batch_size, num_v_heads, num_chunks, chunk_size, x.shape[-1])
        for x in (query_f, key_f, k_beta, v_beta)
    ]
    decay_c = decay_f.reshape(batch_size, num_v_heads, num_chunks, chunk_size)
    cum_decay = decay_c.cumsum(dim=3)
    pairwise_decay = (
        (cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3))
        .masked_fill(mask_upper, float("-inf"))
        .exp()
    )
    key_c_t = key_c.transpose(-1, -2)
    ut_strict = ((k_beta_c @ key_c_t) * pairwise_decay).masked_fill(
        mask_upper_diag, 0.0
    )
    intra_chunk_attn = (query_c @ key_c_t) * pairwise_decay
    inv = _inv_unit_lower_block(ut_strict, eye2)

    if num_chunks == 1 and initial_state is None and not output_final_state:
        new_values = inv @ v_beta_c
        core_out = intra_chunk_attn @ new_values
        core_out = core_out.reshape(batch_size, num_v_heads, -1, v_head_dim)[
            :, :, :sequence_length
        ]
        return (
            core_out.transpose(1, 2).to(
                initial_dtype, memory_format=torch.contiguous_format
            ),
            None,
        )

    cum_decay_exp = cum_decay.exp().unsqueeze(-1)
    decayed_k_beta = k_beta_c * cum_decay_exp
    if v_head_dim == k_head_dim:
        solved = inv @ torch.cat([v_beta_c, decayed_k_beta], dim=-1)
        new_values, k_cumdecay = solved.chunk(2, dim=-1)
    else:
        new_values = inv @ v_beta_c
        k_cumdecay = inv @ decayed_k_beta

    query_scaled = query_c * cum_decay_exp
    key_scaled_t = (
        key_c * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    ).transpose(-1, -2)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    outs: list[torch.Tensor] = []
    if initial_state is None:
        v_new0 = new_values[:, :, 0]
        outs.append(intra_chunk_attn[:, :, 0] @ v_new0)
        last_recurrent_state = key_scaled_t[:, :, 0] @ v_new0
        start_chunk = 1
    else:
        last_recurrent_state = initial_state.to(
            dtype=torch.float32, device=query.device
        )
        start_chunk = 0

    for i in range(start_chunk, num_chunks):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ last_recurrent_state
        inter_chunk_attn = query_scaled[:, :, i] @ last_recurrent_state
        outs.append(inter_chunk_attn + intra_chunk_attn[:, :, i] @ v_new)
        if i + 1 < num_chunks or output_final_state:
            last_recurrent_state = (
                last_recurrent_state * chunk_decay[:, :, i]
                + key_scaled_t[:, :, i] @ v_new
            )

    core_attn_out = torch.stack(outs, dim=2).reshape(
        batch_size, num_v_heads, -1, v_head_dim
    )[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).to(
        initial_dtype, memory_format=torch.contiguous_format
    )
    return core_attn_out, last_recurrent_state if output_final_state else None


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
        return chunk_gated_delta_rule_exact(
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
        out_i, state_i = chunk_gated_delta_rule_exact(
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
    module = _torch_npu()
    if (
        module is None
        or not hasattr(module, "npu_chunk_gated_delta_rule")
        or chunk_size != _DEFAULT_CHUNK_SIZE
        or query.dtype != torch.bfloat16
        or key.dtype != torch.bfloat16
        or value.dtype != torch.bfloat16
        or query.shape[0] == 0
        or query.shape[1] == 0
        or key.shape[-1] != value.shape[-1]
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

    out_flat, final_state = module.npu_chunk_gated_delta_rule(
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
