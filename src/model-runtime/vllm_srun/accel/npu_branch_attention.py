"""State-once branch attention on Ascend NPUs via ``torch_npu.npu_fused_infer_attention_score``.

A state-once forward (``engines/native/models/branch.py``) packs states and the
question blocks branched from them in one row. Running PyTorch SDPA per state
and per block (``SegmentAttention``) launches O(blocks) separate kernels and
copies each state's keys and values once per block.

``NpuBranchAttention`` runs the states in one variable-length TND launch and
reads each state's keys and values in place for all blocks that share it:

- On full-attention layers, every block of one state attends to that state's
  keys and values in a single zero-copy TND call (``softmax_lse_flag=True``),
  and each block attends to its own keys and values in a second TND call. The
  two partial outputs combine via ``o2 + (o1 - o2) * sigmoid(lse1 - lse2)``.
- On sliding-window layers, short blocks (length <= ``window // 2``) split
  their state into the shared suffix every query in the group sees unmasked
  (zero-copy) and at most ``max_block - 1`` boundary keys combined with each
  block's own keys under a right-aligned band mask (``sparse_mode=4``), merged
  with the same LSE identity. Longer blocks run directly in one banded TND call.
- On the last layer (``last=True``), only the requested readout rows ``read``
  compute queries, with zero-copy shared state suffixes and no attention masks.

Approximate slot (``exact=False``): online-softmax LSE merging and TND tiling
sum in a different order than eager per-segment SDPA, staying within BF16
rounding (max 1 ULP on the parity matrix). Measured on Ascend 910B2
(``ascend910b``, CANN 9.1.0, torch_npu 2.10.0.post7).
"""

from __future__ import annotations

import bisect
import sys
from collections.abc import Sequence
from itertools import pairwise
from typing import Any

import torch

from ..engines.native.models.branch import CAUSAL, PREFIX_BIDIR, Branches

MEASURED = frozenset({"ascend910b"})
# Ascend A2 TND FIA supports standard attention head widths up to 512 and at most 4,096 sequences.
SUPPORTED_HEAD_DIMS = frozenset({64, 128, 192, 256, 512})
_MAX_FIA_SEQS = 4096
_MAX_PRUNED_KV_RATIO = 4
_MIN_PRUNED_KV_BUDGET = 65536

_CACHE: dict[str, str | None] = {}
_MASK_CACHE: dict[tuple[str, int | None], torch.Tensor] = {}
_COMPRESSED_MASK_SIZE = 2048
_UNBOUNDED = 2147483647


def _torch_npu() -> Any:
    """The ``torch_npu`` module once imported, else ``None``."""
    try:
        import torch_npu  # noqa: F401
    except Exception:
        return None
    return sys.modules.get("torch_npu")


def _fia_op() -> Any:
    """``torch_npu.npu_fused_infer_attention_score`` when shipped, else ``None``."""
    module = _torch_npu()
    return getattr(module, "npu_fused_infer_attention_score", None)


def measured(soc: str) -> bool:
    """Whether NPU FIA branch attention was measured on ``soc``."""
    return soc in MEASURED


def available() -> bool:
    """Whether this install ships ``torch_npu.npu_fused_infer_attention_score``."""
    return _fia_op() is not None


def fits(largest_score: float) -> bool:
    """FIA uses running-maximum online softmax, so any finite score scale fits."""
    del largest_score
    return True


def supports_shape(head_dim: int, heads: int, kv_heads: int) -> bool:
    """Whether Ascend A2 FIA TND supports this attention geometry."""
    return (
        head_dim in SUPPORTED_HEAD_DIMS
        and kv_heads > 0
        and heads >= kv_heads
        and heads % kv_heads == 0
    )


def _causal_mask(device: torch.device) -> torch.Tensor:
    """Fixed 2048x2048 upper-triangular boolean mask required by CANN sparse_mode 3 and 4."""
    key = (device.type, device.index)
    mask = _MASK_CACHE.get(key)
    if mask is None:
        mask = torch.triu(
            torch.ones(
                (_COMPRESSED_MASK_SIZE, _COMPRESSED_MASK_SIZE),
                dtype=torch.bool,
                device=device,
            ),
            diagonal=1,
        )
        _MASK_CACHE[key] = mask
    return mask


def _merge_lse(
    o1: torch.Tensor,
    l1: torch.Tensor,
    o2: torch.Tensor,
    l2: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Exact online-softmax combination of two disjoint key partitions."""
    w1 = torch.sigmoid(l1.float() - l2.float())
    return (o2.float() + (o1.float() - o2.float()) * w1).to(dtype)


def _gather(
    x: torch.Tensor, sl: slice | None, idx: torch.Tensor | None
) -> torch.Tensor:
    if sl is not None:
        return x[sl]
    assert idx is not None
    return x[idx]


def _scatter(
    out: torch.Tensor,
    values: torch.Tensor,
    sl: slice | None,
    idx: torch.Tensor | None,
) -> None:
    if sl is not None:
        out[sl] = values
    else:
        assert idx is not None
        out[idx] = values


def _contiguous_or_index(
    indices: Sequence[int], device: torch.device
) -> tuple[slice | None, torch.Tensor | None]:
    if not indices:
        return slice(0, 0), None
    start = indices[0]
    if all(v == start + offset for offset, v in enumerate(indices)):
        return slice(start, start + len(indices)), None
    return None, torch.tensor(list(indices), dtype=torch.long, device=device)


def self_test(device: int | None) -> str | None:
    """Verify ``npu_fused_infer_attention_score`` TND + LSE runs cleanly on ``device``."""
    key = f"self_test:{device}"
    if key not in _CACHE:
        _CACHE[key] = _probe(device)
    return _CACHE[key]


def _probe(device: int | None) -> str | None:
    op = _fia_op()
    if op is None:
        return "no torch_npu.npu_fused_infer_attention_score"
    npu = getattr(torch, "npu", None)
    is_available = getattr(npu, "is_available", None)
    if npu is None or is_available is None or not is_available():
        return None
    target = torch.device("npu", device or 0)
    try:
        q = torch.randn((8, 4, 128), dtype=torch.bfloat16, device=target)
        k = torch.randn((16, 2, 128), dtype=torch.bfloat16, device=target)
        v = torch.randn((16, 2, 128), dtype=torch.bfloat16, device=target)
        out, lse = op(
            q,
            k,
            v,
            num_heads=4,
            num_key_value_heads=2,
            input_layout="TND",
            scale=float(128**-0.5),
            actual_seq_lengths=[8],
            actual_seq_lengths_kv=[16],
            sparse_mode=0,
            softmax_lse_flag=True,
        )
        npu.synchronize(device or 0)
        if tuple(out.shape) != (8, 4, 128) or tuple(lse.shape) != (8, 4, 1):
            return f"unexpected shapes {tuple(out.shape)} / {tuple(lse.shape)}"
        if not (
            bool(torch.isfinite(out.float()).all())
            and bool(torch.isfinite(lse.float()).all())
        ):
            return "non-finite output"
        return None
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


class NpuBranchAttention:
    """Zero-copy shared-state branch attention planner for ``MuseGlimmerBackbone`` on Ascend NPUs."""

    def __init__(
        self,
        branches: Branches,
        window: int | None,
        read: Sequence[int] | None = None,
    ) -> None:
        if branches.layout not in (CAUSAL, PREFIX_BIDIR):
            raise ValueError(f"no NPU branch attention for layout {branches.layout!r}")
        self.window = window
        self.bidirectional = branches.layout == PREFIX_BIDIR
        self.kept = branches.kept
        self.split = branches.state_tokens
        self.device = branches.device
        self.state_cu = branches.cu_states_host[1:]

        owner_groups: dict[int, list[tuple[int, int]]] = {}
        base = self.split
        for owner, a, b in zip(
            branches.owners,
            branches.cu_blocks_host[:-1],
            branches.cu_blocks_host[1:],
            strict=True,
        ):
            owner_groups.setdefault(owner, []).append((base + a, base + b))

        self.full_groups: list[
            tuple[slice, slice | None, torch.Tensor | None, list[int], int]
        ] = []
        for owner, ranges in owner_groups.items():
            sk = branches.state_keys(owner)
            contiguous = all(r1[1] == r2[0] for r1, r2 in pairwise(ranges))
            q_slice = slice(ranges[0][0], ranges[-1][1]) if contiguous else None
            q_idx = (
                None
                if contiguous
                else torch.tensor(
                    [t for a, b in ranges for t in range(a, b)],
                    dtype=torch.long,
                    device=self.device,
                )
            )
            cu: list[int] = []
            acc = 0
            for a, b in ranges:
                acc += b - a
                cu.append(acc)
            self.full_groups.append((slice(sk.start, sk.stop), q_slice, q_idx, cu, acc))

        self.sliding_plans: list[tuple[Any, ...]] = []
        if window is not None:
            short_cap = max(1, window // 2)
            for owner, ranges in owner_groups.items():
                sk = branches.state_keys(owner)
                state_len = sk.stop - sk.start
                short_ranges = [(a, b) for a, b in ranges if (b - a) <= short_cap]
                long_ranges = [(a, b) for a, b in ranges if (b - a) > short_cap]
                if short_ranges:
                    max_b = max(b - a for a, b in short_ranges)
                    contiguous = all(
                        r1[1] == r2[0] for r1, r2 in pairwise(short_ranges)
                    )
                    q_slice = (
                        slice(short_ranges[0][0], short_ranges[-1][1])
                        if contiguous
                        else None
                    )
                    q_idx = (
                        None
                        if contiguous
                        else torch.tensor(
                            [t for a, b in short_ranges for t in range(a, b)],
                            dtype=torch.long,
                            device=self.device,
                        )
                    )
                    if state_len == 0:
                        cu_q: list[int] = []
                        acc = 0
                        for a, b in short_ranges:
                            acc += b - a
                            cu_q.append(acc)
                        self.sliding_plans.append(
                            ("short_no_state", q_slice, q_idx, cu_q)
                        )
                    elif state_len + max_b <= window:
                        cu_q = []
                        acc = 0
                        for a, b in short_ranges:
                            acc += b - a
                            cu_q.append(acc)
                        self.sliding_plans.append(
                            (
                                "short_all_common",
                                slice(sk.start, sk.stop),
                                q_slice,
                                q_idx,
                                cu_q,
                                acc,
                            )
                        )
                    else:
                        edge_start = max(0, state_len - window + 1)
                        common_start = state_len + max_b - window
                        edge_len = common_start - edge_start
                        common_slice = slice(sk.start + common_start, sk.stop)
                        edge_range = range(
                            sk.start + edge_start, sk.start + common_start
                        )
                        kv_list: list[int] = []
                        cu_q = []
                        cu_k: list[int] = []
                        aq = ak = 0
                        for a, b in short_ranges:
                            blen = b - a
                            kv_list.extend(edge_range)
                            kv_list.extend(range(self.kept + a, self.kept + b))
                            aq += blen
                            ak += edge_len + blen
                            cu_q.append(aq)
                            cu_k.append(ak)
                        kv_idx = torch.tensor(
                            kv_list, dtype=torch.long, device=self.device
                        )
                        self.sliding_plans.append(
                            (
                                "short_split",
                                common_slice,
                                q_slice,
                                q_idx,
                                kv_idx,
                                cu_q,
                                cu_k,
                                max_b - 1,
                                aq,
                            )
                        )
                if long_ranges:
                    reach = min(state_len, window - 1)
                    q_idx = torch.tensor(
                        [t for a, b in long_ranges for t in range(a, b)],
                        dtype=torch.long,
                        device=self.device,
                    )
                    kv_list = []
                    cu_q = []
                    cu_k = []
                    aq = ak = 0
                    for a, b in long_ranges:
                        blen = b - a
                        kv_list.extend(range(sk.stop - reach, sk.stop))
                        kv_list.extend(range(self.kept + a, self.kept + b))
                        aq += blen
                        ak += reach + blen
                        cu_q.append(aq)
                        cu_k.append(ak)
                    kv_idx = torch.tensor(kv_list, dtype=torch.long, device=self.device)
                    self.sliding_plans.append(
                        ("long_direct", q_idx, kv_idx, cu_q, cu_k, window - 1)
                    )

        self._branches = branches
        self._read: list[int] | None = list(read) if read is not None else None
        self._total_tokens = self.split + (
            branches.cu_blocks_host[-1] if branches.cu_blocks_host else 0
        )
        self._last_plans: dict[
            bool, tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]
        ] = {}

    def disable_last_pruning(self) -> None:
        """Clear last-layer pruning so the last layer runs unpruned attention and slices outputs."""
        self._read = None
        self._last_plans.clear()

    def can_prune_last(self, sliding: bool) -> bool:
        """Whether pruning the last layer to ``self._read`` stays within FIA sequence and KV limits."""
        if self._read is None:
            return False
        if sliding and self.window is None:
            return False
        kv_budget = max(
            _MIN_PRUNED_KV_BUDGET, _MAX_PRUNED_KV_RATIO * max(1, self._total_tokens)
        )
        cu_states = self._branches.cu_states_host
        cu_blocks = self._branches.cu_blocks_host
        state_reads_by_slot: dict[int, list[int]] = {}
        block_reads_by_owner: dict[int, list[tuple[int, int, int]]] = {}
        for row in self._read:
            if row < self.split:
                slot = bisect.bisect_right(cu_states, row) - 1
                state_reads_by_slot.setdefault(slot, []).append(row - cu_states[slot])
            else:
                rel = row - self.split
                blk = bisect.bisect_right(cu_blocks, rel) - 1
                owner = self._branches.owners[blk]
                b_start = self.split + cu_blocks[blk]
                b_end = self.split + cu_blocks[blk + 1]
                block_reads_by_owner.setdefault(owner, []).append(
                    (b_start, b_end, row - b_start)
                )

        gathered_kv = 0
        if state_reads_by_slot and (sliding or not self.bidirectional):
            state_seqs = sum(len(entries) for entries in state_reads_by_slot.values())
            if state_seqs > _MAX_FIA_SEQS:
                return False
            for entries in state_reads_by_slot.values():
                for local_pos in entries:
                    lo = (
                        max(0, local_pos - self.window + 1)
                        if (sliding and self.window is not None)
                        else 0
                    )
                    gathered_kv += local_pos + 1 - lo
                    if gathered_kv > kv_budget:
                        return False

        for owner, block_entries in block_reads_by_owner.items():
            if len(block_entries) > _MAX_FIA_SEQS:
                return False
            sk = self._branches.state_keys(owner)
            state_len = sk.stop - sk.start
            if not sliding:
                common_len = state_len
                r_s_list = [state_len] * len(block_entries)
            else:
                assert self.window is not None
                r_s_list = [
                    max(0, min(state_len, self.window - 1 - offset))
                    for _, _, offset in block_entries
                ]
                common_len = min(r_s_list)
            for (b_start, b_end, offset), r_s in zip(
                block_entries, r_s_list, strict=True
            ):
                if r_s > common_len:
                    gathered_kv += r_s - common_len
                if not sliding and self.bidirectional:
                    gathered_kv += b_end - b_start
                elif not sliding:
                    gathered_kv += offset + 1
                else:
                    assert self.window is not None
                    gathered_kv += min(offset + 1, self.window)
                if gathered_kv > kv_budget:
                    return False

        return True

    def _get_last_plan(
        self, sliding: bool
    ) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
        plan = self._last_plans.get(sliding)
        if plan is None:
            assert self._read is not None
            plan = self._build_last_plan(self._branches, self._read, sliding=sliding)
            self._last_plans[sliding] = plan
        return plan

    def _build_last_plan(
        self, branches: Branches, read: Sequence[int], *, sliding: bool
    ) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
        """Precompute unmasked TND + zero-copy shared-state schedules for last-layer ``read`` rows."""
        cu_states = branches.cu_states_host
        cu_blocks = branches.cu_blocks_host
        state_reads_by_slot: dict[int, list[tuple[int, int]]] = {}
        block_reads_by_owner: dict[int, list[tuple[int, int, int, int]]] = {}
        for out_pos, row in enumerate(read):
            if row < self.split:
                slot = bisect.bisect_right(cu_states, row) - 1
                state_reads_by_slot.setdefault(slot, []).append(
                    (out_pos, row - cu_states[slot])
                )
            else:
                rel = row - self.split
                blk = bisect.bisect_right(cu_blocks, rel) - 1
                owner = branches.owners[blk]
                b_start = self.split + cu_blocks[blk]
                b_end = self.split + cu_blocks[blk + 1]
                block_reads_by_owner.setdefault(owner, []).append(
                    (out_pos, b_start, b_end, row - b_start)
                )

        # 1. State rows read on the last layer (e.g. pointer heads or arbitrary test rows)
        state_plans: list[tuple[Any, ...]] = []
        if state_reads_by_slot:
            if not sliding and self.bidirectional:
                # Every read row in a state sees the whole state unmasked (zero-copy!).
                for slot, entries in state_reads_by_slot.items():
                    s_start, s_end = cu_states[slot], cu_states[slot + 1]
                    q_sl, q_idx = _contiguous_or_index(
                        [pos for pos, _ in entries], self.device
                    )
                    state_plans.append(
                        (
                            "shared_state",
                            slice(self.kept + s_start, self.kept + s_end),
                            q_sl,
                            q_idx,
                            len(entries),
                        )
                    )
            else:
                # Causal or sliding: pack each read row as q_len=1 over its contiguous visible slice.
                out_positions: list[int] = []
                kv_list: list[int] = []
                cu_q: list[int] = []
                cu_k: list[int] = []
                aq = ak = 0
                for slot, entries in state_reads_by_slot.items():
                    s_start = cu_states[slot]
                    for out_pos, local_pos in entries:
                        lo = (
                            max(0, local_pos - self.window + 1)
                            if (sliding and self.window is not None)
                            else 0
                        )
                        hi = local_pos + 1
                        out_positions.append(out_pos)
                        kv_list.extend(
                            range(self.kept + s_start + lo, self.kept + s_start + hi)
                        )
                        aq += 1
                        ak += hi - lo
                        cu_q.append(aq)
                        cu_k.append(ak)
                q_sl, q_idx = _contiguous_or_index(out_positions, self.device)
                kv_idx = torch.tensor(kv_list, dtype=torch.long, device=self.device)
                state_plans.append(("direct_state", q_sl, q_idx, kv_idx, cu_q, cu_k))

        # 2. Block rows read on the last layer (grouped by owner for zero-copy shared state!)
        block_plans: list[tuple[Any, ...]] = []
        for owner, block_entries in block_reads_by_owner.items():
            sk = branches.state_keys(owner)
            state_len = sk.stop - sk.start
            q_sl, q_idx = _contiguous_or_index(
                [pos for pos, _, _, _ in block_entries], self.device
            )
            if not sliding:
                common_len = state_len
                r_s_list = [state_len] * len(block_entries)
            else:
                assert self.window is not None
                r_s_list = [
                    max(0, min(state_len, self.window - 1 - offset))
                    for _, _, _, offset in block_entries
                ]
                common_len = min(r_s_list)

            common_slice = slice(sk.stop - common_len, sk.stop)
            kv_list = []
            cu_q = []
            cu_k = []
            ak = 0
            for aq, ((_, b_start, b_end, offset), r_s) in enumerate(
                zip(block_entries, r_s_list, strict=True), start=1
            ):
                if r_s > common_len:
                    kv_list.extend(range(sk.stop - r_s, sk.stop - common_len))
                    ak += r_s - common_len
                if not sliding and self.bidirectional:
                    own_lo, own_hi = b_start, b_end
                elif not sliding:
                    own_lo, own_hi = b_start, b_start + offset + 1
                else:
                    assert self.window is not None
                    own_lo = b_start + max(0, offset - self.window + 1)
                    own_hi = b_start + offset + 1
                kv_list.extend(range(self.kept + own_lo, self.kept + own_hi))
                ak += own_hi - own_lo
                cu_q.append(aq)
                cu_k.append(ak)
            kv_idx = torch.tensor(kv_list, dtype=torch.long, device=self.device)
            block_plans.append(
                (common_slice, q_sl, q_idx, kv_idx, cu_q, cu_k, len(block_entries))
            )

        return state_plans, block_plans

    def _fia(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        heads: int,
        kv_heads: int,
        scale: float,
        cu_q: list[int],
        cu_k: list[int],
        *,
        sparse_mode: int = 0,
        mask: torch.Tensor | None = None,
        pre_tokens: int = _UNBOUNDED,
        next_tokens: int = _UNBOUNDED,
        lse: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        op = _fia_op()
        assert op is not None
        out, softmax_lse = op(
            q,
            k,
            v,
            num_heads=heads,
            num_key_value_heads=kv_heads,
            input_layout="TND",
            scale=scale,
            atten_mask=mask,
            actual_seq_lengths=cu_q,
            actual_seq_lengths_kv=cu_k,
            sparse_mode=sparse_mode,
            pre_tokens=pre_tokens,
            next_tokens=next_tokens,
            softmax_lse_flag=lse,
        )
        return out, softmax_lse

    def _run_last(
        self,
        plan: tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]],
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        heads: int,
        kv_heads: int,
        scale: float,
    ) -> torch.Tensor:
        out = torch.empty_like(q)
        state_plans, block_plans = plan
        for item in state_plans:
            if item[0] == "shared_state":
                _, kv_sl, q_sl, q_idx, total_q = item
                qb = _gather(q, q_sl, q_idx)
                res, _ = self._fia(
                    qb,
                    k[kv_sl],
                    v[kv_sl],
                    heads,
                    kv_heads,
                    scale,
                    [total_q],
                    [kv_sl.stop - kv_sl.start],
                    sparse_mode=0,
                )
                _scatter(out, res, q_sl, q_idx)
            else:
                _, q_sl, q_idx, kv_idx, cu_q, cu_k = item
                qb = _gather(q, q_sl, q_idx)
                res, _ = self._fia(
                    qb,
                    k[kv_idx],
                    v[kv_idx],
                    heads,
                    kv_heads,
                    scale,
                    cu_q,
                    cu_k,
                    sparse_mode=0,
                )
                _scatter(out, res, q_sl, q_idx)
        for common_slice, q_sl, q_idx, kv_idx, cu_q, cu_k, total_q in block_plans:
            qb = _gather(q, q_sl, q_idx)
            if common_slice.stop > common_slice.start:
                o1, l1 = self._fia(
                    qb,
                    k[common_slice],
                    v[common_slice],
                    heads,
                    kv_heads,
                    scale,
                    [total_q],
                    [common_slice.stop - common_slice.start],
                    sparse_mode=0,
                    lse=True,
                )
                o2, l2 = self._fia(
                    qb,
                    k[kv_idx],
                    v[kv_idx],
                    heads,
                    kv_heads,
                    scale,
                    cu_q,
                    cu_k,
                    sparse_mode=0,
                    lse=True,
                )
                res = _merge_lse(o1, l1, o2, l2, q.dtype)
            else:
                res, _ = self._fia(
                    qb,
                    k[kv_idx],
                    v[kv_idx],
                    heads,
                    kv_heads,
                    scale,
                    cu_q,
                    cu_k,
                    sparse_mode=0,
                )
            _scatter(out, res, q_sl, q_idx)
        return out

    def __call__(
        self,
        attn: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        last: bool = False,
    ) -> torch.Tensor:
        scale, heads, kv_heads = attn.scaling, attn.heads, attn.kv_heads
        if last and self._read is not None:
            plan = self._get_last_plan(attn.sliding)
            return self._run_last(plan, q, k, v, heads, kv_heads, scale)

        out = torch.empty_like(q)
        s = self.split
        own_k, own_v = k[self.kept :], v[self.kept :]
        mask = (
            _causal_mask(self.device)
            if (attn.sliding or not self.bidirectional)
            else None
        )

        if not attn.sliding:
            if s:
                out[:s], _ = self._fia(
                    q[:s],
                    own_k[:s],
                    own_v[:s],
                    heads,
                    kv_heads,
                    scale,
                    self.state_cu,
                    self.state_cu,
                    sparse_mode=0 if self.bidirectional else 3,
                    mask=None if self.bidirectional else mask,
                )
            for sk_slice, q_sl, q_idx, cu_q, total_q in self.full_groups:
                qb = _gather(q, q_sl, q_idx)
                kb = _gather(own_k, q_sl, q_idx)
                vb = _gather(own_v, q_sl, q_idx)
                if sk_slice.stop > sk_slice.start:
                    o1, l1 = self._fia(
                        qb,
                        k[sk_slice],
                        v[sk_slice],
                        heads,
                        kv_heads,
                        scale,
                        [total_q],
                        [sk_slice.stop - sk_slice.start],
                        sparse_mode=0,
                        lse=True,
                    )
                    o2, l2 = self._fia(
                        qb,
                        kb,
                        vb,
                        heads,
                        kv_heads,
                        scale,
                        cu_q,
                        cu_q,
                        sparse_mode=0 if self.bidirectional else 3,
                        mask=None if self.bidirectional else mask,
                        lse=True,
                    )
                    merged = _merge_lse(o1, l1, o2, l2, q.dtype)
                else:
                    merged, _ = self._fia(
                        qb,
                        kb,
                        vb,
                        heads,
                        kv_heads,
                        scale,
                        cu_q,
                        cu_q,
                        sparse_mode=0 if self.bidirectional else 3,
                        mask=None if self.bidirectional else mask,
                    )
                _scatter(out, merged, q_sl, q_idx)
            return out

        assert self.window is not None
        if s:
            out[:s], _ = self._fia(
                q[:s],
                own_k[:s],
                own_v[:s],
                heads,
                kv_heads,
                scale,
                self.state_cu,
                self.state_cu,
                sparse_mode=4,
                mask=mask,
                pre_tokens=self.window - 1,
                next_tokens=0,
            )
        for item in self.sliding_plans:
            kind = item[0]
            if kind == "short_no_state":
                _, q_sl, q_idx, cu_q = item
                qb = _gather(q, q_sl, q_idx)
                kb = _gather(own_k, q_sl, q_idx)
                vb = _gather(own_v, q_sl, q_idx)
                merged, _ = self._fia(
                    qb,
                    kb,
                    vb,
                    heads,
                    kv_heads,
                    scale,
                    cu_q,
                    cu_q,
                    sparse_mode=3,
                    mask=mask,
                )
                _scatter(out, merged, q_sl, q_idx)
            elif kind == "short_all_common":
                _, sk_slice, q_sl, q_idx, cu_q, total_q = item
                qb = _gather(q, q_sl, q_idx)
                kb = _gather(own_k, q_sl, q_idx)
                vb = _gather(own_v, q_sl, q_idx)
                o1, l1 = self._fia(
                    qb,
                    k[sk_slice],
                    v[sk_slice],
                    heads,
                    kv_heads,
                    scale,
                    [total_q],
                    [sk_slice.stop - sk_slice.start],
                    sparse_mode=0,
                    lse=True,
                )
                o2, l2 = self._fia(
                    qb,
                    kb,
                    vb,
                    heads,
                    kv_heads,
                    scale,
                    cu_q,
                    cu_q,
                    sparse_mode=3,
                    mask=mask,
                    lse=True,
                )
                _scatter(out, _merge_lse(o1, l1, o2, l2, q.dtype), q_sl, q_idx)
            elif kind == "short_split":
                _, common_slice, q_sl, q_idx, kv_idx, cu_q, cu_k, pre_tok, total_q = (
                    item
                )
                qb = _gather(q, q_sl, q_idx)
                o1, l1 = self._fia(
                    qb,
                    k[common_slice],
                    v[common_slice],
                    heads,
                    kv_heads,
                    scale,
                    [total_q],
                    [common_slice.stop - common_slice.start],
                    sparse_mode=0,
                    lse=True,
                )
                o2, l2 = self._fia(
                    qb,
                    k[kv_idx],
                    v[kv_idx],
                    heads,
                    kv_heads,
                    scale,
                    cu_q,
                    cu_k,
                    sparse_mode=4,
                    mask=mask,
                    pre_tokens=pre_tok,
                    next_tokens=0,
                    lse=True,
                )
                _scatter(out, _merge_lse(o1, l1, o2, l2, q.dtype), q_sl, q_idx)
            else:
                _, q_idx, kv_idx, cu_q, cu_k, pre_tok = item
                out[q_idx], _ = self._fia(
                    q[q_idx],
                    k[kv_idx],
                    v[kv_idx],
                    heads,
                    kv_heads,
                    scale,
                    cu_q,
                    cu_k,
                    sparse_mode=4,
                    mask=mask,
                    pre_tokens=pre_tok,
                    next_tokens=0,
                )
        return out


def branch_attention(
    branches: Branches, window: int | None, read: Sequence[int] | None = None
) -> NpuBranchAttention:
    """Build an ``NpuBranchAttention`` schedule for ``MuseGlimmerBackbone``."""
    return NpuBranchAttention(branches, window, read)


branch_attention.planner = NpuBranchAttention  # type: ignore[attr-defined]
branch_attention.fits = fits  # type: ignore[attr-defined]
branch_attention.supports_shape = supports_shape  # type: ignore[attr-defined]
