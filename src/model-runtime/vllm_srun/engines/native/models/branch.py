"""State-once branching: each request's state block encoded once, its question blocks branched from it.

A backbone with a state-once layout (``attention_mode`` ``prefix_bidir``,
``prefix_causal`` or ``causal``) gives no state token a view of a
question, so a state's hidden states are the same for every question of its
request. ``Branches`` packs a batch of such requests into one row: every state,
then every question block grouped by its state. Every layer then computes:

- Full attention. A state attends within itself, both ways for
  ``prefix_bidir`` and causally otherwise. A block attends to its state's keys
  followed by its own (``block_keys`` gathers them), both ways, or causally
  aligned at the end for ``causal``: one softmax over the keys the row state +
  block gives it. A variable-length kernel runs the states, and then the
  blocks, of the whole batch in one call each.
- Gated DeltaNet. A state runs from a zero state; a block runs from its state's
  final recurrent state (the snapshot), with its convolution window seeded by
  the state's last inputs (``gapped``).
- Projections, norms and MLPs once over the packed row.

Positions continue after the state (with media, after ``rope_index``'s last
state position), so each block's hidden states are those of the row state +
block under the same mask, computed alone; only the floating-point order
differs (the delta rule's chunks restart at the block, and GEMMs see other
shapes).
"""

from __future__ import annotations

import copy
import itertools
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from functools import cached_property, partial
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F

from ....accel import npu_attention
from ....accel.kernels import gated_delta_heads
from ..quantized import project
from .recurrence import Memory, Record
from .tree import varlen

if TYPE_CHECKING:
    from typing_extensions import TypeIs

    from ....accel.kernels import KernelSet
    from .qwen3_5 import GatedDeltaNet
    from .segments import LayerKeeper, StaticLayerKeeper
    from .static_segments import Past

CAUSAL = "causal"
PREFIX_BIDIR = "prefix_bidir"
PREFIX_CAUSAL = "prefix_causal"
LAYOUTS = (CAUSAL, PREFIX_BIDIR, PREFIX_CAUSAL)


def _flash(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    max_q: int,
    max_k: int,
    causal: bool,
    scale: float,
) -> torch.Tensor:
    """PyTorch's variable-length flash attention: ``[T, H, D]`` queries, keys with ``H / groups`` heads.

    Its causal mask is aligned at the end of each key segment, so a block's
    last query sees every key of its segment.
    """
    out: torch.Tensor = torch.ops.aten._flash_attention_forward(
        q, k, v, cu_q, cu_k, max_q, max_k, 0.0, causal, False, scale=scale
    )[0]
    return out


# The variable-length kernel, or None where segments run one at a time (``reference_attention``).
VARLEN: Callable[..., torch.Tensor] | None = (
    _flash if hasattr(torch.ops.aten, "_flash_attention_forward") else None
)


def _cumulative(lengths: Sequence[int]) -> list[int]:
    return [0, *itertools.accumulate(lengths)]


@dataclass
class Context:
    """A state an earlier forward encoded: its keys and values in every layer, ``[layers, tokens, kv heads, d]``.

    Blocks branch from it as from a state of their own forward, so the
    questions of one request may run over several forwards that read its
    state once. ``start`` is the position its blocks begin at, and ``reads``
    the final hidden states of the positions its batch asked for
    (``BranchBatch.state_reads``).
    """

    keys: torch.Tensor
    values: torch.Tensor
    start: int
    reads: torch.Tensor | None = None

    @property
    def tokens(self) -> int:
        return int(self.keys.shape[1])

    @property
    def nbytes(self) -> int:
        held = [self.keys, self.values, self.reads]
        return sum(t.numel() * t.element_size() for t in held if t is not None)


# A state run longer than this many rows convolves in chunks. The vendor conv1d
# picks a slow tiling for a run of ~32k rows: measured on Ascend 910_9362, one
# 8,192-channel run takes 0.49 ms at 16k rows, 6.33 ms at 32k and 1.86 ms at
# 64k, so a run that splits in two 16k chunks keeps the fast tiling. Longer runs
# stay whole: the vendor tiling is fast there (1.86 ms at 64k) and the chunk
# joins cost more than they save.
CONV_CHUNK_ROWS = 16384


def _convolve_run(
    conv: Callable[[torch.Tensor], torch.Tensor], run: torch.Tensor, window: int
) -> torch.Tensor:
    """``conv`` (causal, left padding ``window - 1``) over one ``[1, T, C]`` run, in chunks.

    A run up to two chunks splits once; the first chunk is the run's head (the
    convolution's own left padding gives it the zeros before row 0), and the
    second carries the ``window - 1`` rows in front of it, so its rows read the
    same inputs they read in a whole-run call; its own first ``window - 1``
    outputs only serve that lead and are dropped.
    """
    length = run.shape[1]
    # A ``channels_last`` convolution (fla-npu's NLC op) has no slow tiling on
    # long runs and keeps its output in the transposed view, so it skips the
    # split and its join altogether.
    if (
        length <= CONV_CHUNK_ROWS
        or length > 2 * CONV_CHUNK_ROWS
        or getattr(conv, "channels_last", False)
    ):
        return conv(run.transpose(1, 2)).transpose(1, 2)
    lead = window - 1
    # The chunks stay in the convolution's ``[1, C, T]`` layout and join along
    # their last dim: a transposed join copies strided, which costs more than
    # the convolution it splits.
    first = conv(run[:, :CONV_CHUNK_ROWS].transpose(1, 2))
    piece = run[:, CONV_CHUNK_ROWS - lead :].transpose(1, 2)
    second = conv(piece)[:, :, lead:]
    return torch.cat([first, second], dim=2).transpose(1, 2)


class Branches:
    """A batch of state-once requests packed in one row: every state, then every block grouped by its state.

    ``states`` and ``blocks`` hold token counts and ``owners`` each block's
    state, in state order (state 0's blocks first), and every state owns a
    block. ``contexts`` holds the token counts of states an earlier forward
    encoded (``Context``): they are numbered before ``states``, take no rows,
    and their keys come before the rows' own. The host lists describe the
    layout; the device tensors that index it are built once per batch, so no
    layer reads the device back.
    """

    is_branches = True
    past: Past | None = None

    def __init__(
        self,
        states: Sequence[int],
        blocks: Sequence[int],
        owners: Sequence[int],
        layout: str,
        device: torch.device,
        contexts: Sequence[int] = (),
    ):
        if layout not in LAYOUTS:
            raise ValueError(f"no state-once layout {layout!r}")
        sizes = [*contexts, *states]
        if not sizes or not blocks or min(sizes) < 1 or min(blocks) < 1:
            raise ValueError("branches need states and blocks of at least one token")
        if len(owners) != len(blocks) or list(owners) != sorted(owners):
            raise ValueError("every block needs its state, blocks in state order")
        if set(owners) != set(range(len(sizes))):
            raise ValueError("every state needs at least one block")
        self.contexts = list(contexts)
        self.kept = sum(self.contexts)
        self.states = list(states)
        self.blocks = list(blocks)
        self.owners = list(owners)
        self.layout = layout
        self.state_bidirectional = layout == PREFIX_BIDIR
        self.block_bidirectional = layout != CAUSAL
        self.state_tokens = sum(self.states)
        self.attention_split = self.state_tokens
        self.continues = True
        self.total = self.state_tokens + sum(self.blocks)
        self.max_state = max(self.states, default=0)
        self.max_block = max(self.blocks)
        # Host boundaries: of the states, of the blocks (from the first block) and of
        # each block's keys (its state's, then its own; ``block_keys``).
        self.cu_states_host = _cumulative(self.states)
        self.cu_blocks_host = _cumulative(self.blocks)
        self._cu_sizes = _cumulative(sizes)
        keys = [sizes[o] + n for o, n in zip(self.owners, self.blocks, strict=True)]
        self.cu_keys_host = _cumulative(keys)
        self.max_keys = max(keys)
        self.device = device
        # int32 boundaries for attention, int64 (and host copies) for the gated-delta kernel.
        self.cu_states = torch.tensor(self.cu_states_host, dtype=torch.int32).to(device)
        self.cu_blocks = torch.tensor(self.cu_blocks_host, dtype=torch.int32).to(device)
        self.cu_keys = torch.tensor(self.cu_keys_host, dtype=torch.int32).to(device)
        self.rule_states = (
            self.cu_states.long(),
            torch.tensor(self.cu_states_host, dtype=torch.long),
        )
        self.rule_blocks = (
            self.cu_blocks.long(),
            torch.tensor(self.cu_blocks_host, dtype=torch.long),
        )
        self.owner = torch.tensor(self.owners, dtype=torch.long).to(device)
        self.last = torch.tensor(
            [self.state_tokens + end - 1 for end in self.cu_blocks_host[1:]],
            dtype=torch.long,
        ).to(device)
        self._gaps: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._block_gap_index: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._question_index: dict[int, tuple[torch.Tensor, ...]] = {}
        self.memory: Memory | None = None
        # Where a layer puts what its states leave later segments, and a question pass what its own rows leave (``segments.py``).
        self.keeper: LayerKeeper | None = None
        self.record: Record | None = None
        # What a question pass runs under: the routes of branch adapters without the states' rows.
        self.question_pass: Callable[[], AbstractContextManager[Any]] = nullcontext

    def remembering(self, memory: Memory) -> Branches:
        """This layout for a layer that keeps in ``memory`` what its states leave their questions."""
        view = copy.copy(self)
        view.memory = memory
        return view

    def keeping(self, keeper: LayerKeeper) -> Branches:
        """This layout for a layer that also leaves its states' memory to ``keeper``."""
        view = copy.copy(self)
        view.keeper = keeper
        return view

    def _question_indices(self, window: int) -> tuple[torch.Tensor, ...]:
        """The blocks' lead rows (indices into ``[zero row, packed rows]``), and the gapped layout of a question
        pass: its source rows (indices into ``[lead rows, block rows]``) and where the block rows sit in it.
        """
        cached = self._question_index.get(window)
        if cached is None:
            lead = window - 1
            leads: list[int] = []
            source: list[int] = []
            real: list[int] = []
            base = lead * len(self.blocks)
            for index, (owner, start, length) in enumerate(
                zip(self.owners, self.cu_blocks_host[:-1], self.blocks, strict=True)
            ):
                first, end = self.cu_states_host[owner], self.cu_states_host[owner + 1]
                leads += [t + 1 if t >= first else 0 for t in range(end - lead, end)]
                source += range(lead * index, lead * (index + 1))
                real += range(len(source), len(source) + length)
                source += range(base + start, base + start + length)
            cached = tuple(
                torch.tensor(values, dtype=torch.long).to(self.device)
                for values in (leads, source, real)
            )
            self._question_index[window] = cached
        return cached

    def block_leads(self, x: torch.Tensor, window: int) -> torch.Tensor:
        """The ``window - 1`` rows of packed ``[1, T, C]`` in front of every block: its state's last ones."""
        return _lead_rows(x[:, : self.state_tokens], self._question_indices(window)[0])

    def questions_gapped(
        self, leads: torch.Tensor, x: torch.Tensor, window: int
    ) -> torch.Tensor:
        """The block rows ``[1, Tq, C]`` with each block's ``leads`` in front of it."""
        return torch.cat([leads, x], dim=1)[:, self._question_indices(window)[1]]

    def questions_ungapped(self, x: torch.Tensor, window: int) -> torch.Tensor:
        return x[:, self._question_indices(window)[2]]

    def state_keys(self, owner: int) -> range:
        """The keys of a state: kept ones first, then the rows' (``owner`` as ``owners`` numbers it)."""
        return range(self._cu_sizes[owner], self._cu_sizes[owner + 1])

    @cached_property
    def block_keys(self) -> torch.Tensor:
        """Every block's keys, its state's then its own, for a kernel that reads one run of keys per segment."""
        first = self.kept + self.state_tokens
        runs = []
        for owner, start, length in zip(
            self.owners, self.cu_blocks_host[:-1], self.blocks, strict=True
        ):
            state = self.state_keys(owner)
            runs.append(np.arange(state.start, state.stop))
            runs.append(np.arange(first + start, first + start + length))
        return torch.from_numpy(np.concatenate(runs)).to(self.device)

    def _gap_index(self, window: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Indices into ``[zero row, packed rows]`` laying out every segment after ``window - 1`` lead rows.

        A state's lead rows are zeros (the history a row's first token sees);
        a block's are its state's last ``window - 1`` rows, zeros where the
        state is shorter. Returns the gapped layout's source rows and where
        the packed rows sit in it.
        """
        cached = self._gaps.get(window)
        if cached is not None:
            return cached
        lead = window - 1
        source: list[int] = []
        real: list[int] = []
        for start, length in zip(self.cu_states_host, self.states, strict=False):
            source += [0] * lead
            real += range(len(source), len(source) + length)
            source += range(start + 1, start + length + 1)
        for owner, start, length in zip(
            self.owners, self.cu_blocks_host, self.blocks, strict=False
        ):
            first, end = self.cu_states_host[owner], self.cu_states_host[owner + 1]
            source += [t + 1 if t >= first else 0 for t in range(end - lead, end)]
            real += range(len(source), len(source) + length)
            begin = self.state_tokens + start
            source += range(begin + 1, begin + length + 1)
        cached = (
            torch.tensor(source, dtype=torch.long).to(self.device),
            torch.tensor(real, dtype=torch.long).to(self.device),
        )
        self._gaps[window] = cached
        return cached

    def gapped(self, x: torch.Tensor, window: int) -> torch.Tensor:
        """``[1, T, C]`` -> ``[1, T + segments * (window - 1), C]`` with each segment's lead rows in front."""
        source, _ = self._gap_index(window)
        padded = torch.cat([x.new_zeros((1, 1, *x.shape[2:])), x], dim=1)
        return padded[:, source]

    def ungapped(self, x: torch.Tensor, window: int) -> torch.Tensor:
        """The packed rows of a gapped ``[1, T', ...]``: ``[1, T, ...]``."""
        _, real = self._gap_index(window)
        return x[:, real]

    def convolved(
        self, x: torch.Tensor, window: int, conv: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        """``conv`` over the packed rows, gathering only the blocks' lead rows.

        A state's rows are one contiguous run whose history starts at zero, which
        is what the convolution's own left padding gives it, so its rows go in as
        they are. Only a block needs its state's last rows in front of its own,
        and a block's rows are the question's tokens, so the gathered copy is
        sized by the blocks instead of by every row (``gapped`` gathers them all).
        """
        lead = window - 1
        gaps = self._block_gaps(window) if min(self.states) >= lead else None
        if gaps is None:
            return self.ungapped(
                conv(self.gapped(x, window).transpose(1, 2)).transpose(1, 2), window
            )
        source, real = gaps
        parts: list[torch.Tensor] = []
        for index in range(len(self.states)):
            begin = self.cu_states_host[index]
            end = self.cu_states_host[index + 1]
            parts.append(_convolve_run(conv, x[:, begin:end], window))
        parts.append(conv(x[:, source].transpose(1, 2)).transpose(1, 2)[:, real])
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)

    def _block_gaps(self, window: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The blocks' gapped rows as indices into the packed rows themselves."""
        cached = self._block_gap_index.get(window)
        if cached is not None:
            return cached
        lead = window - 1
        source: list[int] = []
        real: list[int] = []
        for owner, start, length in zip(
            self.owners, self.cu_blocks_host[:-1], self.blocks, strict=False
        ):
            end = self.cu_states_host[owner + 1]
            source += range(end - lead, end)
            real += range(len(source), len(source) + length)
            source += range(
                self.state_tokens + start, self.state_tokens + start + length
            )
        cached = (
            torch.tensor(source, dtype=torch.long).to(self.device),
            torch.tensor(real, dtype=torch.long).to(self.device),
        )
        self._block_gap_index[window] = cached
        return cached


def _lead_rows(states: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """``states`` ``[1, Ts, C]`` at ``index``, where 0 is a zero row and row t is t + 1."""
    zero = states.new_zeros((1, 1, *states.shape[2:]))
    return torch.cat([zero, states], dim=1)[:, index]


# FLA's chunk length: a region's chunk index has at most rows / CHUNK + segments entries.
CHUNK = 64


# A region of a static layout for a segmented convolution: its first row, its
# segments' offsets and FLA chunk index, and each segment's lead source rows.
Region = tuple[int, torch.Tensor, torch.Tensor, torch.Tensor | None]


def bucket_rows(tokens: int) -> int:
    """The rows of a region that holds ``tokens``: rounded up to 1 / 64 of their power of two, 64 at least."""
    step = max(CHUNK, (1 << max(0, (tokens - 1).bit_length())) // 64)
    return max(step, -(-tokens // step) * step)


def bucket_segments(segments: int) -> int:
    """A region's segment count: its own, a trash segment and a filler at least, as a power of two."""
    return 1 << (segments + 1).bit_length()


def bucket_chunks(count: int) -> int:
    """A region's chunk-index entries for ``count`` chunks: a multiple of 4 (the rest run a zero-length filler)."""
    return max(4, -(-count // 4) * 4)


def bucket_span(length: int) -> int:
    """A bound on a layout's segment lengths (what varlen attention sizes its grid by): a power of two, 64 at least."""
    return max(CHUNK, 1 << max(0, (length - 1).bit_length()))


@dataclass(frozen=True)
class BranchShape:
    """What one captured graph runs: a branched forward padded to its bucket (``StaticBranches``).

    The first region holds every state, then a trash segment up to
    ``state_rows`` rows, then zero-length fillers up to ``state_segments``; the
    blocks region likewise, each block continuing its state's recurrence.
    ``joined`` (every state with one block) lays each state and its block out
    as one row instead: one recurrence per row and no blocks region.
    Attention runs the states alone, then every block over gathered keys,
    ``queries`` segments of ``keys`` keys; ``joined`` and ``merged`` (states
    and blocks under one mask) run every state and block in that one call.
    ``spans`` bound the segment lengths of those calls. ``gaps`` keeps the gap
    layout a convolution without segments reads.
    Every index the forward reads has a size fixed by the shape, so a batch of
    the shape only rewrites their values.
    """

    state_rows: int
    block_rows: int
    state_segments: int
    block_segments: int
    queries: int
    keys: int
    spans: tuple[int, int, int]
    chunks: tuple[int, int]
    window: int
    joined: bool = False
    gaps: bool = True
    merged: bool = False
    # Whether later passes run the block rows alone (``recurrence.QUESTIONS``), which needs their gap layout.
    questions: bool = False
    # Whether the forward is given its embeddings, a state with images among them, and positions on three axes.
    embedded: bool = False

    @property
    def rows(self) -> int:
        return self.state_rows + self.block_rows

    @property
    def readouts(self) -> int:
        return self.state_segments if self.joined else self.block_segments

    @property
    def gapped_rows(self) -> int:
        return self.rows + (self.state_segments + self.block_segments) * (
            self.window - 1
        )

    def int32_sizes(self) -> dict[str, int]:
        return {
            "cu_states": self.state_segments + 1,
            "cu_blocks": self.queries + 1,
            "cu_keys": self.queries + 1,
        }

    def int64_sizes(self) -> dict[str, int]:
        states, blocks = 2 * self.chunks[0], 2 * self.chunks[1]
        both = self.state_segments + self.block_segments if self.block_rows else 0
        return {
            "ids": self.rows,
            "positions": (3 if self.embedded else 1) * self.rows,
            "rule_states": self.state_segments + 1,
            "rule_blocks": self.block_segments + 1,
            "chunks_states": states,
            "chunks_blocks": blocks,
            "rule_all": both + 1 if both else 0,
            "chunks_all": states + blocks if both else 0,
            "block_keys": self.keys,
            "owner": self.block_segments,
            "last": self.readouts,
            "leads": both * (self.window - 1),
            "gap_source": self.gapped_rows if self.gaps else 0,
            "gap_real": self.rows if self.gaps else 0,
            "question_source": (
                self.block_rows + self.block_segments * (self.window - 1)
                if self.questions
                else 0
            ),
            "question_real": self.block_rows if self.questions else 0,
        }


def chunk_index(lengths: Sequence[int], entries: int = 0, filler: int = 0) -> list[int]:
    """FLA's chunk index of segments of ``lengths`` (each chunk's segment and its index in it, flattened),
    padded with chunks of the zero-length segment ``filler`` up to ``entries`` chunks.
    """
    index: list[int] = []
    for segment, length in enumerate(lengths):
        for chunk in range(-(-length // CHUNK)):
            index += (segment, chunk)
    return index + [filler, 0] * (entries - len(index) // 2)


def _padded(lengths: list[int], rows: int, segments: int) -> list[int]:
    """A region's segment lengths: ``lengths``, a trash segment up to ``rows``, fillers up to ``segments``."""
    return [*lengths, rows - sum(lengths)] + [0] * (segments - len(lengths) - 1)


def static_layout(
    states: Sequence[Sequence[int]],
    blocks: Sequence[Sequence[int]],
    owners: Sequence[int],
    window: int,
    *,
    joined: bool = False,
    gaps: bool = True,
    exact: bool = False,
    merged: bool = False,
    questions: bool = False,
    places: Sequence[tuple[npt.NDArray[np.int64], int]] | None = None,
) -> tuple[BranchShape, dict[str, Any]]:
    """The bucketed layout of a branched batch of token ``states`` and ``blocks``: its shape and every
    index's values (host lists; the token ids, positions and keys as int64 arrays). ``exact`` (an eager
    forward, no graph to share) pads nothing: empty trash segments and one filler.

    A trash segment runs alone (its queries see only its keys; its recurrence
    starts from zero) and nothing reads it, and the zero-length fillers run
    nothing; each real state and block computes what ``Branches`` computes.
    ``joined`` needs every state to own exactly one block; ``merged`` (states
    and blocks attend under one mask) puts the states' segments, each over its
    own keys, ahead of the blocks' in their attention call. ``questions`` adds
    the block rows' own gap layout, for passes that hold no state rows; such
    a layout is neither joined nor merged. ``last`` lists the blocks' last
    rows in the order of ``blocks``. ``places`` holds each state's positions
    ``[3, tokens]`` and where its blocks start, for a forward that is given
    its embeddings (``BranchShape.embedded``); else both count its tokens.
    """
    if questions and (joined or merged):
        raise ValueError("a layout with question passes keeps states and blocks apart")
    n_states, n_blocks = len(states), len(blocks)
    state_lengths, block_lengths = [len(t) for t in states], [len(t) for t in blocks]
    rows_of = (lambda tokens: tokens) if exact else bucket_rows
    segments_of = (lambda count: count + 2) if exact else bucket_segments
    span_of = (lambda length: max(1, length)) if exact else bucket_span
    chunks_of = (lambda count: count) if exact else bucket_chunks
    if joined:
        if list(owners) != list(range(n_states)):
            raise ValueError(
                "a joined layout needs one block per state, in state order"
            )
        first = [s + b for s, b in zip(state_lengths, block_lengths, strict=True)]
        second: list[int] = []
        state_rows, block_rows = rows_of(sum(first)), 0
        segments = (segments_of(n_states), 0)
    else:
        first, second = state_lengths, block_lengths
        state_rows, block_rows = rows_of(sum(first)), rows_of(sum(second))
        segments = (segments_of(n_states), segments_of(n_blocks))
    first_padded = _padded(first, state_rows, segments[0])
    second_padded = _padded(second, block_rows, segments[1]) if block_rows else []
    chunk_counts = [
        sum(-(-length // CHUNK) for length in padded)
        for padded in (first_padded, second_padded)
    ]
    cu_first, cu_second = _cumulative(first_padded), _cumulative(second_padded)
    # The token ids, positions and attention keys (row indices), the large indices, as arrays.
    ids = np.zeros(state_rows + block_rows, dtype=np.int64)
    positions = np.zeros(
        (1 if places is None else 3, state_rows + block_rows), dtype=np.int64
    )
    placed = places or [(np.arange(length)[None], length) for length in state_lengths]
    keys: list[npt.NDArray[np.int64]] = []
    key_lengths: list[int] = []
    query_lengths: list[int] = []
    last: list[int] = []
    if joined:
        for start, state, block, (place, after) in zip(
            cu_first, states, blocks, placed, strict=False
        ):
            middle, end = start + len(state), start + len(state) + len(block)
            ids[start:middle], ids[middle:end] = state, block
            positions[:, start:middle] = place
            positions[:, middle:end] = np.arange(after, after + len(block))
            keys += [np.arange(start, middle), np.arange(start, end)]
            key_lengths += (len(state), end - start)
            query_lengths += (len(state), len(block))
            last.append(end - 1)
        trash = (cu_first[n_states], state_rows)
        queries = segments_of(2 * n_states)
    else:
        for start, state, (place, _) in zip(cu_first, states, placed, strict=False):
            ids[start : start + len(state)] = state
            positions[:, start : start + len(state)] = place
        if merged:
            keys.append(np.arange(state_rows))
            key_lengths += first_padded
            query_lengths += first_padded
        for owner, start, block in zip(owners, cu_second, blocks, strict=False):
            begin = state_rows + start
            ids[begin : begin + len(block)] = block
            length, after = state_lengths[owner], placed[owner][1]
            positions[:, begin : begin + len(block)] = np.arange(
                after, after + len(block)
            )
            keys += [
                np.arange(cu_first[owner], cu_first[owner + 1]),
                np.arange(begin, begin + len(block)),
            ]
            key_lengths.append(length + len(block))
            query_lengths.append(len(block))
            last.append(begin + len(block) - 1)
        trash = (state_rows + cu_second[n_blocks], state_rows + block_rows)
        queries = segments[0] + segments[1] if merged else segments[1]
    keys.append(np.arange(*trash))
    key_lengths.append(trash[1] - trash[0])
    query_lengths.append(trash[1] - trash[0])
    key_lengths += [0] * (queries - len(key_lengths))
    query_lengths += [0] * (queries - len(query_lengths))
    key_rows = sum(len(part) for part in keys)
    shape = BranchShape(
        state_rows,
        block_rows,
        *segments,
        queries,
        rows_of(key_rows),
        (
            0 if joined or merged else span_of(max(first_padded)),
            span_of(max(query_lengths)),
            span_of(max(key_lengths)),
        ),
        (chunks_of(chunk_counts[0]), chunks_of(chunk_counts[1]) if block_rows else 0),
        window,
        joined,
        gaps,
        merged and not joined,
        questions,
        places is not None,
    )
    keys.append(np.zeros(shape.keys - key_rows, dtype=np.int64))
    lead = window - 1
    leads: list[list[int]] = [[-1] * lead] * segments[0] if block_rows else []
    for index in range(segments[1]):
        if index < n_blocks:
            begin, end = cu_first[owners[index]], cu_first[owners[index] + 1]
            leads.append([t if t >= begin else -1 for t in range(end - lead, end)])
        else:
            leads.append([-1] * lead)
    source: list[int] = []
    real: list[int] = []
    if gaps:
        # The gap layout: every segment after its lead rows, indices into [zero row, packed rows].
        for start, length in zip(cu_first, first_padded, strict=False):
            source += [0] * lead
            real += range(len(source), len(source) + length)
            source += range(start + 1, start + length + 1)
        for start, length, row_leads in zip(
            cu_second, second_padded, leads[segments[0] :], strict=False
        ):
            source += [t + 1 for t in row_leads]
            real += range(len(source), len(source) + length)
            source += range(state_rows + start + 1, state_rows + start + length + 1)
    question_source: list[int] = []
    question_real: list[int] = []
    if questions:
        # The block rows after their lead rows: indices into [every segment's lead rows, block rows].
        base = lead * segments[1]
        for index, (start, length) in enumerate(
            zip(cu_second, second_padded, strict=False)
        ):
            question_source += range(lead * index, lead * (index + 1))
            question_real += range(len(question_source), len(question_source) + length)
            question_source += range(base + start, base + start + length)
    trash_state = n_states  # the trash state's final state starts the blocks region's trash and fillers
    chunks_states = chunk_index(first_padded, shape.chunks[0], n_states + 1)
    chunks_blocks = chunk_index(second_padded, shape.chunks[1], n_blocks + 1)
    values = {
        "cu_states": cu_first,
        "cu_blocks": _cumulative(query_lengths),
        "cu_keys": _cumulative(key_lengths),
        "ids": ids,
        "positions": positions.reshape(-1),
        "rule_states": cu_first,
        "rule_blocks": cu_second,
        "chunks_states": chunks_states,
        "chunks_blocks": chunks_blocks,
        # Both regions as one sequence of segments, the blocks' numbered after the states'.
        "rule_all": (
            cu_first + [state_rows + end for end in cu_second[1:]] if block_rows else []
        ),
        "chunks_all": (
            chunks_states
            + [
                v + segments[0] if i % 2 == 0 else v
                for i, v in enumerate(chunks_blocks)
            ]
            if block_rows
            else []
        ),
        "block_keys": np.concatenate(keys),
        "owner": (
            [*owners, *[trash_state] * (segments[1] - n_blocks)] if block_rows else []
        ),
        "last": last + [0] * (shape.readouts - len(last)),
        "leads": [t for row in leads for t in row],
        "gap_source": source,
        "gap_real": real,
        "question_source": question_source,
        "question_real": question_real,
    }
    return shape, values


def pack_layout(
    shape: BranchShape, values: dict[str, Any]
) -> tuple[torch.Tensor, torch.Tensor]:
    """The layout's indices as one int32 and one int64 host tensor, in ``BranchShape``'s order."""
    flat32 = np.concatenate(
        [np.asarray(values[name], dtype=np.int32) for name in shape.int32_sizes()]
    )
    flat64 = np.concatenate(
        [np.asarray(values[name], dtype=np.int64) for name in shape.int64_sizes()]
    )
    return torch.from_numpy(flat32), torch.from_numpy(flat64)


class StaticBranches:
    """A ``Branches`` layout of a ``BranchShape``: views of two flat index tensors, sizes fixed by the shape.

    The graph of a shape reads these views, so a batch of the shape runs by
    rewriting the tensors' values. ``host`` (the layout's host lists) serves
    the per-segment reference path; graphs run without it.
    """

    is_branches = True
    # Whether a last layer may compute only the rows that are read (``reading``).
    trims_last = True
    # What the first region continues from in a layer pass (``static_segments.py``); None: from nothing.
    past: Past | None = None

    def __init__(
        self,
        shape: BranchShape,
        layout: str,
        ints32: torch.Tensor,
        ints64: torch.Tensor,
        host: dict[str, list[int]] | None = None,
    ):
        if layout not in LAYOUTS:
            raise ValueError(f"no state-once layout {layout!r}")
        self.shape = shape
        self.layout = layout
        self.state_bidirectional = layout == PREFIX_BIDIR
        self.block_bidirectional = layout != CAUSAL
        one_call = shape.joined or shape.merged
        if one_call and self.state_bidirectional != self.block_bidirectional:
            raise ValueError(
                "a joined or merged layout runs states and blocks under one mask"
            )
        self.state_tokens = shape.state_rows
        self.attention_split = 0 if one_call else shape.state_rows
        self.continues = shape.block_rows > 0
        self.total = shape.rows
        self.max_state, self.max_block, self.max_keys = shape.spans
        views: dict[str, torch.Tensor] = {}
        for flat, sizes in (
            (ints32, shape.int32_sizes()),
            (ints64, shape.int64_sizes()),
        ):
            offset = 0
            for name, size in sizes.items():
                views[name] = flat[offset : offset + size]
                offset += size
        self.views = views
        self.cu_states, self.cu_blocks, self.cu_keys = (
            views["cu_states"],
            views["cu_blocks"],
            views["cu_keys"],
        )
        self.ids, positions = views["ids"], views["positions"]
        # On three axes where a state shows images; a text's three are equal.
        self.positions = positions.view(3, -1) if shape.embedded else positions
        self.rule_states = (views["rule_states"], views["chunks_states"].view(-1, 2))
        self.rule_blocks = (views["rule_blocks"], views["chunks_blocks"].view(-1, 2))
        self.rule_all = (views["rule_all"], views["chunks_all"].view(-1, 2))
        self.block_keys, self.owner, self.last = (
            views["block_keys"],
            views["owner"],
            views["last"],
        )
        self.gap_source, self.gap_real = views["gap_source"], views["gap_real"]
        self.leads = views["leads"].view(-1, shape.window - 1)
        self.question_source = views["question_source"]
        self.question_real = views["question_real"]
        self.host = host
        self.readout: torch.Tensor | None = None
        self.memory: Memory | None = None
        self.keeper: StaticLayerKeeper | None = None
        self.record: Record | None = None
        self.question_pass: Callable[[], AbstractContextManager[Any]] = nullcontext
        self.cu_states_host = host["cu_states"] if host else None
        self.cu_blocks_host = host["cu_blocks"] if host else None
        self.cu_keys_host = host["cu_keys"] if host else None
        self.owners = host["owner"] if host else None

    def behind(self, source: tuple[int, int]) -> StaticBranches:
        """This layout for the layer pass ``source`` (``static_segments.py``): its states start from nothing."""
        return self

    def reading(self, rows: torch.Tensor) -> StaticBranches:
        """This layout for a last layer whose output only ``rows`` are read: its residual stream, output
        projections and MLP run on those rows (``[1, len(rows), hidden]``)."""
        view = copy.copy(self)
        view.readout = rows
        return view

    def remembering(self, memory: Memory) -> StaticBranches:
        """``Branches.remembering``."""
        if not self.shape.questions:
            raise ValueError("the layout has no question passes")
        view = copy.copy(self)
        view.memory = memory
        return view

    def keeping(self, keeper: StaticLayerKeeper) -> StaticBranches:
        """``Branches.keeping``."""
        view = copy.copy(self)
        view.keeper = keeper
        return view

    def block_leads(self, x: torch.Tensor, window: int) -> torch.Tensor:
        """``Branches.block_leads`` for every block segment (zeros for the trash and the fillers)."""
        if window != self.shape.window:
            raise ValueError("the layout's leads serve another convolution window")
        index = self.leads[self.shape.state_segments :].reshape(-1) + 1
        return _lead_rows(x[:, : self.state_tokens], index)

    def questions_gapped(
        self, leads: torch.Tensor, x: torch.Tensor, window: int
    ) -> torch.Tensor:
        return torch.cat([leads, x], dim=1)[:, self.question_source]

    def questions_ungapped(self, x: torch.Tensor, window: int) -> torch.Tensor:
        return x[:, self.question_real]

    def gapped(self, x: torch.Tensor, window: int) -> torch.Tensor:
        """``Branches.gapped`` over the shape's segments (fillers and trash included)."""
        if window != self.shape.window or not self.shape.gaps:
            raise ValueError("the layout has no gaps for this convolution window")
        padded = torch.cat([x.new_zeros((1, 1, *x.shape[2:])), x], dim=1)
        return padded[:, self.gap_source]

    def ungapped(self, x: torch.Tensor, window: int) -> torch.Tensor:
        return x[:, self.gap_real]

    def convolved(
        self, x: torch.Tensor, window: int, conv: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        """``conv`` over the segments: a graph shape reads the layout its capture fixed."""
        return self.ungapped(
            conv(self.gapped(x, window).transpose(1, 2)).transpose(1, 2), window
        )

    def regions(self, window: int) -> tuple[Region, ...]:
        """The convolution's segments without the gap layout: from row 0, every segment's offsets and chunk
        index, and the rows a block's first taps read in its state (-1: zeros; none without blocks).
        """
        if window != self.shape.window:
            raise ValueError("the layout's leads serve another convolution window")
        if not self.continues:
            return ((0, *self.rule_states, None),)
        return ((0, *self.rule_all, self.leads),)


def is_static(branches: object) -> TypeIs[StaticBranches]:
    return isinstance(branches, StaticBranches)


def delta_kernel(
    kernels: KernelSet, branches: Branches | StaticBranches
) -> Callable[..., Any]:
    """The gated-delta kernel a layout runs: a static one takes FLA's chunk-indexed entry point where present."""
    if is_static(branches) and kernels.has("chunk_gated_delta_rule_static"):
        return kernels("chunk_gated_delta_rule_static")
    return kernels("chunk_gated_delta_rule")


def is_branches(mask: object) -> TypeIs[Branches | StaticBranches]:
    """Whether a layer's mask is a ``Branches`` layout, which runs the branched forward."""
    return bool(getattr(mask, "is_branches", False))


def _segments(bounds: Sequence[int]) -> list[tuple[int, int]]:
    return list(itertools.pairwise(bounds))


def reference_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_q: Sequence[int],
    cu_k: Sequence[int],
    *,
    causal: bool,
    scale: float,
    groups: int,
) -> torch.Tensor:
    """Each segment alone in FP32; ``[Tq, H, D]`` outputs in the query dtype.

    Segment ``i`` of the queries attends to segment ``i`` of the keys
    (``[Tk, H / groups, D]``); a ``causal`` mask is aligned at the end of the
    key segment, as the kernel's is.
    """
    outputs = []
    for (qs, qe), (ks, ke) in zip(_segments(cu_q), _segments(cu_k), strict=True):
        q = query[qs:qe].transpose(0, 1).float()
        k = key[ks:ke].transpose(0, 1).float()
        v = value[ks:ke].transpose(0, 1).float()
        if groups > 1:
            k = k.repeat_interleave(groups, dim=0)
            v = v.repeat_interleave(groups, dim=0)
        scores = (q @ k.transpose(-1, -2)) * scale
        if causal:
            keep = torch.ones(
                qe - qs, ke - ks, dtype=torch.bool, device=scores.device
            ).tril((ke - ks) - (qe - qs))
            scores = scores.masked_fill(~keep, -float("inf"))
        outputs.append((scores.softmax(-1) @ v).transpose(0, 1))
    return torch.cat(outputs).to(query.dtype)


def _sdpa_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_q: Sequence[int],
    cu_k: Sequence[int],
    *,
    causal: bool,
    scale: float,
    groups: int,
    allow_approximate: bool = False,
) -> torch.Tensor:
    """Each segment alone through the NPU's device attention; ``[Tq, H, D]`` outputs.

    On the NPU the segment runs ``torch_npu.npu_fused_infer_attention_score`` in
    its packed ``[T, H, D]`` (TND) layout when the op is available -- the vendor
    kernel vLLM-Ascend's prefill runs, 1.5-1.6x the SDPA path at 16k-64k and
    without the transposes around the call -- else
    ``F.scaled_dot_product_attention``. Same contract as ``reference_attention``:
    segment ``i`` of the queries attends to segment ``i`` of the keys
    (``[Tk, H / groups, D]``), a ``causal`` mask is aligned at the end of the key
    segment, and the output keeps the query dtype.
    """
    outputs = []
    for (qs, qe), (ks, ke) in zip(_segments(cu_q), _segments(cu_k), strict=True):
        fused = (
            npu_attention.attention(
                query[qs:qe], key[ks:ke], value[ks:ke], causal=causal, scale=scale
            )
            if allow_approximate
            else None
        )
        if fused is not None:
            outputs.append(fused)
            continue
        q = query[qs:qe].transpose(0, 1)[None]
        k = key[ks:ke].transpose(0, 1)[None]
        v = value[ks:ke].transpose(0, 1)[None]
        length_q, length_k = qe - qs, ke - ks
        gqa = groups > 1 and k.shape[1] != q.shape[1]
        if length_q == length_k or not causal:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, scale=scale, is_causal=causal, enable_gqa=gqa
            )
        else:
            rows = torch.arange(length_q, device=q.device)[:, None]
            cols = torch.arange(length_k, device=q.device)[None, :]
            mask = cols <= (length_k - length_q) + rows
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, scale=scale, is_causal=False, enable_gqa=gqa
            )
        outputs.append(out[0].transpose(0, 1))
    return torch.cat(outputs).to(query.dtype)


def _attend(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_q: tuple[torch.Tensor, Sequence[int] | None, int],
    cu_k: tuple[torch.Tensor, Sequence[int] | None, int],
    *,
    causal: bool,
    scale: float,
    groups: int,
    allow_approximate: bool = False,
) -> torch.Tensor:
    """Variable-length attention: one kernel call on a GPU, ``_sdpa_attention`` on the NPU,
    else ``reference_attention``.

    ``cu_q`` / ``cu_k`` are (device boundaries, host boundaries, longest segment).
    """
    if (
        VARLEN is not None
        and query.is_cuda
        and query.dtype in (torch.bfloat16, torch.float16)
    ):
        return VARLEN(
            query, key, value, cu_q[0], cu_k[0], cu_q[2], cu_k[2], causal, scale
        )
    if cu_q[1] is None or cu_k[1] is None:
        raise ValueError("per-segment attention needs the layout's host boundaries")
    if query.device.type == "npu" and query.dtype in (
        torch.bfloat16,
        torch.float16,
    ):
        return _sdpa_attention(
            query,
            key,
            value,
            cu_q[1],
            cu_k[1],
            causal=causal,
            scale=scale,
            groups=groups,
            allow_approximate=allow_approximate,
        )
    return reference_attention(
        query, key, value, cu_q[1], cu_k[1], causal=causal, scale=scale, groups=groups
    )


def branch_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    branches: Branches | StaticBranches,
    *,
    groups: int,
    scaling: float,
    allow_approximate: bool = False,
) -> torch.Tensor:
    """Attention over packed branches (``[1, H, T, D]`` inputs); returns ``[1, T, H, D]`` like ``common.attention``.

    Each block reads its state's keys and values followed by its own
    (``Branches.block_keys``), so every query takes one softmax over exactly
    the keys its row would give it.
    """
    dtype = query.dtype
    if query.is_cuda and torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
    q, k, v = (x[0].transpose(0, 1).to(dtype).contiguous() for x in (query, key, value))
    b = branches
    split = b.attention_split
    if b.memory is not None:
        b.memory.keys, b.memory.values = k[: b.state_tokens], v[: b.state_tokens]
    if b.keeper is not None:
        b.keeper.attention(k, v)
    past = b.past
    if past is not None and past.keys is not None and past.values is not None:
        # ``block_keys`` counts the kept states' rows first; every row attends in the one call below.
        k, v = torch.cat([past.keys, k]), torch.cat([past.values, v])
    outputs = []
    if split:
        states = (b.cu_states, b.cu_states_host, b.max_state)
        outputs.append(_attend(
            q[:split], k[:split], v[:split], states, states,
            causal=not b.state_bidirectional, scale=scaling, groups=groups,
            allow_approximate=allow_approximate,
        ))  # fmt: skip
    outputs.append(_attend(
        q[split:], k[b.block_keys], v[b.block_keys],
        (b.cu_blocks, b.cu_blocks_host, b.max_block),
        (b.cu_keys, b.cu_keys_host, b.max_keys),
        causal=not b.block_bidirectional, scale=scaling, groups=groups,
        allow_approximate=allow_approximate,
    ))  # fmt: skip
    return (torch.cat(outputs) if len(outputs) > 1 else outputs[0])[None]


def question_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    branches: Branches | StaticBranches,
    memory: Memory,
    *,
    groups: int,
    scaling: float,
    allow_approximate: bool = False,
) -> torch.Tensor:
    """``branch_attention`` of a question pass: the block rows' queries over ``memory``'s state keys and their own."""
    b = branches
    dtype = query.dtype
    if query.is_cuda and torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
    q, k, v = (x[0].transpose(0, 1).to(dtype).contiguous() for x in (query, key, value))
    if b.record is not None:
        b.record.keys, b.record.values = k, v
    if memory.keys is not None and memory.values is not None:
        k, v = torch.cat([memory.keys, k]), torch.cat([memory.values, v])
    return _attend(
        q,
        k[b.block_keys],
        v[b.block_keys],
        (b.cu_blocks, b.cu_blocks_host, b.max_block),
        (b.cu_keys, b.cu_keys_host, b.max_keys),
        causal=not b.block_bidirectional,
        scale=scaling,
        groups=groups,
        allow_approximate=allow_approximate,
    )[None]


def branch_rule(
    rule: Callable[..., tuple[torch.Tensor, torch.Tensor | None]],
    branches: Branches | StaticBranches,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """The chunked gated delta rule over packed branches (``[1, T, ...]`` inputs).

    Every state runs from a zero state and keeps its final recurrent state;
    every block runs from its state's. A ``StaticBranches`` layout runs FLA
    with its own chunk index (``rule`` is ``chunk_gated_delta_rule_static``)
    where FLA serves the device, else per segment, zero-length ones skipped.
    """
    b = branches
    split = b.state_tokens
    if is_static(b):
        if b.keeper is not None:
            b.keeper.joined(rule, q, k, v, g, beta)
        return _static_rule(rule, b, q, k, v, g, beta)

    def run(
        start: int,
        end: int,
        initial: torch.Tensor | None,
        final: bool,
        cu: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        extra: dict[str, Any] = {}
        if cu is not None:
            extra = {"cu_seqlens": cu[0], "cu_seqlens_cpu": cu[1]}
        return rule(
            q[:, start:end], k[:, start:end], v[:, start:end], g=g[:, start:end], beta=beta[:, start:end],
            initial_state=initial, output_final_state=final, use_qk_l2norm_in_kernel=True, **extra,
        )  # fmt: skip

    if varlen(rule):
        out_states, finals = run(0, split, None, True, b.rule_states)
        assert finals is not None
        initial = finals[b.owner].contiguous()
        _started(b, initial)
        out_blocks, _ = run(split, b.total, initial, False, b.rule_blocks)
        return torch.cat([out_states, out_blocks], dim=1)
    outputs: list[torch.Tensor] = []
    snapshots: list[torch.Tensor] = []
    for start, end in _segments(b.cu_states_host):
        out, final = run(start, end, None, True)
        assert final is not None
        outputs.append(out)
        snapshots.append(final)
    _started(b, [snapshots[owner] for owner in b.owners])
    for owner, (start, end) in zip(b.owners, _segments(b.cu_blocks_host), strict=True):
        out, _ = run(split + start, split + end, snapshots[owner], False)
        outputs.append(out)
    return torch.cat(outputs, dim=1)


def _started(
    b: Branches | StaticBranches,
    initial: torch.Tensor | list[torch.Tensor | None],
) -> None:
    """Hand on the state every block starts from: to the question passes, and to the segments that come later."""
    if b.memory is not None:
        b.memory.initial = initial
    if b.keeper is not None:
        b.keeper.initial(initial)


def _static_rule(
    rule: Callable[..., tuple[torch.Tensor, torch.Tensor | None]],
    b: StaticBranches,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    split = b.state_tokens
    regions = getattr(rule, "regions", None)
    before = None if b.past is None else b.past.initial
    if b.continues and regions is not None:
        ran: tuple[torch.Tensor, torch.Tensor] = regions(
            q, k, v, g, beta, split, b.rule_all, b.rule_states, b.rule_blocks, b.owner, before
        )  # fmt: skip
        _started(b, ran[1])
        return ran[0]
    if getattr(rule, "chunk_indexed", False):
        kept = b.keeper is not None and not b.shape.joined
        out_states, finals = rule(
            q[:, :split], k[:, :split], v[:, :split], g[:, :split], beta[:, :split],
            before, b.continues or kept, *b.rule_states,
        )  # fmt: skip
        if not b.continues:
            if kept and b.keeper is not None and finals is not None:
                b.keeper.initial(finals)
            return out_states
        assert finals is not None
        initial = finals[b.owner].contiguous()
        _started(b, initial)
        out_blocks, _ = rule(
            q[:, split:], k[:, split:], v[:, split:], g[:, split:], beta[:, split:],
            initial, False, *b.rule_blocks,
        )  # fmt: skip
        return torch.cat([out_states, out_blocks], dim=1)
    assert b.host is not None, "the per-segment path needs the layout's host lists"
    outputs: list[torch.Tensor] = []
    snapshots: list[torch.Tensor | None] = []

    def run(
        start: int, end: int, initial: torch.Tensor | None, final: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if end == start:
            return v.new_zeros((1, 0, *v.shape[2:])), None
        return rule(
            q[:, start:end], k[:, start:end], v[:, start:end], g=g[:, start:end], beta=beta[:, start:end],
            initial_state=initial, output_final_state=final, use_qk_l2norm_in_kernel=True,
        )  # fmt: skip

    for index, (start, end) in enumerate(_segments(b.host["rule_states"])):
        started = None if before is None else before[index, None]
        kept = b.keeper is not None and not b.shape.joined
        out, final_state = run(start, end, started, b.continues or kept)
        outputs.append(out)
        snapshots.append(final_state)
    if b.continues:
        _started(b, [snapshots[owner] for owner in b.host["owner"]])
    elif b.keeper is not None and not b.shape.joined:
        b.keeper.initial(snapshots)
    for owner, (start, end) in zip(
        b.host["owner"], _segments(b.host["rule_blocks"]), strict=True
    ):
        out, _ = run(split + start, split + end, snapshots[owner], False)
        outputs.append(out)
    return torch.cat(outputs, dim=1)


def question_rule(
    rule: Callable[..., tuple[torch.Tensor, torch.Tensor | None]],
    branches: Branches | StaticBranches,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    memory: Memory,
) -> torch.Tensor:
    """``branch_rule`` of a question pass: every block's rows (``[1, Tq, ...]``) from its state's final state, or
    from zeros where ``memory`` holds none (a level of roots, ``segments.py``)."""
    b, initial = branches, memory.initial
    record = b.record
    out: torch.Tensor
    if not isinstance(initial, list) and (is_static(b) or varlen(rule)):
        if is_static(b):
            out, final = rule(
                q, k, v, g, beta, initial, record is not None, *b.rule_blocks
            )
        else:
            out, final = rule(
                q, k, v, g=g, beta=beta, initial_state=initial, output_final_state=record is not None,
                use_qk_l2norm_in_kernel=True, cu_seqlens=b.rule_blocks[0], cu_seqlens_cpu=b.rule_blocks[1],
            )  # fmt: skip
        if record is not None:
            record.finals = final
        return out
    bounds = b.cu_blocks_host
    if is_static(b):
        assert b.host is not None, "the per-segment path needs the layout's host lists"
        bounds = b.host["rule_blocks"]
    assert bounds is not None
    outputs: list[torch.Tensor] = []
    finals: list[torch.Tensor] = []
    for index, (start, end) in enumerate(_segments(bounds)):
        if end == start:
            continue
        state = initial
        if initial is not None:
            state = (
                initial[index] if isinstance(initial, list) else initial[index, None]
            )
        ran, final = rule(
            q[:, start:end], k[:, start:end], v[:, start:end], g=g[:, start:end], beta=beta[:, start:end],
            initial_state=state, output_final_state=record is not None, use_qk_l2norm_in_kernel=True,
        )  # fmt: skip
        outputs.append(ran)
        if final is not None:
            finals.append(final)
    if record is not None:
        record.finals = torch.cat(finals)
    return torch.cat(outputs, dim=1)


def branch_gated_delta(
    m: GatedDeltaNet,
    hidden_states: torch.Tensor,
    branches: Branches | StaticBranches,
    kernels: KernelSet,
) -> torch.Tensor:
    """``GatedDeltaNet.forward`` over packed branches (``[1, T, hidden]``), eager ops.

    The convolution reads the layout's segments (``Branches.convolved``): a
    state's window starts on zero rows, a block's on its state's last rows. Its
    input projection has no bias, so a state's zero lead rows stay zero through it.
    """
    window = m.conv_kernel_size
    mixed, z, b, a = project(
        hidden_states, m.in_proj_qkv, m.in_proj_z, m.in_proj_b, m.in_proj_a
    )
    if branches.memory is not None:
        branches.memory.leads = branches.block_leads(mixed, window)
    if branches.keeper is not None:
        branches.keeper.inputs(mixed, window)
    conv = kernels("causal_conv1d")

    def run_conv(value: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = conv(
            value,
            m.conv1d.weight.squeeze(1),
            m.conv1d.bias,
            activation=m.activation,
        )
        return out

    run_conv.channels_last = getattr(conv, "channels_last", False)  # type: ignore[attr-defined]
    mixed = branches.convolved(mixed, window, run_conv)
    kernel = delta_kernel(kernels, branches)
    return _delta_output(
        m,
        mixed,
        z,
        b,
        a,
        kernel,
        lambda *inputs: branch_rule(kernel, branches, *inputs),
    )


def question_inputs(
    branches: Branches | StaticBranches,
    memory: Memory,
    mixed: torch.Tensor,
    window: int,
) -> torch.Tensor:
    """A question pass's convolution inputs: each block's rows after its parent's last ones, or after zeros."""
    leads = memory.leads
    if leads is None:
        assert not is_static(branches), "only a level of roots starts from nothing"
        rows = (window - 1) * len(branches.blocks)
        leads = mixed.new_zeros((1, rows, mixed.shape[-1]))
    gapped = branches.questions_gapped(leads, mixed, window)
    if branches.record is not None:
        branches.record.gapped, branches.record.window = gapped, window
    return gapped


def question_gated_delta(
    m: GatedDeltaNet,
    hidden_states: torch.Tensor,
    branches: Branches | StaticBranches,
    memory: Memory,
    kernels: KernelSet,
) -> torch.Tensor:
    """``branch_gated_delta`` of a question pass (``[1, Tq, hidden]``, the block rows), eager ops: each block's
    convolution window and recurrence continue from what ``memory`` kept of its state.
    """
    window = m.conv_kernel_size
    mixed, z, b, a = project(
        hidden_states, m.in_proj_qkv, m.in_proj_z, m.in_proj_b, m.in_proj_a
    )
    gapped = question_inputs(branches, memory, mixed, window)
    convolved = kernels("causal_conv1d")(
        gapped.transpose(1, 2),
        m.conv1d.weight.squeeze(1),
        m.conv1d.bias,
        activation=m.activation,
    ).transpose(1, 2)
    kernel = delta_kernel(kernels, branches)
    return _delta_output(
        m,
        branches.questions_ungapped(convolved, window),
        z,
        b,
        a,
        kernel,
        partial(question_rule, kernel, branches, memory=memory),
    )


def _delta_output(
    m: GatedDeltaNet,
    mixed: torch.Tensor,
    z: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    kernel: Callable[..., tuple[torch.Tensor, torch.Tensor | None]],
    rule: Callable[..., torch.Tensor],
) -> torch.Tensor:
    """The gated-delta layer from its convolved projections on, eager ops."""
    length = mixed.shape[1]
    query, key, value = torch.split(mixed, [m.key_dim, m.key_dim, m.value_dim], dim=-1)
    query = query.reshape(1, length, -1, m.head_k_dim)
    key = key.reshape(1, length, -1, m.head_k_dim)
    value = value.reshape(1, length, -1, m.head_v_dim)
    beta = b.sigmoid()
    g = -m.A_log.float().exp() * F.softplus(a.float() + m.dt_bias)
    query, key = gated_delta_heads(kernel, query, key, value)
    if not getattr(kernel, "grouped_heads", False):
        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
    core = rule(query, key, value, g, beta)
    core = m.norm(core.reshape(-1, m.head_v_dim), z.reshape(-1, m.head_v_dim))
    out: torch.Tensor = m.out_proj(core.reshape(1, length, -1))
    return out


def state_once_mask(
    attention_mask: torch.Tensor, states: Sequence[int], layout: str
) -> torch.Tensor:
    """The full-attention mask ``[B, 1, L, L]`` of left-padded rows under a state-once layout.

    Row ``b`` holds its tokens at the end and the first ``states[b]`` of them
    are its state block. A padding position attends to itself only, so no
    query is left without a key; the gated-delta layers zero padding before it
    reaches a token.
    """
    if layout not in LAYOUTS:
        raise ValueError(f"no state-once layout {layout!r}")
    device = attention_mask.device
    length = attention_mask.shape[1]
    real = attention_mask.bool()
    start = length - real.sum(1)
    end = start + torch.tensor(list(states), device=device)
    i = torch.arange(length, device=device)[None, :, None]
    j = torch.arange(length, device=device)[None, None, :]
    in_state = i < end[:, None, None]
    if layout == CAUSAL:
        allowed = j <= i
    elif layout == PREFIX_BIDIR:
        allowed = torch.where(in_state, j < end[:, None, None], True)
    else:
        allowed = torch.where(in_state, j <= i, True)
    allowed = (allowed & real[:, None, :] & real[:, :, None]) | (
        (i == j) & ~real[:, :, None]
    )
    return allowed[:, None]
