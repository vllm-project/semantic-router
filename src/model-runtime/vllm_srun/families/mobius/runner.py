"""MOBIUS device calls and readouts for a single prepared forward."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch

from ...plugins.base import EngineModel
from . import extensions as ext
from . import mobius_boxes as boxes
from . import planning
from .answers import tempered

if TYPE_CHECKING:
    from .family import MobiusItem

# A core question's option probabilities; a text extension branch's, with its pointer's token probabilities; a box
# or track branch's distribution per readout (a box's four edges in ``mobius_boxes.EDGES`` order).
Read = list[float] | tuple[list[float], list[float] | None] | list[torch.Tensor] | None
# Option-count buckets of a calibrated temperature, as the release's engines name them.
BUCKETS = (("2", 2, 2), ("3-4", 3, 4), ("5-9", 5, 9), ("10+", 10, None))
Temperature = float | dict[str, float]


def _bucket(options: int) -> str:
    """A question's option-count bucket; one option falls in the first (its probability is 1 at any temperature)."""
    for name, low, high in BUCKETS:
        if options >= low and (high is None or options <= high):
            return name
    return BUCKETS[0][0]


@dataclass(slots=True)
class MobiusRunner:
    """Borrow the loaded engine and heads. No tokenizer, requests or cache policy."""

    engine_model: EngineModel
    readout: torch.Tensor
    multiplier: float
    softcap: float | None
    temperatures: dict[str, Temperature]
    heads: Mapping[str, ext.Heads]

    def run_into(
        self,
        items: list[MobiusItem],
        step: planning.Branches | planning.Segments,
        out: list[Read] | dict[int, Read],
    ) -> None:
        if isinstance(step, planning.Segments):
            self._segmented(items, step, out)
            return
        batch, picked, readouts = step.batch, step.picked, step.readouts
        boxed = batch.readouts is not None
        reads: list[torch.Tensor | None] = [None] * len(batch.states)
        if batch.adapters is not None:
            got = self.engine_model.branch_reads(batch)
            hidden, reads = got.blocks, got.states
        else:
            hidden = self.engine_model.branch(batch)
        edges = hidden
        ends = list(itertools.accumulate(len(offsets) for offsets in readouts))
        if boxed:
            hidden = edges[torch.tensor([end - 1 for end in ends], device=edges.device)]
        core = [k for k, i in enumerate(picked) if items[i].extension is None]
        if core:
            rows = hidden if len(core) == len(picked) else hidden[core]
            for k, probabilities in zip(
                core,
                self.probabilities(rows, [items[picked[k]] for k in core]),
                strict=True,
            ):
                out[picked[k]] = probabilities
        for k, index in enumerate(picked):
            item = items[index]
            if item.extension is None:
                continue
            heads = self.heads[item.extension]
            if item.extension in ext.BOXES:
                count = len(readouts[k])
                rows = edges[ends[k] - count : ends[k]] if boxed else hidden[k : k + 1]
                codes = [boxes.BINS] * count if item.readouts else [len(item.keys)]
                out[index] = heads.distributions(rows, codes)
                continue
            tokens = None
            found = reads[batch.owners[k]]
            if item.pointer and found is not None and found.shape[0]:
                tokens = heads.pointer(found, hidden[k])
            out[index] = (heads.probabilities(hidden[k], len(item.keys)), tokens)

    def _segmented(
        self,
        items: list[MobiusItem],
        step: planning.Segments,
        out: list[Read] | dict[int, Read],
    ) -> None:
        found = self.engine_model.segments(step.batch)
        self.engine_model.release(step.release)
        reads = step.reads
        by_kind: dict[str, list[tuple[int, int, int | None]]] = {}
        for entry in reads:
            by_kind.setdefault(cast(str, items[entry[0]].extension), []).append(entry)
        for kind, entries in by_kind.items():
            self._read_branches(kind, items, entries, found, out)

    def _read_branches(
        self,
        kind: str,
        items: Sequence[MobiusItem],
        entries: Sequence[tuple[int, int, int | None]],
        found: Sequence[torch.Tensor],
        out: list[Read] | dict[int, Read],
    ) -> None:
        """What one type's branches answer, from the hidden states ``found`` of the segments: ``entries`` name an item,
        its branch's segment and the one its pointer reads. The type's heads read them together.
        """
        heads = self.heads[kind]
        rows = [found[own] for _, own, _ in entries]
        if kind in ext.BOXES:
            codes = []
            for (i, _, _), read in zip(entries, rows, strict=True):
                item = items[i]
                plain = [boxes.BINS] * len(read) if item.readouts else [len(item.keys)]
                codes.append(list(item.codes or plain))
            together = heads.read(torch.cat(rows), [n for own in codes for n in own])
            start = 0
            for (i, _, _), own in zip(entries, codes, strict=True):
                out[i] = [together[start + k, :n] for k, n in enumerate(own)]
                start += len(own)
            return
        lasts = torch.stack([read[-1] for read in rows])
        counts = [len(items[i].keys) for i, _, _ in entries]
        options = heads.read(lasts, counts).tolist()
        tokens: dict[int, list[float]] = {}
        by_text: dict[int, list[int]] = {}
        for k, (i, _, text) in enumerate(entries):
            if items[i].pointer and text is not None:
                by_text.setdefault(text, []).append(k)
        for text, members in by_text.items():
            together = lasts if len(members) == len(entries) else lasts[members]
            scores = heads.points(found[text], together)
            tokens |= dict(zip(members, scores, strict=True))
        for k, (i, _, _) in enumerate(entries):
            out[i] = (options[k][: counts[k]], tokens.get(k))

    def probabilities(
        self, hidden: torch.Tensor, items: Sequence[MobiusItem]
    ) -> list[list[float]]:
        """Each question's option probabilities from its last token's hidden state (the FP32 readout).

        Questions with as many options take one softmax, and the host reads them all at once.
        """
        counts = [len(item.keys) for item in items]
        with torch.inference_mode():
            logits = torch.nn.functional.linear(hidden.float(), self.readout)
            if self.multiplier != 1.0:
                logits = logits * self.multiplier
            if self.softcap:
                logits = torch.tanh(logits / self.softcap) * self.softcap
            by_count: dict[int, list[int]] = {}
            for row, count in enumerate(counts):
                by_count.setdefault(count, []).append(row)
            for count, members in by_count.items():
                at = torch.tensor(members, device=logits.device)
                logits[at, :count] = torch.softmax(logits[at, :count], -1)
            rows = logits.double().cpu().tolist()
        return [
            tempered(row[:count], self.temperature(item))
            for row, count, item in zip(rows, counts, items, strict=True)
        ]

    def temperature(self, item: MobiusItem) -> float:
        """The package's temperature for this question's type, or its option-count bucket's."""
        value = self.temperatures[item.task_type]
        if not isinstance(value, dict):
            return value
        return value.get(_bucket(len(item.keys)), value.get("default", 1.0))
