"""MOBIUS device calls and readouts for a single prepared forward."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from ...plugins.base import EngineModel
from . import extensions as ext
from . import mobius_boxes as boxes
from . import planning
from .answers import tempered
from .planning import Readout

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


def _check_readouts(
    positions: Sequence[tuple[int, ...] | None],
    rows: Sequence[torch.Tensor | None],
    kind: str,
) -> None:
    """A missing pointer read must not turn into a valid answer with no spans."""
    if len(rows) != len(positions):
        raise ValueError(f"unexpected number of MOBIUS {kind} readouts")
    for index, (wanted, found) in enumerate(zip(positions, rows, strict=True)):
        # A state with no requested positions may have no tensor or zero rows.
        expected = len(wanted or ())
        actual = 0 if found is None else found.shape[0]
        if actual != expected:
            raise ValueError(
                f"unexpected number of MOBIUS {kind} readouts at {index}: "
                f"expected {expected}, got {actual}"
            )


def raw_probabilities(
    hidden: torch.Tensor,
    items: Sequence[Readout],
    readout: torch.Tensor,
    multiplier: float,
    softcap: float | None,
) -> list[list[float]]:
    """Keep the original FP32 code transform, before host-side calibration."""
    counts = [item.options for item in items]
    with torch.inference_mode():
        logits = torch.nn.functional.linear(hidden.float(), readout)
        if multiplier != 1.0:
            logits = logits * multiplier
        if softcap:
            logits = torch.tanh(logits / softcap) * softcap
        by_count: dict[int, list[int]] = {}
        for row, count in enumerate(counts):
            by_count.setdefault(count, []).append(row)
        for count, members in by_count.items():
            at = torch.tensor(members, device=logits.device)
            logits[at, :count] = torch.softmax(logits[at, :count], -1)
        rows = logits.double().cpu().tolist()
    return [row[:count] for row, count in zip(rows, counts, strict=True)]


def temperature_for(
    temperatures: Mapping[str, Temperature], task_type: str, options: int
) -> float:
    value = temperatures[task_type]
    if not isinstance(value, dict):
        return value
    return value.get(_bucket(options), value.get("default", 1.0))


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
        step: planning.Branches | planning.Segments,
        out: list[Read] | dict[int, Read],
    ) -> None:
        if isinstance(step, planning.Segments):
            self._segmented(step, out)
            return
        batch, items = step.batch, step.reads
        readouts = batch.readouts
        reads: list[torch.Tensor | None] = [None] * len(batch.states)
        if batch.adapters is not None:
            got = self.engine_model.branch_reads(batch)
            hidden, reads = got.blocks, got.states
            if len(reads) != len(batch.states):
                raise ValueError("unexpected number of MOBIUS state readouts")
            if batch.state_reads is not None:
                _check_readouts(batch.state_reads, reads, "state")
        else:
            hidden = self.engine_model.branch(batch)
        edges = hidden
        ends = list(itertools.accumulate(map(len, readouts))) if readouts else []
        if hidden.shape[0] != (ends[-1] if ends else len(items)):
            raise ValueError("unexpected number of MOBIUS branch readouts")
        if ends:
            hidden = edges[torch.tensor([end - 1 for end in ends], device=edges.device)]
        core = [k for k, item in enumerate(items) if item.extension is None]
        if core:
            rows = hidden if len(core) == len(items) else hidden[core]
            for k, probabilities in zip(
                core,
                self.probabilities(rows, [items[k] for k in core]),
                strict=True,
            ):
                out[items[k].slot] = probabilities
        for k, item in enumerate(items):
            index = item.slot
            if item.extension is None:
                continue
            heads = self.heads[item.extension]
            if item.extension in ext.BOXES:
                count = len(readouts[k]) if readouts else 1
                rows = edges[ends[k] - count : ends[k]] if ends else hidden[k : k + 1]
                codes = [boxes.BINS] * count if count > 1 else [item.options]
                out[index] = heads.distributions(rows, codes)
                continue
            tokens = None
            found = reads[batch.owners[k]]
            if item.pointer and found is not None and found.shape[0]:
                tokens = heads.pointer(found, hidden[k])
            out[index] = (heads.probabilities(hidden[k], item.options), tokens)

    def _segmented(
        self,
        step: planning.Segments,
        out: list[Read] | dict[int, Read],
    ) -> None:
        found = self.engine_model.segments(step.batch)
        self.engine_model.release(step.release)
        _check_readouts(step.batch.reads, found, "segment")
        by_kind: dict[str, list[tuple[Readout, int, int | None]]] = {}
        for entry in step.reads:
            item = entry[0]
            assert item.extension is not None
            by_kind.setdefault(item.extension, []).append(entry)
        for kind, entries in by_kind.items():
            self._read_branches(kind, entries, found, out)

    def _read_branches(
        self,
        kind: str,
        entries: Sequence[tuple[Readout, int, int | None]],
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
            for (item, _, _), read in zip(entries, rows, strict=True):
                plain = [boxes.BINS] * len(read) if len(read) > 1 else [item.options]
                codes.append(list(item.codes or plain))
            together = heads.read(torch.cat(rows), [n for own in codes for n in own])
            start = 0
            for (item, _, _), own in zip(entries, codes, strict=True):
                out[item.slot] = [together[start + k, :n] for k, n in enumerate(own)]
                start += len(own)
            return
        lasts = torch.stack([read[-1] for read in rows])
        counts = [item.options for item, _, _ in entries]
        options = heads.read(lasts, counts).tolist()
        tokens: dict[int, list[float]] = {}
        by_text: dict[int, list[int]] = {}
        for k, (item, _, text) in enumerate(entries):
            if item.pointer and text is not None:
                by_text.setdefault(text, []).append(k)
        for text, members in by_text.items():
            together = lasts if len(members) == len(entries) else lasts[members]
            scores = heads.points(found[text], together)
            tokens |= dict(zip(members, scores, strict=True))
        for k, (item, _, _) in enumerate(entries):
            out[item.slot] = (options[k][: counts[k]], tokens.get(k))

    def probabilities(
        self, hidden: torch.Tensor, items: Sequence[Readout]
    ) -> list[list[float]]:
        """Each question's option probabilities from its last token's hidden state (the FP32 readout).

        Questions with as many options take one softmax, and the host reads them all at once.
        """
        rows = raw_probabilities(
            hidden, items, self.readout, self.multiplier, self.softcap
        )
        return [
            tempered(row, self.temperature(item.task_type, item.options))
            for row, item in zip(rows, items, strict=True)
        ]

    def temperature(self, task_type: str, options: int) -> float:
        """The package's temperature for this question's type, or its option-count bucket's."""
        return temperature_for(self.temperatures, task_type, options)
