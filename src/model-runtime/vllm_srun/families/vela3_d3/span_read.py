"""Reading and answering span questions of the Vela 3.0 d3 sizes.

Each window is one forward of the base with the route's adapter on, under the
noncausal full-attention mask. The route's span head (``SpanHeadV2``) reads the
final-norm states of each target word's first token against the mean state of
each option line; a word read by several windows takes their mean logits.
Words over the threshold decode into spans (``decode.py``), and each span's
probability is the mean of its words' probabilities for its label. A question
that raises ``threshold`` above the package's decodes at the package's and
keeps the spans whose probability reaches its own, whole: a higher word
threshold would split an entity at its weaker words.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from ...plugins.base import AdapterGate, ForwardBatch
from ..decision3.family import Item
from ..vela2.words import without_separators
from .decode import decode, evidence_spans
from .package import Route
from .span_render import Window


@dataclass(frozen=True)
class SpanItem(Item):
    """A span question: its route, labels, threshold and the windows it reads."""

    route: Route = "span"
    names: tuple[str, ...] = ()
    label_set: str | None = None
    threshold: float = 0.5
    # The package's threshold, when the question's own ``threshold`` is above it: words decode at it and spans
    # whose probability is under ``threshold`` drop. None: words decode at ``threshold``.
    decode_threshold: float | None = None
    evidence: dict[str, Any] | None = None
    text: str = ""
    windows: tuple[Window, ...] = field(default=())


SPAN_BATCH_SIZE = 8
SPAN_BATCH_MAX_TOKENS = 4096
SPAN_BATCH_MAX_PAD_RATIO = 1.6


class SpanReader:
    """Runs span windows: right-padded multi-route batches under noncausal full attention."""

    def __init__(self, engine_model: Any, heads: Mapping[Route, Any], pad_id: int = 0):
        self.engine_model = engine_model
        self.heads = heads
        self.pad_id = pad_id

    def logits(self, item: SpanItem) -> tuple[np.ndarray, np.ndarray]:
        """The target words' offsets and their label logits, over every window that reads a word."""
        return self.logits_batch([item])[0]

    def _allows_batching(self) -> bool:
        """Batch span windows on accelerators unless ``batch_invariant`` pins single-window runs.

        On CPU, BLAS/oneDNN FP32 GEMM kernels are not always row-symmetric across
        ``batch > 1`` (for example AVX-512), so keeping ``batch = 1`` per window
        preserves bit-identical scores for duplicate questions and avoids padding work.
        """
        device = getattr(self.engine_model, "device", None)
        if getattr(device, "type", "cpu") == "cpu":
            return False
        options = getattr(self.engine_model, "options", None)
        return not bool(getattr(options, "batch_invariant", False))

    def logits_batch(
        self,
        items: list[SpanItem],
        *,
        batch_windows: bool | None = None,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Batch non-empty span windows across items/routes with right-padding (preserves 0..L-1 positions)."""
        entries: list[tuple[int, Window, Route, list[int], list[int]]] = []
        for item_idx, item in enumerate(items):
            for window in item.windows:
                if not window.word_offsets:
                    continue
                words = list(window.word_tokens)
                positions = words + [
                    t for a, b in window.option_ranges for t in range(a, b + 1)
                ]
                entries.append((item_idx, window, item.route, words, positions))

        per_item_windows: list[list[Window]] = [[] for _ in items]
        per_item_scores: list[list[np.ndarray]] = [[] for _ in items]
        if not entries:
            return [
                combine(per_item_windows[i], per_item_scores[i], len(item.names))
                for i, item in enumerate(items)
            ]

        should_batch = (
            self._allows_batching() if batch_windows is None else batch_windows
        )
        if not should_batch:
            groups = [[idx] for idx in range(len(entries))]
        else:
            # Group length-sorted windows into compact right-padded batches.
            order = sorted(range(len(entries)), key=lambda i: len(entries[i][1].ids))
            groups = []
            current: list[int] = []
            cur_sum = 0
            for idx in order:
                w_len = len(entries[idx][1].ids)
                if current:
                    next_count = len(current) + 1
                    padded_tokens = w_len * next_count
                    if (
                        next_count > SPAN_BATCH_SIZE
                        or padded_tokens > SPAN_BATCH_MAX_TOKENS
                        or padded_tokens > SPAN_BATCH_MAX_PAD_RATIO * (cur_sum + w_len)
                    ):
                        groups.append(current)
                        current = []
                        cur_sum = 0
                current.append(idx)
                cur_sum += w_len
            if current:
                groups.append(current)

        results: dict[int, np.ndarray] = {}
        for group in groups:
            if len(group) == 1:
                idx = group[0]
                _, window, route, words, positions = entries[idx]
                length = len(window.ids)
                output = self.engine_model.forward(
                    ForwardBatch(
                        input_ids=torch.tensor([window.ids]),
                        attention_mask=torch.ones((1, length), dtype=torch.long),
                        gather=torch.tensor([positions]),
                        query=torch.tensor([length - 1]),
                        lengths=[length],
                        adapter=AdapterGate(route),
                        noncausal=True,
                    )
                )
                states = output.gathered[0]
                results[idx] = self._score_window(route, window, words, states)
                continue

            batch_size = len(group)
            lengths = [len(entries[idx][1].ids) for idx in group]
            width = max(lengths)
            max_pos = max(len(entries[idx][4]) for idx in group)
            input_ids = torch.full((batch_size, width), self.pad_id, dtype=torch.long)
            attention_mask = torch.zeros((batch_size, width), dtype=torch.long)
            gather = torch.zeros((batch_size, max_pos), dtype=torch.long)
            query = torch.empty((batch_size,), dtype=torch.long)
            routes: list[str | None] = []
            for row, idx in enumerate(group):
                _, window, route, _, positions = entries[idx]
                length = len(window.ids)
                input_ids[row, :length] = torch.as_tensor(window.ids, dtype=torch.long)
                attention_mask[row, :length] = 1
                gather[row, : len(positions)] = torch.as_tensor(
                    positions, dtype=torch.long
                )
                query[row] = length - 1
                routes.append(route)

            output = self.engine_model.forward(
                ForwardBatch(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    gather=gather,
                    query=query,
                    lengths=lengths,
                    adapter=AdapterGate(per_row=tuple(routes)),
                    noncausal=True,
                )
            )
            for row, idx in enumerate(group):
                _, window, route, words, positions = entries[idx]
                states = output.gathered[row, : len(positions)]
                results[idx] = self._score_window(route, window, words, states)

        for idx, (item_idx, window, _, _, _) in enumerate(entries):
            per_item_windows[item_idx].append(window)
            per_item_scores[item_idx].append(results[idx])

        return [
            combine(per_item_windows[i], per_item_scores[i], len(item.names))
            for i, item in enumerate(items)
        ]

    def _score_window(
        self,
        route: Route,
        window: Window,
        words: list[int],
        states: torch.Tensor,
    ) -> np.ndarray:
        head = self.heads[route]
        labels, at = [], len(words)
        for a, b in window.option_ranges:
            labels.append(states[at : at + b - a + 1].mean(0))
            at += b - a + 1
        with torch.inference_mode():
            logits = head(states[: len(words)], torch.stack(labels))
        scores: np.ndarray = logits.float().cpu().numpy()
        return scores


def combine(
    windows: list[Window], logits: list[np.ndarray], labels: int
) -> tuple[np.ndarray, np.ndarray]:
    """Each target word's logits, averaged over the windows that read it, in text order."""
    seen: dict[tuple[int, int], list[Any]] = {}
    for window, scores in zip(windows, logits, strict=True):
        for index, word in enumerate(window.word_offsets):
            entry = seen.setdefault(word, [np.zeros(labels), 0])
            entry[0] += scores[index]
            entry[1] += 1
    keys = sorted(seen)
    offsets = np.asarray(keys, dtype=np.int64).reshape(-1, 2)
    values = (
        np.stack([seen[k][0] / seen[k][1] for k in keys])
        if keys
        else np.zeros((0, labels))
    )
    return offsets, values


def answer(item: SpanItem, offsets: np.ndarray, logits: np.ndarray) -> dict[str, Any]:
    """``spans``, ``threshold`` and the most probable word's probability of one span question."""
    names = list(item.names)
    if len(offsets) == 0:
        return {"spans": [], "threshold": item.threshold, "noul": 0.0}
    probabilities = 1 / (1 + np.exp(-logits.astype(np.float64)))
    if not np.isfinite(probabilities).all():
        raise ValueError("the span head produced a non-finite score")
    threshold = item.threshold
    words = threshold if item.decode_threshold is None else item.decode_threshold
    if item.evidence is not None:
        found = evidence_spans(
            probabilities, offsets, names, item.text, words, item.evidence
        )
    elif float(np.max(probabilities)) > words:
        found = decode(probabilities, offsets, names, item.text, words)
    else:
        found = []
    spans = []
    for span in found:
        label = names.index(span["label"])
        # The released span_answer's probability: the mean over every word the trimmed span overlaps.
        overlap = (offsets[:, 0] < span["end"]) & (offsets[:, 1] > span["start"])
        probability = (
            float(probabilities[overlap, label].mean()) if overlap.any() else 0.0
        )
        if item.decode_threshold is not None and probability < threshold:
            continue
        start, end = span["start"], span["end"]
        if item.evidence is None:
            start, end = without_separators(item.text, start, end)
            if end <= start:
                continue
        spans.append(
            {
                "label": span["label"],
                "start": start,
                "end": end,
                "text": item.text[start:end],
                "probability": probability,
            }
        )
    return {
        "spans": spans,
        "threshold": threshold,
        "noul": float(np.max(probabilities)),
    }
