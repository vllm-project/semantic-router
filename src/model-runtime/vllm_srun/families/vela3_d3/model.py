"""Decisions and span questions of the Vela 3.0 d3 sizes over their base's own model.

``Vela3D3Model`` is what every size adds to its base model: it plans span
questions itself, marks each decision row with the adapter that answers it
(``gates.Gates``) and runs a batch's items in ``partition`` order (the base's
rows, then any replays, then the span questions).

``GatedDecisions`` (vela3-lite, -mini, -flash) runs gated rows inside a single
base forward via per-row adapter routing (``AdapterGate(per_row=...)``): each
gated row receives only its own adapter's LoRA delta while rows of no adapter
keep the base's values untouched. A forward with every adapter off is the
base's, unchanged, and gated rows never pack.

``TurboDecisions`` (vela3-turbo) answers every row on d3-turbo's state-once
path and then replays each gated row alone, noncausally, with its adapter on.
Requests with images, videos or assets run with every adapter off, as the
released runtime does.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from typing import Any, ClassVar, NoReturn

import numpy as np
import torch

from ...errors import QuestionError, question_error
from ...plugins.base import (
    AdapterGate,
    Expired,
    ForwardBatch,
    ImageInputs,
    SurfacePlan,
)
from ...plugins.decisions import RequestPlan, ResolvedDecision
from ...scheduler import yielding
from ..decision3.family import COST_SMOOTHING, Decision3Model, Item, passes
from ..decision3.state_once import StateOnceModel
from ..vela3_shared import invalid
from .gates import Gates
from .span_read import SpanItem
from .span_read import answer as span_answer
from .span_read import combine as combine_spans
from .spans import Spans, is_span


@dataclass(frozen=True)
class GatedItem(Item):
    """A planned question and the gated adapter its row runs (None: every adapter off)."""

    adapter: str | None = None


def adapter_of(item: Item) -> str | None:
    return item.adapter if isinstance(item, GatedItem) else None


# ------------------------------------------------------------------ span questions


SPAN_IMAGES = "span questions read text only on this model"


def refuse_blank(state: Any) -> None:
    """Refuse a blank text state, as the other Vela families do (``vela2.request.read_state``); a request with
    images, videos or assets does not call it, since its base reads an image-only state as the d3 models do.
    """
    if isinstance(state, str) and not state.strip():
        raise ValueError("state must not be empty or whitespace")


def split_spans(questions: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The request's span questions, and the others (the base's)."""
    asked = {k: q for k, q in questions.items() if is_span(q)}
    return asked, {k: q for k, q in questions.items() if k not in asked}


def with_spans(
    plan: RequestPlan[Item] | None,
    asked: dict[str, Any],
    order: list[str],
    plan_span: Callable[[str, dict[str, Any]], SpanItem],
) -> RequestPlan[Item]:
    """``plan`` (None: no base question) with the span questions' items, or errors, in request order."""
    items: list[Item] = list(plan.items) if plan is not None else []
    errors = dict(plan.errors) if plan is not None else {}
    complete = set(plan.complete_inputs) if plan is not None else set()
    for question_id, question in asked.items():
        try:
            items.append(plan_span(question_id, question))
        except QuestionError as exc:
            errors[question_id] = question_error("span", exc)
        else:
            if question.get("require_full_input") is True:
                complete.add(question_id)
    if plan is None:
        return RequestPlan(
            question_ids=order,
            items=items,
            errors=errors,
            input_tokens=0,
            complete_inputs=frozenset(complete),
        )
    return replace(
        plan,
        question_ids=order,
        items=items,
        errors=errors,
        complete_inputs=frozenset(complete),
    )


def refuse_with_media(question_id: str, question: dict[str, Any]) -> NoReturn:
    """Span questions of a request with images, videos or assets: they read text only."""
    raise invalid(SPAN_IMAGES)


@dataclass(frozen=True)
class Partition:
    """A batch's items by how they run, in the order their forwards run."""

    base: list[int]
    replays: list[tuple[str, list[int]]]
    spans: list[int]


def partition(items: list[Item], replay_gated: bool) -> Partition:
    """The base's rows, then (``replay_gated``: vela3-turbo) each adapter's replays in the
    package's pass order, then the span questions. Without replays a gated row stays among
    the base's rows, whose forward gates it.
    """
    spans = [i for i, item in enumerate(items) if isinstance(item, SpanItem)]
    replayed = {
        i: adapter
        for i, item in enumerate(items)
        if replay_gated
        and not isinstance(item, SpanItem)
        and (adapter := adapter_of(item)) is not None
    }
    base = [
        i
        for i, item in enumerate(items)
        if i not in replayed and not isinstance(item, SpanItem)
    ]
    replays = [
        (name, [i for i, adapter in replayed.items() if adapter == name])
        for name in Gates.pass_order(replayed.values())
    ]
    return Partition(base, replays, spans)


def finish_spans(
    response: dict[str, Any], plan: SurfacePlan[Item], results: Any
) -> dict[str, Any]:
    """The span questions' ``spans`` and ``thresholds`` beside their answers."""
    if isinstance(results, Expired):
        return response
    request: RequestPlan[Item] = plan.state
    for index, item in enumerate(request.items):
        if isinstance(item, SpanItem) and item.question_id not in request.errors:
            value = results[index]
            response.setdefault("spans", {})[item.question_id] = value["spans"]
            response.setdefault("thresholds", {})[item.question_id] = value["threshold"]
    return response


def with_adapter(item: Item, adapter: str | None, **changes: Any) -> GatedItem:
    """``item`` as a ``GatedItem`` that runs ``adapter`` (``changes`` replace other fields)."""
    return GatedItem(
        **({f.name: getattr(item, f.name) for f in fields(Item)} | changes),
        adapter=adapter,
    )


class Vela3D3Model(Decision3Model):
    """What every vela3/3 model adds to its base model (``Decision3Model`` or ``StateOnceModel``).

    The base model is whatever follows this class in a size's MRO, so every
    ``super()`` call here reaches the base. Each planning entry point
    (``plan``, ``plan_images``, ``plan_resolved``) refuses a blank state unless
    the request has media, plans
    the span questions itself and hands the others to the base without the
    package's ``decision_adapter`` key; ``_decisions`` says how a size marks its
    gated rows. Span questions with images, videos or assets fail alone
    (``SPAN_IMAGES``). Running splits the items with ``partition``;
    ``replay_gated`` says whether gated rows run as their own noncausal replays.
    """

    gates: Gates
    spans: Spans
    _plan_cache_tls: threading.local
    replay_gated: ClassVar[bool] = False

    def attach(self, gates: Gates, spans: Spans) -> None:
        """Give the loaded base model the package's gates and span questions (``Vela3D3Family.load``)."""
        self.gates = gates
        self.spans = spans
        self._plan_cache_tls = threading.local()

    def plan(
        self, state: Any, questions: dict[str, Any], scan: int | None = None
    ) -> RequestPlan[Item]:
        refuse_blank(state)
        if not isinstance(questions, dict):
            return super().plan(state, questions, scan)
        asked, rest = split_spans(questions)
        cache: dict[Any, Any] = {}
        self._plan_cache_tls.cache = cache
        try:
            plan = self._decisions(state, rest, scan) if rest else None
            return with_spans(
                plan, asked, list(questions), self._span_planner(state, cache)
            )
        finally:
            self._plan_cache_tls.cache = None

    def _span_planner(
        self, state: Any, cache: dict[Any, Any] | None = None
    ) -> Callable[[str, dict[str, Any]], SpanItem]:
        """Plans one span question over ``state`` with the base's length check."""
        shared_cache: dict[Any, Any] = {} if cache is None else cache

        def plan_span(question_id: str, question: dict[str, Any]) -> SpanItem:
            return self.spans.plan(
                question_id, question, state, self.length_error, cache=shared_cache
            )

        return plan_span

    def _base_plan(
        self, state: Any, questions: dict[str, Any], scan: int | None
    ) -> RequestPlan[Item]:
        """The base's own ``plan`` (the class after this one in the model's MRO)."""
        return super().plan(state, Gates.strip(questions), scan)

    def _decisions(
        self, state: Any, questions: dict[str, Any], scan: int | None
    ) -> RequestPlan[Item]:
        """The base's plan of the non-span questions, each row marked with its gated adapter."""
        assigned = self.gates.assign(questions)
        plan = self._base_plan(state, questions, scan)
        if not assigned:
            return plan
        items = [
            with_adapter(item, assigned.get(item.question_id)) for item in plan.items
        ]
        return replace(plan, items=items)

    def plan_images(
        self,
        state: Any,
        questions: dict[str, Any],
        images: list[Any],
        videos: list[Any] | None = None,
    ) -> RequestPlan[Item]:
        if not images and not videos:
            refuse_blank(state)
        if not isinstance(questions, dict):
            return super().plan_images(state, questions, images, videos)
        asked, rest = split_spans(questions)
        plan = (
            super().plan_images(state, Gates.strip(rest), images, videos)
            if rest
            else None
        )
        return with_spans(plan, asked, list(questions), refuse_with_media)

    def plan_resolved(self, request: ResolvedDecision) -> RequestPlan[Item]:
        """A request with assets or Box / track questions: the base's resolved planning for the
        decisions (every adapter off, as the package answers it), the span questions here.
        """
        media = request.images or request.videos or request.uses
        if not media:
            refuse_blank(request.state)
        asked, rest = split_spans(request.questions)
        plan = (
            super().plan_resolved(
                replace(
                    request,
                    questions=Gates.strip(rest),
                    uses=[use for use in request.uses if use.question not in asked],
                    targets={k: t for k, t in request.targets.items() if k in rest},
                )
            )
            if rest
            else None
        )
        return with_spans(
            plan,
            asked,
            list(request.questions),
            refuse_with_media if media else self._span_planner(request.state),
        )

    def shared_context(self, items: list[Item], token_budget: int | None) -> int | None:
        """The base's sharing of its own rows; span questions and replays run forwards of their own."""
        part = partition(items, self.replay_gated)
        if not part.base:
            return 0
        return super().shared_context([items[i] for i in part.base], token_budget)

    def exact_batches(self, items: list[Item]) -> list[list[int]]:
        part = partition(items, self.replay_gated)
        batches: list[list[int]] = []
        if part.base:
            local = super().exact_batches([items[i] for i in part.base])
            batches += [[part.base[j] for j in batch] for batch in local]
        for _, rows in part.replays:
            batches += [[rows[j] for j in batch] for batch in passes(len(rows))]
        if part.spans:
            batches += [
                [part.spans[j] for j in batch] for batch in passes(len(part.spans))
            ]
        return batches

    def run(self, items: list[Item]) -> list[list[float] | None]:
        return self._run_partition(items, super().run)

    def run_approximate(self, items: list[Item]) -> list[list[float] | None]:
        return self._run_partition(items, super().run_approximate)

    def _run_partition(
        self, items: list[Item], base: Callable[[list[Item]], list[Any]]
    ) -> list[Any]:
        """The base's rows through ``base``, then each adapter's replays, then each span question."""
        part = partition(items, self.replay_gated)
        values: list[Any] = [None] * len(items)

        def put(rows: list[int], found: list[Any]) -> None:
            for index, value in zip(rows, found, strict=True):
                values[index] = value

        if part.base:
            put(part.base, base([items[i] for i in part.base]))
        for adapter, rows in part.replays:
            group = [items[i] for i in rows]
            put(
                rows,
                [
                    value
                    for chunk in passes(len(group))
                    for value in self._replay([group[j] for j in chunk], adapter)
                ],
            )
        span_items = [
            item
            for item in (items[i] for i in part.spans)
            if isinstance(item, SpanItem)
        ]
        if span_items:
            put(part.spans, self.spans.answer_batch(span_items))
        return values

    def _replay(self, items: list[Item], adapter: str) -> list[list[float] | None]:
        """One pass of full prompts under the noncausal mask, ``adapter`` on for every row."""
        ids, mask, last = self._padded(items)
        return self._readout(
            items,
            ids,
            mask,
            last,
            None,
            adapter=AdapterGate(adapter),
            noncausal=True,
        )

    def answer(self, item: Any, values: Any) -> dict[str, Any]:
        if isinstance(item, SpanItem):
            return {"type": "noul", "noul": values["noul"]}
        return super().answer(item, values)

    def finish_surface(self, plan: SurfacePlan[Item], results: Any) -> dict[str, Any]:
        return finish_spans(super().finish_surface(plan, results), plan, results)


_MIN_PACKED_ROWS = 2


class GatedDecisions(Vela3D3Model):
    """vela3-lite, -mini and -flash: the base's own batches, each gated row routed to its adapter in one pass.

    A batch with gated rows runs one backbone forward with ``AdapterGate(per_row=...)``
    so each row receives only its own adapter's LoRA delta. When the engine supports
    packed variable-length forwards (``supports_packed``) and a coalesced batch on an
    accelerator carries noncausal text decision and/or span windows, ``run_approximate``
    packs the rows back to back sorted by adapter with ``AdapterGate(token_spans=...)``
    so each active adapter executes once over a contiguous zero-padding slice.
    """

    def coalesced_token_budget(self, lane: str = "text") -> int | None:
        """Trust calibrated ``forward_token_budget`` for packed text batches.

        Short launch-bound requests inflate the linear ``seconds / tokens`` EMA
        and would otherwise collapse the coalesced token budget back down to
        ``MIN_COALESCED_TOKENS``, splitting medium requests into multiple
        backbone forwards even when startup calibration already bounded
        ``max_num_batched_tokens``.
        """
        if (
            lane == "text"
            and getattr(self.engine_model, "supports_packed", False)
            and self.spans.reader._allows_batching()
        ):
            return self.forward_token_budget()
        return super().coalesced_token_budget(lane)

    def run_approximate(self, items: list[Item]) -> list[list[float] | None]:
        """Run mixed decision/span and variable-length text rows in one packed forward when supported."""
        part = partition(items, self.replay_gated)
        if (
            part.replays
            or not getattr(self.engine_model, "noncausal", False)
            or not getattr(self.engine_model, "supports_packed", False)
            or not self.spans.reader._allows_batching()
        ):
            return super().run_approximate(items)
        dec_items = [items[i] for i in part.base]
        if any(
            item.media is not None
            or item.state is not None
            or item.readouts is not None
            for item in dec_items
        ):
            return super().run_approximate(items)
        span_items = [
            item
            for item in (items[i] for i in part.spans)
            if isinstance(item, SpanItem)
        ]
        if len(span_items) != len(part.spans):
            return super().run_approximate(items)

        entries: list[tuple[int, Any, Any, list[int], list[int]]] = []
        for s_idx, s_item in enumerate(span_items):
            for window in s_item.windows:
                if not window.word_offsets:
                    continue
                words = list(window.word_tokens)
                positions = words + [
                    t for a, b in window.option_ranges for t in range(a, b + 1)
                ]
                entries.append((s_idx, window, s_item.route, words, positions))

        total_rows = len(dec_items) + len(entries)
        lengths = [len(it.ids) for it in dec_items] + [len(e[1].ids) for e in entries]
        token_limit = self.forward_token_budget()
        if total_rows >= _MIN_PACKED_ROWS and (
            token_limit is None or sum(lengths) <= token_limit
        ):
            has_both = bool(dec_items and entries)
            has_varlen = max(lengths) > min(lengths)
            if has_both or has_varlen:
                return self._run_packed_unified(
                    items, part, dec_items, span_items, entries
                )
        return super().run_approximate(items)

    def _run_packed_unified(
        self,
        items: list[Item],
        part: Partition,
        dec_items: list[Item],
        span_items: list[SpanItem],
        entries: list[tuple[int, Any, Any, list[int], list[int]]],
    ) -> list[Any]:
        """Pack decision and span rows back-to-back sorted by adapter (zero padding, contiguous LoRA spans)."""
        rows_meta: list[tuple[str | None, Any, bool, int, list[int] | None]] = []
        for idx, item in enumerate(dec_items):
            rows_meta.append((adapter_of(item), item.ids, False, idx, None))
        for entry_idx, (_, window, route, _, positions) in enumerate(entries):
            rows_meta.append((route, window.ids, True, entry_idx, positions))
        # Group identical adapters contiguously so each active adapter runs one slice per layer.
        rows_meta.sort(key=lambda r: (r[0] is not None, r[0] or ""))

        flat_ids: list[int] = []
        lengths: list[int] = []
        dec_query = [0] * len(dec_items)
        span_gather: list[int] = []
        span_slices: dict[int, tuple[int, int]] = {}
        raw_spans: list[tuple[str, int, int]] = []

        tok_offset = 0
        for adapter_name, seq_ids, is_span_row, local_idx, row_positions in rows_meta:
            seq_len = len(seq_ids)
            flat_ids.extend(seq_ids)
            lengths.append(seq_len)
            if adapter_name is not None:
                if (
                    raw_spans
                    and raw_spans[-1][0] == adapter_name
                    and raw_spans[-1][2] == tok_offset
                ):
                    raw_spans[-1] = (
                        adapter_name,
                        raw_spans[-1][1],
                        tok_offset + seq_len,
                    )
                else:
                    raw_spans.append((adapter_name, tok_offset, tok_offset + seq_len))
            if is_span_row:
                assert row_positions is not None
                g_start = len(span_gather)
                span_gather.extend(tok_offset + p for p in row_positions)
                span_slices[local_idx] = (g_start, len(span_gather))
            else:
                dec_query[local_idx] = tok_offset + seq_len - 1
            tok_offset += seq_len

        total_tokens = len(flat_ids)
        query_t = (
            torch.tensor(dec_query, dtype=torch.long)
            if dec_items
            else torch.tensor([total_tokens - 1], dtype=torch.long)
        )
        gather_t = (
            torch.tensor(span_gather, dtype=torch.long) if span_gather else query_t
        )
        gate = AdapterGate(token_spans=tuple(raw_spans)) if raw_spans else None

        paused = yielding.paused()
        started = time.perf_counter()
        output = self.engine_model.forward(
            ForwardBatch(
                input_ids=torch.tensor([flat_ids], dtype=torch.long),
                attention_mask=torch.empty((1, 0), dtype=torch.long),
                gather=gather_t,
                query=query_t,
                lengths=lengths,
                packed=True,
                adapter=gate,
            )
        )

        values: list[Any] = [None] * len(items)
        if dec_items:
            dec_probs = self._probabilities(dec_items, output.query)
            for index, val in zip(part.base, dec_probs, strict=True):
                values[index] = val

        if span_items:
            per_item_windows: list[list[Any]] = [[] for _ in span_items]
            per_item_scores: list[list[np.ndarray]] = [[] for _ in span_items]
            reader = self.spans.reader
            for entry_idx, (s_idx, window, route, words, _) in enumerate(entries):
                g_start, g_end = span_slices[entry_idx]
                states = output.gathered[g_start:g_end]
                per_item_windows[s_idx].append(window)
                per_item_scores[s_idx].append(
                    reader._score_window(route, window, words, states)
                )
            for index, s_item, w_list, s_list in zip(
                part.spans, span_items, per_item_windows, per_item_scores, strict=True
            ):
                values[index] = span_answer(
                    s_item, *combine_spans(w_list, s_list, len(s_item.names))
                )

        seconds = time.perf_counter() - started - (yielding.paused() - paused)
        if total_tokens > 0 and seconds > 0:
            sample = seconds / total_tokens
            self._token_seconds["text"] += COST_SMOOTHING * (
                sample - self._token_seconds["text"]
            )
        return values

    def _packs(self, items: list[Item]) -> bool:
        if any(adapter_of(item) is not None for item in items):
            return False
        return super()._packs(items)

    def _readout(
        self,
        items: list[Item],
        ids: torch.Tensor,
        mask: torch.Tensor,
        last: torch.Tensor,
        images: ImageInputs | None,
        states: list[int] | None = None,
        packed: bool = False,
        adapter: AdapterGate | None = None,
        noncausal: bool = False,
    ) -> list[list[float] | None]:
        """The base's readout, routing each row to its gated adapter in one pass; a caller gate runs as set."""
        adapters = [adapter_of(item) for item in items]
        order = Gates.pass_order(adapters)
        if not order or adapter is not None or noncausal:
            return super()._readout(
                items, ids, mask, last, images, states, packed, adapter, noncausal
            )
        if images is not None or packed:
            raise RuntimeError("rows with a gated adapter run text-only and unpacked")
        return super()._readout(
            items,
            ids,
            mask,
            last,
            None,
            states,
            adapter=AdapterGate(per_row=tuple(adapters)),
        )


# Question types d3-turbo answers alone (``system_one`` of the released runtime): a request with one runs adapters off.
# A tuple, so a question whose type is a list or an object is looked up by equality and fails alone as invalid.
BASE_ONLY_TYPES = ("box", "track")


class TurboDecisions(Vela3D3Model, StateOnceModel):
    """vela3-turbo: d3-turbo's state-once answers, then the gated rows again with their adapter on.

    A request's questions run through the base's state-once path with every
    adapter off, the answers plain d3-turbo gives. Each gated question is then
    planned again as a replay row: its full prompt (the same token IDs) under
    the noncausal full-attention mask with its adapter on for the whole pass
    (``decisions.attention`` ``noncausal``), in request order, ``BATCH_SIZE``
    rows per pass, one adapter per pass. A replay comes after the state-once
    rows, so its answer replaces the base's, and its tokens count in
    ``usage.input_tokens``. Requests with images, videos or Box / track
    questions take the base alone.
    """

    replay_gated = True
    # Its replay passes are row-count-bounded (``BATCH_SIZE`` per pass), not
    # token-bounded, so the batcher must not hand it packed over-budget rows:
    # the base's branched forwards may split them, its replays cannot.
    splits_forwards: ClassVar[bool] = False

    def _decisions(
        self, state: Any, questions: dict[str, Any], scan: int | None
    ) -> RequestPlan[Item]:
        plan = self._base_plan(state, questions, scan)
        if any(
            isinstance(q, dict) and q.get("type") in BASE_ONLY_TYPES
            for q in questions.values()
        ):
            return plan
        assigned = self.gates.assign(questions)
        replay_items = [
            with_adapter(item, assigned[item.question_id], state=None, cost=None)
            for item in plan.items
            if item.question_id in assigned
            and item.media is None
            and item.readouts is None
        ]
        if not replay_items:
            return plan
        return replace(
            plan,
            items=[*plan.items, *replay_items],
            input_tokens=plan.input_tokens
            + sum(len(item.ids) for item in replay_items),
        )

    def run_shared(
        self, items: list[Item], shared_prefix: int
    ) -> list[list[float] | None]:
        base = super().run_shared
        return self._run_partition(items, lambda group: base(group, shared_prefix))
