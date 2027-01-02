"""Host-only MOBIUS text planning. Keep fresh forwards intact when the transport allows."""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Generator, Hashable, Iterator
from dataclasses import dataclass, replace
from functools import partial

from ...errors import PackageError
from ...execution.coordinator import ReservationError, Work
from ...execution.payload import Rows, RowValue
from ...execution.protocol import (
    FP32_BYTES,
    MAX_PAYLOAD,
    MAX_ROWS,
    Access,
    ProtocolError,
    RankStep,
    Words,
)
from ...execution.steps import Step
from ...plugins.base import BranchBatch, VerifiedPackage
from ...plugins.execution import BatchInput
from . import planning
from .bases import BASES, QuestionList
from .family import (
    RUN_TOKENS,
    MobiusItem,
    MobiusPackage,
    MobiusSurface,
    PlannedExtension,
    model_info,
)
from .prompt import PromptEncoder
from .runner import Read
from .tp_codec import encode, group, payload_bytes, resume, validate_retry
from .tp_readout import restore, validate_rows
from .tp_weights import TextPackage, validate_metadata


class TextFrontend(MobiusSurface):
    """Render and decode requests without keeping a local engine or device tensors."""

    # Sharing the prefix between questions belongs to the step planner, not a
    # second shared-prefix forward at the scheduler boundary.
    shared_context_default = False
    merges_shared_batches = False
    image_unavailable_reason = "MOBIUS tensor parallel execution supports text only"

    def __init__(
        self, verified: VerifiedPackage, package: TextPackage, max_forward_tokens: int
    ) -> None:
        package.validate()
        if verified.model_sha256 != package.model_sha256:
            raise PackageError("MOBIUS frontend and worker package differ")
        if type(max_forward_tokens) is not int or max_forward_tokens < 1:
            raise ValueError("expected a positive forward token limit")
        self.package = package
        self.limit = max_forward_tokens
        details: MobiusPackage = verified.details["package"]
        base = BASES[details.decision["base_family"]]
        layers = int(package.config["num_hidden_layers"])
        extensions = {
            p.kind: PlannedExtension(p, layers - p.fork if p.fork else None)
            for p in package.extensions
        }
        if base.segments or any(p.design for p in package.extensions):
            raise PackageError("MOBIUS text TP requires a branch checkpoint")
        encoder = base.encoder(details.root, details.decision["codes"])
        # The frontend reopens the tokenizer after weight planning. Checking
        # code IDs alone would not detect changes to the input vocabulary.
        validate_metadata(details)
        if encoder.code_ids() != list(details.decision["code_token_ids"]):
            raise PackageError("MOBIUS code token IDs differ from the tokenizer")
        controls = frozenset[str]()
        if base.refuses_control_tokens:
            if not isinstance(encoder, PromptEncoder):
                raise PackageError("expected a Muse prompt encoder")
            tokens = encoder.tokenizer.get_added_tokens_decoder()
            controls = frozenset(t.content for t in tokens.values())
        super().__init__(
            model_info(
                verified,
                tuple(extensions),
                package.parameters,
                "bf16/fp32-readout",
                False,
            ),
            encoder,
            controls,
            extensions=extensions,
            question_list=QuestionList.of(
                details.decision.get("question_list"), base.always_lists
            ),
            lists_lines=base.always_lists,
        )

    def forward_token_budget(self) -> int:
        return self.limit

    def run(self, items: list[MobiusItem]) -> list[Read]:
        raise RuntimeError("the MOBIUS text frontend requires its worker group")


def frontend(
    verified: VerifiedPackage, package: TextPackage, max_forward_tokens: int
) -> TextFrontend:
    return TextFrontend(verified, package, max_forward_tokens)


def decode(
    model: TextFrontend, items: list[MobiusItem], rows: list[RowValue]
) -> list[Read]:
    return restore(model.package.temperatures, items, rows)


@dataclass(frozen=True)
class _Part:
    slots: Words
    width: int
    forward: int = 0


def _split(items: list[MobiusItem], slots: Words, limit: int) -> Iterator[_Part]:
    """Bound both a full cache replay and the padded reply before dispatch."""
    state = items[slots[0]].state
    prefix, positions = len(state.ids), len(state.reads)

    def fits(rows: int, tokens: int, width: int) -> bool:
        return (
            rows <= MAX_ROWS
            and tokens <= limit
            and payload_bytes(tokens, positions, rows) <= MAX_PAYLOAD
            and rows * width * FP32_BYTES <= MAX_PAYLOAD
        )

    start = width = 0
    units = prefix
    for k, slot in enumerate(slots):
        item = items[slot]
        cost = len(item.block)
        size = len(item.keys) + (positions if item.pointer else 0)
        if not fits(1, prefix + cost, size):
            raise ReservationError(
                "MOBIUS branch exceeds the token or transport limit", exceeds_limit=True
            )
        if k > start and not fits(k + 1 - start, units + cost, max(width, size)):
            yield _Part(slots[start:k], width)
            start, units, width = k, prefix, 0
        width = max(width, size)
        units += cost
    yield _Part(slots[start:], width)


def _parts(model: TextFrontend, items: list[MobiusItem]) -> Iterator[_Part]:
    if any(
        item.preamble or item.state.media or item.readouts or item.codes
        for item in items
    ):
        raise ReservationError("unsupported MOBIUS branch layout", exceeds_limit=True)
    split = planning.context_split(
        items, min(model.limit, RUN_TOKENS), supports_segments=False
    )
    forwards = planning.forwards(
        items,
        split or [(list(range(len(items))), 0)],
        segmented=False,
        supports_segments=False,
    )
    for index, forward in enumerate(forwards):
        if not isinstance(forward, planning.Branches):
            raise ValueError("MOBIUS text TP requires branches")
        slots = forward.slots()
        # Owners are consecutive by construction in planning._branches. Keep
        # their real slots even when the scheduler interleaved two requests.
        for _, members in itertools.groupby(
            zip(forward.batch.owners, slots, strict=True), key=lambda pair: pair[0]
        ):
            for part in _split(items, tuple(i for _, i in members), model.limit):
                yield replace(part, forward=index)


def _encode(
    model: TextFrontend, items: list[MobiusItem], part: _Part
) -> tuple[RankStep, tuple[planning.Readout, ...]]:
    slots = part.slots
    state = items[slots[0]].state
    reads = tuple(planning.readout(i, items[i]) for i in slots)
    data = BranchBatch(
        [list(state.ids)],
        [items[i].block for i in slots],
        [0] * len(slots),
        adapters=[items[i].adapter for i in slots],
        forks=[state.fork],
        state_reads=[state.reads or None],
    )
    full = encode(model.package, data, reads, part.width)
    return full, reads


def _fresh(
    model: TextFrontend, size: int, items: list[MobiusItem], parts: list[_Part]
) -> Step[Work] | None:
    encoded = [_encode(model, items, part) for part in parts]
    frame = group([step for step, _ in encoded])
    if frame.units > model.limit or not frame.fits_frame(frame.rows):
        return None

    def validate(rows: Rows) -> None:
        at = 0
        for _, reads in encoded:
            count = len(items[reads[0].slot].state.reads)
            validate_rows(reads, count, frame.width, rows[at : at + len(reads)])
            at += len(reads)
        if at != len(rows):
            raise ProtocolError("unexpected extra MOBIUS rows")

    return Step(Work((frame,) * size, validate=validate), frame.rows)


def plan(
    model: TextFrontend,
    size: int,
    batch: BatchInput[MobiusItem],
    *,
    pack_fresh: bool = False,
) -> Generator[Step[Work], int | None, None]:
    """Scope every key, version and last use to one executor.run call."""
    items = batch.items
    parts = list(_parts(model, items))
    remaining = Counter(items[p.slots[0]].state.key for p in parts)
    # Preserve GEMM geometry only for an original independent forward.
    # A state spanning steps still uses the normal versioned protocol.
    if (
        pack_fresh
        and len(parts) > 1
        and len(remaining) == len(parts)
        and parts[0].forward == parts[-1].forward
    ):
        fresh = _fresh(model, size, items, parts)
        if fresh is not None:
            if (yield fresh) is not None:
                raise ProtocolError("unexpected MOBIUS group feedback")
            return
    keys = {key: i for i, key in enumerate(remaining, 1)}
    versions: dict[Hashable, int] = {}
    for part in parts:
        slots = part.slots
        state = items[slots[0]].state
        identity = state.key
        key = keys[identity]
        remaining[identity] -= 1
        more = bool(remaining[identity])
        version = versions.get(identity, 0)
        full, reads = _encode(model, items, part)
        fallback = None
        probe: Words = ()
        if version:
            access = Access.READ if more else Access.RELEASE
            step, probe = resume(full, access, key, version)
            if more:
                full = replace(full, access=Access.SAVE, key=key, version=version + 1)
            fallback = (full,) * size
        elif more:
            step = replace(full, access=Access.SAVE, key=key, version=1)
        else:
            step = full
        work = Work(
            (step,) * size,
            fallback,
            validate=partial(validate_rows, reads, len(state.reads), part.width),
            validate_retry=partial(validate_retry, model.package),
            probe=probe,
        )
        saved = yield Step(work, slots)
        if saved is not None:
            if not more or saved != version + 1:
                raise ProtocolError("unexpected MOBIUS state version")
            versions[identity] = saved
        elif more and not version:
            raise ProtocolError("missing MOBIUS state version")
