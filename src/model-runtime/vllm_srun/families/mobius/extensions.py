"""MOBIUS extension packages (``extensions/<name>/``, format ``d4-ext/1``), read as the release's remote code reads them.

A package holds ``extension.json`` (its type, the adapter's rank, alpha and
fork depth, the core it was trained on, its tensors' digests, the readout
temperature and the span decode), ``adapter.safetensors`` (FP32 LoRA factors
``text.<module>.lora_a`` / ``.lora_b`` on the decoder projections) and
``heads.safetensors`` (an FP32 copy of the code readout and a low-rank
pointer over state tokens). As ``modeling_mobius`` and ``mobius_ext_serve``
do:

- each question becomes core-type branches (``mobius_ext_release.branches``):
  extract one noul, verify a noul and an ``unsupported`` label branch,
  relation one choice over the package's relation types;
- the branches are rendered with no header (the core questions' header
  belongs to the core's state) over the extensions' state: the request's
  state itself when it shows no image, else its state text; only their rows
  run the package's adapter, so that state reads the backbone alone and every
  unforked extension of a request shares one encoding of it;
- each branch reads its last token through the package's readout (the base's
  logit transform, then the package's temperature); a pointer branch also
  scores every state-text token against it, and the release's functions
  decode spans and values from those scores.

A package of format ``d4-ext/2``, on a base that runs segments, says itself
where its rows stand (``extension_layout.py``); its heads, questions, decoding
and answers are the same.

Box and track packages (``mobius_ext_boxes``) read images instead: their
branches read a state of their own, the request's image or a window of a
video's frames, and a box branch reads its four edges, each over the first
128 codes of the package's readout (``family._box_plan``). A ``d4-ext/2`` box
continues from the core's own read of the image, and a ``d4-ext/2`` track
reads every moment of a window in one block (``family._video_reads``).
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections import defaultdict
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from ...errors import PackageError
from . import mobius_box_release as BX
from . import mobius_boxes as boxes
from . import mobius_ext_release as R
from . import mobius_values
from .extension_layout import FORMAT as SEGMENTED_FORMAT
from .extension_layout import POINTING, Design, Units, place
from .places import sentences, settle
from .prompt import describe, options

if TYPE_CHECKING:
    from .bases import Encoder

FORMAT = "d4-ext/1"
# The types this runtime answers through a package; a package of another type is left unloaded.
SERVED = ("extract", "verify", "relation", "span", "box", "track")
# The types that read images: their branches read a state of their own (``mobius_ext_boxes``).
BOXES = ("box", "track")
# A box or track package's layout, as the vendored ``mobius_ext_boxes`` and ``mobius_boxes`` read it.
LAYOUT = {
    "bins": boxes.BINS,
    "edges": list(boxes.EDGES),
    "window_frames": BX.WINDOW_FRAMES,
    "pair": BX.PAIR,
    "rates": list(BX.RATES),
    "box_pixels": BX.BOX_PIXELS,
    "frame_pixels": BX.FRAME_PIXELS,
}
# The release core every package is trained on (``modeling_mobius.CORE_FINGERPRINT``).
CORE_FINGERPRINT = "4c11d0e0854c98253ac1c1acaa4fcb3ff93b1ad0cb3eb946ca7728d328e90329"
ADAPTER_PREFIX = "text."
FILES = ("extension.json", "adapter.safetensors", "heads.safetensors")
HEADS = ("readout.weight", "pointer.U", "pointer.V", "pointer.s", "pointer.b")
# ``mobius_ext_serve.predict_request``'s threshold: span and value decoding without a package decode.
THRESHOLD = 0.5
# What a verify package's ``returns`` may say of its marks (``predictions``); without one the first.
RETURNS = ("as_marked", "consistent")
# A box calibration knot: [raw, calibrated].
KNOT_SIZE = 2
NEG_INF = -1e9


@dataclass(frozen=True)
class Package:
    """One loaded extension package."""

    name: str
    kind: str
    root: Path
    spec: dict[str, Any]
    design: Design | None = None

    @property
    def adapter(self) -> str | None:
        """The adapter's name in the engine. Packages of ``d4-ext/2`` that hold one adapter hold one digest of it."""
        name = self.spec.get("adapter")
        if name is None:
            return None
        if self.design is None:
            return str(name)
        return f"{name}-{str(self.spec.get('adapter_sha256'))[:16]}"

    @property
    def fork(self) -> int:
        return int(self.spec.get("fork_k") or 0)

    @property
    def read_key(self) -> Hashable:
        """What two packages must agree on to share a read of their own; a package without one shares no header."""
        if self.design is None or not self.design.fork:
            return self.kind
        return (self.adapter, self.design)

    def files(self) -> list[str]:
        """The package's files, relative to the model package."""
        names = ["extension.json", "heads.safetensors"]
        if self.adapter is not None:
            names.append("adapter.safetensors")
        return [f"extensions/{self.name}/{name}" for name in sorted(names)]


def tensors_sha256(path: Path) -> str:
    """``mobius_ext_package._tensors_sha`` of a safetensors file: each tensor's name, then its raw bytes, in name order."""
    with open(path, "rb") as handle:
        (size,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(size))
        start = 8 + size
        digest = hashlib.sha256()
        for name in sorted(k for k in header if k != "__metadata__"):
            begin, end = header[name]["data_offsets"]
            digest.update(name.encode())
            handle.seek(start + begin)
            remaining = end - begin
            while remaining:
                chunk = handle.read(min(remaining, 64 << 20))
                if not chunk:
                    raise PackageError(f"{path.name} ends inside tensor {name}")
                digest.update(chunk)
                remaining -= len(chunk)
    return digest.hexdigest()


def read(
    root: Path,
    layers: int,
    core: str | None = CORE_FINGERPRINT,
    segmented: bool = False,
) -> dict[str, Package]:
    """The packages under ``root/extensions`` whose type this runtime serves, checked as
    ``mobius_ext_package.load`` checks them, and their tensors against ``extension.json``'s digests. ``core`` is
    the fingerprint of the core they must have been trained on; ``segmented`` says whether they are ``d4-ext/2``
    packages.
    """
    wanted = SEGMENTED_FORMAT if segmented else FORMAT
    base = root / "extensions"
    if not base.is_dir():
        return {}
    found: dict[str, Package] = {}
    adapters: dict[str, str] = {}
    for folder in sorted(p for p in base.iterdir() if (p / "extension.json").is_file()):
        name = folder.name
        try:
            spec = json.loads((folder / "extension.json").read_text())
        except (OSError, ValueError) as exc:
            raise PackageError(f"extensions/{name}/extension.json is not JSON") from exc
        if not isinstance(spec, dict) or spec.get("format") != wanted:
            raise PackageError(f"extensions/{name} is not a {wanted} package")
        kind = spec.get("type")
        if kind not in SERVED:
            continue
        if core is None or spec.get("core_fingerprint") != core:
            raise PackageError(f"extensions/{name} was trained on another core")
        design = Design.of(name, spec, layers) if segmented else None
        package = Package(name, str(kind), folder, spec, design)
        if not 0 <= package.fork <= layers:
            raise PackageError(
                f"extensions/{name}: fork_k {package.fork} is not 0 to {layers}"
            )
        if design is None and package.fork and kind not in ("span", "extract"):
            raise PackageError(
                f"extensions/{name}: only span and extract packages fork"
            )
        options = spec.get("adapter_spec")
        if (
            design is None
            and isinstance(options, dict)
            and int(options.get("fork") or 0) != package.fork
        ):
            raise PackageError(
                f"extensions/{name}: fork_k {package.fork} is not its adapter's fork"
            )
        if tensors_sha256(folder / "heads.safetensors") != spec.get("heads_sha256"):
            raise PackageError(
                f"extensions/{name}/heads.safetensors differs from its heads_sha256"
            )
        adapter = package.adapter
        if adapter is not None:
            options = spec.get("adapter_spec")
            if not isinstance(options, dict) or not all(
                isinstance(options.get(k), (int, float))
                and not isinstance(options.get(k), bool)
                for k in ("rank", "alpha")
            ):
                raise PackageError(
                    f"extensions/{name}: adapter_spec needs rank and alpha"
                )
            digest = tensors_sha256(folder / "adapter.safetensors")
            if digest != spec.get("adapter_sha256"):
                raise PackageError(
                    f"extensions/{name}/adapter.safetensors differs from its adapter_sha256"
                )
            if adapters.setdefault(adapter, digest) != digest:
                raise PackageError(
                    f"extensions/{name}: adapter {adapter!r} differs from the copy already loaded"
                )
        if kind == "relation" and not spec.get("relations"):
            raise PackageError(
                f"extensions/{name}: a relation package lists its relation types"
            )
        if kind in BOXES:
            _check_boxes(name, spec)
        if spec.get("returns", RETURNS[0]) not in RETURNS:
            raise PackageError(
                f"extensions/{name}: its returns is not one of {RETURNS}"
            )
        found[name] = package
    kinds = [p.kind for p in found.values()]
    if len(set(kinds)) != len(kinds):
        raise PackageError("two extension packages answer the same type")
    return found


def _check_boxes(name: str, spec: Mapping[str, Any]) -> None:
    """A box or track package's layout is the one this runtime reads, and its calibration knots are pairs."""
    layout = spec.get("layout")
    if spec.get("format") == FORMAT and layout is not None and layout != LAYOUT:
        raise PackageError(
            f"extensions/{name}: its layout is not the release's ({LAYOUT})"
        )
    knots = spec.get("box_calibration")
    if knots is not None and not (
        isinstance(knots, list)
        and all(
            isinstance(knot, list)
            and len(knot) == KNOT_SIZE
            and all(isinstance(v, (int, float)) for v in knot)
            for knot in knots
        )
    ):
        raise PackageError(
            f"extensions/{name}: box_calibration is a list of [raw, calibrated] knots"
        )


class Heads:
    """A package's heads on the model's device: its FP32 readout behind the base's logit transform and its
    temperature (``mobius_ext_package.Tempered``), and its pointer (``mobius_ext_adapter.LowRankPointer``), which a
    box or track package does not read (``points``).
    """

    def __init__(
        self,
        tensors: Mapping[str, torch.Tensor],
        multiplier: float,
        softcap: float | None,
        temperature: float | None,
        device: torch.device,
        points: bool = True,
    ) -> None:
        missing = [k for k in (HEADS if points else HEADS[:1]) if k not in tensors]
        if missing:
            raise PackageError(f"the heads hold no {missing[0]}")
        self.readout = tensors["readout.weight"].float().to(device)
        if points:
            self.U = tensors["pointer.U"].float().to(device)
            self.V = tensors["pointer.V"].float().to(device)
            self.s = tensors["pointer.s"].float().to(device)
            self.b = tensors["pointer.b"].float().to(device)
            hidden = self.readout.shape[1]
            if self.U.shape[0] != hidden or self.V.shape != self.U.shape:
                raise PackageError("the pointer's factors do not fit the readout")
        self.multiplier = multiplier
        self.softcap = softcap
        if temperature is not None and not (
            math.isfinite(temperature) and temperature > 0
        ):
            raise PackageError(
                f"an extension temperature must be positive, got {temperature!r}"
            )
        self.temperature = temperature

    def probabilities(self, last: torch.Tensor, count: int) -> list[float]:
        """One branch's option probabilities: ``softmax(readout(last)[:count])`` in FP32, as the release reads them."""
        with torch.inference_mode():
            logits = torch.nn.functional.linear(last[None].float(), self.readout)
            if self.multiplier != 1.0:
                logits = logits * self.multiplier
            if self.softcap:
                logits = torch.tanh(logits / self.softcap) * self.softcap
            if self.temperature is not None:
                logits = logits / self.temperature
            valid = torch.arange(logits.shape[1], device=logits.device)[None] < count
            logits = logits.masked_fill(~valid, NEG_INF)
            out: list[float] = torch.softmax(logits[0, :count].float(), -1).tolist()
        return out

    def read(self, rows: torch.Tensor, counts: Sequence[int]) -> torch.Tensor:
        """The softmax of each row's readout over its own first codes, in FP32 on the host: ``probabilities`` and
        ``distributions`` of many branches in one product and one copy; the codes past a row's own are 0.
        """
        with torch.inference_mode():
            logits = torch.nn.functional.linear(rows.float(), self.readout)
            if self.multiplier != 1.0:
                logits = logits * self.multiplier
            if self.softcap:
                logits = torch.tanh(logits / self.softcap) * self.softcap
            if self.temperature is not None:
                logits = logits / self.temperature
            own = torch.tensor(list(counts), device=logits.device)[:, None]
            codes = torch.arange(logits.shape[1], device=logits.device)[None]
            return torch.softmax(
                logits.masked_fill(codes >= own, float("-inf")), -1
            ).cpu()

    def points(self, states: torch.Tensor, lasts: torch.Tensor) -> list[list[float]]:
        """``pointer`` of every branch of ``lasts`` ``[branches, hidden]`` over the same state-text tokens."""
        with torch.inference_mode():
            h = torch.nn.functional.normalize(states.float(), dim=-1) @ self.U
            q = torch.nn.functional.normalize(lasts.float(), dim=-1) @ self.V
            scores = self.s[0] * (q @ h.T) / math.sqrt(self.U.shape[1]) + self.b[0]
            out: list[list[float]] = torch.sigmoid(scores).cpu().tolist()
        return out

    def distributions(
        self, rows: torch.Tensor, counts: Sequence[int]
    ) -> list[torch.Tensor]:
        """A box branch's readouts (``mobius_ext_boxes.ext_probs``): each row's softmax over its own first codes,
        the rows read through the readout together, in FP32."""
        with torch.inference_mode():
            logits = torch.nn.functional.linear(rows.float(), self.readout)
            if self.multiplier != 1.0:
                logits = logits * self.multiplier
            if self.softcap:
                logits = torch.tanh(logits / self.softcap) * self.softcap
            if self.temperature is not None:
                logits = logits / self.temperature
            return [
                torch.softmax(logits[j, :count], -1).cpu()
                for j, count in enumerate(counts)
            ]

    def pointer(self, states: torch.Tensor, last: torch.Tensor) -> list[float]:
        """p(inside a span) of each state-text token, scored against one branch's last hidden state."""
        with torch.inference_mode():
            h = torch.nn.functional.normalize(states.float(), dim=-1)
            q = torch.nn.functional.normalize(
                last.float().expand(states.shape[0], -1), dim=-1
            )
            scores = (
                self.s[0]
                * ((h @ self.U) * (q @ self.V)).sum(-1)
                / math.sqrt(self.U.shape[1])
                + self.b[0]
            )
            out: list[float] = torch.sigmoid(scores).tolist()
        return out


def question(
    kind: str,
    asked: Mapping[str, Any],
    roles: Callable[[str], list[str]],
    spec: Mapping[str, Any],
) -> dict[str, Any] | str:
    """A question in the fields its package reads, or why it cannot be read (``modeling_mobius._ext_question``)."""
    if kind == "extract":
        return {
            k: v
            for k, v in asked.items()
            if k in ("type", "instructions", "value", "locale")
        }
    if kind == "verify":
        target = (roles("answer") or ["answer"])[0]
        return {
            "type": "verify",
            "target": target,
            "evidence": roles("context") or ["context"],
            "threshold": asked.get("threshold", 0.5),
        }
    if kind == "span":
        return {
            "type": "span",
            "instructions": asked.get("instructions"),
            "criteria": asked["criteria"],
            # A package with a design of its own may say how likely a label must be.
            "threshold": span_gate(
                asked, spec.get("decode") if spec.get("design") else None
            ),
        }
    if kind == "relation":
        types = spec.get("relations")
        if not types:
            return "this load's relation package lists no relation types"
        named = [t if isinstance(t, dict) else {"name": t} for t in types]

        def mention(m: Any) -> dict[str, Any]:
            return m if isinstance(m, dict) else {"text": str(m)}

        return {
            "type": "relation",
            "head": mention(asked["head"]),
            "tail": mention(asked["tail"]),
            "criteria": {t["name"]: t.get("description") for t in named},
        }
    return f"no reader for {kind} questions"


@dataclass
class StateText:
    """The extensions' state of one request as the pointer reads it (``mobius_ext_encode.ExtRequest``'s fields)."""

    body: str
    span_pos: list[int] = field(default_factory=list)
    span_chars: list[tuple[int, int]] = field(default_factory=list)
    unit_of: list[int] = field(default_factory=list)
    unit_first: list[int] = field(default_factory=list)


@dataclass
class Branch:
    """One extension branch: its question, its row and how its read is decoded."""

    item: int
    kind: str
    label: str | None
    question: dict[str, Any]
    block: list[int]
    count: int
    pointer: bool


@dataclass
class Encoded:
    """One type's questions of a request, encoded as ``mobius_ext_encode.encode`` encodes them (no header), and
    the state they read."""

    branches: list[Branch]
    state_ids: tuple[int, ...]
    text: StateText
    state: Any = None
    # How the pointer's probabilities, one per word unit, reach the text's tokens; None: it reads every token.
    units: Units | None = None
    # What stands between the state and the branches, once for all of them (``extension_layout.py``).
    preamble: tuple[int, ...] = ()


def plan_of(
    state: Any, items: Sequence[dict[str, Any]]
) -> list[tuple[int, str, str | None, dict[str, Any]]]:
    """(item index, kind, label, branch question) of every branch, in ``mobius_ext_score.branch_plan``'s order."""
    out = []
    for index, asked in enumerate(items):
        kind = asked["type"]
        made = R.branches(asked, None, state)
        kinds: Sequence[tuple[str, str | None]]
        if kind == "extract":
            kinds = [("found", None)] * len(made)
        elif kind == "span":
            kinds = [("label", name) for name, _ in R.span_labels(asked)][: len(made)]
        elif kind == "verify":
            kinds = [("supported", None), ("unsupported", None)][: len(made)]
        else:
            kinds = [("pair", None)] * len(made)
        for (branch_kind, label), branch in zip(kinds, made, strict=True):
            out.append((index, branch_kind, label, branch["question"]))
    return out


def encode(
    encoder: Encoder,
    state: Any,
    items: Sequence[dict[str, Any]],
    word_targets: bool = False,
) -> Encoded:
    """Rows of one type's questions over ``state`` (the extensions' state), with no header; the state-text
    tokens' positions and character ranges when a branch points (``mobius_spans.state_token_offsets``).
    """
    body = describe(state) if state not in (None, "") else "(empty)"
    planned = plan_of(state, items)
    if not planned:
        raise ValueError("a request needs at least one question")
    rows = encoder.rows(body, [asked for *_, asked in planned], [])
    head = rows.state
    branches: list[Branch] = []
    for (index, kind, label, asked), block in zip(planned, rows.blocks, strict=True):
        qtype = items[index]["type"]
        pointer = qtype in ("extract", "span") or (
            qtype == "verify" and kind == "unsupported"
        )
        branches.append(
            Branch(index, kind, label, asked, block, len(option_keys(asked)), pointer)
        )
    text = StateText(body)
    if any(b.pointer for b in branches):
        for i, a, b in encoder.state_spans(body, branches[0].question):
            if i < len(head):
                text.span_pos.append(i)
                text.span_chars.append((a, b))
        if word_targets:
            text.unit_of, text.unit_first = R.word_units(text.body, text.span_chars)
    return Encoded(branches, head, text, state)


def segments(
    encoder: Any,
    package: Package,
    state: Any,
    items: Sequence[dict[str, Any]],
    core: Sequence[dict[str, Any]],
    listed: Sequence[dict[str, Any]],
) -> Encoded:
    """``encode`` for a package that says where its rows stand (``extension_layout.place``); ``encoder`` is the
    layout's, ``core`` the core questions of the state it continues from and ``listed`` its own read's header.
    """
    design = package.design
    assert design is not None
    plan = plan_of(state, items)
    placed = place(
        encoder,
        state,
        [asked for *_, asked in plan],
        design,
        core=core,
        listed=listed,
        target=items[0].get("target"),
        points=package.kind in POINTING,
    )
    branches = [
        Branch(
            index,
            kind,
            label,
            asked,
            list(block),
            len(option_keys(asked)),
            kind in ("found", "label", "unsupported"),
        )
        for (index, kind, label, asked), block in zip(plan, placed.blocks, strict=True)
    ]
    units = placed.units
    text = StateText(units.body, units.rows, units.chars)
    return Encoded(branches, placed.state, text, state, units, placed.preamble)


def option_keys(question: Mapping[str, Any]) -> list[str]:
    """A branch question's answer keys, in code order."""
    keys, _ = options(dict(question))
    return keys


def span_gate(asked: Mapping[str, Any], decode: Mapping[str, Any] | None) -> float:
    """How likely a label must be for its mentions to count: the question's ``threshold``, else the package's."""
    own = (decode or {}).get("gate")
    return float(asked.get("threshold", THRESHOLD if own is None else own))


def predictions(
    kind: str,
    items: Sequence[dict[str, Any]],
    encoded: Encoded,
    reads: Sequence[tuple[list[float], list[float] | None]],
    decode: Mapping[str, Any] | None,
    returns: str = RETURNS[0],
    gates: bool = False,
) -> dict[int, dict[str, Any]]:
    """Each question's prediction from its branches' reads, as ``mobius_ext_serve.predict_request`` builds it; a
    ``d4-ext/2`` package's spans at their places in an object state (``places.py``).

    A verify's two branches may disagree. With ``returns`` ``as_marked`` its marks count where the marking branch
    finds any at all; with ``consistent`` its decision rules: no marks where it supports the part, else whatever the
    decode marks, and if that is nothing the sentence that holds the word it doubts most.

    ``gates``: a span question's own ``threshold`` replaces the package's (``span_gate``).
    """
    consistent = returns == "consistent"
    rec = dict(decode or {})
    high, low = rec.get("high", THRESHOLD), rec.get("low", THRESHOLD)
    span_cfg = {**rec, "high": high, "low": low}
    text = encoded.text
    preds: dict[int, dict[str, Any]] = defaultdict(dict)
    for branch, (p, tokens) in zip(encoded.branches, reads, strict=True):
        tok_p = tokens
        if tok_p is not None and encoded.units is not None:
            tok_p = encoded.units.spread(tok_p)
        elif tok_p is not None and text.unit_first:
            tok_p = [
                tok_p[text.unit_first[u]] if u >= 0 else tok_p[j]
                for j, u in enumerate(text.unit_of)
            ]
        d = preds[branch.item]
        if branch.kind == "found":
            d["p_found"] = p[1]
            d.update(
                R._value(R.SP, mobius_values, tok_p, text, items[branch.item], low, rec)
            )
        elif branch.kind == "label":
            d.setdefault("labels", {})[branch.label] = {"p": p[1], "spans": []}
            if tok_p:
                d.setdefault("_probs", {})[branch.label] = tok_p
        elif branch.kind == "supported":
            d["p_supported"] = p[1]
        elif branch.kind == "unsupported":
            d["p_unsupported_spans"] = p[1]
            on = tok_p and (consistent or p[1] >= THRESHOLD)
            if tok_p and consistent:
                d["_doubted"] = max(range(len(tok_p)), key=tok_p.__getitem__)
            d["spans"] = (
                R.in_target(
                    R._spans(R.SP, tok_p, text, high, low),
                    encoded.state,
                    items[branch.item],
                    text.body,
                )
                if on
                else []
            )
        else:
            d["probs"] = dict(
                zip(list(items[branch.item]["criteria"]), p, strict=False)
            )
    out = {}
    for index, d in preds.items():
        probs = d.pop("_probs", None)
        if probs:
            present = {lab: v["p"] for lab, v in d["labels"].items()}
            gate = {"gate": span_gate(items[index], span_cfg)} if gates else {}
            cfg = {**span_cfg, **gate}
            for lab, spans in R.span_decode(text, probs, present, cfg).items():
                d["labels"][lab]["spans"] = spans
        out[index] = d
    if encoded.units is not None:
        settle(out, items, encoded.state, text.body)
    if consistent:
        for index, d in out.items():
            _agree(d, items[index], encoded)
    return out


def _agree(d: dict[str, Any], asked: Mapping[str, Any], encoded: Encoded) -> None:
    """A verify's marks as its decision has them (``predictions``: ``consistent``)."""
    doubted = d.pop("_doubted", None)
    if d.get("p_supported", 1.0) >= asked.get("threshold", THRESHOLD):
        d["spans"] = []
    elif not d.get("spans") and doubted is not None:
        start, end = encoded.text.span_chars[doubted]
        state, target = encoded.state, asked.get("target", "answer")
        part = state[target] if isinstance(state, Mapping) else state
        held = (
            [a, b]
            for a, b in R.target_offsets(state, target, sentences(part))
            if start < b and a < end
        )
        d["spans"] = [next(held, [start, end])]


def span_part(
    spans: list[dict[str, Any]], question: Mapping[str, Any], prepared: Any, state: Any
) -> list[dict[str, Any]]:
    """A span question's spans inside the strings it reads (``modeling_mobius.MobiusModel._span_part``)."""
    kept: list[dict[str, Any]] = R._span_part(spans, dict(question), prepared, state)
    return kept


def answers(
    kind: str,
    items: Sequence[dict[str, Any]],
    preds: dict[int, dict[str, Any]],
    body: str,
    locate: Callable[[int, int], dict[str, Any] | None] | None,
) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]] | None], list[float | None]]:
    """The answers, spans and thresholds of one type's questions (``mobius_ext_serve.answers_of``)."""
    got: tuple[
        list[dict[str, Any]], list[list[dict[str, Any]] | None], list[float | None]
    ] = R.answers_of(kind, [(q, None) for q in items], preds, body, locate)
    return got
