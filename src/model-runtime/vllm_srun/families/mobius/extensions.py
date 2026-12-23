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

Box and track packages (``mobius_ext_boxes``) read images instead: their
branches read a state of their own, the request's image or a window of a
video's frames, and a box branch reads its four edges, each over the first
128 codes of the package's readout (``family._box_plan``).
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from ...errors import PackageError
from . import mobius_box_release as BX
from . import mobius_boxes as boxes
from . import mobius_ext_release as R
from . import mobius_values
from .prompt import PromptEncoder, describe, options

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

    @property
    def adapter(self) -> str | None:
        name = self.spec.get("adapter")
        return None if name is None else str(name)

    @property
    def fork(self) -> int:
        return int(self.spec.get("fork_k") or 0)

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


def read(root: Path, layers: int) -> dict[str, Package]:
    """The packages under ``root/extensions`` whose type this runtime serves, checked as
    ``mobius_ext_package.load`` checks them, and their tensors against ``extension.json``'s digests.
    """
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
        if not isinstance(spec, dict) or spec.get("format") != FORMAT:
            raise PackageError(f"extensions/{name} is not a {FORMAT} package")
        kind = spec.get("type")
        if kind not in SERVED:
            continue
        if spec.get("core_fingerprint") != CORE_FINGERPRINT:
            raise PackageError(f"extensions/{name} was trained on another core")
        package = Package(name, str(kind), folder, spec)
        if not 0 <= package.fork <= layers:
            raise PackageError(
                f"extensions/{name}: fork_k {package.fork} is not 0 to {layers}"
            )
        if package.fork and kind not in ("span", "extract"):
            raise PackageError(
                f"extensions/{name}: only span and extract packages fork"
            )
        options = spec.get("adapter_spec")
        if isinstance(options, dict) and int(options.get("fork") or 0) != package.fork:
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
        found[name] = package
    kinds = [p.kind for p in found.values()]
    if len(set(kinds)) != len(kinds):
        raise PackageError("two extension packages answer the same type")
    return found


def _check_boxes(name: str, spec: Mapping[str, Any]) -> None:
    """A box or track package's layout is the one this runtime reads, and its calibration knots are pairs."""
    layout = spec.get("layout")
    if layout is not None and layout != LAYOUT:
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
            "threshold": asked.get("threshold", 0.5),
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
    ids: list[int]
    state: int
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
    encoder: PromptEncoder,
    state: Any,
    items: Sequence[dict[str, Any]],
    word_targets: bool = False,
) -> Encoded:
    """Rows of one type's questions over ``state`` (the extensions' state), with no header; the state-text
    tokens' positions and character ranges when a branch points (``mobius_spans.state_token_offsets``).
    """
    body = describe(state) if state not in (None, "") else "(empty)"
    branches: list[Branch] = []
    head: tuple[int, ...] | None = None
    first_text: str | None = None
    for index, kind, label, asked in plan_of(state, items):
        qtype = items[index]["type"]
        row = encoder.row(body, asked, [])
        if head is None:
            head = tuple(row.ids[: row.state])
            first_text = encoder.text(body, asked, [])
        elif tuple(row.ids[: row.state]) != head:
            raise ValueError(
                "the branches of one request do not share their state segment"
            )
        pointer = qtype in ("extract", "span") or (
            qtype == "verify" and kind == "unsupported"
        )
        branches.append(
            Branch(
                index,
                kind,
                label,
                asked,
                row.ids,
                row.state,
                len(option_keys(asked)),
                pointer,
            )
        )
    if head is None or first_text is None:
        raise ValueError("a request needs at least one question")
    text = StateText(body)
    if any(b.pointer for b in branches):
        end = (
            first_text.find("State:\n" + body + "\n\nQuestion:\n")
            + len("State:\n")
            + len(body)
        )
        start = end - len(body)
        offsets = encoder.tokenizer.encode(first_text, add_special_tokens=False).offsets
        for i, (a, b) in enumerate(offsets[: len(head)]):
            if a >= start and b <= end and b > a:
                text.span_pos.append(i)
                text.span_chars.append((a - start, b - start))
        if word_targets:
            text.unit_of, text.unit_first = R.word_units(text.body, text.span_chars)
    return Encoded(branches, head, text, state)


def option_keys(question: Mapping[str, Any]) -> list[str]:
    """A branch question's answer keys, in code order."""
    keys, _ = options(dict(question))
    return keys


def predictions(
    kind: str,
    items: Sequence[dict[str, Any]],
    encoded: Encoded,
    reads: Sequence[tuple[list[float], list[float] | None]],
    decode: Mapping[str, Any] | None,
) -> dict[int, dict[str, Any]]:
    """Each question's prediction from its branches' reads, as ``mobius_ext_serve.predict_request`` builds it."""
    rec = dict(decode or {})
    high, low = rec.get("high", THRESHOLD), rec.get("low", THRESHOLD)
    span_cfg = {**rec, "high": high, "low": low}
    text = encoded.text
    preds: dict[int, dict[str, Any]] = defaultdict(dict)
    for branch, (p, tokens) in zip(encoded.branches, reads, strict=True):
        tok_p = tokens
        if tok_p is not None and text.unit_first:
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
            on = tok_p and p[1] >= THRESHOLD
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
            for lab, spans in R.span_decode(text, probs, present, span_cfg).items():
                d["labels"][lab]["spans"] = spans
        out[index] = d
    return out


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
