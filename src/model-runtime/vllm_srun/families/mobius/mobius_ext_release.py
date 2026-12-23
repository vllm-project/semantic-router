"""The release's pure extension functions, verbatim (``vllm-sr/mobius-1`` remote code at ``ab55407e``, the span
answers of the six-package code that follows it, extract v2's value decode in ``_value``, and verify's spans
kept to the target in ``in_target``).

Each definition below is the release's source text byte for byte, under the
module it comes from (``tests/test_mobius_extensions.py`` checks every
digest; a method is dedented), so questions expand into branches and
probabilities decode into answers exactly as the remote code does them. The
names they call keep the release's aliases: ``V`` is the vendored
``mobius_values``, ``P`` the release's ``mobius_prompt`` (``describe``), and
``A``, ``H``, ``S`` and ``SP`` this module, which holds the ``mobius_answers``,
``mobius_ext_heads``, ``mobius_ext_score`` and ``mobius_spans`` functions they use. The file is excluded from formatting
and type checks to stay byte for byte.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Sequence
from typing import Any

from . import mobius_prompt as P
from . import mobius_values as V

# mobius_answers.py
LABEL_LINE = "Label: {label}"

SPAN_DEFAULT = "Which spans of the state match the label?"

def describe(value: Any) -> str:
    from .mobius_prompt import describe as d

    return d(value)

def span_labels(question: dict[str, Any]) -> list[tuple[str, str]]:
    """(label name, rendered "name: description" or "name") of a span question (``criteria`` or ``labels``)."""
    crit = question.get("criteria") if question.get("criteria") is not None else question.get("labels")
    if isinstance(crit, (list, tuple)):
        crit = {str(k): None for k in crit}
    if not isinstance(crit, dict) or not 1 <= len(crit) <= 255:
        raise ValueError("span criteria must be an object {label: description or null} with 1 to 255 entries")
    return [(str(k), str(k) if v in (None, "") else f"{k}: {describe(v)}") for k, v in crit.items()]

def label_question(instructions: Any, label_text: str) -> dict[str, Any]:
    """The noul branch that asks one label of a span question (the renderer and the engine both use it)."""
    ask = describe(instructions) if instructions not in (None, "") else SPAN_DEFAULT
    return {"type": "noul", "instructions": f"{ask}\n\n{LABEL_LINE.format(label=label_text)}"}


# mobius_spans.py
def char_spans(runs: Sequence[tuple[int, int]], chars: Sequence[tuple[int, int]], body: str) -> list[tuple[int, int]]:
    """."""
    out = []
    for i, j in runs:
        a, b = chars[i][0], chars[j - 1][1]
        while a < b and body[a].isspace():
            a += 1
        while b > a and body[b - 1].isspace():
            b -= 1
        if b > a:
            out.append((a, b))
    return out

def best_run(probs: Sequence[float], threshold: float) -> tuple[int, int] | None:
    """The one span of a value question: the most likely token, extended left and right while p >= threshold
    (None for an empty state)."""
    if not probs:
        return None
    k = max(range(len(probs)), key=lambda i: (probs[i], -i))
    i, j = k, k + 1
    while i > 0 and probs[i - 1] >= threshold:
        i -= 1
    while j < len(probs) and probs[j] >= threshold:
        j += 1
    return i, j


# mobius_ext_score.py
WS = " \t\r\n"

def trim(body: str, s: int, e: int) -> tuple[int, int]:
    while s < e and body[s] in WS:
        s += 1
    while e > s and body[e - 1] in WS:
        e -= 1
    return s, e

def hysteresis(probs: Sequence[float], high: float, low: float) -> list[tuple[int, int]]:
    """Runs [i, j) of consecutive tokens with p >= ``low`` that hold at least one token with p >= ``high`` (high ==
    low is ``d4.spans.decode``)."""
    out, i, seeded = [], None, False
    for k, p in enumerate(list(probs) + [0.0]):
        if p >= low:
            i = k if i is None else i
            seeded = seeded or p >= high
        elif i is not None:
            if seeded:
                out.append((i, k))
            i, seeded = None, False
    return out

def _spans(SP, probs, req, high, low=None) -> list[list[int]]:
    out = []
    for s, e in SP.char_spans(hysteresis(probs, high, high if low is None else low), req.span_chars, req.body):
        s, e = trim(req.body, s, e)
        if e > s:
            out.append([s, e])
    return out

def span_decode(req, probs: dict, present: dict, cfg: dict) -> dict[str, list[list[int]]]:
    """A span question's spans per label (``d4.ext.spandecode``): only labels whose P(present) reaches the config's
    ``gate`` (0.5 without one) are decoded; every other label returns none."""
    from .mobius_ext_spandecode import __name__ as _mobius_ext_spandecode_module  # fetched with the remote code
    from . import mobius_ext_spandecode as SD

    gate = cfg.get("gate")
    gate = 0.5 if gate is None else gate
    on = {lab: p for lab, p in probs.items() if present.get(lab, 0.0) >= gate}
    got = SD.decode(req.body, req.span_chars, on, present, cfg) if on else {}
    return {lab: [list(s) for s in got.get(lab, [])] for lab in present}

def _value(SP, V, probs, req, q, low, cfg=None) -> dict:
    """An extract question's value: the most likely token extended while p >= ``low``, its text and parsed value;
    a ``cfg`` with ``nw`` or ``snap`` decodes with ``mobius_ext_valuedecode``."""
    if cfg and (cfg.get("nw") or cfg.get("snap")):
        from .mobius_ext_valuedecode import __name__ as _mobius_ext_valuedecode_module  # fetched with the remote code
        from . import mobius_ext_valuedecode as VD

        got = VD.decode(req.body, req.span_chars, probs, q.get("value", "text"), q.get("locale"), {**cfg, "low": low}) \
            if probs else None
        span = [got] if got else []
    else:
        run = SP.best_run(probs, low) if probs else None
        span = SP.char_spans([run], req.span_chars, req.body) if run else []
    if not span:
        return {}
    a, b = trim(req.body, *span[0])
    parsed = V.normalize(q.get("value", "text"), req.body[a:b], q.get("locale"))
    return {"span": [a, b], "text": req.body[a:b], "value": None if parsed is None else parsed["value"]}


# mobius_ext_heads.py
SUPPORTED_PROMPT = ("Is the target fully supported by the evidence? Target: the state's \"{target}\" part; "
                    "evidence: {ev}.")

UNSUPPORTED_ASK = "Which parts of the state's \"{target}\" part does the evidence not support?"

RELATION_PROMPT = "Which relation holds from the head entity to the tail entity?\nHead: {head}\nTail: {tail}"

def target_offsets(state: Any, target: str | None, spans: Sequence[Sequence[int]]) -> list[tuple[int, int]]:
    """Character spans of a target part mapped into ``prompt.describe(state)`` (a string state: unchanged; a dict
    state: inside its JSON rendering, escapes counted)."""
    if isinstance(state, str) or target is None:
        return [(int(s), int(e)) for s, e in spans]
    body, text = P.describe(state), state[target]
    key = json.dumps(target, ensure_ascii=False) + ": " + json.dumps(text, ensure_ascii=False)
    base = body.find(key)
    if base < 0:
        raise ValueError(f"target {target!r} not found in the rendered state")
    base += len(key) - len(json.dumps(text, ensure_ascii=False)) + 1  # after the opening quote
    esc = lambda s: len(json.dumps(s, ensure_ascii=False)) - 2  # noqa: E731
    return [(base + esc(text[:s]), base + esc(text[:e])) for s, e in spans]

def branches(question: dict, gold: dict | None, state: Any) -> list[dict]:
    """Core-type branches of one extended question: ``{"question", "gold": code index, list of indices or None,
    "spans": character spans in describe(state) or None (no span target)}``."""
    t = question.get("type")
    g = gold or {}
    if t == "extract" and question.get("mode", "read") == "read":
        q = V.value_question({"type": "value", "instructions": question.get("instructions"),
                              "kind": question.get("value", "text")})
        span = g.get("span")
        return [{"question": q, "gold": None if gold is None else int(bool(g.get("found"))),
                 "spans": None if gold is None else ([tuple(span)] if span else [])}]
    if t == "span":
        out = []
        soft = g.get("_soft") or {}
        for name, text in A.span_labels(question):
            mine = None if gold is None else [(s["start"], s["end"]) for s in g.get("spans") or []
                                              if s["label"] == name]
            b = {"question": A.label_question(question.get("instructions"), text),
                 "gold": None if mine is None else int(bool(mine)),
                 "spans": None if mine is None else target_offsets(state, question.get("target"), mine)}
            if mine is not None and name in (soft.get("asked") or []) and name not in (soft.get("gold_only") or []):
                theirs = [(s["start"], s["end"], float(s["p"])) for s in soft.get("spans") or [] if s["label"] == name]
                where = target_offsets(state, question.get("target"), [(s, e) for s, e, _ in theirs])
                b["soft"] = [(s, e, p) for (s, e), (_, _, p) in zip(where, theirs)]
                b["gold"] = 0.7 * b["gold"] + 0.3 * max((p for _, _, p in theirs), default=0.0)
            out.append(b)
        return out
    if t == "verify":
        target = question.get("target", "answer")
        ev = ", ".join(f'"{e}"' for e in question.get("evidence") or ["context"])
        out = [{"question": {"type": "noul", "instructions": SUPPORTED_PROMPT.format(target=target, ev=ev)},
                "gold": None if gold is None else int(g.get("supported")), "spans": None}]
        spans = g.get("spans") if gold is not None else None
        if gold is None or spans is not None:
            ask = A.label_question(UNSUPPORTED_ASK.format(target=target), "unsupported")
            mine = None if spans is None else [(s["start"], s["end"]) for s in spans]
            out.append({"question": ask, "gold": None if mine is None else int(bool(mine)),
                        "spans": None if mine is None else target_offsets(state, target, mine)})
        return out
    if t in ("relation", "relate") and isinstance(question.get("tail"), dict):
        crit = question["criteria"]
        q = {"type": "choice", "criteria": crit,
             "instructions": RELATION_PROMPT.format(head=question["head"]["text"], tail=question["tail"]["text"])}
        keys = list(crit)
        rels = None if gold is None else [keys.index(r) for r in g.get("relations") or [] if r in keys]
        return [{"question": q, "gold": rels, "spans": None}]
    return []


# mobius_ext_serve.py
def in_target(spans: list[list[int]], state: Any, q: dict, body: str) -> list[list[int]]:
    """verify's spans clipped to the target part's characters, the only ones its training marks
    (``mobius_ext_heads.target_offsets``); a state without the target as a string keeps them as decoded."""
    target = q.get("target", "answer")
    if not isinstance(state, dict) or not isinstance(state.get(target), str):
        return spans
    (ts, te), = H.target_offsets(state, target, [(0, len(state[target]))])
    out = []
    for s, e in spans:
        a, b = S.trim(body, max(s, ts), min(e, te))
        if b > a:
            out.append([a, b])
    return out

def _where(start: int, end: int, body: str, locate: Callable | None) -> dict:
    loc = locate(start, end) if locate is not None else None
    return loc if loc is not None else {"text": body[start:end], "start": start, "end": end}

def answers_of(ext: str, items: Sequence[tuple[dict, Any]], preds: dict[int, dict], body: str,
               locate: Callable | None = None) -> tuple[list[dict], list[list[dict] | None], list[float | None]]:
    """."""
    answers, spans, thresholds = [], [], []
    for i, (q, _) in enumerate(items):
        d = preds.get(i) or {}
        if ext == "extract":
            a = {"type": "extract", "found": float(d.get("p_found", 0.0)), "value": d.get("value"),
                 "text": None, "start": None, "end": None}
            if d.get("span"):
                w = _where(d["span"][0], d["span"][1], body, locate)
                a.update(w)
            answers.append(a), spans.append(None), thresholds.append(None)
        elif ext == "verify":
            answers.append({"type": "verify", "noul": float(d.get("p_supported", 0.0))})
            spans.append([{"label": "unsupported", **_where(s, e, body, locate)} for s, e in d.get("spans") or []])
            thresholds.append(float(q.get("threshold", 0.5)))
        elif ext == "relation":
            probs = {("none" if k == "no_relation" else k): v for k, v in (d.get("probs") or {}).items()}
            n = len(probs)
            top = max(probs, key=lambda k: probs[k]) if probs else None
            conf = 1.0 if n == 1 else (max(0.0, (probs[top] - 1 / n) / (1 - 1 / n)) if top else 0.0)
            answers.append({"type": "relation", "relation": top, "confidence": conf, "probabilities": probs})
            spans.append(None), thresholds.append(None)
        elif ext == "span":
            labels = d.get("labels") or {}
            order = {lab: k for k, lab in enumerate(labels)}
            found = sorted(((s, e, lab, float(v["p"])) for lab, v in labels.items() for s, e in v.get("spans") or []),
                           key=lambda x: (x[0], x[1], order[x[2]]))
            answers.append({"type": "span", "noul": max((float(v["p"]) for v in labels.values()), default=0.0)})
            spans.append([{"label": lab, **_where(s, e, body, locate), "probability": p} for s, e, lab, p in found])
            thresholds.append(float(q.get("threshold", 0.5)))
        else:
            raise ValueError(f"no r4 answer for extension {ext!r} here")
    return answers, spans, thresholds

# mobius_ext_encode.py
def word_units(body: str, chars: Sequence[tuple[int, int]]) -> tuple[list[int], list[int]]:
    """(per state token its word unit or -1, per unit its first state token): a token belongs to the unit
    (``d4.ext.spandecode.units``) holding its first non-space character."""
    import bisect

    from .mobius_ext_spandecode import __name__ as _mobius_ext_spandecode_module  # fetched with the remote code
    from . import mobius_ext_spandecode as SD

    units = SD.units(body)
    starts = [s for s, _ in units]
    unit_of, first = [], {}
    for k, (a, b) in enumerate(chars):
        c = next((j for j in range(a, b) if not body[j].isspace()), None)
        u = bisect.bisect_right(starts, c) - 1 if c is not None else -1
        u = u if u >= 0 and units[u][0] <= c < units[u][1] else -1
        unit_of.append(u)
        if u >= 0:
            first.setdefault(u, k)
    order = sorted(first)
    remap = {u: n for n, u in enumerate(order)}
    return [remap.get(u, -1) for u in unit_of], [first[u] for u in order]


# modeling_mobius.py (MobiusModel._span_part, dedented)
def _span_part(spans: list[dict], q: dict, prep, state: Any) -> list[dict]:
    """The spans inside the strings a span question reads: ``over``, else the ``answer`` part, else the ``user``
    part, else every string of the state. The package reads the whole state either way, so this only selects
    spans; on an object state a span in no string (JSON markup) is dropped."""
    if not isinstance(state, dict):
        return spans
    over = q.get("over")
    keys = [over] if isinstance(over, str) else over or prep.role_keys("answer") or prep.role_keys("user")

    def inside(s: dict) -> bool:
        if "key" in s:
            return not keys or s["key"] in keys
        if "asset" in s:
            return not keys or any(isinstance(state.get(k), str) and s["asset"] in state[k] for k in keys)
        return False

    return [s for s in spans if inside(s)]


A = H = S = SP = sys.modules[__name__]
