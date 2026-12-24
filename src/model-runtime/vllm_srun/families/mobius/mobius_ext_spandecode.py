"""Span decoding for one span question's label branches: per-token probabilities -> character spans per label.

    decode(body, span_chars, probs, present, cfg) -> {label: [[start, end], ...]}

``body`` is the rendered state (``prompt.describe``), ``span_chars`` the character range of every state token
(``ExtRequest.span_chars``), ``probs`` {label: [p per state token]} for every label branch of the question and
``present`` {label: P(present)} from each branch's readout. ``cfg`` (all optional):

- ``high`` / ``low``: hysteresis seeding (a run of p >= low holding a token with p >= high; ``score.hysteresis``);
- ``cross_label``: a token claimed by several labels keeps the one with the highest probability there, so one
  entity gives one span (otherwise every label decodes on its own and spans may overlap across labels);
- ``units``: decode on word units, not sub-word tokens (below);
- ``bridge``: join two same-label spans split by one unit whose tokens all have p > low * ``bridge_frac`` (0.5);
- ``gate``: drop a label whose P(present) is below this;
- ``min_chars``: {label or "*": n}, drop shorter spans;
- ``edges``: "labelled" keeps an edge bracket or quote whose own token holds the span's label (p >= low, before the
  unit rules), so gold that includes them (a PII source's "[name]", "(415) ...") stays reachable; otherwise rule (e)
  trims every edge bracket and quote.

The default (0.5 / 0.5, nothing on) is ``score.hysteresis`` then ``d4.spans.char_spans`` then the white-space trim,
so earlier predictions reproduce. Two adjacent entities of one label stay merged under every config (the IO scheme)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

_CJK = "⺀-⿿　-〿぀-ヿ㄀-ㇿ㐀-䶿一-鿿ꀀ-꓏가-힯豈-﫿︰-﹏＀-￯"
_UNIT = re.compile(rf"(?:https?://|www\.)[^\s\]\)\}}>「」『』\"'“”{_CJK}]+"
                   rf"|(?:(?![{_CJK}])[^\W_]|[@._\-+])+"
                   rf"|\S")
_ALNUM = re.compile(r"[^\W_]")
EDGE = set("[](){}<>「」『』【】《》〈〉\"'“”‘’«»‹›")
WS = " \t\r\n"


def _cfg(h, lo, x=False, u=False, b=False, g=None, m=None, e=False) -> dict:
    return {"high": h, "low": lo, "cross_label": x, "units": u, "bridge": b, "gate": g, "min_chars": m,
            "edges": "labelled" if e else "trim"}


MIN = {"*": 2}
CONFIGS: dict[str, dict] = {
    "h0.5/l0.5": _cfg(0.5, 0.5),
    "h0.9/l0.3": _cfg(0.9, 0.3),
    "h0.9/l0.4": _cfg(0.9, 0.4),
    "h0.9/l0.3+x": _cfg(0.9, 0.3, x=True),
    "h0.9/l0.3+u": _cfg(0.9, 0.3, u=True),
    "h0.9/l0.3+x+u": _cfg(0.9, 0.3, x=True, u=True),
    "h0.9/l0.4+x+u": _cfg(0.9, 0.4, x=True, u=True),
    "h0.9/l0.2+x+u": _cfg(0.9, 0.2, x=True, u=True),
    "h0.95/l0.3+x+u": _cfg(0.95, 0.3, x=True, u=True),
    "h0.95/l0.4+x+u": _cfg(0.95, 0.4, x=True, u=True),
    "h0.7/l0.3+x+u": _cfg(0.7, 0.3, x=True, u=True),
    "h0.5/l0.3+x+u": _cfg(0.5, 0.3, x=True, u=True),
    "h0.9/l0.3+x+u+b": _cfg(0.9, 0.3, x=True, u=True, b=True),
    "h0.9/l0.3+x+u+g0.3": _cfg(0.9, 0.3, x=True, u=True, g=0.3),
    "h0.9/l0.3+x+u+g0.5": _cfg(0.9, 0.3, x=True, u=True, g=0.5),
    "h0.9/l0.3+x+u+g0.7": _cfg(0.9, 0.3, x=True, u=True, g=0.7),
    "h0.9/l0.3+x+u+min": _cfg(0.9, 0.3, x=True, u=True, m=MIN),
    "h0.9/l0.3+x+u+b+g0.5": _cfg(0.9, 0.3, x=True, u=True, b=True, g=0.5),
    "h0.7/l0.2+x+u+g0.5": _cfg(0.7, 0.2, x=True, u=True, g=0.5),
    "h0.9/l0.3+x+u+b+g0.5+min": _cfg(0.9, 0.3, x=True, u=True, b=True, g=0.5, m=MIN),
    "h0.9/l0.3+x+u+e": _cfg(0.9, 0.3, x=True, u=True, e=True),
    "h0.9/l0.3+x+u+e+g0.5": _cfg(0.9, 0.3, x=True, u=True, g=0.5, e=True),
}


def units(body: str) -> list[tuple[int, int]]:
    """The word units of ``body`` as character ranges, in order."""
    return [(m.start(), m.end()) for m in _UNIT.finditer(body)]


def hysteresis(probs: Sequence[float], high: float, low: float) -> list[tuple[int, int]]:
    """Token runs [i, j) of p >= ``low`` holding a token with p >= ``high`` (``score.hysteresis``)."""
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


def _trim(body: str, s: int, e: int, edges: bool) -> tuple[int, int]:
    while s < e and (body[s].isspace() or (edges and body[s] in EDGE)):
        s += 1
    while e > s and (body[e - 1].isspace() or (edges and body[e - 1] in EDGE)):
        e -= 1
    return s, e


def _trim_owned(body, span_chars, i, j, lab, own) -> tuple[int, int]:
    """White space always; an edge bracket or quote only when its token does not hold ``lab`` on its own."""
    def owned(c: int) -> bool:
        return any(int(span_chars[t][0]) <= c < int(span_chars[t][1]) and own[t] == lab for t in range(i, j + 1))

    s, e = int(span_chars[i][0]), int(span_chars[j][1])
    while s < e and (body[s].isspace() or (body[s] in EDGE and not owned(s))):
        s += 1
    while e > s and (body[e - 1].isspace() or (body[e - 1] in EDGE and not owned(e - 1))):
        e -= 1
    return s, e


def _min_len(cfg: Mapping, label: str) -> int:
    m = cfg.get("min_chars") or {}
    return int(m.get(label, m.get("*", 0)))


def decode(body: str, span_chars: Sequence[Sequence[int]], probs: Mapping[str, Sequence[float]],
           present: Mapping[str, float] | None = None, cfg: Mapping | None = None) -> dict[str, list[list[int]]]:
    cfg = cfg or {}
    high = float(cfg.get("high", 0.5))
    low = float(cfg.get("low", high))
    gate = cfg.get("gate")
    labels = [lab for lab in probs if gate is None or (present or {}).get(lab, 0.0) >= gate]
    out: dict[str, list[list[int]]] = {lab: [] for lab in probs}
    n = len(span_chars)
    if not (cfg.get("cross_label") or cfg.get("units") or cfg.get("bridge")):
        for lab in labels:
            for i, j in hysteresis(probs[lab], high, low):
                s, e = _trim(body, int(span_chars[i][0]), int(span_chars[j - 1][1]), False)
                if e > s and e - s >= _min_len(cfg, lab):
                    out[lab].append([s, e])
        return out

    if not cfg.get("cross_label") and len(labels) > 1:
        for lab in labels:
            out[lab] = decode(body, span_chars, {lab: probs[lab]}, None, dict(cfg, gate=None))[lab]
        return out

    # token labels: each label's hysteresis runs; a token several labels claim keeps the most probable one
    lab_of: list[str | None] = [None] * n
    score = [0.0] * n
    for lab in labels:
        p = probs[lab]
        for i, j in hysteresis(p, high, low):
            for t in range(i, j):
                if lab_of[t] is None or p[t] > score[t]:
                    lab_of[t], score[t] = lab, p[t]

    valid = [int(c[1]) > int(c[0]) for c in span_chars]
    unit_of = [-1] * n
    alnum = [False] * n
    if cfg.get("units") or cfg.get("bridge"):
        cu = [-1] * (len(body) + 1)
        for k, (a, b) in enumerate(units(body)):
            for c in range(a, b):
                cu[c] = k
        for t, (a, b) in enumerate(span_chars):
            a, b = int(a), int(b)
            if b <= a:
                continue
            f = a
            while f < b and body[f].isspace():
                f += 1
            unit_of[t] = cu[f] if f < b else -1
            alnum[t] = bool(_ALNUM.search(body[a:b]))
    own = list(lab_of)
    if cfg.get("units"):
        _unit_rules(lab_of, score, probs, unit_of, alnum, valid)
    runs = _runs(lab_of, valid)
    if cfg.get("bridge"):
        runs = _bridge(runs, probs, unit_of, valid, low * float(cfg.get("bridge_frac", 0.5)))
    edges = bool(cfg.get("units"))
    aware = edges and cfg.get("edges") == "labelled"
    for lab, i, j in runs:
        if aware:
            s, e = _trim_owned(body, span_chars, i, j, lab, own)
        else:
            s, e = _trim(body, int(span_chars[i][0]), int(span_chars[j][1]), edges)
        if e > s and e - s >= _min_len(cfg, lab):
            out[lab].append([s, e])
    for lab in out:
        out[lab].sort()
    return out


def _unit_rules(lab_of, score, probs, unit_of, alnum, valid) -> None:
    n, t = len(lab_of), 0
    while t < n:
        if unit_of[t] < 0:
            t += 1
            continue
        t2 = t
        while t2 + 1 < n and (unit_of[t2 + 1] == unit_of[t] or not valid[t2 + 1]):
            t2 += 1
        idx = [i for i in range(t, t2 + 1) if valid[i]]
        tagged = [i for i in idx if lab_of[i] is not None]
        if tagged:
            if len({lab_of[i] for i in tagged}) > 1:  # (a) the unit's vote
                votes: dict[str, float] = {}
                for i in tagged:
                    votes[lab_of[i]] = votes.get(lab_of[i], 0.0) + score[i]
                win = max(votes, key=votes.get)
                for i in tagged:
                    lab_of[i], score[i] = win, probs[win][i]
            lab = lab_of[tagged[0]]
            pos = [k for k, i in enumerate(idx) if lab_of[i] == lab]
            for k in range(pos[0], pos[-1] + 1):  # (b) fill
                if lab_of[idx[k]] is None:
                    lab_of[idx[k]] = lab
            an = [k for k, i in enumerate(idx) if alnum[i]]
            lo, hi = min([pos[0]] + an[:1]), max([pos[-1]] + an[-1:])
            if all(lab_of[idx[k]] in (None, lab) for k in range(lo, hi + 1)):  # (c) extend
                for k in range(lo, hi + 1):
                    lab_of[idx[k]] = lab
        t = t2 + 1


def _runs(lab_of, valid) -> list[tuple[str, int, int]]:
    """(label, first token, last token) of contiguous same-label tokens, zero-width tokens skipped."""
    out, cur = [], None
    for t, lab in enumerate(lab_of):
        if not valid[t]:
            continue
        if cur is not None and lab == cur[0]:
            cur[2] = t
            continue
        if cur is not None:
            out.append(tuple(cur))
        cur = [lab, t, t] if lab is not None else None
    if cur is not None:
        out.append(tuple(cur))
    return out


def _bridge(runs, probs, unit_of, valid, floor) -> list[tuple[str, int, int]]:
    if len(runs) < 2:
        return runs
    out = [list(runs[0])]
    for lab, i, j in runs[1:]:
        pv = out[-1]
        if lab == pv[0]:
            gap = [t for t in range(pv[2] + 1, i) if valid[t]]
            gu = {unit_of[t] for t in gap if unit_of[t] >= 0}
            if gap and len(gu) <= 1 and all(probs[lab][t] > floor for t in gap if unit_of[t] >= 0):
                pv[2] = j
                continue
        out.append([lab, i, j])
    return [tuple(r) for r in out]
