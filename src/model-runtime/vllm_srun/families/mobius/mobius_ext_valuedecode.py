"""Extract's value decode: the pointer's best run, made whole.

``score._value`` takes the most likely state token and extends it while p >= ``low``. Three things break formatted
values: a lone-space top token (the run trims to nothing), a run that starts inside a word ("achusetts" for
"Massachusetts"), and a value that the word units split at punctuation ("102:45:40" read as ":"). A config (keys
optional, ``CONFIGS`` names the searched ones):

- ``low``: the extension threshold, as before;
- ``nw``: a whitespace-only token never wins, and is crossed only when the next non-space token on that side passes;
- ``snap``: ``"words"`` widens the span to whole word units (``mobius_ext_spandecode.units``); ``"units"`` also widens it to the
  times, numbers and dates it overlaps, by the question's kind (a number never spans an ASCII space, so two table cells
  stay apart). A widening never adds the word units' edge marks (``.-_+@``) outside the pointer's own span, so "A-58213."
  at a sentence end stays "A-58213". For number and date questions the widest candidate that still parses as the kind
  is kept.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

_CUR = "$\u20ac\u00a3\u00a5\u20b9"
_MARKS = ".-_+@"
_NUMBER = re.compile(rf"\(?[-\u2212+]?[{_CUR}]?\d(?:[\d,.\u00a0\u202f\u2009'\u2019]*\d)?%?\)?")
_TIME = re.compile(r"(?<![\d:])\d{1,3}(?::\d{2}){1,2}(?:[.,]\d{1,3})?(?:\s?[AaPp]\.?[Mm]\.?)?(?![\d:])")
LOWS = (0.05, 0.1, 0.2, 0.3, 0.5)
CONFIGS = {f"l{lo:g}{tag}": {"high": lo, "low": lo, **cfg} for lo in LOWS
           for tag, cfg in (("+nw", {"nw": True}), ("+nw+w", {"nw": True, "snap": "words"}),
                            ("+nw+u", {"nw": True, "snap": "units"}), ("+u", {"snap": "units"}))}


def _blank(body: str, a: int, b: int) -> bool:
    return not body[a:b].strip()


def best_run(probs: Sequence[float], chars: Sequence[tuple[int, int]], body: str, low: float,
             nw: bool = False) -> tuple[int, int] | None:
    """Token run [i, j): the most likely token extended while p >= ``low`` (``mobius_spans.best_run``); with ``nw`` the
    top token is never whitespace-only, and a whitespace-only token joins the run only when the next non-space token
    beyond it passes."""
    n = len(probs)
    if not n:
        return None
    blank = [nw and _blank(body, *chars[k]) for k in range(n)]
    cand = [k for k in range(n) if not blank[k]]
    if not cand:
        return None
    k = max(cand, key=lambda i: (probs[i], -i))

    def passes(i: int, step: int) -> bool:
        while 0 <= i < n and blank[i]:
            i += step
        return 0 <= i < n and probs[i] >= low

    i, j = k, k + 1
    while i > 0 and passes(i - 1, -1):
        i -= 1
    while j < n and passes(j, 1):
        j += 1
    return i, j


def _dates(body: str) -> list[tuple[int, int]]:
    from .mobius_values import __name__ as _mobius_values_module  # fetched with the remote code
    from . import mobius_values as V

    out = []
    for rx, word in ((V._M_D_Y, 1), (V._D_M_Y, 2), (V._Y_M_D, 2)):
        out += [m.span() for m in rx.finditer(body) if V._month(m.group(word)) is not None]
    for rx in (V._YMD, V._NUM, V._BASIC):
        out += [m.span() for m in rx.finditer(body)]
    return out


def _numbers(body: str) -> list[tuple[int, int]]:
    out = []
    for m in _NUMBER.finditer(body):
        s, e = m.span()
        t = body[s:e]
        if t.startswith("(") and not t.endswith(")"):
            s += 1
        elif t.endswith(")") and not t.startswith("("):
            e -= 1
        out.append((s, e))
    return out


def _widen(a: int, b: int, units: Sequence[tuple[int, int]]) -> tuple[int, int]:
    while True:
        a2, b2 = a, b
        for s, e in units:
            if s < b2 and a2 < e:
                a2, b2 = min(a2, s), max(b2, e)
        if (a2, b2) == (a, b):
            return a, b
        a, b = a2, b2


def _unmarked(body: str, a: int, b: int, a2: int, b2: int) -> tuple[int, int]:
    """The widening (a2, b2) of (a, b) less the edge marks it added outside (a, b)."""
    while b2 > b and body[b2 - 1] in _MARKS:
        b2 -= 1
    while a2 < a and body[a2] in _MARKS:
        a2 += 1
    return a2, b2


def candidates(body: str, a: int, b: int, kind: str, snap: str | None) -> list[tuple[int, int]]:
    """The span and its widenings, narrowest first."""
    out = [(a, b)]
    if not snap:
        return out
    from .mobius_ext_spandecode import __name__ as _mobius_ext_spandecode_module  # fetched with the remote code
    from . import mobius_ext_spandecode as SD

    out.append(_unmarked(body, a, b, *_widen(a, b, SD.units(body))))
    if snap == "units":
        typed = {"number": (_TIME, _numbers), "date": (_dates,), "text": (_TIME, _dates, _numbers)}.get(kind, ())
        units = []
        for t in typed:
            units += [m.span() for m in t.finditer(body)] if hasattr(t, "finditer") else t(body)
        out.append(_unmarked(body, a, b, *_widen(*out[-1], units)))
    return out


def char_span(run: tuple[int, int], chars: Sequence[tuple[int, int]], body: str) -> tuple[int, int] | None:
    """A token run's character span, trimmed of white space (``mobius_spans.char_spans`` for one run)."""
    a, b = chars[run[0]][0], chars[run[1] - 1][1]
    while a < b and body[a].isspace():
        a += 1
    while b > a and body[b - 1].isspace():
        b -= 1
    return (a, b) if b > a else None


def decode(body: str, chars: Sequence[tuple[int, int]], probs: Sequence[float], kind: str, locale: str | None,
           cfg: Mapping) -> tuple[int, int] | None:
    """The value's character span [a, b) of ``body``, or None."""
    from .mobius_values import __name__ as _mobius_values_module  # fetched with the remote code
    from . import mobius_values as V

    run = best_run(probs, chars, body, float(cfg.get("low", 0.5)), bool(cfg.get("nw")))
    span = char_span(run, chars, body) if run else None
    if span is None:
        return None
    cands = candidates(body, *span, kind, cfg.get("snap"))
    if kind in ("number", "date"):
        for a, b in reversed(cands):
            if V.normalize(kind, body[a:b], locale) is not None:
                return a, b
        return cands[0]
    return cands[-1]
