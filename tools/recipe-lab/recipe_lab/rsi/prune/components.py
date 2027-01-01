"""A recipe document as a set of removable components.

Component kinds:

* ``decision``   a routing decision. Measurable by replay.
* ``model_ref``  one candidate model inside a decision. Measurable.
* ``algorithm``  a non-static selection algorithm (removal = back to static). Measurable.
* ``signal``     a declared signal. Removable for free once nothing references it
                 (dead code); otherwise it goes with the decisions that use it.
* ``plugin``     a plugin on a decision or recipe. Replay cannot measure it, so it is
                 removed only on explicit usage evidence, never on a quality test.

``protected`` components are never removed: the operator's redlines, and the
domain probes the learner needs to see which kind of request it served.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

MEASURABLE = frozenset({"decision", "model_ref", "algorithm"})
SIGNAL_TYPE = {  # signals group -> rule leaf type
    "domains": "domain",
    "complexity": "complexity",
    "keywords": "keyword",
    "embeddings": "embedding",
    "jailbreak": "jailbreak",
    "pii": "pii",
}


@dataclass(frozen=True, order=True)
class Component:
    kind: str
    key: str

    @property
    def measurable(self) -> bool:
        return self.kind in MEASURABLE

    def __str__(self) -> str:
        return f"{self.kind}:{self.key}"


def _recipe(doc: dict[str, Any]) -> dict[str, Any]:
    recs = doc.get("recipes") or [{}]
    return recs[0] if recs and isinstance(recs[0], dict) else {}


def _leaves(rules: Any) -> Iterable[dict[str, Any]]:
    if not isinstance(rules, dict):
        return
    if "operator" in rules:
        for c in rules.get("conditions") or []:
            yield from _leaves(c)
    elif rules:
        yield rules


def referenced_signals(rec: dict[str, Any]) -> set[tuple[str, str]]:
    """(group, name) of every signal some decision rule refers to."""
    groups = {v: k for k, v in SIGNAL_TYPE.items()}
    out: set[tuple[str, str]] = set()
    for d in rec.get("decisions") or []:
        for leaf in _leaves(d.get("rules")):
            g = groups.get(str(leaf.get("type")))
            if g:
                out.add((g, str(leaf.get("name") or leaf.get("label"))))
    return out


def extract(doc: dict[str, Any]) -> list[Component]:
    rec = _recipe(doc)
    out: list[Component] = []
    decs = [d for d in rec.get("decisions") or [] if isinstance(d, dict)]
    for d in decs:
        n = str(d.get("name"))
        out.append(Component("decision", n))
        refs = [
            r.get("model") if isinstance(r, dict) else str(r)
            for r in d.get("modelRefs") or []
        ]
        if len(refs) > 1:
            out += [Component("model_ref", f"{n}|{m}") for m in refs]
        if str((d.get("algorithm") or {}).get("type") or "static") != "static":
            out.append(Component("algorithm", n))
        for p in d.get("plugins") or []:
            out.append(Component("plugin", f"{n}|{p.get('type')}"))
    referenced_signals(rec)
    for g, items in (rec.get("signals") or {}).items():
        for s in items if isinstance(items, list) else []:
            if isinstance(s, dict) and s.get("name") is not None:
                out.append(Component("signal", f"{g}|{s['name']}"))
    for p in rec.get("plugins") or []:
        out.append(Component("plugin", f"*|{p.get('type')}"))
    return out


def size(doc: dict[str, Any]) -> int:
    return len(extract(doc))


def dead_signals(doc: dict[str, Any]) -> list[Component]:
    rec = _recipe(doc)
    used = referenced_signals(rec)
    out = []
    for c in extract(doc):
        if c.kind == "signal":
            g, n = c.key.split("|", 1)
            if (g, n) not in used:
                out.append(c)
    return out


def remove(
    doc: dict[str, Any],
    comps: Iterable[Component],
    *,
    gc_signals: bool = True,
    keep_signals: Callable[[Component], bool] | None = None,
) -> dict[str, Any]:
    """The document without ``comps``; signals nothing references any more go too."""
    out = copy.deepcopy(doc)
    rec = _recipe(out)
    comps = set(comps)
    used_before = referenced_signals(rec)
    drop_dec = {c.key for c in comps if c.kind == "decision"}
    decs = [d for d in rec.get("decisions") or [] if str(d.get("name")) not in drop_dec]
    for d in decs:
        n = str(d.get("name"))
        refs = d.get("modelRefs") or []
        dropped = {
            c.key.split("|", 1)[1]
            for c in comps
            if c.kind == "model_ref" and c.key.startswith(n + "|")
        }
        if dropped:
            kept = [
                r
                for r in refs
                if (r.get("model") if isinstance(r, dict) else r) not in dropped
            ]
            d["modelRefs"] = kept or refs[:1]
        if Component("algorithm", n) in comps:
            d["algorithm"] = {"type": "static"}
        gone = {
            c.key.split("|", 1)[1]
            for c in comps
            if c.kind == "plugin" and c.key.startswith(n + "|")
        }
        if gone and d.get("plugins"):
            d["plugins"] = [p for p in d["plugins"] if p.get("type") not in gone]
    if "decisions" in rec or drop_dec:
        rec["decisions"] = decs
    rgone = {
        c.key.split("|", 1)[1]
        for c in comps
        if c.kind == "plugin" and c.key.startswith("*|")
    }
    if rgone and rec.get("plugins"):
        rec["plugins"] = [p for p in rec["plugins"] if p.get("type") not in rgone]
    sig_drop = {c.key for c in comps if c.kind == "signal"}
    used = referenced_signals(rec)
    orphaned = {f"{g}|{n}" for g, n in used_before - used} if gc_signals else set()
    for g, items in list((rec.get("signals") or {}).items()):
        if not isinstance(items, list):
            continue
        keep = []
        for s in items:
            if not isinstance(s, dict) or s.get("name") is None:
                keep.append(s)
                continue
            c = Component("signal", f"{g}|{s['name']}")
            unreferenced = (g, str(s["name"])) not in used
            asked = c.key in sig_drop or c.key in orphaned
            if unreferenced and asked and not (keep_signals and keep_signals(c)):
                continue
            keep.append(s)
        rec["signals"][g] = keep
    return out


@dataclass
class Protection:
    """What must never be removed: named components, and any matching predicate."""

    names: set[str] = field(default_factory=set)
    predicates: list[Callable[[Component], bool]] = field(default_factory=list)

    def __call__(self, c: Component) -> bool:
        return (
            str(c) in self.names
            or c.key in self.names
            or any(p(c) for p in self.predicates)
        )
