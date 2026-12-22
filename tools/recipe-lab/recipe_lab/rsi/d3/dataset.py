"""Training items for the real d3: (state, question) -> the option replay showed best.

Records come from ``D3ItemProposer(oracle=True)``: the state text, the meta of
every question, and the label (the option whose replay objective was best).
Old records have no ``questions``; they are rebuilt from ``meta`` with the same
code that built them. Items are split into train and holdout by a stable hash
of the item id, so a holdout item is never trained on by any model version.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from recipe_lab.rsi.d3.local import to_package_question
from recipe_lab.rsi.d3.proposer import D3ItemProposer


def questions_from_meta(meta: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    p = meta.get("pick")
    if p:
        rows = [tuple(r) for r in p["rows"]]
        out["pick"] = D3ItemProposer._pick_q(
            None, p["dom"], rows, (p["best"], p["best_q"], p["best_c"]), p["floor"]
        )
    c = meta.get("casc")
    if c:
        rows = [tuple(r) for r in c["rows"]]
        qs = D3ItemProposer._casc_qs(
            None,
            c["dom"],
            c["m1"],
            c["q1"],
            c["c1"],
            rows,
            (c["best"], c["best_q"], c["best_c"]),
        )
        for k in ("casc", "gate", "fb"):
            if k in meta and k in qs:
                out[k] = qs[k]
    return out


def item_id(state: str, name: str, question: Mapping[str, Any]) -> str:
    raw = json.dumps([state, name, question], sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def label_key(question: Mapping[str, Any], label: str) -> str | None:
    """The option key the label names, in the package's own key space."""
    if question["type"] == "noul":
        return "true" if str(label).lower() == "true" else "false"
    keys = list(question["criteria"])
    return str(label) if str(label) in keys else None


def items_from_records(
    records: Iterable[Mapping[str, Any]], *, group: str = ""
) -> Iterator[dict[str, Any]]:
    for rec in records:
        labels = rec.get("labels") or {}
        qs = rec.get("questions") or questions_from_meta(rec.get("meta") or {})
        for name, lab in labels.items():
            q = qs.get(name)
            if q is None:
                continue
            pq = to_package_question(q)
            key = label_key(pq, lab)
            if key is None:
                continue
            meta = (rec.get("meta") or {}).get(name) or {}
            yield {
                "id": item_id(rec["state"], name, pq),
                "state": rec["state"],
                "name": name,
                "question": pq,
                "label": key,
                "kind": meta.get("kind", name),
                "dom": meta.get("dom"),
                "group": group,
            }


def is_holdout(item_id_: str, frac: float = 0.2) -> bool:
    return (
        int(hashlib.sha256(("holdout" + item_id_).encode()).hexdigest()[:8], 16)
        / 0xFFFFFFFF
        < frac
    )


def split(
    items: Sequence[Mapping[str, Any]], frac: float = 0.2
) -> tuple[list[dict], list[dict]]:
    tr, ho, seen = [], [], set()
    for it in items:
        if it["id"] in seen:
            continue
        seen.add(it["id"])
        (ho if is_holdout(it["id"], frac) else tr).append(dict(it))
    return tr, ho


class ItemStore:
    """Append-only jsonl of labelled items; the single source of truth for training."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._ids: set[str] = set()
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    self._ids.add(json.loads(line)["id"])

    def __len__(self) -> int:
        return len(self._ids)

    def add(self, items: Iterable[Mapping[str, Any]]) -> int:
        n = 0
        with open(self.path, "a") as fh:
            for it in items:
                if it["id"] in self._ids:
                    continue
                self._ids.add(it["id"])
                fh.write(json.dumps(dict(it)) + "\n")
                n += 1
        return n

    def all(self) -> list[dict]:
        return (
            [json.loads(l) for l in self.path.read_text().splitlines() if l.strip()]
            if self.path.exists()
            else []
        )
