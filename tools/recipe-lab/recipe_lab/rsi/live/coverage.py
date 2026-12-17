"""Make the router classify every request, so replay records name the domain.

A router evaluates only the signals some decision rule refers to. A recipe with
one flat decision never classifies, and replay then has no domain to learn from.
For each domain label without a decision, add one that is a copy of the default
decision behind a domain rule. Behavior is unchanged; the domain is recorded.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from typing import Any

DEFAULT_DOMAINS = (
    "math",
    "physics",
    "chemistry",
    "law",
    "engineering",
    "other",
    "economics",
    "health",
    "psychology",
    "business",
    "biology",
    "philosophy",
    "computer science",
    "history",
)


def _domain_of(rules: Any) -> str | None:
    if not isinstance(rules, dict):
        return None
    if rules.get("type") == "domain":
        return str(rules.get("name"))
    for c in rules.get("conditions") or []:
        r = _domain_of(c)
        if r:
            return r
    return None


def cover_domains(
    doc: dict[str, Any], labels: Iterable[str] = DEFAULT_DOMAINS
) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    recs = out.get("recipes") or []
    if not recs:
        return out
    rec = recs[0]
    decs = [d for d in rec.get("decisions") or [] if isinstance(d, dict)]
    default = next((d for d in decs if d.get("name") == "default"), None)
    if default is None:
        return out
    covered = {_domain_of(d.get("rules")) for d in decs}
    new = []
    for dom in labels:
        if dom in covered:
            continue
        new_dec = copy.deepcopy(default)
        new_dec.update(
            name=dom,
            priority=10,
            rules={"operator": "AND", "conditions": [{"type": "domain", "name": dom}]},
        )
        new.append(new_dec)
    rec["decisions"] = new + decs
    sig = rec.setdefault("signals", {})
    have = {s.get("name") for s in sig.get("domains") or [] if isinstance(s, dict)}
    sig["domains"] = list(sig.get("domains") or []) + [
        {"name": d, "labels": [d]} for d in labels if d not in have
    ]
    return out
