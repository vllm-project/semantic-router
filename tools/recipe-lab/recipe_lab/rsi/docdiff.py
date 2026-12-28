"""Document diff into CandidateSites, so redlines can be enforced on any proposer."""

from __future__ import annotations

from typing import Any

from recipe_lab.rsi.models import CandidateSite


def _is_named_list(v: Any) -> bool:
    return (
        isinstance(v, list)
        and bool(v)
        and all(isinstance(i, dict) and "name" in i for i in v)
    )


def diff_sites(old: Any, new: Any, prefix: str = "") -> list[CandidateSite]:
    if isinstance(old, dict) and isinstance(new, dict):
        out: list[CandidateSite] = []
        for key in sorted(set(old) | set(new)):
            path = f"{prefix}.{key}" if prefix else key
            if key not in old or key not in new:
                out.append(CandidateSite(path, old.get(key), new.get(key)))
            else:
                out.extend(diff_sites(old[key], new[key], path))
        return out
    if _is_named_list(old) and _is_named_list(new):
        old_names = [i["name"] for i in old]
        new_names = [i["name"] for i in new]
        if old_names != new_names:
            return [CandidateSite(prefix, old_names, new_names)]
        out = []
        for a, b in zip(old, new):
            out.extend(diff_sites(a, b, f"{prefix}[name={a['name']}]"))
        return out
    if old != new:
        return [CandidateSite(prefix, old, new)]
    return []
