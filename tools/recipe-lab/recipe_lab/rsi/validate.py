"""Candidate validation: schema shape and redlines (kept out of proposer plumbing)."""

from __future__ import annotations

from typing import Any

from recipe_lab.rsi.evolve import recipe as R
from recipe_lab.rsi.models import Candidate, IntentSpec, path_matches_never_change


def schema_errors(doc: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    decs = R.decisions(doc)
    if not decs:
        return ["no decisions"]
    names = [d.get("name") for d in decs]
    if len(set(names)) != len(names):
        errs.append("duplicate decision names")
    for d in decs:
        if not R.model_names(d):
            errs.append(f"decision {d.get('name')} has empty modelRefs")
    return errs


class CandidateValidator:
    def validate(self, cand: Candidate, intent: IntentSpec) -> tuple[bool, str]:
        errs = schema_errors(cand.document)
        if errs:
            return False, "; ".join(errs)
        blocked = set(intent.redlines.never_route)
        for d in R.decisions(cand.document):
            bad = blocked.intersection(R.model_names(d))
            if bad:
                return False, f"never_route model in {d.get('name')}: {sorted(bad)}"
        for site in cand.sites:
            if path_matches_never_change(site.path, intent.redlines.never_change):
                return False, f"never_change path touched: {site.path}"
        return True, ""
