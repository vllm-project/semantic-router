"""Candidate construction shared by the evolve proposers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from recipe_lab.rsi.docdiff import diff_sites
from recipe_lab.rsi.ids import new_id
from recipe_lab.rsi.models import Candidate, Finding, Version


def build_candidate(
    proposer: str,
    version: Version,
    new_doc: dict[str, Any],
    summary: str,
    findings: Sequence[Finding] = (),
    *,
    provenance: dict[str, Any] | None = None,
) -> Candidate | None:
    sites = diff_sites(version.document, new_doc)
    if not sites:
        return None
    cand = Candidate(
        id=new_id("cand"),
        parent_version=version.id,
        proposer=proposer,
        change_summary=summary,
        sites=sites,
        document=new_doc,
        finding_refs=[f.id for f in findings][:8],
    )
    if provenance:
        cand.dataset_hash = str(provenance.get("dataset_hash", ""))
    cand.compute_digest()
    return cand
