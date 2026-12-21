"""modelrefs_ladder proposer: unlabeled cost/capability evolution."""

from __future__ import annotations

from collections.abc import Sequence

from recipe_lab.rsi.ids import new_id
from recipe_lab.rsi.models import (
    Candidate,
    CandidateSite,
    Finding,
    IntentSpec,
    InventorySnapshot,
    ResolvedGoal,
    Version,
    filter_sites_by_redlines,
)
from recipe_lab.rsi.mutate import apply_sites


def _model_names(version: Version) -> list[str]:
    recipes = version.document.get("recipes") or []
    if not recipes:
        return []
    decisions = recipes[0].get("decisions") or []
    if not decisions:
        return []
    refs = decisions[0].get("modelRefs") or []
    out = []
    for ref in refs:
        out.append(ref.get("model") if isinstance(ref, dict) else str(ref))
    return out


class ModelRefsLadderProposer:
    name = "modelrefs_ladder"

    def propose(
        self,
        findings: Sequence[Finding],
        version: Version,
        goal: ResolvedGoal,
        inventory: InventorySnapshot,
        intent: IntentSpec,
    ) -> list[Candidate]:
        eligible = inventory.eligible(intent.redlines.never_route)
        if not eligible:
            return []
        order = inventory.cost_order or eligible
        current = _model_names(version)
        if not current:
            current = list(eligible)

        candidates: list[Candidate] = []
        under = sum(
            f.support
            for f in findings
            if f.class_name in {"underpowered", "failed", "E3_capability"}
        )
        over = sum(f.support for f in findings if f.class_name == "overprovisioned")

        if under > 0:
            # Promote next stronger model (later in cost_order if order is cheap->strong).
            stronger = [m for m in order if m not in current]
            if stronger:
                new_refs = [*current, stronger[-1]]
                sites = [
                    CandidateSite(
                        path="recipes[name=rsi_bootstrap].decisions[name=default].modelRefs",
                        from_value=current,
                        to_value=new_refs,
                    )
                ]
                sites = filter_sites_by_redlines(sites, intent.redlines.never_change)
                if sites:
                    doc = apply_sites(version.document, sites)
                    cand = Candidate(
                        id=new_id("cand"),
                        parent_version=version.id,
                        proposer=self.name,
                        change_summary=f"ladder promote {stronger[-1]} for underpowered/failed",
                        sites=sites,
                        document=doc,
                        finding_refs=[
                            f.id
                            for f in findings
                            if f.class_name
                            in {"underpowered", "failed", "E3_capability"}
                        ],
                    )
                    cand.compute_digest()
                    candidates.append(cand)

        if over > 0 and len(current) > 1:
            # Demote strongest currently selected (last in cost_order intersection).
            ranked = [m for m in order if m in current]
            if ranked:
                demote = ranked[-1]
                new_refs = [m for m in current if m != demote]
                if new_refs:
                    sites = [
                        CandidateSite(
                            path="recipes[name=rsi_bootstrap].decisions[name=default].modelRefs",
                            from_value=current,
                            to_value=new_refs,
                        )
                    ]
                    sites = filter_sites_by_redlines(
                        sites, intent.redlines.never_change
                    )
                    if sites:
                        doc = apply_sites(version.document, sites)
                        cand = Candidate(
                            id=new_id("cand"),
                            parent_version=version.id,
                            proposer=self.name,
                            change_summary=f"ladder demote {demote} for overprovisioned",
                            sites=sites,
                            document=doc,
                            finding_refs=[
                                f.id
                                for f in findings
                                if f.class_name == "overprovisioned"
                            ],
                        )
                        cand.compute_digest()
                        candidates.append(cand)
        return candidates
