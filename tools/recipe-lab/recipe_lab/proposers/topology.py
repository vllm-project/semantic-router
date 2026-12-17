"""Topology proposer: split a flat decision when mismatch evidence is strong."""

from __future__ import annotations

import copy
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


class TopologyProposer:
    name = "topology"
    min_support = 20

    def propose(
        self,
        findings: Sequence[Finding],
        version: Version,
        goal: ResolvedGoal,
        inventory: InventorySnapshot,
        intent: IntentSpec,
    ) -> list[Candidate]:
        if (
            not intent.long_loop.topology_enabled
            and "topology" not in intent.long_loop.proposers
        ):
            return []
        structural = [
            f
            for f in findings
            if f.class_name in {"decision_mismatch", "E2_policy", "policy_gap"}
        ]
        support = sum(f.support for f in structural)
        if support < self.min_support:
            return []

        doc = copy.deepcopy(version.document)
        recipes = doc.get("recipes") or []
        if not recipes:
            return []
        decisions = recipes[0].get("decisions") or []
        if len(decisions) != 1:
            # Only auto-split the flat bootstrap case in v1.
            return []
        base = decisions[0]
        refs = list(base.get("modelRefs") or [])
        min_split_models = 2
        if len(refs) < min_split_models:
            return []
        mid = max(1, len(refs) // 2)
        general = copy.deepcopy(base)
        general["name"] = "general"
        specialized = copy.deepcopy(base)
        specialized["name"] = "specialized"
        specialized["modelRefs"] = refs[mid:]
        general["modelRefs"] = refs[:mid]
        # Predicate placeholder: operators/RSI later bind real signals.
        specialized["rules"] = [
            {
                "name": "rsi_split_placeholder",
                "description": "Auto-split pending signal binding",
            }
        ]
        recipes[0]["decisions"] = [general, specialized]
        sites = [
            CandidateSite(
                path="recipes[name=rsi_bootstrap].decisions",
                from_value=["default"],
                to_value=["general", "specialized"],
            )
        ]
        sites = filter_sites_by_redlines(sites, intent.redlines.never_change)
        if not sites:
            return []
        cand = Candidate(
            id=new_id("cand"),
            parent_version=version.id,
            proposer=self.name,
            change_summary=f"split default decision (support={support})",
            sites=sites,
            document=doc,
            finding_refs=[f.id for f in structural],
        )
        cand.compute_digest()
        return [cand]
