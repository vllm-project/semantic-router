"""Rule-level threshold proposer: move every predicate site of one signal.

The signal-level proposer (threshold_search) moves a single decision-signal
default. Real recipes instead re-state the threshold inside decision rules,
often under NOT branches (BUG-3: four `difficulty gte 2.5` rule sites across
four decisions, two of them negated, all calibrated to 1.75 in PR #5568).
This proposer finds those sites, moves all of them (or a selected subset of
decisions) to one new value, and records each moved site in the candidate
sidecar so a later verdict can be attributed to the exact wiring change.

Only decision rules are sites: the signal-level `predicate` default is not
perturbed here. Deterministic by construction, like threshold_search.

Rule sites are read inside one recipe of the canonical v0.5 document
(``recipes[].decisions[]``); a document with several recipes needs the recipe
selected by the caller (see :mod:`recipe_lab.core.layout`).
"""

from __future__ import annotations

import copy
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from recipe_lab.core.contract import ContractError
from recipe_lab.core.layout import RecipeRef, find_signal, select_recipe

_PRED_OPS = ("gte", "gt", "lte", "lt")


@dataclass(frozen=True)
class ThresholdSite:
    """One predicate occurrence inside a decision's rules.

    `path` locates the predicate dict from the config root, e.g.
    ("recipes", 0, "decisions", 1, "rules", "conditions", 1, "predicate").
    """

    decision: str
    signal: str
    op: str
    value: float
    negated: bool
    path: tuple
    label: str = ""


@dataclass(frozen=True)
class RuleThresholdCandidate:
    signal_name: str
    op: str
    old_values: tuple[float, ...]
    new_value: float
    sites: tuple[ThresholdSite, ...]
    ref: str
    config: dict[str, Any]
    label: str = ""

    @property
    def signal_ref(self) -> str:
        return f"{self.signal_name}:{self.label}" if self.label else self.signal_name

    def summary(self) -> str:
        olds = "/".join(str(v) for v in self.old_values)
        return (
            f"rule thresholds: signal {self.signal_ref!r} {self.op} {olds} -> "
            f"{self.new_value} ({len(self.sites)} site(s))"
        )


def parse_signal_label(
    signal_name: str, label: str | None = None
) -> tuple[str, str | None]:
    """Parse ``signal`` or ``signal:label`` together with an optional explicit label."""
    if ":" not in signal_name:
        return signal_name, label
    base, embedded = signal_name.split(":", 1)
    if not base or not embedded:
        raise ContractError(f"invalid signal:label reference {signal_name!r}")
    if label is not None and label != embedded:
        raise ContractError(
            f"conflicting signal {signal_name!r} and label {label!r}; specify one"
        )
    return base, embedded


def find_threshold_sites(
    config: dict[str, Any], recipe: RecipeRef | None = None
) -> list[ThresholdSite]:
    """Every decision-rule predicate site of the recipe, in config order.

    Without ``recipe`` a document with a single candidate recipe is assumed;
    several are a contract error.
    """
    if recipe is None:
        recipe = select_recipe(config)
    sites: list[ThresholdSite] = []
    for d_idx, decision in enumerate(recipe.get(config).get("decisions") or []):
        if not isinstance(decision, dict):
            continue
        rules = decision.get("rules")
        if not isinstance(rules, dict):
            continue
        _walk(
            rules,
            str(decision.get("name", f"decision-{d_idx}")),
            False,
            (*recipe.path, "decisions", d_idx, "rules"),
            sites,
        )
    return sites


def _walk(
    node: Any,
    decision_name: str,
    negated: bool,
    path: tuple,
    sites: list[ThresholdSite],
) -> None:
    if not isinstance(node, dict):
        return
    operator = node.get("operator")
    if operator:
        child_negated = negated or operator == "NOT"
        conditions = node.get("conditions")
        if isinstance(conditions, list):
            for c_idx, child in enumerate(conditions):
                _walk(
                    child,
                    decision_name,
                    child_negated,
                    (*path, "conditions", c_idx),
                    sites,
                )
        return
    # A condition without a predicate is a bare signal reference: it uses the
    # signal-level default, whatever its signal family.
    predicate = node.get("predicate")
    if not isinstance(predicate, dict):
        return
    for op in _PRED_OPS:
        if op not in predicate:
            continue
        value = predicate[op]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ContractError(
                f"decision {decision_name!r} rule for signal {node.get('name')!r} "
                f"has a non-numeric {op}: {value!r}"
            )
        sites.append(
            ThresholdSite(
                decision=decision_name,
                signal=str(node.get("name")),
                op=op,
                value=float(value),
                negated=negated,
                path=(*path, "predicate"),
                label=str(node.get("label") or ""),
            )
        )


def group_sites(
    sites: list[ThresholdSite],
) -> dict[tuple[str, str, float], list[ThresholdSite]]:
    """Group by (signal[:label], op, value): the variables a candidate can move."""
    groups: dict[tuple[str, str, float], list[ThresholdSite]] = {}
    for site in sites:
        signal_key = f"{site.signal}:{site.label}" if site.label else site.signal
        groups.setdefault((signal_key, site.op, site.value), []).append(site)
    return groups


def signal_range(
    config: dict[str, Any], signal_name: str, recipe: RecipeRef | None = None
) -> tuple[float, float]:
    """Threshold bounds implied by the signal question; explicit --lo/--hi wins."""
    if recipe is None:
        recipe = select_recipe(config)
    signal = find_signal(config, recipe, signal_name)
    question = signal.get("question") or {}
    qtype = question.get("type")
    if qtype == "score":
        levels = question.get("levels") or []
        if levels:
            return (0.0, float(len(levels) - 1))
    elif qtype in ("noul", "choice", "set"):
        return (0.0, 1.0)
    raise ContractError(
        f"cannot infer the threshold range for signal {signal_name!r}; pass --lo/--hi explicitly"
    )


def select_threshold_sites(
    base_config: dict[str, Any],
    signal_name: str,
    *,
    label: str | None = None,
    decisions: list[str] | None = None,
    allow_partial: bool = False,
    from_value: float | None = None,
    op: str | None = None,
    recipe: RecipeRef | None = None,
) -> tuple[str, list[ThresholdSite]]:
    """Resolve and validate the unambiguous rule sites for one signal/label."""
    if recipe is None:
        recipe = select_recipe(base_config)
    signal, explicit_label = parse_signal_label(signal_name, label)
    sites = [s for s in find_threshold_sites(base_config, recipe) if s.signal == signal]
    if explicit_label is not None:
        sites = [s for s in sites if s.label == explicit_label]
    if from_value is not None:
        sites = [s for s in sites if s.value == float(from_value)]
    if op is not None:
        sites = [s for s in sites if s.op == op]
    elif sites and len({s.op for s in sites}) > 1:
        ops = ", ".join(sorted({s.op for s in sites}))
        raise ContractError(
            f"signal {signal!r} has rule sites with mixed operators ({ops}); pass --op"
        )
    if decisions is not None:
        covered = {s.decision for s in sites}
        missing = [d for d in decisions if d not in covered]
        if missing:
            detail = ", ".join(missing)
            if not allow_partial:
                raise ContractError(
                    f"no rule threshold site for signal {signal!r} in decision(s) {detail}; "
                    "pass --allow-partial to move only the covered decisions"
                )
            print(
                f"warning: no rule threshold site for signal {signal!r} in "
                f"decision(s) {detail}; moving only the covered ones",
                file=sys.stderr,
            )
        sites = [s for s in sites if s.decision in decisions]
    if sites and len({s.label for s in sites}) > 1:
        labels = ", ".join(
            sorted(lbl or "<unlabeled>" for lbl in {s.label for s in sites})
        )
        raise ContractError(
            f"signal {signal!r} has rule sites with mixed labels ({labels}); "
            "pass --label or use '<signal>:<label>'"
        )
    if not sites:
        if explicit_label:
            target = f"{signal}:{explicit_label}"
        elif explicit_label == "":
            target = f"{signal} (unlabeled)"
        else:
            target = signal
        hint = f" at value {from_value}" if from_value is not None else ""
        raise ContractError(
            f"no rule threshold sites for signal {target!r}{hint}; "
            "run with --list-sites to inspect the config"
        )
    return signal, sites


def propose_rule_thresholds(
    base_config: dict[str, Any],
    signal_name: str,
    *,
    values: list[float] | None = None,
    deltas: list[float] | None = None,
    label: str | None = None,
    decisions: list[str] | None = None,
    allow_partial: bool = False,
    from_value: float | None = None,
    op: str | None = None,
    lo: float | None = None,
    hi: float | None = None,
    ref_prefix: str = "config-rev",
    recipe: RecipeRef | None = None,
) -> list[RuleThresholdCandidate]:
    """One candidate per target value; every selected site moves to it.

    values take precedence over deltas. With deltas the selected sites must
    share one old value (otherwise the delta is ambiguous). Clamped to the
    signal range (or explicit lo/hi), rounded to 6 decimals, deduped, and the
    original value is never a candidate.

    ``recipe`` is the recipe whose rules are edited. Without it a document
    with a single candidate recipe is assumed; several are a contract error.
    """
    if values is None and deltas is None:
        raise ContractError("propose_rule_thresholds needs one of values or deltas")
    if recipe is None:
        recipe = select_recipe(base_config)
    signal, sites = select_threshold_sites(
        base_config,
        signal_name,
        label=label,
        decisions=decisions,
        allow_partial=allow_partial,
        from_value=from_value,
        op=op,
        recipe=recipe,
    )
    site_label = sites[0].label
    signal_ref = f"{signal}:{site_label}" if site_label else signal
    old_values = tuple(sorted({s.value for s in sites}))
    if deltas is not None and len(old_values) > 1:
        raise ContractError(
            f"signal {signal_ref!r} rule sites hold mixed values "
            f"({', '.join(str(v) for v in old_values)}); pass --values instead of --deltas"
        )
    if lo is None or hi is None:
        range_lo, range_hi = signal_range(base_config, signal, recipe)
        lo = range_lo if lo is None else lo
        hi = range_hi if hi is None else hi
    if values is not None:
        targets = [round(min(hi, max(lo, float(v))), 6) for v in values]
    else:
        targets = [round(min(hi, max(lo, old_values[0] + float(d))), 6) for d in deltas]
    deduped: list[float] = []
    for target in targets:
        if target not in old_values and target not in deduped:
            deduped.append(target)
    candidates: list[RuleThresholdCandidate] = []
    for new_value in deduped:
        config = copy.deepcopy(base_config)
        for site in sites:
            node: Any = config
            for key in site.path:
                node = node[key]
            node[site.op] = new_value
        candidates.append(
            RuleThresholdCandidate(
                signal_name=signal,
                op=sites[0].op,
                old_values=old_values,
                new_value=new_value,
                sites=tuple(sites),
                ref=f"{ref_prefix}:{signal_ref}={new_value}",
                config=config,
                label=site_label,
            )
        )
    return candidates


def _site_record(site: ThresholdSite, new_value: float) -> dict[str, Any]:
    return {
        "decision": site.decision,
        "signal": site.signal,
        **({"label": site.label} if site.label else {}),
        "op": site.op,
        "from": site.value,
        "to": new_value,
        "negated": site.negated,
    }


def write_candidates(
    candidates: list[RuleThresholdCandidate], output_dir: str | Path
) -> list[Path]:
    """Write each candidate config plus its sidecar metadata; returns config paths."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index, candidate in enumerate(candidates):
        slug = (
            f"{candidate.signal_name}-{candidate.label}"
            if candidate.label
            else candidate.signal_name
        )
        path = out_dir / f"candidate-{index:03d}-{slug}-{candidate.new_value}.yaml"
        with path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(candidate.config, fh, allow_unicode=True, sort_keys=False)
        sidecar = {
            "kind": "config",
            "ref": candidate.ref,
            "change_summary": candidate.summary(),
            "provenance": {"proposer": "rule-threshold", "insight_refs": []},
            "sites": [_site_record(s, candidate.new_value) for s in candidate.sites],
        }
        path.with_suffix(".candidate.json").write_text(
            json.dumps(sidecar, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        paths.append(path)
    return paths
