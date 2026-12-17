"""Threshold-search proposer: bounded perturbation of decision predicates.

Deterministic by construction: the same base config + deltas always produce
the same candidate set (recipe-lab design §Sub-issue 2). Each
candidate is a full copy of the base recipe config with exactly one signal's
predicate threshold moved — one variable per candidate, so a verdict can be
attributed to that variable. The signal is looked up inside one recipe of the
canonical v0.5 document (``recipes[].signals.<family>[]``); a document with
several recipes needs the recipe selected by the caller (see
:mod:`recipe_lab.core.layout`).

Candidates carry provenance (proposer + the signal they touch) and are plain
YAML config revisions: nothing here talks to a router or a model.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from recipe_lab.core.contract import ContractError
from recipe_lab.core.layout import RecipeRef, find_signal, select_recipe


@dataclass(frozen=True)
class ThresholdCandidate:
    signal_name: str
    old_value: float
    new_value: float
    ref: str
    config: dict[str, Any]

    def summary(self) -> str:
        return f"signal {self.signal_name!r} gte {self.old_value} -> {self.new_value}"


def _predicate_value(signal: dict[str, Any]) -> float:
    predicate = signal.get("predicate")
    if not isinstance(predicate, dict) or "gte" not in predicate:
        raise ContractError(
            f"signal {signal.get('name')!r} has no gte predicate to perturb"
        )
    value = predicate["gte"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(
            f"signal {signal.get('name')!r} gte must be a number, got {value!r}"
        )
    return float(value)


def propose_thresholds(
    base_config: dict[str, Any],
    signal_name: str,
    deltas: list[float],
    *,
    ref_prefix: str = "config-rev",
    lo: float = 0.0,
    hi: float = 1.0,
    recipe: RecipeRef | None = None,
) -> list[ThresholdCandidate]:
    """Generate one candidate per delta, clamped to [lo, hi], baseline dropped.

    ``recipe`` is the recipe whose signal is perturbed. Without it a document
    with a single candidate recipe is assumed; several are a contract error.
    """
    if recipe is None:
        recipe = select_recipe(base_config)
    base_signal = find_signal(base_config, recipe, signal_name)
    old_value = _predicate_value(base_signal)
    candidates: list[ThresholdCandidate] = []
    seen: set[float] = set()
    for delta in deltas:
        new_value = round(min(hi, max(lo, old_value + delta)), 6)
        if new_value == old_value or new_value in seen:
            continue  # the unchanged baseline is not a candidate
        seen.add(new_value)
        config = copy.deepcopy(base_config)
        patched = find_signal(config, recipe, signal_name)
        patched["predicate"]["gte"] = new_value
        candidates.append(
            ThresholdCandidate(
                signal_name=signal_name,
                old_value=old_value,
                new_value=new_value,
                ref=f"{ref_prefix}:{signal_name}={new_value}",
                config=config,
            )
        )
    return candidates


def write_candidates(
    candidates: list[ThresholdCandidate], output_dir: str | Path
) -> list[Path]:
    """Write each candidate config as YAML plus a sidecar metadata JSON
    (`<stem>.candidate.json`) so `run` can carry the proposer's provenance
    into the ledger; returns the config file paths."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index, candidate in enumerate(candidates):
        path = (
            out_dir
            / f"candidate-{index:03d}-{candidate.signal_name}-{candidate.new_value}.yaml"
        )
        with path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(candidate.config, fh, allow_unicode=True, sort_keys=False)
        sidecar = {
            "kind": "config",
            "ref": candidate.ref,
            "change_summary": candidate.summary(),
            "provenance": {"proposer": "threshold-search", "insight_refs": []},
            "sites": [
                {
                    "signal": candidate.signal_name,
                    "op": "gte",
                    "from": candidate.old_value,
                    "to": candidate.new_value,
                }
            ],
        }
        path.with_suffix(".candidate.json").write_text(
            json.dumps(sidecar, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        paths.append(path)
    return paths


DEFAULT_DELTAS = (-0.1, -0.05, 0.05, 0.1)
