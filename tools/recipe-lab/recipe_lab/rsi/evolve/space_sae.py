"""Online surrogate-assisted batch search over ConfigSpace (single search entry).

One propose() call owns the whole config search:

  scenario profile → encode knobs → fit forest surrogate → multi-acquisition
  evolutionary batch suggest (NSGA-II) → true calib replay → optional structure
  neighbours (model-set / rules / prune) → Pareto filter → candidates for the gate.

Prune and topology are internal operators, not separate proposers.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from recipe_lab.rsi.configspace import ConfigSpace, SpaceContext
from recipe_lab.rsi.evolve import recipe as R
from recipe_lab.rsi.evolve.candidates import build_candidate
from recipe_lab.rsi.evolve.objective import in_recovery, make_objective, summarize
from recipe_lab.rsi.evolve.space_proposers import build_context
from recipe_lab.rsi.evolve.surrogate_batch import (
    build_encoded_space,
    decode_to_doc,
    encode_doc,
    pareto_front_min,
    suggest_batch,
)
from recipe_lab.rsi.models import (
    Candidate,
    CaseResult,
    Finding,
    IntentSpec,
    InventorySnapshot,
    ResolvedGoal,
    Version,
    _stable_digest,
)
from recipe_lab.rsi.ports import EvidencePort, ReplayBackendPort
from recipe_lab.rsi.validate import (
    doc_validation_errors,
    ensure_decision_models,
)

try:
    from sklearn.ensemble import ExtraTreesRegressor
except ImportError:  # pragma: no cover
    ExtraTreesRegressor = None  # type: ignore[misc, assignment]


def _struct_counts(doc: dict[str, Any]) -> dict[str, int]:
    decs = R.decisions(doc)
    n_models = sum(len(R.model_names(d)) for d in decs)
    n_rules = 0
    for d in decs:
        n_rules += len(d.get("rules") or [])
    plugins = 0
    for recipe in doc.get("recipes") or []:
        if isinstance(recipe, dict):
            plugins += len(recipe.get("plugins") or [])
            for sig in (recipe.get("signals") or {}).values():
                if isinstance(sig, dict):
                    plugins += 1
                elif isinstance(sig, list):
                    plugins += len(sig)
    return {
        "decisions": len(decs),
        "model_refs": n_models,
        "rules": n_rules,
        "signal_slots": plugins,
    }


def _struct_fingerprint(doc: dict[str, Any]) -> list[float]:
    c = _struct_counts(doc)
    names: list[str] = []
    for d in R.decisions(doc):
        names.extend(sorted(R.model_names(d)))
    blob = "|".join(names)
    h = hashlib.sha256(blob.encode()).hexdigest()
    return [
        float(c["decisions"]),
        float(c["model_refs"]),
        float(c["rules"]),
        float(c["signal_slots"]),
        int(h[:8], 16) / 0xFFFFFFFF,
        int(h[8:16], 16) / 0xFFFFFFFF,
    ]


def _rule_domains(doc: dict[str, Any]) -> set[str]:
    out: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "domain" and node.get("name"):
                out.add(str(node["name"]))
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    for d in R.decisions(doc):
        walk(d.get("rules"))
    return out


@dataclass
class ScenarioBrief:
    """Typical user traffic slices that the search must adapt to."""

    shares: dict[str, float]  # domain -> traffic share
    weak: list[str]  # domains with poor empirical quality
    top: list[str]  # highest-share domains
    uncovered: list[str] = field(default_factory=list)

    @property
    def mass(self) -> float:
        return sum(self.shares.values()) or 1.0


def build_scenario(
    evidence: EvidencePort | None,
    goal: ResolvedGoal | None,
    doc: dict[str, Any],
    *,
    top_k: int = 12,
    min_share: float = 0.02,
) -> ScenarioBrief:
    shares: dict[str, float] = {}
    qsum: dict[str, list[float]] = {}
    if evidence is not None:
        try:
            items = evidence.query("latest", goal).items  # type: ignore[arg-type]
        except Exception:
            items = []
        cases: dict[str, str] = {}
        for it in items:
            dom = it.get("domain")
            if not dom:
                continue
            cid = str(it.get("case_id") or id(it))
            cases[cid] = str(dom)
            if "correct" in it:
                qsum.setdefault(str(dom), []).append(float(it["correct"]))
        n = max(len(cases), 1)
        for d in cases.values():
            shares[d] = shares.get(d, 0.0) + 1.0 / n
    shares = {d: s for d, s in shares.items() if s >= min_share}
    top = [d for d, _ in sorted(shares.items(), key=lambda kv: -kv[1])[:top_k]]
    weak = []
    for d in top:
        qs = qsum.get(d) or []
        if len(qs) >= 8 and (sum(qs) / len(qs)) < 0.55:
            weak.append(d)
    covered = _rule_domains(doc)
    uncovered = [d for d in top if d not in covered]
    return ScenarioBrief(shares=shares, weak=weak, top=top, uncovered=uncovered)


def coverage_score(doc: dict[str, Any], scenario: ScenarioBrief) -> float:
    if not scenario.shares:
        return 1.0
    covered = _rule_domains(doc)
    hit = sum(s for d, s in scenario.shares.items() if d in covered)
    return hit / scenario.mass


def summarize_scenario(
    results: Sequence[CaseResult], scenario: ScenarioBrief
) -> dict[str, float]:
    """Uniform summary, with extra weight on typical / weak scenario groups."""
    base = summarize(results)
    if not scenario.shares or not results:
        return base
    # Weight cases whose group matches a typical domain.
    w_q = w_c = w = 0.0
    for r in results:
        g = str(getattr(r, "group", "") or "")
        wt = 1.0 + 3.0 * scenario.shares.get(g, 0.0)
        if g in scenario.weak:
            wt += 2.0
        w_q += wt * float(r.correct)
        w_c += wt * float(r.cost)
        w += wt
    if w <= 0:
        return base
    out = dict(base)
    out["quality"] = w_q / w
    out["cost"] = w_c / w
    out["scenario_coverage"] = 0.0  # filled by caller with doc coverage
    return out


def make_scenario_objective(
    goal: ResolvedGoal,
    reference: dict[str, float],
    scenario: ScenarioBrief,
    *,
    cover_weight: float = 0.15,
    complexity_weight: float = 0.002,
) -> Callable[[dict[str, float], dict[str, Any]], float]:
    base = make_objective(goal, reference)
    ref_size = max(
        float(reference.get("n_components") or 0.0),
        1.0,
    )

    def score(metrics: dict[str, float], doc: dict[str, Any]) -> float:
        y = base(metrics)
        cov = coverage_score(doc, scenario)
        counts = _struct_counts(doc)
        # Prefer lean configs once quality holds: decisions + model_refs + rules.
        size = (
            counts["decisions"]
            + counts["model_refs"]
            + counts["rules"]
            + 0.25 * counts["signal_slots"]
        )
        lean = max(0.0, (ref_size - size) / ref_size)
        # Push search to cover typical domains and shed unused structure.
        return y + cover_weight * cov + complexity_weight * 10.0 * lean

    return score


class FeatureEncoder:
    def __init__(self) -> None:
        self._paths: list[str] = []
        self._kinds: dict[str, str] = {}
        self._bounds: dict[str, tuple[float, float]] = {}
        self._enums: dict[str, tuple[Any, ...]] = {}

    def fit_schema(self, params: Sequence[Any], docs: Sequence[dict[str, Any]]) -> None:
        for p in params:
            if p.path in self._kinds:
                continue
            self._kinds[p.path] = p.kind
            if p.kind in ("float", "int") and p.lo is not None and p.hi is not None:
                self._bounds[p.path] = (float(p.lo), float(p.hi))
            if p.kind in ("enum", "bool"):
                choices = tuple(p.choices) if p.choices else (False, True)
                self._enums[p.path] = choices
        for path in sorted({p.path for p in params}):
            if path not in self._paths:
                self._paths.append(path)
        for doc in docs:
            for path in self._paths:
                if path in self._bounds:
                    continue
                try:
                    from recipe_lab.rsi.docpath import get_path

                    v = get_path(doc, path)
                except Exception:
                    continue
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    self._bounds[path] = (float(v) * 0.25, max(float(v) * 4.0, 1.0))

    def transform(self, doc: dict[str, Any]) -> list[float]:
        from recipe_lab.rsi.docpath import get_path

        vec: list[float] = []
        for path in self._paths:
            kind = self._kinds.get(path, "float")
            try:
                raw = get_path(doc, path)
            except Exception:
                raw = None
            if kind in ("float", "int"):
                lo, hi = self._bounds.get(path, (0.0, 1.0))
                span = hi - lo if hi > lo else 1.0
                try:
                    v = float(raw) if raw is not None else lo
                except (TypeError, ValueError):
                    v = lo
                vec.append((v - lo) / span)
            elif kind == "bool":
                vec.append(1.0 if bool(raw) else 0.0)
            else:
                choices = self._enums.get(path) or ()
                if raw in choices and choices:
                    vec.append(choices.index(raw) / max(len(choices) - 1, 1))
                else:
                    vec.append(0.0)
        vec.extend(_struct_fingerprint(doc))
        return vec

    def to_dict(self) -> dict[str, Any]:
        return {
            "paths": self._paths,
            "kinds": self._kinds,
            "bounds": {k: list(v) for k, v in self._bounds.items()},
            "enums": {k: list(v) for k, v in self._enums.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FeatureEncoder":
        enc = cls()
        enc._paths = list(data.get("paths") or [])
        enc._kinds = dict(data.get("kinds") or {})
        enc._bounds = {
            k: (float(v[0]), float(v[1])) for k, v in (data.get("bounds") or {}).items()
        }
        enc._enums = {k: tuple(v) for k, v in (data.get("enums") or {}).items()}
        return enc


@dataclass
class Observation:
    digest: str
    x: list[float]
    y: float
    quality: float
    cost: float
    origin: str
    counts: dict[str, int] = field(default_factory=dict)


class PersistentSAEState:
    def __init__(self, path: Path | None) -> None:
        self.path = Path(path) if path else None
        self.observations: list[Observation] = []
        self.elites: list[dict[str, Any]] = []
        self.encoder = FeatureEncoder()
        self.trajectory: list[dict[str, Any]] = []
        self.rounds: int = 0
        self.stall_rounds: int = 0
        if self.path and self.path.exists():
            self._load()

    def _load(self) -> None:
        assert self.path is not None
        raw = json.loads(self.path.read_text())
        self.encoder = FeatureEncoder.from_dict(raw.get("encoder") or {})
        self.observations = [Observation(**o) for o in raw.get("observations") or []]
        self.elites = list(raw.get("elites") or [])
        self.trajectory = list(raw.get("trajectory") or [])
        self.rounds = int(raw.get("rounds") or 0)
        self.stall_rounds = int(raw.get("stall_rounds") or 0)

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        obs = self.observations[-4000:]
        self.path.write_text(
            json.dumps(
                {
                    "encoder": self.encoder.to_dict(),
                    "observations": [o.__dict__ for o in obs],
                    "elites": self.elites[-32:],
                    "trajectory": self.trajectory[-500:],
                    "rounds": self.rounds,
                    "stall_rounds": self.stall_rounds,
                },
                ensure_ascii=False,
            )
        )

    def add_obs(
        self,
        doc: dict[str, Any],
        y: float,
        quality: float,
        cost: float,
        origin: str,
        x: list[float] | None = None,
    ) -> None:
        dig = _stable_digest(doc)
        if any(o.digest == dig for o in self.observations):
            return
        self.observations.append(
            Observation(
                digest=dig,
                x=x if x is not None else self.encoder.transform(doc),
                y=float(y),
                quality=float(quality),
                cost=float(cost),
                origin=origin,
                counts=_struct_counts(doc),
            )
        )

    def remember_elite(self, doc: dict[str, Any]) -> None:
        dig = _stable_digest(doc)
        self.elites = [e for e in self.elites if _stable_digest(e) != dig]
        self.elites.append(copy.deepcopy(doc))
        if len(self.elites) > 32:
            self.elites = self.elites[-32:]

    def log_round(self, row: dict[str, Any]) -> None:
        self.trajectory.append(row)


class ForestSurrogate:
    def __init__(self, rng: random.Random, n_estimators: int = 64) -> None:
        self.rng = rng
        self.n_estimators = n_estimators
        self._model: Any = None
        self._ys: list[float] = []
        self._xs: list[list[float]] = []
        self._width = 0

    @property
    def ready(self) -> bool:
        return len(self._ys) >= 8 and self._model is not None

    def fit(self, xs: Sequence[Sequence[float]], ys: Sequence[float]) -> None:
        self._ys = list(ys)
        self._xs = [list(x) for x in xs]
        if len(ys) < 8 or ExtraTreesRegressor is None:
            self._model = None
            return
        width = max((len(x) for x in xs), default=0)
        self._width = width
        X = [list(x)[:width] + [0.0] * (width - len(x)) for x in xs]
        self._model = ExtraTreesRegressor(
            n_estimators=self.n_estimators,
            random_state=self.rng.randint(0, 10**9),
            min_samples_leaf=2,
            n_jobs=1,
        )
        self._model.fit(X, list(ys))

    def _pad(self, x: Sequence[float]) -> list[float]:
        width = max(self._width, len(x), max((len(sx) for sx in self._xs), default=0))
        # Growing schema: drop stale forest so the next fit rebuilds.
        if self._model is not None and width != self._width:
            self._model = None
            self._width = width
        return list(x)[:width] + [0.0] * (width - len(x))

    def predict(self, x: Sequence[float]) -> tuple[float, float]:
        xv = self._pad(x)
        if self._model is None:
            if not self._ys:
                return 0.0, 1.0
            num = den = 0.0
            for sx, sy in zip(self._xs, self._ys):
                sv = list(sx)[: len(xv)] + [0.0] * (len(xv) - len(sx))
                d = math.sqrt(sum((a - b) ** 2 for a, b in zip(xv, sv)) + 1e-9)
                w = 1.0 / d
                num += w * sy
                den += w
            return num / den, 1.0
        preds = [t.predict([xv])[0] for t in self._model.estimators_]
        mu = sum(preds) / len(preds)
        var = sum((p - mu) ** 2 for p in preds) / max(len(preds) - 1, 1)
        return float(mu), float(math.sqrt(var) + 1e-6)


def _fallback_models(ctx: SpaceContext) -> list[str]:
    blocked = set(ctx.never_route or ())
    return [m for m in (list(ctx.cost_order) or list(ctx.models)) if m not in blocked]


def _legalize(
    doc: dict[str, Any], ctx: SpaceContext
) -> tuple[dict[str, Any], bool]:
    """Guarantee every decision has modelRefs before search/eval/emit."""
    return ensure_decision_models(
        doc, _fallback_models(ctx) or list(ctx.models), never_route=set(ctx.never_route or ())
    )


def _is_valid(doc: dict[str, Any]) -> bool:
    """Match live validator document checks (schema + real recipe shape)."""
    return not doc_validation_errors(doc)


def _modelset_neighbour(
    doc: dict[str, Any], ctx: SpaceContext, rng: random.Random
) -> tuple[dict[str, Any], str] | None:
    eligible = _fallback_models(ctx) or list(ctx.models) or list(ctx.cost_order)
    if not eligible:
        return None
    out = copy.deepcopy(doc)
    _legalize(out, ctx)
    # Prefer decisions that touch uncovered / weak scenario domains.
    focus = list(ctx.extra.get("focus_domains") or [])
    ranked = list(R.decisions(out))
    if not ranked:
        return None
    if focus:

        def score(d: dict[str, Any]) -> int:
            doms = R.decision_domains(d) if hasattr(R, "decision_domains") else []
            return sum(1 for x in doms if x in focus)

        ranked.sort(key=score, reverse=True)
    dec = ranked[0] if focus and ranked else rng.choice(ranked)
    cur = R.model_names(dec) or [eligible[0]]
    pool = [m for m in eligible if m not in cur]
    ops: list[tuple[str, list[str]]] = []
    if len(cur) > 1:
        for m in cur:
            nxt = [x for x in cur if x != m]
            if nxt:
                ops.append((f"drop:{m}", nxt))
    for m in pool:
        ops.append((f"add:{m}", list(cur) + [m]))
        for old in cur:
            nxt = [x for x in cur if x != old] + [m]
            if nxt:
                ops.append((f"swap:{old}->{m}", nxt))
    if not ops:
        return None
    label, new_set = rng.choice(ops)
    if not new_set:
        return None
    order = {m: i for i, m in enumerate(ctx.cost_order or eligible)}
    new_set = sorted(new_set, key=lambda m: order.get(m, len(order)))
    R.set_models(dec, new_set)
    _legalize(out, ctx)
    return out, f"modelset:{label}@{dec.get('name', '?')}"


def _scenario_fill(
    doc: dict[str, Any], ctx: SpaceContext, rng: random.Random
) -> tuple[dict[str, Any], str] | None:
    """Add a domain-scoped decision for an uncovered typical scenario label."""
    uncovered = list(ctx.extra.get("uncovered") or [])
    if not uncovered or not ctx.allow_topology:
        return None
    recipes = doc.get("recipes") or []
    if not recipes or not isinstance(recipes[0], dict):
        return None
    out = copy.deepcopy(doc)
    r = out["recipes"][0]
    ds = r.setdefault("decisions", [])
    if not ds:
        return None
    label = rng.choice(uncovered)
    if label in _rule_domains(out):
        return None
    base = rng.choice(ds)
    sigs = r.setdefault("signals", {}).setdefault("domains", [])
    if label not in {s.get("name") for s in sigs if isinstance(s, dict)}:
        sigs.append({"name": label, "labels": [label], "predicate": {"gte": 0.5}})
    from recipe_lab.rsi.configspace.space import pick_guided

    guided = pick_guided(ctx, label, rng)
    new = copy.deepcopy(base)
    new["name"] = f"{base.get('name', 'd')}__{label}"
    if new["name"] in {d.get("name") for d in ds}:
        return None
    new["priority"] = int(base.get("priority", 0)) + 10
    new["rules"] = {
        "operator": "AND",
        "conditions": [{"type": "domain", "name": label}],
    }
    fb_list = _fallback_models(ctx) or list(ctx.models)
    fb = guided or (fb_list[0] if fb_list else None)
    if not fb:
        return None
    new["modelRefs"] = [{"model": fb}]
    new["algorithm"] = {"type": "static"}
    ds.append(new)
    return out, f"mutate:rules:scenario:{label}"


def _mutate_unified(
    doc: dict[str, Any],
    space: ConfigSpace,
    ctx: SpaceContext,
    rng: random.Random,
    *,
    prefer_structure: bool = False,
    prefer_scenario: bool = False,
) -> tuple[dict[str, Any], str] | None:
    def _finish(hit: tuple[dict[str, Any], str] | None) -> tuple[dict[str, Any], str] | None:
        if hit is None:
            return None
        out, origin = hit
        _legalize(out, ctx)
        if not _is_valid(out):
            return None
        return out, origin

    # When typical domains lack rules, bias hard toward topology growth.
    if prefer_scenario and ctx.extra.get("uncovered"):
        hit = _finish(_scenario_fill(doc, ctx, rng))
        if hit is not None:
            return hit
        movers = [d for d in space.domains if d.name == "rules" and hasattr(d, "mutate")]
        if movers:
            out = copy.deepcopy(doc)
            _legalize(out, ctx)
            # Temporarily limit labels to uncovered so split/rebuild targets them.
            old_labels = ctx.domain_labels
            ctx.domain_labels = list(ctx.extra["uncovered"])
            ok = movers[0].mutate(out, ctx, rng)
            ctx.domain_labels = old_labels
            if ok:
                return _finish((out, "mutate:rules:scenario"))
    p_struct = 0.6 if prefer_structure or prefer_scenario else 0.4
    if rng.random() < p_struct:
        hit = _finish(_modelset_neighbour(doc, ctx, rng))
        if hit is not None:
            return hit
        movers = [d for d in space.domains if hasattr(d, "mutate")]
        if movers:
            # Prefer rules when scenario gaps exist.
            if prefer_scenario:
                rules = [d for d in movers if d.name == "rules"]
                if rules and rng.random() < 0.7:
                    movers = rules
            out = copy.deepcopy(doc)
            _legalize(out, ctx)
            dom = rng.choice(movers)
            if dom.mutate(out, ctx, rng):
                return _finish((out, f"mutate:{dom.name}"))
    try:
        hit = space.mutate(doc, ctx, rng)
    except ValueError:
        # No eligible domain weights (e.g. topology locked): treat as no-op.
        hit = None
    return _finish(hit)


class SpaceSAEProposer:
    """Single search proposer: scenario-aware SAE with built-in prune."""

    name = "space_sae"
    ungated = True

    def __init__(
        self,
        backend: ReplayBackendPort,
        space: ConfigSpace,
        evidence: EvidencePort | None = None,
        *,
        domain_labels: Sequence[str] = (),
        rng: random.Random | None = None,
        state_path: str | Path | None = None,
        pool_size: int = 48,
        true_evals: int = 12,
        generations: int = 6,
        kappa: float = 1.5,
        top_k: int = 3,
        max_evaluations: int | None = None,
        prune: bool = True,
        prune_every: int = 1,
        prune_alpha: float = 0.05,
        prune_cost_tol: float = 0.05,
        prune_protected: Callable[[Any], bool] | None = None,
    ) -> None:
        self.backend = backend
        self.space = space
        self.evidence = evidence
        self.domain_labels = domain_labels
        self.rng = rng or random.Random(0)
        self.state = PersistentSAEState(Path(state_path) if state_path else None)
        self.pool_size = pool_size
        self.true_evals = true_evals
        self.generations = generations
        self.kappa = kappa
        self.top_k = top_k
        self.max_evaluations = max_evaluations
        self.prune = prune
        self.prune_every = max(1, prune_every)
        self.prune_alpha = prune_alpha
        self.prune_cost_tol = prune_cost_tol
        self.prune_protected = prune_protected

    def _try_prune(self, doc: dict[str, Any], goal: ResolvedGoal) -> tuple[dict[str, Any], str] | None:
        if not self.prune:
            return None
        if (self.state.rounds % self.prune_every) != 0:
            return None
        try:
            from recipe_lab.rsi.prune import PruneConfig, Pruner

            cfg = PruneConfig(
                alpha=self.prune_alpha,
                cost_tol=self.prune_cost_tol,
                max_epochs=4,
            )
            res = Pruner(
                self.backend,
                goal,
                cfg,
                protected=self.prune_protected,
            ).run(doc)
        except Exception:
            return None
        if not res.n_removed:
            return None
        return res.document, f"prune:{res.n_removed}"

    def propose(
        self,
        findings: Sequence[Finding],
        version: Version,
        goal: ResolvedGoal,
        inventory: InventorySnapshot,
        intent: IntentSpec,
    ) -> list[Candidate]:
        self.state.rounds += 1
        ctx = build_context(
            inventory, intent, self.evidence, goal, domain_labels=self.domain_labels
        )
        # Search only on legal docs: fill empty modelRefs before any mutate/eval.
        parent = copy.deepcopy(version.document)
        parent, repaired_parent = _legalize(parent, ctx)
        scenario = build_scenario(self.evidence, goal, parent)
        # Steer domains / focus into context for structural operators.
        labels = list(dict.fromkeys([*scenario.top, *list(ctx.domain_labels), *scenario.uncovered]))
        if labels:
            ctx.domain_labels = labels
        ctx.extra = {
            **dict(ctx.extra or {}),
            "uncovered": list(scenario.uncovered),
            "weak": list(scenario.weak),
            "focus_domains": list(dict.fromkeys([*scenario.uncovered, *scenario.weak, *scenario.top[:3]])),
        }

        params = self.space.params(parent, ctx)
        seeds = [parent, *self.state.elites[-8:]]
        self.state.encoder.fit_schema(params, seeds)
        enc = build_encoded_space(params, max_dims=48)

        raw_parent = self.backend.run(parent, "calib")
        ref = summarize_scenario(raw_parent, scenario)
        ref["scenario_coverage"] = coverage_score(parent, scenario)
        # Higher-is-better profile objective (cost_saver / quality_first).
        objective = make_objective(goal, ref)
        # Feasible quality: non-inferior to parent, and never below intent min_quality
        # when the parent already clears that SLO (same metric space as calib).
        parent_q = float(ref["quality"])
        rel_floor = parent_q - float(goal.non_inferior_delta)
        abs_floor = float(goal.min_quality) if goal.min_quality is not None else None
        recovering = in_recovery(goal, parent_q)
        if abs_floor is None:
            floor = rel_floor
        elif parent_q + 1e-12 >= abs_floor:
            floor = max(rel_floor, abs_floor)
        else:
            # Recovery: do not accept quality regressions while climbing the SLO.
            floor = parent_q
        parent_y = float(objective(ref))
        parent_x = self.state.encoder.transform(parent)
        self.state.add_obs(parent, parent_y, ref["quality"], ref["cost"], "parent", parent_x)

        budget = (
            self.max_evaluations
            if self.max_evaluations is not None
            else self.true_evals * max(self.generations, 1)
        )
        used = 0
        # digest -> y_max, quality, cost, counts, coverage
        cache: dict[str, tuple[float, float, float, dict[str, int], float]] = {}
        evaluated: list[tuple[dict[str, Any], str]] = []
        # Knob-space observations for batch suggest (minimization).
        knob_xs: list[Any] = []
        knob_ys: list[float] = []

        def true_eval(doc: dict[str, Any], origin: str) -> float | None:
            nonlocal used
            _legalize(doc, ctx)
            if not _is_valid(doc):
                return None
            dig = _stable_digest(doc)
            if dig in cache:
                return cache[dig][0]
            m = summarize_scenario(self.backend.run(doc, "calib"), scenario)
            used += 1
            cov = coverage_score(doc, scenario)
            m["scenario_coverage"] = cov
            y = float(objective(m))
            counts = _struct_counts(doc)
            cache[dig] = (y, m["quality"], m["cost"], counts, cov)
            x = self.state.encoder.transform(doc)
            self.state.add_obs(doc, y, m["quality"], m["cost"], origin, x)
            if enc is not None:
                knob_xs.append(encode_doc(doc, enc))
                knob_ys.append(-y)  # minimize in knob surrogate
            evaluated.append((copy.deepcopy(doc), origin))
            return y

        stall = int(self.state.stall_rounds)
        need_scenario = bool(scenario.uncovered or scenario.weak)
        true_cap = min(self.true_evals + (4 if stall >= 2 else 0), max(4, budget))

        # Seed evaluations: parent, repair, prune, elites.
        true_eval(parent, "seed")
        if repaired_parent and _is_valid(parent):
            true_eval(copy.deepcopy(parent), "repair:modelRefs")
        pruned = self._try_prune(parent, goal)
        if pruned is not None:
            pdoc, porig = pruned
            _legalize(pdoc, ctx)
            if _is_valid(pdoc):
                true_eval(pdoc, porig)
        for e in self.state.elites[-4:]:
            fixed = copy.deepcopy(e)
            _legalize(fixed, ctx)
            if _is_valid(fixed):
                true_eval(fixed, "elite")

        rounds = max(1, self.generations // 2 + (1 if stall else 0))
        for _ in range(rounds):
            if used >= true_cap:
                break
            batch: list[tuple[dict[str, Any], str]] = []
            # Knob suggestions from multi-acquisition evolutionary batch.
            if enc is not None and knob_xs:
                n_knob = max(2, min(6, true_cap - used))
                for vec in suggest_batch(
                    enc,
                    knob_xs,
                    knob_ys,
                    n_suggest=n_knob,
                    rng=self.rng,
                    pop=48 if stall < 2 else 72,
                    generations=30 if stall < 2 else 45,
                ):
                    doc = decode_to_doc(parent, enc, vec)
                    _legalize(doc, ctx)
                    if _is_valid(doc):
                        batch.append((doc, "batch:knobs"))
            # Structure neighbours (outside the continuous knob vector).
            n_struct = max(1, min(4, true_cap - used))
            for _s in range(n_struct):
                hit = _mutate_unified(
                    parent,
                    self.space,
                    ctx,
                    self.rng,
                    prefer_structure=True,
                    prefer_scenario=need_scenario,
                )
                if hit is not None:
                    batch.append(hit)
            seen_eval: set[str] = set()
            for doc, origin in batch:
                if used >= true_cap:
                    break
                dig = _stable_digest(doc)
                if dig in seen_eval:
                    continue
                seen_eval.add(dig)
                true_eval(doc, origin)

        parent_cov = coverage_score(parent, scenario)
        parent_dig = _stable_digest(parent)
        # Feasible set: quality floor, then Pareto on (-quality, cost) minimization.
        feasible: list[tuple[dict[str, Any], str]] = []
        objs: list[tuple[float, float]] = []
        for doc, origin in evaluated:
            dig = _stable_digest(doc)
            if dig not in cache or dig == parent_dig:
                continue
            y, q, c, _, cov = cache[dig]
            if q < floor - 1e-12:
                continue
            if recovering and q + 1e-12 < parent_q:
                continue
            if need_scenario and cov + 1e-9 < parent_cov and y <= parent_y + 1e-9:
                continue
            # Require a real gain: better objective, or (recovery) higher quality.
            if y <= parent_y + 1e-9 and not (recovering and q > parent_q + 1e-9):
                continue
            feasible.append((doc, origin))
            objs.append((-q, c))
        improved: list[tuple[float, dict[str, Any], str]] = []
        if feasible:
            front = pareto_front_min(objs)
            for i in front:
                doc, origin = feasible[i]
                dig = _stable_digest(doc)
                improved.append((cache[dig][0], doc, origin))
            # quality_then_cost / recovery: prefer quality, then cost; else objective then cost.
            if goal.profile == "quality_then_cost" or recovering:
                improved.sort(
                    key=lambda t: (
                        -cache[_stable_digest(t[1])][1],
                        cache[_stable_digest(t[1])][2],
                        -t[0],
                    )
                )
            else:
                improved.sort(
                    key=lambda t: (
                        0 if t[0] > parent_y + 1e-9 else 1,
                        -t[0],
                        cache[_stable_digest(t[1])][2],
                    )
                )
        # Legalized parent repair only when it is a real digest change and gains.
        if repaired_parent and _is_valid(parent):
            dig = _stable_digest(parent)
            live_dig = _stable_digest(version.document)
            if dig in cache and dig != live_dig and cache[dig][1] + 1e-12 >= floor:
                y_r, q_r = cache[dig][0], cache[dig][1]
                if y_r > parent_y + 1e-9 or (recovering and q_r > parent_q + 1e-9):
                    improved = [(y_r, parent, "repair:modelRefs")] + [
                        t for t in improved if _stable_digest(t[1]) != dig
                    ]

        best_doc = parent
        best_y = parent_y
        for y, doc, _o in improved:
            if y > best_y:
                best_y, best_doc = y, doc

        out: list[Candidate] = []
        parent_counts = _struct_counts(version.document)
        for y, doc, origin in improved[: self.top_k]:
            _legalize(doc, ctx)
            if not _is_valid(doc):
                continue
            dig = _stable_digest(doc)
            if dig not in cache or dig == _stable_digest(version.document):
                continue
            q, c, counts, cov = cache[dig][1], cache[dig][2], cache[dig][3], cache[dig][4]
            delta = {
                k: counts.get(k, 0) - parent_counts.get(k, 0)
                for k in ("decisions", "model_refs", "rules", "signal_slots")
            }
            drifts: list[str] = []
            for p in params[:24]:
                try:
                    a, b = p.read(parent), p.read(doc)
                except Exception:
                    continue
                if a != b and isinstance(a, (int, float)) and isinstance(b, (int, float)):
                    drifts.append(f"{p.path.rsplit('.', 1)[-1]}:{a}->{b}")
                if len(drifts) >= 4:
                    break
            scen_bits = (
                f"scenario cover {parent_cov:.2f}->{cov:.2f}"
                f" top={scenario.top[:4]} uncovered={scenario.uncovered[:4]}"
            )
            summary = (
                f"space-sae via {origin}: calib {parent_y:+.4f}->{y:+.4f} "
                f"(q={q:.3f},c={c:.4f}; struct Δ{delta}; knobs {', '.join(drifts) or 'structural'}; "
                f"{scen_bits}) [{used} true evals, hist={len(self.state.observations)}]"
            )
            cand = build_candidate(self.name, version, doc, summary, findings)
            if cand is None:
                continue
            if doc_validation_errors(cand.document):
                continue
            out.append(cand)
            self.state.remember_elite(doc)

        if out:
            self.state.stall_rounds = 0
        else:
            self.state.stall_rounds = stall + 1

        self.state.log_round(
            {
                "parent_y": parent_y,
                "best_y": best_y if improved else parent_y,
                "true_evals": used,
                "hist": len(self.state.observations),
                "parent_counts": parent_counts,
                "best_counts": _struct_counts(best_doc),
                "n_candidates": len(out),
                "surrogate_ready": len(knob_ys) >= 8,
                "scenario_top": scenario.top,
                "scenario_uncovered": scenario.uncovered,
                "parent_coverage": parent_cov,
                "best_coverage": coverage_score(best_doc, scenario),
                "stall_rounds": self.state.stall_rounds,
                "knob_dims": 0 if enc is None else enc.dim,
                "n_pareto": len(improved),
            }
        )
        self.state.save()
        return out
