"""RSI orchestrator: observe -> diagnose -> propose -> evaluate -> promote."""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from recipe_lab.rsi.adapters_builtin import (
    HeuristicDiagnoser,
    MemoryActuator,
    MemoryEvidence,
    PassThroughEvaluator,
    StaticInventory,
)
from recipe_lab.rsi.bootstrap import bootstrap_version
from recipe_lab.rsi.graduation import GraduationState, check_graduation
from recipe_lab.rsi.ids import new_id, utc_ts
from recipe_lab.rsi.models import (
    AutonomyMode,
    Candidate,
    CandidateSite,
    Finding,
    IntentSpec,
    IterationResult,
    ResolvedGoal,
    Version,
)
from recipe_lab.rsi.monitors import check_canary_monitors
from recipe_lab.rsi.mutate import apply_sites
from recipe_lab.rsi.registry import (
    build_registry,
    collect_candidates,
    feasible_best,
    measured_pass,
)
from recipe_lab.rsi.resolve import resolve_goal
from recipe_lab.rsi.store import FileLedger, FileVersionStore
from recipe_lab.rsi.validate import CandidateValidator

try:
    import fcntl
except ImportError:  # no flock (Windows): one process per workdir is on the operator
    fcntl = None  # type: ignore[assignment]


# What an actuator reports for a document it deployed
DEPLOYED = frozenset({"applied", "rolled_back"})


class NotDeployed(RuntimeError):
    """The Router did not take a recipe RSI has to have live to go on."""


class WorkdirBusy(RuntimeError):
    """Another process holds the workdir: its run, rollback or approval."""


def _baseline_of(metrics: dict[str, float]) -> dict[str, float]:
    """The active version's metrics a data tier measured beside the candidate's,
    on the same draw, or nothing when the tier recorded none."""
    keys = {
        "quality": "base_quality",
        "cost": "base_cost",
        "p95_ms": "base_p95_ms",
        "error_rate": "base_error_rate",
    }
    if not all(v in metrics for v in keys.values()):
        return {}
    return {k: float(metrics[v]) for k, v in keys.items()}


@dataclass
class CircuitBreaker:
    """Freezes auto promotion after a rollback storm; half-opens after a cooldown."""

    open: bool = False
    failures: int = 0
    threshold: int = 3
    cooldown_runs: int = 2
    _skipped: int = 0

    def record_rollback(self) -> None:
        self.failures += 1
        if self.failures >= self.threshold:
            self.open = True
            self._skipped = 0

    def reset_success(self) -> None:
        self.failures = 0
        self.open = False
        self._skipped = 0

    def allow(self) -> bool:
        """True when a run may proceed (closed, or half-open trial after cooldown)."""
        if not self.open:
            return True
        self._skipped += 1
        if self._skipped > self.cooldown_runs:
            # Half-open: one trial; a further rollback re-opens immediately.
            self.failures = self.threshold - 1
            self.open = False
            self._skipped = 0
            return True
        return False


@dataclass
class RSIOrchestrator:
    intent: IntentSpec
    workdir: Path
    inventory: Any = field(default_factory=StaticInventory)
    evidence: Any = field(default_factory=MemoryEvidence)
    diagnoser: Any = field(default_factory=HeuristicDiagnoser)
    evaluator: Any = field(default_factory=PassThroughEvaluator)
    actuator: Any = field(default_factory=MemoryActuator)
    registry: Any = field(default_factory=build_registry)
    validator: Any = field(default_factory=CandidateValidator)
    graduation_state: GraduationState = field(default_factory=GraduationState)
    promotions_today: int = 0
    baseline_metrics: dict[str, float] = field(
        default_factory=lambda: {
            "quality": 0.88,
            "cost": 0.05,
            "error_rate": 0.015,
            "p95_ms": 900.0,
            "switch_rate": 0.02,
            "strong_share": 0.5,
        }
    )
    _lock: threading.Lock = field(default_factory=threading.Lock)
    circuit: CircuitBreaker = field(default_factory=CircuitBreaker)

    def __post_init__(self) -> None:
        self.workdir = Path(self.workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.ledger = FileLedger(self.workdir / "ledger.jsonl")
        self.versions = FileVersionStore(self.workdir / "versions.json")
        self._goal: ResolvedGoal | None = None
        self._restore_graduation()

    @contextlib.contextmanager
    def _exclusive(self) -> Iterator[None]:
        """This thread's and this process's hold on the workdir. A second process
        (the Dashboard's Run once beside its loop) is refused, not queued, since
        a round can run for as long as its canary soaks."""
        with self._lock:
            if fcntl is None:
                yield
                return
            with (self.workdir / ".lock").open("a") as fh:
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise WorkdirBusy(
                        f"another RSI process holds {self.workdir}"
                    ) from exc
                try:
                    yield
                finally:
                    fcntl.flock(fh, fcntl.LOCK_UN)

    def _count_promotions_today(self) -> None:
        """promotions_today is the UTC day's promotion.applied events in the
        ledger, counted again each time, so promotions another process made
        count, a restart keeps them and each day starts at zero."""
        today = utc_ts()[:10]
        self.promotions_today = sum(
            1
            for row in self.ledger.list(kind="promotion.applied", limit=1_000_000)
            if str(row.get("ts", "")).startswith(today)
        )

    def _restore_graduation(self) -> None:
        """Graduation progress lives in the ledger, so a restart keeps it."""
        rows = self.ledger.list(kind="graduation.state", limit=1)
        if rows:
            st = rows[-1]["payload"]
            for k in (
                "shadow_days",
                "canary_successes",
                "rollback_rate_7d",
                "open_require_human",
                "shadow_since",
            ):
                if k in st:
                    setattr(
                        self.graduation_state,
                        k,
                        type(getattr(self.graduation_state, k))(st[k]),
                    )

    def _deploy(
        self,
        document: dict,
        *,
        mode: str,
        percent: float,
        base_document: dict | None = None,
    ) -> dict | None:
        """Apply through the actuator, and the failure when it did not deploy:
        a version becomes active only once its document is live."""
        try:
            out = self.actuator.apply(
                document,
                mode=mode,
                traffic_percent=percent,
                base_document=base_document,
            )
        except Exception as exc:  # a Router that refuses the config raises
            out = {"status": "error", "detail": f"{type(exc).__name__}: {exc}"}
        status = (out or {}).get("status", "applied")
        if status in DEPLOYED:
            return None
        self.ledger.append(
            "promotion.failed", {"mode": mode, "percent": percent, "result": out}
        )
        return out

    def _shadow_clock(self, *, passed: bool = False) -> None:
        """shadow_days is the time since shadowing first passed. A state from
        before shadow_since existed starts its clock that many days back."""
        st = self.graduation_state
        if not st.shadow_since and (passed or st.shadow_days > 0):
            started = time.time() - st.shadow_days * 86400.0
            st.shadow_since = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started))
        if st.shadow_since:
            since = datetime.strptime(st.shadow_since, "%Y-%m-%dT%H:%M:%SZ")
            since = since.replace(tzinfo=timezone.utc).timestamp()
            st.shadow_days = (time.time() - since) / 86400.0

    def _persist_graduation(self) -> None:
        self.ledger.append(
            "graduation.state", {**self.graduation_state.to_dict(), "at": utc_ts()}
        )

    def plan(self) -> dict[str, Any]:
        self._shadow_clock()
        inv = self.inventory.snapshot(self.intent)
        goal = resolve_goal(self.intent, inv)
        self._goal = goal
        return {
            "intent": self.intent.to_dict(),
            "resolved_goal": {
                "digest": goal.digest,
                "profile": goal.profile,
                "autonomy": goal.autonomy.value,
                "non_inferior_delta": goal.non_inferior_delta,
                "inventory_digest": goal.inventory_digest,
            },
            "inventory": {
                "models": inv.models,
                "eligible": inv.eligible(self.intent.redlines.never_route),
                "digest": inv.digest(),
            },
            "graduation": check_graduation(
                self.intent, self.graduation_state, target=AutonomyMode.AUTO
            ).to_dict(),
            "active_version": (
                None
                if self.versions.get_active() is None
                else self.versions.get_active().to_dict()
            ),
        }

    def status(self) -> dict[str, Any]:
        self._shadow_clock()
        self._count_promotions_today()
        active = self.versions.get_active()
        return {
            "intent_name": self.intent.name,
            "autonomy": self.intent.autonomy.value,
            "active_version": None if active is None else active.id,
            "promotions_today": self.promotions_today,
            "circuit_open": self.circuit.open,
            "graduation_state": self.graduation_state.to_dict(),
            "ledger_tail": self.ledger.top(limit=5),
        }

    def ensure_bootstrap(self) -> dict[str, Any]:
        with self._exclusive():
            return self._ensure_bootstrap_locked()

    def _ensure_bootstrap_locked(self) -> dict[str, Any]:
        if self.versions.get_active() is not None:
            return {"status": "exists", "version": self.versions.get_active().to_dict()}
        inv = self.inventory.snapshot(self.intent)
        goal = resolve_goal(self.intent, inv)
        self._goal = goal
        version = bootstrap_version(self.intent, inv, goal)
        if failed := self._deploy(version.document, mode="full", percent=100):
            return {
                "status": "error",
                "detail": "bootstrap not deployed",
                "result": failed,
            }
        self.versions.put(version, activate=True)
        self.ledger.append(
            "version.bootstrap",
            {"version_id": version.id, "config_digest": version.config_digest},
        )
        return {"status": "bootstrapped", "version": version.to_dict()}

    def set_autonomy(self, mode: str) -> dict[str, Any]:
        self._shadow_clock()
        target = AutonomyMode(mode)
        if target in (AutonomyMode.AUTO, AutonomyMode.CANARY):
            decision = check_graduation(
                self.intent, self.graduation_state, target=target
            )
            if not decision.allowed:
                return {"status": "rejected", "reasons": decision.reasons}
        self.intent.autonomy = target
        self.ledger.append("autonomy.set", {"mode": target.value})
        return {"status": "ok", "mode": target.value}

    def run_once(self) -> IterationResult:
        with self._exclusive():
            # another process may have run since this one last looked
            self._restore_graduation()
            try:
                return self._run_once_locked()
            except NotDeployed as exc:
                return IterationResult(status="apply_failed", detail=str(exc))
            finally:
                self._persist_graduation()

    def _run_once_locked(self) -> IterationResult:
        # graduation reads the clock as it is now, not as the last shadow left it
        self._shadow_clock()
        if not self.circuit.allow():
            return IterationResult(
                status="circuit_open",
                detail="auto promotions frozen after rollback storm",
            )
        boot = self._ensure_bootstrap_locked()
        active = self.versions.get_active()
        if active is None:
            return IterationResult(
                status="apply_failed", detail=str(boot.get("detail") or boot)
            )
        inv = self.inventory.snapshot(self.intent)
        goal = resolve_goal(self.intent, inv)
        self._goal = goal

        if not self.intent.long_loop.enabled:
            return IterationResult(
                status="long_loop_disabled", detail="short loop only"
            )

        bundle = self.evidence.query("latest", goal)
        findings = self.diagnoser.diagnose(bundle, goal, active)
        # Mark handoff for require_human classes.
        for f in findings:
            if f.class_name in self.intent.redlines.require_human:
                f.handoff = True
        self.graduation_state.open_require_human = sum(1 for f in findings if f.handoff)
        for f in findings:
            self.ledger.append("finding", f.to_dict())

        # Ungated search proposers (e.g. d3_stage_bo) must still run when stats
        # find nothing: empty diagnose must not freeze long-loop evolution.
        if not findings:
            ungated = [
                n
                for n in self.intent.long_loop.proposers
                if getattr(self.registry.get(n), "ungated", False)
            ]
            if ungated:
                synth = Finding(
                    id=new_id("fnd"),
                    class_name="optimize",
                    severity="low",
                    scope={"reason": "no_stat_findings"},
                    support=max(1, len(bundle.items)),
                    evidence_refs=[f"evidence:{bundle.window}"],
                    recommended_proposer=ungated[0],
                    metric_delta={"n_items": float(len(bundle.items))},
                )
                findings = [synth]
                self.ledger.append("finding", synth.to_dict())
            else:
                self._maybe_graduate_short_loop(active, goal)
                return IterationResult(status="no_findings", findings=[])

        if all(f.handoff for f in findings):
            return IterationResult(
                status="handoff",
                findings=findings,
                detail="all findings require human",
            )

        actionable = [f for f in findings if not f.handoff]
        candidates = collect_candidates(
            actionable, active, goal, inv, self.intent, self.registry, self.validator
        )
        for c in candidates:
            self.ledger.append("candidate", c.to_dict())

        if not candidates:
            return IterationResult(
                status="no_candidates",
                findings=findings,
                detail="proposers produced nothing legal",
            )

        autonomy = self.intent.autonomy
        # live traffic only after graduation: a canary or auto run that has not
        # graduated is evaluated, and tracked, as shadow
        decision = check_graduation(self.intent, self.graduation_state, target=autonomy)
        if autonomy == AutonomyMode.AUTO and not decision.allowed:
            # auto needs canary successes, which only canary runs collect: an
            # auto intent that has graduated to canary runs as canary
            to_canary = check_graduation(
                self.intent, self.graduation_state, target=AutonomyMode.CANARY
            )
            if to_canary.allowed:
                autonomy, decision = AutonomyMode.CANARY, to_canary
        live_allowed = autonomy in {AutonomyMode.CANARY, AutonomyMode.AUTO} and (
            decision.allowed
        )
        tiers = ["validate", "replay"]
        if autonomy in {
            AutonomyMode.SHADOW,
            AutonomyMode.CANARY,
            AutonomyMode.AUTO,
            AutonomyMode.PROPOSE,
        }:
            tiers.append("shadow")
        if live_allowed:
            tiers.extend(["live", "canary"])

        verdicts = []
        for cand in candidates:
            verdicts.extend(self.evaluator.evaluate(cand, tiers, active, goal))
        for v in verdicts:
            self.ledger.append("verdict", v.to_dict())

        picked = feasible_best(candidates, verdicts, goal)
        for hook in getattr(self, "round_hooks", ()):
            hook(candidates, verdicts, picked)
        result = IterationResult(
            findings=findings,
            candidates=candidates,
            verdicts=verdicts,
            picked=picked,
        )
        if picked is None:
            result.status = "no_feasible"
            return result

        if autonomy == AutonomyMode.OBSERVE:
            result.status = "observed"
            result.detail = "observe-only; no actuation"
            return result
        if autonomy == AutonomyMode.PROPOSE:
            result.status = "proposed"
            result.promotion = {"needs_approval": True, "candidate_id": picked.id}
            self.ledger.append(
                "approval_needed",
                {"candidate_id": picked.id, "digest": picked.config_digest},
            )
            return result

        # shadow / canary / auto
        blocked = autonomy in {AutonomyMode.CANARY, AutonomyMode.AUTO} and not (
            live_allowed
        )
        if blocked:
            # Fall back to shadow tracking.
            autonomy = AutonomyMode.SHADOW

        if autonomy == AutonomyMode.SHADOW:
            shadow = self._materialize_version(
                picked, active, goal, verdicts, mode="shadow"
            )
            self.actuator.apply(shadow.document, mode="shadow", traffic_percent=0)
            self.versions.put(shadow, activate=False)
            # the days since shadowing passed first, whatever the loop's period
            self._shadow_clock(passed=True)
            result.status = "blocked_by_graduation" if blocked else "shadowed"
            if blocked:
                result.detail = "; ".join(decision.reasons)
            result.promotion = {"version_id": shadow.id, "mode": "shadow"}
            return result

        # canary / auto promotion saga
        self._count_promotions_today()
        if self.promotions_today >= self.intent.schedule.max_promotions_per_day:
            result.status = "rate_limited"
            return result

        canary_verdicts = [
            v for v in verdicts if v.candidate_id == picked.id and v.tier == "canary"
        ]
        # what was measured: the canary's, else the latest data tier's, which a
        # feasible candidate always has
        canary_metrics = (
            canary_verdicts[-1].metrics
            if canary_verdicts
            else measured_pass(verdicts, picked.id).metrics
        )
        measured = getattr(self.evaluator, "baseline_metrics", None)
        baseline_now = (
            (measured(active, goal) if callable(measured) and canary_verdicts else {})
            or _baseline_of(canary_metrics)
            or self.baseline_metrics
        )
        lat_cfg = (goal.constraints or {}).get("latency") or {}
        trips = check_canary_monitors(
            baseline_now,
            canary_metrics,
            non_inferior_delta=goal.non_inferior_delta,
            latency_blowup=float(lat_cfg.get("p95_blowup", 1.5)),
        )
        if trips:
            self.ledger.append(
                "promotion.regressed",
                {"candidate_id": picked.id, "trips": [t.to_dict() for t in trips]},
            )
            self.circuit.record_rollback()
            result.status = "canary_failed"
            result.detail = str([t.name for t in trips])
            result.promotion = {
                "rolled_back": True,
                "trips": [t.to_dict() for t in trips],
            }
            return result

        mode = "canary" if autonomy == AutonomyMode.CANARY else "full"
        percent = goal.canary_traffic_percent if mode == "canary" else 100.0
        new_ver = self._materialize_version(picked, active, goal, verdicts, mode=mode)
        new_ver.traffic_percent = percent
        new_ver.rollback_target = active.id
        if failed := self._deploy(
            new_ver.document,
            mode=mode,
            percent=percent,
            base_document=active.document if mode == "canary" else None,
        ):
            result.status = "apply_failed"
            result.detail = str(failed.get("status"))
            result.promotion = {"version_id": new_ver.id, "result": failed}
            return result
        self.versions.put(new_ver, activate=True)
        self.promotions_today += 1
        if mode == "canary":
            self.graduation_state.canary_successes += 1
        else:
            self.graduation_state.canary_successes += 1
            self.circuit.reset_success()
            # Update baseline metrics from successful promote.
            if canary_metrics:
                self.baseline_metrics.update(
                    {k: float(v) for k, v in canary_metrics.items()}
                )
        self.ledger.append(
            "promotion.applied",
            {
                "version_id": new_ver.id,
                "parent": active.id,
                "mode": mode,
                "percent": percent,
            },
        )
        result.status = "promoted"
        result.promotion = {"version_id": new_ver.id, "mode": mode, "percent": percent}
        self._maybe_graduate_short_loop(new_ver, goal)
        return result

    def approve(self, candidate_id: str) -> IterationResult:
        """Promote a previously proposed candidate (propose mode)."""
        with self._exclusive():
            active = self.versions.get_active()
            if active is None:
                return IterationResult(status="error", detail="no active version")
            # Reconstruct from ledger.
            cand_row = None
            for row in self.ledger.list(kind="candidate", limit=500):
                if row.get("payload", {}).get("id") == candidate_id:
                    cand_row = row["payload"]
            if cand_row is None:
                return IterationResult(status="error", detail="candidate not found")
            sites = [
                CandidateSite(path=s["path"], from_value=s["from"], to_value=s["to"])
                for s in cand_row.get("sites") or []
            ]
            cand = Candidate(
                id=cand_row["id"],
                parent_version=cand_row["parent_version"],
                proposer=cand_row["proposer"],
                change_summary=cand_row["change_summary"],
                sites=sites,
                document=dict(cand_row.get("document") or {}),
                finding_refs=list(
                    (cand_row.get("provenance") or {}).get("finding_refs") or []
                ),
                config_digest=cand_row.get("config_digest", ""),
            )
            inv = self.inventory.snapshot(self.intent)
            goal = resolve_goal(self.intent, inv)
            verdicts = self.evaluator.evaluate(
                cand, ["validate", "replay"], active, goal
            )
            for v in verdicts:
                self.ledger.append("verdict", v.to_dict())
            # approval promotes what passes again on the current version
            if feasible_best([cand], verdicts, goal) is None:
                self.ledger.append(
                    "promotion.rejected",
                    {"candidate_id": cand.id, "reason": "not feasible again"},
                )
                return IterationResult(
                    status="rejected",
                    candidates=[cand],
                    verdicts=verdicts,
                    detail="the candidate is not feasible on validate and replay now",
                )
            new_ver = self._materialize_version(
                cand, active, goal, verdicts, mode="full"
            )
            if failed := self._deploy(new_ver.document, mode="full", percent=100):
                return IterationResult(
                    status="apply_failed",
                    candidates=[cand],
                    verdicts=verdicts,
                    detail=str(failed.get("status")),
                )
            self.versions.put(new_ver, activate=True)
            self.ledger.append("promotion.approved", {"version_id": new_ver.id})
            return IterationResult(
                status="promoted",
                candidates=[cand],
                verdicts=verdicts,
                picked=cand,
                promotion={"version_id": new_ver.id, "mode": "full"},
            )

    def rollback(self, version_id: str | None = None) -> dict[str, Any]:
        with self._exclusive():
            active = self.versions.get_active()
            target_id = version_id or (active.rollback_target if active else None)
            if not target_id:
                return {"status": "error", "detail": "no rollback target"}
            target = self.versions.get(target_id)
            if target is None:
                return {"status": "error", "detail": f"unknown version {target_id}"}
            # deploying the target's document is the rollback: the Router's own
            # rollback takes only its config versions, never an RSI version id
            if failed := self._deploy(target.document, mode="full", percent=100):
                return {
                    "status": "error",
                    "detail": f"{target_id} not deployed",
                    "result": failed,
                }
            self.versions.activate(target_id)
            self.circuit.record_rollback()
            self.ledger.append(
                "promotion.rollback",
                {"to": target_id, "from": None if active is None else active.id},
            )
            return {"status": "ok", "active": target_id}

    def _materialize_version(
        self,
        candidate: Candidate,
        parent: Version,
        goal: ResolvedGoal,
        verdicts: Sequence,
        *,
        mode: str,
    ):
        ver = Version(
            id=new_id("ver"),
            parent_id=parent.id,
            candidate_id=candidate.id,
            verdict_ids=[v.id for v in verdicts if v.candidate_id == candidate.id],
            config_digest=candidate.config_digest,
            resolved_goal_digest=goal.digest,
            document=candidate.document,
            traffic_mode=mode,
            traffic_percent=0.0 if mode == "shadow" else 100.0,
            rollback_target=parent.id,
        )
        return ver

    def _maybe_graduate_short_loop(self, version, goal: ResolvedGoal) -> None:
        """Auto observe->apply when reliability looks healthy."""
        recipes = version.document.get("recipes") or []
        if not recipes:
            return
        decisions = recipes[0].get("decisions") or []
        if not decisions:
            return
        mode = (decisions[0].get("adaptations") or {}).get("mode")
        if mode != "observe":
            return
        if self.baseline_metrics.get("error_rate", 1) > goal.max_error_rate:
            return
        if self.baseline_metrics.get("switch_rate", 1) > 0.1:
            return
        sites = [
            CandidateSite(
                path="recipes[name=rsi_bootstrap].decisions[name=default].adaptations.mode",
                from_value="observe",
                to_value="apply",
            )
        ]
        doc = apply_sites(version.document, sites)
        parent = (
            self.versions.get(version.parent_id)
            if version.traffic_mode == "canary" and version.parent_id
            else None
        )
        if self._deploy(
            doc,
            mode=version.traffic_mode,
            percent=version.traffic_percent,
            base_document=parent.document if parent is not None else None,
        ):
            return
        version.document = doc
        self.versions.put(
            version,
            activate=self.versions.get_active()
            and self.versions.get_active().id == version.id,
        )
        self.ledger.append(
            "short_loop.graduated",
            {"version_id": version.id, "mode": "apply", "ts": utc_ts()},
        )
