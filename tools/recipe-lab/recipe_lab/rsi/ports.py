"""RSI ports (hexagonal interfaces). Adapters wrap existing tools."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from recipe_lab.rsi.models import (
    Candidate,
    CaseResult,
    EvidenceBundle,
    Finding,
    IntentSpec,
    InventorySnapshot,
    ResolvedGoal,
    Verdict,
    Version,
)


class InventoryPort(Protocol):
    def snapshot(self, intent: IntentSpec) -> InventorySnapshot: ...


class EvidencePort(Protocol):
    def query(self, window: str, goal: ResolvedGoal) -> EvidenceBundle: ...


class DiagnosePort(Protocol):
    def diagnose(
        self,
        bundle: EvidenceBundle,
        goal: ResolvedGoal,
        version: Version,
    ) -> list[Finding]: ...


class ProposePort(Protocol):
    name: str

    def propose(
        self,
        findings: Sequence[Finding],
        version: Version,
        goal: ResolvedGoal,
        inventory: InventorySnapshot,
        intent: IntentSpec,
    ) -> list[Candidate]: ...


class EvaluatePort(Protocol):
    def evaluate(
        self,
        candidate: Candidate,
        tiers: Sequence[str],
        baseline: Version,
        goal: ResolvedGoal,
    ) -> list[Verdict]: ...


class ActuatorPort(Protocol):
    def apply(
        self,
        document: dict,
        *,
        mode: str = "full",
        traffic_percent: float = 100.0,
        base_document: dict | None = None,
    ) -> dict: ...

    def rollback(self, version_id: str) -> dict: ...

    def current_config(self) -> dict: ...


class ReplayBackendPort(Protocol):
    """Runs a recipe document over a fixed, split-addressed case set.

    ``split`` is one of ``calib`` (proposers may fit), ``dev`` (gates select),
    ``live`` (fresh draw per ``epoch`` for canary soak). For equal
    ``(split, epoch)`` every document sees the same cases, so results pair up
    by ``case_id``. ``frozen_test`` is never exposed to the control plane.
    """

    def run(
        self, document: dict, split: str, *, epoch: int = 0
    ) -> list[CaseResult]: ...


class LedgerPort(Protocol):
    def append(self, kind: str, payload: dict) -> str: ...

    def list(self, kind: str | None = None, limit: int = 100) -> list[dict]: ...

    def top(self, limit: int = 10) -> list[dict]: ...


class VersionStorePort(Protocol):
    def get_active(self) -> Version | None: ...

    def put(self, version: Version) -> None: ...

    def get(self, version_id: str) -> Version | None: ...

    def list(self) -> list[Version]: ...
