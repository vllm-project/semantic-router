"""RSI ports (hexagonal interfaces). Adapters wrap existing tools."""

from __future__ import annotations

from typing import Protocol, Sequence

from recipe_lab.rsi.models import (
    Candidate,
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
    ) -> dict: ...

    def rollback(self, version_id: str) -> dict: ...

    def current_config(self) -> dict: ...


class LedgerPort(Protocol):
    def append(self, kind: str, payload: dict) -> str: ...

    def list(self, kind: str | None = None, limit: int = 100) -> list[dict]: ...

    def top(self, limit: int = 10) -> list[dict]: ...


class VersionStorePort(Protocol):
    def get_active(self) -> Version | None: ...

    def put(self, version: Version) -> None: ...

    def get(self, version_id: str) -> Version | None: ...

    def list(self) -> list[Version]: ...
