"""Hexagonal ports for the inner RSI campaign kernel.

The kernel judges a campaign. Proposers, trainers, evaluators, runtimes,
surfaces, actuators, and ledgers stay behind these ports so Codex, InferRSI,
or a human can plug in without importing the kernel internals.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol


class ProposerPort(Protocol):
    """Suggests or materializes one candidate for the frozen campaign layer."""

    name: str

    def propose(self, request: dict[str, Any]) -> dict[str, Any]: ...


class TrainerPort(Protocol):
    """Produces a signal-model adapter package. The kernel only checks it."""

    name: str

    def train(
        self,
        *,
        adapter_name: str,
        snapshot: Path,
        destination: Path,
        base_revision: str,
        params: dict[str, Any],
    ) -> dict[str, Any]: ...


class EvaluatorPort(Protocol):
    """Measures one candidate against the frozen sr-bench contract."""

    def evaluate(
        self,
        *,
        intent: dict[str, Any],
        workdir: Path,
        frozen_scope: dict[str, Any] | None = None,
        measure_plan: Path | None = None,
    ) -> dict[str, Any]: ...


class SurfacePort(Protocol):
    """Mutable campaign artifacts that are not source or config."""

    def adapter_path(self, campaign_dir: Path) -> Path | None: ...

    def adapter_digest(self, campaign_dir: Path) -> str: ...

    def prepare_config(
        self,
        *,
        config_path: Path,
        attempt_dir: Path,
        campaign_dir: Path,
        model_root: Path | None,
        adapter_path: Path | None,
    ) -> Path: ...

    def snapshot_files(self) -> tuple[str, ...]: ...

    def snapshot_dirs(self) -> tuple[str, ...]: ...


class LedgerPort(Protocol):
    """Append-only campaign history."""

    def append(self, event: str, payload: dict[str, Any]) -> dict[str, Any]: ...

    def read(self, limit: int = 50) -> list[dict[str, Any]]: ...


class ActuatorPort(Protocol):
    """Snapshots and restores the incumbent workspace."""

    def snapshot(self, workdir: Path, name: str, intent: dict[str, Any]) -> str: ...

    def restore(self, workdir: Path, snapshot: str | Path) -> None: ...
