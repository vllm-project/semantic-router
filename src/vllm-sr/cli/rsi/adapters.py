"""Bind existing RSI implementations to the campaign-kernel ports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cli.rsi.evaluate import evaluate_candidate
from cli.rsi.model.train import ExternalTrainer, build_trainer, train_adapter
from cli.rsi.snapshot import restore_incumbent, snapshot_incumbent
from cli.rsi.surface import surface_for


class KernelEvaluator:
    def evaluate(
        self,
        *,
        intent: dict[str, Any],
        workdir: Path,
        frozen_scope: dict[str, Any] | None = None,
        measure_plan: Path | None = None,
    ) -> dict[str, Any]:
        return evaluate_candidate(
            intent=intent,
            workdir=workdir,
            frozen_scope=frozen_scope,
            measure_plan=measure_plan,
        )


class SnapshotActuator:
    def snapshot(self, workdir: Path, name: str, intent: dict[str, Any]) -> str:
        surface = surface_for(str(intent.get("layer") or "system"))
        return snapshot_incumbent(
            workdir,
            name,
            intent,
            extra_files=surface.snapshot_files(),
            extra_dirs=surface.snapshot_dirs(),
        )

    def restore(self, workdir: Path, snapshot: str | Path) -> None:
        restore_incumbent(workdir, snapshot)


class ExternalTrainerAdapter:
    name = "external"

    def __init__(self, trainer: ExternalTrainer | None = None) -> None:
        self._trainer = trainer

    def train(
        self,
        *,
        adapter_name: str,
        snapshot: Path,
        destination: Path,
        base_revision: str,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        selected = self._trainer or build_trainer()
        return train_adapter(
            adapter_name=adapter_name,
            snapshot=snapshot,
            destination=destination,
            base_revision=base_revision,
            params=params,
            trainer=selected,
        )
