"""Dispatch adapter training to an agent- or user-supplied GPU trainer."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

from cli.rsi.model.package import load_adapter_package

REFERENCE = Path(__file__).resolve().parent / "reference" / "TRAINING.md"


class ExternalTrainer:
    name = "external"

    def __init__(self, command: str) -> None:
        self.command = command

    def train(
        self,
        *,
        adapter_name: str,
        snapshot: Path,
        destination: Path,
        base_revision: str,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        destination.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["VLLM_SR_ADAPTER_NAME"] = adapter_name
        env["VLLM_SR_BASE_REVISION"] = base_revision
        completed = subprocess.run(
            [
                self.command,
                "--adapter",
                adapter_name,
                "--snapshot",
                str(snapshot),
                "--out",
                str(destination),
            ],
            check=False,
            capture_output=True,
            text=True,
            env=env,
            timeout=int(params.get("timeout") or 3600),
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "trainer failed").strip()
            raise ValueError(detail[-2000:])
        return load_adapter_package(destination)


def train_adapter(
    *,
    adapter_name: str,
    snapshot: Path,
    destination: Path,
    base_revision: str = "local",
    params: dict[str, Any] | None = None,
    trainer: ExternalTrainer | None = None,
) -> dict[str, Any]:
    selected = trainer or build_trainer()
    return selected.train(
        adapter_name=adapter_name,
        snapshot=snapshot,
        destination=destination,
        base_revision=base_revision,
        params=params or {},
    )


def build_trainer() -> ExternalTrainer:
    command = os.environ.get("VLLM_SR_SIGNAL_TRAINER", "").strip()
    if not command:
        raise ValueError(
            "vllm-sr does not ship a signal-model trainer; train on GPU with the RSI agent "
            f"and follow {REFERENCE}"
        )
    return ExternalTrainer(command)
