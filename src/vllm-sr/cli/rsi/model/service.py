"""Model-layer commands: export, train, bind, and qualify an adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cli.rsi.adapters import ExternalTrainerAdapter
from cli.rsi.contract import candidate_failure, inconclusive, receipt
from cli.rsi.model.data import export_snapshot
from cli.rsi.model.load import bind_adapter, load_binding
from cli.rsi.model.qualify import qualify_adapter
from cli.rsi.paths import STATE_NAME, resolve_session_workdir


class ModelService:
    """Owns adapter artifacts. The campaign kernel only measures the result."""

    def __init__(self, workdir: Path) -> None:
        self.workdir = resolve_session_workdir(workdir)

    def export_data(
        self, source: str, input_path: Path, output_dir: Path
    ) -> dict[str, Any]:
        try:
            snapshot = export_snapshot(source, input_path, output_dir)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            return candidate_failure("data-export", str(exc))
        return receipt("data-export", **snapshot)

    def train_adapter(
        self,
        *,
        adapter_name: str,
        snapshot: Path,
        destination: Path,
        base_revision: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            package = ExternalTrainerAdapter().train(
                adapter_name=adapter_name,
                snapshot=snapshot,
                destination=destination,
                base_revision=base_revision,
                params=params or {},
            )
        except (OSError, ValueError) as exc:
            return candidate_failure("train", str(exc))
        return receipt("train", **package)

    def load_adapter(
        self,
        artifact: Path,
        model_root: Path | None = None,
    ) -> dict[str, Any]:
        try:
            binding = bind_adapter(
                self.workdir,
                artifact,
                model_root=model_root or self._campaign_model_root(),
            )
        except (OSError, ValueError) as exc:
            return candidate_failure("load-adapter", str(exc))
        return receipt("load-adapter", **binding)

    def qualify(self, snapshot: Path, artifact: Path | None = None) -> dict[str, Any]:
        target = artifact
        if target is None:
            binding = load_binding(self.workdir)
            if binding and binding.get("path"):
                target = Path(str(binding["path"]))
        if target is None:
            return inconclusive("qualify", "candidate adapter is required")
        try:
            scored = qualify_adapter(target, snapshot)
        except (OSError, ValueError) as exc:
            return inconclusive("qualify", str(exc))
        return receipt("qualify", **scored)

    def _campaign_model_root(self) -> Path | None:
        state_path = self.workdir / STATE_NAME
        if not state_path.is_file():
            return None
        payload = json.loads(state_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return None
        paths = (payload.get("intent") or {}).get("paths") or {}
        text = str(paths.get("model_root") or "").strip()
        if not text:
            return None
        return Path(text).expanduser()
