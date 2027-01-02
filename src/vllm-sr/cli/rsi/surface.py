"""Layer surfaces: extra mutable artifacts beyond source and config."""

from __future__ import annotations

from pathlib import Path

from cli.rsi.model.load import BINDING_NAME, load_binding
from cli.rsi.model.overlay import (
    OVERLAY_DIR,
    bind_runtime_config,
    materialize_runtime_model,
    overlay_root,
)
from cli.rsi.planes import normalize_layer
from cli.rsi.ports import SurfacePort


class FrozenSurface:
    """Recipe and System campaigns mutate source or config, not adapters."""

    def adapter_path(self, campaign_dir: Path) -> Path | None:
        return None

    def adapter_digest(self, campaign_dir: Path) -> str:
        return ""

    def prepare_config(
        self,
        *,
        config_path: Path,
        attempt_dir: Path,
        campaign_dir: Path,
        model_root: Path | None,
        adapter_path: Path | None,
    ) -> Path:
        return config_path

    def snapshot_files(self) -> tuple[str, ...]:
        return ()

    def snapshot_dirs(self) -> tuple[str, ...]:
        return ()


class ModelSurface:
    """Model campaigns bind a candidate adapter and overlay the signal model."""

    def adapter_path(self, campaign_dir: Path) -> Path | None:
        binding = load_binding(campaign_dir)
        if binding and binding.get("path"):
            return Path(str(binding["path"]))
        return None

    def adapter_digest(self, campaign_dir: Path) -> str:
        binding = load_binding(campaign_dir)
        return str((binding or {}).get("package_digest") or "")

    def prepare_config(
        self,
        *,
        config_path: Path,
        attempt_dir: Path,
        campaign_dir: Path,
        model_root: Path | None,
        adapter_path: Path | None,
    ) -> Path:
        adapter = adapter_path or self.adapter_path(campaign_dir)
        if model_root is None or adapter is None:
            return config_path
        overlay = materialize_runtime_model(
            model_root,
            adapter,
            overlay_root(attempt_dir),
        )
        return bind_runtime_config(
            config_path,
            attempt_dir,
            model_root,
            Path(overlay["runtime_model"]),
        )

    def snapshot_files(self) -> tuple[str, ...]:
        return (BINDING_NAME,)

    def snapshot_dirs(self) -> tuple[str, ...]:
        return (OVERLAY_DIR,)


def surface_for(layer: str) -> SurfacePort:
    if normalize_layer(layer) == "model":
        return ModelSurface()
    return FrozenSurface()
