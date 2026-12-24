"""Bind a candidate adapter and install it into the signal-model runtime package."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cli.rsi.model.overlay import materialize_runtime_model, overlay_root
from cli.rsi.model.package import load_adapter_package

BINDING_NAME = "adapter.binding.json"


def bind_adapter(
    workdir: Path,
    artifact: Path,
    model_root: Path | None = None,
) -> dict[str, Any]:
    package = load_adapter_package(artifact)
    binding = {
        "adapter_name": package["adapter_name"],
        "base_revision": package["base_revision"],
        "path": package["path"],
        "sha256": package["sha256"],
        "package_digest": package["package_digest"],
    }
    if model_root is not None:
        overlay = materialize_runtime_model(
            model_root,
            artifact,
            overlay_root(workdir),
        )
        binding.update(overlay)
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / BINDING_NAME).write_text(
        json.dumps(binding, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return binding


def load_binding(workdir: Path) -> dict[str, Any] | None:
    path = workdir / BINDING_NAME
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("adapter binding must be a JSON object")
    return payload
