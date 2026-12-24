"""Materialize a candidate adapter into a signal-model package the runtime can load."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from cli.rsi.digest import file_digest
from cli.rsi.model.package import load_adapter_package

OVERLAY_DIR = "runtime-model"
CONFIG_NAMES = ("signal_config.json", "vela3_config.json")
SUMS_NAME = "SHA256SUMS"


def overlay_root(workdir: Path) -> Path:
    return workdir.expanduser().resolve() / OVERLAY_DIR


def bind_runtime_config(
    config_path: Path,
    workdir: Path,
    model_root: Path,
    runtime_model: Path,
) -> Path:
    """Point a workdir config copy at the candidate overlay without rewriting the project config."""

    source = config_path.expanduser().resolve()
    frozen = model_root.expanduser().resolve()
    overlay = runtime_model.expanduser().resolve()
    text = source.read_text(encoding="utf-8")
    updated = text.replace(str(frozen), str(overlay))
    destination = workdir.expanduser().resolve() / "runtime-config.yaml"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(updated, encoding="utf-8")
    return destination


def signal_config_path(model_root: Path) -> Path:
    root = model_root.expanduser().resolve()
    for name in CONFIG_NAMES:
        if (root / name).is_file():
            return root / name
    raise ValueError(f"signal model is missing one of {', '.join(CONFIG_NAMES)}")


def adapter_weight_name(model_root: Path, adapter_name: str) -> str:
    config_path = signal_config_path(model_root)
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    adapters = payload.get("adapters") if isinstance(payload, dict) else None
    if not isinstance(adapters, dict) or adapter_name not in adapters:
        raise ValueError(f"unknown signal adapter: {adapter_name}")
    spec = adapters[adapter_name]
    if not isinstance(spec, dict) or not str(spec.get("file") or "").strip():
        raise ValueError(f"adapter {adapter_name} has no weight file")
    return str(spec["file"])


def materialize_runtime_model(
    model_root: Path,
    artifact: Path,
    destination: Path,
) -> dict[str, Any]:
    """Hard-link the frozen package and replace one adapter weight file."""

    package = load_adapter_package(artifact)
    root = model_root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"model root not found: {root}")
    dest = destination.expanduser().resolve()
    weight_name = adapter_weight_name(root, str(package["adapter_name"]))
    source_weights = Path(package["path"]) / str(package["weights_file"])
    if source_weights.suffix not in {".safetensors", ".json", ".bin"}:
        raise ValueError(
            "candidate adapter weights must be .safetensors, .json, or .bin"
        )
    _refresh_overlay(root, dest)
    target = dest / weight_name
    if target.exists() or target.is_symlink():
        target.unlink()
    shutil.copy2(source_weights, target)
    digest = file_digest(target)
    if digest != package["sha256"]:
        raise ValueError("overlay adapter digest mismatch")
    _refresh_sums(dest, weight_name, digest)
    return {
        "runtime_model": str(dest),
        "adapter_file": weight_name,
        "adapter_sha256": digest,
        "source_model": str(root),
        "signal_config": signal_config_path(root).name,
    }


def _refresh_overlay(model_root: Path, destination: Path) -> None:
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for item in model_root.iterdir():
        # The model runtime refuses local packages that contain links.
        if item.is_dir():
            shutil.copytree(item, destination / item.name, copy_function=_link_or_copy)
        else:
            _link_or_copy(item, destination / item.name)


def _link_or_copy(source: str | Path, destination: str | Path) -> None:
    resolved = Path(source).resolve()
    try:
        os.link(resolved, destination)
    except OSError:
        shutil.copy2(resolved, destination)


def _refresh_sums(root: Path, weight_name: str, digest: str) -> None:
    path = root / SUMS_NAME
    if not path.is_file():
        return
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        name = line.partition(" ")[2].strip().lstrip("*")
        lines.append(f"{digest}  {weight_name}" if name == weight_name else line)
    path.unlink()  # hard-linked to the frozen package
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
