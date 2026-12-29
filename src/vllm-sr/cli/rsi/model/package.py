"""On-disk contract for a candidate signal-model adapter package."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cli.rsi.digest import directory_digest, file_digest

SCHEMA = "vllm-sr.signal-adapter.v1"
MANIFEST_NAME = "adapter.json"


def load_adapter_package(path: Path) -> dict[str, Any]:
    root = path.expanduser().resolve()
    manifest_path = root / MANIFEST_NAME if root.is_dir() else root
    if not manifest_path.is_file():
        raise ValueError(f"adapter package is missing {MANIFEST_NAME}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("adapter manifest must be a JSON object")
    if payload.get("schema") != SCHEMA:
        raise ValueError(f"adapter schema must be {SCHEMA}")
    for key in ("adapter_name", "base_revision", "weights_file"):
        if not str(payload.get(key) or "").strip():
            raise ValueError(f"adapter manifest requires {key}")
    package_root = manifest_path.parent
    weights = package_root / str(payload["weights_file"])
    if not weights.is_file():
        raise ValueError(f"adapter weights not found: {weights.name}")
    digest = file_digest(weights)
    expected = str(payload.get("sha256") or "")
    if expected and expected != digest:
        raise ValueError("adapter weights digest mismatch")
    payload["path"] = str(package_root)
    payload["sha256"] = digest
    payload["package_digest"] = directory_digest(package_root)
    return payload


def write_adapter_package(
    destination: Path,
    *,
    adapter_name: str,
    base_revision: str,
    weights: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    destination.mkdir(parents=True, exist_ok=True)
    weights_path = destination / "weights.json"
    weights_path.write_text(
        json.dumps(weights, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema": SCHEMA,
        "adapter_name": adapter_name,
        "base_revision": base_revision,
        "weights_file": weights_path.name,
        "sha256": file_digest(weights_path),
        "trainer": (extra or {}).get("trainer") or "agent",
    }
    if extra:
        manifest.update(
            {key: value for key, value in extra.items() if key != "trainer"}
        )
        manifest["trainer"] = extra.get("trainer") or "agent"
        manifest["schema"] = SCHEMA
    (destination / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return load_adapter_package(destination)
