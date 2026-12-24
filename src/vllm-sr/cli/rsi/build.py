"""Build a candidate router binary from the workspace source tree."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from cli.rsi.digest import file_digest


def build_candidate(
    source_root: Path,
    workdir: Path,
    *,
    backend: str,
    router_bin: Path | None = None,
) -> dict[str, Any]:
    root = source_root.expanduser().resolve()
    output = workdir.expanduser().resolve() / "bin" / "router"
    output.parent.mkdir(parents=True, exist_ok=True)
    if backend == "fixture":
        return {
            "builder": "fixture",
            "router_bin": "",
            "source_root": str(root),
        }
    existing = _existing_binary(root, router_bin)
    package = _router_package(root)
    if package is None:
        if existing is None:
            raise ValueError("no router source package or binary found")
        shutil.copy2(existing, output)
        output.chmod(output.stat().st_mode | 0o111)
        return _receipt("copy", root, output)
    _go_build(package, output)
    return _receipt("go", root, output)


def resolve_router_bin(
    source_root: Path, workdir: Path, router_bin: Path | None = None
) -> Path:
    built = workdir.expanduser().resolve() / "bin" / "router"
    if built.is_file():
        return built
    existing = _existing_binary(source_root.expanduser().resolve(), router_bin)
    if existing is None:
        raise ValueError("router binary is missing; run vllm-sr rsi baseline first")
    return existing


def _existing_binary(root: Path, router_bin: Path | None) -> Path | None:
    candidates = []
    if router_bin is not None:
        candidates.append(router_bin.expanduser())
    env = os.environ.get("VLLM_SR_ROUTER_BIN")
    if env:
        candidates.append(Path(env))
    candidates.extend((root / "bin" / "router", root / "router"))
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if resolved.is_file() and os.access(resolved, os.X_OK):
            return resolved
    return None


def _router_package(root: Path) -> Path | None:
    for candidate in (
        root / "src" / "semantic-router",
        root / "semantic-router",
    ):
        if (candidate / "go.mod").is_file() and (candidate / "cmd").is_dir():
            return candidate
    return None


def _go_build(package: Path, output: Path) -> None:
    env = os.environ.copy()
    env.setdefault("CGO_ENABLED", "1")
    completed = subprocess.run(
        ["go", "build", "-buildvcs=false", "-o", str(output), "./cmd"],
        cwd=str(package),
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if completed.returncode != 0 or not output.is_file():
        detail = (completed.stderr or completed.stdout or "go build failed").strip()
        raise ValueError(detail[-2000:])


def _receipt(builder: str, root: Path, output: Path) -> dict[str, Any]:
    return {
        "builder": builder,
        "router_bin": str(output),
        "router_digest": file_digest(output),
        "source_root": str(root),
    }
