"""Runtime backends that own a target instance for one evaluation attempt."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class StartSpec:
    config_path: Path
    workdir: Path
    stack_name: str
    port_offset: int
    startup_timeout: float
    source_root: Path | None = None
    router_bin: Path | None = None


@dataclass(frozen=True)
class ServiceHandle:
    backend: str
    pid: int
    inference_url: str
    management_url: str
    loaded_root: str

    def as_dict(self) -> dict[str, str | int]:
        return asdict(self)


class TargetRuntime(Protocol):
    name: str

    def start(self, spec: StartSpec) -> ServiceHandle: ...

    def alive(self, handle: ServiceHandle) -> bool: ...

    def ready(self, handle: ServiceHandle, timeout: float) -> bool: ...

    def stop(self, handle: ServiceHandle) -> bool: ...


def runtime_env() -> dict[str, str]:
    """Keep source checkouts importable when a child starts outside the CLI root."""

    env = os.environ.copy()
    package_root = str(Path(__file__).resolve().parents[2])
    current = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        package_root if not current else package_root + os.pathsep + current
    )
    return env


def build_runtime(name: str) -> TargetRuntime:
    if name == "fixture":
        from cli.rsi.fixture_runtime import FixtureRuntime

        return FixtureRuntime()
    if name == "local":
        from cli.rsi.local_runtime import LocalStackRuntime

        return LocalStackRuntime()
    if name == "native":
        from cli.rsi.native_runtime import NativeRuntime

        return NativeRuntime()
    raise ValueError(f"unknown RSI backend: {name}")
