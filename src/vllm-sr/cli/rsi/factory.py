"""Select the RSI runtime backend for one evaluation attempt."""

from __future__ import annotations

from cli.rsi.fixture_runtime import FixtureRuntime
from cli.rsi.local_runtime import LocalStackRuntime
from cli.rsi.native_runtime import NativeRuntime
from cli.rsi.runtime import TargetRuntime


def build_runtime(name: str) -> TargetRuntime:
    if name == "fixture":
        return FixtureRuntime()
    if name == "local":
        return LocalStackRuntime()
    if name == "native":
        return NativeRuntime()
    raise ValueError(f"unknown RSI backend: {name}")
