"""Local Docker stack backend that reuses `vllm-sr serve` and `vllm-sr stop`."""

from __future__ import annotations

import os
import subprocess
import sys

from cli.chat_client import resolve_listener_host_port
from cli.consts import DEFAULT_API_PORT
from cli.rsi.probe import get_ok, wait_http_ok
from cli.rsi.runtime import ServiceHandle, StartSpec, runtime_env
from cli.runtime_stack import PORT_OFFSET_ENV, STACK_NAME_ENV


class LocalStackRuntime:
    name = "local"

    def start(self, spec: StartSpec) -> ServiceHandle:
        env = _stack_env(spec)
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "cli.main",
                "serve",
                "--config",
                str(spec.config_path),
                "--minimal",
            ],
            env=env,
            check=False,
            capture_output=True,
            text=True,
            timeout=spec.startup_timeout,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "serve failed").strip()
            raise RuntimeError(detail[-2000:])
        handle = self._handle(spec)
        if not self.ready(handle, spec.startup_timeout):
            self.stop(handle)
            raise RuntimeError("local router failed to become ready")
        return handle

    def alive(self, handle: ServiceHandle) -> bool:
        return get_ok(f"{handle.management_url}/health")

    def ready(self, handle: ServiceHandle, timeout: float) -> bool:
        return wait_http_ok(f"{handle.management_url}/ready", timeout)

    def stop(self, handle: ServiceHandle) -> bool:
        subprocess.run(
            [sys.executable, "-m", "cli.main", "stop"],
            env=runtime_env(),
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        return not get_ok(f"{handle.management_url}/health", timeout=1)

    def bind_stack(self, stack_name: str, port_offset: int) -> None:
        os.environ[STACK_NAME_ENV] = stack_name
        os.environ[PORT_OFFSET_ENV] = str(port_offset)

    def _handle(self, spec: StartSpec) -> ServiceHandle:
        previous_offset = os.environ.get(PORT_OFFSET_ENV)
        previous_stack = os.environ.get(STACK_NAME_ENV)
        os.environ[PORT_OFFSET_ENV] = str(spec.port_offset)
        os.environ[STACK_NAME_ENV] = spec.stack_name
        try:
            host, port = resolve_listener_host_port(str(spec.config_path))
        finally:
            _restore(PORT_OFFSET_ENV, previous_offset)
            _restore(STACK_NAME_ENV, previous_stack)
        management_port = DEFAULT_API_PORT + spec.port_offset
        return ServiceHandle(
            backend=self.name,
            pid=os.getpid(),
            inference_url=f"http://{host}:{port}",
            management_url=f"http://localhost:{management_port}",
            loaded_root=str(spec.config_path.parent),
        )


def _stack_env(spec: StartSpec) -> dict[str, str]:
    env = runtime_env()
    env[STACK_NAME_ENV] = spec.stack_name
    env[PORT_OFFSET_ENV] = str(spec.port_offset)
    return env


def _restore(name: str, value: str | None) -> None:
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
