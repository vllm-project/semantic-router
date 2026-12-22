"""Native standalone router backend that does not require Docker."""

from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path

import yaml

from cli.consts import DEFAULT_API_PORT, DEFAULT_LISTENER_PORT
from cli.rsi.build import resolve_router_bin
from cli.rsi.probe import get_ok, wait_http_ok
from cli.rsi.runtime import ServiceHandle, StartSpec, runtime_env

_PROCESSES: dict[int, subprocess.Popen[bytes]] = {}


class NativeRuntime:
    name = "native"

    def start(self, spec: StartSpec) -> ServiceHandle:
        binary = resolve_router_bin(
            spec.source_root or spec.config_path.parent,
            spec.workdir,
            spec.router_bin,
        )
        listener_port, api_port = _ports(spec)
        spec.workdir.mkdir(parents=True, exist_ok=True)
        log_path = spec.workdir / "native-router.log"
        log_file = log_path.open("wb")
        process = subprocess.Popen(
            [
                str(binary),
                "--config",
                str(spec.config_path),
                "--gateway",
                "standalone",
                "--api-port",
                str(api_port),
                "--metrics-port",
                str(9190 + spec.port_offset),
                "--management-auth-mode",
                "disabled",
            ],
            cwd=str(spec.workdir),
            env=runtime_env(),
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        handle = ServiceHandle(
            backend=self.name,
            pid=process.pid,
            inference_url=f"http://127.0.0.1:{listener_port}",
            management_url=f"http://127.0.0.1:{api_port}",
            loaded_root=str((spec.source_root or spec.config_path.parent).resolve()),
        )
        if not self.ready(handle, spec.startup_timeout):
            process.kill()
            process.wait(timeout=5)
            log_file.close()
            raise RuntimeError(f"native router failed to become ready: {log_path}")
        _PROCESSES[process.pid] = process
        return handle

    def alive(self, handle: ServiceHandle) -> bool:
        return _pid_alive(handle.pid) and get_ok(f"{handle.management_url}/health")

    def ready(self, handle: ServiceHandle, timeout: float) -> bool:
        return wait_http_ok(f"{handle.management_url}/ready", timeout) or wait_http_ok(
            f"{handle.management_url}/health", timeout
        )

    def stop(self, handle: ServiceHandle) -> bool:
        process = _PROCESSES.pop(handle.pid, None)
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        elif _pid_alive(handle.pid):
            os.kill(handle.pid, signal.SIGTERM)
        return not _pid_alive(handle.pid)


def _ports(spec: StartSpec) -> tuple[int, int]:
    listener = DEFAULT_LISTENER_PORT
    try:
        document = yaml.safe_load(spec.config_path.read_text(encoding="utf-8")) or {}
        listeners = document.get("listeners") or []
        if listeners and isinstance(listeners[0], dict) and listeners[0].get("port"):
            listener = int(listeners[0]["port"])
    except (OSError, ValueError, yaml.YAMLError):
        listener = DEFAULT_LISTENER_PORT
    return listener + spec.port_offset, DEFAULT_API_PORT + spec.port_offset


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return True
    state = stat[stat.rfind(")") + 2]
    return state != "Z"
