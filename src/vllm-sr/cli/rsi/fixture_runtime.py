"""Subprocess fixture backend for CPU protocol smoke."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from cli.rsi.probe import get_ok, wait_http_ok
from cli.rsi.runtime import ServiceHandle, StartSpec, runtime_env

_PROCESSES: dict[int, subprocess.Popen[bytes]] = {}


class FixtureRuntime:
    name = "fixture"

    def start(self, spec: StartSpec) -> ServiceHandle:
        port = _free_port()
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "cli.rsi.fixture_server",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=str(spec.workdir),
            env=runtime_env(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        inference_url = f"http://127.0.0.1:{port}"
        if not wait_http_ok(f"{inference_url}/ready", spec.startup_timeout):
            process.kill()
            process.wait(timeout=5)
            raise RuntimeError("fixture target failed to become ready")
        _PROCESSES[process.pid] = process
        return ServiceHandle(
            backend=self.name,
            pid=process.pid,
            inference_url=inference_url,
            management_url=inference_url,
            loaded_root=str(spec.config_path.parent),
        )

    def alive(self, handle: ServiceHandle) -> bool:
        return _pid_alive(handle.pid) and get_ok(f"{handle.management_url}/health")

    def ready(self, handle: ServiceHandle, timeout: float) -> bool:
        return wait_http_ok(f"{handle.management_url}/ready", timeout)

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
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and _pid_alive(handle.pid):
                time.sleep(0.05)
            if _pid_alive(handle.pid):
                os.kill(handle.pid, signal.SIGKILL)
        return not _pid_alive(handle.pid) and not get_ok(
            f"{handle.management_url}/health", timeout=0.3
        )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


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
