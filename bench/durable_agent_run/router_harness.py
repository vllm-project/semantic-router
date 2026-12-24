"""Manage a standalone `bin/router` process with content-free OTLP tracing and Replay API."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

import requests
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
_HTTP_OK = 200
_HTTP_NOT_FOUND = 404


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def ensure_router_binary(repo_root: Path = REPO_ROOT) -> Path:
    binary = repo_root / "bin" / "router"
    if binary.is_file() and os.access(binary, os.X_OK):
        return binary
    binary.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["go", "build", "-o", str(binary), "./cmd"],
        cwd=repo_root / "src" / "semantic-router",
        check=True,
    )
    return binary


def render_router_config(
    *,
    inference_port: int,
    management_port: int,
    upstream_endpoint: str,
    otlp_endpoint: str,
) -> dict[str, Any]:
    return {
        "version": "v0.5",
        "listeners": [
            {
                "name": f"http-{inference_port}",
                "address": "127.0.0.1",
                "port": inference_port,
                "timeout": "30s",
                "identity": {
                    "trust_headers": True,
                    "trusted_peers": ["127.0.0.0/8"],
                },
            }
        ],
        "providers": {
            "defaults": {"model": "primary"},
            "models": [
                {
                    "name": "primary",
                    "provider_model_id": "primary",
                    "api_format": "openai",
                    "pricing": {
                        "currency": "USD",
                        "prompt_per_1m": 1.0,
                        "completion_per_1m": 4.0,
                    },
                    "backend_refs": [
                        {
                            "name": "mock-primary",
                            "endpoint": upstream_endpoint,
                            "protocol": "http",
                            "provider": "vllm",
                        }
                    ],
                },
                {
                    "name": "secondary",
                    "provider_model_id": "secondary",
                    "api_format": "openai",
                    "pricing": {
                        "currency": "USD",
                        "prompt_per_1m": 0.5,
                        "completion_per_1m": 2.0,
                    },
                    "backend_refs": [
                        {
                            "name": "mock-secondary",
                            "endpoint": upstream_endpoint,
                            "protocol": "http",
                            "provider": "vllm",
                        }
                    ],
                },
            ],
        },
        "recipes": [
            {
                "name": "default",
                "fallback": {
                    "enabled": True,
                    "max_attempts": 2,
                    "total_timeout": "15s",
                    "per_attempt_timeout": "5s",
                },
                "signals": {
                    "metadata": [
                        {
                            "name": "single_candidate_mode",
                            "key": "route_mode",
                            "predicate": {"equals": "single_candidate"},
                        }
                    ]
                },
                "decisions": [
                    {
                        "name": "single_candidate_route",
                        "description": "Single candidate so upstream 5xx returns to Temporal for durable retry.",
                        "priority": 200,
                        "rules": {
                            "type": "metadata",
                            "name": "single_candidate_mode",
                        },
                        "modelRefs": [{"model": "primary"}],
                        "algorithm": {"type": "static"},
                    },
                    {
                        "name": "gateway_fallback_route",
                        "description": "Primary with gateway fallback to secondary.",
                        "priority": 100,
                        "rules": {},
                        "modelRefs": [
                            {"model": "primary"},
                            {"model": "secondary"},
                        ],
                        "algorithm": {"type": "static"},
                    },
                ],
            }
        ],
        "entrypoints": [
            {
                "model_names": ["vllm-sr/auto"],
                "recipe": "default",
            }
        ],
        "global": {
            "services": {
                "observability": {
                    "tracing": {
                        "enabled": True,
                        "provider": "opentelemetry",
                        "exporter": {
                            "type": "otlp",
                            "endpoint": otlp_endpoint,
                            "insecure": True,
                        },
                        "sampling": {
                            "type": "always_on",
                            "rate": 1.0,
                        },
                        "resource": {
                            "service_name": "semantic-router-durable-test",
                            "service_version": "0.5.0-test",
                            "deployment_environment": "test",
                        },
                    }
                },
                "management_api": {
                    "bind_address": "127.0.0.1",
                    "port": management_port,
                    "auth": {"mode": "disabled"},
                },
                "router_replay": {
                    "store_backend": "memory",
                    "async_writes": False,
                },
            },
            "plugins": [
                {
                    "type": "router_replay",
                    "configuration": {
                        "enabled": True,
                        "capture_request_body": False,
                        "capture_response_body": False,
                    },
                }
            ],
        },
    }


class StandaloneRouterProcess:
    """Lifecycle wrapper for standalone `bin/router` during durable agent tests."""

    def __init__(
        self,
        *,
        work_dir: Path,
        upstream_endpoint: str,
        otlp_endpoint: str,
        repo_root: Path = REPO_ROOT,
    ) -> None:
        self.work_dir = work_dir
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.inference_port = _pick_free_port()
        self.management_port = _pick_free_port()
        while self.management_port == self.inference_port:
            self.management_port = _pick_free_port()
        self.metrics_port = _pick_free_port()
        while self.metrics_port in {self.inference_port, self.management_port}:
            self.metrics_port = _pick_free_port()
        self.config_path = self.work_dir / "router.yaml"
        self.log_path = self.work_dir / "router.log"
        cfg = render_router_config(
            inference_port=self.inference_port,
            management_port=self.management_port,
            upstream_endpoint=upstream_endpoint,
            otlp_endpoint=otlp_endpoint,
        )
        self.config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        self._binary = ensure_router_binary(repo_root)
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_file: Any = None

    @property
    def inference_base_url(self) -> str:
        return f"http://127.0.0.1:{self.inference_port}/v1"

    @property
    def management_base_url(self) -> str:
        return f"http://127.0.0.1:{self.management_port}"

    def start(self, *, timeout_s: float = 20.0) -> None:
        self._spawn_router_process()
        self._wait_until_ready(timeout_s=timeout_s)

    def _spawn_router_process(self) -> None:
        self._log_file = self.log_path.open("wb")
        self._proc = subprocess.Popen(
            [
                str(self._binary),
                f"-config={self.config_path}",
                "-gateway=standalone",
                f"-metrics-port={self.metrics_port}",
                "-metrics-bind=127.0.0.1",
            ],
            cwd=REPO_ROOT,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
        )

    def _wait_until_ready(self, *, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        status_url = f"{self.management_base_url}/api/v1/status"
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                tail = self.log_path.read_text(errors="replace")[-3000:]
                raise RuntimeError(
                    f"bin/router exited early with code {self._proc.returncode}:\n{tail}"
                )
            try:
                resp = requests.get(status_url, timeout=0.5)
                if resp.status_code == _HTTP_OK and self._inference_port_open():
                    return
            except requests.RequestException:
                pass
            time.sleep(0.1)
        tail = self.log_path.read_text(errors="replace")[-3000:]
        self.stop()
        raise TimeoutError(
            f"bin/router did not become ready within {timeout_s}s:\n{tail}"
        )

    def _inference_port_open(self) -> bool:
        try:
            with socket.create_connection(
                ("127.0.0.1", self.inference_port), timeout=0.3
            ):
                return True
        except OSError:
            return False

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.send_signal(signal.SIGTERM)
            try:
                self._proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=2.0)
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    def get_replay_run(self, session_id: str) -> dict[str, Any] | None:
        resp = requests.get(
            f"{self.management_base_url}/api/v1/observability/replays/run",
            params={"session_id": session_id},
            timeout=3.0,
        )
        if resp.status_code == _HTTP_NOT_FOUND:
            return None
        resp.raise_for_status()
        return dict(resp.json())

    def list_replays(self, session_id: str) -> list[dict[str, Any]]:
        resp = requests.get(
            f"{self.management_base_url}/api/v1/observability/replays",
            params={"session_id": session_id, "limit": 50},
            timeout=3.0,
        )
        resp.raise_for_status()
        return list(resp.json().get("data") or [])
