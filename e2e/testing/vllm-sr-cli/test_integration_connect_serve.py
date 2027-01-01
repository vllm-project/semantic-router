#!/usr/bin/env python3
"""connect starts the Router it points a harness at.

`vllm-sr connect claude-code --config config.yaml` with nothing answering at
the configuration's first listener runs `vllm-sr serve` itself, with the images
this machine has, then writes Claude Code's settings for that listener and
checks it with a basic reply and a streamed tool loop. The upstream is the
provider mocker, published on the host before connect runs, since the stack's
network does not exist until serve makes it.

Signed-off-by: vLLM-SR Team
"""

import json
import os
import unittest
from pathlib import Path
from urllib import error as urllib_error
from urllib import request as urllib_request

from cli_test_base import CLITestBase
from mock_upstream import (
    DEFAULT_PROVIDER_MOCKER_IMAGE,
    PROVIDER_MOCKER_IMAGE_ENV,
    PROVIDER_MOCKER_PORT,
)
from serve_session import ServeSessionMixin

LISTENER_PORT = 8888


@unittest.skipUnless(
    os.environ.get("RUN_INTEGRATION_TESTS", "").lower() == "true",
    "Integration tests disabled. Set RUN_INTEGRATION_TESTS=true to enable.",
)
class TestConnectStartsTheRouter(ServeSessionMixin, CLITestBase):
    """connect-serve: connect brings the Router up when nothing answers."""

    CONTAINER_STARTUP_TIMEOUT = 300

    def test_connect_starts_the_router_it_points_claude_code_at(self):
        self.print_test_header(
            "connect starts the Router",
            "Runs connect with nothing at the listener and checks what it started",
        )
        offset = self.runtime_stack.port_offset
        upstream_port = PROVIDER_MOCKER_PORT + offset
        mock = f"{self.runtime_stack.stack_name}-connect-upstream"
        self._start_host_upstream(mock, upstream_port)
        self.write_minimal_canonical_config(
            endpoint=f"host.docker.internal:{upstream_port}", provider="openai"
        )
        gateway = f"http://localhost:{LISTENER_PORT + offset}"
        self.assertIsNone(self._ready_status(gateway), "something already answers")

        claude_home = Path(self.test_dir) / "claude"
        claude_home.mkdir()
        return_code, stdout, stderr = self.run_cli(
            ["connect", "claude-code", "--config", "config.yaml", "--no-vsr", "--yes"],
            env={"CLAUDE_CONFIG_DIR": str(claude_home)},
            timeout=self.CONTAINER_STARTUP_TIMEOUT + 300,
        )
        self.assertEqual(return_code, 0, f"connect failed:\n{stdout}\n{stderr}")
        self.assertIn(
            f"Router: nothing answers at {gateway}; starting it with vllm-sr serve"
            " --config config.yaml --image-pull-policy ifnotpresent.",
            stdout,
        )
        self.assertEqual(self._ready_status(gateway), 200)
        self.assertEqual(self.container_status(self.ROUTER_CONTAINER_NAME), "running")
        settings = json.loads((claude_home / "settings.json").read_text())
        self.assertEqual(settings["env"]["ANTHROPIC_BASE_URL"], gateway)
        self.assertIn("Basic reply: ok", stdout)
        self.print_test_result(True, "connect started the Router and checked it")

    def _start_host_upstream(self, name: str, port: int) -> None:
        image = os.getenv(PROVIDER_MOCKER_IMAGE_ENV) or os.getenv(
            "PROVIDER_MOCKER_IMAGE", DEFAULT_PROVIDER_MOCKER_IMAGE
        )
        result = self._run_subprocess(
            [
                self.container_runtime,
                "run",
                "-d",
                "--name",
                name,
                "-p",
                f"{port}:{PROVIDER_MOCKER_PORT}",
                "-e",
                "PROVIDER_MOCKER_SCENARIO=cli",
                "--entrypoint",
                "python3",
                image,
                "-u",
                "-m",
                "provider_mocker",
                "--port",
                str(PROVIDER_MOCKER_PORT),
            ],
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, f"mock upstream: {result.stderr}")
        self.addCleanup(
            self._run_subprocess, [self.container_runtime, "rm", "-f", name], timeout=30
        )
        self.assertTrue(
            self.wait_for_container_running(timeout=30, container_name=name),
            "mock upstream did not reach running state",
        )

    @staticmethod
    def _ready_status(gateway: str) -> int | None:
        try:
            with urllib_request.urlopen(f"{gateway}/ready", timeout=5) as ready:
                return ready.status
        except urllib_error.HTTPError as exc:
            return exc.code
        except (urllib_error.URLError, ConnectionError, TimeoutError):
            return None


if __name__ == "__main__":
    unittest.main()
