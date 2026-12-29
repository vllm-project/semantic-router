#!/usr/bin/env python3
"""Configuration changes made from the CLI on a local stack.

`vllm-sr config apply` sends what `vllm-sr serve` would run, so after an
apply the next serve keeps the CLI's access to the management API (#4698). A
change the running Router can't take is saved for the next serve (#4699),
beside the config the Router keeps serving (#7222). `vllm-sr config validate`
runs the Router's own validation from the stack's image, and prints the
warnings the Router logs (#4696, #4697). `vllm-sr serve` refuses a listener
on the management API's port before it stops the running Router (#7428).
"""

import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib import request as urllib_request

import yaml
from cli.commands.runtime_paths import _runtime_config_filename, pending_restart_path
from cli.pending_activation import ORIGIN_CLI, read_pending_activation, record_file
from cli_test_base import CLITestBase
from mock_upstream import PROVIDER_MOCKER_PORT, MockUpstreamMixin
from serve_session import ServeSessionMixin


@unittest.skipUnless(
    os.environ.get("RUN_INTEGRATION_TESTS", "").lower() == "true",
    "Integration tests disabled. Set RUN_INTEGRATION_TESTS=true to enable.",
)
class TestConfigLifecycle(MockUpstreamMixin, ServeSessionMixin, CLITestBase):
    """Apply, serve, restart-required and validate, all from the CLI."""

    SERVE_GATEWAY = "standalone"

    def _config_path(self) -> str:
        return os.path.join(self.test_dir, "config.yaml")

    def _edit_config(self, edit) -> None:
        with open(self._config_path(), encoding="utf-8") as handle:
            document = yaml.safe_load(handle)
        edit(document)
        with open(self._config_path(), "w", encoding="utf-8") as handle:
            yaml.safe_dump(document, handle, sort_keys=False)

    def _serve(self, *extra: str) -> str:
        process = self._start_serve_background(
            env=os.environ.copy(), arguments=("--config", "config.yaml", *extra)
        )
        try:
            stdout, stderr = self._wait_for_serve_success(process)
        finally:
            self._stop_serve_process(process)
        return stdout + stderr

    def _cli_json(self, *args: str) -> dict:
        code, stdout, stderr = self.run_cli(list(args), timeout=240)
        self.assertEqual(code, 0, f"{args}: {stdout}\n{stderr}")
        return json.loads(stdout)

    def _write_config(self, mock_container: str) -> None:
        self.write_minimal_canonical_config(
            provider="openai",
            endpoint=f"http://{mock_container}:{PROVIDER_MOCKER_PORT}/v1",
        )

    def test_request_chat_authenticates_per_entrypoint(self):
        self._check_entrypoint_auth()

    def test_extproc_request_chat_authenticates_per_entrypoint(self):
        self.SERVE_GATEWAY = "extproc"
        self._check_entrypoint_auth()

    def _check_entrypoint_auth(self):
        mock_container = f"{self.runtime_stack.stack_name}-chat-auth-upstream"
        self._write_config(mock_container)
        keys = {
            "FIRST_CLIENT_KEY": "first-client-fixture",
            "SECOND_CLIENT_KEY": "second-client-fixture",
        }
        entries = [{"model_names": ["public"], "recipe": "default", "default": True}]
        for alias, name in zip(("first", "second"), keys, strict=True):
            entries.append(
                {
                    "model_names": [alias],
                    "recipe": "default",
                    "client_auth": {"type": "bearer_api_key", "api_key_envs": [name]},
                }
            )
        self._edit_config(lambda doc: doc.update(entrypoints=entries))
        try:
            with patch.dict(os.environ, keys):
                startup = self._serve("--minimal")
            for value in keys.values():
                self.assertNotIn(value, startup)
                self.assertNotIn(value, Path(self._config_path()).read_text())
            with self._running_mock_upstream(
                mock_container, forbidden_headers=("authorization",)
            ):
                self._send_mock_chat_completion(mock_container, model="public")
                self._check_model_discovery(keys)
                for alias, key_name, success in (
                    ("public", None, True),
                    ("first", None, False),
                    ("second", None, False),
                    ("first", "SECOND_CLIENT_KEY", False),
                    ("second", "FIRST_CLIENT_KEY", False),
                    ("first", "FIRST_CLIENT_KEY", True),
                    ("second", "SECOND_CLIENT_KEY", True),
                ):
                    with self.subTest(alias=alias, key=key_name):
                        args = ["request", "chat", "--model", alias, "hello"]
                        if key_name:
                            args.extend(["--api-key-env", key_name])
                        code, stdout, stderr = self.run_cli(args, env=keys)
                        for value in keys.values():
                            self.assertNotIn(value, stdout + stderr)
                        if success:
                            self.assertEqual(code, 0, stderr)
                            self.assertEqual(stdout.strip(), "ok")
                        else:
                            self.assertEqual(code, 1)
                            self.assertIn("HTTP 401", stderr)
        finally:
            self.run_cli(["stop"], timeout=120)

    def _check_model_discovery(self, keys):
        url = f"http://localhost:{8888 + self.runtime_stack.port_offset}/v1/models"
        for key_name, visible in (
            (None, {"public"}),
            ("FIRST_CLIENT_KEY", {"public", "first"}),
            ("SECOND_CLIENT_KEY", {"public", "second"}),
        ):
            with self.subTest(discovery=key_name):
                request = urllib_request.Request(url)
                if key_name:
                    request.add_header("Authorization", f"Bearer {keys[key_name]}")
                with urllib_request.urlopen(request, timeout=10) as response:
                    self.assertEqual(response.headers.get("Cache-Control"), "no-store")
                    models = {item["id"] for item in json.load(response)["data"]}
                self.assertEqual(models & {"public", "first", "second"}, visible)

    def test_status_uses_the_active_management_port(self):
        self.print_test_header(
            "Status with a custom management port",
            "Router health keeps its startup port until a pending change restarts",
        )
        mock_container = f"{self.runtime_stack.stack_name}-status-port-upstream"
        self._write_config(mock_container)

        def set_management_port(document, port):
            management = (
                document.setdefault("global", {})
                .setdefault("services", {})
                .setdefault("management_api", {})
            )
            management["bind_address"] = "0.0.0.0"
            management["port"] = port

        self._edit_config(lambda document: set_management_port(document, 8080))
        try:
            self._serve()
            self._edit_config(lambda document: set_management_port(document, 8082))

            code, stdout, stderr = self.run_cli(["status", "router"], timeout=60)
            self.assertEqual(code, 0, f"{stdout}\n{stderr}")
            self.assertRegex(stdout, r"Router\s+Running")
            self.assertNotIn("Status unknown", stdout)

            def move_listener(document):
                document["listeners"][0]["port"] = 8890

            self._edit_config(move_listener)
            # Keep this status regression on the default local apply path;
            # the custom-endpoint workflow has its own lifecycle coverage.
            saved = self._cli_json(
                "config",
                "apply",
                "--config",
                "config.yaml",
            )
            self.assertEqual(saved["status"], "restart_required", saved)

            code, stdout, stderr = self.run_cli(["status", "router"], timeout=60)
            self.assertEqual(code, 0, f"{stdout}\n{stderr}")
            self.assertRegex(stdout, r"Router\s+Running")
            self.assertNotIn("Status unknown", stdout)

            self._serve()
            self._edit_config(lambda document: set_management_port(document, 8083))
            code, stdout, stderr = self.run_cli(["status", "router"], timeout=60)
            self.assertEqual(code, 0, f"{stdout}\n{stderr}")
            self.assertRegex(stdout, r"Router\s+Running")
            self.assertNotIn("Status unknown", stdout)
        finally:
            self.run_cli(["stop"], timeout=120)
        self.print_test_result(True, "status followed the running management port")

    def test_apply_to_custom_management_endpoint_saves_pending_restart(self):
        self.print_test_header(
            "config apply through a custom management endpoint",
            "Local pending changes survive explicit endpoints and later config edits",
        )
        mock_container = f"{self.runtime_stack.stack_name}-custom-apply-upstream"
        self._write_config(mock_container)

        def set_management_port(document, port):
            management = (
                document.setdefault("global", {})
                .setdefault("services", {})
                .setdefault("management_api", {})
            )
            management["bind_address"] = "0.0.0.0"
            management["port"] = port

        def move_listeners(document):
            set_management_port(document, 8082)
            document["listeners"][0]["port"] = 8890

        def endpoint(port):
            host_port = self.runtime_stack.host_port(
                port, name="management API host port"
            )
            return f"http://127.0.0.1:{host_port}"

        self._edit_config(lambda document: set_management_port(document, 8081))
        try:
            self._serve()
            running_endpoint = endpoint(8081)
            self._edit_config(move_listeners)

            runtime_config = (
                Path(self.test_dir)
                / ".vllm-sr"
                / _runtime_config_filename(self.runtime_stack.stack_name)
            )
            # The second apply still targets the bound port after the first
            # one has saved a future port for the next serve.
            for attempt in range(2):
                if attempt:
                    self._edit_config(
                        lambda document: document["listeners"][0].update(port=8891)
                    )
                apply_endpoint = running_endpoint + ("/api/v1" if attempt else "")
                saved = self._cli_json(
                    "config",
                    "apply",
                    "--config",
                    "config.yaml",
                    "--endpoint",
                    apply_endpoint,
                )
                self.assertEqual(saved["status"], "restart_required", saved)
                self.assertFalse(saved["applied"], saved)
                self.assertEqual(
                    Path(saved["saved"]), pending_restart_path(runtime_config), saved
                )
                self.assertTrue(os.path.isfile(saved["saved"]), saved)
                active = self._cli_json(
                    "config", "get", "--format", "json", "--endpoint", running_endpoint
                )["config"]
                # #7222: the Router serves its active config until the next
                # serve, so config get shows what it bound at startup.
                self.assertEqual(
                    active["global"]["services"]["management_api"]["port"], 8081
                )
                self.assertNotIn(active["listeners"][0]["port"], (8890, 8891))
                code, status, stderr = self.run_cli(["status"], timeout=60)
                self.assertEqual(code, 0, f"{status}\n{stderr}")
                self.assertRegex(status, r"Router\s+Running")
                pending = read_pending_activation(runtime_config)
                self.assertIsNotNone(pending, saved)
                self.assertEqual(pending.reason, "restart")
                self.assertEqual(pending.origin, ORIGIN_CLI)

            self._serve()
            active = self._cli_json(
                "config", "get", "--format", "json", "--endpoint", endpoint(8082)
            )["config"]
            self.assertEqual(
                active["global"]["services"]["management_api"]["port"], 8082
            )
            self.assertEqual(active["listeners"][0]["port"], 8891)
        finally:
            self.run_cli(["stop"], timeout=120)
        self.print_test_result(
            True, "custom endpoint saved and activated local changes"
        )

    def test_apply_then_serve_keeps_the_management_api(self):
        self.print_test_header(
            "config apply, then serve",
            "The management API stays reachable after apply and a later serve",
        )
        mock_container = f"{self.runtime_stack.stack_name}-lifecycle-upstream"
        self._write_config(mock_container)
        self._serve()
        try:
            with self._running_mock_upstream(mock_container):
                self._send_mock_chat_completion(mock_container)

                def describe(document):
                    document["recipes"][0]["decisions"][0]["description"] = "Applied"

                self._edit_config(describe)
                applied = self._cli_json("config", "apply", "--config", "config.yaml")
                self.assertTrue(applied["applied"], applied)
                self._cli_json("config", "versions")

                output = self._serve()
                self.assertNotIn("Preserving Dashboard or package changes", output)
                # Before #4698 this failed: the Router's management API bound
                # 127.0.0.1 inside its container after this serve.
                self._cli_json("config", "versions")
                active = self._cli_json("config", "get", "--format", "json")["config"]
                self.assertEqual(
                    active["recipes"][0]["decisions"][0]["description"], "Applied"
                )
                self._send_mock_chat_completion(mock_container)
        finally:
            self.run_cli(["stop"], timeout=120)
        self.print_test_result(True, "apply and serve kept the management API")

    def test_apply_to_a_minimal_stack_activates_without_a_restart(self):
        self.print_test_header(
            "config apply on a --minimal stack",
            "A routing change goes live; tracing stays off as serve left it",
        )
        self._write_config(f"{self.runtime_stack.stack_name}-minimal-upstream")
        self._serve("--minimal")
        try:

            def describe(document):
                document["recipes"][0]["decisions"][0]["description"] = "Applied"

            self._edit_config(describe)
            # Before #6768 the Router refused this with RESTART_REQUIRED: apply
            # turned tracing back on, which serve had turned off.
            applied = self._cli_json("config", "apply", "--config", "config.yaml")
            self.assertTrue(applied["applied"], applied)
            active = self._cli_json("config", "get", "--format", "json")["config"]
            self.assertEqual(
                active["recipes"][0]["decisions"][0]["description"], "Applied"
            )
            tracing = active["global"]["services"]["observability"]["tracing"]
            self.assertFalse(tracing["enabled"], tracing)
        finally:
            self.run_cli(["stop"], timeout=120)
        self.print_test_result(True, "apply activated on a --minimal stack")

    def test_serve_refuses_a_listener_on_the_management_port_before_stopping(self):
        self.print_test_header(
            "serve with a listener on the management API port",
            "serve refuses the port clash and the running Router keeps serving",
        )
        self._write_config(f"{self.runtime_stack.stack_name}-port-upstream")
        self._serve("--minimal")
        try:
            served = self._cli_json("config", "get", "--format", "json")["config"]

            def move_listener(document):
                # The config sets no management API port, so the API keeps
                # its default port (8080, `DEFAULT_API_PORT` in `cli.consts`).
                document["listeners"][0]["port"] = 8080

            self._edit_config(move_listener)
            code, stdout, stderr = self.run_cli(
                [
                    "serve",
                    "--gateway",
                    self.SERVE_GATEWAY,
                    "--config",
                    "config.yaml",
                    "--minimal",
                    "--image-pull-policy",
                    "ifnotpresent",
                ],
                timeout=300,
            )
            self.assertNotEqual(code, 0, stdout + stderr)
            self.assertIn(
                "management API host port conflicts with a listener host port",
                stdout + stderr,
            )
            # Before #7428 serve stopped and removed the Router, then refused.
            self.assertEqual(
                self.container_status(self.ROUTER_CONTAINER_NAME), "running"
            )
            active = self._cli_json("config", "get", "--format", "json")["config"]
            self.assertEqual(active["listeners"], served["listeners"])
        finally:
            self.run_cli(["stop"], timeout=120)
        self.print_test_result(True, "serve refused the clash and kept the Router")

    def test_a_restart_required_apply_waits_for_serve(self):
        self.print_test_header(
            "Restart required from the CLI",
            "config apply saves a listener move; the next serve applies it",
        )
        mock_container = f"{self.runtime_stack.stack_name}-restart-cli-upstream"
        self._write_config(mock_container)
        self._serve()
        try:
            with self._running_mock_upstream(mock_container):
                self._send_mock_chat_completion(mock_container)

                def move(document):
                    document["listeners"][0]["port"] = 8890

                self._edit_config(move)
                code, stdout, stderr = self.run_cli(
                    ["config", "apply", "--config", "config.yaml"], timeout=240
                )
                self.assertEqual(code, 0, f"{stdout}\n{stderr}")
                saved = json.loads(stdout)
                self.assertEqual(saved["status"], "restart_required", saved)
                self.assertNotIn("Envoy", saved["reason"])
                self.assertIn("Restart required: run `vllm-sr serve` to apply.", stderr)

                code, status, _stderr = self.run_cli(["status"], timeout=60)
                self.assertEqual(code, 0, status)
                self.assertIn(
                    "a change saved with `vllm-sr config apply` needs `vllm-sr serve`",
                    status,
                )
                # The running Router keeps the listener it bound at startup.
                self._send_mock_chat_completion(mock_container)

                self._serve()
                headers = self._send_mock_chat_completion(
                    mock_container, listener_port=8890
                )
                self.assertEqual(headers.get("x-vsr-selected-model"), "test-model")
                code, status, _stderr = self.run_cli(["status"], timeout=60)
                self.assertNotIn("Restart required", status)
                self._cli_json("config", "versions")
        finally:
            self.run_cli(["stop"], timeout=120)
        self.print_test_result(True, "the next serve applied the change apply saved")

    def test_failed_serve_preserves_pending_restart(self):
        self.write_minimal_canonical_config(provider="openai")

        def disable_tracing(document):
            services = document.setdefault("global", {}).setdefault("services", {})
            services["observability"] = {"tracing": {"enabled": False}}

        self._edit_config(disable_tracing)
        try:
            self._serve()
            self._edit_config(
                lambda document: document["listeners"][0].update(port=65100)
            )
            saved = self._cli_json("config", "apply", "--config", "config.yaml")
            self.assertEqual(saved["status"], "restart_required", saved)
            runtime_config = (
                Path(self.test_dir)
                / ".vllm-sr"
                / _runtime_config_filename(self.runtime_stack.stack_name)
            )
            staged_file = Path(saved["saved"])
            self.assertEqual(staged_file, pending_restart_path(runtime_config), saved)
            active = runtime_config.read_bytes()
            staged = staged_file.read_bytes()
            pending_file = record_file(runtime_config)
            pending = pending_file.read_bytes()

            code, stdout, stderr = self.run_cli(
                [
                    "serve",
                    "--target",
                    "docker",
                    "--gateway",
                    "standalone",
                    "--config",
                    "config.yaml",
                    "--image-pull-policy",
                    "never",
                ],
                env={"VLLM_SR_PORT_OFFSET": "500"},
            )
            self.assertEqual(code, 1, f"{stdout}\n{stderr}")
            self.assertIn("host port 65600", stderr)

            code, status, stderr = self.run_cli(
                ["status", "router", "--target", "docker"]
            )
            self.assertEqual(code, 0, f"{status}\n{stderr}")
            self.assertRegex(status, r"Router\s+Running")
            self.assertIn("Restart required", status)
            self.assertEqual(pending_file.read_bytes(), pending)
            self.assertEqual(runtime_config.read_bytes(), active)
            self.assertEqual(staged_file.read_bytes(), staged)
        finally:
            self.run_cli(["stop"], timeout=120)

    def test_validate_runs_the_routers_own_validation(self):
        self.print_test_header(
            "config validate",
            "Refuses what the Router refuses and prints the Router's warnings",
        )
        self.write_minimal_canonical_config()

        # Only the Router knows the headers it owns and which models have a
        # calibrated threshold, so both verdicts below are the Router's.
        def guarded(header):
            def edit(document):
                document["global"] = {
                    "model_catalog": {
                        "deployments": {
                            "custom-judge": {
                                "provider": "model_runtime",
                                "artifact": "acme/custom-judge",
                                "revision": "0123456789abcdef0123456789abcdef01234567",
                            }
                        }
                    }
                }
                routing = document["recipes"][0]
                routing["signals"] = {
                    "jailbreak": [{"name": "attack", "deployment": "custom-judge"}]
                }
                routing["decisions"].insert(
                    0,
                    {
                        "name": "guarded",
                        "description": "Requests that attack the assistant",
                        "priority": 200,
                        "rules": {
                            "operator": "AND",
                            "conditions": [{"type": "jailbreak", "name": "attack"}],
                        },
                        "modelRefs": [{"model": "test-model", "use_reasoning": False}],
                        "plugins": [
                            {
                                "type": "header_mutation",
                                "configuration": {
                                    "add": [{"name": header, "value": "guarded"}]
                                },
                            }
                        ],
                    },
                )

            return edit

        self._edit_config(guarded("Authorization"))
        code, stdout, stderr = self.run_cli(
            ["config", "validate", "--config", "config.yaml"], timeout=240
        )
        self.assertEqual(code, 1, f"{stdout}\n{stderr}")
        self.assertIn(
            "Authorization is owned by the Router or Envoy", " ".join(stderr.split())
        )
        self.assertNotIn("Configuration is valid", stdout)

        self.write_minimal_canonical_config()
        self._edit_config(guarded("X-Guarded"))
        code, stdout, stderr = self.run_cli(
            ["config", "validate", "--config", "config.yaml"], timeout=240
        )
        self.assertEqual(code, 0, f"{stdout}\n{stderr}")
        self.assertIn("Checked by the Router in", stdout)
        self.assertIn(
            "has no calibrated threshold for the jailbreak preset",
            " ".join(stderr.split()),
        )
        self.print_test_result(True, "validate gave the Router's verdict and warnings")


if __name__ == "__main__":
    unittest.main()
