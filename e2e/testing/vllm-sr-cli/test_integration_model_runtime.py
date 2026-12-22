#!/usr/bin/env python3
"""`vllm-sr serve --config` with a model the Router runs in its own runtime.

The Quickstart's step 4: a decision signal on a `provider: model_runtime`
deployment, which the Router starts and asks inside its container. The test
takes the signal, its route and the deployment from the page and serves a tiny
random-weight decision package that the router image's `vllm-srun fixture`
writes into the models directory, so nothing is downloaded. The Vela 3.0
page's image rule runs the same way on a vela3-fast-vision package.
"""

import copy
import json
import os
import re
import time
import unittest
from pathlib import Path
from urllib import error as urllib_error
from urllib import request as urllib_request

import test_integration_engine_mode as engine_mode
import yaml
from cli.vsr_trace import TRACE_HEADER, parse_trace
from cli_test_base import CLITestBase
from mock_upstream import PROVIDER_MOCKER_PORT, MockUpstreamMixin
from runtime_http import write_fixture
from serve_session import ServeSessionMixin

QUICKSTART = (
    Path(__file__).resolve().parents[3]
    / "website/docs/model-runtime/get-started/quickstart.md"
)
VELA3 = (
    Path(__file__).resolve().parents[3]
    / "website/docs/model-runtime/supported-models/vela-3/overview.md"
)
YAML_BLOCK = re.compile(r"^```yaml[^\n]*\n(.*?)^```", re.M | re.S)
PACKAGE = "decision-fixture"
VISION_PACKAGE = "vision-fixture"
# The Router mounts the models directory next to config.yaml here.
CONTAINER_MODELS_DIR = "/app/models"
# Until the managed runtime has loaded the package and passed its self-check,
# the signal is unknown and requests take the default route.
ANSWER_TIMEOUT_SECONDS = 300


def quickstart_router_config() -> dict:
    """The router configuration the Quickstart tells readers to save."""
    page = QUICKSTART.read_text(encoding="utf-8")
    for block in YAML_BLOCK.findall(page):
        document = yaml.safe_load(block)
        if isinstance(document, dict) and "recipes" in document:
            return document
    raise AssertionError(f"{QUICKSTART} has no router configuration")


def vela3_vision_router_config() -> dict:
    """The router configuration the Vela 3.0 page gives vela3-fast-vision."""
    page = VELA3.read_text(encoding="utf-8")
    for block in YAML_BLOCK.findall(page):
        document = yaml.safe_load(block)
        if isinstance(document, dict) and "recipes" in document:
            deployments = document["global"]["model_catalog"]["deployments"]
            if any(
                d.get("artifact") == "vllm-sr/vela3-fast-vision"
                for d in deployments.values()
            ):
                return document
    raise AssertionError(f"{VELA3} has no vela3-fast-vision router configuration")


@unittest.skipUnless(
    os.environ.get("RUN_INTEGRATION_TESTS", "").lower() == "true",
    "Integration tests disabled. Set RUN_INTEGRATION_TESTS=true to enable.",
)
class TestServeManagedModelRuntime(MockUpstreamMixin, ServeSessionMixin, CLITestBase):
    """The Router starts a runtime for its deployment and routes on its answers."""

    def test_quickstart_decision_signal_is_answered_by_the_managed_runtime(self):
        self.print_test_header(
            "Managed Model Runtime Integration Test",
            "Serves the Quickstart's decision signal from a runtime the Router starts",
        )
        self._write_decision_package()
        mock_container = f"{self.runtime_stack.stack_name}-runtime-upstream"
        route = self._write_quickstart_config(mock_container)

        serve_process = self._start_serve_background()
        try:
            self._wait_for_serve_success(serve_process)
            self.assertTrue(
                self.wait_for_health(
                    port=self.runtime_stack.api_port,
                    timeout=self.HEALTH_CHECK_TIMEOUT,
                ),
                "router API did not become healthy",
            )
            with self._running_mock_upstream(mock_container):
                selected, matched = self._route_once_answered(mock_container, route)
        finally:
            self._stop_serve_process(serve_process)

        self.assertEqual(selected, route["name"])
        signal = route["rules"]["conditions"][0]["name"]
        self.assertIn(signal, matched.split(","))
        self.print_test_result(True, f"{signal} answered; {selected} selected")

    def _write_decision_package(self) -> None:
        write_fixture(Path(self.test_dir) / "models" / PACKAGE, "decision2", "qwen3")

    def _write_quickstart_config(self, mock_container: str) -> dict:
        """The test stack's config plus the Quickstart's signal, route and
        deployment; returns the route that needs the signal's answer."""
        page = quickstart_router_config()
        signal = copy.deepcopy(page["recipes"][0]["signals"]["systemone"][0])
        route = copy.deepcopy(
            next(
                decision
                for decision in page["recipes"][0]["decisions"]
                if decision["rules"]["conditions"]
            )
        )
        deployments = copy.deepcopy(page["global"]["model_catalog"]["deployments"])
        deployment = deployments[signal["deployment"]]
        self.assertEqual(deployment["provider"], "model_runtime")
        self.assertNotIn("endpoint", deployment, "the page's model must be managed")
        deployment["artifact"] = f"{CONTAINER_MODELS_DIR}/{PACKAGE}"
        # The fixture's weights are random: any answer matches, so the route
        # depends only on the managed runtime answering.
        signal["predicate"] = {"gte": 0}

        config_path = Path(
            self.write_minimal_canonical_config(
                endpoint=f"http://{mock_container}:{PROVIDER_MOCKER_PORT}",
                provider="openai",
                api_only=True,
            )
        )
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        default_route = config["recipes"][0]["decisions"][0]
        route["priority"] = default_route["priority"] + 100
        route["modelRefs"] = copy.deepcopy(default_route["modelRefs"])
        config["recipes"][0]["signals"] = {"systemone": [signal]}
        config["recipes"][0]["decisions"].insert(0, route)
        config["global"].setdefault("model_catalog", {})["deployments"] = deployments
        # The route check reads the systemone signals in x-vsr-trace, a debug header.
        config["global"].setdefault("router", {})["headers"] = {"debug": "any"}
        config_path.write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )
        return route

    def _route_once_answered(self, mock_container: str, route: dict) -> tuple[str, str]:
        """Send requests until the route that needs the answer is selected."""
        deadline = time.time() + ANSWER_TIMEOUT_SECONDS
        selected = matched = ""
        while time.time() < deadline:
            # As on the page: "vllm-sr/auto" lets the Router choose; a named model
            # would skip the decisions.
            headers = self._send_mock_chat_completion(
                mock_container,
                request_headers={"x-vsr-debug": "true"},
                model="vllm-sr/auto",
                content="Plan a three-step proof that there are infinitely many primes.",
            )
            selected = headers.get("x-vsr-selected-decision", "")
            signals = parse_trace(headers.get(TRACE_HEADER)).get("signals")
            matched = ",".join(
                item.removeprefix("systemone:")
                for item in (signals.items if signals else [])
                if item.startswith("systemone:")
            )
            if selected == route["name"]:
                return selected, matched
            time.sleep(2)
        diagnostics = self._container_log_diagnostics((self.ROUTER_CONTAINER_NAME,))
        self.fail(
            f"{route['name']} was not selected within {ANSWER_TIMEOUT_SECONDS} s "
            f"(last: {selected or 'none'})\n{diagnostics}"
        )


@unittest.skipUnless(
    os.environ.get("RUN_INTEGRATION_TESTS", "").lower() == "true",
    "Integration tests disabled. Set RUN_INTEGRATION_TESTS=true to enable.",
)
class TestServeVela3VisionRule(MockUpstreamMixin, ServeSessionMixin, CLITestBase):
    """The Vela 3.0 page's image rule on a vela3-fast-vision deployment the Router starts."""

    def test_the_rule_reads_the_newest_images_and_vouches_for_reading_them(self):
        self.print_test_header(
            "vela3-fast-vision Image Rule Integration Test",
            "Serves the Vela 3.0 page's image rule from a runtime the Router starts",
        )
        write_fixture(
            Path(self.test_dir) / "models" / VISION_PACKAGE, "vela3", "vision"
        )
        mock_container = f"{self.runtime_stack.stack_name}-vision-upstream"
        rule, full = self._write_vision_config(mock_container)
        image = [engine_mode.png_data_url(64, 48, seed) for seed in range(4)]
        one = [self._user("What does this chart show?", image[0])]
        # Four images: two in an earlier turn, two in this one.
        four = [
            self._user("Here are last quarter's charts.", image[0], image[1]),
            {"role": "assistant", "content": "Thanks, I have them."},
            self._user("And this quarter's. What changed?", image[2], image[3]),
        ]

        serve_process = self._start_serve_background()
        try:
            self._wait_for_serve_success(serve_process)
            self.assertTrue(
                self.wait_for_health(
                    port=self.runtime_stack.api_port,
                    timeout=self.HEALTH_CHECK_TIMEOUT,
                ),
                "router API did not become healthy",
            )
            with self._running_mock_upstream(mock_container):
                answered_one = self._matched_once_answered(one, {rule, full})
                answered_four = self._matched(four)
        finally:
            self._stop_serve_process(serve_process)

        self.assertEqual(answered_one & {rule, full}, {rule, full})
        # Four images: the card takes three, so the coverage: full copy has the
        # oldest unread and does not match (on_unscanned: no_match).
        self.assertIn(rule, answered_four)
        self.assertNotIn(full, answered_four)
        self.print_test_result(True, f"{rule} read the newest three of four images")

    def _write_vision_config(self, mock_container: str) -> tuple[str, str]:
        """The test stack's config plus the page's rule and deployment, and a
        coverage: full copy of the rule; returns both rules' names."""
        page = vela3_vision_router_config()
        rule = copy.deepcopy(page["recipes"][0]["signals"]["systemone"][0])
        deployments = copy.deepcopy(page["global"]["model_catalog"]["deployments"])
        deployment = deployments[rule["deployment"]]
        self.assertEqual(deployment["provider"], "model_runtime")
        deployment["artifact"] = f"{CONTAINER_MODELS_DIR}/{VISION_PACKAGE}"
        # The fixture's weights are random: gte 0 matches whenever it answers.
        rule["predicate"] = {"gte": 0}
        full = {
            **copy.deepcopy(rule),
            "name": f"{rule['name']}_full",
            "coverage": "full",
            "on_unscanned": "no_match",
        }

        config_path = Path(
            self.write_minimal_canonical_config(
                endpoint=f"http://{mock_container}:{PROVIDER_MOCKER_PORT}",
                provider="openai",
                api_only=True,
            )
        )
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        default_route = config["recipes"][0]["decisions"][0]
        config["recipes"][0]["signals"] = {"systemone": [rule, full]}
        config["recipes"][0]["decisions"].insert(
            0,
            {
                "name": "chart",
                "priority": default_route["priority"] + 100,
                "rules": {
                    "operator": "OR",
                    "conditions": [
                        {"type": "systemone", "name": rule["name"]},
                        {"type": "systemone", "name": full["name"]},
                    ],
                },
                "modelRefs": copy.deepcopy(default_route["modelRefs"]),
            },
        )
        config["global"].setdefault("model_catalog", {})["deployments"] = deployments
        # The checks read the systemone signals in x-vsr-trace, a debug header.
        config["global"].setdefault("router", {})["headers"] = {"debug": "any"}
        config_path.write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )
        return rule["name"], full["name"]

    @staticmethod
    def _user(text: str, *images: str) -> dict:
        parts = [{"type": "text", "text": text}]
        parts += [{"type": "image_url", "image_url": {"url": url}} for url in images]
        return {"role": "user", "content": parts}

    def _matched(self, messages: list[dict]) -> set[str]:
        """The systemone rules one chat request matched, from x-vsr-trace."""
        listener_port = 8888 + self.runtime_stack.port_offset
        request = urllib_request.Request(
            f"http://localhost:{listener_port}/v1/chat/completions",
            data=json.dumps({"model": "vllm-sr/auto", "messages": messages}).encode(),
            headers={"Content-Type": "application/json", "x-vsr-debug": "true"},
            method="POST",
        )
        deadline = time.time() + 60
        while True:
            try:
                with urllib_request.urlopen(request, timeout=60) as response:
                    response.read()
                    signals = parse_trace(response.headers.get(TRACE_HEADER)).get(
                        "signals"
                    )
                    return {
                        item.removeprefix("systemone:")
                        for item in (signals.items if signals else [])
                        if item.startswith("systemone:")
                    }
            except (urllib_error.URLError, ConnectionError, TimeoutError):
                # The listener answers 503 until the mock upstream is healthy.
                if time.time() > deadline:
                    raise
                time.sleep(2)

    def _matched_once_answered(self, messages: list[dict], rules: set[str]) -> set[str]:
        """Send messages until every rule in rules is answered and matches."""
        deadline = time.time() + ANSWER_TIMEOUT_SECONDS
        matched: set[str] = set()
        while time.time() < deadline:
            matched = self._matched(messages)
            if rules <= matched:
                return matched
            time.sleep(2)
        diagnostics = self._container_log_diagnostics((self.ROUTER_CONTAINER_NAME,))
        self.fail(
            f"{sorted(rules)} were not answered within {ANSWER_TIMEOUT_SECONDS} s "
            f"(last matched: {sorted(matched)})\n{diagnostics}"
        )


if __name__ == "__main__":
    unittest.main()
