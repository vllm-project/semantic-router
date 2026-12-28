"""Helm-gate contracts for how the Router pod stops: its grace period and lifecycle hooks (offline)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CHART = ROOT / "deploy" / "helm" / "semantic-router"
# The standalone gateway's default drain (global.router.drain_timeout_seconds)
# and the 5 s the Router keeps after it for its own resources.
DEFAULT_DRAIN_SECONDS = 25
SHUTDOWN_RESERVE_SECONDS = 5


def router_pod(values: dict) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as handle:
        yaml.safe_dump(values, handle)
        handle.flush()
        result = subprocess.run(
            ["helm", "template", "grace", str(CHART), "-f", handle.name],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    if result.returncode:
        raise AssertionError(result.stderr)
    return next(
        doc["spec"]["template"]["spec"]
        for doc in yaml.safe_load_all(result.stdout)
        if isinstance(doc, dict)
        and doc.get("kind") == "Deployment"
        and doc["metadata"]["labels"].get("app.kubernetes.io/component") == "router"
    )


class ShutdownGraceTest(unittest.TestCase):
    def test_defaults_keep_serving_until_the_service_drops_the_pod(self):
        # A stopping Pod still receives new connections until the Service's
        # endpoints drop it, so by default the Router waits in preStop before
        # its listeners close, and the grace period covers that wait.
        pod = router_pod({})
        lifecycle = pod["containers"][0].get("lifecycle")
        self.assertIsNotNone(lifecycle, "the Router container has no preStop delay")
        # exec, not the sleep action, which needs Kubernetes 1.30 or newer.
        command = lifecycle["preStop"]["exec"]["command"]
        self.assertEqual(command[0], "sleep")
        delay = int(command[1])
        self.assertGreater(delay, 0)
        # Unset, Kubernetes gives the Pod 30 s.
        self.assertGreater(
            pod.get("terminationGracePeriodSeconds", 30),
            delay + DEFAULT_DRAIN_SECONDS + SHUTDOWN_RESERVE_SECONDS,
        )

    def test_grace_period_and_pre_stop_hook_reach_the_router_pod(self):
        pre_stop = {"preStop": {"exec": {"command": ["sleep", "15"]}}}
        pod = router_pod({"terminationGracePeriodSeconds": 220, "lifecycle": pre_stop})
        self.assertEqual(pod["terminationGracePeriodSeconds"], 220)
        self.assertEqual(pod["containers"][0]["lifecycle"], pre_stop)

    def test_a_lifecycle_replaces_the_default_pre_stop_hook(self):
        lifecycle = {"preStop": {"sleep": {"seconds": 3}}}
        pod = router_pod({"lifecycle": lifecycle})
        self.assertEqual(pod["containers"][0]["lifecycle"], lifecycle)

    def test_an_empty_lifecycle_turns_the_pre_stop_delay_off(self):
        pod = router_pod({"lifecycle": {}})
        self.assertNotIn("lifecycle", pod["containers"][0])

    def test_a_null_grace_period_keeps_the_kubernetes_default(self):
        pod = router_pod({"terminationGracePeriodSeconds": None})
        self.assertNotIn("terminationGracePeriodSeconds", pod)

    def test_an_explicit_zero_grace_period_reaches_the_router_pod(self):
        pod = router_pod({"terminationGracePeriodSeconds": 0})
        self.assertEqual(pod["terminationGracePeriodSeconds"], 0)


if __name__ == "__main__":
    unittest.main()
