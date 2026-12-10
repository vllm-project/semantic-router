"""Helm render assertions for configMap.liveReload: how the Router mounts its config."""

from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

import yaml

CHART = Path(__file__).resolve().parent / "semantic-router"


def router_container(values: dict) -> dict:
    result = subprocess.run(
        [
            "helm",
            "template",
            "live-reload",
            str(CHART),
            "--namespace",
            "default",
            "--show-only",
            "templates/deployment.yaml",
            "-f",
            "-",
        ],
        input=yaml.safe_dump(values),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if result.returncode:
        raise AssertionError(result.stderr)
    spec = yaml.safe_load(result.stdout)["spec"]["template"]["spec"]
    return spec["containers"][0]


def config_mounts(container: dict) -> list[dict]:
    return [m for m in container["volumeMounts"] if m["name"] == "config-volume"]


class ConfigLiveReloadTest(unittest.TestCase):
    def test_default_keeps_the_subpath_mount(self) -> None:
        container = router_container({})
        mounts = {m["mountPath"]: m.get("subPath") for m in config_mounts(container)}
        self.assertEqual(mounts["/app/config/config.yaml"], "config.yaml")
        self.assertNotIn("/app/config/live", mounts)
        self.assertFalse(any(a.startswith("-config=") for a in container["args"]))
        self.assertNotIn(
            "VLLM_SR_CONFIG_BASE_DIR", {e["name"] for e in container["env"]}
        )

    def test_live_reload_mounts_a_refreshing_directory(self) -> None:
        container = router_container({"configMap": {"liveReload": True}})
        mounts = {m["mountPath"]: m.get("subPath") for m in config_mounts(container)}
        # A directory mount kubelet refreshes; config.yaml is no longer a subPath file.
        self.assertIn("/app/config/live", mounts)
        self.assertIsNone(mounts["/app/config/live"])
        self.assertNotIn("/app/config/config.yaml", mounts)
        # tools_db.json is static and keeps its subPath mount.
        self.assertEqual(mounts["/app/config/tools_db.json"], "tools_db.json")
        self.assertIn("-config=/app/config/live/config.yaml", container["args"])
        env = {e["name"]: e.get("value") for e in container["env"]}
        self.assertEqual(env["VLLM_SR_CONFIG_BASE_DIR"], "/app/config")
        # Writes still go through the ConfigMap.
        self.assertIn("VLLM_SR_K8S_CONFIGMAP_NAME", env)

    def test_user_args_follow_the_chart_config_flag(self) -> None:
        container = router_container(
            {"configMap": {"liveReload": True}, "args": ["--secure=true"]}
        )
        self.assertEqual(container["args"][-1], "--secure=true")
        self.assertIn("-config=/app/config/live/config.yaml", container["args"])


if __name__ == "__main__":
    unittest.main()
