"""Helm-gate contracts for the opt-in ConfigMap live-reload directory mount (offline)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CHART = ROOT / "deploy" / "helm" / "semantic-router"


def render(values: dict) -> list[dict]:
    with tempfile.TemporaryDirectory() as directory:
        values_file = Path(directory) / "values.yaml"
        values_file.write_text(yaml.safe_dump(values), encoding="utf-8")
        result = subprocess.run(
            ["helm", "template", "live-reload", str(CHART), "-f", str(values_file)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    if result.returncode:
        raise AssertionError(result.stderr)
    return [doc for doc in yaml.safe_load_all(result.stdout) if isinstance(doc, dict)]


def container(docs: list[dict], component: str) -> dict:
    return next(
        doc["spec"]["template"]["spec"]["containers"][0]
        for doc in docs
        if doc.get("kind") == "Deployment"
        and doc["metadata"]["labels"].get("app.kubernetes.io/component") == component
    )


def env_value(target: dict, name: str):
    return next((e.get("value") for e in target["env"] if e["name"] == name), None)


def mount(target: dict, path: str) -> dict:
    return next(m for m in target["volumeMounts"] if m["mountPath"] == path)


def mounts(target: dict, path: str) -> list[dict]:
    return [m for m in target["volumeMounts"] if m["mountPath"] == path]


class ConfigLiveReloadTest(unittest.TestCase):
    def test_the_default_render_keeps_the_subpath_mounts_and_rollout(self):
        docs = render({"dashboard": {"enabled": True}})
        for component in ("router", "dashboard"):
            target = container(docs, component)
            self.assertIsNone(env_value(target, "VLLM_SR_K8S_CONFIG_LIVE_RELOAD"))
            self.assertIsNone(
                next(
                    (
                        m
                        for m in target["volumeMounts"]
                        if m["mountPath"] == "/app/config-live"
                    ),
                    None,
                )
            )
            self.assertEqual(
                mount(target, "/app/config/config.yaml")["subPath"], "config.yaml"
            )
            self.assertEqual(
                mount(target, "/app/config/tools_db.json")["subPath"], "tools_db.json"
            )
        # The images keep their own Router config default and Dashboard CMD.
        self.assertNotIn("-config", container(docs, "router")["args"])
        self.assertNotIn("args", container(docs, "dashboard"))

    def test_live_reload_mounts_the_configmap_directory_and_reports_a_refreshing_mount(
        self,
    ):
        docs = render(
            {"dashboard": {"enabled": True}, "configMap": {"liveReload": True}}
        )
        router = container(docs, "router")
        self.assertIn("-config=/app/config-live/config.yaml", router["args"])
        self.assertEqual(env_value(router, "VLLM_SR_K8S_CONFIG_LIVE_RELOAD"), "true")
        # Relative assets keep resolving under the image's /app/config root.
        self.assertEqual(env_value(router, "VLLM_SR_CONFIG_BASE_DIR"), "/app/config")
        live = mount(router, "/app/config-live")
        self.assertEqual(live["name"], "config-volume")
        self.assertNotIn("subPath", live)
        self.assertTrue(live["readOnly"])
        # The existing per-file subPath mounts and checksum rollout stay.
        self.assertEqual(
            mount(router, "/app/config/config.yaml")["subPath"], "config.yaml"
        )
        self.assertEqual(
            mount(router, "/app/config/tools_db.json")["subPath"], "tools_db.json"
        )
        self.assertIn(
            "checksum/config:",
            yaml.safe_dump(docs, sort_keys=False),
        )

        dashboard = container(docs, "dashboard")
        self.assertEqual(
            dashboard["args"],
            [
                "/app/dashboard-backend",
                "-static=/app/frontend",
                "-config=/app/config-live/config.yaml",
            ],
        )
        self.assertEqual(env_value(dashboard, "VLLM_SR_K8S_CONFIG_LIVE_RELOAD"), "true")
        self.assertEqual(
            env_value(dashboard, "ROUTER_CONFIG_PATH"), "/app/config-live/config.yaml"
        )
        dash_live = mount(dashboard, "/app/config-live")
        self.assertEqual(dash_live["name"], "config-volume")
        self.assertNotIn("subPath", dash_live)
        self.assertEqual(
            mount(dashboard, "/app/config/config.yaml")["subPath"], "config.yaml"
        )

    def test_live_reload_without_a_dashboard_still_renders_the_router_mount(self):
        docs = render({"configMap": {"liveReload": True}})
        self.assertIn(
            "-config=/app/config-live/config.yaml", container(docs, "router")["args"]
        )

    def test_live_reload_rejects_a_router_arg_that_overrides_the_live_config(self):
        for flag in ("-config=/app/config/config.yaml", "--config", "-config"):
            with self.subTest(flag=flag):
                with self.assertRaises(AssertionError) as failure:
                    render({"configMap": {"liveReload": True}, "args": [flag]})
                self.assertIn("configMap.liveReload", str(failure.exception))

    def test_a_config_arg_is_allowed_when_live_reload_is_off(self):
        # The image entrypoint starts the Router on its bundled config; an
        # override stays the operator's choice on the default subPath mount.
        docs = render({"args": ["-config=/app/config/config.yaml"]})
        self.assertIn(
            "-config=/app/config/config.yaml", container(docs, "router")["args"]
        )

    def test_live_reload_rejects_a_router_extra_volume_mount_at_the_live_config_path(
        self,
    ):
        values = {
            "configMap": {"liveReload": True},
            "extraVolumes": [{"name": "custom-config-assets", "emptyDir": {}}],
            "extraVolumeMounts": [
                {"name": "custom-config-assets", "mountPath": "/app/config-live"}
            ],
        }
        with self.assertRaises(AssertionError) as failure:
            render(values)
        message = str(failure.exception)
        self.assertIn("/app/config-live", message)
        self.assertIn("extraVolumeMounts", message)

    def test_a_router_live_config_mount_is_allowed_when_live_reload_is_off(self):
        values = {
            "extraVolumes": [{"name": "custom-config-assets", "emptyDir": {}}],
            "extraVolumeMounts": [
                {"name": "custom-config-assets", "mountPath": "/app/config-live"}
            ],
        }
        router = container(render(values), "router")
        self.assertEqual(
            [entry["name"] for entry in mounts(router, "/app/config-live")],
            ["custom-config-assets"],
        )

    def test_live_reload_rejects_dashboard_persistence_at_the_live_config_path(self):
        values = {
            "configMap": {"liveReload": True},
            "dashboard": {
                "enabled": True,
                "persistence": {"enabled": True, "mountPath": "/app/config-live"},
            },
        }
        with self.assertRaises(AssertionError) as failure:
            render(values)
        message = str(failure.exception)
        self.assertIn("/app/config-live", message)
        self.assertIn("dashboard.persistence.mountPath", message)

    def test_dashboard_live_config_mount_is_allowed_when_live_reload_is_off(self):
        values = {
            "dashboard": {
                "enabled": True,
                "persistence": {"enabled": True, "mountPath": "/app/config-live"},
            },
        }
        dashboard = container(render(values), "dashboard")
        self.assertEqual(
            [entry["name"] for entry in mounts(dashboard, "/app/config-live")],
            ["dashboard-data"],
        )


if __name__ == "__main__":
    unittest.main()
