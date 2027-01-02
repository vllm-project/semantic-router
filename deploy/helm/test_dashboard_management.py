"""Render contracts for chart-managed Dashboard access."""

from __future__ import annotations

import base64
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

CHART = Path(__file__).resolve().parent / "semantic-router"
RELEASE = "integration-semantic-router"
TOKEN_ENV = "VLLM_SR_DASHBOARD_RECIPE_TOKEN"
TOKEN_HEX_LENGTH = 64
MANAGEMENT_SECRET = f"{RELEASE}-dashboard-management"


def render(overrides: dict, *extra_args: str) -> subprocess.CompletedProcess[str]:
    with tempfile.TemporaryDirectory() as directory:
        values = Path(directory) / "values.yaml"
        values.write_text(yaml.safe_dump(overrides), encoding="utf-8")
        return subprocess.run(
            [
                "helm",
                "template",
                "integration",
                str(CHART),
                "-f",
                str(values),
                *extra_args,
            ],
            capture_output=True,
            text=True,
            check=False,
        )


class DashboardManagementTest(unittest.TestCase):
    def manifests(self, overrides: dict, *extra_args: str) -> dict:
        result = render(overrides, *extra_args)
        self.assertEqual(result.returncode, 0, result.stderr)
        return {
            (resource["kind"], resource["metadata"]["name"]): resource
            for resource in yaml.safe_load_all(result.stdout)
            if resource
        }

    def management(self, manifests: dict) -> dict:
        configmap = manifests["ConfigMap", f"{RELEASE}-config"]
        config = yaml.safe_load(configmap["data"]["config.yaml"])
        return config["global"]["services"].get("management_api", {})

    def env(self, manifests: dict, suffix: str) -> dict:
        deployment = manifests["Deployment", RELEASE + suffix]
        container = deployment["spec"]["template"]["spec"]["containers"][0]
        return {entry["name"]: entry for entry in container["env"]}

    def test_entrypoint_client_auth_survives_config_rendering(self):
        entrypoints = [
            {
                "model_names": ["company/fast", "company/fast-v2"],
                "recipe": "default",
                "client_auth": {
                    "type": "bearer_api_key",
                    "api_key_envs": ["FAST_CURRENT", "FAST_NEXT"],
                },
            },
            {"model_names": ["company/public"], "recipe": "default"},
        ]
        secret_refs = [
            {
                "name": name,
                "valueFrom": {"secretKeyRef": {"name": "entrypoint-keys", "key": key}},
            }
            for name, key in (("FAST_CURRENT", "current"), ("FAST_NEXT", "next"))
        ]
        manifests = self.manifests(
            {
                "dashboard": {"enabled": True},
                "config": {"entrypoints": entrypoints},
                "extraEnv": secret_refs,
            }
        )
        configmap = manifests["ConfigMap", f"{RELEASE}-config"]["data"]["config.yaml"]
        self.assertEqual(yaml.safe_load(configmap)["entrypoints"], entrypoints)
        self.assertNotIn("entrypoint-keys", configmap)
        for ref in secret_refs:
            self.assertEqual(self.env(manifests, "")[ref["name"]], ref)

    def test_dashboard_image_uses_the_global_registry(self):
        manifests = self.manifests(
            {
                "dashboard": {"enabled": True},
                "global": {"imageRegistry": "mirror.test/"},
            }
        )
        for suffix in ("", "-dashboard"):
            deployment = manifests["Deployment", RELEASE + suffix]
            image = deployment["spec"]["template"]["spec"]["containers"][0]["image"]
            self.assertTrue(image.startswith("mirror.test/ghcr.io/"), image)

    def test_dashboard_uses_authenticated_management_service(self):
        manifests = self.manifests({"dashboard": {"enabled": True}})
        management = self.management(manifests)
        self.assertEqual(management["bind_address"], "0.0.0.0")
        self.assertTrue(management["remote_exposure"])
        self.assertEqual(
            manifests["ConfigMap", f"{RELEASE}-config"]["metadata"]["annotations"][
                "semantic-router.vllm.ai/dashboard-management"
            ],
            "true",
        )
        auth = management["auth"]
        self.assertEqual(auth["mode"], "bearer")
        self.assertIn(
            {"env": TOKEN_ENV, "role": "dashboard_control_plane"}, auth["tokens"]
        )
        permissions = auth["roles"]["dashboard_control_plane"]
        self.assertIn("ready.read", permissions)
        self.assertIn("config.read", permissions)
        self.assertNotIn("*", permissions)
        self.assertNotIn("secret_view", permissions)

        secret = manifests["Secret", MANAGEMENT_SECRET]
        encoded = secret["data"]["token"]
        token = base64.b64decode(encoded, validate=True)
        self.assertEqual(len(token), TOKEN_HEX_LENGTH)
        self.assertTrue(all(byte in b"0123456789abcdef" for byte in token))
        self.assertFalse(
            token.decode()
            in manifests["ConfigMap", f"{RELEASE}-config"]["data"]["config.yaml"],
            "The management token must stay out of the ConfigMap.",
        )
        ref = {"name": MANAGEMENT_SECRET, "key": "token"}
        for suffix in ("", "-dashboard"):
            self.assertEqual(
                self.env(manifests, suffix)[TOKEN_ENV]["valueFrom"]["secretKeyRef"], ref
            )

        service = manifests["Service", RELEASE]
        port = next(
            entry
            for entry in service["spec"]["ports"]
            if entry["name"] == "classify-api"
        )
        self.assertEqual(management["port"], port["targetPort"])
        self.assertEqual(
            self.env(manifests, "-dashboard")["TARGET_ROUTER_API_URL"]["value"],
            f"http://{RELEASE}:{port['port']}",
        )

    def test_dashboard_uses_existing_secret_and_preserves_auth(self):
        manifests = self.manifests(
            {
                "dashboard": {
                    "enabled": True,
                    "managementApi": {
                        "existingSecret": "dashboard-token",
                        "existingSecretKey": "router",
                    },
                },
                "service": {"api": {"port": 18080, "targetPort": 19080}},
                "config": {
                    "global": {
                        "services": {
                            "management_api": {
                                "bind_address": "::",
                                "auth": {
                                    "mode": "bearer",
                                    "tokens": [
                                        {"env": "CUSTOM_MGMT_TOKEN", "role": "custom"}
                                    ],
                                    "roles": {"custom": ["ready.read"]},
                                },
                            }
                        }
                    }
                },
            }
        )
        management = self.management(manifests)
        self.assertEqual(management["bind_address"], "::")
        self.assertEqual(management["port"], 19080)
        self.assertIn(
            {"env": "CUSTOM_MGMT_TOKEN", "role": "custom"}, management["auth"]["tokens"]
        )
        self.assertEqual(management["auth"]["roles"]["custom"], ["ready.read"])
        self.assertNotIn(("Secret", MANAGEMENT_SECRET), manifests)
        self.assertEqual(
            self.env(manifests, "-dashboard")[TOKEN_ENV]["valueFrom"]["secretKeyRef"],
            {"name": "dashboard-token", "key": "router"},
        )
        self.assertEqual(
            self.env(manifests, "-dashboard")["TARGET_ROUTER_API_URL"]["value"],
            f"http://{RELEASE}:18080",
        )

    def test_independent_secret_is_not_rendered_by_the_chart_on_upgrade(self):
        overrides = {
            "dashboard": {
                "enabled": True,
                "managementApi": {"existingSecret": "dashboard-token"},
            }
        }
        manifests = self.manifests(overrides, "--is-upgrade")
        self.assertNotIn(("Secret", MANAGEMENT_SECRET), manifests)
        self.assertNotIn(("Secret", "dashboard-token"), manifests)
        for suffix in ("", "-dashboard"):
            self.assertEqual(
                self.env(manifests, suffix)[TOKEN_ENV]["valueFrom"]["secretKeyRef"][
                    "name"
                ],
                "dashboard-token",
            )

    def test_chart_managed_secret_name_is_stable_across_upgrade_renders(self):
        manifests = self.manifests({"dashboard": {"enabled": True}}, "--is-upgrade")
        self.assertIn(("Secret", MANAGEMENT_SECRET), manifests)
        for suffix in ("", "-dashboard"):
            self.assertEqual(
                self.env(manifests, suffix)[TOKEN_ENV]["valueFrom"]["secretKeyRef"][
                    "name"
                ],
                MANAGEMENT_SECRET,
            )

    def test_router_only_keeps_management_local(self):
        manifests = self.manifests({})
        self.assertFalse(self.management(manifests).get("remote_exposure", False))
        self.assertNotIn(TOKEN_ENV, self.env(manifests, ""))
        self.assertNotIn(("Secret", MANAGEMENT_SECRET), manifests)

    def test_dashboard_management_opt_out_preserves_custom_setup(self):
        manifests = self.manifests(
            {"dashboard": {"enabled": True, "managementApi": {"enabled": False}}}
        )
        self.assertFalse(self.management(manifests).get("remote_exposure", False))
        self.assertNotIn(TOKEN_ENV, self.env(manifests, "-dashboard"))
        self.assertNotIn(("Secret", MANAGEMENT_SECRET), manifests)

    def test_dashboard_management_uses_defaults_without_a_values_block(self):
        # An upgrade that reuses a previous chart's values can lack this block.
        manifests = self.manifests(
            {"dashboard": {"enabled": True, "managementApi": None}}
        )
        self.assertEqual(self.management(manifests)["auth"]["mode"], "bearer")
        self.assertEqual(
            self.env(manifests, "-dashboard")[TOKEN_ENV]["valueFrom"]["secretKeyRef"],
            {"name": MANAGEMENT_SECRET, "key": "token"},
        )

    def test_conflicting_management_target_port_fails_render(self):
        result = render(
            {
                "dashboard": {"enabled": True},
                "config": {"global": {"services": {"management_api": {"port": 19080}}}},
            }
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("management_api.port", result.stderr)
        self.assertIn("service.api.targetPort", result.stderr)

    def test_managed_auth_rejects_manual_credential_and_flag_overrides(self):
        manual_credential = [
            {
                "name": TOKEN_ENV,
                "valueFrom": {
                    "secretKeyRef": {
                        "name": "dashboard-token",
                        "key": "token",
                    }
                },
            }
        ]
        cases = (
            ({"extraEnv": manual_credential}, TOKEN_ENV),
            ({"args": ["--management-auth-mode=disabled"]}, "management-auth-mode"),
            ({"dashboard": {"extraEnv": manual_credential}}, TOKEN_ENV),
        )
        for overrides, expected in cases:
            with self.subTest(expected=expected):
                overrides.setdefault("dashboard", {})["enabled"] = True
                result = render(overrides)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(expected, result.stderr)
                self.assertIn("dashboard.managementApi.enabled", result.stderr)
