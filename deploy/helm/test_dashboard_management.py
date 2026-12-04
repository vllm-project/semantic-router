"""Render contracts for chart-managed Dashboard access."""

from __future__ import annotations

import base64
import json
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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
        # `--is-upgrade` exercises the upgrade guard. Without a live cluster the
        # lookup is empty, so only the Helm-owned same-name case (covered by the
        # helm-dashboard-management-secret-upgrade e2e) can be rejected.
        overrides = {
            "dashboard": {
                "enabled": True,
                "managementApi": {"existingSecret": "dashboard-token"},
            }
        }
        for extra_args in ((), ("--is-upgrade",)):
            with self.subTest(extra_args=extra_args):
                manifests = self.manifests(overrides, *extra_args)
                self.assertNotIn(("Secret", MANAGEMENT_SECRET), manifests)
                self.assertNotIn(("Secret", "dashboard-token"), manifests)
                for suffix in ("", "-dashboard"):
                    self.assertEqual(
                        self.env(manifests, suffix)[TOKEN_ENV]["valueFrom"][
                            "secretKeyRef"
                        ]["name"],
                        "dashboard-token",
                    )

    def test_chart_managed_secret_name_is_stable_across_upgrade_renders(self):
        for extra_args in ((), ("--is-upgrade",)):
            with self.subTest(extra_args=extra_args):
                manifests = self.manifests(
                    {"dashboard": {"enabled": True}}, *extra_args
                )
                self.assertIn(("Secret", MANAGEMENT_SECRET), manifests)
                for suffix in ("", "-dashboard"):
                    self.assertEqual(
                        self.env(manifests, suffix)[TOKEN_ENV]["valueFrom"][
                            "secretKeyRef"
                        ]["name"],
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


NAMESPACE = "default"
OWNED_BY_RELEASE = {
    "meta.helm.sh/release-name": "integration",
    "meta.helm.sh/release-namespace": NAMESPACE,
}


class FakeSecretAPI(ThreadingHTTPServer):
    """Serve just enough of the Kubernetes API for Helm's `lookup` of Secrets."""

    def __init__(self, secrets: dict[str, dict[str, str]]):
        super().__init__(("127.0.0.1", 0), FakeSecretAPIHandler)
        self.secrets = secrets


class FakeSecretAPIHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code: int, body: dict) -> None:
        payload = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        path = self.path.split("?")[0]
        secrets = self.server.secrets
        prefix = f"/api/v1/namespaces/{NAMESPACE}/secrets/"
        if path == "/version":
            self.reply(200, {"major": "1", "minor": "34", "gitVersion": "v1.34.0"})
        elif path == "/api":
            self.reply(200, {"kind": "APIVersions", "versions": ["v1"]})
        elif path == "/apis":
            self.reply(200, {"kind": "APIGroupList", "groups": []})
        elif path == "/api/v1":
            resource = {
                "name": "secrets",
                "singularName": "secret",
                "namespaced": True,
                "kind": "Secret",
                "verbs": ["get", "list"],
            }
            self.reply(
                200,
                {
                    "kind": "APIResourceList",
                    "groupVersion": "v1",
                    "resources": [resource],
                },
            )
        elif path.startswith(prefix) and path[len(prefix) :] in secrets:
            name = path[len(prefix) :]
            metadata = {
                "name": name,
                "namespace": NAMESPACE,
                "annotations": secrets[name],
            }
            self.reply(
                200,
                {
                    "apiVersion": "v1",
                    "kind": "Secret",
                    "metadata": metadata,
                    "data": {"token": "eA=="},
                },
            )
        else:
            self.reply(
                404,
                {
                    "kind": "Status",
                    "apiVersion": "v1",
                    "status": "Failure",
                    "reason": "NotFound",
                    "code": 404,
                },
            )


class DashboardManagementSecretHandoffTest(unittest.TestCase):
    """Render against a fake API so the upgrade guard sees live Secrets.

    The cluster-backed regression is the helm-dashboard-management-secret-upgrade
    e2e case; this covers every ownership branch of the guard without a cluster.
    """

    def render_upgrade(
        self,
        secrets: dict[str, dict[str, str]],
        secret_name: str,
        release: str = "integration",
        *flags: str,
    ) -> subprocess.CompletedProcess[str]:
        server = FakeSecretAPI(secrets)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory() as directory:
            kubeconfig = Path(directory) / "kubeconfig"
            kubeconfig.write_text(
                yaml.safe_dump(
                    {
                        "apiVersion": "v1",
                        "kind": "Config",
                        "clusters": [
                            {
                                "name": "fake",
                                "cluster": {
                                    "server": f"http://127.0.0.1:{server.server_port}"
                                },
                            }
                        ],
                        "users": [{"name": "fake", "user": {}}],
                        "contexts": [
                            {
                                "name": "fake",
                                "context": {
                                    "cluster": "fake",
                                    "user": "fake",
                                    "namespace": NAMESPACE,
                                },
                            }
                        ],
                        "current-context": "fake",
                    }
                ),
                encoding="utf-8",
            )
            kubeconfig.chmod(0o600)
            return subprocess.run(
                [
                    "helm",
                    "template",
                    release,
                    str(CHART),
                    "--set",
                    "dashboard.enabled=true",
                    "--set",
                    f"dashboard.managementApi.existingSecret={secret_name}",
                    "--dry-run=server",
                    "--kubeconfig",
                    str(kubeconfig),
                    *flags,
                ],
                capture_output=True,
                text=True,
                check=False,
            )

    def test_upgrade_rejects_the_secret_this_release_manages(self):
        result = self.render_upgrade(
            {MANAGEMENT_SECRET: OWNED_BY_RELEASE},
            MANAGEMENT_SECRET,
            "integration",
            "--is-upgrade",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("dashboard.managementApi.existingSecret", result.stderr)
        self.assertIn(MANAGEMENT_SECRET, result.stderr)
        self.assertIn("this Helm release manages", result.stderr)

    def test_other_secrets_keep_working_on_upgrade(self):
        other_release = {**OWNED_BY_RELEASE, "meta.helm.sh/release-name": "other"}
        other_namespace = {**OWNED_BY_RELEASE, "meta.helm.sh/release-namespace": "else"}
        cases = {
            "independent name": ({"dashboard-token": {}}, "dashboard-token", False),
            "not found live": ({}, MANAGEMENT_SECRET, False),
            "same name, unowned": ({MANAGEMENT_SECRET: {}}, MANAGEMENT_SECRET, False),
            "same name, other release": (
                {MANAGEMENT_SECRET: other_release},
                MANAGEMENT_SECRET,
                False,
            ),
            "same name, other namespace": (
                {MANAGEMENT_SECRET: other_namespace},
                MANAGEMENT_SECRET,
                False,
            ),
            "owned by this release, other name": (
                {"dashboard-token": OWNED_BY_RELEASE},
                "dashboard-token",
                False,
            ),
            "first install": (
                {MANAGEMENT_SECRET: OWNED_BY_RELEASE},
                MANAGEMENT_SECRET,
                True,
            ),
        }
        for label, (secrets, name, install) in cases.items():
            with self.subTest(label):
                flags = () if install else ("--is-upgrade",)
                result = self.render_upgrade(secrets, name, "integration", *flags)
                self.assertEqual(result.returncode, 0, result.stderr)
                documents = [d for d in yaml.safe_load_all(result.stdout) if d]
                self.assertNotIn(
                    ("Secret", MANAGEMENT_SECRET),
                    {(d["kind"], d["metadata"]["name"]) for d in documents},
                )


if __name__ == "__main__":
    unittest.main()
