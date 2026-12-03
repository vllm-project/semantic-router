"""Helm render assertions for the Router's model claim rollout strategy."""

from __future__ import annotations

import json
import subprocess
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import urlsplit

import yaml

CHART = Path(__file__).resolve().parent / "semantic-router"
EXCLUSIVE = "ReadWriteOncePod"
EXTERNAL_CLAIM = "external-models"
FORBIDDEN = f'persistentvolumeclaims "{EXTERNAL_CLAIM}" is forbidden'


def render_spec(values: dict, *args: str, template: str = "deployment.yaml") -> dict:
    result = subprocess.run(
        [
            "helm",
            "template",
            "rollout",
            str(CHART),
            "--is-upgrade",
            "--namespace",
            "default",
            "--show-only",
            f"templates/{template}",
            "-f",
            "-",
            *args,
        ],
        input=yaml.safe_dump(values),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if result.returncode:
        raise AssertionError(result.stderr)
    return yaml.safe_load(result.stdout)["spec"]


@contextmanager
def restricted_kubeconfig(directory: Path) -> Iterator[Path]:
    """Expose Kubernetes discovery but deny reads of the external claim."""
    discovery = {
        "/version": {"major": "1", "minor": "34", "gitVersion": "v1.34.3"},
        "/api": {"kind": "APIVersions", "versions": ["v1"]},
        "/apis": {"kind": "APIGroupList", "groups": []},
        "/api/v1": {
            "kind": "APIResourceList",
            "groupVersion": "v1",
            "resources": [
                {"name": name, "kind": kind, "namespaced": True, "verbs": ["get"]}
                for name, kind in (
                    ("persistentvolumeclaims", "PersistentVolumeClaim"),
                    ("configmaps", "ConfigMap"),
                )
            ],
        },
    }
    claim_path = f"/api/v1/namespaces/default/persistentvolumeclaims/{EXTERNAL_CLAIM}"

    class KubernetesAPI(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path in discovery:
                status, body = 200, discovery[path]
            else:
                status = 403 if path == claim_path else 404
                body = {
                    "apiVersion": "v1",
                    "kind": "Status",
                    "status": "Failure",
                    "reason": "Forbidden" if status == 403 else "NotFound",
                    "message": FORBIDDEN if status == 403 else "Not found",
                    "code": status,
                }
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, format: str, *args: object) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), KubernetesAPI) as server:
        config = directory / "kubeconfig.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "apiVersion": "v1",
                    "kind": "Config",
                    "clusters": [
                        {
                            "name": "fixture",
                            "cluster": {
                                "server": f"http://127.0.0.1:{server.server_port}"
                            },
                        }
                    ],
                    "contexts": [
                        {
                            "name": "fixture",
                            "context": {"cluster": "fixture", "user": "deployer"},
                        }
                    ],
                    "current-context": "fixture",
                    "users": [{"name": "deployer", "user": {}}],
                }
            ),
            encoding="utf-8",
        )
        config.chmod(0o600)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield config
        finally:
            server.shutdown()
            thread.join()


class ModelClaimRolloutTest(unittest.TestCase):
    def test_exclusive_model_claim_recreates_the_pod(self) -> None:
        for claim in ("", EXTERNAL_CLAIM):
            with self.subTest(existing_claim=claim):
                spec = render_spec(
                    {"persistence": {"accessMode": EXCLUSIVE, "existingClaim": claim}}
                )
                self.assertEqual(
                    spec.get("strategy"), {"type": "Recreate", "rollingUpdate": None}
                )
                if claim:
                    models_volume = next(
                        volume
                        for volume in spec["template"]["spec"]["volumes"]
                        if volume["name"] == "models-volume"
                    )
                    self.assertEqual(
                        models_volume["persistentVolumeClaim"]["claimName"], claim
                    )

    def test_other_model_storage_keeps_default_rollout(self) -> None:
        for values in (
            {},
            {"persistence": {"accessMode": "ReadWriteMany"}},
            {"persistence": {"existingClaim": EXTERNAL_CLAIM}},
            {"persistence": {"enabled": False, "accessMode": EXCLUSIVE}},
            {
                "persistence": {"accessMode": EXCLUSIVE},
                "extraVolumes": [{"name": "other-models", "emptyDir": {}}],
                "extraVolumeMounts": [
                    {"name": "other-models", "mountPath": "/app/models"}
                ],
            },
        ):
            with self.subTest(values=values):
                self.assertNotIn("strategy", render_spec(values))

    def test_managed_model_claim_defaults_to_read_write_once(self) -> None:
        self.assertEqual(
            render_spec({}, template="pvc.yaml")["accessModes"], ["ReadWriteOnce"]
        )

    def test_explicit_mode_does_not_require_permission_to_read_the_claim(self) -> None:
        values = {
            "dashboard": {"enabled": False},
            "persistence": {"existingClaim": EXTERNAL_CLAIM},
        }
        with TemporaryDirectory() as directory, restricted_kubeconfig(
            Path(directory)
        ) as config:
            args = ("--dry-run=server", "--kubeconfig", str(config))
            with self.assertRaisesRegex(AssertionError, FORBIDDEN):
                render_spec(values, *args)
            for mode, strategy in (
                ("ReadWriteOnce", None),
                (EXCLUSIVE, {"type": "Recreate", "rollingUpdate": None}),
            ):
                with self.subTest(mode=mode):
                    explicit = {
                        **values,
                        "persistence": {**values["persistence"], "accessMode": mode},
                    }
                    self.assertEqual(
                        render_spec(explicit, *args).get("strategy"), strategy
                    )
