"""Helm render assertions for the Router's model claim rollout strategy."""

from __future__ import annotations

import json
import subprocess
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import urlsplit

import yaml

CHART = Path(__file__).resolve().parent / "semantic-router"
RELEASE = "rollout"
EXCLUSIVE = "ReadWriteOncePod"
RECREATE = {"type": "Recreate", "rollingUpdate": None}
EXTERNAL_CLAIM = "external-models"
FORBIDDEN = f'persistentvolumeclaims "{EXTERNAL_CLAIM}" is forbidden'


def render_spec(values: dict, *args: str, template: str = "deployment.yaml") -> dict:
    result = subprocess.run(
        [
            "helm",
            "template",
            RELEASE,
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
def claim_kubeconfig(
    directory: Path,
    access_mode: str | list[str] | None = None,
    claim_name: str = EXTERNAL_CLAIM,
) -> Iterator[Path]:
    """Expose discovery, a migrated Router Deployment, and an optional claim."""
    apps_version = {"groupVersion": "apps/v1", "version": "v1"}
    discovery = {
        "/version": {"major": "1", "minor": "34", "gitVersion": "v1.34.3"},
        "/api": {"kind": "APIVersions", "versions": ["v1"]},
        "/apis": {
            "kind": "APIGroupList",
            "groups": [
                {
                    "name": "apps",
                    "versions": [apps_version],
                    "preferredVersion": apps_version,
                }
            ],
        },
        "/apis/apps/v1": {
            "kind": "APIResourceList",
            "groupVersion": "apps/v1",
            "resources": [
                {
                    "name": "deployments",
                    "kind": "Deployment",
                    "namespaced": True,
                    "verbs": ["get"],
                }
            ],
        },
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
    deployment_name = f"{RELEASE}-semantic-router"
    deployment_path = f"/apis/apps/v1/namespaces/default/deployments/{deployment_name}"
    claim_path = f"/api/v1/namespaces/default/persistentvolumeclaims/{claim_name}"

    class KubernetesAPI(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path in discovery:
                status, body = HTTPStatus.OK, discovery[path]
            elif path == deployment_path:
                status = HTTPStatus.OK
                body = {
                    "apiVersion": "apps/v1",
                    "kind": "Deployment",
                    "metadata": {"name": deployment_name, "namespace": "default"},
                    "spec": {
                        "selector": {
                            "matchLabels": {"app.kubernetes.io/component": "router"}
                        }
                    },
                }
            elif path == claim_path and access_mode:
                status, body = HTTPStatus.OK, {
                    "apiVersion": "v1",
                    "kind": "PersistentVolumeClaim",
                    "metadata": {"name": claim_name, "namespace": "default"},
                    "spec": {
                        "accessModes": (
                            access_mode
                            if isinstance(access_mode, list)
                            else [access_mode]
                        )
                    },
                }
            else:
                forbidden = path == claim_path
                status = HTTPStatus.FORBIDDEN if forbidden else HTTPStatus.NOT_FOUND
                body = {
                    "apiVersion": "v1",
                    "kind": "Status",
                    "status": "Failure",
                    "reason": "Forbidden" if forbidden else "NotFound",
                    "message": (
                        f'persistentvolumeclaims "{claim_name}" is forbidden'
                        if forbidden
                        else "Not found"
                    ),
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

    def test_single_node_model_claim_recreates_the_pod(self) -> None:
        # A rolling update of one Router replica on a claim one node mounts at a time
        # waits for room on that node and can stall for good (issue #8290).
        for values in (
            {},
            {"persistence": {"accessMode": "ReadWriteOnce"}},
            {"persistence": {"accessMode": "auto"}},
            {"persistence": {"accessMode": ""}},
            {"persistence": {"accessMode": EXCLUSIVE}},
        ):
            with self.subTest(values=values):
                self.assertEqual(render_spec(values).get("strategy"), RECREATE)

    def test_strategy_value_is_rendered_as_given(self) -> None:
        rolling = {
            "type": "RollingUpdate",
            "rollingUpdate": {"maxSurge": 0, "maxUnavailable": 1},
        }
        for values, expected in (
            # It wins over the detection, both ways.
            ({"strategy": rolling}, rolling),
            ({"strategy": rolling, "persistence": {"accessMode": EXCLUSIVE}}, rolling),
            (
                {"strategy": {"type": "Recreate"}, "persistence": {"enabled": False}},
                RECREATE,
            ),
            # A Recreate given without rollingUpdate also clears server defaults, once.
            ({"strategy": {"type": "Recreate"}}, RECREATE),
            ({"strategy": RECREATE}, RECREATE),
        ):
            with self.subTest(values=values):
                self.assertEqual(render_spec(values).get("strategy"), expected)

    def test_shared_read_write_once_claim_keeps_rolling_update(self) -> None:
        # Several replicas already share the claim's node; Recreate would stop them all.
        for values in (
            {"replicaCount": 2},
            {"autoscaling": {"enabled": True, "minReplicas": 1, "maxReplicas": 3}},
        ):
            with self.subTest(values=values):
                self.assertNotIn("strategy", render_spec(values))
                # A ReadWriteOncePod claim still cannot take a second Pod.
                exclusive = {**values, "persistence": {"accessMode": EXCLUSIVE}}
                self.assertEqual(render_spec(exclusive).get("strategy"), RECREATE)

    def test_autoscaler_capped_at_one_replica_recreates_the_pod(self) -> None:
        # maxReplicas 1 can never add a second Pod to share the node, so it is a
        # single replica, and a surge Pod could stall on a full node.
        values = {"autoscaling": {"enabled": True, "minReplicas": 1, "maxReplicas": 1}}
        self.assertEqual(render_spec(values).get("strategy"), RECREATE)

    def test_other_model_storage_keeps_default_rollout(self) -> None:
        for values in (
            {"persistence": {"enabled": False}},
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
        for values in ({}, {"persistence": {"accessMode": "auto"}}):
            with self.subTest(values=values):
                self.assertEqual(
                    render_spec(values, template="pvc.yaml")["accessModes"],
                    ["ReadWriteOnce"],
                )

    def test_existing_claim_upgrade_works_without_permission_to_read_the_claim(
        self,
    ) -> None:
        with (
            TemporaryDirectory() as directory,
            claim_kubeconfig(Path(directory)) as config,
        ):
            args = ("--dry-run=server", "--kubeconfig", str(config))
            for mode, strategy in (
                (None, None),
                ("ReadWriteOnce", None),
                (EXCLUSIVE, {"type": "Recreate", "rollingUpdate": None}),
            ):
                with self.subTest(mode=mode):
                    persistence = {"existingClaim": EXTERNAL_CLAIM}
                    if mode is not None:
                        persistence["accessMode"] = mode
                    values = {
                        "dashboard": {"enabled": False},
                        "persistence": persistence,
                    }
                    self.assertEqual(
                        render_spec(values, *args).get("strategy"), strategy
                    )

    def test_auto_mode_reads_the_claim(self) -> None:
        values = {
            "dashboard": {"enabled": False},
            "persistence": {"existingClaim": EXTERNAL_CLAIM, "accessMode": "auto"},
        }
        with TemporaryDirectory() as directory:
            for mode, expected in (
                (EXCLUSIVE, RECREATE),
                ("ReadWriteOnce", RECREATE),
                ("ReadWriteMany", None),
                # Mountable from any node: the surge Pod can schedule elsewhere.
                (["ReadWriteOnce", "ReadWriteMany"], None),
            ):
                with (
                    self.subTest(mode=mode),
                    claim_kubeconfig(Path(directory), mode) as config,
                ):
                    args = ("--dry-run=server", "--kubeconfig", str(config))
                    self.assertEqual(
                        render_spec(values, *args).get("strategy"), expected
                    )
            with (
                claim_kubeconfig(Path(directory)) as config,
                self.assertRaisesRegex(AssertionError, FORBIDDEN),
            ):
                render_spec(values, "--dry-run=server", "--kubeconfig", str(config))


MANAGED_CLAIM = f"{RELEASE}-semantic-router-models"
CUSTOM_MODELS_MOUNT = {
    "dashboard": {"enabled": False},
    "extraVolumes": [
        {
            "name": "preloaded",
            "persistentVolumeClaim": {"claimName": "preloaded-models"},
        }
    ],
    "extraVolumeMounts": [{"name": "preloaded", "mountPath": "/app/models"}],
}


def rendered_claims(values: dict, *args: str) -> list[str]:
    """Names of the model claims pvc.yaml renders; empty when it renders none."""
    result = subprocess.run(
        [
            "helm",
            "template",
            RELEASE,
            str(CHART),
            "--namespace",
            "default",
            "--show-only",
            "templates/pvc.yaml",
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
        if "could not find template templates/pvc.yaml" in result.stderr:
            return []
        raise AssertionError(result.stderr)
    return [
        doc["metadata"]["name"]
        for doc in yaml.safe_load_all(result.stdout)
        if isinstance(doc, dict)
    ]


class ModelClaimCustomMountTest(unittest.TestCase):
    def test_chart_creates_the_model_claim_by_default(self) -> None:
        self.assertEqual(
            rendered_claims({"dashboard": {"enabled": False}}), [MANAGED_CLAIM]
        )

    def test_custom_models_mount_skips_the_unused_model_claim(self) -> None:
        for mount_path in ("/app/models", "/app/models/"):
            values = {
                **CUSTOM_MODELS_MOUNT,
                "extraVolumeMounts": [
                    {"name": "preloaded", "mountPath": mount_path}
                ],
            }
            with self.subTest(mount_path=mount_path):
                self.assertEqual(rendered_claims(values), [])
                deployment = render_spec(values)["template"]["spec"]
                claims = [
                    volume["persistentVolumeClaim"]["claimName"]
                    for volume in deployment["volumes"]
                    if "persistentVolumeClaim" in volume
                ]
                self.assertNotIn(MANAGED_CLAIM, claims)

    def test_upgrade_keeps_a_model_claim_an_earlier_release_created(self) -> None:
        with TemporaryDirectory() as directory:
            for existing, expected in ((True, [MANAGED_CLAIM]), (False, [])):
                with (
                    self.subTest(existing=existing),
                    claim_kubeconfig(
                        Path(directory),
                        "ReadWriteOnce" if existing else None,
                        claim_name=MANAGED_CLAIM if existing else EXTERNAL_CLAIM,
                    ) as config,
                ):
                    args = (
                        "--is-upgrade",
                        "--dry-run=server",
                        "--kubeconfig",
                        str(config),
                    )
                    self.assertEqual(
                        rendered_claims(CUSTOM_MODELS_MOUNT, *args), expected
                    )
