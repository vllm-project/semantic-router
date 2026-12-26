from __future__ import annotations

import json
import os
import threading
import unittest
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING
from unittest.mock import patch
from urllib.parse import urlsplit

import yaml
from model_storage_release import (
    ModelRelease,
    model_charts,
    release_manifest,
    run_release,
)
from test_data_volume import RELEASE, claims, helm, render, router_pod, volume

if TYPE_CHECKING:
    import subprocess

CLAIM = "data-semantic-router-models"
STORAGE_CLASS_SOURCE_ANNOTATION = "semantic-router.vllm.ai/storage-class-source"
CLUSTER_DEFAULT_SOURCE = "cluster-default"

RESOURCES: dict[str, tuple[tuple[str, str, bool], ...]] = {
    "v1": (
        ("configmaps", "ConfigMap", True),
        ("persistentvolumeclaims", "PersistentVolumeClaim", True),
        ("secrets", "Secret", True),
        ("serviceaccounts", "ServiceAccount", True),
        ("services", "Service", True),
    ),
    "apps/v1": (("deployments", "Deployment", True),),
    "rbac.authorization.k8s.io/v1": (
        ("clusterroles", "ClusterRole", False),
        ("clusterrolebindings", "ClusterRoleBinding", False),
        ("roles", "Role", True),
        ("rolebindings", "RoleBinding", True),
    ),
}


def upgrade_render(
    *, endpoint: str, values: dict[str, object] | None = None
) -> subprocess.CompletedProcess[str]:
    return helm(
        "template",
        "--is-upgrade",
        "--dry-run=server",
        # This fixture serves lookups, not Kubernetes OpenAPI schemas.
        "--disable-openapi-validation",
        "--namespace",
        "default",
        "--kubeconfig",
        os.devnull,
        "--kube-apiserver",
        endpoint,
        "--show-only",
        "templates/pvc.yaml",
        values=values,
    )


def pvc_api(
    *,
    storage_class: str | None,
    namespace: str = "default",
    name: str = CLAIM,
    annotations: dict[str, str] | None = None,
    managed_fields: list[dict] | None = None,
    status: HTTPStatus = HTTPStatus.OK,
) -> AbstractContextManager[tuple[str, list[str]]]:
    spec: dict[str, object] = {
        "accessModes": ["ReadWriteOnce"],
        "resources": {"requests": {"storage": "10Gi"}},
        "volumeName": "model-pv",
    }
    if storage_class is not None:
        spec["storageClassName"] = storage_class
    metadata: dict[str, object] = {"name": name, "namespace": namespace}
    if annotations is not None:
        metadata["annotations"] = annotations
    if managed_fields is not None:
        metadata["managedFields"] = managed_fields
    claim = {
        "apiVersion": "v1",
        "kind": "PersistentVolumeClaim",
        "metadata": metadata,
        "spec": spec,
        "status": {"phase": "Bound"},
    }

    def get_claim(method: str, url: str, _: dict) -> tuple[HTTPStatus, dict]:
        path = f"/api/v1/namespaces/{namespace}/persistentvolumeclaims/{name}"
        if method == "GET" and urlsplit(url).path == path:
            return status, claim if status == HTTPStatus.OK else {}
        return HTTPStatus.NOT_FOUND, {}

    return chart_api(get_claim)


@contextmanager
def chart_api(
    respond: Callable[[str, str, dict], tuple[HTTPStatus, dict]],
) -> Iterator[tuple[str, list[str]]]:
    requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def handle_request(self) -> None:
            path = urlsplit(self.path).path
            requests.append(path)
            code = HTTPStatus.OK
            if path == "/version":
                body = {"major": "1", "minor": "34", "gitVersion": "v1.34.0"}
            elif path == "/api":
                body = {"kind": "APIVersions", "versions": ["v1"]}
            elif path == "/apis":
                body = {
                    "kind": "APIGroupList",
                    "groups": [
                        {
                            "name": group_version.split("/")[0],
                            "versions": [
                                {"groupVersion": group_version, "version": "v1"}
                            ],
                            "preferredVersion": {
                                "groupVersion": group_version,
                                "version": "v1",
                            },
                        }
                        for group_version in RESOURCES
                        if group_version != "v1"
                    ],
                }
            elif path.removeprefix("/api/").removeprefix("/apis/") in RESOURCES:
                group_version = path.removeprefix("/api/").removeprefix("/apis/")
                body = {
                    "kind": "APIResourceList",
                    "groupVersion": group_version,
                    "resources": [
                        {
                            "name": resource,
                            "kind": kind,
                            "namespaced": namespaced,
                            "verbs": (
                                ["get", "list", "create", "update", "patch"]
                                if resource in ("persistentvolumeclaims", "secrets")
                                else ["get"]
                            ),
                        }
                        for resource, kind, namespaced in RESOURCES[group_version]
                    ],
                }
            else:
                length = int(self.headers.get("Content-Length", 0))
                data = json.loads(self.rfile.read(length)) if length else {}
                code, body = respond(self.command, self.path, data)
            if code >= HTTPStatus.BAD_REQUEST:
                body = {
                    "kind": "Status",
                    "apiVersion": "v1",
                    "status": "Failure",
                    "reason": code.phrase.replace(" ", ""),
                    "message": f"{code.phrase}: {path}",
                    "code": code,
                    **body,
                }
            payload = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        do_GET = do_POST = do_PUT = do_PATCH = handle_request  # noqa: N815

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


class ModelStorageTest(unittest.TestCase):
    def test_legacy_model_claim_survives_upgrade_and_rollback(self) -> None:
        for configured, live_class in (
            ("", "standard"),
            ("standard", "standard"),
            ("-", ""),
        ):
            release = ModelRelease()
            with (
                self.subTest(configured=configured),
                chart_api(release.respond) as (endpoint, _),
                model_charts() as (legacy, current),
            ):
                original = release_manifest(
                    endpoint,
                    "install",
                    legacy,
                    {"storageClassName": configured},
                )
                self.assertEqual(release.claim["spec"]["storageClassName"], live_class)
                self.assertNotIn(
                    STORAGE_CLASS_SOURCE_ANNOTATION,
                    original["metadata"].get("annotations", {}),
                )
                self.assertEqual(
                    "storageClassName" in original["spec"], bool(configured)
                )

                manifest = release_manifest(endpoint, "upgrade", current, {})
                run_release(endpoint, "rollback", RELEASE, "1")
                self.assertEqual(release.claim["spec"]["storageClassName"], live_class)
                self.assertNotIn(
                    STORAGE_CLASS_SOURCE_ANNOTATION,
                    release.claim["metadata"]["annotations"],
                )
                self.assertEqual(manifest["spec"], original["spec"])
                self.assertEqual(
                    manifest["metadata"]
                    .get("annotations", {})
                    .get(STORAGE_CLASS_SOURCE_ANNOTATION),
                    None if configured else CLUSTER_DEFAULT_SOURCE,
                )

    def test_ambiguous_legacy_history_uses_the_previous_manifest(self) -> None:
        for previous in ("", "standard"):
            release = ModelRelease()
            with (
                self.subTest(previous=previous),
                chart_api(release.respond) as (endpoint, _),
                model_charts() as (legacy, current),
            ):
                release_manifest(endpoint, "install", legacy, {"storageClassName": ""})
                previous_manifest = release_manifest(
                    endpoint, "upgrade", legacy, {"storageClassName": previous}
                )
                with self.assertRaisesRegex(
                    AssertionError, "helm get manifest data -n default"
                ):
                    release_manifest(endpoint, "upgrade", current, {})
                spec = previous_manifest["spec"]
                persistence = (
                    {"storageClassName": spec["storageClassName"]}
                    if "storageClassName" in spec
                    else {
                        "annotations": {
                            STORAGE_CLASS_SOURCE_ANNOTATION: CLUSTER_DEFAULT_SOURCE
                        }
                    }
                )
                upgraded = release_manifest(endpoint, "upgrade", current, persistence)
                run_release(endpoint, "rollback", RELEASE, "2")
                self.assertEqual(upgraded["spec"], spec)
                self.assertEqual(release.claim["spec"]["storageClassName"], "standard")

    def test_fresh_install_storage_class(self) -> None:
        for persistence, expected in (
            ({}, None),
            ({"storageClassName": ""}, None),
            ({"storageClassName": "fast"}, "fast"),
            ({"storageClassName": "-"}, ""),
        ):
            with self.subTest(persistence=persistence):
                claim = claims(render(values={"persistence": persistence}))[CLAIM]
                annotations = claim["metadata"].get("annotations", {})
                if expected is None:
                    self.assertNotIn("storageClassName", claim["spec"])
                    self.assertEqual(
                        annotations.get(STORAGE_CLASS_SOURCE_ANNOTATION),
                        CLUSTER_DEFAULT_SOURCE,
                    )
                else:
                    self.assertEqual(claim["spec"]["storageClassName"], expected)
                    self.assertNotIn(STORAGE_CLASS_SOURCE_ANNOTATION, annotations)

    def test_fresh_install_merges_custom_annotations_with_cluster_default_marker(
        self,
    ) -> None:
        claim = claims(
            render(
                values={
                    "persistence": {
                        "storageClassName": "",
                        "annotations": {"example.com/keep": "yes"},
                    }
                }
            )
        )[CLAIM]
        self.assertNotIn("storageClassName", claim["spec"])
        self.assertEqual(
            claim["metadata"]["annotations"],
            {
                "example.com/keep": "yes",
                STORAGE_CLASS_SOURCE_ANNOTATION: CLUSTER_DEFAULT_SOURCE,
            },
        )

    def test_existing_claim_stays_external(self) -> None:
        documents = render(values={"persistence": {"existingClaim": "external"}})
        self.assertNotIn(CLAIM, claims(documents))
        self.assertEqual(
            volume(pod=router_pod(documents), name="models-volume")[
                "persistentVolumeClaim"
            ],
            {"claimName": "external"},
        )

    def test_disabled_persistence_creates_no_claim(self) -> None:
        self.assertNotIn(
            CLAIM, claims(render(values={"persistence": {"enabled": False}}))
        )

    def test_upgrade_preserves_the_bound_claim_class(self) -> None:
        for storage_class in ("standard", "fast", ""):
            with (
                self.subTest(storage_class=storage_class),
                pvc_api(
                    storage_class=storage_class,
                    namespace="model-storage",
                    name="custom-router-models",
                    annotations={
                        "meta.helm.sh/release-name": RELEASE,
                        "meta.helm.sh/release-namespace": "default",
                    },
                    managed_fields=[
                        {
                            "manager": "helm",
                            "fieldsType": "FieldsV1",
                            "fieldsV1": {"f:spec": {"f:storageClassName": {}}},
                        }
                    ],
                ) as (endpoint, requests),
            ):
                result = upgrade_render(
                    endpoint=endpoint,
                    values={
                        "fullnameOverride": "custom-router",
                        "global": {"namespace": "model-storage"},
                        "persistence": {"storageClassName": ""},
                    },
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                claim = yaml.safe_load(result.stdout)
                self.assertEqual(claim["spec"]["storageClassName"], storage_class)
                self.assertNotIn(
                    STORAGE_CLASS_SOURCE_ANNOTATION,
                    claim["metadata"].get("annotations", {}),
                )
                self.assertIn(
                    "/api/v1/namespaces/model-storage/"
                    "persistentvolumeclaims/custom-router-models",
                    requests,
                )

    def test_untracked_named_claim_does_not_guess_from_the_live_class(self) -> None:
        with pvc_api(storage_class="standard") as (endpoint, _):
            result = upgrade_render(endpoint=endpoint)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("helm get manifest data -n default", result.stderr)

    def test_claim_created_on_upgrade_keeps_storage_class_omitted(self) -> None:
        values = {"persistence": {"annotations": {"example.com/keep": "yes"}}}
        with pvc_api(storage_class=None, status=HTTPStatus.NOT_FOUND) as (
            endpoint,
            create_requests,
        ):
            result = upgrade_render(endpoint=endpoint, values=values)
        self.assertEqual(result.returncode, 0, result.stderr)
        created = yaml.safe_load(result.stdout)

        with pvc_api(
            storage_class="standard",
            annotations=created["metadata"].get("annotations"),
        ) as (endpoint, bound_requests):
            result = upgrade_render(endpoint=endpoint, values=values)
        self.assertEqual(result.returncode, 0, result.stderr)

        for stage, claim, requests in (
            ("creation", created, create_requests),
            ("after binding", yaml.safe_load(result.stdout), bound_requests),
        ):
            with self.subTest(stage=stage):
                self.assertIn(
                    f"/api/v1/namespaces/default/persistentvolumeclaims/{CLAIM}",
                    requests,
                )
                self.assertNotIn("storageClassName", claim["spec"])
                self.assertEqual(
                    claim["metadata"].get("annotations", {}),
                    {
                        "example.com/keep": "yes",
                        STORAGE_CLASS_SOURCE_ANNOTATION: CLUSTER_DEFAULT_SOURCE,
                    },
                )

    @patch.dict(in_dict=os.environ, values={"HELM_NAMESPACE": "test-namespace"})
    def test_existing_unmarked_claim_without_a_class_stays_unspecified(self) -> None:
        with pvc_api(storage_class=None) as (endpoint, requests):
            result = upgrade_render(endpoint=endpoint)
        self.assertEqual(result.returncode, 0, result.stderr)
        claim = yaml.safe_load(result.stdout)
        self.assertNotIn("storageClassName", claim["spec"])
        self.assertNotIn(
            STORAGE_CLASS_SOURCE_ANNOTATION, claim["metadata"].get("annotations", {})
        )
        self.assertIn(
            f"/api/v1/namespaces/default/persistentvolumeclaims/{CLAIM}", requests
        )

    def test_upgrade_explicit_values_do_not_look_up_the_claim(self) -> None:
        for storage_class, expected in (("fast", "fast"), ("-", "")):
            with (
                self.subTest(storage_class=storage_class),
                pvc_api(storage_class="standard", status=HTTPStatus.FORBIDDEN) as (
                    endpoint,
                    requests,
                ),
            ):
                result = upgrade_render(
                    endpoint=endpoint,
                    values={"persistence": {"storageClassName": storage_class}},
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                claim = yaml.safe_load(result.stdout)
                self.assertEqual(claim["spec"]["storageClassName"], expected)
                self.assertNotIn(
                    STORAGE_CLASS_SOURCE_ANNOTATION,
                    claim["metadata"].get("annotations", {}),
                )
                self.assertFalse(
                    any("/persistentvolumeclaims/" in path for path in requests)
                )

    def test_upgrade_lookup_errors_fail_the_render(self) -> None:
        with pvc_api(storage_class="standard", status=HTTPStatus.FORBIDDEN) as (
            endpoint,
            _,
        ):
            result = upgrade_render(
                endpoint=endpoint,
                values={"persistence": {"storageClassName": ""}},
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Forbidden", result.stderr)


if __name__ == "__main__":
    unittest.main()
