"""Helm-gate contracts for the release-unique cluster RBAC names (offline)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CHART = ROOT / "deploy" / "helm" / "semantic-router"
RELEASE = "audit"


def render(namespace: str, values: dict | None = None) -> list[dict]:
    with tempfile.TemporaryDirectory() as workspace:
        values_path = Path(workspace) / "values.yaml"
        values_path.write_text(yaml.safe_dump(values or {}), encoding="utf-8")
        result = subprocess.run(
            [
                "helm",
                "template",
                RELEASE,
                str(CHART),
                "--namespace",
                namespace,
                "-f",
                str(values_path),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    if result.returncode:
        raise AssertionError(result.stderr)
    return [doc for doc in yaml.safe_load_all(result.stdout) if isinstance(doc, dict)]


def cluster_roles(documents: list[dict]) -> dict[str, dict]:
    return {
        doc["metadata"]["name"]: doc
        for doc in documents
        if doc["kind"] == "ClusterRole"
    }


def cluster_role_bindings(documents: list[dict]) -> dict[str, dict]:
    return {
        doc["metadata"]["name"]: doc
        for doc in documents
        if doc["kind"] == "ClusterRoleBinding"
    }


class ClusterRBACTest(unittest.TestCase):
    def test_same_release_name_in_two_namespaces_yields_distinct_objects(self) -> None:
        east = cluster_roles(render("router-east"))
        west = cluster_roles(render("router-west"))
        self.assertEqual(list(east), ["audit-semantic-router-router-east"])
        self.assertEqual(list(west), ["audit-semantic-router-router-west"])
        self.assertEqual(
            list(cluster_role_bindings(render("router-east"))),
            ["audit-semantic-router-router-east"],
        )
        self.assertEqual(
            list(cluster_role_bindings(render("router-west"))),
            ["audit-semantic-router-router-west"],
        )

    def test_the_binding_points_at_the_matching_role_and_service_account(self) -> None:
        for namespace in ("router-east", "router-west"):
            documents = render(namespace)
            [binding] = cluster_role_bindings(documents).values()
            [role] = cluster_roles(documents).values()
            self.assertEqual(
                binding["roleRef"],
                {
                    "apiGroup": "rbac.authorization.k8s.io",
                    "kind": "ClusterRole",
                    "name": role["metadata"]["name"],
                },
            )
            self.assertEqual(
                binding["subjects"],
                [
                    {
                        "kind": "ServiceAccount",
                        "name": "audit-semantic-router",
                        "namespace": namespace,
                    }
                ],
            )

    def test_a_fullname_override_still_carries_the_release_namespace(self) -> None:
        documents = render("router-east", values={"fullnameOverride": "audit"})
        [role] = cluster_roles(documents).values()
        [binding] = cluster_role_bindings(documents).values()
        self.assertEqual(role["metadata"]["name"], "audit-router-east")
        self.assertEqual(binding["metadata"]["name"], "audit-router-east")

    def test_rbac_create_false_renders_no_cluster_objects(self) -> None:
        documents = render("router-east", values={"rbac": {"create": False}})
        self.assertEqual(cluster_roles(documents), {})
        self.assertEqual(cluster_role_bindings(documents), {})


if __name__ == "__main__":
    unittest.main()
