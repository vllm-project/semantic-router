"""Helm render assertions for Router rollouts, rollout strategy, and config upgrades."""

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


def render(values: dict, *args: str, templates: tuple[str, ...]) -> list[dict]:
    selected_templates = []
    for template in templates:
        selected_templates.extend(("--show-only", f"templates/{template}"))
    result = subprocess.run(
        [
            "helm",
            "template",
            RELEASE,
            str(CHART),
            "--namespace",
            "default",
            *selected_templates,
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
    return list(yaml.safe_load_all(result.stdout))


def render_spec(values: dict, *args: str, template: str = "deployment.yaml") -> dict:
    return render(values, "--is-upgrade", *args, templates=(template,))[0]["spec"]


@contextmanager
def lookup_kubeconfig(
    directory: Path,
    access_mode: str | list[str] | None = None,
    *,
    claim_name: str = EXTERNAL_CLAIM,
    claim_annotations: dict | None = None,
    claim_namespace: str = "default",
    config_map: dict | None = None,
) -> Iterator[Path]:
    """Expose discovery and the live objects read by Helm during an upgrade."""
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
    claim_path = (
        f"/api/v1/namespaces/{claim_namespace}/persistentvolumeclaims/{claim_name}"
    )
    config_path = f"/api/v1/namespaces/default/configmaps/{deployment_name}-config"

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
            elif path == config_path and config_map is not None:
                status, body = HTTPStatus.OK, config_map
            elif path == claim_path and access_mode:
                status, body = HTTPStatus.OK, {
                    "apiVersion": "v1",
                    "kind": "PersistentVolumeClaim",
                    "metadata": {
                        "name": claim_name,
                        "namespace": claim_namespace,
                        "annotations": claim_annotations or {},
                    },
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
            lookup_kubeconfig(Path(directory)) as config,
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
                    lookup_kubeconfig(Path(directory), mode) as config,
                ):
                    args = ("--dry-run=server", "--kubeconfig", str(config))
                    self.assertEqual(
                        render_spec(values, *args).get("strategy"), expected
                    )
            with (
                lookup_kubeconfig(Path(directory)) as config,
                self.assertRaisesRegex(AssertionError, FORBIDDEN),
            ):
                render_spec(values, "--dry-run=server", "--kubeconfig", str(config))


PRIMARY_DEPLOYMENT = {
    "provider": "model_runtime",
    "artifact": "vllm-sr/Decision-2.0-Kai-0.6B",
    "device": "auto",
}
CANARY_DEPLOYMENT = {
    "provider": "model_runtime",
    "artifact": "vllm-sr/vela3-fast",
    "device": "cpu",
}
LIVE_PRIMARY_DEPLOYMENT = {
    "provider": "model_runtime",
    "artifact": "vllm-sr/live-primary",
    "device": "cpu",
}


def canonical_config(deployments: dict, decision_model: str = "primary") -> dict:
    return {
        "version": "v0.5",
        "listeners": [{"name": "http-8899", "address": "0.0.0.0", "port": 8899}],
        "providers": {
            "defaults": {"model": "live-edited-model"},
            "models": [],
        },
        "recipes": [{"name": "default"}],
        "global": {
            "model_catalog": {
                "deployments": deployments,
                "system": {"decision_model": {"deployment": decision_model}},
            }
        },
    }


def live_config_map(config: dict, decision_model: str = "primary") -> dict:
    return {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {
            "name": f"{RELEASE}-semantic-router-config",
            "namespace": "default",
            "annotations": {
                "semantic-router.vllm.ai/chart-config-revision": "r1",
                "semantic-router.vllm.ai/decision-model": decision_model,
            },
        },
        "data": {
            "config.yaml": yaml.safe_dump(config),
            "tools_db.json": "[]\n",
        },
    }


class DecisionModelUpgradeTest(unittest.TestCase):
    def upgrade_config_map(self, values: dict, live_config: dict) -> dict:
        with (
            TemporaryDirectory() as directory,
            lookup_kubeconfig(
                Path(directory), config_map=live_config_map(live_config)
            ) as kubeconfig,
        ):
            docs = render(
                values,
                "--is-upgrade",
                "--dry-run=server",
                "--kubeconfig",
                str(kubeconfig),
                templates=("configmap.yaml",),
            )
        return next(doc for doc in docs if doc["kind"] == "ConfigMap")

    def test_changed_reference_carries_over_the_values_deployment(self) -> None:
        live = canonical_config({"primary": LIVE_PRIMARY_DEPLOYMENT})
        values = {
            "configMap": {"applyValuesRevision": "r1"},
            "decisionModel": {"deployment": "canary"},
            "config": {
                "global": {
                    "model_catalog": {
                        "deployments": {
                            "primary": PRIMARY_DEPLOYMENT,
                            "canary": CANARY_DEPLOYMENT,
                        }
                    }
                }
            },
        }
        config_map = self.upgrade_config_map(values, live)
        rendered = yaml.safe_load(config_map["data"]["config.yaml"])
        catalog = rendered["global"]["model_catalog"]
        self.assertEqual(catalog["system"]["decision_model"], {"deployment": "canary"})
        self.assertEqual(
            catalog["deployments"],
            {
                "primary": LIVE_PRIMARY_DEPLOYMENT,
                "canary": CANARY_DEPLOYMENT,
            },
        )
        self.assertEqual(
            rendered["providers"]["defaults"]["model"], "live-edited-model"
        )
        annotations = config_map["metadata"]["annotations"]
        self.assertEqual(
            annotations["semantic-router.vllm.ai/decision-model"], "canary"
        )
        self.assertEqual(
            annotations["semantic-router.vllm.ai/chart-config-revision"], "r1"
        )

    def test_changed_reference_carries_over_a_config_override_deployment(self) -> None:
        live = canonical_config({"primary": LIVE_PRIMARY_DEPLOYMENT})
        values = {
            "configMap": {"applyValuesRevision": "r1"},
            "decisionModel": {"deployment": "canary"},
            "configOverride": canonical_config(
                {"primary": PRIMARY_DEPLOYMENT, "canary": CANARY_DEPLOYMENT}
            ),
        }
        config_map = self.upgrade_config_map(values, live)
        rendered = yaml.safe_load(config_map["data"]["config.yaml"])
        catalog = rendered["global"]["model_catalog"]
        self.assertEqual(catalog["system"]["decision_model"], {"deployment": "canary"})
        self.assertEqual(
            catalog["deployments"],
            {
                "primary": LIVE_PRIMARY_DEPLOYMENT,
                "canary": CANARY_DEPLOYMENT,
            },
        )
        self.assertEqual(
            rendered["providers"]["defaults"]["model"], "live-edited-model"
        )

    def test_unchanged_reference_preserves_the_live_config(self) -> None:
        live = canonical_config({"primary": LIVE_PRIMARY_DEPLOYMENT})
        values = {
            "configMap": {"applyValuesRevision": "r1"},
            "decisionModel": {"deployment": "primary"},
            "config": {
                "global": {
                    "model_catalog": {
                        "deployments": {
                            "primary": PRIMARY_DEPLOYMENT,
                            "canary": CANARY_DEPLOYMENT,
                        }
                    }
                }
            },
        }
        config_map = self.upgrade_config_map(values, live)
        self.assertEqual(config_map["data"]["config.yaml"], yaml.safe_dump(live))
        rendered = yaml.safe_load(config_map["data"]["config.yaml"])
        self.assertEqual(
            rendered["global"]["model_catalog"]["deployments"],
            {"primary": LIVE_PRIMARY_DEPLOYMENT},
        )

    def test_missing_target_deployment_fails_the_render(self) -> None:
        live = canonical_config({"primary": LIVE_PRIMARY_DEPLOYMENT})
        for revision in ("r1", "r2"):
            with self.subTest(revision=revision):
                values = {
                    "configMap": {"applyValuesRevision": revision},
                    "decisionModel": {"deployment": "canary"},
                    "config": {
                        "global": {
                            "model_catalog": {
                                "deployments": {"primary": PRIMARY_DEPLOYMENT},
                            }
                        }
                    },
                }
                with self.assertRaises(AssertionError) as failure:
                    self.upgrade_config_map(values, live)
                message = str(failure.exception)
                self.assertIn("decisionModel.deployment", message)
                self.assertIn("canary", message)
                self.assertIn("config.global.model_catalog.deployments", message)

    def test_revision_change_replaces_the_live_config_with_the_declared_catalog(
        self,
    ) -> None:
        live = canonical_config({"primary": LIVE_PRIMARY_DEPLOYMENT})
        values = {
            "configMap": {"applyValuesRevision": "r2"},
            "decisionModel": {"deployment": "canary"},
            "config": {
                "global": {
                    "model_catalog": {
                        "deployments": {
                            "primary": PRIMARY_DEPLOYMENT,
                            "canary": CANARY_DEPLOYMENT,
                        }
                    }
                }
            },
        }
        config_map = self.upgrade_config_map(values, live)
        rendered = yaml.safe_load(config_map["data"]["config.yaml"])
        catalog = rendered["global"]["model_catalog"]
        self.assertEqual(catalog["system"]["decision_model"], {"deployment": "canary"})
        self.assertEqual(
            catalog["deployments"],
            {
                "primary": PRIMARY_DEPLOYMENT,
                "canary": CANARY_DEPLOYMENT,
            },
        )

    def test_reference_resolves_from_the_live_catalog_when_values_omit_it(
        self,
    ) -> None:
        live = canonical_config(
            {"primary": LIVE_PRIMARY_DEPLOYMENT, "canary": CANARY_DEPLOYMENT}
        )
        values = {
            "configMap": {"applyValuesRevision": "r1"},
            "decisionModel": {"deployment": "canary"},
            "config": {
                "global": {
                    "model_catalog": {
                        "deployments": {"primary": PRIMARY_DEPLOYMENT},
                    }
                }
            },
        }
        config_map = self.upgrade_config_map(values, live)
        rendered = yaml.safe_load(config_map["data"]["config.yaml"])
        catalog = rendered["global"]["model_catalog"]
        self.assertEqual(catalog["system"]["decision_model"], {"deployment": "canary"})
        self.assertEqual(
            catalog["deployments"],
            {
                "primary": LIVE_PRIMARY_DEPLOYMENT,
                "canary": CANARY_DEPLOYMENT,
            },
        )


class ConfigMapRolloutTest(unittest.TestCase):
    def test_dashboard_management_noop_preserves_config_and_pod_template(self) -> None:
        values = {"dashboard": {"enabled": True}, "persistence": {"enabled": False}}
        templates = ("configmap.yaml", "deployment.yaml")
        installed = {doc["kind"]: doc for doc in render(values, templates=templates)}
        config_map = installed["ConfigMap"]

        with (
            TemporaryDirectory() as directory,
            lookup_kubeconfig(Path(directory), config_map=config_map) as kubeconfig,
        ):
            upgraded = {
                doc["kind"]: doc
                for doc in render(
                    values,
                    "--is-upgrade",
                    "--dry-run=server",
                    "--kubeconfig",
                    str(kubeconfig),
                    templates=templates,
                )
            }

        self.assertEqual(upgraded["ConfigMap"]["data"], config_map["data"])
        self.assertEqual(
            upgraded["Deployment"]["spec"]["template"],
            installed["Deployment"]["spec"]["template"],
        )

    def test_router_rolls_out_only_when_configmap_data_changes(self) -> None:
        values = {"dashboard": {"enabled": False}, "persistence": {"enabled": False}}
        templates = ("configmap.yaml", "deployment.yaml")
        installed = {doc["kind"]: doc for doc in render(values, templates=templates)}
        config_map = installed["ConfigMap"]
        installed_template = installed["Deployment"]["spec"]["template"]
        installed_annotations = installed_template["metadata"]["annotations"]

        with (
            TemporaryDirectory() as directory,
            lookup_kubeconfig(Path(directory), config_map=config_map) as kubeconfig,
        ):
            upgrade_args = (
                "--is-upgrade",
                "--dry-run=server",
                "--kubeconfig",
                str(kubeconfig),
            )
            unchanged = {
                doc["kind"]: doc
                for doc in render(values, *upgrade_args, templates=templates)
            }
            self.assertEqual(unchanged["ConfigMap"]["data"], config_map["data"])
            self.assertEqual(
                unchanged["Deployment"]["spec"]["template"], installed_template
            )

            # Reapply the same data under a new chart-config revision.
            metadata_only = {
                doc["kind"]: doc
                for doc in render(
                    {**values, "configMap": {"applyValuesRevision": "same-data"}},
                    *upgrade_args,
                    templates=templates,
                )
            }
            updated_config_map = metadata_only["ConfigMap"]
            annotations = updated_config_map["metadata"]["annotations"]
            self.assertEqual(
                annotations["semantic-router.vllm.ai/chart-config-revision"],
                "same-data",
            )
            self.assertEqual(updated_config_map["data"], config_map["data"])
            self.assertEqual(
                metadata_only["Deployment"]["spec"]["template"], installed_template
            )

            # Update the chart-managed tools database while keeping the live router config.
            changed_tools = render(
                {**values, "toolsDb": []}, *upgrade_args, templates=templates
            )
            config = yaml.safe_load(config_map["data"]["config.yaml"])
            skip_processing = config["global"]["router"]["skip_processing"]
            skip_processing["enabled"] = not skip_processing["enabled"]
            config_map["data"]["config.yaml"] = yaml.safe_dump(config)
            changed_router_config = render(values, *upgrade_args, templates=templates)

        for docs, changed_key, unchanged_key in (
            (changed_tools, "tools_db.json", "config.yaml"),
            (changed_router_config, "config.yaml", "tools_db.json"),
        ):
            with self.subTest(changed_key=changed_key):
                upgraded = {doc["kind"]: doc for doc in docs}
                data = upgraded["ConfigMap"]["data"]
                unchanged_data = unchanged["ConfigMap"]["data"]
                self.assertNotEqual(data[changed_key], unchanged_data[changed_key])
                self.assertEqual(data[unchanged_key], unchanged_data[unchanged_key])
                pod_template = upgraded["Deployment"]["spec"]["template"]
                self.assertNotEqual(
                    pod_template["metadata"]["annotations"]["checksum/config"],
                    installed_annotations["checksum/config"],
                )


class DataClaimRolloutTest(unittest.TestCase):
    DATA_CLAIM = f"{RELEASE}-semantic-router-data"

    @staticmethod
    def data_values(access_mode: str, **model: object) -> dict:
        return {
            "replicaCount": 1,
            "persistence": model or {"enabled": False},
            "data": {"persistence": {"enabled": True, "accessMode": access_mode}},
        }

    def mounted_data_claim(self, spec: dict) -> str | None:
        volume = next(
            volume
            for volume in spec["template"]["spec"]["volumes"]
            if volume["name"] == "router-data"
        )
        return (volume.get("persistentVolumeClaim") or {}).get("claimName")

    def test_exclusive_data_claim_recreates_the_pod(self) -> None:
        # The old Pod keeps the claim, so a rolling update's new Pod can never mount
        # it, whether the model claim is off or shared.
        for model in ({}, {"enabled": True, "accessMode": "ReadWriteMany"}):
            with self.subTest(model=model):
                values = self.data_values(EXCLUSIVE, **model)
                claim = render_spec(values, template="data-pvc.yaml")
                self.assertEqual(claim["accessModes"], [EXCLUSIVE])
                spec = render_spec(values)
                self.assertEqual(self.mounted_data_claim(spec), self.DATA_CLAIM)
                self.assertEqual(spec.get("strategy"), RECREATE)

    def test_existing_exclusive_data_claim_recreates_the_pod(self) -> None:
        values = self.data_values(EXCLUSIVE)
        values["data"]["persistence"]["existingClaim"] = EXTERNAL_CLAIM
        spec = render_spec(values)
        self.assertEqual(self.mounted_data_claim(spec), EXTERNAL_CLAIM)
        self.assertEqual(spec.get("strategy"), RECREATE)

    def test_other_data_storage_keeps_default_rollout(self) -> None:
        custom_mount = {
            "extraVolumes": [{"name": "other-data", "emptyDir": {}}],
            "extraVolumeMounts": [{"name": "other-data", "mountPath": "/var/lib/vsr"}],
        }
        for values in (
            self.data_values("ReadWriteMany"),
            self.data_values("ReadWriteMany", enabled=True, accessMode="ReadWriteMany"),
            # an extra mount replaces the chart's data volume and its claim
            {**self.data_values(EXCLUSIVE), **custom_mount},
        ):
            with self.subTest(values=values):
                self.assertNotIn("strategy", render_spec(values))

    def test_strategy_value_wins_over_the_data_claim(self) -> None:
        rolling = {
            "type": "RollingUpdate",
            "rollingUpdate": {"maxSurge": 0, "maxUnavailable": 1},
        }
        values = {**self.data_values(EXCLUSIVE), "strategy": rolling}
        self.assertEqual(render_spec(values).get("strategy"), rolling)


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
                "extraVolumeMounts": [{"name": "preloaded", "mountPath": mount_path}],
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
        owned = {
            "meta.helm.sh/release-name": RELEASE,
            "meta.helm.sh/release-namespace": "default",
        }
        cases = {
            "this release": (MANAGED_CLAIM, owned, [MANAGED_CLAIM]),
            "no claim": (EXTERNAL_CLAIM, None, []),
            "managed outside Helm": (MANAGED_CLAIM, None, []),
            "another release": (
                MANAGED_CLAIM,
                {**owned, "meta.helm.sh/release-name": "other"},
                [],
            ),
            "same release name, other namespace": (
                MANAGED_CLAIM,
                {**owned, "meta.helm.sh/release-namespace": "other"},
                [],
            ),
        }
        with TemporaryDirectory() as directory:
            for case, (claim_name, owner, expected) in cases.items():
                with (
                    self.subTest(case),
                    lookup_kubeconfig(
                        Path(directory),
                        "ReadWriteOnce",
                        claim_name=claim_name,
                        claim_annotations=owner,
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

    def test_upgrade_with_global_namespace_checks_the_release_namespace(self) -> None:
        # Helm records the release namespace on the claim, even when
        # global.namespace places the chart's objects somewhere else.
        values = {**CUSTOM_MODELS_MOUNT, "global": {"namespace": "team-east"}}
        cases = {
            "this release": ("default", [MANAGED_CLAIM]),
            "same-named release in team-east": ("team-east", []),
        }
        with TemporaryDirectory() as directory:
            for case, (release_namespace, expected) in cases.items():
                owner = {
                    "meta.helm.sh/release-name": RELEASE,
                    "meta.helm.sh/release-namespace": release_namespace,
                }
                with (
                    self.subTest(case),
                    lookup_kubeconfig(
                        Path(directory),
                        "ReadWriteOnce",
                        claim_name=MANAGED_CLAIM,
                        claim_annotations=owner,
                        claim_namespace="team-east",
                    ) as config,
                ):
                    args = (
                        "--is-upgrade",
                        "--dry-run=server",
                        "--kubeconfig",
                        str(config),
                    )
                    self.assertEqual(rendered_claims(values, *args), expected)


class RouterClaimHandoffTest(unittest.TestCase):
    OWNER = {
        "meta.helm.sh/release-name": RELEASE,
        "meta.helm.sh/release-namespace": "default",
    }

    def test_rejects_the_releases_own_claim_even_after_a_rename(self) -> None:
        for setting, claim in (
            ("persistence", MANAGED_CLAIM),
            ("data.persistence", f"{RELEASE}-semantic-router-data"),
        ):
            storage = {"enabled": True, "existingClaim": claim}
            values = {"persistence": storage}
            if setting == "data.persistence":
                values = {"data": values}
            with (
                TemporaryDirectory() as directory,
                lookup_kubeconfig(
                    Path(directory),
                    "ReadWriteOnce",
                    claim_name=claim,
                    claim_annotations=self.OWNER,
                ) as config,
            ):
                args = ("--dry-run=server", "--kubeconfig", str(config))
                for overrides in ({}, {"fullnameOverride": "renamed"}):
                    with self.subTest(setting=setting, overrides=overrides):
                        with self.assertRaisesRegex(
                            AssertionError,
                            f'{setting}.existingClaim points to PVC "{claim}", which this Helm release manages',
                        ):
                            render_spec({**values, **overrides}, *args)

                if setting == "data.persistence":
                    # An extra mount replaces the entire chart data volume.
                    custom = {
                        **values,
                        "extraVolumes": [{"name": "custom-data", "emptyDir": {}}],
                        "extraVolumeMounts": [
                            {"name": "custom-data", "mountPath": "/var/lib/vsr"}
                        ],
                    }
                    volumes = render_spec(custom, *args)["template"]["spec"]["volumes"]
                    self.assertNotIn("router-data", [v["name"] for v in volumes])

    def test_compares_both_owner_annotations_in_the_workload_namespace(self) -> None:
        values = {
            "global": {"namespace": "team-east"},
            "persistence": {"existingClaim": MANAGED_CLAIM},
        }
        for owner in (
            self.OWNER,
            {},
            {**self.OWNER, "meta.helm.sh/release-name": "other"},
            {**self.OWNER, "meta.helm.sh/release-namespace": "team-east"},
        ):
            with (
                self.subTest(owner=owner),
                TemporaryDirectory() as directory,
                lookup_kubeconfig(
                    Path(directory),
                    "ReadWriteOnce",
                    claim_name=MANAGED_CLAIM,
                    claim_annotations=owner,
                    claim_namespace="team-east",
                ) as config,
            ):
                args = ("--dry-run=server", "--kubeconfig", str(config))
                if owner == self.OWNER:
                    with self.assertRaisesRegex(
                        AssertionError, "this Helm release manages"
                    ):
                        render_spec(values, *args)
                else:
                    volumes = render_spec(values, *args)["template"]["spec"]["volumes"]
                    models = next(v for v in volumes if v["name"] == "models-volume")
                    self.assertEqual(
                        models["persistentVolumeClaim"]["claimName"], MANAGED_CLAIM
                    )
