"""Helm regression tests for preserved Router config and credential bindings."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import yaml
from cli.commands.runtime_support import sensitive_env_names
from cli.k8s_backend import K8sBackend
from cli.k8s_env_secret import EnvSecretPlan, build_env_secret_plan

REPO_ROOT = Path(__file__).resolve().parents[4]
CHART_DIR = REPO_ROOT / "deploy/helm/semantic-router"
RELEASE = "test-release"
NAMESPACE = "upgrade-fixture"
CONFIGMAP_NAME = f"{RELEASE}-semantic-router-config"


@pytest.fixture
def fake_kubernetes_api():
    configmap = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {
            "name": CONFIGMAP_NAME,
            "namespace": NAMESPACE,
            "annotations": {
                "semantic-router.vllm.ai/chart-config-revision": "revision-1",
                "semantic-router.vllm.ai/decision-model": "",
            },
        },
        "data": {"config.yaml": ""},
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path

            if path.endswith(f"/{CONFIGMAP_NAME}"):
                response = configmap
            elif path in ("/api", "/api/v1", "/version"):
                response = {"versions": ["v1"], "gitVersion": "v1.30.0"}
            elif path == "/apis":
                response = {
                    "kind": "APIGroupList",
                    "apiVersion": "v1",
                    "groups": [
                        {
                            "name": "apps",
                            "versions": [
                                {"groupVersion": "apps/v1", "version": "v1"}
                            ],
                            "preferredVersion": {
                                "groupVersion": "apps/v1",
                                "version": "v1",
                            },
                        }
                    ],
                }
            elif path == "/apis/apps/v1":
                response = {
                    "kind": "APIResourceList",
                    "apiVersion": "v1",
                    "groupVersion": "apps/v1",
                    "resources": [
                        {
                            "name": "deployments",
                            "singularName": "deployment",
                            "namespaced": True,
                            "kind": "Deployment",
                            "verbs": ["get", "list"],
                        }
                    ],
                }
            else:
                self.send_error(404)
                return

            body = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        yield server.server_address[1], configmap
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.fixture
def dependency_free_chart(tmp_path):
    chart_copy = tmp_path / "semantic-router"

    shutil.copytree(
        CHART_DIR,
        chart_copy,
        ignore=shutil.ignore_patterns("charts"),
    )

    chart_metadata_path = chart_copy / "Chart.yaml"
    chart_metadata = yaml.safe_load(chart_metadata_path.read_text(encoding="utf-8"))

    chart_metadata.pop("dependencies", None)

    chart_metadata_path.write_text(
        yaml.safe_dump(chart_metadata, sort_keys=False),
        encoding="utf-8",
    )

    (chart_copy / "Chart.lock").unlink(missing_ok=True)

    return chart_copy


@pytest.mark.parametrize(
    ("release_name", "values", "expected_name"),
    [
        pytest.param(
            "semantic-router",
            {},
            "semantic-router-config",
            id="default-release-name",
        ),
        pytest.param(
            "test-release",
            {},
            "test-release-semantic-router-config",
            id="custom-release-name",
        ),
        pytest.param(
            "test-release",
            {"nameOverride": "router"},
            "test-release-router-config",
            id="name-override",
        ),
        pytest.param(
            "test-release",
            {"fullnameOverride": "custom-router"},
            "custom-router-config",
            id="fullname-override",
        ),
    ],
)
def test_backend_resolves_configmap_name_from_chart(
    dependency_free_chart,
    release_name,
    values,
    expected_name,
):
    if shutil.which("helm") is None:
        pytest.skip("Helm is required for this regression test")

    backend = K8sBackend(
        namespace=NAMESPACE,
        release_name=release_name,
        chart_dir=str(dependency_free_chart),
    )

    assert backend._resolve_config_map_name(values) == expected_name


def test_backend_resolves_configmap_name_from_chart_default_values(
    dependency_free_chart,
):
    chart_values_path = dependency_free_chart / "values.yaml"
    chart_values = yaml.safe_load(chart_values_path.read_text(encoding="utf-8"))

    assert isinstance(chart_values, dict)
    chart_values["fullnameOverride"] = "custom-router"

    chart_values_path.write_text(
        yaml.safe_dump(chart_values, sort_keys=False),
        encoding="utf-8",
    )

    backend = K8sBackend(
        namespace=NAMESPACE,
        release_name=RELEASE,
        chart_dir=str(dependency_free_chart),
    )

    # The override comes from the chart's defaults, not CLI values.
    assert backend._resolve_config_map_name({}) == "custom-router-config"


def test_backend_resolves_configmap_name_from_chart_default_name_override(
    dependency_free_chart,
):
    chart_values_path = dependency_free_chart / "values.yaml"
    chart_values = yaml.safe_load(chart_values_path.read_text(encoding="utf-8"))

    assert isinstance(chart_values, dict)
    chart_values["nameOverride"] = "router"

    chart_values_path.write_text(
        yaml.safe_dump(chart_values, sort_keys=False),
        encoding="utf-8",
    )

    backend = K8sBackend(
        namespace=NAMESPACE,
        release_name="test-release",
        chart_dir=str(dependency_free_chart),
    )

    assert backend._resolve_config_map_name({}) == "test-release-router-config"


def test_backend_values_override_chart_default_fullname_override(
    dependency_free_chart,
):
    chart_values_path = dependency_free_chart / "values.yaml"
    chart_values = yaml.safe_load(chart_values_path.read_text(encoding="utf-8"))

    assert isinstance(chart_values, dict)
    chart_values["fullnameOverride"] = "chart-default"

    chart_values_path.write_text(
        yaml.safe_dump(chart_values, sort_keys=False),
        encoding="utf-8",
    )

    backend = K8sBackend(
        namespace=NAMESPACE,
        release_name=RELEASE,
        chart_dir=str(dependency_free_chart),
    )

    assert (
        backend._resolve_config_map_name({"fullnameOverride": "cli-override"})
        == "cli-override-config"
    )


def test_preflight_uses_chart_default_config_revision(
    dependency_free_chart,
    monkeypatch,
):
    if shutil.which("helm") is None:
        pytest.skip("Helm is required for this regression test")

    # The revision is supplied by chart defaults, not by CLI values.
    chart_values_path = dependency_free_chart / "values.yaml"
    chart_values = yaml.safe_load(chart_values_path.read_text(encoding="utf-8"))
    chart_values["configMap"]["applyValuesRevision"] = "revision-1"
    chart_values_path.write_text(
        yaml.safe_dump(chart_values, sort_keys=False),
        encoding="utf-8",
    )

    live_config_map = {
        "metadata": {
            "name": CONFIGMAP_NAME,
            "namespace": NAMESPACE,
            "annotations": {
                "semantic-router.vllm.ai/chart-config-revision": "revision-1",
            },
        },
        "data": {
            "config.yaml": (
                "providers:\n"
                "  models:\n"
                "    - name: test-model\n"
                "      auth:\n"
                "        api_key_env: OLD_PROVIDER_KEY\n"
            ),
        },
    }

    backend = K8sBackend(
        namespace=NAMESPACE,
        release_name=RELEASE,
        chart_dir=str(dependency_free_chart),
    )

    def fake_run(cmd, **kwargs):
        if cmd[0] == "helm":
            return subprocess.run(cmd, text=True, check=True, **kwargs)

        resource = cmd[2]

        if resource == "configmap":
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps(live_config_map), stderr=""
            )

        if resource == "secret":
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps({"data": {"OLD_PROVIDER_KEY": "dummy"}}),
                stderr="",
            )

        raise AssertionError(f"Unexpected kubectl command: {cmd}")

    monkeypatch.setattr(backend, "_run", fake_run)
    monkeypatch.setattr(
        backend,
        "_current_release_env_secret_refs",
        lambda: {"vllm-sr-env-old"},
    )
    monkeypatch.setattr(
        backend,
        "_list_managed_env_secrets",
        lambda: {"vllm-sr-env-old"},
    )

    replacement_plan = EnvSecretPlan(
        owner=RELEASE,
        name="vllm-sr-env-new",
        manifest="",
        key_count=1,
        keys=frozenset({"NEW_PROVIDER_KEY"}),
    )

    # Without the Helm-resolved default revision, this check would return
    # early and fail to detect the missing OLD_PROVIDER_KEY binding.
    with pytest.raises(RuntimeError, match="OLD_PROVIDER_KEY"):
        backend._validate_preserved_config_credentials(
            values={},
            replacement_secret_plan=replacement_plan,
        )


@pytest.mark.parametrize(
    ("extra_env_entry", "replacement_keys", "expect_missing"),
    [
        pytest.param(
            {"name": "OLD_PROVIDER_KEY", "value": "chart-default"},
            {"NEW_PROVIDER_KEY"},
            False,
            id="non-empty-value",
        ),
        pytest.param(
            {"name": "OLD_PROVIDER_KEY", "value": ""},
            {"NEW_PROVIDER_KEY"},
            True,
            id="empty-value",
        ),
        pytest.param(
            {
                "name": "OLD_PROVIDER_KEY",
                "valueFrom": {
                    "secretKeyRef": {
                        "name": "external-provider-secret",
                        "key": "OLD_PROVIDER_KEY",
                    }
                },
            },
            {"NEW_PROVIDER_KEY"},
            False,
            id="value-from",
        ),
        pytest.param(
            {"name": "OLD_PROVIDER_KEY", "value": ""},
            {"OLD_PROVIDER_KEY"},
            True,
            id="empty-value-masks-replacement-secret",
        ),
    ],
)
def test_preflight_recognizes_chart_default_extra_env(
    dependency_free_chart,
    monkeypatch,
    extra_env_entry,
    replacement_keys,
    expect_missing,
):
    if shutil.which("helm") is None:
        pytest.skip("Helm is required for this regression test")

    # The revision and extraEnv are supplied by chart defaults,
    # not by the CLI values passed to preflight.
    chart_values_path = dependency_free_chart / "values.yaml"
    chart_values = yaml.safe_load(chart_values_path.read_text(encoding="utf-8"))
    chart_values["configMap"]["applyValuesRevision"] = "revision-1"
    chart_values["extraEnv"] = [extra_env_entry]
    chart_values_path.write_text(
        yaml.safe_dump(chart_values, sort_keys=False),
        encoding="utf-8",
    )

    live_config_map = {
        "metadata": {
            "name": CONFIGMAP_NAME,
            "namespace": NAMESPACE,
            "annotations": {
                "semantic-router.vllm.ai/chart-config-revision": "revision-1",
            },
        },
        "data": {
            "config.yaml": (
                "providers:\n"
                "  models:\n"
                "    - name: test-model\n"
                "      auth:\n"
                "        api_key_env: OLD_PROVIDER_KEY\n"
            ),
        },
    }

    backend = K8sBackend(
        namespace=NAMESPACE,
        release_name=RELEASE,
        chart_dir=str(dependency_free_chart),
    )

    def fake_run(cmd, **kwargs):
        if cmd[0] == "helm":
            return subprocess.run(cmd, text=True, check=True, **kwargs)

        resource = cmd[2]

        if resource == "configmap":
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps(live_config_map), stderr=""
            )

        if resource == "secret":
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps({"data": {"OLD_PROVIDER_KEY": "dummy"}}),
                stderr="",
            )

        raise AssertionError(f"Unexpected kubectl command: {cmd}")

    monkeypatch.setattr(backend, "_run", fake_run)
    monkeypatch.setattr(
        backend,
        "_current_release_env_secret_refs",
        lambda: {"vllm-sr-env-old"},
    )
    monkeypatch.setattr(
        backend,
        "_list_managed_env_secrets",
        lambda: {"vllm-sr-env-old"},
    )

    replacement_plan = EnvSecretPlan(
        owner=RELEASE,
        name="vllm-sr-env-new",
        manifest="",
        key_count=len(replacement_keys),
        keys=frozenset(replacement_keys),
    )

    if expect_missing:
        with pytest.raises(RuntimeError, match="OLD_PROVIDER_KEY"):
            backend._validate_preserved_config_credentials(
                values={},
                replacement_secret_plan=replacement_plan,
            )
    else:
        backend._validate_preserved_config_credentials(
            values={},
            replacement_secret_plan=replacement_plan,
        )


def test_upgrade_preserves_live_http_listener_when_candidate_adds_tls(
    tmp_path,
    fake_kubernetes_api,
    dependency_free_chart,
):
    helm = shutil.which("helm")
    if helm is None:
        pytest.skip("Helm is required for this regression test")

    port, configmap = fake_kubernetes_api

    # The currently deployed ConfigMap contains an HTTP listener.
    live_config = {
        "version": "v0.5",
        "listeners": [
            {
                "name": "http-8899",
                "address": "0.0.0.0",
                "port": 8899,
            }
        ],
    }

    configmap["data"]["config.yaml"] = yaml.safe_dump(
        live_config,
        sort_keys=False,
    )

    # The candidate upgrade configuration introduces a TLS listener.
    candidate_config = {
        "version": "v0.5",
        "listeners": [
            {
                "name": "https-9443",
                "address": "0.0.0.0",
                "port": 9443,
                "tls": {
                    "cert_file": "certs/tls.crt",
                    "key_file": "certs/tls.key",
                },
            }
        ],
    }

    values = {
        "configMap": {
            "applyValuesRevision": "revision-1",
        },
        "configOverride": candidate_config,
        "gateway": {
            "mode": "standalone",
        },
    }

    # The offline preflight must resolve the name without rendering
    # the full chart or triggering candidate TLS validation.
    backend = K8sBackend(
        namespace=NAMESPACE,
        release_name=RELEASE,
        chart_dir=str(dependency_free_chart),
    )

    assert backend._resolve_config_map_name(values) == CONFIGMAP_NAME

    values_file = tmp_path / "upgrade-values.yaml"
    values_file.write_text(
        yaml.safe_dump(values, sort_keys=False),
        encoding="utf-8",
    )

    # Simulate a real Helm server-side upgrade with the existing
    # ConfigMap available through the fake Kubernetes API.
    result = subprocess.run(
        [
            helm,
            "template",
            RELEASE,
            str(dependency_free_chart),
            "--namespace",
            NAMESPACE,
            "--is-upgrade",
            "--dry-run=server",
            "--kube-apiserver",
            f"http://127.0.0.1:{port}",
            "--kube-insecure-skip-tls-verify",
            "-f",
            str(values_file),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr

    resources = [
        resource
        for resource in yaml.safe_load_all(result.stdout)
        if isinstance(resource, dict)
    ]

    rendered_configmap = next(
        resource
        for resource in resources
        if resource.get("kind") == "ConfigMap"
        and resource.get("metadata", {}).get("name") == CONFIGMAP_NAME
    )

    preserved_config = yaml.safe_load(rendered_configmap["data"]["config.yaml"])

    # Helm must preserve the live HTTP configuration, not apply the
    # candidate TLS configuration.
    assert preserved_config["listeners"] == live_config["listeners"]

    rendered_deployment = next(
        resource for resource in resources if resource.get("kind") == "Deployment"
    )

    router_container = rendered_deployment["spec"]["template"]["spec"]["containers"][0]

    rendered_ports = {
        (item["containerPort"], item["name"]) for item in router_container["ports"]
    }

    assert (8899, "http-8899") in rendered_ports
    assert (9443, "https-9443") not in rendered_ports


@pytest.mark.parametrize(
    ("existing_env_name", "new_env_name", "old_value", "new_value"),
    [
        pytest.param(
            "OLD_TEST_KEY",
            "NEW_TEST_KEY",
            "dummy-old-value",
            "dummy-new-value",
            id="credential-variable-rename",
        ),
        pytest.param(
            "PROVIDER_KEY",
            "PROVIDER_KEY",
            "dummy-old-value",
            "dummy-new-value",
            id="same-name-value-rotation",
        ),
    ],
)
def test_upgrade_preserves_live_config_and_binds_new_secret(
    tmp_path,
    fake_kubernetes_api,
    dependency_free_chart,
    existing_env_name,
    new_env_name,
    old_value,
    new_value,
):
    helm = shutil.which("helm")
    if helm is None:
        pytest.skip("Helm is required for this regression test")

    port, configmap = fake_kubernetes_api

    old_config = (
        "version: v0.5\n"
        "providers:\n"
        "  models:\n"
        "    - name: test-model\n"
        "      auth:\n"
        f"        api_key_env: {existing_env_name}\n"
    )
    new_config = (
        "version: v0.5\n"
        "providers:\n"
        "  models:\n"
        "    - name: test-model\n"
        "      auth:\n"
        f"        api_key_env: {new_env_name}\n"
    )

    configmap["data"]["config.yaml"] = old_config

    new_config_path = tmp_path / "new-config.yaml"
    new_config_path.write_text(new_config, encoding="utf-8")

    # Mirror the production CLI: discover sensitive names from the new config.
    sensitive_names = sensitive_env_names(new_config_path)

    secret_plan = build_env_secret_plan(
        namespace=NAMESPACE,
        release_name=RELEASE,
        env_vars={new_env_name: new_value},
        sensitive_names=sensitive_names,
    )
    assert secret_plan is not None

    secret_manifest = json.loads(secret_plan.manifest)
    assert secret_manifest["immutable"] is True
    assert secret_manifest["stringData"][new_env_name] == new_value
    assert secret_plan.keys == frozenset({new_env_name})

    values_file = tmp_path / "upgrade-values.yaml"
    values_file.write_text(
        "configMap:\n"
        '  applyValuesRevision: "revision-1"\n'
        "envFromSecrets:\n"
        f"  - {secret_plan.name}\n"
        "gateway:\n"
        "  mode: extproc\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            helm,
            "template",
            RELEASE,
            str(dependency_free_chart),
            "--namespace",
            NAMESPACE,
            "--is-upgrade",
            "--dry-run=server",
            "--kube-apiserver",
            f"http://127.0.0.1:{port}",
            "--kube-insecure-skip-tls-verify",
            "-f",
            str(values_file),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr

    resources = [
        resource
        for resource in yaml.safe_load_all(result.stdout)
        if isinstance(resource, dict)
    ]

    rendered_configmap = next(
        resource
        for resource in resources
        if resource.get("kind") == "ConfigMap"
        and resource.get("metadata", {}).get("name") == CONFIGMAP_NAME
    )
    rendered_deployment = next(
        resource for resource in resources if resource.get("kind") == "Deployment"
    )

    preserved_config = rendered_configmap["data"]["config.yaml"]
    assert f"api_key_env: {existing_env_name}" in preserved_config
    assert (
        rendered_configmap["metadata"]["annotations"][
            "semantic-router.vllm.ai/chart-config-revision"
        ]
        == "revision-1"
    )

    containers = rendered_deployment["spec"]["template"]["spec"]["containers"]
    router_container = containers[0]
    secret_refs = [
        item["secretRef"]["name"]
        for item in router_container.get("envFrom", [])
        if "secretRef" in item
    ]

    assert secret_plan.name in secret_refs

    # The preserved config's referenced variable must exist in the staged Secret.
    if existing_env_name == new_env_name:
        assert existing_env_name in secret_plan.keys
        assert secret_manifest["stringData"][existing_env_name] == new_value
        assert new_value != old_value
    else:
        assert existing_env_name not in secret_plan.keys
        assert new_env_name in secret_plan.keys
