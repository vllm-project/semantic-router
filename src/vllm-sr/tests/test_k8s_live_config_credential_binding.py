import json
import subprocess

import pytest
from cli.config_translator import _environment_reference_names
from cli.k8s_backend import K8sBackend, _kubectl_json_or_raise
from cli.k8s_env_secret import (
    LEGACY_ENV_SECRET_NAME,
    EnvSecretPlan,
    missing_preserved_env_secret_keys,
)


def test_kubectl_json_returns_parsed_response():
    result = subprocess.CompletedProcess(
        args=["kubectl"],
        returncode=0,
        stdout='{"kind": "ConfigMap", "metadata": {"name": "test"}}',
        stderr="",
    )

    payload = _kubectl_json_or_raise(
        result,
        resource="ConfigMap test",
    )

    assert payload["kind"] == "ConfigMap"
    assert payload["metadata"]["name"] == "test"


def test_kubectl_json_returns_none_for_missing_resource():
    result = subprocess.CompletedProcess(
        args=["kubectl"],
        returncode=0,
        stdout="",
        stderr="",
    )

    assert _kubectl_json_or_raise(result, resource="ConfigMap test") is None


@pytest.mark.parametrize(
    "stderr",
    [
        "Error from server (Forbidden): configmaps is forbidden",
        "The connection to the server was refused",
    ],
)
def test_kubectl_json_raises_on_command_failure(stderr):
    result = subprocess.CompletedProcess(
        args=["kubectl"],
        returncode=1,
        stdout="",
        stderr=stderr,
    )

    with pytest.raises(RuntimeError, match="Failed to inspect Kubernetes"):
        _kubectl_json_or_raise(result, resource="ConfigMap test")


def test_kubectl_json_raises_on_invalid_json():
    result = subprocess.CompletedProcess(
        args=["kubectl"],
        returncode=0,
        stdout="not-valid-json",
        stderr="",
    )

    with pytest.raises(RuntimeError, match="invalid JSON"):
        _kubectl_json_or_raise(result, resource="ConfigMap test")


def test_detects_removed_key_still_required_by_preserved_config():
    missing = missing_preserved_env_secret_keys(
        required_env_names={"OLD_PROVIDER_KEY"},
        previous_managed_secret_keys={"OLD_PROVIDER_KEY"},
        replacement_secret_keys={"NEW_PROVIDER_KEY"},
        additional_env_names=set(),
    )

    assert missing == {"OLD_PROVIDER_KEY"}


def test_allows_rotation_when_environment_variable_name_is_unchanged():
    missing = missing_preserved_env_secret_keys(
        required_env_names={"PROVIDER_KEY"},
        previous_managed_secret_keys={"PROVIDER_KEY"},
        replacement_secret_keys={"PROVIDER_KEY"},
        additional_env_names=set(),
    )

    assert missing == set()


def test_does_not_reject_keys_not_owned_by_previous_managed_secret():
    missing = missing_preserved_env_secret_keys(
        required_env_names={"EXTERNAL_PROVIDER_KEY"},
        previous_managed_secret_keys={"OLD_MANAGED_KEY"},
        replacement_secret_keys={"NEW_MANAGED_KEY"},
        additional_env_names=set(),
    )

    assert missing == set()


def test_allows_required_key_provided_through_additional_environment():
    missing = missing_preserved_env_secret_keys(
        required_env_names={"OLD_PROVIDER_KEY"},
        previous_managed_secret_keys={"OLD_PROVIDER_KEY"},
        replacement_secret_keys={"NEW_PROVIDER_KEY"},
        additional_env_names={"OLD_PROVIDER_KEY"},
    )

    assert missing == set()


@pytest.fixture
def credential_validation_backend(monkeypatch):
    backend = K8sBackend.__new__(K8sBackend)
    backend.namespace = "upgrade-fixture"
    backend.context = None
    backend.release_name = "test-release"

    def resolve_config_map_settings(values):
        config_map_values = values.get("configMap") or {}
        revision = str(config_map_values.get("applyValuesRevision") or "revision-1")
        return "test-release-semantic-router-config", revision, set(), set()

    monkeypatch.setattr(
        backend,
        "_resolve_config_map_settings",
        resolve_config_map_settings,
    )

    live_config_map = {
        "metadata": {
            "annotations": {
                "semantic-router.vllm.ai/chart-config-revision": "revision-1"
            }
        },
        "data": {
            "config.yaml": (
                "providers:\n"
                "  models:\n"
                "    - name: test-model\n"
                "      auth:\n"
                "        api_key_env: OLD_PROVIDER_KEY\n"
            )
        },
    }

    def fake_run(cmd, **kwargs):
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

    return backend, live_config_map


def test_rejects_renamed_credential_required_by_preserved_config(
    credential_validation_backend,
):
    backend, _ = credential_validation_backend

    replacement_plan = EnvSecretPlan(
        owner="test-release",
        name="vllm-sr-env-new",
        manifest="",
        key_count=1,
        keys=frozenset({"NEW_PROVIDER_KEY"}),
    )

    with pytest.raises(RuntimeError, match="OLD_PROVIDER_KEY"):
        backend._validate_preserved_config_credentials(
            values={"configMap": {"applyValuesRevision": "revision-1"}},
            replacement_secret_plan=replacement_plan,
        )


def test_allows_same_name_credential_rotation(
    credential_validation_backend,
    monkeypatch,
):
    backend, live_config_map = credential_validation_backend

    live_config_map["data"]["config.yaml"] = (
        "providers:\n"
        "  models:\n"
        "    - name: test-model\n"
        "      auth:\n"
        "        api_key_env: PROVIDER_KEY\n"
    )

    def fake_run(cmd, **kwargs):
        resource = cmd[2]

        if resource == "configmap":
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps(live_config_map), stderr=""
            )

        if resource == "secret":
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps({"data": {"PROVIDER_KEY": "dummy-old-value"}}),
                stderr="",
            )

        raise AssertionError(f"Unexpected kubectl command: {cmd}")

    monkeypatch.setattr(backend, "_run", fake_run)

    replacement_plan = EnvSecretPlan(
        owner="test-release",
        name="vllm-sr-env-new",
        manifest="",
        key_count=1,
        keys=frozenset({"PROVIDER_KEY"}),
    )

    backend._validate_preserved_config_credentials(
        values={"configMap": {"applyValuesRevision": "revision-1"}},
        replacement_secret_plan=replacement_plan,
    )


def test_allows_upgrade_when_configmap_revision_changes(
    credential_validation_backend,
):
    backend, _ = credential_validation_backend

    replacement_plan = EnvSecretPlan(
        owner="test-release",
        name="vllm-sr-env-new",
        manifest="",
        key_count=1,
        keys=frozenset({"NEW_PROVIDER_KEY"}),
    )

    # A new revision tells Helm to replace the existing ConfigMap.
    backend._validate_preserved_config_credentials(
        values={"configMap": {"applyValuesRevision": "revision-2"}},
        replacement_secret_plan=replacement_plan,
    )


@pytest.mark.parametrize(
    "stderr",
    [
        "Error from server (Forbidden): secrets is forbidden",
        "The connection to the server was refused",
    ],
)
def test_fails_closed_when_managed_secret_lookup_fails(
    credential_validation_backend,
    monkeypatch,
    stderr,
):
    backend, _ = credential_validation_backend
    original_run = backend._run

    def fake_run(cmd, **kwargs):
        if cmd[2] == "secret":
            return subprocess.CompletedProcess(
                cmd,
                returncode=1,
                stdout="",
                stderr=stderr,
            )

        return original_run(cmd, **kwargs)

    monkeypatch.setattr(backend, "_run", fake_run)

    replacement_plan = EnvSecretPlan(
        owner="test-release",
        name="vllm-sr-env-new",
        manifest="",
        key_count=1,
        keys=frozenset({"NEW_PROVIDER_KEY"}),
    )

    with pytest.raises(
        RuntimeError,
        match="Failed to inspect Kubernetes Secret",
    ):
        backend._validate_preserved_config_credentials(
            values={"configMap": {"applyValuesRevision": "revision-1"}},
            replacement_secret_plan=replacement_plan,
        )


def test_rejects_missing_referenced_managed_secret(
    credential_validation_backend,
    monkeypatch,
):
    backend, _ = credential_validation_backend
    original_run = backend._run

    def fake_run(cmd, **kwargs):
        if cmd[2] == "secret":
            return subprocess.CompletedProcess(
                cmd,
                returncode=0,
                stdout="",
                stderr="",
            )

        return original_run(cmd, **kwargs)

    monkeypatch.setattr(backend, "_run", fake_run)

    replacement_plan = EnvSecretPlan(
        owner="test-release",
        name="vllm-sr-env-new",
        manifest="",
        key_count=1,
        keys=frozenset({"NEW_PROVIDER_KEY"}),
    )

    with pytest.raises(
        RuntimeError,
        match=r"referenced Secret .* no longer exists",
    ):
        backend._validate_preserved_config_credentials(
            values={"configMap": {"applyValuesRevision": "revision-1"}},
            replacement_secret_plan=replacement_plan,
        )


def test_rejects_referenced_secret_missing_from_managed_inventory(
    credential_validation_backend,
    monkeypatch,
):
    backend, _ = credential_validation_backend

    monkeypatch.setattr(
        backend,
        "_list_managed_env_secrets",
        set,
    )

    replacement_plan = EnvSecretPlan(
        owner="test-release",
        name="vllm-sr-env-new",
        manifest="",
        key_count=1,
        keys=frozenset({"NEW_PROVIDER_KEY"}),
    )

    with pytest.raises(RuntimeError, match="missing from the inventory"):
        backend._validate_preserved_config_credentials(
            values={"configMap": {"applyValuesRevision": "revision-1"}},
            replacement_secret_plan=replacement_plan,
        )


@pytest.mark.parametrize(
    ("replacement_keys", "expect_error"),
    [
        pytest.param({"OLD_PROVIDER_KEY"}, False, id="complete-replacement"),
        pytest.param({"NEW_PROVIDER_KEY"}, True, id="incomplete-replacement"),
    ],
)
def test_recovers_when_referenced_managed_secret_was_deleted(
    credential_validation_backend,
    monkeypatch,
    replacement_keys,
    expect_error,
):
    backend, _ = credential_validation_backend
    original_run = backend._run

    monkeypatch.setattr(
        backend,
        "_list_managed_env_secrets",
        set,
    )

    def fake_run(cmd, **kwargs):
        if cmd[2] == "secret":
            return subprocess.CompletedProcess(
                cmd,
                returncode=0,
                stdout="",
                stderr="",
            )

        return original_run(cmd, **kwargs)

    monkeypatch.setattr(backend, "_run", fake_run)

    replacement_plan = EnvSecretPlan(
        owner="test-release",
        name="vllm-sr-env-new",
        manifest="",
        key_count=len(replacement_keys),
        keys=frozenset(replacement_keys),
    )

    if expect_error:
        with pytest.raises(RuntimeError, match="OLD_PROVIDER_KEY"):
            backend._validate_preserved_config_credentials(
                values={"configMap": {"applyValuesRevision": "revision-1"}},
                replacement_secret_plan=replacement_plan,
            )
    else:
        backend._validate_preserved_config_credentials(
            values={"configMap": {"applyValuesRevision": "revision-1"}},
            replacement_secret_plan=replacement_plan,
        )


@pytest.mark.parametrize(
    "stderr",
    [
        "Error from server (Forbidden): secrets is forbidden",
        "The connection to the server was refused",
    ],
)
def test_fails_closed_when_missing_inventory_secret_lookup_fails(
    credential_validation_backend,
    monkeypatch,
    stderr,
):
    backend, _ = credential_validation_backend
    original_run = backend._run

    monkeypatch.setattr(
        backend,
        "_list_managed_env_secrets",
        set,
    )

    def fake_run(cmd, **kwargs):
        if cmd[2] == "secret":
            return subprocess.CompletedProcess(
                cmd,
                returncode=1,
                stdout="",
                stderr=stderr,
            )

        return original_run(cmd, **kwargs)

    monkeypatch.setattr(backend, "_run", fake_run)

    replacement_plan = EnvSecretPlan(
        owner="test-release",
        name="vllm-sr-env-new",
        manifest="",
        key_count=1,
        keys=frozenset({"OLD_PROVIDER_KEY"}),
    )

    with pytest.raises(
        RuntimeError,
        match="Failed to inspect Kubernetes Secret",
    ):
        backend._validate_preserved_config_credentials(
            values={"configMap": {"applyValuesRevision": "revision-1"}},
            replacement_secret_plan=replacement_plan,
        )


def test_inspects_legacy_secret_during_preserved_config_validation(
    credential_validation_backend,
    monkeypatch,
):
    backend, _ = credential_validation_backend
    original_run = backend._run
    inspected_secrets = []

    monkeypatch.setattr(
        backend,
        "_current_release_env_secret_refs",
        lambda: {LEGACY_ENV_SECRET_NAME},
    )
    monkeypatch.setattr(
        backend,
        "_list_managed_env_secrets",
        set,
    )

    def fake_run(cmd, **kwargs):
        if cmd[2] == "secret":
            inspected_secrets.append(cmd[3])
            return subprocess.CompletedProcess(
                cmd,
                returncode=0,
                stdout=json.dumps({"data": {"OLD_PROVIDER_KEY": "dummy"}}),
                stderr="",
            )

        return original_run(cmd, **kwargs)

    monkeypatch.setattr(backend, "_run", fake_run)

    replacement_plan = EnvSecretPlan(
        owner="test-release",
        name="vllm-sr-env-new",
        manifest="",
        key_count=1,
        keys=frozenset({"OLD_PROVIDER_KEY"}),
    )

    backend._validate_preserved_config_credentials(
        values={"configMap": {"applyValuesRevision": "revision-1"}},
        replacement_secret_plan=replacement_plan,
    )

    assert inspected_secrets == [LEGACY_ENV_SECRET_NAME]


@pytest.mark.parametrize(
    ("inventory_method", "expected_message"),
    [
        (
            "_current_release_env_secret_refs",
            "failed to inspect the current Deployment",
        ),
        (
            "_list_managed_env_secrets",
            "failed to list CLI-managed Secrets",
        ),
    ],
)
def test_inventory_failures_raise_clear_validation_errors(
    credential_validation_backend,
    monkeypatch,
    inventory_method,
    expected_message,
):
    backend, _ = credential_validation_backend

    failure = subprocess.CalledProcessError(
        returncode=1,
        cmd=["kubectl", "get"],
        stderr="Error from server (Forbidden): access denied",
    )

    def fail_inventory():
        raise failure

    monkeypatch.setattr(backend, inventory_method, fail_inventory)

    replacement_plan = EnvSecretPlan(
        owner="test-release",
        name="vllm-sr-env-new",
        manifest="",
        key_count=1,
        keys=frozenset({"NEW_PROVIDER_KEY"}),
    )

    with pytest.raises(RuntimeError, match=expected_message) as exc_info:
        backend._validate_preserved_config_credentials(
            values={"configMap": {"applyValuesRevision": "revision-1"}},
            replacement_secret_plan=replacement_plan,
        )

    assert "Forbidden" in str(exc_info.value)
    assert exc_info.value.__cause__ is failure


def test_environment_reference_names_match_router_expansion_rules():
    config = {
        "braced": "${BRACED_KEY}",
        "unbraced": "$UNBRACED_KEY",
        "colon_default": "${COLON_DEFAULT_KEY:-fallback}",
        "dash_default": "${DASH_DEFAULT_KEY-fallback}",
        "empty_default": "${EMPTY_DEFAULT:-}",
        "escaped": "$${ESCAPED_KEY}",
        "lowercase": "${user_content}",
        "price": "$100",
        "template": "{{range $i, $resp := .Items}}",
        "providers": [
            {"auth": {"api_key_env": "EXPLICIT_API_KEY"}},
        ],
    }

    assert _environment_reference_names(config) == {
        "BRACED_KEY",
        "UNBRACED_KEY",
        "COLON_DEFAULT_KEY",
        "DASH_DEFAULT_KEY",
        "EMPTY_DEFAULT",
        "EXPLICIT_API_KEY",
    }

    assert _environment_reference_names(
        config,
        include_defaulted=False,
    ) == {
        "BRACED_KEY",
        "UNBRACED_KEY",
        "EMPTY_DEFAULT",
        "EXPLICIT_API_KEY",
    }


@pytest.mark.parametrize(
    ("replacement_keys", "expect_error"),
    [
        pytest.param({"OLD_PROVIDER_KEY"}, False, id="complete-replacement"),
        pytest.param({"NEW_PROVIDER_KEY"}, True, id="incomplete-replacement"),
    ],
)
def test_recovers_when_legacy_secret_was_deleted(
    credential_validation_backend,
    monkeypatch,
    replacement_keys,
    expect_error,
):
    backend, _ = credential_validation_backend
    original_run = backend._run

    monkeypatch.setattr(
        backend,
        "_current_release_env_secret_refs",
        lambda: {LEGACY_ENV_SECRET_NAME},
    )
    monkeypatch.setattr(backend, "_list_managed_env_secrets", set)

    def fake_run(cmd, **kwargs):
        if cmd[2] == "secret":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return original_run(cmd, **kwargs)

    monkeypatch.setattr(backend, "_run", fake_run)

    replacement_plan = EnvSecretPlan(
        owner="test-release",
        name="vllm-sr-env-new",
        manifest="",
        key_count=len(replacement_keys),
        keys=frozenset(replacement_keys),
    )

    if expect_error:
        with pytest.raises(RuntimeError, match="OLD_PROVIDER_KEY"):
            backend._validate_preserved_config_credentials(
                values={"configMap": {"applyValuesRevision": "revision-1"}},
                replacement_secret_plan=replacement_plan,
            )
    else:
        backend._validate_preserved_config_credentials(
            values={"configMap": {"applyValuesRevision": "revision-1"}},
            replacement_secret_plan=replacement_plan,
        )


def test_allows_defaulted_host_during_legacy_secret_recovery(
    credential_validation_backend,
    monkeypatch,
):
    backend, live_config_map = credential_validation_backend
    original_run = backend._run

    live_config_map["data"]["config.yaml"] = (
        "providers:\n"
        "  models:\n"
        "    - name: test-model\n"
        '      endpoint: "${OPTIONAL_PROVIDER_HOST:-127.0.0.1}:8000"\n'
        "      auth:\n"
        "        api_key_env: OLD_PROVIDER_KEY\n"
    )

    monkeypatch.setattr(
        backend,
        "_current_release_env_secret_refs",
        lambda: {LEGACY_ENV_SECRET_NAME},
    )
    monkeypatch.setattr(backend, "_list_managed_env_secrets", set)

    def fake_run(cmd, **kwargs):
        if cmd[2] == "secret":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return original_run(cmd, **kwargs)

    monkeypatch.setattr(backend, "_run", fake_run)

    replacement_plan = EnvSecretPlan(
        owner="test-release",
        name="vllm-sr-env-new",
        manifest="",
        key_count=1,
        keys=frozenset({"OLD_PROVIDER_KEY"}),
    )

    backend._validate_preserved_config_credentials(
        values={"configMap": {"applyValuesRevision": "revision-1"}},
        replacement_secret_plan=replacement_plan,
    )


def test_allows_defaulted_host_during_revisioned_secret_recovery(
    credential_validation_backend,
    monkeypatch,
):
    backend, live_config_map = credential_validation_backend
    original_run = backend._run

    live_config_map["data"]["config.yaml"] = (
        "providers:\n"
        "  models:\n"
        "    - name: test-model\n"
        '      endpoint: "${OPTIONAL_PROVIDER_HOST:-127.0.0.1}:8000"\n'
        "      auth:\n"
        "        api_key_env: OLD_PROVIDER_KEY\n"
    )

    # The revisioned Secret is no longer in the managed inventory.
    monkeypatch.setattr(backend, "_list_managed_env_secrets", set)

    def fake_run(cmd, **kwargs):
        if cmd[2] == "secret":
            return subprocess.CompletedProcess(
                cmd,
                returncode=0,
                stdout="",
                stderr="",
            )
        return original_run(cmd, **kwargs)

    monkeypatch.setattr(backend, "_run", fake_run)

    replacement_plan = EnvSecretPlan(
        owner="test-release",
        name="vllm-sr-env-new",
        manifest="",
        key_count=1,
        keys=frozenset({"OLD_PROVIDER_KEY"}),
    )

    backend._validate_preserved_config_credentials(
        values={"configMap": {"applyValuesRevision": "revision-1"}},
        replacement_secret_plan=replacement_plan,
    )


def test_fails_closed_when_legacy_secret_lookup_is_forbidden(
    credential_validation_backend,
    monkeypatch,
):
    backend, _ = credential_validation_backend
    original_run = backend._run

    monkeypatch.setattr(
        backend,
        "_current_release_env_secret_refs",
        lambda: {LEGACY_ENV_SECRET_NAME},
    )
    monkeypatch.setattr(backend, "_list_managed_env_secrets", set)

    def fake_run(cmd, **kwargs):
        if cmd[2] == "secret":
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout="",
                stderr="Error from server (Forbidden): secrets is forbidden",
            )
        return original_run(cmd, **kwargs)

    monkeypatch.setattr(backend, "_run", fake_run)

    replacement_plan = EnvSecretPlan(
        owner="test-release",
        name="vllm-sr-env-new",
        manifest="",
        key_count=1,
        keys=frozenset({"OLD_PROVIDER_KEY"}),
    )

    with pytest.raises(
        RuntimeError,
        match="Failed to inspect Kubernetes Secret",
    ):
        backend._validate_preserved_config_credentials(
            values={"configMap": {"applyValuesRevision": "revision-1"}},
            replacement_secret_plan=replacement_plan,
        )


def test_rejects_dropping_existing_defaulted_credential(
    credential_validation_backend,
):
    backend, live_config_map = credential_validation_backend

    live_config_map["data"]["config.yaml"] = (
        "providers:\n"
        "  models:\n"
        "    - name: test-model\n"
        "      auth:\n"
        '        api_key: "${OLD_PROVIDER_KEY:-placeholder}"\n'
    )

    replacement_plan = EnvSecretPlan(
        owner="test-release",
        name="vllm-sr-env-new",
        manifest="",
        key_count=1,
        keys=frozenset({"NEW_PROVIDER_KEY"}),
    )

    with pytest.raises(RuntimeError, match="OLD_PROVIDER_KEY"):
        backend._validate_preserved_config_credentials(
            values={"configMap": {"applyValuesRevision": "revision-1"}},
            replacement_secret_plan=replacement_plan,
        )
