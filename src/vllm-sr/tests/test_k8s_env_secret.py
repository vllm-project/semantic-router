"""Kubernetes credential Secret planning and Helm binding tests."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml
from cli.config_translator import (
    load_profile_values,
    merge_helm_values,
    translate_config_to_helm_values,
)
from cli.k8s_env_secret import (
    ENV_SECRET_MANAGER_LABEL,
    ENV_SECRET_MANAGER_VALUE,
    ENV_SECRET_OWNER_LABEL,
    ENV_SECRET_REVISION_ANNOTATION,
    LEGACY_ENV_SECRET_NAME,
    EnvSecretPlan,
    build_env_secret_plan,
    env_secret_owner,
    is_managed_env_secret_name,
    managed_env_secret_names,
    manifest_env_secret_names,
    referenced_secret_names,
)
from cli.management_credential import ManagementCredentialError
from cli.recipe_topology_contract import MANAGEMENT_CREDENTIAL_ENV
from k8s_env_secret_test_support import _backend, _plan

REPO_ROOT = Path(__file__).resolve().parents[3]
CHART_DIR = REPO_ROOT / "deploy" / "helm" / "semantic-router"
VALID_MANAGEMENT_TOKEN = "0123456789abcdef" * 4


def test_plan_is_release_scoped_revisioned_and_secret_stays_in_manifest(
    monkeypatch, caplog
):
    monkeypatch.setattr("cli.k8s_env_secret.secrets.token_hex", lambda _size: "a" * 32)
    canary = "management-secret-canary"

    with caplog.at_level("DEBUG"):
        plan = build_env_secret_plan(
            namespace="team-a",
            release_name="router-a",
            env_vars={"CUSTOM_TOKEN": canary, "PUBLIC_ENDPOINT": "https://example"},
            sensitive_names={"CUSTOM_TOKEN"},
        )

    assert plan is not None
    assert len(plan.name) <= 63
    assert is_managed_env_secret_name(plan.name, plan.owner)
    manifest = json.loads(plan.manifest)
    assert manifest["stringData"] == {"CUSTOM_TOKEN": canary}
    assert manifest["immutable"] is True
    assert manifest["metadata"]["labels"] == {
        ENV_SECRET_MANAGER_LABEL: ENV_SECRET_MANAGER_VALUE,
        ENV_SECRET_OWNER_LABEL: plan.owner,
    }
    assert canary not in caplog.text


def test_plan_revisions_and_release_owners_do_not_collide(monkeypatch):
    revisions = iter(("a" * 32, "b" * 32, "c" * 32))
    monkeypatch.setattr(
        "cli.k8s_env_secret.secrets.token_hex", lambda _size: next(revisions)
    )

    first = build_env_secret_plan(
        namespace="team-a",
        release_name="router-a",
        env_vars={"HF_TOKEN": "one"},
        sensitive_names={"HF_TOKEN"},
    )
    second = build_env_secret_plan(
        namespace="team-a",
        release_name="router-a",
        env_vars={"HF_TOKEN": "two"},
        sensitive_names={"HF_TOKEN"},
    )
    other_release = build_env_secret_plan(
        namespace="team-a",
        release_name="router-b",
        env_vars={"HF_TOKEN": "three"},
        sensitive_names={"HF_TOKEN"},
    )

    assert first is not None and second is not None and other_release is not None
    assert first.name != second.name
    assert first.owner == second.owner
    assert first.owner != other_release.owner


def test_plan_omits_empty_or_non_sensitive_values_and_rejects_non_string():
    assert (
        build_env_secret_plan(
            namespace="team-a",
            release_name="router-a",
            env_vars={"HF_TOKEN": "", "HF_ENDPOINT": "https://example"},
            sensitive_names={"HF_TOKEN"},
        )
        is None
    )
    with pytest.raises(ValueError, match="must be a string"):
        build_env_secret_plan(
            namespace="team-a",
            release_name="router-a",
            env_vars={"HF_TOKEN": 7},  # type: ignore[dict-item]
            sensitive_names={"HF_TOKEN"},
        )


def test_metadata_only_name_parsers_filter_invalid_or_other_owner_names():
    owner = env_secret_owner("team-a", "router-a")
    valid = f"vllm-sr-env-{owner}-{'a' * 32}"
    other = f"vllm-sr-env-{'b' * 16}-{'c' * 32}"

    assert referenced_secret_names(f"{valid}\noperator-db\n") == {
        valid,
        "operator-db",
    }
    assert managed_env_secret_names(f"{valid}\n{other}\nnot-a-secret\n", owner) == {
        valid
    }


def test_profile_env_and_secret_refs_are_preserved_without_mutation(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"listeners": []}), encoding="utf-8")
    profile = {
        "env": [{"name": "PROFILE_ENV", "value": "profile"}],
        "envFromSecrets": ["operator-db-secret"],
        "podAnnotations": {"operator.example/owned": "true"},
        "configOverride": {"providers": {"models": [{"name": "stale-profile"}]}},
    }
    original = copy.deepcopy(profile)

    values = translate_config_to_helm_values(
        str(config),
        profile_values=profile,
        env_vars={"PROFILE_ENV": "override", "HF_ENDPOINT": "https://hf"},
        env_secret_name="managed-secret",
    )

    assert values["env"] == [
        {"name": "PROFILE_ENV", "value": "profile"},
        {"name": "HF_ENDPOINT", "value": "https://hf"},
    ]
    assert values["envFromSecrets"] == ["operator-db-secret", "managed-secret"]
    assert values["podAnnotations"] == {"operator.example/owned": "true"}
    assert values["configOverride"] == {"listeners": []}
    assert profile == original


@pytest.mark.parametrize("env_field", ["env", "extraEnv"])
def test_sensitive_profile_env_requires_external_value_from(tmp_path, env_field):
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "version": "v0.5",
                "providers": {"models": [{"api_key": "${GEMINI_API_KEY}"}]},
            }
        ),
        encoding="utf-8",
    )
    canary = "profile-literal-secret-canary"
    profile = {env_field: [{"name": "GEMINI_API_KEY", "value": canary}]}

    with pytest.raises(ValueError, match="GEMINI_API_KEY") as exc:
        translate_config_to_helm_values(
            str(config),
            profile_values=profile,
            env_vars={"GEMINI_API_KEY": "host-secret-canary"},
            env_secret_name="managed-secret",
        )

    assert canary not in str(exc.value)

    external = {
        "name": "GEMINI_API_KEY",
        "valueFrom": {
            "secretKeyRef": {"name": "operator-model-secret", "key": "api-key"}
        },
    }
    values = translate_config_to_helm_values(
        str(config),
        profile_values={env_field: [external]},
        env_vars={"GEMINI_API_KEY": "host-secret-canary"},
        env_secret_name="managed-secret",
    )
    assert values[env_field] == [external]


def test_profile_configmap_credentials_require_environment_and_secret_ref(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"listeners": []}), encoding="utf-8")
    canary = "profile-configmap-secret-canary"
    literal_profile = {
        "dependencies": {"semanticCache": {"redis": {"password": canary}}}
    }

    with pytest.raises(
        ValueError, match=r"dependencies\.semanticCache\.redis\.password"
    ) as exc:
        translate_config_to_helm_values(str(config), profile_values=literal_profile)
    assert canary not in str(exc.value)

    with pytest.raises(ValueError, match="must bind REDIS_PASSWORD"):
        translate_config_to_helm_values(
            str(config),
            profile_values={
                "dependencies": {
                    "semanticCache": {"redis": {"password": "${REDIS_PASSWORD}"}}
                }
            },
            env_vars={"REDIS_PASSWORD": "host-only-secret-canary"},
            env_secret_name="managed-source-secret",
        )

    with pytest.raises(ValueError, match="uppercase, non-reserved"):
        translate_config_to_helm_values(
            str(config),
            profile_values={
                "dependencies": {"semanticCache": {"redis": {"password": "${HOME}"}}},
                "extraEnv": [
                    {
                        "name": "HOME",
                        "valueFrom": {
                            "secretKeyRef": {
                                "name": "operator-redis",
                                "key": "password",
                            }
                        },
                    }
                ],
            },
        )

    external = {
        "name": "REDIS_PASSWORD",
        "valueFrom": {"secretKeyRef": {"name": "operator-redis", "key": "password"}},
    }
    values = translate_config_to_helm_values(
        str(config),
        profile_values={
            "dependencies": {
                "semanticCache": {"redis": {"password": "${REDIS_PASSWORD}"}}
            },
            "extraEnv": [external],
        },
    )
    assert values["extraEnv"] == [external]


def test_profile_kubernetes_secret_references_are_not_literal_credentials(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"listeners": []}), encoding="utf-8")
    profile = {
        "dashboard": {
            "jwtSecret": {
                "existingSecret": "operator-dashboard-jwt",
                "existingSecretKey": "jwt-secret",
            }
        }
    }

    values = translate_config_to_helm_values(
        str(config),
        profile_values=profile,
    )

    assert values["dashboard"]["jwtSecret"] == profile["dashboard"]["jwtSecret"]


def test_atomic_config_drops_ignored_profile_config_from_helm_values(tmp_path):
    config = tmp_path / "config.yaml"
    source = {"version": "v0.5", "listeners": []}
    config.write_text(yaml.safe_dump(source), encoding="utf-8")
    canary = "stale-profile-secret-canary"

    values = translate_config_to_helm_values(
        str(config),
        profile_values={
            "config": {"providers": {"models": [{"api_key": canary}]}},
            "configOverride": {"api_key": canary},
        },
    )

    assert "config" not in values
    assert values["configOverride"] == source
    assert canary not in yaml.safe_dump(values)


def test_sensitive_profile_env_rejects_configmap_value_from(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump({"version": "v0.5", "api_key": "${MODEL_API_KEY}"}),
        encoding="utf-8",
    )
    profile = {
        "extraEnv": [
            {
                "name": "MODEL_API_KEY",
                "valueFrom": {"configMapKeyRef": {"name": "unsafe", "key": "api-key"}},
            }
        ]
    }

    with pytest.raises(ValueError, match="Secret secretKeyRef"):
        translate_config_to_helm_values(str(config), profile_values=profile)


def test_modern_router_config_and_management_auth_survive_helm_translation(tmp_path):
    config = tmp_path / "config.yaml"
    source = {
        "version": "v0.5",
        "listeners": [{"name": "http", "port": 8899}],
        "providers": {"models": [{"name": "local/custom"}]},
        "recipes": [
            {"name": "default", "decisions": [{"name": "custom-route"}]},
            {"name": "custom-recipe"},
        ],
        "global": {
            "services": {
                "management_api": {
                    "remote_exposure": True,
                    "auth": {
                        "mode": "bearer",
                        "tokens": [{"env": "CUSTOM_MGMT_TOKEN", "role": "viewer"}],
                    },
                }
            }
        },
        "entrypoints": [
            {"model_names": ["vllm-sr/auto"], "recipe": "default", "default": True}
        ],
    }
    config.write_text(yaml.safe_dump(source), encoding="utf-8")
    stale_effective = tmp_path / "stale-effective.yaml"
    stale_effective.write_text(
        yaml.safe_dump({"version": "v0.5", "providers": {"models": []}}),
        encoding="utf-8",
    )

    values = translate_config_to_helm_values(
        str(stale_effective),
        config_document=source,
        source_config_file=str(config),
        env_vars={"CUSTOM_MGMT_TOKEN": "secret-value-canary"},
        env_secret_name="managed-secret",
    )

    assert values["configOverride"] == source
    assert "config" not in values
    assert values["envFromSecrets"] == ["managed-secret"]
    assert "secret-value-canary" not in yaml.safe_dump(values)


def test_revision_binding_preserves_profile_values_and_controls_reserved_keys():
    backend = _backend()
    active = _plan(backend).name
    old = _plan(backend, "b" * 32).name
    values = {
        "envFromSecrets": ["operator-db-secret", LEGACY_ENV_SECRET_NAME, old],
        "podAnnotations": {
            "operator.example/owned": "true",
            ENV_SECRET_REVISION_ANNOTATION: "profile-must-not-win",
        },
    }

    backend._bind_env_secret_revision(values, active)

    assert values["envFromSecrets"] == ["operator-db-secret", active]
    assert values["podAnnotations"] == {
        "operator.example/owned": "true",
        ENV_SECRET_REVISION_ANNOTATION: active,
    }
    backend._bind_env_secret_revision(values, None)
    assert values["envFromSecrets"] == ["operator-db-secret"]
    assert values["podAnnotations"] == {"operator.example/owned": "true"}


def test_dashboard_receives_only_the_management_credential_key():
    backend = _backend()
    plan = EnvSecretPlan(
        owner=env_secret_owner(backend.namespace, backend.release_name),
        name=_plan(backend).name,
        manifest="{}",
        key_count=2,
        keys=frozenset({MANAGEMENT_CREDENTIAL_ENV, "HF_TOKEN"}),
    )
    values = {
        "dashboard": {
            "enabled": True,
            "extraEnv": [{"name": "DASHBOARD_PUBLIC", "value": "true"}],
        }
    }

    backend._bind_dashboard_management_credential(values, plan)

    assert values["dashboard"]["managementApi"] == {
        "existingSecret": plan.name,
        "existingSecretKey": MANAGEMENT_CREDENTIAL_ENV,
    }
    assert values["dashboard"]["extraEnv"] == [
        {"name": "DASHBOARD_PUBLIC", "value": "true"},
    ]
    assert "HF_TOKEN" not in yaml.safe_dump(values)

    unmanaged_values = {
        "dashboard": {
            "enabled": True,
            "managementApi": {"enabled": False},
            "extraEnv": [{"name": "DASHBOARD_PUBLIC", "value": "true"}],
        }
    }
    backend._bind_dashboard_management_credential(unmanaged_values, plan)
    assert unmanaged_values["dashboard"]["managementApi"] == {"enabled": False}
    assert unmanaged_values["dashboard"]["extraEnv"] == [
        {"name": "DASHBOARD_PUBLIC", "value": "true"},
        {
            "name": MANAGEMENT_CREDENTIAL_ENV,
            "valueFrom": {
                "secretKeyRef": {
                    "name": plan.name,
                    "key": MANAGEMENT_CREDENTIAL_ENV,
                }
            },
        },
    ]


def test_dashboard_management_key_covers_custom_chart_default_without_profile():
    backend = _backend()
    plan = EnvSecretPlan(
        owner=env_secret_owner(backend.namespace, backend.release_name),
        name=_plan(backend).name,
        manifest="{}",
        key_count=1,
        keys=frozenset({MANAGEMENT_CREDENTIAL_ENV}),
    )
    values = {}

    backend._bind_dashboard_management_credential(values, plan)

    assert values["dashboard"] == {
        "managementApi": {
            "existingSecret": plan.name,
            "existingSecretKey": MANAGEMENT_CREDENTIAL_ENV,
        }
    }

    minimal_values = {"dashboard": {"enabled": False}}
    backend._bind_dashboard_management_credential(minimal_values, plan)
    assert minimal_values["dashboard"] == {"enabled": False}


def test_merge_helm_values_follows_helm_coalesce_semantics():
    base = {
        "dashboard": {
            "enabled": False,
            "managementApi": {"enabled": False, "existingSecretKey": "token"},
            "extraEnv": [{"name": "CHART_DEFAULT_ENV", "value": "chart"}],
        }
    }
    overrides = {
        "dashboard": {
            "enabled": True,
            "managementApi": {"existingSecretKey": None},
            "extraEnv": [{"name": "USER_ENV", "value": "user"}],
        }
    }
    snapshot = copy.deepcopy((base, overrides))

    merged = merge_helm_values(base, overrides)

    assert merged == {
        "dashboard": {
            "enabled": True,
            "managementApi": {"enabled": False},
            "extraEnv": [{"name": "USER_ENV", "value": "user"}],
        }
    }
    assert (base, overrides) == snapshot


def test_dashboard_management_binding_uses_merged_chart_default_values(tmp_path):
    chart_dir = tmp_path / "chart"
    chart_dir.mkdir()
    (chart_dir / "values.yaml").write_text(
        yaml.safe_dump(
            {
                "dashboard": {
                    "enabled": False,
                    "managementApi": {
                        "enabled": False,
                        "existingSecret": "",
                        "existingSecretKey": "token",
                    },
                    "extraEnv": [{"name": "CHART_DEFAULT_ENV", "value": "chart"}],
                }
            }
        ),
        encoding="utf-8",
    )
    backend = _backend()
    backend.chart_dir = str(chart_dir)
    plan = EnvSecretPlan(
        owner=env_secret_owner(backend.namespace, backend.release_name),
        name=_plan(backend).name,
        manifest="{}",
        key_count=1,
        keys=frozenset({MANAGEMENT_CREDENTIAL_ENV}),
    )

    values = {"dashboard": {"enabled": True}}
    backend._bind_dashboard_management_credential(values, plan)
    assert "managementApi" not in values["dashboard"]
    assert values["dashboard"]["extraEnv"] == [
        {"name": "CHART_DEFAULT_ENV", "value": "chart"},
        {
            "name": MANAGEMENT_CREDENTIAL_ENV,
            "valueFrom": {
                "secretKeyRef": {
                    "name": plan.name,
                    "key": MANAGEMENT_CREDENTIAL_ENV,
                }
            },
        },
    ]

    re_enabled_values = {
        "dashboard": {"enabled": True, "managementApi": {"enabled": True}}
    }
    backend._bind_dashboard_management_credential(re_enabled_values, plan)
    assert re_enabled_values["dashboard"] == {
        "enabled": True,
        "managementApi": {
            "enabled": True,
            "existingSecret": plan.name,
            "existingSecretKey": MANAGEMENT_CREDENTIAL_ENV,
        },
    }

    # The chart default keeps the Dashboard disabled, so nothing is bound.
    unset_values: dict = {}
    backend._bind_dashboard_management_credential(unset_values, plan)
    assert unset_values == {}


def test_dashboard_management_null_override_preserves_null_coalescing(tmp_path):
    chart_dir = tmp_path / "chart"
    chart_dir.mkdir()
    chart_defaults = {
        "dashboard": {
            "enabled": False,
            "managementApi": {
                "enabled": False,
                "existingSecret": "chart-default-secret",
                "existingSecretKey": "chart-key",
            },
        }
    }
    (chart_dir / "values.yaml").write_text(
        yaml.safe_dump(chart_defaults),
        encoding="utf-8",
    )
    backend = _backend()
    backend.chart_dir = str(chart_dir)
    plan = EnvSecretPlan(
        owner=env_secret_owner(backend.namespace, backend.release_name),
        name=_plan(backend).name,
        manifest="{}",
        key_count=1,
        keys=frozenset({MANAGEMENT_CREDENTIAL_ENV}),
    )

    with_token = {"dashboard": {"enabled": True, "managementApi": None}}
    backend._bind_dashboard_management_credential(with_token, plan)
    assert merge_helm_values(chart_defaults, with_token) == {
        "dashboard": {
            "enabled": True,
            "managementApi": {
                "existingSecret": plan.name,
                "existingSecretKey": MANAGEMENT_CREDENTIAL_ENV,
            },
        }
    }

    without_token = {"dashboard": {"enabled": True, "managementApi": None}}
    backend._bind_dashboard_management_credential(without_token, None)
    assert without_token == {"dashboard": {"enabled": True, "managementApi": None}}
    assert merge_helm_values(chart_defaults, without_token) == {
        "dashboard": {"enabled": True}
    }

    # Keys already null in the chart default must not be echoed back as null,
    # and a null chart default should not keep a dangling managementApi: null.
    null_chart_defaults = {
        "dashboard": {
            "enabled": False,
            "managementApi": {"enabled": False, "existingSecret": None},
        }
    }
    (chart_dir / "values.yaml").write_text(
        yaml.safe_dump(null_chart_defaults),
        encoding="utf-8",
    )
    with_null_subkey = {"dashboard": {"enabled": True, "managementApi": None}}
    backend._bind_dashboard_management_credential(with_null_subkey, plan)
    assert with_null_subkey["dashboard"]["managementApi"] == {
        "enabled": None,
        "existingSecret": plan.name,
        "existingSecretKey": MANAGEMENT_CREDENTIAL_ENV,
    }

    (chart_dir / "values.yaml").write_text(
        yaml.safe_dump({"dashboard": {"enabled": False, "managementApi": None}}),
        encoding="utf-8",
    )
    without_token_null_base = {"dashboard": {"enabled": True, "managementApi": None}}
    backend._bind_dashboard_management_credential(without_token_null_base, None)
    assert without_token_null_base == {"dashboard": {"enabled": True}}


def test_dashboard_extra_env_validates_merged_list_over_null_chart_default(tmp_path):
    chart_dir = tmp_path / "chart"
    chart_dir.mkdir()
    (chart_dir / "values.yaml").write_text(
        yaml.safe_dump({"dashboard": {"enabled": False, "extraEnv": None}}),
        encoding="utf-8",
    )
    backend = _backend()
    backend.chart_dir = str(chart_dir)
    plan = EnvSecretPlan(
        owner=env_secret_owner(backend.namespace, backend.release_name),
        name=_plan(backend).name,
        manifest="{}",
        key_count=1,
        keys=frozenset({MANAGEMENT_CREDENTIAL_ENV}),
    )

    profile_entry = {"name": "PROXY_OVERRIDE_ORIGIN", "value": "https://dashboard.test"}
    values = {"dashboard": {"enabled": True, "extraEnv": [profile_entry]}}
    backend._bind_dashboard_management_credential(values, plan)
    assert values["dashboard"]["extraEnv"] == [profile_entry]

    empty_override = {"dashboard": {"enabled": True, "extraEnv": []}}
    backend._bind_dashboard_management_credential(empty_override, None)
    assert "extraEnv" not in empty_override["dashboard"]

    for bad_extra_env in ("not-a-list", ["not-a-mapping"], [{"value": "no-name"}]):
        invalid_values = {"dashboard": {"enabled": True, "extraEnv": bad_extra_env}}
        with pytest.raises(ValueError, match=r"dashboard\.extraEnv"):
            backend._bind_dashboard_management_credential(invalid_values, None)

    (chart_dir / "values.yaml").write_text(
        yaml.safe_dump(
            {
                "dashboard": {
                    "enabled": True,
                    "extraEnv": [{"name": "CHART_DEFAULT_ENV", "value": "chart"}],
                }
            }
        ),
        encoding="utf-8",
    )
    cleared_values = {"dashboard": {"enabled": True, "extraEnv": None}}
    backend._bind_dashboard_management_credential(cleared_values, None)
    assert cleared_values["dashboard"] == {"enabled": True, "extraEnv": None}

    (chart_dir / "values.yaml").write_text(
        yaml.safe_dump({"dashboard": {"enabled": True, "extraEnv": "not-a-list"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"dashboard\.extraEnv"):
        backend._bind_dashboard_management_credential({}, None)


def test_dashboard_management_binding_preserves_external_reference_and_removes_stale():
    backend = _backend()
    stale = _plan(backend).name
    values = {
        "dashboard": {
            "enabled": True,
            "managementApi": {
                "existingSecret": stale,
                "existingSecretKey": MANAGEMENT_CREDENTIAL_ENV,
            },
            "extraEnv": [
                {
                    "name": MANAGEMENT_CREDENTIAL_ENV,
                    "valueFrom": {
                        "secretKeyRef": {
                            "name": stale,
                            "key": MANAGEMENT_CREDENTIAL_ENV,
                        }
                    },
                }
            ],
        }
    }
    backend._bind_dashboard_management_credential(values, None)
    assert values["dashboard"] == {"enabled": True}

    operator_secret_values = {
        "dashboard": {
            "enabled": True,
            "managementApi": {
                "existingSecret": "operator-management-secret",
                "existingSecretKey": "router",
            },
        }
    }
    backend._bind_dashboard_management_credential(operator_secret_values, None)
    assert operator_secret_values["dashboard"]["managementApi"] == {
        "existingSecret": "operator-management-secret",
        "existingSecretKey": "router",
    }

    external = {
        "name": MANAGEMENT_CREDENTIAL_ENV,
        "valueFrom": {
            "secretKeyRef": {
                "name": "operator-management-secret",
                "key": "token",
            }
        },
    }
    values = {"dashboard": {"enabled": True, "extraEnv": [external]}}
    backend._bind_dashboard_management_credential(values, None)
    assert values["dashboard"]["extraEnv"] == [external]


@pytest.mark.parametrize(
    "entry",
    [
        {"name": MANAGEMENT_CREDENTIAL_ENV, "value": "literal-canary"},
        {
            "name": MANAGEMENT_CREDENTIAL_ENV,
            "valueFrom": {"configMapKeyRef": {"name": "unsafe", "key": "token"}},
        },
    ],
)
@pytest.mark.parametrize("with_plan", [False, True])
def test_dashboard_management_credential_rejects_plain_or_non_secret_refs(
    entry, with_plan
):
    backend = _backend()
    plan = (
        EnvSecretPlan(
            owner=env_secret_owner(backend.namespace, backend.release_name),
            name=_plan(backend).name,
            manifest="{}",
            key_count=1,
            keys=frozenset({MANAGEMENT_CREDENTIAL_ENV}),
        )
        if with_plan
        else None
    )
    values = {"dashboard": {"enabled": True, "extraEnv": [entry]}}

    with pytest.raises(ValueError, match="management credential") as exc:
        backend._bind_dashboard_management_credential(values, plan)

    assert "literal-canary" not in str(exc.value)


@pytest.mark.parametrize(
    "management_api",
    [
        "not-a-mapping",
        {"enabled": "yes"},
        {"existingSecret": 7},
        {"existingSecretKey": ""},
        {"unexpected": True},
    ],
)
def test_dashboard_management_api_rejects_invalid_profile_shapes(management_api):
    backend = _backend()
    values = {"dashboard": {"enabled": True, "managementApi": management_api}}

    with pytest.raises(ValueError, match=r"dashboard\.managementApi"):
        backend._bind_dashboard_management_credential(values, None)


@pytest.mark.parametrize("bad_token", ["not-a-token", "A" * 64, "a" * 63])
def test_malformed_operator_management_credential_fails_before_cluster_mutation(
    monkeypatch, tmp_path, bad_token
):
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "version": "v0.5",
                "listeners": [
                    {"name": "http-8899", "address": "0.0.0.0", "port": 8899}
                ],
                "global": {
                    "services": {
                        "management_api": {
                            "port": 8080,
                            "bind_address": "0.0.0.0",
                            "remote_exposure": True,
                            "auth": {
                                "mode": "bearer",
                                "roles": {
                                    "dashboard_control_plane": [
                                        "ready.read",
                                        "config.read",
                                    ]
                                },
                                "tokens": [
                                    {
                                        "env": MANAGEMENT_CREDENTIAL_ENV,
                                        "role": "dashboard_control_plane",
                                    }
                                ],
                            },
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    backend = _backend()
    backend.chart_dir = str(CHART_DIR)
    cluster_mutation = MagicMock(
        side_effect=AssertionError("cluster mutation was attempted")
    )
    monkeypatch.setattr(backend, "_require_tool", lambda _name: None)
    monkeypatch.setattr("cli.k8s_backend.print_vllm_logo", lambda: None)
    monkeypatch.setattr(backend, "_ensure_namespace", cluster_mutation)
    monkeypatch.setattr(backend, "_run", cluster_mutation)

    with pytest.raises(
        ManagementCredentialError, match="64 lowercase hexadecimal"
    ) as exc:
        backend.deploy(
            config_file=str(config),
            env_vars={MANAGEMENT_CREDENTIAL_ENV: bad_token},
        )

    assert bad_token not in str(exc.value)
    assert cluster_mutation.call_count == 0


def _parent_chart_without_subcharts(tmp_path: Path) -> Path:
    chart = tmp_path / "semantic-router"
    shutil.copytree(
        CHART_DIR,
        chart,
        ignore=shutil.ignore_patterns("charts", "Chart.lock"),
    )
    metadata = yaml.safe_load((chart / "Chart.yaml").read_text(encoding="utf-8"))
    metadata.pop("dependencies", None)
    (chart / "Chart.yaml").write_text(yaml.safe_dump(metadata), encoding="utf-8")
    return chart


_UNSET = object()


def _render_k8s_cli_values(
    tmp_path: Path,
    *,
    env_vars: dict[str, str],
    profile_overrides: dict | None = None,
    chart_default_management_api_enabled: bool | None = None,
    chart_default_dashboard_extra_env: object = _UNSET,
) -> tuple[EnvSecretPlan | None, str, dict[tuple[str, str], dict]]:
    config_doc = {
        "version": "v0.5",
        "listeners": [{"name": "http-8899", "address": "0.0.0.0", "port": 8899}],
        "providers": {
            "defaults": {"model": "test-model"},
            "models": [
                {
                    "name": "test-model",
                    "backend_refs": [
                        {
                            "name": "primary",
                            "endpoint": "vllm.default.svc.cluster.local:8000",
                            "provider": "vllm",
                        }
                    ],
                }
            ],
        },
        "recipes": [{"name": "default"}],
        "global": {
            "services": {
                "management_api": {
                    "port": 8080,
                    "bind_address": "0.0.0.0",
                    "remote_exposure": True,
                    "auth": {
                        "mode": "bearer",
                        "roles": {
                            "dashboard_control_plane": ["ready.read", "config.read"]
                        },
                        "tokens": [
                            {
                                "env": MANAGEMENT_CREDENTIAL_ENV,
                                "role": "dashboard_control_plane",
                            }
                        ],
                    },
                }
            }
        },
    }
    tmp_path.mkdir(parents=True, exist_ok=True)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config_doc), encoding="utf-8")
    chart = _parent_chart_without_subcharts(tmp_path)
    if (
        chart_default_management_api_enabled is not None
        or chart_default_dashboard_extra_env is not _UNSET
    ):
        # Edit only the chart's own values.yaml, as an operator customizing the
        # chart would; the CLI and profile values leave the key unset unless
        # profile_overrides explicitly overrides it.
        chart_values_path = chart / "values.yaml"
        chart_defaults = yaml.safe_load(chart_values_path.read_text(encoding="utf-8"))
        if chart_default_management_api_enabled is not None:
            management_api = chart_defaults["dashboard"]["managementApi"]
            management_api["enabled"] = chart_default_management_api_enabled
        if chart_default_dashboard_extra_env is not _UNSET:
            chart_defaults["dashboard"]["extraEnv"] = chart_default_dashboard_extra_env
        chart_values_path.write_text(yaml.safe_dump(chart_defaults), encoding="utf-8")

    backend = _backend(namespace="credential-repro", release="semantic-router")
    backend.profile = "dev"
    backend.chart_dir = str(chart)

    secret_plan = backend._plan_env_secret(env_vars, str(config_path))
    secret_name = secret_plan.name if secret_plan else None
    profile_values = load_profile_values("dev", str(chart)) or {}
    if profile_overrides:
        profile_values.update(profile_overrides)

    values = translate_config_to_helm_values(
        str(config_path),
        profile_values=profile_values,
        env_vars=env_vars,
        env_secret_name=secret_name,
        namespace=backend.namespace,
        gateway="standalone",
        platform="cpu",
    )
    if chart_default_management_api_enabled is not None:
        assert "enabled" not in (values["dashboard"].get("managementApi") or {})
    backend._bind_env_secret_revision(values, secret_name)
    backend._bind_dashboard_management_credential(values, secret_plan)

    values_path = tmp_path / "values-override.yaml"
    values_path.write_text(yaml.safe_dump(values), encoding="utf-8")
    result = subprocess.run(
        [
            "helm",
            "template",
            backend.release_name,
            str(chart),
            "--namespace",
            backend.namespace,
            "-f",
            str(values_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    manifests = {
        (doc["kind"], doc["metadata"]["name"]): doc
        for doc in yaml.safe_load_all(result.stdout)
        if isinstance(doc, dict)
    }
    return secret_plan, result.stdout, manifests


@pytest.mark.skipif(shutil.which("helm") is None, reason="helm is required")
def test_dev_profile_renders_operator_and_generated_dashboard_management_credentials(
    tmp_path,
):
    # Operator-supplied token on the shipped dev profile (#7976).
    plan, raw_manifest, manifests = _render_k8s_cli_values(
        tmp_path / "operator-token",
        env_vars={
            MANAGEMENT_CREDENTIAL_ENV: VALID_MANAGEMENT_TOKEN,
            "HF_TOKEN": "hf-secret-canary",
        },
    )
    assert plan is not None
    assert VALID_MANAGEMENT_TOKEN not in raw_manifest
    assert "hf-secret-canary" not in raw_manifest
    assert ("Secret", "semantic-router-dashboard-management") not in manifests
    assert plan.name in manifest_env_secret_names(raw_manifest)

    expected_ref = {"name": plan.name, "key": MANAGEMENT_CREDENTIAL_ENV}
    for deployment_name in ("semantic-router", "semantic-router-dashboard"):
        container = manifests[("Deployment", deployment_name)]["spec"]["template"][
            "spec"
        ]["containers"][0]
        env_by_name = {entry["name"]: entry for entry in container["env"]}
        assert (
            env_by_name[MANAGEMENT_CREDENTIAL_ENV]["valueFrom"]["secretKeyRef"]
            == expected_ref
        )

    router_env_from = {
        item["secretRef"]["name"]
        for item in manifests[("Deployment", "semantic-router")]["spec"]["template"][
            "spec"
        ]["containers"][0]["envFrom"]
        if "secretRef" in item
    }
    dashboard_env_from = {
        item["secretRef"]["name"]
        for item in manifests[("Deployment", "semantic-router-dashboard")]["spec"][
            "template"
        ]["spec"]["containers"][0]["envFrom"]
        if "secretRef" in item
    }
    assert plan.name in router_env_from
    assert plan.name not in dashboard_env_from

    # Host token unset: chart generates its release-scoped Secret.
    none_plan, _raw_generated, generated_manifests = _render_k8s_cli_values(
        tmp_path / "chart-generated",
        env_vars={},
    )
    assert none_plan is None
    assert ("Secret", "semantic-router-dashboard-management") in generated_manifests
    generated_ref = {"name": "semantic-router-dashboard-management", "key": "token"}
    for deployment_name in ("semantic-router", "semantic-router-dashboard"):
        container = generated_manifests[("Deployment", deployment_name)]["spec"][
            "template"
        ]["spec"]["containers"][0]
        env_by_name = {entry["name"]: entry for entry in container["env"]}
        assert (
            env_by_name[MANAGEMENT_CREDENTIAL_ENV]["valueFrom"]["secretKeyRef"]
            == generated_ref
        )

    # dashboard.managementApi.enabled=false: both workloads share the CLI Secret.
    opt_out_plan, _raw_opt_out, opt_out_manifests = _render_k8s_cli_values(
        tmp_path / "opt-out",
        env_vars={MANAGEMENT_CREDENTIAL_ENV: VALID_MANAGEMENT_TOKEN},
        profile_overrides={
            "dashboard": {"enabled": True, "managementApi": {"enabled": False}}
        },
    )
    assert opt_out_plan is not None
    assert ("Secret", "semantic-router-dashboard-management") not in opt_out_manifests
    dashboard_container = opt_out_manifests[
        ("Deployment", "semantic-router-dashboard")
    ]["spec"]["template"]["spec"]["containers"][0]
    dashboard_env = {entry["name"]: entry for entry in dashboard_container["env"]}
    assert dashboard_env[MANAGEMENT_CREDENTIAL_ENV]["valueFrom"]["secretKeyRef"] == {
        "name": opt_out_plan.name,
        "key": MANAGEMENT_CREDENTIAL_ENV,
    }


@pytest.mark.skipif(shutil.which("helm") is None, reason="helm is required")
def test_chart_default_management_api_disabled_renders_credential_for_both_workloads(
    tmp_path,
):
    plan, raw_manifest, manifests = _render_k8s_cli_values(
        tmp_path / "chart-default-opt-out",
        env_vars={
            MANAGEMENT_CREDENTIAL_ENV: VALID_MANAGEMENT_TOKEN,
            "HF_TOKEN": "hf-secret-canary",
        },
        chart_default_management_api_enabled=False,
    )
    assert plan is not None
    assert VALID_MANAGEMENT_TOKEN not in raw_manifest
    assert "hf-secret-canary" not in raw_manifest
    assert ("Secret", "semantic-router-dashboard-management") not in manifests

    router_container = manifests[("Deployment", "semantic-router")]["spec"]["template"][
        "spec"
    ]["containers"][0]
    router_env_from = {
        item["secretRef"]["name"]
        for item in router_container["envFrom"]
        if "secretRef" in item
    }
    assert plan.name in router_env_from

    dashboard_container = manifests[("Deployment", "semantic-router-dashboard")][
        "spec"
    ]["template"]["spec"]["containers"][0]
    dashboard_env = {entry["name"]: entry for entry in dashboard_container["env"]}
    assert dashboard_env[MANAGEMENT_CREDENTIAL_ENV]["valueFrom"]["secretKeyRef"] == {
        "name": plan.name,
        "key": MANAGEMENT_CREDENTIAL_ENV,
    }
    dashboard_env_from = {
        item["secretRef"]["name"]
        for item in dashboard_container["envFrom"]
        if "secretRef" in item
    }
    assert plan.name not in dashboard_env_from


@pytest.mark.skipif(shutil.which("helm") is None, reason="helm is required")
def test_profile_null_management_api_overrides_disabled_chart_default(tmp_path):
    profile_overrides = {"dashboard": {"enabled": True, "managementApi": None}}

    plan, raw_manifest, manifests = _render_k8s_cli_values(
        tmp_path / "null-override-with-token",
        env_vars={
            MANAGEMENT_CREDENTIAL_ENV: VALID_MANAGEMENT_TOKEN,
            "HF_TOKEN": "hf-secret-canary",
        },
        profile_overrides=copy.deepcopy(profile_overrides),
        chart_default_management_api_enabled=False,
    )
    assert plan is not None
    assert VALID_MANAGEMENT_TOKEN not in raw_manifest
    assert "hf-secret-canary" not in raw_manifest
    assert ("Secret", "semantic-router-dashboard-management") not in manifests
    assert (
        manifests[("ConfigMap", "semantic-router-config")]["metadata"]["annotations"][
            "semantic-router.vllm.ai/dashboard-management"
        ]
        == "true"
    )
    expected_ref = {"name": plan.name, "key": MANAGEMENT_CREDENTIAL_ENV}
    for deployment_name in ("semantic-router", "semantic-router-dashboard"):
        container = manifests[("Deployment", deployment_name)]["spec"]["template"][
            "spec"
        ]["containers"][0]
        env_by_name = {entry["name"]: entry for entry in container["env"]}
        assert (
            env_by_name[MANAGEMENT_CREDENTIAL_ENV]["valueFrom"]["secretKeyRef"]
            == expected_ref
        )
    router_env_from = {
        item["secretRef"]["name"]
        for item in manifests[("Deployment", "semantic-router")]["spec"]["template"][
            "spec"
        ]["containers"][0]["envFrom"]
        if "secretRef" in item
    }
    dashboard_env_from = {
        item["secretRef"]["name"]
        for item in manifests[("Deployment", "semantic-router-dashboard")]["spec"][
            "template"
        ]["spec"]["containers"][0]["envFrom"]
        if "secretRef" in item
    }
    assert plan.name in router_env_from
    assert plan.name not in dashboard_env_from

    none_plan, _raw_generated, generated_manifests = _render_k8s_cli_values(
        tmp_path / "null-override-without-token",
        env_vars={},
        profile_overrides=copy.deepcopy(profile_overrides),
        chart_default_management_api_enabled=False,
    )
    assert none_plan is None
    assert ("Secret", "semantic-router-dashboard-management") in generated_manifests
    assert (
        generated_manifests[("ConfigMap", "semantic-router-config")]["metadata"][
            "annotations"
        ]["semantic-router.vllm.ai/dashboard-management"]
        == "true"
    )
    generated_ref = {"name": "semantic-router-dashboard-management", "key": "token"}
    for deployment_name in ("semantic-router", "semantic-router-dashboard"):
        container = generated_manifests[("Deployment", deployment_name)]["spec"][
            "template"
        ]["spec"]["containers"][0]
        env_by_name = {entry["name"]: entry for entry in container["env"]}
        assert (
            env_by_name[MANAGEMENT_CREDENTIAL_ENV]["valueFrom"]["secretKeyRef"]
            == generated_ref
        )


@pytest.mark.skipif(shutil.which("helm") is None, reason="helm is required")
def test_profile_extra_env_overrides_null_chart_default_in_helm_render(tmp_path):
    profile_entry = {"name": "PROXY_OVERRIDE_ORIGIN", "value": "https://dashboard.test"}
    plan, _raw_manifest, manifests = _render_k8s_cli_values(
        tmp_path / "null-extra-env-override",
        env_vars={MANAGEMENT_CREDENTIAL_ENV: VALID_MANAGEMENT_TOKEN},
        profile_overrides={
            "dashboard": {"enabled": True, "extraEnv": [profile_entry]},
        },
        chart_default_dashboard_extra_env=None,
    )
    assert plan is not None
    dashboard_container = manifests[("Deployment", "semantic-router-dashboard")][
        "spec"
    ]["template"]["spec"]["containers"][0]
    dashboard_env = {entry["name"]: entry for entry in dashboard_container["env"]}
    assert dashboard_env["PROXY_OVERRIDE_ORIGIN"] == profile_entry
    assert dashboard_env[MANAGEMENT_CREDENTIAL_ENV]["valueFrom"]["secretKeyRef"] == {
        "name": plan.name,
        "key": MANAGEMENT_CREDENTIAL_ENV,
    }
