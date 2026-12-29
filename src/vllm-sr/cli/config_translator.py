"""Translate a vLLM-SR config.yaml into Helm values overrides.

The user-facing config format is the router's ``config.yaml``.  For the
Kubernetes deployment path, this module converts the relevant sections into a
Helm ``values.yaml`` compatible dictionary that can be written to a temporary
file and passed to ``helm upgrade --install -f <file>``.
"""

from __future__ import annotations

import copy
import os
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress

import yaml
from pydantic import ValidationError

from cli.consts import (
    PLATFORM_CUDA,
    PLATFORM_ROCM,
    VLLM_SR_CONTAINER_IMAGE_CUDA,
    VLLM_SR_CONTAINER_IMAGE_DEFAULT,
    VLLM_SR_CONTAINER_IMAGE_ROCM,
)
from cli.recipe_package import literal_credential_paths
from cli.runtime_env_names import (
    entrypoint_key_env_names,
    reject_listener_keys,
    runtime_env_name_is_allowed,
)
from cli.utils import get_logger, load_config

log = get_logger(__name__)

_PROFILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_ENV_NAME = re.compile(r"^[A-Z_][A-Z0-9_]*$")
_PURE_ENV_REFERENCE = re.compile(r"^\$\{[A-Z_][A-Z0-9_]*\}$")
_SENSITIVE_ENV_NAME = re.compile(
    r"(?:API_?KEY|ACCESS_?KEY|CLIENT_?SECRET|PASSWORD|SECRET|TOKEN|PRIVATE_?KEY)$",
    re.IGNORECASE,
)
_PROFILE_CONFIGMAP_CREDENTIAL_PATHS = (
    ("dependencies", "semanticCache", "redis", "password"),
    ("dependencies", "semanticCache", "milvus", "auth", "password"),
)


def translate_config_to_helm_values(
    config_file: str,
    *,
    config_document: dict[str, object] | None = None,
    source_config_file: str | None = None,
    image: str | None = None,
    pull_policy: str | None = None,
    enable_observability: bool | None = True,
    profile_values: dict | None = None,
    env_vars: dict[str, str] | None = None,
    env_secret_name: str | None = None,
    namespace: str | None = None,
    minimal: bool = False,
    readonly: bool = False,
    gateway: str | None = None,
    platform: str | None = None,
) -> dict:
    """Build a Helm values dict from the user's ``config.yaml``.

    The returned dict can be serialized to YAML and passed via ``-f`` to
    ``helm upgrade --install``.
    """
    user_config = (
        copy.deepcopy(config_document)
        if config_document is not None
        else load_config(config_file)
    )
    _validate_canonical_config(user_config)
    _validate_profile_configmap_credentials(profile_values)
    values: dict = {}

    if image:
        repository, tag = _split_image_reference(image)
        values["image"] = {"repository": repository, "tag": tag}

    if pull_policy:
        policy_map = {
            "always": "Always",
            "ifnotpresent": "IfNotPresent",
            "never": "Never",
        }
        mapped = policy_map.get(pull_policy.lower(), pull_policy)
        values.setdefault("image", {})["pullPolicy"] = mapped

    # None defers to the profile: only an explicit CLI choice overrides it.
    if enable_observability is not None:
        _translate_observability(enable_observability, values)

    if profile_values:
        values = _deep_merge(profile_values, values)

    if enable_observability is None:
        _default_observability(values)

    _apply_cli_deployment_overrides(
        values,
        namespace=namespace,
        minimal=minimal,
        readonly=readonly,
        image_overridden=image is not None,
    )
    _apply_gateway_and_platform(
        values,
        gateway=gateway,
        platform=platform,
        image_overridden=image is not None,
        config=user_config,
    )

    # The user-selected canonical config is authoritative over chart defaults and
    # profile data. Bind it after merging so it remains one atomic document.
    _translate_config_section(user_config, values)
    _translate_env_vars(
        env_vars,
        values,
        secret_name=env_secret_name,
        config_file=source_config_file or config_file,
    )

    return values


def write_helm_values_file(values: dict, dest_dir: str) -> str:
    """Write *values* to a caller-owned private directory and return its path."""
    os.makedirs(dest_dir, exist_ok=True)
    values_path = os.path.join(dest_dir, "values-override.yaml")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(values_path, flags, 0o600)
    try:
        os.set_inheritable(fd, False)
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fd = -1
            yaml.safe_dump(values, fh, default_flow_style=False)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        with suppress(FileNotFoundError):
            os.unlink(values_path)
        raise
    log.debug(f"Wrote Helm values override to {values_path}")
    return values_path


@contextmanager
def temporary_helm_values_file(values: dict) -> Iterator[str]:
    """Yield one private Helm values file and remove it on every exit path."""

    with tempfile.TemporaryDirectory(prefix="vllm-sr-helm-") as dest_dir:
        yield write_helm_values_file(values, dest_dir)


def load_profile_values(profile: str | None, chart_dir: str) -> dict | None:
    """Load a named profile values file (``values-dev.yaml``, etc.)."""
    if not profile:
        return None
    if _PROFILE_NAME.fullmatch(profile) is None:
        raise ValueError(
            "Kubernetes profile names may contain letters, digits, _ and -"
        )
    profile_file = os.path.join(chart_dir, f"values-{profile}.yaml")
    if not os.path.exists(profile_file):
        raise FileNotFoundError(
            f"Kubernetes profile values file not found: {profile_file}"
        )
    return load_config(profile_file)


def _translate_config_section(user_config: dict, values: dict) -> None:
    """Bind one complete canonical config without Helm default-map coalescing."""

    # A CLI deployment is atomic: profile ``config`` is ignored by the chart once
    # configOverride is present, so do not persist stale or secret-bearing bytes in
    # the Helm release values either.
    values.pop("config", None)
    values["configOverride"] = copy.deepcopy(user_config)


def _validate_canonical_config(user_config: object) -> None:
    """Reject invalid or plaintext-secret config before any cluster mutation."""

    if not isinstance(user_config, dict) or not user_config:
        raise ValueError("Kubernetes Router config must be a non-empty mapping")
    listeners = user_config.get("listeners")
    if isinstance(listeners, list):
        for index, listener in enumerate(listeners):
            reject_listener_keys(listener, f"config.listeners[{index}]")
    _validate_entrypoint_client_auth(user_config.get("entrypoints"))
    config_bytes = yaml.safe_dump(user_config).encode("utf-8")
    credential_paths = literal_credential_paths(
        config_bytes,
        environment_name_is_allowed=runtime_env_name_is_allowed,
    )
    if credential_paths:
        raise ValueError(
            f"Kubernetes Router credential config.{credential_paths[0]} must use an "
            "uppercase, non-reserved environment reference such as ${CREDENTIAL_ENV}"
        )


def _validate_entrypoint_client_auth(entrypoints: object) -> None:
    if not isinstance(entrypoints, list):
        return
    from cli.models import EntrypointClientAuth  # noqa: PLC0415

    for index, entrypoint in enumerate(entrypoints):
        if not isinstance(entrypoint, dict) or "client_auth" not in entrypoint:
            continue
        auth = entrypoint["client_auth"]
        try:
            EntrypointClientAuth.model_validate(auth)
        except ValidationError:
            raise ValueError(
                f"config.entrypoints[{index}].client_auth must declare bearer_api_key "
                "and distinct environment variable names in api_key_envs"
            ) from None


def _validate_profile_configmap_credentials(profile_values: object) -> None:
    """Reject profile credentials the chart copies into the Router ConfigMap."""

    if profile_values is None:
        return
    if not isinstance(profile_values, dict):
        raise ValueError("Helm profile values must be a mapping")
    bound_secret_names = _profile_secret_reference_names(profile_values)
    for path in _PROFILE_CONFIGMAP_CREDENTIAL_PATHS:
        value = _nested_value(profile_values, path)
        if value in (None, ""):
            continue
        match = _PURE_ENV_REFERENCE.fullmatch(value) if isinstance(value, str) else None
        environment_name = value[2:-1] if match is not None else None
        if environment_name is None or not runtime_env_name_is_allowed(
            environment_name
        ):
            raise ValueError(
                f"Helm profile credential {'.'.join(path)} must use an "
                "uppercase, non-reserved environment reference such as "
                "${CREDENTIAL_ENV}"
            )
        if environment_name not in bound_secret_names:
            raise ValueError(
                f"Helm profile credential {'.'.join(path)} must bind "
                f"{environment_name} through env or extraEnv Secret secretKeyRef"
            )


def _profile_secret_reference_names(profile_values: dict[object, object]) -> set[str]:
    """Collect Router env names bound to external Kubernetes Secrets."""

    names: set[str] = set()
    for field in ("env", "extraEnv"):
        configured = profile_values.get(field, [])
        if not isinstance(configured, list):
            continue
        for entry in configured:
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                continue
            value_from = entry.get("valueFrom")
            secret_ref = (
                value_from.get("secretKeyRef") if isinstance(value_from, dict) else None
            )
            if (
                "value" not in entry
                and isinstance(secret_ref, dict)
                and isinstance(secret_ref.get("name"), str)
                and secret_ref["name"]
                and isinstance(secret_ref.get("key"), str)
                and secret_ref["key"]
            ):
                names.add(entry["name"])
    return names


def _nested_value(document: dict[object, object], path: tuple[str, ...]) -> object:
    value: object = document
    for part in path:
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _apply_cli_deployment_overrides(
    values: dict,
    *,
    namespace: str | None,
    minimal: bool,
    readonly: bool,
    image_overridden: bool,
) -> None:
    """Make explicit CLI deployment flags authoritative over profile defaults."""

    if namespace is not None or image_overridden:
        configured_global = values.get("global", {})
        if not isinstance(configured_global, dict):
            raise ValueError("Helm global values must be a mapping")
        global_values = dict(configured_global)
        if namespace is not None:
            global_values["namespace"] = namespace
        if image_overridden:
            global_values["imageRegistry"] = ""
        values["global"] = global_values

    if minimal or readonly:
        configured_dashboard = values.get("dashboard", {})
        if not isinstance(configured_dashboard, dict):
            raise ValueError("Helm dashboard values must be a mapping")
        dashboard_values = dict(configured_dashboard)
        if minimal:
            dashboard_values["enabled"] = False
        elif readonly:
            dashboard_values["readonly"] = True
        values["dashboard"] = dashboard_values


# The image and the GPU resource each GPU --platform selects on Kubernetes.
PLATFORM_HELM_VALUES = {
    PLATFORM_ROCM: (VLLM_SR_CONTAINER_IMAGE_ROCM, "amd.com/gpu"),
    PLATFORM_CUDA: (VLLM_SR_CONTAINER_IMAGE_CUDA, "nvidia.com/gpu"),
}
PLATFORM_CPU = "cpu"


def _apply_gateway_and_platform(
    values: dict,
    *,
    gateway: str | None,
    platform: str | None,
    image_overridden: bool,
    config: dict | None = None,
) -> None:
    """Bind the chart's gateway mode, and a platform's image and GPU request."""

    if gateway is not None:
        values["gateway"] = {**_mapping(values, "gateway"), "mode": gateway}
    platform = (platform or "").strip().lower()
    if platform == PLATFORM_CPU:
        if not image_overridden:
            _replace_platform_image(values, None)
        _bind_platform_gpu(values, None)
        return
    selected = PLATFORM_HELM_VALUES.get(platform)
    if selected is None:
        return
    image, resource = selected
    if not image_overridden:
        _replace_platform_image(values, image)
    deployments = (((config or {}).get("global") or {}).get("model_catalog") or {}).get(
        "deployments"
    ) or {}
    count = 1
    for deployment in deployments.values():
        if deployment.get("provider") != "model_runtime":
            continue
        for placement in deployment.get("replicas") or [deployment]:
            if placement.get("endpoint"):
                continue
            for device in (placement.get("device") or "auto").split(","):
                if device.startswith(platform + ":"):
                    count = max(count, int(device.split(":", 1)[1]) + 1)
    _bind_platform_gpu(values, (resource, count))


def _replace_platform_image(values: dict, image: str | None) -> None:
    """Select the platform's Router image; ``None`` selects the CPU image.

    A GPU platform always uses its own build. The CPU platform keeps a profile's
    own repository, such as a mirror, and only replaces a GPU platform build:
    ``<prefix>/vllm-sr-cuda`` becomes ``<prefix>/vllm-sr`` in the same registry
    path, so a mirrored GPU build selects the mirror's CPU build.
    """

    configured = _mapping(values, "image")
    if image is None:
        repository = configured.get("repository")
        if not isinstance(repository, str):
            return
        prefix, _slash, name = repository.rpartition("/")
        gpu_names = {
            _split_image_reference(gpu_image)[0].rpartition("/")[2]
            for gpu_image, _resource in PLATFORM_HELM_VALUES.values()
        }
        if name not in gpu_names:
            return
        cpu_name = _split_image_reference(VLLM_SR_CONTAINER_IMAGE_DEFAULT)[0]
        cpu_name = cpu_name.rpartition("/")[2]
        configured["repository"] = f"{prefix}/{cpu_name}" if prefix else cpu_name
        values["image"] = configured
        return
    configured["repository"] = _split_image_reference(image)[0]
    values["image"] = configured


def _bind_platform_gpu(values: dict, gpu: tuple[str, int] | None) -> None:
    """Request the platform's GPU and drop any other platform's GPU resource.

    A Helm profile written for one platform must not carry its GPU request into
    another: the Pod would wait for a device the selected platform does not
    provide. ``None`` selects the CPU platform, which requests no GPU. Resources
    other than the platform GPUs are kept as configured.
    """

    if gpu is None and "resources" not in values:
        return
    other_gpus = {
        resource
        for _image, resource in PLATFORM_HELM_VALUES.values()
        if gpu is None or resource != gpu[0]
    }
    resources = _mapping(values, "resources")
    configured_limit = (
        int(_mapping(resources, "limits").get(gpu[0], 0)) if gpu is not None else 0
    )
    for field in ("limits", "requests"):
        if gpu is None and field not in resources:
            continue
        bound = {
            name: quantity
            for name, quantity in _mapping(resources, field).items()
            if name not in other_gpus
        }
        if gpu is not None:
            bound[gpu[0]] = max(gpu[1], configured_limit)
        resources[field] = bound
    values["resources"] = resources


def _mapping(values: dict, key: str) -> dict:
    configured = values.get(key, {})
    if not isinstance(configured, dict):
        raise ValueError(f"Helm {key} values must be a mapping")
    return dict(configured)


def _split_image_reference(image: str) -> tuple[str, str]:
    """Split a tag-based image reference without confusing registry ports."""

    if not image or image != image.strip() or any(char.isspace() for char in image):
        raise ValueError(
            "Kubernetes image references must be non-empty and whitespace-free"
        )
    if "@" in image:
        raise ValueError(
            "Kubernetes digest image references are not supported by this chart; "
            "select a tagged image through --image or a Helm profile"
        )

    last_slash = image.rfind("/")
    last_colon = image.rfind(":")
    if last_colon > last_slash:
        repository = image[:last_colon]
        tag = image[last_colon + 1 :]
        if not repository or not tag:
            raise ValueError("Kubernetes image references must use repository[:tag]")
        return repository, tag
    return image, "latest"


def _translate_env_vars(
    env_vars: dict[str, str] | None,
    values: dict,
    secret_name: str | None = None,
    config_file: str | None = None,
) -> None:
    """Map non-sensitive env vars into ``env:`` and wire a secret via ``envFromSecrets:``."""
    from cli.commands.runtime_support import sensitive_env_names  # noqa: PLC0415

    sensitive_names = (
        sensitive_env_names(config_file)
        | _environment_reference_names(values)
        | entrypoint_key_env_names(values.get("configOverride"))
    )
    env_list = _validated_env_entries(values.get("env", []), "env", sensitive_names)
    extra_env = _validated_env_entries(
        values.get("extraEnv", []), "extraEnv", sensitive_names
    )
    dashboard = values.get("dashboard", {})
    if not isinstance(dashboard, dict):
        raise ValueError("Helm dashboard values must be a mapping")
    _validated_env_entries(
        dashboard.get("extraEnv", []), "dashboard.extraEnv", sensitive_names
    )

    if env_vars:
        existing_names = {e["name"] for e in (*env_list, *extra_env)}
        # The chart renders this profile value as HF_ENDPOINT itself. Do not
        # also generate an entry from the host environment.
        model_download = values.get("modelDownload")
        if isinstance(model_download, dict) and model_download.get("hfEndpoint"):
            existing_names.add("HF_ENDPOINT")
        for name, value in sorted(env_vars.items()):
            if name in sensitive_names or name in existing_names:
                continue
            env_list.append({"name": name, "value": value})
    if env_list:
        values["env"] = env_list

    if secret_name:
        configured_secrets = values.get("envFromSecrets", [])
        if not isinstance(configured_secrets, list):
            raise ValueError("Helm envFromSecrets must be a list")
        secret_names = list(configured_secrets)
        if not all(isinstance(name, str) and name for name in secret_names):
            raise ValueError("Helm envFromSecrets entries must be non-empty strings")
        if secret_name not in secret_names:
            secret_names.append(secret_name)
        values["envFromSecrets"] = secret_names


def _validated_env_entries(
    configured: object, field: str, sensitive_names: set[str]
) -> list[dict[str, object]]:
    """Copy EnvVar entries and reject plaintext sensitive overrides."""

    if not isinstance(configured, list):
        raise ValueError(f"Helm {field} must be a list")
    entries: list[dict[str, object]] = []
    for configured_entry in configured:
        if not isinstance(configured_entry, dict) or not isinstance(
            configured_entry.get("name"), str
        ):
            raise ValueError(f"Helm {field} entries must be mappings with a name")
        entry = dict(configured_entry)
        name = entry["name"]
        if name in sensitive_names or _SENSITIVE_ENV_NAME.search(name):
            value_from = entry.get("valueFrom")
            secret_ref = (
                value_from.get("secretKeyRef") if isinstance(value_from, dict) else None
            )
            if "value" in entry or not (
                isinstance(secret_ref, dict)
                and isinstance(secret_ref.get("name"), str)
                and secret_ref["name"]
                and isinstance(secret_ref.get("key"), str)
                and secret_ref["key"]
            ):
                raise ValueError(
                    f"Helm {field} environment variable {name} must use a Secret "
                    "secretKeyRef, not a plaintext value"
                )
        entries.append(entry)
    return entries


def _router_environment_reference_names(
    value: str,
    *,
    include_defaulted: bool = True,
) -> set[str]:
    """Extract environment references using the Router's expansion rules."""

    names: set[str] = set()
    index = 0

    while index < len(value):
        if value[index] != "$":
            index += 1
            continue

        if index + 1 >= len(value):
            index += 1
            continue

        # $$ represents a literal dollar sign.
        if value[index + 1] == "$":
            index += 2
            continue

        # Braced references: ${NAME}, ${NAME:-default}, ${NAME-default}.
        if value[index + 1] == "{":
            closing = value.find("}", index + 2)

            if closing < 0:
                index += 1
                continue

            inner = value[index + 2 : closing]
            name, separator, default_value = inner.partition("-")

            if separator and name.endswith(":"):
                name = name[:-1]

            has_usable_default = bool(separator and default_value)
            if _ENV_NAME.fullmatch(name) and (
                include_defaulted or not has_usable_default
            ):
                names.add(name)

            index = closing + 1
            continue

        # Unbraced references: $NAME.
        end = index + 1
        while end < len(value):
            char = value[end]
            if not (
                char == "_"
                or "A" <= char <= "Z"
                or "a" <= char <= "z"
                or "0" <= char <= "9"
            ):
                break
            end += 1

        name = value[index + 1 : end]

        if _ENV_NAME.fullmatch(name):
            names.add(name)

        index = end

    return names


def _environment_reference_names(
    value: object,
    *,
    include_defaulted: bool = True,
) -> set[str]:
    """Collect Router environment references from in-memory Helm values."""

    names: set[str] = set()
    pending = [value]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            api_key_env = node.get("api_key_env")
            if isinstance(api_key_env, str) and api_key_env.strip():
                names.add(api_key_env.strip())
            pending.extend(node.values())
        elif isinstance(node, list):
            pending.extend(node)
        elif isinstance(node, str):
            names.update(
                _router_environment_reference_names(
                    node,
                    include_defaulted=include_defaulted,
                )
            )
    return names


def _default_observability(values: dict) -> None:
    """Enable the observability flags the profile left unset."""
    deps = values.setdefault("dependencies", {}).setdefault("observability", {})
    for name in ("jaeger", "prometheus", "grafana"):
        deps.setdefault(name, {}).setdefault("enabled", True)


def _translate_observability(enable: bool, values: dict) -> None:
    """Toggle the observability dependency flags."""
    deps = values.setdefault("dependencies", {}).setdefault("observability", {})
    deps.setdefault("jaeger", {})["enabled"] = enable
    deps.setdefault("prometheus", {})["enabled"] = enable
    deps.setdefault("grafana", {})["enabled"] = enable


def _deep_merge(base: dict, overrides: dict) -> dict:
    """Recursively merge *overrides* into a copy of *base*."""
    merged = dict(base)
    for key, value in overrides.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged
