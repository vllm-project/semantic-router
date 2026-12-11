"""Envoy configuration generator for vLLM Semantic Router."""

import os
import re
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from cli.catalog_provider_projection import project_provider_models_for_envoy
from cli.config_contract import iter_routing_profiles
from cli.consts import DEFAULT_LISTENER_PORT
from cli.durations import envoy_duration
from cli.envoy_backend_pool import (
    default_backend_ca_file,
    is_ip_address,
    project_envoy_backend_group,
)
from cli.models import Model, ProviderReliability, UserConfig
from cli.runtime_env_names import expand_router_references
from cli.utils import get_logger

log = get_logger(__name__)

ENVOY_CONTAINER_LISTENER_ADDRESS_ENV = "VLLM_SR_ENVOY_CONTAINER_LISTENER_ADDRESS"


def _model_cluster_id(model_name: str) -> str:
    """Encode a model alias into a stable, injective Envoy resource identity.

    Escape UTF-8 bytes, including the escape marker, so punctuation aliases
    cannot collapse into the same cluster. The prefix separates model resources
    from the fixed infrastructure clusters in the template.
    """
    return "model_" + "".join(
        chr(byte) if chr(byte).isascii() and chr(byte).isalnum() else f"_{byte:02x}"
        for byte in model_name.encode("utf-8")
    )


_RELIABILITY_DURATIONS = (
    "base_ejection_time",
    "health_check_interval",
    "health_check_timeout",
    "connect_timeout",
    "total_timeout",
    "idle_timeout",
    "per_try_timeout",
    "retry_back_off_base",
    "retry_back_off_max",
    "retry_after_max",
)


def _envoy_reliability(model: Model) -> dict:
    """Project a model's reliability block onto the template's inputs.

    Durations take the seconds form Envoy requires, and the retries are the
    ones the Router applies, the default ones included. A field only the
    native gateway can honor fails the render instead of being dropped
    silently.
    """

    block = model.reliability or ProviderReliability()
    reliability = block.model_dump()
    reliability["retry_count"] = block.retries()
    if reliability.get("first_byte_timeout"):
        raise ValueError(
            f"providers.models[{model.name!r}].reliability.first_byte_timeout is "
            "honored only in standalone mode; Envoy has no first-byte timeout. "
            "Serve with --gateway standalone, or remove it (per_try_timeout bounds "
            "each try) to serve with --gateway extproc."
        )
    for field in _RELIABILITY_DURATIONS:
        if reliability.get(field):
            reliability[field] = envoy_duration(reliability[field])
    return reliability


def _check_decision_reliability(user_config: UserConfig) -> None:
    """Reject a decision reliability field Envoy cannot apply to one request,
    instead of letting Envoy drop it silently.

    The Router sends the other fields to Envoy's router as per-request
    headers, which the template's ext_proc filter always allows.
    """

    scopes = [
        (f"recipes[{name!r}]", recipe.decisions)
        for name, recipe in iter_routing_profiles(user_config)
    ]
    for scope, decisions in scopes:
        for decision in decisions:
            if decision.reliability is None:
                continue
            native_only = decision.reliability.native_only_fields()
            if native_only:
                fields = ", ".join(f"reliability.{field}" for field in native_only)
                raise ValueError(
                    f"{scope}.decisions[{decision.name!r}]: {fields} is honored only "
                    "in standalone mode; Envoy cannot apply it to a single request. "
                    "Serve with --gateway standalone, or remove it to serve with "
                    "--gateway extproc."
                )


_DEFAULT_IDENTITY_HEADERS = (
    "x-authz-user-id",
    "x-authz-user-groups",
    "x-authz-team-id",
    "x-authz-tenant-id",
)
_HEADER_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_LISTENER_HEADER = "x-vsr-listener"


def _refuse_listener_header(setting: str, name: str) -> None:
    """Refuse a configured header that is the one the listener is named in.

    The Envoy listener names itself to the Router in x-vsr-listener, and the
    Router applies that listener's apis. The listener removes a client's copy
    of a configured header after it sets that one, which would take the apis
    off every request.
    """
    if name == _LISTENER_HEADER:
        raise ValueError(
            f"{setting} {name!r} is reserved: the Envoy listener names itself "
            "to the Router in that header; name a header the authenticator sets"
        )


def _identity_headers(user_config: UserConfig) -> list[str]:
    """Name the headers that carry a caller's identity.

    They are the x-authz-* set and the names global.services.authz.identity
    reads the user and groups from. Only an authenticating proxy in front of a
    listener that trusts them may set them, and no provider receives them.
    """

    global_config = user_config.global_ if isinstance(user_config.global_, dict) else {}
    services = global_config.get("services")
    authz = services.get("authz") if isinstance(services, dict) else None
    identity = authz.get("identity") if isinstance(authz, dict) else None
    names = list(_DEFAULT_IDENTITY_HEADERS)
    for field in ("user_id_header", "user_groups_header"):
        value = identity.get(field) if isinstance(identity, dict) else None
        if value is None or not str(value).strip():
            continue
        name = str(value).strip().lower()
        if not _HEADER_NAME_PATTERN.match(name):
            raise ValueError(
                f"global.services.authz.identity.{field} {value!r} is not a "
                "header name the Envoy listener can remove"
            )
        _refuse_listener_header(f"global.services.authz.identity.{field}", name)
        if name not in names:
            names.append(name)
    return names


def _trusts_identity_headers(listener) -> bool:
    """Report whether a listener keeps the identity headers clients send."""

    identity = getattr(listener, "identity", None)
    if identity is None:
        return False
    if identity.trusted_peers:
        raise ValueError(
            f"listener '{listener.name}': identity.trusted_peers is checked in "
            "standalone mode, and the --gateway extproc Envoy listener does not "
            "check the peer address; serve with --gateway standalone, or keep "
            "identity.trust_headers alone behind a proxy that removes the "
            "identity headers clients send"
        )
    return bool(identity.trust_headers)


def _route_request_headers(endpoint: dict) -> list[dict[str, str]]:
    headers: dict[str, str] = {}
    for key, value in (endpoint.get("extra_headers") or {}).items():
        if key and value is not None:
            headers[str(key)] = str(value)
    return [{"key": key, "value": value} for key, value in sorted(headers.items())]


DEFAULT_DELEGATED_CREDENTIAL_HEADER = "x-vsr-delegated-credential"


def _delegated_credential_headers(user_config: UserConfig) -> list[str]:
    """Name the delegated credential headers Envoy strips ahead of ext_proc.

    The credential is an authenticator output, never a client input. The
    default name is always stripped; a configured
    global.services.authz.delegated_credential.header is stripped too.
    """
    configured = None
    services = (user_config.global_ or {}).get("services")
    authz = services.get("authz") if isinstance(services, dict) else None
    credential = authz.get("delegated_credential") if isinstance(authz, dict) else None
    if isinstance(credential, dict):
        configured = credential.get("header")
    names = [DEFAULT_DELEGATED_CREDENTIAL_HEADER]
    if isinstance(configured, str) and configured.strip():
        header = configured.strip().lower()
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", header):
            raise ValueError(
                "global.services.authz.delegated_credential.header must be a "
                f"plain header name, got {configured!r}"
            )
        _refuse_listener_header(
            "global.services.authz.delegated_credential.header", header
        )
        if header not in names:
            names.append(header)
    return names


def _envoy_listener_keys(listener) -> list[str]:
    """The keys Envoy's listener accepts. Envoy expands no reference, so each
    key is read here as the Router reads it; a key that reads the environment
    and expands to nothing stops the render."""

    if listener.api_key_files:
        raise ValueError(
            f"listener '{listener.name}': api_key_files is read in standalone "
            "mode, and the --gateway extproc Envoy listener holds its keys in its "
            'own configuration; write them in api_keys, as "${NAME}" references '
            "to the environment"
        )
    keys = []
    for index, key in enumerate(listener.api_keys or []):
        names: list[str] = []

        def lookup(name: str, names=names) -> str | None:
            names.append(name)
            return os.environ.get(name)

        value = expand_router_references(key, lookup)
        if names and not value:
            raise ValueError(
                f"listener '{listener.name}': api_keys[{index}] reads "
                f"{', '.join(names)} and expands to an empty key"
            )
        keys.append(value)
    return keys


def generate_envoy_config_from_user_config(
    user_config: UserConfig,
    output_file: str,
    template_file: str | None = None,
    template_root: str | None = None,
    *,
    log_summary: bool = True,
) -> Path:
    """
    Generate Envoy configuration from user config.

    Args:
        user_config: Parsed user configuration
        output_file: Output file path for Envoy config
        template_file: Path to Envoy template (optional)
        template_root: Template root directory (optional)
        log_summary: Emit the human-readable generation summary. Machine-readable
            callers disable this so their output streams remain valid documents.

    Returns:
        Path: Path to generated Envoy config
    """
    # Default template paths - templates are now in cli/templates/
    if template_file is None:
        template_file = os.getenv("ENVOY_TEMPLATE_FILE", "envoy.template.yaml")
    if template_root is None:
        # Default to templates directory in cli package
        cli_dir = Path(__file__).parent  # cli/config_generator.py -> cli/
        default_template_root = cli_dir / "templates"
        template_root = os.getenv("TEMPLATE_ROOT", str(default_template_root))

    if log_summary:
        log.info("Generating Envoy config...")

    # Extract all listeners
    listeners = []
    if user_config.listeners:
        for listener in user_config.listeners:
            if getattr(listener, "tls", None) is not None:
                raise ValueError(
                    f"listener '{listener.name}': tls is served in standalone "
                    "mode, and --gateway extproc does not terminate TLS; serve "
                    "with --gateway standalone or remove tls from the listener"
                )
            restricted = [
                name
                for name, entry in (listener.apis or {}).items()
                if name != "systemone" and entry.models is not None
            ]
            if restricted:
                raise ValueError(
                    f"listener '{listener.name}': apis.{restricted[0]}.models is "
                    "enforced in standalone mode, and the --gateway extproc Envoy "
                    "listener does not enforce it; serve with --gateway standalone "
                    "or remove models from the listener's apis"
                )
            if "systemone" in (listener.apis or {}):
                raise ValueError(
                    f"listener '{listener.name}': apis.systemone is served in "
                    "standalone mode, and the --gateway extproc Envoy listener "
                    "does not serve the System One API; serve with --gateway "
                    "standalone or remove systemone from the listener's apis"
                )
            listeners.append(
                {
                    "name": listener.name,
                    "address": os.getenv(
                        ENVOY_CONTAINER_LISTENER_ADDRESS_ENV, listener.address
                    ),
                    "port": listener.port,
                    "timeout": envoy_duration(listener.timeout or "300s"),
                    "api_keys": _envoy_listener_keys(listener),
                    "trust_identity_headers": _trusts_identity_headers(listener),
                    # The Router's config has this listener, so Envoy names it
                    # in x-vsr-listener and the Router applies its apis.
                    "known_to_router": True,
                }
            )
    else:
        # Default listener if none configured
        listeners.append(
            {
                "name": "listener_0",
                "address": "0.0.0.0",
                "port": DEFAULT_LISTENER_PORT,
                "timeout": "300s",
                "api_keys": [],
                "trust_identity_headers": False,
            }
        )

    # Extract models and their endpoints
    # Group endpoints by model for cluster creation
    models = []
    default_ca_file = default_backend_ca_file(user_config)
    for model in project_provider_models_for_envoy(user_config):
        backend_group = project_envoy_backend_group(model, default_ca_file)
        endpoints = list(backend_group.endpoints)
        has_https = backend_group.has_https
        uses_dns = backend_group.uses_dns

        if not endpoints:
            continue

        cluster_name = _model_cluster_id(model.name)

        # Determine cluster type based on whether endpoints use domain names
        # Domain names → LOGICAL_DNS, IP addresses → STATIC
        cluster_type = (
            "STRICT_DNS"
            if uses_dns and len(endpoints) > 1
            else "LOGICAL_DNS" if uses_dns else "STATIC"
        )

        # Determine path prefix - use the first endpoint's path if all endpoints have the same path
        path_prefix = ""
        route_request_headers = []
        if endpoints:
            first_path = endpoints[0].get("path", "")
            if first_path:
                path_prefix = first_path
            route_request_headers = _route_request_headers(endpoints[0])

        auto_host_rewrite = (
            len({endpoint["host_authority"] for endpoint in endpoints}) > 1
        )

        models.append(
            {
                "name": model.name,
                "cluster_name": cluster_name,
                "endpoints": endpoints,
                "cluster_type": cluster_type,
                "has_https": has_https,
                "tls": backend_group.tls,
                "path_prefix": path_prefix,
                "route_request_headers": route_request_headers,
                "auto_host_rewrite": auto_host_rewrite,
                "reliability": _envoy_reliability(model),
            }
        )

    extproc_host = os.getenv("ENVOY_EXTPROC_ADDRESS", "127.0.0.1")
    router_api_host = os.getenv("ENVOY_ROUTER_API_ADDRESS", "127.0.0.1")
    extproc_host_is_domain = not is_ip_address(extproc_host)
    router_api_host_is_domain = not is_ip_address(router_api_host)

    # Prepare template data
    template_data = {
        "listeners": listeners,
        "identity_headers": _identity_headers(user_config),
        "extproc_host": extproc_host,
        "extproc_port": 50051,
        "extproc_cluster_type": "LOGICAL_DNS" if extproc_host_is_domain else "STATIC",
        "extproc_host_is_domain": extproc_host_is_domain,
        "router_api_host": router_api_host,
        "router_api_port": 8080,
        "router_api_cluster_type": (
            "LOGICAL_DNS" if router_api_host_is_domain else "STATIC"
        ),
        "router_api_host_is_domain": router_api_host_is_domain,
        "models": models,
        "delegated_credential_headers": _delegated_credential_headers(user_config),
        "use_original_dst": False,  # Use static clusters for now
    }
    _check_decision_reliability(user_config)

    if log_summary:
        log.info("  Listeners:")
        for listener in listeners:
            log.info(
                f"    - {listener['name']}: {listener['address']}:{listener['port']}"
            )
        log.info(f"  Found {len(models)} vLLM model(s):")
        for model in models:
            log.info(f"    - {model['name']} (cluster: {model['cluster_name']})")
            for ep in model["endpoints"]:
                log.info(
                    f"        - {ep['name']}: {ep['address']}:{ep['port']} "
                    f"(weight: {ep['weight']})"
                )
    # Check if template exists
    template_path = Path(template_root) / template_file
    if not template_path.exists():
        log.warning(f"Template not found: {template_path}")
        log.warning("Skipping Envoy config generation")
        log.warning("To generate Envoy config, provide envoy.template.yaml")
        return None

    # Render template
    try:
        env = Environment(loader=FileSystemLoader(template_root))
        template = env.get_template(template_file)
        rendered = template.render(template_data)
    except Exception as e:
        log.error(f"Failed to render template: {e}")
        raise

    # Ensure output directory exists
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Write output
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(rendered)
        if log_summary:
            log.info(f"Generated Envoy config: {output_path}")
    except Exception as e:
        log.error(f"Failed to write Envoy config: {e}")
        raise

    return output_path


if __name__ == "__main__":
    """Entry point when run as: python -m cli.config_generator"""
    import sys

    from cli.parser import parse_user_config

    minimum_args = 3
    if len(sys.argv) < minimum_args:
        print("Usage: python -m cli.config_generator <config.yaml> <output_envoy.yaml>")
        print("  Generates Envoy configuration from user config.yaml")
        sys.exit(1)

    config_file = sys.argv[1]
    output_file = sys.argv[2]

    try:
        # Parse user config
        user_config = parse_user_config(config_file)

        # Generate Envoy config from user config
        generate_envoy_config_from_user_config(user_config, output_file)

        log.info(f"Envoy configuration generated: {output_file}")
    except Exception as e:
        log.error(f"Config generation failed: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
