"""Management-listener contract for the local split container stack."""

from collections.abc import Iterable, Mapping

from cli.consts import DEFAULT_METRICS_PORT, DEFAULT_ROUTER_PORT
from cli.models import UserConfig
from cli.parser import parse_user_config
from cli.runtime_management_config import ROUTER_MANAGEMENT_PORT_PATH
from cli.runtime_stack import RuntimeStackLayout

_MAX_PORT = 65_535
_ROUTER_SERVICE_PORTS = frozenset({DEFAULT_ROUTER_PORT, DEFAULT_METRICS_PORT})

# This command is stored in the container, so its process-local port record is
# refreshed on restart and recipe replacement, including with older images.
_ROUTER_MANAGEMENT_STARTUP_SCRIPT = """
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/app")
import yaml
from cli.runtime_management_config import _configured_management_port

record = Path(sys.argv[2])
temporary = None
try:
    record.unlink(missing_ok=True)
    with open(sys.argv[1], encoding="utf-8") as handle:
        document = yaml.safe_load(handle) or {}
    if not isinstance(document, dict):
        raise ValueError("configuration must be a mapping")
    port = _configured_management_port(document)
    with tempfile.NamedTemporaryFile(mode="w", dir=record.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(str(port) + "\\n")
    os.replace(temporary, record)
except (OSError, ValueError, yaml.YAMLError):
    if temporary is not None:
        temporary.unlink(missing_ok=True)
    sys.exit("Unable to record the Router management port")
os.execv(sys.argv[3], sys.argv[3:])
""".strip()


def router_management_entrypoint(
    service_entrypoint: str, service_args: list[str]
) -> tuple[str, list[str]]:
    """Record the startup port outside the mutable, mounted runtime config."""

    return "python3", [
        "-c",
        _ROUTER_MANAGEMENT_STARTUP_SCRIPT,
        service_args[0],
        ROUTER_MANAGEMENT_PORT_PATH,
        service_entrypoint,
        *service_args,
    ]


def _managed_management_listener(
    config_path: str, stack_layout: RuntimeStackLayout
) -> dict[str, int | str]:
    return resolve_managed_management_listener(
        parse_user_config(config_path), stack_layout
    )


def resolve_managed_management_listener(
    config: UserConfig, stack_layout: RuntimeStackLayout
) -> dict[str, int | str]:
    """Resolve the management listener contract for the split Docker stack."""

    management = _management_api_config(config)
    bind_address, port = _management_endpoint(management)
    _validate_management_access(management)
    _validate_management_endpoint(bind_address, port)
    host_port = stack_layout.host_port(port, name="management API host port")
    return {
        "bind_address": bind_address,
        "port": port,
        "host_port": host_port,
    }


def reject_listener_on_management_port(
    management_port: int,
    listeners: Iterable[Mapping],
    stack_layout: RuntimeStackLayout,
) -> None:
    """Refuse a listener that would publish on the management API's host port."""

    management_host_port = stack_layout.host_port(
        management_port, name="management API host port"
    )
    listener_host_ports = {
        stack_layout.host_port(
            listener["port"],
            name=f"listener {listener.get('name', 'unknown')} host port",
        )
        for listener in listeners
        if listener.get("port")
    }
    if management_host_port in listener_host_ports:
        raise ValueError("management API host port conflicts with a listener host port")


def _management_api_config(config: UserConfig) -> dict | None:
    global_config = config.global_ or {}
    services = global_config.get("services")
    if services is None:
        return None
    elif not isinstance(services, dict):
        raise ValueError("global.services must be a mapping")
    management = services.get("management_api")
    if management is not None and not isinstance(management, dict):
        raise ValueError("global.services.management_api must be a mapping")
    return management


def _management_endpoint(management: dict | None) -> tuple[str, int]:
    # Normal CLI realization materializes this local default. Retain the same
    # fallback for focused callers that invoke container_start directly.
    if management is None:
        return "0.0.0.0", 8080
    bind_address = str(management.get("bind_address") or "127.0.0.1").strip()
    raw_port = management.get("port", 8080)
    if isinstance(raw_port, bool) or not isinstance(raw_port, int):
        raise ValueError("management API port must be an integer")
    return bind_address, raw_port


def _validate_management_access(management: dict | None) -> None:
    management_config = management or {}
    remote_exposure = management_config.get("remote_exposure", False)
    if not isinstance(remote_exposure, bool):
        raise ValueError("management API remote_exposure must be a boolean")
    auth = management_config.get("auth", {})
    if not isinstance(auth, dict):
        raise ValueError("global.services.management_api.auth must be a mapping")
    auth_mode = str(auth.get("mode") or "disabled").strip()
    if auth_mode not in {"disabled", "bearer"}:
        raise ValueError("management API auth mode must be disabled or bearer")
    tokens = auth.get("tokens", [])
    if not isinstance(tokens, list):
        raise ValueError("management API auth tokens must be a list")
    if remote_exposure and (auth_mode != "bearer" or not tokens):
        raise ValueError("management API remote exposure requires bearer auth tokens")


def _validate_management_endpoint(bind_address: str, port: int) -> None:
    if bind_address != "0.0.0.0":
        raise ValueError(
            "split Docker requires management_api.bind_address 0.0.0.0 so "
            "Dashboard and Envoy can reach the Router"
        )
    if port < 1 or port > _MAX_PORT:
        raise ValueError("management API port must be between 1 and 65535")
    if port in _ROUTER_SERVICE_PORTS:
        raise ValueError("management API port conflicts with a Router service port")
