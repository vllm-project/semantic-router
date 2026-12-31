"""Startup and readiness helpers for vLLM Semantic Router runtime."""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable

from cli.api_registry import ALIASES
from cli.consts import (
    DEFAULT_API_PORT,
    DEFAULT_LISTENER_PORT,
    HEALTH_CHECK_INTERVAL,
    HEALTH_CHECK_TIMEOUT,
)
from cli.container_cli import (
    container_create_network,
    container_exec,
    container_logs,
    container_logs_since,
    container_network_connect,
    container_remove_container,
    container_start_grafana,
    container_start_jaeger,
    container_start_prometheus,
    container_status,
    container_status_strict,
    container_stop_container,
)
from cli.container_runtime import get_container_runtime
from cli.gateway_mode import GATEWAY_EXTPROC, runs_envoy
from cli.runtime_env_names import (
    entrypoint_api,
    local_model_names,
    requires_client_key,
    with_local_entrypoints,
)
from cli.runtime_lifecycle_lock import acquire_runtime_lifecycle_lock
from cli.runtime_stack import RuntimeStackLayout
from cli.terminal import echo, fields, heading, progress, quiet_logs, success
from cli.utils import get_logger

log = get_logger(__name__)

ServiceStarter = Callable[[], tuple[int, str, str]]

# curl -f exits with this code when the server answered with an HTTP error.
CURL_HTTP_ERROR = 22

# Container runtimes word a host-port publish failure differently. Docker Desktop
# on Windows reports "ports are not available" also when the port is merely inside
# a range the OS reserves, with nothing listening on it.
_HOST_PORT_BIND_FAILURE = re.compile(
    r"ports are not available"
    r"|port is already allocated"
    r"|address already in use"
    r"|bind: an attempt was made to access a socket",
    re.IGNORECASE,
)


def log_startup_banner(
    config_file, listeners, stack_layout: RuntimeStackLayout
) -> None:
    """Log the selected runtime stack and configured listener endpoints."""
    log.info("Starting vLLM Semantic Router")
    log.info(
        f"Runtime stack: {stack_layout.stack_name} (port offset {stack_layout.port_offset})"
    )
    log.info(f"Config file: {config_file}")
    log.info("Configured listeners:")
    for listener in listeners:
        name = listener.get("name", "unknown")
        port = listener.get("port", "unknown")
        address = listener.get("address", "0.0.0.0")
        log.info(f"  - {name}: {address}:{port}")


def ensure_clean_runtime_container(container_name: str) -> None:
    """Stop and remove any existing runtime container before restarting."""
    status = container_status(container_name)
    if status == "not found":
        return
    log.info(f"Existing container found (status: {status}), cleaning up...")
    if status in {"running", "paused"} and not container_stop_container(container_name):
        raise RuntimeError(f"Failed to stop runtime container: {container_name}")
    container_remove_container(container_name)


def stop_runtime_before_config_replacement(stack_layout: RuntimeStackLayout) -> None:
    """Stop old config consumers before a restart publishes their replacement.

    Keep the stopped containers for normal deployment cleanup. A failed stop or
    uncertain state must leave the old active document and provenance intact.
    """
    with acquire_runtime_lifecycle_lock(
        runtime=get_container_runtime(), stack_name=stack_layout.stack_name
    ):
        names = stack_layout.runtime_container_names
        states = {name: container_status_strict(name) for name in names}
        for name, state in states.items():
            if state in {"running", "paused", "restarting"}:
                if not container_stop_container(name):
                    raise RuntimeError(f"Failed to stop runtime container: {name}")
            elif state not in {"not found", "exited", "created", "dead"}:
                raise RuntimeError(f"Runtime container is not stopped: {name}")
        for name in names:
            if container_status_strict(name) not in {
                "not found",
                "exited",
                "created",
                "dead",
            }:
                raise RuntimeError(f"Runtime container is not stopped: {name}")


def ensure_shared_network(shared_network_name: str) -> None:
    """Create the stack's shared bridge network."""
    _ensure_network(shared_network_name, "shared")


def ensure_data_network(data_network_name: str) -> None:
    """Create the bridge network reserved for this stack's storage services.

    It exists so that joining the application network is not enough to reach
    Redis, Postgres, or Milvus. Only those three and Router are attached to it.
    """
    _ensure_network(data_network_name, "storage data")


def _ensure_network(network_name: str, description: str) -> None:
    return_code, _stdout, stderr = container_create_network(network_name)
    if return_code != 0:
        log.error(f"Failed to create {description} network: {stderr}")
        raise SystemExit(1)


def start_observability_stack(
    enable_observability: bool,
    shared_network_name: str,
    config_dir: str,
    env_vars: dict[str, str],
    stack_layout: RuntimeStackLayout,
) -> str | None:
    """Start Jaeger, Prometheus, and Grafana when observability is enabled."""
    if not enable_observability:
        return None

    log.info("Starting observability stack (Jaeger + Prometheus + Grafana)...")
    _start_named_service(
        "Jaeger",
        lambda: container_start_jaeger(shared_network_name, stack_layout=stack_layout),
        host_ports=(stack_layout.jaeger_otlp_port, stack_layout.jaeger_ui_port),
    )
    _start_named_service(
        "Prometheus",
        lambda: container_start_prometheus(
            shared_network_name, config_dir, stack_layout=stack_layout
        ),
        host_ports=(stack_layout.prometheus_port,),
    )
    _start_named_service(
        "Grafana",
        lambda: container_start_grafana(
            shared_network_name, config_dir, stack_layout=stack_layout
        ),
        host_ports=(stack_layout.grafana_port,),
    )

    env_vars.update(
        {
            "TARGET_JAEGER_URL": stack_layout.jaeger_service_url,
            "TARGET_GRAFANA_URL": stack_layout.grafana_service_url,
            "TARGET_PROMETHEUS_URL": stack_layout.prometheus_service_url,
            "OTEL_EXPORTER_OTLP_ENDPOINT": stack_layout.otlp_service_endpoint,
        }
    )
    return shared_network_name


def connect_runtime_container(
    shared_network_name: str, stack_layout: RuntimeStackLayout
) -> None:
    """Attach the runtime containers to the stack's shared bridge network."""
    connected = []
    for container_name in stack_layout.runtime_container_names:
        if container_status(container_name) == "not found":
            continue

        return_code, _stdout, stderr = container_network_connect(
            shared_network_name, container_name
        )
        if return_code != 0:
            log.error(
                f"Failed to connect {container_name} to {shared_network_name}: {stderr}"
            )
            for started_container in reversed(connected):
                container_stop_container(started_container)
                container_remove_container(started_container)
            container_stop_container(container_name)
            container_remove_container(container_name)
            raise SystemExit(1)
        connected.append(container_name)
        log.info(f"Connected {container_name} to {shared_network_name}")


def maybe_finish_setup_mode(
    setup_mode: bool,
    dashboard_disabled: bool,
    stack_layout: RuntimeStackLayout,
    startup_timeout: int = HEALTH_CHECK_TIMEOUT,
    *,
    envoy: bool = True,
) -> bool:
    """Wait for dashboard-only setup mode and print next-step guidance."""
    if not setup_mode:
        return False
    if dashboard_disabled:
        log.error("Setup mode started without dashboard enabled")
        raise SystemExit(1)

    services = "Router and Envoy" if envoy else "Router"
    log.info(f"Setup mode detected: skipping {services} health checks")
    log.info("Waiting for Dashboard to become healthy...")
    dashboard_container = _runtime_service_container_name(stack_layout, "dashboard")
    _wait_for_setup_dashboard(dashboard_container, startup_timeout)
    ensure_runtime_container_not_exited(
        dashboard_container, phase="during setup mode", timeout=5
    )

    success("vLLM Semantic Router setup mode is running")
    echo()
    heading("Next steps")
    fields(
        (
            ("Dashboard", stack_layout.dashboard_url),
            ("Configure", "Add your first model in the dashboard"),
            (
                "Activate",
                "Activate a runnable config; this command then starts the Router",
            ),
        )
    )
    _log_runtime_commands(dashboard_disabled=False, envoy=envoy)
    return True


def validate_startup_timeout(seconds: int) -> None:
    """Reject invalid host-side budgets before changing runtime state."""
    try:
        finite = math.isfinite(seconds)
    except (TypeError, OverflowError):
        finite = False
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, int)
        or seconds <= 0
        or not finite
    ):
        raise ValueError(
            "startup timeout must be a finite positive integer number of seconds"
        )


class _StartupDeadline:
    def __init__(self, seconds: int):
        validate_startup_timeout(seconds)
        self.seconds = seconds
        self.started = time.monotonic()

    def remaining(self) -> float:
        return max(0.0, self.seconds - (time.monotonic() - self.started))

    def io_timeout(self) -> float:
        remaining = self.remaining()
        if remaining <= 0:
            raise TimeoutError("startup readiness deadline expired")
        return min(5.0, remaining)


def wait_for_router_health(
    stack_layout: RuntimeStackLayout,
    management_port: int = DEFAULT_API_PORT,
    readiness_token_env: str | None = None,
    startup_timeout: int = HEALTH_CHECK_TIMEOUT,
) -> None:
    """Block until the router readiness endpoint responds or the timeout elapses."""
    _wait_for_readiness(
        _runtime_service_container_name(stack_layout, "router"),
        "Router",
        startup_timeout,
        lambda timeout: _router_readiness_command(
            management_port, readiness_token_env, timeout
        ),
        show_router_logs=True,
        startup_status=lambda timeout: _router_management_command(
            "/startup-status", management_port, readiness_token_env, timeout
        ),
    )


def _wait_for_readiness(
    container_name: str,
    service: str,
    startup_timeout: int,
    command: Callable[[float], list[str]],
    *,
    show_router_logs: bool = False,
    startup_status: Callable[[float], list[str]] | None = None,
) -> None:
    deadline = _StartupDeadline(startup_timeout)
    log.info(f"Waiting for {service} to become ready...")
    log.info(f"Startup readiness timeout: {startup_timeout}s")
    last_log_time = time.time()
    check_count = 0
    startup_message = None
    downloads = _DownloadProgress()
    if show_router_logs:
        log.info("Showing Router logs during startup:")
        log.info("-" * 60)

    while deadline.remaining() > 0:
        try:
            check_count += 1
            if show_router_logs:
                _emit_router_startup_logs(
                    container_name,
                    int(last_log_time),
                    downloads,
                    timeout=deadline.io_timeout(),
                )
                last_log_time = time.time()
            try:
                status = container_status_strict(
                    container_name, timeout=deadline.io_timeout()
                )
            except RuntimeError:
                # A busy or unavailable daemon is not proof that the container
                # stopped. Retry inspection within the same startup budget.
                status = None
                log.debug(f"{service} container inspection unavailable; retrying")
            if status is not None and status != "running":
                log.error(
                    f"{service} container is not running during readiness wait: {status}"
                )
                container_logs(container_name, follow=False, tail=120, timeout=5)
                raise SystemExit(1)
            return_code = 1
            if status == "running":
                probe_timeout = deadline.io_timeout()
                return_code, _stdout, _stderr = container_exec(
                    container_name, command(probe_timeout), timeout=probe_timeout
                )
            remaining = deadline.remaining()
            if return_code == 0 and remaining > 0:
                elapsed = int(time.monotonic() - deadline.started)
                log.info(f"{service} is ready (after {elapsed}s, {check_count} checks)")
                return
            if return_code == CURL_HTTP_ERROR and startup_status is not None:
                startup_message = _report_startup_status(
                    container_name, startup_status, deadline, startup_message
                )
                remaining = deadline.remaining()
            if check_count % 10 == 0:
                elapsed = int(time.monotonic() - deadline.started)
                log.info(
                    f"  ... still waiting ({elapsed}s elapsed, {int(remaining)}s remaining)"
                )
            if remaining > 0:
                time.sleep(min(HEALTH_CHECK_INTERVAL, remaining))
        except TimeoutError:
            break

    log.error(f"{service} did not become ready within {startup_timeout}s")
    log.info(
        "Startup wait ended without stopping containers; inspect vllm-sr status and vllm-sr logs."
    )
    # Diagnostics have their own small bound after the readiness budget expires.
    container_logs(container_name, follow=False, tail=100, timeout=5)
    raise SystemExit(1)


def _router_readiness_command(
    management_port: int, readiness_token_env: str | None, timeout: float = 5.0
) -> list[str]:
    return _router_management_command(
        "/ready", management_port, readiness_token_env, timeout, fail=True
    )


def _router_management_command(
    path: str,
    management_port: int,
    readiness_token_env: str | None,
    timeout: float = 5.0,
    *,
    fail: bool = False,
) -> list[str]:
    """Read a management endpoint in the Router container; with fail, an HTTP
    error status exits non-zero (CURL_HTTP_ERROR) instead of printing the body."""
    endpoint = f"http://localhost:{management_port}{path}"
    max_time = f"{max(0.001, timeout):.3f}"
    flags = ["-f", "-s"] if fail else ["-s"]
    if readiness_token_env is None:
        return ["curl", *flags, "--max-time", max_time, endpoint]
    script = (
        'set -eu; token="$(printenv "$1")"; test -n "$token"; '
        "printf 'Authorization: Bearer %s\\n' \"$token\" | "
        f'curl {" ".join(flags)} --max-time "$3" -H @- "$2"'
    )
    return [
        "sh",
        "-c",
        script,
        "vllm-sr-readiness",
        readiness_token_env,
        endpoint,
        max_time,
    ]


def _report_startup_status(
    container_name: str,
    command: Callable[[float], list[str]],
    deadline: _StartupDeadline,
    last_message: str | None,
) -> str | None:
    """Print the Router's startup message when it changes, such as the model
    deployments it still waits for, and end the wait when startup failed."""
    timeout = deadline.io_timeout()
    return_code, stdout, _stderr = container_exec(
        container_name, command(timeout), timeout=timeout
    )
    try:
        state = json.loads(stdout) if return_code == 0 else None
    except ValueError:
        state = None
    if not isinstance(state, dict):
        return last_message
    message = state.get("message")
    if not isinstance(message, str) or not message:
        return last_message
    if state.get("phase") == "error":
        log.error(f"Router startup failed: {message}")
        container_logs(container_name, follow=False, tail=120, timeout=5)
        raise SystemExit(1)
    if message != last_message:
        progress(f"  {message}")
    return message


def wait_and_verify_runtime(
    stack_layout: RuntimeStackLayout,
    dashboard_disabled: bool,
    management_port: int = DEFAULT_API_PORT,
    readiness_token_env: str | None = None,
    startup_timeout: int = HEALTH_CHECK_TIMEOUT,
    *,
    envoy: bool = True,
) -> None:
    """Wait for readiness and verify every required runtime container."""
    wait_for_router_health(
        stack_layout,
        management_port=management_port,
        readiness_token_env=readiness_token_env,
        startup_timeout=startup_timeout,
    )
    for service in ("router", "envoy") if envoy else ("router",):
        ensure_runtime_container_not_exited(
            stack_layout.service_container_name(service), timeout=5
        )
    if not dashboard_disabled:
        ensure_runtime_container_not_exited(
            stack_layout.dashboard_container_name, timeout=5
        )


def ensure_runtime_container_not_exited(
    container_name: str, phase: str | None = None, *, timeout: float | None = None
) -> None:
    """Abort if the runtime container exited unexpectedly."""
    try:
        status = container_status_strict(
            container_name, **({"timeout": timeout} if timeout is not None else {})
        )
    except RuntimeError:
        status = "inspection unavailable"
    if status == "running":
        return

    suffix = f" {phase}" if phase else ""
    log.error(f"Container is not confirmed running{suffix}: {status}")
    log.info("Showing container logs:")
    container_logs(container_name, follow=False, timeout=timeout)
    raise SystemExit(1)


def _runtime_service_container_name(
    stack_layout: RuntimeStackLayout, service: str
) -> str:
    return stack_layout.service_container_name(service)


def log_runtime_summary(
    listeners,
    stack_layout: RuntimeStackLayout,
    dashboard_disabled: bool,
    enable_observability: bool,
    started_backends: set[str] | None = None,
    config: dict | None = None,
    gateway: str = GATEWAY_EXTPROC,
) -> None:
    """Print the local endpoints and common follow-up commands."""
    if quiet_logs() and _routing_disabled(config):
        _log_engine_ready(
            listeners, stack_layout, dashboard_disabled, enable_observability, config
        )
        return
    success(f"vLLM Semantic Router is running ({gateway} gateway)")
    echo()
    heading("Endpoints")
    endpoints = []
    if not dashboard_disabled:
        endpoints.append(("Dashboard", stack_layout.dashboard_url))
    for listener in listeners:
        name = listener.get("name", "unknown")
        port = listener.get("port", "unknown")
        if isinstance(port, int):
            port += stack_layout.port_offset
        scheme = "https" if listener.get("tls") else "http"
        endpoints.append((name, f"{scheme}://localhost:{port}"))
    endpoints.append(("Metrics", stack_layout.metrics_url))
    fields(endpoints)

    if started_backends:
        storage = []
        if "redis" in started_backends:
            storage.append(("Redis", stack_layout.redis_url))
        if "postgres" in started_backends:
            storage.append(("Postgres", stack_layout.postgres_url))
        if storage:
            echo()
            heading("Storage")
            fields(storage)

    if enable_observability:
        echo()
        heading("Observability")
        fields(
            (
                ("Jaeger UI", stack_layout.jaeger_ui_url),
                ("Grafana", _grafana_access_hint(stack_layout, dashboard_disabled)),
                ("Prometheus", stack_layout.prometheus_url),
            )
        )

    _log_runtime_commands(dashboard_disabled, envoy=runs_envoy(gateway))
    _print_curl_example(listeners, stack_layout, config)


def _grafana_access_hint(
    stack_layout: RuntimeStackLayout, dashboard_disabled: bool
) -> str:
    """Grafana's browser assets are served through the Dashboard proxy."""
    if dashboard_disabled:
        return "Add --dashboard for browser access"
    return f"{stack_layout.dashboard_url}/monitoring"


def _start_named_service(
    service_name: str, starter: ServiceStarter, host_ports: tuple[int, ...] = ()
) -> None:
    return_code, _stdout, stderr = starter()
    if return_code != 0:
        log.error(f"Failed to start {service_name}: {stderr}")
        hint = _host_port_bind_hint(service_name, host_ports, stderr)
        if hint:
            log.error(hint)
        raise SystemExit(1)
    log.info(f"{service_name} started successfully")


def _host_port_bind_hint(
    service_name: str, host_ports: tuple[int, ...], stderr: str | None
) -> str | None:
    """Explain a host-port publish failure in terms the user can act on.

    The runtime's own message names neither the cause nor a way out, and a
    connect-based preflight cannot catch a Windows-reserved port because nothing
    listens there, so the explanation has to come after the failure.
    """
    if not host_ports or not _HOST_PORT_BIND_FAILURE.search(stderr or ""):
        return None
    noun = "port" if len(host_ports) == 1 else "ports"
    ports = ", ".join(str(port) for port in host_ports)
    return (
        f"{service_name} could not publish host {noun} {ports}. Another process "
        f"may hold it, or on Windows (Docker Desktop or WSL) the {noun} may sit "
        "in a range the OS reserves although nothing listens there: list those "
        "ranges with `netsh interface ipv4 show excludedportrange protocol=tcp`; "
        "they can change after a reboot. Set VLLM_SR_PORT_OFFSET to move every "
        "host port of this stack, or serve with --minimal to skip Jaeger, "
        "Prometheus and Grafana."
    )


def _wait_for_setup_dashboard(
    container_name: str, startup_timeout: int = HEALTH_CHECK_TIMEOUT
) -> None:
    _wait_for_readiness(
        container_name,
        "Dashboard",
        startup_timeout,
        lambda timeout: [
            "curl",
            "-f",
            "-s",
            "--max-time",
            f"{max(0.001, timeout):.3f}",
            "http://localhost:8700/healthz",
        ],
    )


class _DownloadProgress:
    """The model files the runtime has fetched, from its Hugging Face progress bar."""

    PATTERN = re.compile(r"Fetching (\d+) files:\s*\d+%\|[^|]*\|\s*(\d+)/\1\b")

    def __init__(self) -> None:
        self.reported: tuple[int, int] | None = None

    def report(self, text: str) -> None:
        matches = self.PATTERN.findall(text or "")
        if not matches:
            return
        total, done = matches[-1]
        current = (int(done), int(total))
        if current != self.reported:
            self.reported = current
            progress(f"  Downloading model files: {current[0]} of {current[1]}")


def _emit_router_startup_logs(
    container_name: str,
    since_timestamp: int,
    downloads: _DownloadProgress | None = None,
    *,
    timeout: float | None = None,
) -> None:
    return_code, stdout, stderr = container_logs_since(
        container_name, since_timestamp, timeout=timeout
    )
    if return_code != 0:
        return
    if quiet_logs():
        # Quiet output keeps only the download progress of the Router's logs.
        if downloads is not None:
            downloads.report(f"{stdout}\n{stderr}")
        return
    _print_matching_lines(stdout)
    _print_matching_lines(stderr)


def _print_matching_lines(text: str) -> None:
    if not text:
        return
    for line in text.strip().split("\n"):
        if line.strip() and "caller" in line.lower():
            progress(f"  {line}")


def _log_runtime_commands(dashboard_disabled: bool, *, envoy: bool = True) -> None:
    services = ["router"]
    if envoy:
        services.insert(0, "envoy")
    if not dashboard_disabled:
        services.append("dashboard")
    commands = []
    if not dashboard_disabled:
        commands.append(("Dashboard", "vllm-sr dashboard"))
    commands.extend(
        (
            ("Logs", f"vllm-sr logs <{'|'.join(services)}> [-f]"),
            ("Status", f"vllm-sr status [{'|'.join([*services, 'all'])}]"),
        )
    )
    commands.append(("Stop", "vllm-sr stop"))
    echo()
    heading("Commands")
    fields(commands)


def _example_model(config: dict | None, listener) -> str:
    apis = listener.get("apis") or {}
    chat = next(
        (
            value
            for name, value in apis.items()
            if ALIASES.get(name, name) == "chat_completions"
        ),
        None,
    )
    allowed = local_model_names((chat or {}).get("models"))
    preferred = "vllm-sr/auto"
    for entrypoint in (config or {}).get("entrypoints") or []:
        if entrypoint_api(entrypoint) != "chat":
            continue
        names = entrypoint.get("model_names")
        if names:
            preferred = names[0]
            break
    if allowed and preferred not in allowed:
        return allowed[0]
    return preferred


def _routing_disabled(config: dict | None) -> bool:
    return ((config or {}).get("global") or {}).get("router", {}).get(
        "enabled"
    ) is False


def _chat_listener(listeners):
    """The first listener serving chat_completions; one without apis serves it."""
    for listener in listeners:
        apis = listener.get("apis")
        if apis is None or any(
            ALIASES.get(name, name) == "chat_completions" for name in apis
        ):
            return listener
    return None


def _published_native_model(listeners):
    """The first listener serving the systemone API, and the first model it names (None for every model)."""
    for listener in listeners:
        entry = (listener.get("apis") or {}).get("systemone")
        if isinstance(entry, dict):
            models = local_model_names(entry.get("models"))
            return listener, models[0] if models else None
    return None


def _log_engine_ready(
    listeners,
    stack_layout: RuntimeStackLayout,
    dashboard_disabled: bool,
    enable_observability: bool,
    config: dict | None = None,
) -> None:
    """Engine mode's short summary: where to send System One requests, and how to stop."""
    config = with_local_entrypoints(config)
    published = _published_native_model(listeners)
    if published is None:
        success(
            "Ready, but no listener serves the systemone API (listeners[].apis.systemone)"
        )
    else:
        listener, model = published
        port = listener.get("port", DEFAULT_LISTENER_PORT) + stack_layout.port_offset
        scheme = "https" if listener.get("tls") else "http"
        key = (
            "; send an entrypoint key"
            if requires_client_key(config, model, "systemone")
            else ""
        )
        named = f"model {model}" if model else "every published model"
        success(f"Ready: {scheme}://localhost:{port}/v1/systemone ({named}{key})")
    extras = []
    if not dashboard_disabled:
        extras.append(("Dashboard", stack_layout.dashboard_url))
    if enable_observability:
        extras.append(
            ("Grafana", _grafana_access_hint(stack_layout, dashboard_disabled))
        )
    fields(extras)
    echo("Stop with: vllm-sr stop")


def _print_curl_example(
    listeners, stack_layout: RuntimeStackLayout, config: dict | None = None
) -> None:
    config = with_local_entrypoints(config)
    if _routing_disabled(config):
        _print_native_curl_example(listeners, stack_layout, config)
        return
    listener = _chat_listener(listeners)
    if listener is None:
        return
    port = listener.get("port", DEFAULT_LISTENER_PORT)
    if isinstance(port, int):
        port += stack_layout.port_offset
    scheme = "https" if listener.get("tls") else "http"

    echo()
    heading("Try it")
    model = _example_model(config, listener)
    needs_key = requires_client_key(config, model)
    if needs_key:
        echo("  Set VLLM_SR_API_KEY to a key permitted by this entrypoint.")
    echo(f"  curl -v {scheme}://localhost:{port}/v1/chat/completions \\")
    echo('    -H "Content-Type: application/json" \\')
    if needs_key:
        echo('    -H "Authorization: Bearer $VLLM_SR_API_KEY" \\')
    echo("    -d '{")
    model_json = json.dumps(model).replace("'", "'\"'\"'")
    echo(f'      "model": {model_json},')
    echo('      "messages": [')
    echo('        {"role": "user", "content": "What is the derivative of x^2?"}')
    echo("      ]")
    echo("    }'")


def _print_native_curl_example(
    listeners, stack_layout: RuntimeStackLayout, config=None
) -> None:
    """Use a listener's published native identity, never an ungranted artifact."""
    published = _published_native_model(listeners)
    echo()
    heading("Try System One")
    if published is None:
        echo("  No native model is published on a configured listener.")
        echo("  Configure listeners[].apis.systemone before calling /v1/systemone.")
        return
    listener, model = published
    port = listener.get("port", DEFAULT_LISTENER_PORT) + stack_layout.port_offset
    scheme = "https" if listener.get("tls") else "http"
    needs_key = requires_client_key(config, model, "systemone")
    if needs_key:
        echo("  Set VLLM_SR_API_KEY to a key permitted by this entrypoint.")
    payload = json.dumps(
        {
            "model": model or "<a published model>",
            "state": "Explain why a Python function returns None.",
            "questions": {
                "needs_reasoning": {
                    "type": "noul",
                    "instructions": "Does this request require reasoning?",
                }
            },
        },
        indent=2,
    ).replace("'", "'\"'\"'")
    echo(f"  curl -v {scheme}://localhost:{port}/v1/systemone \\")
    echo('    -H "Content-Type: application/json" \\')
    if needs_key:
        echo('    -H "Authorization: Bearer $VLLM_SR_API_KEY" \\')
    echo("    -d '" + payload.replace("\n", "\n    ") + "'")
