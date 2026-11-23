"""The document `vllm-sr config apply` sends to the local stack's Router.

`vllm-sr serve` never hands the Router the source file as written: it adds the
stack's own wiring -- a management listener the published port reaches, the
endpoints of the stack's service and store containers, tracing, knowledge-base
paths -- and the algorithm override the stack was started with.
`config plan` and `config apply` send a source file with that same wiring when
they talk to a local stack, so the Router keeps every connection `serve` made,
and a later `serve` of the same file finds the document it would have written.

A change the running Router can't take (it answers `RESTART_REQUIRED`) waits
beside the stack's runtime config, which the Router keeps serving, and a
pending activation says that the next `vllm-sr serve` applies it.
"""

from __future__ import annotations

import json
import subprocess
import typing
from dataclasses import dataclass
from pathlib import Path

from cli.bootstrap import is_setup_mode_config
from cli.commands.runtime_observability import runtime_tracing_disabled
from cli.commands.runtime_paths import (
    _runtime_config_filename,
    read_config_source,
    resolve_state_root_dir,
    stage_pending_restart,
)
from cli.commands.runtime_support import (
    RUNTIME_ALGORITHM_OVERRIDE_ENV,
    build_effective_config_bytes,
)
from cli.container_mounts import (
    ContainerMountsUnavailableError,
    inspect_container_mounts,
)
from cli.container_runtime import get_container_runtime
from cli.pending_activation import (
    ORIGIN_CLI,
    REASON_RESTART,
    record_pending_activation,
)
from cli.recipe_activation_recovery import active_recipe_package_for_stack
from cli.runtime_config_lock import acquire_runtime_config_lock
from cli.runtime_service_status import _router_management_port
from cli.runtime_stack import RuntimeStackLayout, resolve_runtime_stack

if typing.TYPE_CHECKING:
    from cli.commands.runtime_paths import ConfigSourceRevision

CONTAINER_STATE_DIR = "/app/.vllm-sr"
_INSPECT_TIMEOUT_SECONDS = 15
_LOOPBACK_BINDINGS = {
    "localhost": frozenset({"127.0.0.1", "0.0.0.0", "::1", "::"}),
    "127.0.0.1": frozenset({"127.0.0.1", "0.0.0.0"}),
    "::1": frozenset({"::1", "::"}),
}


@dataclass(frozen=True)
class LocalStack:
    """A local stack's Router container and how `serve` started it."""

    layout: RuntimeStackLayout
    state_dir: Path
    algorithm: str | None

    def owns(self, config_path: Path) -> bool:
        """Whether config_path is a source of this stack (its state lives here)."""

        state_root = Path(resolve_state_root_dir(str(config_path))).resolve()
        return (state_root / ".vllm-sr").resolve() == self.state_dir.resolve()

    def runtime_config(self) -> Path:
        return self.state_dir / _runtime_config_filename(self.layout.stack_name)

    def publishes_management_endpoint(self, host: str, port: int) -> bool:
        """Match the Router's startup listener to its actual host publication."""

        container_name = self.layout.router_container_name
        try:
            management_port = _router_management_port(container_name)
        except (OSError, ValueError, SystemExit):
            return False
        bindings = _container_ports(container_name).get(f"{management_port}/tcp")
        if not isinstance(bindings, list):
            return False
        addresses = _LOOPBACK_BINDINGS.get(host, frozenset())
        return any(
            isinstance(binding, dict)
            and binding.get("HostPort") == str(port)
            and isinstance(binding.get("HostIp"), str)
            and binding.get("HostIp") in addresses
            for binding in bindings
        )


def local_stack() -> LocalStack | None:
    """The local stack whose Router container exists, or None."""

    layout = resolve_runtime_stack()
    try:
        mounts = inspect_container_mounts(layout.router_container_name)
    except (ContainerMountsUnavailableError, OSError, SystemExit):
        return None
    state_dir = next(
        (
            mount.get("Source")
            for mount in mounts
            if mount.get("Destination") == CONTAINER_STATE_DIR and mount.get("Source")
        ),
        None,
    )
    if not state_dir:
        return None
    env = _container_env(layout.router_container_name)
    return LocalStack(
        layout=layout,
        state_dir=Path(state_dir),
        algorithm=env.get(RUNTIME_ALGORITHM_OVERRIDE_ENV) or None,
    )


def stack_document(stack: LocalStack, config_path: Path) -> str:
    """The source file as `vllm-sr serve` would hand it to this stack's Router.

    Tracing stays off where serve turned it off for a stack without the local
    collector, so an unrelated change is not refused as a tracing change.
    """

    return build_effective_config_bytes(
        config_path,
        stack.algorithm,
        is_setup_mode_config(config_path),
        enable_observability=not runtime_tracing_disabled(stack.runtime_config()),
    ).decode("utf-8")


def save_pending_restart(
    stack: LocalStack,
    config_path: Path,
    detail: str,
    *,
    expected_source: ConfigSourceRevision | None = None,
) -> Path:
    """Save a change that needs a restart for the next `vllm-sr serve`.

    The document `serve` would materialize from config_path is staged beside
    the runtime config, which stays as the Router serves it. Returns the path
    of the staged file, a JSON envelope around the document.
    """

    state_root = Path(resolve_state_root_dir(str(config_path)))
    runtime_config = stack.runtime_config()
    lock = acquire_runtime_config_lock(
        runtime_config_path=runtime_config,
        state_root_dir=state_root,
        stack_name=stack.layout.stack_name,
        timeout_seconds=0,
    )
    try:
        if expected_source is not None:
            read_config_source(config_path, expected_source)
        if active_recipe_package_for_stack(
            state_root_dir=state_root, stack_name=stack.layout.stack_name
        ):
            # `serve` runs the package's config, not this file.
            raise ValueError(
                "Restart required, but an active Recipe package owns this "
                "stack's config, so `vllm-sr serve` would not apply this file. "
                "Change or deactivate that package through the Recipe workflow."
            )
        document = build_effective_config_bytes(
            config_path,
            stack.algorithm,
            is_setup_mode_config(config_path),
        )
        staged = stage_pending_restart(
            config_path,
            document,
            state_root_dir=state_root,
            stack_name=stack.layout.stack_name,
            expected_source=expected_source,
        )
        record_pending_activation(
            runtime_config, document, REASON_RESTART, detail, origin=ORIGIN_CLI
        )
    finally:
        lock.close()
    return staged


def _container_env(container_name: str) -> dict[str, str]:
    try:
        result = subprocess.run(
            [
                get_container_runtime(),
                "container",
                "inspect",
                "--format",
                "{{json .Config.Env}}",
                container_name,
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=_INSPECT_TIMEOUT_SECONDS,
        )
        entries = json.loads(result.stdout or "null") or []
    except (OSError, subprocess.SubprocessError, ValueError, SystemExit):
        return {}
    env = {}
    for entry in entries:
        if isinstance(entry, str) and "=" in entry:
            name, value = entry.split("=", 1)
            env[name] = value
    return env


def _container_ports(container_name: str) -> dict:
    """Return active published ports, without adopting a stopped container."""

    try:
        result = subprocess.run(
            [
                get_container_runtime(),
                "container",
                "inspect",
                "--format",
                '{"running":{{json .State.Running}},"ports":{{json .NetworkSettings.Ports}}}',
                container_name,
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=_INSPECT_TIMEOUT_SECONDS,
        )
        inspection = json.loads(result.stdout or "null")
    except (OSError, subprocess.SubprocessError, ValueError, SystemExit):
        return {}
    if not isinstance(inspection, dict) or inspection.get("running") is not True:
        return {}
    ports = inspection.get("ports")
    return ports if isinstance(ports, dict) else {}
