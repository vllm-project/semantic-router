"""Issue the assembled runtime container commands and unwind on failure.

Command assembly lives in ``container_start``; this module only runs what it
produced. The split exists because a service is no longer one command: Router
is created, attached to the data network, and started, and the rollback and
credential-handling rules that come with that are easier to state on their own.
"""

from __future__ import annotations

import os
import subprocess

from cli.container_services import (
    container_remove_container,
    container_status,
    container_stop_container,
)
from cli.sr_bench_runtime import BenchWorkerKeptError, reconcile_bench_container
from cli.utils import get_logger

log = get_logger(__name__)


def run_container_specs(
    container_specs,
    *,
    router_secret_values: dict[str, str],
    dashboard_secret_values: dict[str, str] | None = None,
    bench_secret_values: dict[str, str] | None = None,
    bench_token_env: str = "SR_BENCH_TOKEN",
):
    """Bring up each service in order, unwinding the stack on the first failure.

    A service can need more than one command, so a container is registered for
    rollback as soon as its creating command succeeds. Registering any earlier
    would put a name on the rollback list that this run may not own: a
    `create` that fails because the name is already taken would otherwise make
    the unwind stop and remove somebody else's container.
    """

    started_containers: list[str] = []
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []

    for service_name, container_name, commands in container_specs:
        log.info(f"Starting {service_name} container: {container_name}")
        return_code, stdout, stderr = _run_service_commands(
            commands,
            service_name,
            router_secret_values,
            dashboard_secret_values=dashboard_secret_values or {},
            bench_secret_values=bench_secret_values or {},
            bench_token_env=bench_token_env,
            container_name=container_name,
            on_created=lambda name=container_name: started_containers.append(name),
        )
        if stdout:
            stdout_chunks.append(stdout)
        if stderr:
            stderr_chunks.append(stderr)
        if return_code != 0:
            _cleanup_started_containers(started_containers)
            return (return_code, "\n".join(stdout_chunks), "\n".join(stderr_chunks))

    return (0, "\n".join(stdout_chunks), "\n".join(stderr_chunks))


def _run_service_commands(
    commands,
    service_name: str,
    router_secret_values: dict[str, str],
    *,
    on_created,
    dashboard_secret_values: dict[str, str] | None = None,
    bench_secret_values: dict[str, str] | None = None,
    bench_token_env: str = "SR_BENCH_TOKEN",
    container_name: str = "",
):
    """Run one service's commands in order and stop at the first failure.

    *on_created* fires once the first command returns successfully, which is
    the moment the container exists and becomes this run's to unwind.
    """

    # Only the creating command resolves the inheriting `-e NAME` flags, so it
    # is the only child that is handed the credential values.
    creation_env = _service_child_env(service_name, router_secret_values)
    if service_name == "sr-bench":
        values = bench_secret_values or {}
        creation_env = {
            **os.environ,
            **values,
            "SR_BENCH_TOKEN": values.get(bench_token_env, ""),
        }
    elif service_name == "dashboard":
        values = dict(dashboard_secret_values or {})
        if bench_secret_values:
            values[bench_token_env] = bench_secret_values[bench_token_env]
        if values:
            creation_env = {**os.environ, **values}
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []

    reused_bench = False
    for index, cmd in enumerate(commands):
        if reused_bench and index < len(commands) - 1:
            continue
        log.debug(f"Container command: {' '.join(cmd)}")
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
                env=creation_env if index == 0 else None,
            )
        except subprocess.CalledProcessError as exc:
            if service_name == "sr-bench" and index == 0:
                try:
                    action = reconcile_bench_container(
                        cmd, container_name, bench_secret_values or {}
                    )
                except BenchWorkerKeptError as kept:
                    log.warning(f"{kept} Router and Dashboard start without it.")
                    break
                except (ValueError, subprocess.SubprocessError) as reconciliation_error:
                    return (1, "\n".join(stdout_chunks), str(reconciliation_error))
                if action == "reuse":
                    reused_bench = True
                    log.info(
                        "Reusing the independent sr-bench service; active runs continue"
                    )
                    continue
                if action == "replace":
                    log.info(
                        "Replacing the idle sr-bench service; saved evidence is preserved"
                    )
                    try:
                        result = subprocess.run(
                            cmd,
                            capture_output=True,
                            text=True,
                            check=True,
                            env=creation_env,
                        )
                    except subprocess.CalledProcessError as upgrade_error:
                        return (
                            upgrade_error.returncode,
                            upgrade_error.stdout or "",
                            upgrade_error.stderr or "sr-bench replacement failed",
                        )
                    on_created()
                    stdout_chunks.append(result.stdout or "")
                    stderr_chunks.append(result.stderr or "")
                    continue
            if exc.stdout:
                stdout_chunks.append(exc.stdout)
            stderr_chunks.append(exc.stderr or "Container command failed")
            return (exc.returncode, "\n".join(stdout_chunks), "\n".join(stderr_chunks))
        if index == 0:
            on_created()
        if result.stdout:
            stdout_chunks.append(result.stdout)
        if result.stderr:
            stderr_chunks.append(result.stderr)

    return (0, "\n".join(stdout_chunks), "\n".join(stderr_chunks))


def _service_child_env(
    service_name: str, router_secret_values: dict[str, str]
) -> dict[str, str] | None:
    """Hand the Router's credentials to the Router's creating command alone.

    The values travel in this one child's environment, paired with the
    inheriting ``-e NAME`` flag, so they never appear in a command line. They
    are never assigned into ``os.environ``: that would expose them to every
    other process the CLI spawns, including ``docker exec``. ``None`` means
    "inherit", which is what every service without secrets gets.
    """

    if service_name != "router" or not router_secret_values:
        return None
    return {**os.environ, **router_secret_values}


def _cleanup_started_containers(container_names: list[str]) -> None:
    for container_name in reversed(container_names):
        status = container_status(container_name)
        if status == "not found":
            continue
        if status == "running":
            container_stop_container(container_name)
        container_remove_container(container_name)
