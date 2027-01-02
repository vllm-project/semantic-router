import subprocess

import pytest
from cli import container_mounts, container_services
from cli.runtime_stack import resolve_runtime_stack


def test_replace_waits_for_a_container_the_runtime_is_removing(monkeypatch):
    states = iter(["removing", "removing", "not found"])
    monkeypatch.setattr(container_services, "container_status", lambda _name: next(states))
    monkeypatch.setattr(container_services.time, "sleep", lambda _seconds: None)
    for name in ("container_stop_container", "container_remove_container"):
        monkeypatch.setattr(
            container_services,
            name,
            lambda *_args, **_kwargs: pytest.fail("removal repeated"),
        )

    assert container_services._replace_existing_container("vllm-sr-router-container") is None


def test_container_status_uses_exact_inspect_name(monkeypatch):
    calls = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="running\n", stderr="")

    monkeypatch.setattr(container_services, "get_container_runtime", lambda: "docker")
    monkeypatch.setattr(container_services.subprocess, "run", fake_run)

    assert container_services.container_status("vllm-sr-router-container") == "running"
    assert calls == [
        [
            "docker",
            "container",
            "inspect",
            "--format",
            "{{.State.Status}}",
            "vllm-sr-router-container",
        ]
    ]


def _podman_after_stop(kept_volumes):
    """Podman's answers once `vllm-sr stop` removed the containers and kept volumes.

    A typeless `inspect` that finds no container goes on to volumes and takes
    an unambiguous name prefix, so the kept volume answers and the container
    template fails on it; `container inspect` reports the container missing.
    """

    def run(command, **_kwargs):
        name = command[-1]
        if command[1:3] != ["container", "inspect"] and any(
            volume.startswith(name) for volume in kept_volumes
        ):
            return subprocess.CompletedProcess(
                command,
                125,
                stdout="",
                stderr='Error: template: inspect:1:2: executing "inspect" at '
                "<.State.Status>: can't evaluate field State in type interface {}",
            )
        return subprocess.CompletedProcess(
            command, 125, stdout="", stderr=f"Error: no such container {name}"
        )

    return run


@pytest.mark.parametrize(
    "status",
    [container_services.container_status_strict, container_services.container_status],
)
def test_a_removed_container_is_absent_beside_the_volume_podman_keeps(
    monkeypatch, status
):
    monkeypatch.setattr(container_services, "get_container_runtime", lambda: "podman")
    monkeypatch.setattr(
        container_services.subprocess,
        "run",
        _podman_after_stop(("vllm-sr-grafana-data", "vllm-sr-jaeger-data")),
    )

    for name in ("vllm-sr-grafana", "vllm-sr-prometheus", "vllm-sr-jaeger"):
        assert status(name) == "not found"


def test_container_status_strict_still_fails_when_the_runtime_cannot_answer(
    monkeypatch,
):
    monkeypatch.setattr(container_services, "get_container_runtime", lambda: "podman")
    monkeypatch.setattr(
        container_services.subprocess,
        "run",
        lambda command, **_kwargs: subprocess.CompletedProcess(
            command, 125, stdout="", stderr="Error: cannot connect to Podman"
        ),
    )

    with pytest.raises(RuntimeError, match="inspection failed"):
        container_services.container_status_strict("vllm-sr-grafana")


def test_container_status_reports_missing_exact_name(monkeypatch):
    monkeypatch.setattr(container_services, "get_container_runtime", lambda: "podman")
    monkeypatch.setattr(
        container_services.subprocess,
        "run",
        lambda command, **_kwargs: subprocess.CompletedProcess(
            command, 1, stdout="", stderr="no such container"
        ),
    )

    assert container_services.container_status("missing") == "not found"


def test_container_status_strict_only_accepts_explicit_absence(monkeypatch):
    monkeypatch.setattr(container_services, "get_container_runtime", lambda: "docker")
    monkeypatch.setattr(
        container_services.subprocess,
        "run",
        lambda command, **_kwargs: subprocess.CompletedProcess(
            command, 1, stdout="", stderr="permission denied"
        ),
    )
    with pytest.raises(RuntimeError, match="inspection failed"):
        container_services.container_status_strict("unknown")

    monkeypatch.setattr(
        container_services.subprocess,
        "run",
        lambda command, **_kwargs: subprocess.CompletedProcess(
            command, 1, stdout="", stderr="No such container: missing"
        ),
    )
    assert container_services.container_status_strict("missing") == "not found"


def test_container_create_network_does_not_match_namespaced_suffix(monkeypatch):
    calls = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        if command[1:3] == ["network", "ls"]:
            return subprocess.CompletedProcess(
                command,
                0,
                stdout="isolated-v1-vllm-sr-network\n",
                stderr="",
            )
        return subprocess.CompletedProcess(command, 0, stdout="network-id\n", stderr="")

    monkeypatch.setattr(container_services, "get_container_runtime", lambda: "docker")
    monkeypatch.setattr(container_services.subprocess, "run", fake_run)

    assert container_services.container_create_network("vllm-sr-network")[0] == 0
    assert calls[-1] == ["docker", "network", "create", "vllm-sr-network"]


def test_container_create_network_accepts_exact_existing_name(monkeypatch):
    calls = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(
            command,
            0,
            stdout="vllm-sr-network\n",
            stderr="",
        )

    monkeypatch.setattr(container_services, "get_container_runtime", lambda: "docker")
    monkeypatch.setattr(container_services.subprocess, "run", fake_run)

    assert container_services.container_create_network("vllm-sr-network")[0] == 0
    assert len(calls) == 1


def _storage_start_environment(monkeypatch, commands, *, status="not found"):
    monkeypatch.setattr(container_services, "get_container_runtime", lambda: "docker")
    monkeypatch.setattr(container_services, "container_status", lambda _name: status)
    monkeypatch.setattr(container_services, "_is_port_in_use", lambda _port: False)
    monkeypatch.setattr(
        container_services,
        "_run_service_start",
        lambda cmd, _label: commands.append(cmd) or (0, "", ""),
    )


def test_redis_reads_its_password_from_a_mounted_config_not_the_argv(
    monkeypatch, tmp_path
):
    commands = []
    _storage_start_environment(monkeypatch, commands)
    conf_file = tmp_path / "redis.conf"
    conf_file.write_text("requirepass never-in-argv\n")
    layout = resolve_runtime_stack()

    container_services.container_start_redis(
        "test-network",
        layout,
        redis_conf_file=str(conf_file),
        data_volume="vllm-sr-redis-data",
    )

    command = commands[0]
    conf_mount = f"{conf_file}:{container_services.CONTAINER_REDIS_CONF_PATH}:ro,z"
    assert conf_mount in command
    assert f"vllm-sr-redis-data:{container_services.REDIS_DATA_MOUNT_PATH}" in command
    assert command[-2:] == [
        "redis-server",
        container_services.CONTAINER_REDIS_CONF_PATH,
    ]
    # The container process is a host process, so argv is world readable.
    assert not any(argument.startswith("--requirepass") for argument in command)
    assert not any("never-in-argv" in argument for argument in command)


def test_postgres_reads_its_password_from_a_file_never_from_argv(monkeypatch, tmp_path):
    commands = []
    _storage_start_environment(monkeypatch, commands)
    password_file = tmp_path / "postgres-password"
    password_file.write_text("never-in-argv")
    layout = resolve_runtime_stack()

    container_services.container_start_postgres(
        "test-network",
        layout,
        postgres_password_file=str(password_file),
        data_volume="vllm-sr-postgres-data",
    )

    command = commands[0]
    assert (
        f"POSTGRES_PASSWORD_FILE={container_services.CONTAINER_POSTGRES_PASSWORD_PATH}"
        in command
    )
    assert (
        f"{password_file}:{container_services.CONTAINER_POSTGRES_PASSWORD_PATH}:ro,z"
        in command
    )
    assert (
        f"vllm-sr-postgres-data:{container_services.POSTGRES_DATA_MOUNT_PATH}"
        in command
    )
    assert not any(argument.startswith("POSTGRES_PASSWORD=") for argument in command)
    assert not any("never-in-argv" in argument for argument in command)
    assert not any("router-secret" in argument for argument in command)


@pytest.mark.parametrize("status", ["exited", "restarting"])
def test_replacing_a_storage_container_reads_its_volume_before_removing_it(
    monkeypatch, status
):
    events = []
    monkeypatch.setattr(container_services, "get_container_runtime", lambda: "docker")
    monkeypatch.setattr(container_services, "container_status", lambda _name: status)
    monkeypatch.setattr(
        container_services,
        "adopted_volume_name",
        lambda name, destination: events.append(("inspect", destination)) or "old-vol",
    )
    monkeypatch.setattr(
        container_services,
        "container_stop_container",
        lambda name: events.append(("stop", name)) or True,
    )
    monkeypatch.setattr(
        container_services,
        "container_remove_container",
        lambda name: events.append(("remove", name)) or True,
    )

    adopted = container_services._replace_existing_container(
        "vllm-sr-postgres",
        adopt_volume_destination=container_services.POSTGRES_DATA_MOUNT_PATH,
    )

    assert adopted == "old-vol"
    # Removal keeps the volume but destroys the record of which volume it was.
    assert events == [
        ("inspect", container_services.POSTGRES_DATA_MOUNT_PATH),
        ("stop", "vllm-sr-postgres"),
        ("remove", "vllm-sr-postgres"),
    ]


def test_restarting_container_is_not_removed_when_stop_fails(monkeypatch):
    monkeypatch.setattr(container_services, "container_status", lambda _: "restarting")
    monkeypatch.setattr(container_services, "container_stop_container", lambda _: False)
    monkeypatch.setattr(
        container_services,
        "container_remove_container",
        lambda _: pytest.fail("removed a container with an unconfirmed stop"),
    )
    with pytest.raises(RuntimeError, match="Failed to stop"):
        container_services._replace_existing_container("redis")


def test_a_replaced_container_with_no_volume_mount_is_not_an_error(monkeypatch):
    monkeypatch.setattr(container_services, "get_container_runtime", lambda: "docker")
    monkeypatch.setattr(container_services, "container_status", lambda _name: "exited")
    monkeypatch.setattr(
        container_services, "adopted_volume_name", lambda _name, _destination: None
    )
    monkeypatch.setattr(container_services, "container_stop_container", lambda _n: True)
    monkeypatch.setattr(
        container_services, "container_remove_container", lambda _n: True
    )

    assert (
        container_services._replace_existing_container(
            "vllm-sr-redis",
            adopt_volume_destination=container_services.REDIS_DATA_MOUNT_PATH,
        )
        is None
    )


@pytest.mark.parametrize("status", ["exited", "restarting"])
def test_an_adopted_volume_is_mounted_when_the_caller_records_no_name(
    monkeypatch, tmp_path, status
):
    commands = []
    _storage_start_environment(monkeypatch, commands, status=status)
    monkeypatch.setattr(
        container_services, "adopted_volume_name", lambda _name, _dest: "anon-hex-id"
    )
    monkeypatch.setattr(container_services, "container_stop_container", lambda _n: True)
    monkeypatch.setattr(
        container_services, "container_remove_container", lambda _n: True
    )

    # No `data_volume`: the volume read off the replaced container is the only
    # thing that can carry the data forward here.
    result = container_services.container_start_redis(
        "test-network",
        resolve_runtime_stack(),
        redis_conf_file=str(tmp_path / "redis.conf"),
    )

    assert result[0] == 0
    assert f"anon-hex-id:{container_services.REDIS_DATA_MOUNT_PATH}" in commands[0]


def test_mount_destinations_are_unknown_when_the_runtime_cannot_answer(monkeypatch):
    monkeypatch.setattr(container_mounts, "get_container_runtime", lambda: "docker")
    monkeypatch.setattr(
        container_mounts.subprocess,
        "run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("daemon unreachable")),
    )

    assert container_services.container_mount_destinations("vllm-sr-redis") is None


@pytest.mark.parametrize("operation", ["exec", "status", "logs_since", "logs"])
def test_startup_container_operations_bound_subprocess_wait(monkeypatch, operation):
    observed = []

    def blocked(command, **kwargs):
        observed.append(kwargs.get("timeout"))
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(container_services, "get_container_runtime", lambda: "docker")
    monkeypatch.setattr(container_services.subprocess, "run", blocked)
    if operation == "exec":
        assert (
            container_services.container_exec("router", ["curl"], timeout=0.25)[0]
            == 124
        )
    elif operation == "status":
        with pytest.raises(RuntimeError, match="inspection failed"):
            container_services.container_status_strict("router", timeout=0.25)
    elif operation == "logs_since":
        assert (
            container_services.container_logs_since("router", 0, timeout=0.25)[0] == 124
        )
    else:
        assert container_services.container_logs("router", timeout=0.25) is False
    assert observed == [0.25]


def test_runtime_probes_and_removals_bound_subprocess_wait(monkeypatch):
    observed = []

    def answered(command, **kwargs):
        observed.append(kwargs.get("timeout"))
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(container_services, "get_container_runtime", lambda: "docker")
    monkeypatch.setattr(container_services.subprocess, "run", answered)

    container_services.container_status("router")
    container_services.container_remove_container("router")
    container_services.container_create_network("vllm-sr-network")
    container_services.container_remove_network("vllm-sr-network")

    assert observed and all(timeout for timeout in observed)


def test_a_wedged_runtime_probe_reports_a_failure_not_a_block(monkeypatch):
    def wedged(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs.get("timeout", 10))

    monkeypatch.setattr(container_services, "get_container_runtime", lambda: "docker")
    monkeypatch.setattr(container_services.subprocess, "run", wedged)

    assert container_services.container_status("router") == "error"
    assert container_services.container_remove_container("router") is False
    assert container_services.container_create_network("vllm-sr-network")[0] != 0
    assert container_services.container_remove_network("vllm-sr-network")[0] != 0


def test_redis_aborts_after_unknown_inspect_without_replacing(monkeypatch, tmp_path):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        if command[1:3] == ["container", "inspect"]:
            if len(calls) == 1:
                raise subprocess.TimeoutExpired(command, 10)
            return subprocess.CompletedProcess(command, 0, stdout="running", stderr="")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(container_services, "get_container_runtime", lambda: "docker")
    monkeypatch.setattr(container_services.subprocess, "run", fake_run)
    monkeypatch.setattr(container_services, "_is_port_in_use", lambda _: False)
    monkeypatch.setattr(container_services, "adopted_volume_name", lambda *_: "old")
    result = container_services.container_start_redis(
        "test-network",
        resolve_runtime_stack(),
        redis_conf_file=str(tmp_path / "redis.conf"),
    )
    assert result[0] != 0
    assert len(calls) == 1


def test_milvus_aborts_when_network_alias_inspection_times_out(monkeypatch, tmp_path):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        if command[1:3] == ["network", "inspect"]:
            raise subprocess.TimeoutExpired(command, 10)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(container_services, "get_container_runtime", lambda: "docker")
    monkeypatch.setattr(container_services, "container_status", lambda _: "not found")
    monkeypatch.setattr(container_services, "_is_port_in_use", lambda _: False)
    monkeypatch.setattr(container_services.subprocess, "run", fake_run)
    result = container_services.container_start_milvus(
        "test-network", resolve_runtime_stack(), state_root_dir=str(tmp_path)
    )
    assert result[0] != 0
    assert all(command[1:3] == ["network", "inspect"] for command in calls)


def test_container_status_never_confuses_inspection_error_with_absence(monkeypatch):
    monkeypatch.setattr(container_services, "get_container_runtime", lambda: "docker")
    monkeypatch.setattr(
        container_services.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(
            command, 1, stdout="", stderr="permission denied"
        ),
    )
    assert container_services.container_status("router") == "error"


def test_recreate_aborts_when_container_state_unknown(monkeypatch):
    monkeypatch.setattr(container_services, "container_status", lambda _: "error")
    for name in ("container_stop_container", "container_remove_container"):
        monkeypatch.setattr(
            container_services, name, lambda *_: pytest.fail("unexpected mutation")
        )
    with pytest.raises(RuntimeError, match="Cannot replace"):
        container_services._replace_existing_container("redis")


@pytest.mark.parametrize(
    "payload, expected",
    [
        ('{"id":{"Name":"existing","Aliases":["milvus"]}}', "existing"),
        ("{}", None),
        ("null", None),
    ],
)
def test_storage_alias_inspection_preserves_real_absence_and_reuse(
    monkeypatch, payload, expected
):
    monkeypatch.setattr(
        container_services.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(
            command, 0, stdout=payload, stderr=""
        ),
    )
    assert (
        container_services._running_container_for_network_alias(
            "docker", "stack", "milvus"
        )
        == expected
    )
