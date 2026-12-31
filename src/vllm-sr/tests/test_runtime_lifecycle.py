import json

import pytest
from cli import runtime_lifecycle
from cli.runtime_stack import resolve_runtime_stack


def test_wait_for_router_health_fails_fast_when_router_exits(monkeypatch):
    calls = {"exec": 0, "logs": 0}

    monkeypatch.setattr(
        runtime_lifecycle, "_emit_router_startup_logs", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        runtime_lifecycle, "container_status_strict", lambda _name, **_: "exited"
    )

    def fake_exec(*_args, **_kwargs):
        calls["exec"] += 1
        return 1, "", ""

    def fake_logs(*_args, **_kwargs):
        calls["logs"] += 1

    monkeypatch.setattr(runtime_lifecycle, "container_exec", fake_exec)
    monkeypatch.setattr(runtime_lifecycle, "container_logs", fake_logs)

    with pytest.raises(SystemExit):
        runtime_lifecycle.wait_for_router_health(resolve_runtime_stack())

    assert calls["exec"] == 0
    assert calls["logs"] == 1


def test_wait_for_router_health_uses_configured_management_port(monkeypatch):
    commands = []
    monkeypatch.setattr(
        runtime_lifecycle, "_emit_router_startup_logs", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        runtime_lifecycle, "container_status_strict", lambda _name, **_: "running"
    )

    def fake_exec(_container, command, *, timeout):
        commands.append(command)
        assert 0 < timeout <= 5
        return 0, "", ""

    monkeypatch.setattr(runtime_lifecycle, "container_exec", fake_exec)

    runtime_lifecycle.wait_for_router_health(
        resolve_runtime_stack(), management_port=9090
    )

    assert commands == [
        ["curl", "-f", "-s", "--max-time", "5.000", "http://localhost:9090/ready"]
    ]


def test_wait_for_router_health_reads_bearer_from_container_environment(monkeypatch):
    commands = []
    monkeypatch.setattr(
        runtime_lifecycle, "_emit_router_startup_logs", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        runtime_lifecycle, "container_status_strict", lambda _name, **_: "running"
    )

    def fake_exec(_container, command, *, timeout):
        commands.append(command)
        assert 0 < timeout <= 5
        return 0, "", ""

    monkeypatch.setattr(runtime_lifecycle, "container_exec", fake_exec)

    runtime_lifecycle.wait_for_router_health(
        resolve_runtime_stack(),
        management_port=9090,
        readiness_token_env="CATALOG_MANAGEMENT_TOKEN",
    )

    assert len(commands) == 1
    command = commands[0]
    assert command[:2] == ["sh", "-c"]
    assert command[-3:] == [
        "CATALOG_MANAGEMENT_TOKEN",
        "http://localhost:9090/ready",
        "5.000",
    ]
    assert 'printenv "$1"' in command[2]
    assert 'curl -f -s --max-time "$3" -H @-' in command[2]
    assert "secret-value" not in repr(command)


def test_runtime_summary_is_clean_human_stdout(capsys):
    stack_layout = resolve_runtime_stack(stack_name="terminal-test", port_offset=200)

    runtime_lifecycle.log_runtime_summary(
        [{"name": "http-8899", "port": 8899}],
        stack_layout,
        dashboard_disabled=False,
        enable_observability=True,
        started_backends={"postgres", "redis"},
        config={
            "entrypoints": [{"model_names": ["vllm-sr/balance"], "recipe": "balance"}]
        },
    )

    captured = capsys.readouterr()
    assert captured.err == ""
    assert "✓ vLLM Semantic Router is running" in captured.out
    assert "Endpoints" in captured.out
    assert stack_layout.dashboard_url in captured.out
    assert "http://localhost:9099" in captured.out
    assert "Storage" in captured.out
    assert "Observability" in captured.out
    assert "Commands" in captured.out
    assert "Try it" in captured.out
    assert '"model": "vllm-sr/balance"' in captured.out
    assert "vllm-sr/auto" not in captured.out


def test_runtime_example_retains_automatic_model_for_default_routing(capsys):
    runtime_lifecycle._print_curl_example(
        [{"port": 8899}],
        resolve_runtime_stack(),
        {"recipes": [{"name": "default", "decisions": []}]},
    )
    assert '"model": "vllm-sr/auto"' in capsys.readouterr().out


def test_runtime_example_matches_what_its_listener_serves(capsys):
    runtime_lifecycle._print_curl_example(
        [
            {"name": "messages", "port": 8800, "apis": {"messages": {}}},
            {
                "name": "secure",
                "port": 8899,
                "tls": {"cert_file": "c.pem", "key_file": "k.pem"},
                "apis": {"openai": {"models": ["protected"]}},
            },
        ],
        resolve_runtime_stack(),
        {
            "entrypoints": [
                {"model_names": ["public"], "recipe": "default"},
                {
                    "model_names": ["protected"],
                    "recipe": "default",
                    "client_auth": {
                        "type": "bearer_api_key",
                        "api_key_envs": ["CLIENT_KEY"],
                    },
                },
            ]
        },
    )
    output = capsys.readouterr().out
    assert "curl -v https://localhost:8899/v1/chat/completions" in output
    assert "Set VLLM_SR_API_KEY to a key permitted by this entrypoint." in output
    assert '-H "Authorization: Bearer $VLLM_SR_API_KEY"' in output
    assert '"model": "protected"' in output
    assert "8800" not in output and "CLIENT_KEY" not in output


@pytest.mark.parametrize("api", ["chat", "systemone"])
def test_runtime_example_uses_the_expanded_protected_alias(capsys, monkeypatch, api):
    monkeypatch.setenv("MODEL_ALIAS", "protected")
    monkeypatch.setenv("ENTRY_API", api)
    monkeypatch.setenv("CLIENT_KEY", "secret-do-not-print")
    listener_api = "chat_completions" if api == "chat" else api
    allowed = ["other", "$MODEL_ALIAS"] if api == "chat" else ["$MODEL_ALIAS"]
    listener = {"port": 8899, "apis": {listener_api: {"models": allowed}}}
    config = {
        "global": {"router": {"enabled": api == "chat"}},
        "entrypoints": [
            {
                "api": "$ENTRY_API",
                "model_names": [" $MODEL_ALIAS "],
                "client_auth": {
                    "type": "bearer_api_key",
                    "api_key_envs": ["CLIENT_KEY"],
                },
            }
        ],
    }
    runtime_lifecycle._print_curl_example([listener], resolve_runtime_stack(), config)
    output = capsys.readouterr().out
    assert '"model": "protected"' in output
    assert "Authorization: Bearer $VLLM_SR_API_KEY" in output
    assert "secret-do-not-print" not in output


def test_runtime_example_is_left_out_when_no_listener_serves_chat(capsys):
    runtime_lifecycle._print_curl_example(
        [{"port": 8899, "apis": {"messages": {}, "responses": {}}}],
        resolve_runtime_stack(),
    )
    output = capsys.readouterr().out
    assert "Try it" not in output and "curl" not in output


@pytest.mark.parametrize("quiet_engine", [False, True])
@pytest.mark.parametrize("dashboard_disabled", [False, True])
@pytest.mark.parametrize("port_offset", [0, 200])
def test_runtime_summary_grafana_access_matches_dashboard_availability(
    monkeypatch, capsys, quiet_engine, dashboard_disabled, port_offset
):
    monkeypatch.setattr(runtime_lifecycle, "quiet_logs", lambda: quiet_engine)
    layout = resolve_runtime_stack(port_offset=port_offset)

    runtime_lifecycle.log_runtime_summary(
        [{"port": 8899, "systemone": {"models": ["vllm-sr/test"]}}],
        layout,
        dashboard_disabled=dashboard_disabled,
        enable_observability=True,
        config={"global": {"router": {"enabled": not quiet_engine}}},
    )

    grafana_line = next(
        line for line in capsys.readouterr().out.splitlines() if "Grafana" in line
    )
    assert "admin/admin" not in grafana_line
    assert layout.grafana_url not in grafana_line
    if dashboard_disabled:
        assert "--dashboard" in grafana_line
        assert "http://" not in grafana_line
    else:
        assert f"http://localhost:{8700 + port_offset}/monitoring" in grafana_line


def test_router_startup_diagnostics_use_stderr(capsys):
    runtime_lifecycle._print_matching_lines(
        '2026-01-01 router ready caller="startup"\nordinary line'
    )

    captured = capsys.readouterr()
    assert captured.out == ""
    assert 'caller="startup"' in captured.err
    assert "ordinary line" not in captured.err


def test_setup_mode_keeps_progress_on_stderr_and_summary_on_stdout(monkeypatch, capsys):
    monkeypatch.setattr(runtime_lifecycle, "_wait_for_setup_dashboard", lambda *_: None)
    monkeypatch.setattr(
        runtime_lifecycle, "ensure_runtime_container_not_exited", lambda *_a, **_k: None
    )
    stack_layout = resolve_runtime_stack()

    finished = runtime_lifecycle.maybe_finish_setup_mode(
        setup_mode=True,
        dashboard_disabled=False,
        stack_layout=stack_layout,
    )

    captured = capsys.readouterr()
    assert finished is True
    assert "✓ vLLM Semantic Router setup mode is running" in captured.out
    assert stack_layout.dashboard_url in captured.out
    assert "Next steps" in captured.out
    assert "Setup mode detected" in captured.err
    assert "Waiting for Dashboard" in captured.err


class _Clock:
    now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def _readiness_clock(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(runtime_lifecycle.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(runtime_lifecycle.time, "sleep", clock.sleep)
    # Wall-clock jumps must not extend the elapsed readiness budget.
    monkeypatch.setattr(runtime_lifecycle.time, "time", lambda: 100000 - clock.now * 30)
    monkeypatch.setattr(
        runtime_lifecycle, "_emit_router_startup_logs", lambda *a, **k: None
    )
    monkeypatch.setattr(
        runtime_lifecycle, "container_status_strict", lambda *a, **k: "running"
    )
    monkeypatch.setattr(runtime_lifecycle, "container_logs", lambda *a, **k: None)
    for name in ("container_stop_container", "container_remove_container"):
        monkeypatch.setattr(
            runtime_lifecycle,
            name,
            lambda *a, **k: pytest.fail("readiness wait stopped a container"),
        )
    return clock


@pytest.mark.parametrize("startup_timeout", [None, 1804])
def test_readiness_can_wait_past_default_without_changing_default(
    monkeypatch, startup_timeout
):
    clock = _readiness_clock(monkeypatch)
    monkeypatch.setattr(
        runtime_lifecycle,
        "container_exec",
        lambda *a, **k: (0 if clock.now >= 1802 else 1, "", ""),
    )
    if startup_timeout is None:
        with pytest.raises(SystemExit) as exc:
            runtime_lifecycle.wait_for_router_health(resolve_runtime_stack())
        assert exc.value.code == 1
        assert clock.now == 1800
    else:
        runtime_lifecycle.wait_for_router_health(
            resolve_runtime_stack(), startup_timeout=startup_timeout
        )
        assert clock.now == 1802


def test_readiness_io_and_sleep_share_remaining_deadline(monkeypatch):
    clock = _readiness_clock(monkeypatch)
    budgets = []

    def logs(*args, timeout):
        budgets.append(("logs", timeout))
        clock.sleep(0.4)

    def status(*args, timeout):
        budgets.append(("status", timeout))
        clock.sleep(0.4)
        return "running"

    def execute(*args, timeout):
        budgets.append(("exec", timeout))
        clock.sleep(timeout)
        # Even a late success cannot publish ready after the deadline.
        return 0, "", ""

    monkeypatch.setattr(runtime_lifecycle, "_emit_router_startup_logs", logs)
    monkeypatch.setattr(runtime_lifecycle, "container_status_strict", status)
    monkeypatch.setattr(runtime_lifecycle, "container_exec", execute)
    with pytest.raises(SystemExit):
        runtime_lifecycle.wait_for_router_health(
            resolve_runtime_stack(), startup_timeout=1
        )
    assert [name for name, _ in budgets] == ["logs", "status", "exec"]
    assert [value for _, value in budgets] == pytest.approx([1, 0.6, 0.2])
    assert clock.now == 1


def test_setup_dashboard_uses_selected_startup_timeout(monkeypatch):
    clock = _readiness_clock(monkeypatch)
    commands = []

    def execute(container, command, *, timeout):
        commands.append(command)
        return (0 if clock.now >= 2 else 1), "", ""

    monkeypatch.setattr(runtime_lifecycle, "container_exec", execute)
    assert runtime_lifecycle.maybe_finish_setup_mode(
        True, False, resolve_runtime_stack(), startup_timeout=3
    )
    assert clock.now == 2
    assert commands[-1] == [
        "curl",
        "-f",
        "-s",
        "--max-time",
        "1.000",
        "http://localhost:8700/healthz",
    ]


@pytest.mark.parametrize(
    "value", [0, -1, True, 1.5, float("nan"), float("inf"), "7200", 10**1000]
)
def test_startup_timeout_validation_rejects_invalid_direct_calls(value):
    with pytest.raises(ValueError, match="finite positive integer"):
        runtime_lifecycle.validate_startup_timeout(value)


def test_inspect_timeout_retries_within_startup_deadline(monkeypatch):
    clock = _readiness_clock(monkeypatch)
    inspections = []
    probes = []

    def inspect(container, *, timeout):
        inspections.append(timeout)
        if len(inspections) == 1:
            clock.sleep(timeout)
            raise RuntimeError("managed container status inspection failed")
        return "running"

    def execute(*args, **kwargs):
        probes.append(clock.now)
        return 0, "", ""

    monkeypatch.setattr(runtime_lifecycle, "container_status_strict", inspect)
    monkeypatch.setattr(runtime_lifecycle, "container_exec", execute)
    runtime_lifecycle.wait_for_router_health(
        resolve_runtime_stack(), startup_timeout=10
    )
    assert inspections == [5, 3]
    assert probes == [7]
    assert clock.now == 7


def test_inspection_failure_after_ready_cannot_report_success(monkeypatch):
    _readiness_clock(monkeypatch)
    inspections = []

    def inspect(container, *, timeout):
        inspections.append(container)
        if len(inspections) > 1:
            raise RuntimeError("managed container status inspection failed")
        return "running"

    monkeypatch.setattr(runtime_lifecycle, "container_status_strict", inspect)
    monkeypatch.setattr(
        runtime_lifecycle, "container_exec", lambda *a, **k: (0, "", "")
    )
    with pytest.raises(SystemExit) as exc:
        runtime_lifecycle.wait_and_verify_runtime(
            resolve_runtime_stack(), dashboard_disabled=True, startup_timeout=10
        )
    assert exc.value.code == 1
    assert len(inspections) == 2


def _router_wait_fakes(monkeypatch, ready_after, statuses):
    """/ready answers 503 (curl exit 22) until ready_after probes; each
    /startup-status read returns the next of statuses."""
    _readiness_clock(monkeypatch)
    calls = {"ready": 0, "status": [], "logs": 0}

    def execute(_container, command, *, timeout):
        assert 0 < timeout <= 5
        if command[-1].endswith("/startup-status"):
            calls["status"].append(command)
            return (
                0,
                json.dumps(statuses[min(len(calls["status"]), len(statuses)) - 1]),
                "",
            )
        calls["ready"] += 1
        return (0 if calls["ready"] > ready_after else 22), "", ""

    def logs(*_args, **_kwargs):
        calls["logs"] += 1

    monkeypatch.setattr(runtime_lifecycle, "container_exec", execute)
    monkeypatch.setattr(runtime_lifecycle, "container_logs", logs)
    return calls


def test_router_wait_says_which_model_deployments_are_still_loading(
    monkeypatch, capsys
):
    loading = (
        "Waiting for Router-managed model deployments, 0 of 1 ready: "
        "decider (vllm-sr/Decision-2.0-Kai-0.6B) loading"
    )
    warming = loading.replace("loading", "warming")
    calls = _router_wait_fakes(
        monkeypatch,
        ready_after=3,
        statuses=[
            {"phase": "loading_model_deployments", "message": loading},
            {"phase": "loading_model_deployments", "message": loading},
            {"phase": "loading_model_deployments", "message": warming},
        ],
    )

    runtime_lifecycle.wait_for_router_health(resolve_runtime_stack())

    err = " ".join(capsys.readouterr().err.split())
    assert err.count(loading) == 1
    assert err.count(warming) == 1
    assert "Router is ready" in err
    assert calls["status"][0] == [
        "curl",
        "-s",
        "--max-time",
        "5.000",
        "http://localhost:8080/startup-status",
    ]


def test_router_wait_stops_at_once_when_startup_failed(monkeypatch, capsys):
    message = (
        'create ExtProc server: model_runtime deployment "decider": '
        "model runtime is not ready: model decider failed to load: out of memory"
    )
    calls = _router_wait_fakes(
        monkeypatch,
        ready_after=100,
        statuses=[{"phase": "error", "ready": False, "message": message}],
    )

    with pytest.raises(SystemExit) as exc:
        runtime_lifecycle.wait_for_router_health(resolve_runtime_stack())

    assert exc.value.code == 1
    assert calls["ready"] == 1
    assert calls["logs"] == 1
    err = " ".join(capsys.readouterr().err.split())
    assert f"Router startup failed: {message}" in err


def test_router_wait_reads_startup_status_only_when_the_router_answers(monkeypatch):
    _readiness_clock(monkeypatch)
    commands = []

    def execute(_container, command, *, timeout):
        commands.append(command[-1])
        # Connection refused: the management API is not listening yet.
        return (7 if len(commands) < 3 else 0), "", ""

    monkeypatch.setattr(runtime_lifecycle, "container_exec", execute)
    runtime_lifecycle.wait_for_router_health(resolve_runtime_stack())
    assert all(endpoint.endswith("/ready") for endpoint in commands)


def test_router_startup_status_reads_with_the_readiness_credential():
    command = runtime_lifecycle._router_management_command(
        "/startup-status", 9090, "CATALOG_MANAGEMENT_TOKEN", 5.0
    )
    assert command[:2] == ["sh", "-c"]
    assert 'curl -s --max-time "$3" -H @-' in command[2]
    assert command[-3:] == [
        "CATALOG_MANAGEMENT_TOKEN",
        "http://localhost:9090/startup-status",
        "5.000",
    ]


def test_engine_summary_uses_published_native_name_port_and_key_placeholder(capsys):
    config = {
        "global": {
            "router": {"enabled": False},
            "model_catalog": {
                "deployments": {
                    "primary": {
                        "provider": "model_runtime",
                        "artifact": "private/model",
                        "public_name": "judgment",
                    }
                }
            },
        }
    }
    config["entrypoints"] = [
        {
            "api": "systemone",
            "model_names": ["judgment"],
            "recipe": "default",
            "client_auth": {"type": "bearer_api_key", "api_key_envs": ["CLIENT_KEY"]},
        }
    ]
    runtime_lifecycle.log_runtime_summary(
        [
            {
                "name": "chat-only",
                "port": 8899,
                "apis": {"chat_completions": {"models": ["vllm-sr/auto"]}},
            },
            {
                "name": "native",
                "port": 8900,
                "tls": {"cert_file": "server.crt"},
                "apis": {"systemone": {"models": ["judgment"]}},
            },
        ],
        resolve_runtime_stack(stack_name="native-test", port_offset=200),
        dashboard_disabled=True,
        enable_observability=False,
        config=config,
    )
    output = capsys.readouterr().out
    assert "https://localhost:9100/v1/systemone" in output
    assert '"model": "judgment"' in output
    assert '"type": "noul"' in output
    assert "Authorization: Bearer $VLLM_SR_API_KEY" in output
    assert "private/model" not in output and "secret-do-not-print" not in output
    assert "/v1/chat/completions" not in output and "vllm-sr/auto" not in output


@pytest.mark.parametrize(
    "listeners", [[], [{"port": 8899}], [{"port": 8899, "systemone": {"models": []}}]]
)
def test_engine_summary_without_native_grants_does_not_invent_an_example(
    listeners, capsys
):
    runtime_lifecycle._print_curl_example(
        listeners, resolve_runtime_stack(), {"global": {"router": {"enabled": False}}}
    )
    output = capsys.readouterr().out
    assert "Configure listeners[].apis.systemone" in output
    assert "curl" not in output and '"model"' not in output


class _RecordingLog:
    def __init__(self):
        self.errors = []

    def error(self, message):
        self.errors.append(message)

    def info(self, _message):
        pass


# Docker Desktop on Windows, port 3100 inside a Hyper-V/WSL excluded range.
# The wording differs between Docker Desktop releases.
_DOCKER_DESKTOP_RESERVED_PORT = [
    "docker: Error response from daemon: ports are not available: exposing port "
    "TCP 127.0.0.1:3100 -> 127.0.0.1:0: /forwards/expose returned unexpected "
    "status: 500",
    "docker: Error response from daemon: ports are not available: exposing port "
    "TCP 127.0.0.1:3100 -> 127.0.0.1:0: listen tcp4 127.0.0.1:3100: bind: An "
    "attempt was made to access a socket in a way forbidden by its access "
    "permissions.",
]


def _start_observability_with_failing(monkeypatch, failing_service, stderr):
    recorded = _RecordingLog()
    monkeypatch.setattr(runtime_lifecycle, "log", recorded)
    for service in ("jaeger", "prometheus", "grafana"):
        result = (125, "", stderr) if service == failing_service else (0, "", "")
        monkeypatch.setattr(
            runtime_lifecycle,
            f"container_start_{service}",
            lambda *_args, _result=result, **_kwargs: _result,
        )
    stack = resolve_runtime_stack(port_offset=100)
    with pytest.raises(SystemExit):
        runtime_lifecycle.start_observability_stack(True, "net", "/tmp", {}, stack)
    return recorded.errors, stack


@pytest.mark.parametrize("stderr", _DOCKER_DESKTOP_RESERVED_PORT)
def test_observability_port_bind_failure_names_port_and_ways_out(monkeypatch, stderr):
    errors, stack = _start_observability_with_failing(monkeypatch, "grafana", stderr)

    assert errors[0].startswith("Failed to start Grafana:")
    hint = errors[1]
    assert f"host port {stack.grafana_port}." in hint
    assert "excludedportrange" in hint
    assert "VLLM_SR_PORT_OFFSET" in hint
    assert "--minimal" in hint


@pytest.mark.parametrize(
    "stderr",
    [
        "Bind for 127.0.0.1:16786 failed: port is already allocated",
        "listen tcp4 127.0.0.1:4417: bind: address already in use",
    ],
)
def test_observability_port_bind_hint_lists_every_published_port(monkeypatch, stderr):
    errors, stack = _start_observability_with_failing(monkeypatch, "jaeger", stderr)

    assert f"host ports {stack.jaeger_otlp_port}, {stack.jaeger_ui_port}." in errors[1]


def test_observability_failure_without_port_bind_gets_no_port_hint(monkeypatch):
    errors, _stack = _start_observability_with_failing(
        monkeypatch, "prometheus", "Unable to find image: pull access denied"
    )

    assert errors == [
        "Failed to start Prometheus: Unable to find image: pull access denied"
    ]
