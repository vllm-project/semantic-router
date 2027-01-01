#!/usr/bin/env python3
"""Render the chart in both gateway modes and assert what each one deploys."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

RELEASE = "gw"
ROUTER = f"{RELEASE}-semantic-router"
LISTENER_PORT = 8899
API_PORT = 8080
CUSTOM_GRPC_PORT = 50061
CUSTOM_METRICS_PORT = 9191
CLI_LISTENER = {"name": "http-8899", "address": "0.0.0.0", "port": 8899}


def render(chart: str, values: dict | None = None, *sets: str) -> list[dict]:
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as handle:
        yaml.safe_dump(values or {}, handle)
        handle.flush()
        command = ["helm", "template", RELEASE, chart, "-f", handle.name]
        for value in sets:
            command += ["--set", value]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RenderError(result.stderr)
    return [doc for doc in yaml.safe_load_all(result.stdout) if isinstance(doc, dict)]


class RenderError(Exception):
    pass


def render_fails(chart: str, values: dict | None, expected: str, *sets: str) -> None:
    try:
        render(chart, values, *sets)
    except RenderError as error:
        assert expected in str(error), f"expected {expected!r} in: {error}"
        return
    raise AssertionError(f"render should fail with {expected!r}")


def find(documents: list[dict], kind: str, name: str) -> dict | None:
    for document in documents:
        if document["kind"] == kind and document["metadata"]["name"] == name:
            return document
    return None


def router_container(documents: list[dict]) -> dict:
    deployment = find(documents, "Deployment", ROUTER)
    assert deployment, "Router Deployment missing"
    return deployment["spec"]["template"]["spec"]["containers"][0]


def router_volumes(documents: list[dict]) -> list[dict]:
    deployment = find(documents, "Deployment", ROUTER)
    return deployment["spec"]["template"]["spec"]["volumes"]


def service_ports(documents: list[dict], name: str = ROUTER) -> dict[str, tuple]:
    service = find(documents, "Service", name)
    assert service, f"Service {name} missing"
    return {p["name"]: (p["port"], p["targetPort"]) for p in service["spec"]["ports"]}


def probe_targets(container: dict) -> dict[str, dict]:
    targets = {}
    for probe in ("startupProbe", "livenessProbe", "readinessProbe"):
        handler = {
            k: v
            for k, v in container[probe].items()
            if k in ("httpGet", "grpc", "tcpSocket")
        }
        targets[probe] = handler
    return targets


def dashboard_env(documents: list[dict]) -> dict[str, str]:
    deployment = find(documents, "Deployment", f"{ROUTER}-dashboard")
    assert deployment, "Dashboard Deployment missing"
    env = deployment["spec"]["template"]["spec"]["containers"][0]["env"]
    return {entry["name"]: entry.get("value") for entry in env}


def check_standalone_default(chart: str) -> None:
    documents = render(chart)
    container = router_container(documents)
    assert container["args"][:2] == [
        "-gateway=standalone",
        "-listener-address=0.0.0.0",
    ], container["args"]
    ports = {p["name"]: p["containerPort"] for p in container["ports"]}
    assert ports == {"http-8899": 8899, "metrics": 9190, "classify-api": 8080}, ports
    assert probe_targets(container) == {
        "startupProbe": {
            "httpGet": {"path": "/ready", "port": "http-8899", "scheme": "HTTP"}
        },
        "livenessProbe": {
            "httpGet": {"path": "/health", "port": "http-8899", "scheme": "HTTP"}
        },
        "readinessProbe": {
            "httpGet": {"path": "/ready", "port": "http-8899", "scheme": "HTTP"}
        },
    }, probe_targets(container)
    assert service_ports(documents) == {
        "http-8899": (8899, "http-8899"),
        "classify-api": (8080, 8080),
    }
    assert (
        find(documents, "Service", f"{ROUTER}-headless") is None
    ), "standalone renders no ext_proc headless Service"
    assert all(volume["name"] != "listener-tls" for volume in router_volumes(documents))


def check_extproc(chart: str) -> None:
    documents = render(chart, None, "gateway.mode=extproc")
    container = router_container(documents)
    assert container["args"] == [
        "-gateway=extproc",
        "-port=50051",
        "-metrics-port=9190",
        "--secure=false",
    ], container["args"]
    ports = {p["name"]: p["containerPort"] for p in container["ports"]}
    assert ports == {"grpc": 50051, "metrics": 9190, "classify-api": 8080}, ports
    assert probe_targets(container) == {
        "startupProbe": {"grpc": {"port": 50051}},
        "livenessProbe": {"tcpSocket": {"port": 50051}},
        "readinessProbe": {"grpc": {"port": 50051}},
    }, probe_targets(container)
    assert service_ports(documents) == {
        "grpc": (50051, 50051),
        "classify-api": (8080, 8080),
    }
    assert service_ports(documents, f"{ROUTER}-headless") == {"grpc": (50051, 50051)}


def check_extproc_target_port(chart: str) -> None:
    # The Router binds ext_proc on -port, so a new target port must reach its
    # command line along with the Services, container port and probes.
    documents = render(
        chart,
        {"service": {"grpc": {"targetPort": CUSTOM_GRPC_PORT}}},
        "gateway.mode=extproc",
    )
    container = router_container(documents)
    assert container["args"] == [
        "-gateway=extproc",
        f"-port={CUSTOM_GRPC_PORT}",
        "-metrics-port=9190",
        "--secure=false",
    ], container["args"]
    ports = {p["name"]: p["containerPort"] for p in container["ports"]}
    assert ports["grpc"] == CUSTOM_GRPC_PORT, ports
    assert probe_targets(container) == {
        "startupProbe": {"grpc": {"port": CUSTOM_GRPC_PORT}},
        "livenessProbe": {"tcpSocket": {"port": CUSTOM_GRPC_PORT}},
        "readinessProbe": {"grpc": {"port": CUSTOM_GRPC_PORT}},
    }, probe_targets(container)
    assert service_ports(documents)["grpc"] == (50051, CUSTOM_GRPC_PORT)
    assert service_ports(documents, f"{ROUTER}-headless") == {
        "grpc": (50051, CUSTOM_GRPC_PORT)
    }

    # Remapping only the Service port leaves the Router and probes on 50051.
    documents = render(
        chart, {"service": {"grpc": {"port": CUSTOM_GRPC_PORT}}}, "gateway.mode=extproc"
    )
    container = router_container(documents)
    assert "-port=50051" in container["args"], container["args"]
    assert probe_targets(container)["readinessProbe"] == {"grpc": {"port": 50051}}
    assert service_ports(documents)["grpc"] == (CUSTOM_GRPC_PORT, 50051)

    # A Router -port in args that disagrees with the target port fails the
    # render, in either of the Router's forms (-port=N and -port N).
    for args in (
        [f"-port={CUSTOM_GRPC_PORT}"],
        [f"--port={CUSTOM_GRPC_PORT}"],
        ["-port", str(CUSTOM_GRPC_PORT)],
        ["--port", str(CUSTOM_GRPC_PORT)],
    ):
        render_fails(
            chart,
            {"args": ["--secure=false", *args]},
            "must match service.grpc.targetPort (50051)",
            "gateway.mode=extproc",
        )
    render_fails(
        chart,
        {"args": ["--secure=false", "-port"]},
        "args set -port without a value",
        "gateway.mode=extproc",
    )

    # Releases that worked around the bug with a matching -port in args keep
    # upgrading, whichever form they used.
    for args in (
        [f"-port={CUSTOM_GRPC_PORT}"],
        [f"--port={CUSTOM_GRPC_PORT}"],
        ["-port", str(CUSTOM_GRPC_PORT)],
        ["--port", str(CUSTOM_GRPC_PORT)],
    ):
        container = router_container(
            render(
                chart,
                {
                    "args": ["--secure=false", *args],
                    "service": {"grpc": {"targetPort": CUSTOM_GRPC_PORT}},
                },
                "gateway.mode=extproc",
            )
        )
        assert container["args"][:2] == [
            "-gateway=extproc",
            f"-port={CUSTOM_GRPC_PORT}",
        ], container["args"]
        assert probe_targets(container)["readinessProbe"] == {
            "grpc": {"port": CUSTOM_GRPC_PORT}
        }, probe_targets(container)

    # A TLS ext_proc listener is probed over TCP on the same target port.
    container = router_container(
        render(
            chart,
            {
                "args": ["--secure=true"],
                "service": {"grpc": {"targetPort": CUSTOM_GRPC_PORT}},
            },
            "gateway.mode=extproc",
        )
    )
    assert probe_targets(container) == {
        "startupProbe": {"tcpSocket": {"port": CUSTOM_GRPC_PORT}},
        "livenessProbe": {"tcpSocket": {"port": CUSTOM_GRPC_PORT}},
        "readinessProbe": {"tcpSocket": {"port": CUSTOM_GRPC_PORT}},
    }, probe_targets(container)

    # A standalone Router serves its listeners: it gets no ext_proc port, and
    # args are not checked against service.grpc.targetPort.
    container = router_container(render(chart))
    assert not any(
        re.match(r"^--?port(=|$)", arg) for arg in container["args"]
    ), container["args"]
    render(chart, {"args": ["--secure=false", "-port=1"]})


def check_metrics_target_port(chart: str) -> None:
    # The Router binds metrics on -metrics-port, so a new target port must
    # reach its command line along with the metrics Service and container port.
    for mode in ("standalone", "extproc"):
        documents = render(
            chart,
            {"service": {"metrics": {"targetPort": CUSTOM_METRICS_PORT}}},
            f"gateway.mode={mode}",
        )
        container = router_container(documents)
        assert f"-metrics-port={CUSTOM_METRICS_PORT}" in container["args"], (
            mode,
            container["args"],
        )
        ports = {p["name"]: p["containerPort"] for p in container["ports"]}
        assert ports["metrics"] == CUSTOM_METRICS_PORT, (mode, ports)
        metrics = service_ports(documents, f"{ROUTER}-metrics")
        assert metrics == {"metrics": (9190, CUSTOM_METRICS_PORT)}, (mode, metrics)

        # A -metrics-port in args that disagrees with the target port fails
        # the render, in either of the Router's forms.
        for args in (["-metrics-port=1"], ["--metrics-port", "1"]):
            render_fails(
                chart,
                {"args": ["--secure=false", *args]},
                "must match service.metrics.targetPort (9190)",
                f"gateway.mode={mode}",
            )
        render_fails(
            chart,
            {"args": ["--secure=false", "-metrics-port"]},
            "args set -metrics-port without a value",
            f"gateway.mode={mode}",
        )

        # The Router turns metrics off for a port of 0 or less, so that stays
        # allowed in args.
        for args in (["-metrics-port=0"], ["--metrics-port", "-1"]):
            render(chart, {"args": ["--secure=false", *args]}, f"gateway.mode={mode}")

        # Releases that worked around the bug with a matching -metrics-port
        # in args keep upgrading.
        render(
            chart,
            {
                "args": ["--secure=false", f"-metrics-port={CUSTOM_METRICS_PORT}"],
                "service": {"metrics": {"targetPort": CUSTOM_METRICS_PORT}},
            },
            f"gateway.mode={mode}",
        )


def check_extproc_grpc_tls(chart: str) -> None:
    # kubelet's native gRPC probe speaks plaintext, so a TLS ext_proc listener
    # refuses it: the startup check fails until the container is killed, and a
    # readiness check keeps the Pod out of Service traffic. The Operator
    # answers the same listener with a TCP probe.
    container = router_container(
        render(chart, {"args": ["--secure=true"]}, "gateway.mode=extproc")
    )
    assert probe_targets(container) == {
        "startupProbe": {"tcpSocket": {"port": 50051}},
        "livenessProbe": {"tcpSocket": {"port": 50051}},
        "readinessProbe": {"tcpSocket": {"port": 50051}},
    }, probe_targets(container)

    # The Router's own flag syntax and last-value-wins behavior apply, and a
    # bare "--" ends its arguments.
    for args, expected in (
        (["--secure=false"], "grpc"),
        (["--secure=true"], "tcpSocket"),
        (["--secure=true", "--secure=false"], "grpc"),
        (["--secure=false", "--secure=true"], "tcpSocket"),
        (["--secure"], "tcpSocket"),
        (["-secure=true"], "tcpSocket"),
        (["--secure=1"], "tcpSocket"),
        (["--secure=0"], "grpc"),
        (["--", "--secure=true"], "grpc"),
        (["--secure=true", "--"], "tcpSocket"),
    ):
        container = router_container(
            render(chart, {"args": args}, "gateway.mode=extproc")
        )
        got = next(iter(probe_targets(container)["startupProbe"]))
        assert got == expected, (args, got, expected)

    # A standalone Router answers HTTP, so ext_proc TLS changes nothing there.
    container = router_container(render(chart, {"args": ["--secure=true"]}))
    assert probe_targets(container)["startupProbe"] == {
        "httpGet": {"path": "/ready", "port": "http-8899", "scheme": "HTTP"}
    }, probe_targets(container)


def check_listener_ports_fail_closed(chart: str) -> None:
    def config_with(*listeners: dict) -> dict:
        return {"config": {"listeners": list(listeners)}}

    render_fails(
        chart,
        config_with({"name": "api", "port": 8080}),
        "listener api uses port 8080, which the Router API",
    )
    render_fails(
        chart, config_with({"name": "m", "port": 9190}), "which the Router metrics"
    )
    render_fails(
        chart,
        config_with({"name": "grpc-50051", "port": 50051}),
        "which the ext_proc port",
    )
    render_fails(
        chart,
        config_with({"name": "a", "port": 8899}, {"name": "b", "port": 8899}),
        "which listener a already takes",
    )
    render_fails(
        chart,
        {"configOverride": {"version": "v0.3", "listeners": []}},
        "the config has none",
    )
    render(
        chart,
        {"configOverride": {"version": "v0.3", "listeners": []}},
        "gateway.mode=extproc",
    )
    render_fails(chart, None, "standalone", "gateway.mode=native")
    render_fails(
        chart,
        {"args": ["--secure=false", "-gateway=extproc"]},
        "set gateway.mode instead",
    )


def check_listener_tls(chart: str) -> None:
    tls = {"cert_file": "certs/tls.crt", "key_file": "certs/tls.key"}
    https = {"name": "https-8443", "address": "0.0.0.0", "port": 8443, "tls": tls}
    render_fails(
        chart, {"config": {"listeners": [https]}}, "set gateway.tls.secretName"
    )

    documents = render(
        chart,
        {
            "config": {"listeners": [https]},
            "gateway": {"tls": {"secretName": "router-tls"}},
        },
    )
    container = router_container(documents)
    mounts = [
        mount for mount in container["volumeMounts"] if mount["name"] == "listener-tls"
    ]
    assert mounts == [
        {"name": "listener-tls", "mountPath": "/app/config/certs", "readOnly": True}
    ], mounts
    volumes = [
        volume
        for volume in router_volumes(documents)
        if volume["name"] == "listener-tls"
    ]
    assert volumes == [
        {"name": "listener-tls", "secret": {"secretName": "router-tls"}}
    ], volumes
    assert probe_targets(container)["readinessProbe"] == {
        "httpGet": {"path": "/ready", "port": "https-8443", "scheme": "HTTPS"}
    }
    assert service_ports(documents)["https-8443"] == (8443, "https-8443")

    mixed = {
        "config": {"listeners": [https, CLI_LISTENER]},
        "gateway": {"tls": {"secretName": "router-tls"}},
    }
    container = router_container(render(chart, mixed))
    assert probe_targets(container)["livenessProbe"]["httpGet"]["port"] == "http-8899"


def check_cli_kubernetes_values(chart: str) -> None:
    # The keys the CLI's kubernetes target writes for --gateway and --platform.
    for platform, repository, resource in (
        ("rocm", "ghcr.io/vllm-project/semantic-router/vllm-sr-rocm", "amd.com/gpu"),
        (
            "cuda",
            "ghcr.io/vllm-project/semantic-router/vllm-sr-cuda",
            "nvidia.com/gpu",
        ),
    ):
        for mode, gpus in (("standalone", 1), ("extproc", 1), ("standalone", 2)):
            values = {
                "gateway": {"mode": mode},
                "image": {"repository": repository},
                "resources": {"limits": {resource: gpus}, "requests": {resource: gpus}},
                "configOverride": {"version": "v0.3", "listeners": [CLI_LISTENER]},
            }
            container = router_container(render(chart, values))
            assert container["image"].startswith(repository + ":"), (
                platform,
                container["image"],
            )
            assert container["args"][0] == f"-gateway={mode}", (
                platform,
                container["args"],
            )
            limits = container["resources"]["limits"]
            assert (
                limits[resource] == gpus and "memory" in limits and "cpu" in limits
            ), (
                platform,
                limits,
            )
            assert container["resources"]["requests"][resource] == gpus, (
                platform,
                container["resources"],
            )


def check_dashboard_and_ingress(chart: str) -> None:
    enabled = {"dashboard": {"enabled": True}, "ingress": {"enabled": True}}
    documents = render(chart, enabled)
    env = dashboard_env(documents)
    assert env["VLLM_SR_GATEWAY"] == "standalone", env
    assert env["TARGET_ENVOY_URL"] == f"http://{ROUTER}:8899", env
    ingress = find(documents, "Ingress", ROUTER)
    assert (
        ingress["spec"]["rules"][0]["http"]["paths"][0]["backend"]["service"]["port"][
            "number"
        ]
        == LISTENER_PORT
    )

    documents = render(chart, enabled, "gateway.mode=extproc")
    env = dashboard_env(documents)
    assert env["VLLM_SR_GATEWAY"] == "extproc" and "TARGET_ENVOY_URL" not in env, env
    ingress = find(documents, "Ingress", ROUTER)
    assert (
        ingress["spec"]["rules"][0]["http"]["paths"][0]["backend"]["service"]["port"][
            "number"
        ]
        == API_PORT
    )


def check_config_override_version(chart: str) -> None:
    # A configOverride without a version gets the schema the Router loads.
    source = Path(__file__).resolve().parents[2] / (
        "src/semantic-router/pkg/config/canonical_config.go"
    )
    current = re.search(
        r'CanonicalConfigVersion = "([^"]+)"', source.read_text()
    ).group(1)
    documents = render(chart, {"configOverride": {"listeners": [CLI_LISTENER]}})
    config_map = find(documents, "ConfigMap", f"{ROUTER}-config")
    config = yaml.safe_load(config_map["data"]["config.yaml"])
    assert config["version"] == current, (config["version"], current)


CHECKS = (
    check_standalone_default,
    check_extproc,
    check_extproc_target_port,
    check_metrics_target_port,
    check_extproc_grpc_tls,
    check_listener_ports_fail_closed,
    check_listener_tls,
    check_cli_kubernetes_values,
    check_dashboard_and_ingress,
    check_config_override_version,
)


def main() -> None:
    chart = (
        sys.argv[1]
        if len(sys.argv) > 1
        else str(Path(__file__).parent / "semantic-router")
    )
    for check in CHECKS:
        check(chart)
        print(json.dumps({"check": check.__name__, "status": "ok"}))


if __name__ == "__main__":
    main()
