"""Run the workload Dashboard and SDK example against a private host Postgres."""

import argparse
import fcntl
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from http import HTTPStatus
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from provider import targets

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FRONTEND = ROOT / "dashboard" / "frontend"
BACKEND = ROOT / "dashboard" / "backend"
MAX_PORT = 65535


def port(value):
    number = int(value)
    if not 1 <= number <= MAX_PORT:
        raise argparse.ArgumentTypeError("Port must be between 1 and 65535")
    return number


def command(name):
    path = shutil.which(name)
    if not path:
        raise RuntimeError(f"Install {name} and make it available on PATH.")
    return path


def run(args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def credentials(state):
    path = state / "credentials.json"
    if path.exists():
        return json.loads(path.read_text())
    values = {
        "SR_BENCH_TOKEN": secrets.token_urlsafe(32),
        "DASHBOARD_JWT_SECRET": secrets.token_urlsafe(48),
        "DASHBOARD_ADMIN_EMAIL": "workload@localhost.test",
        "DASHBOARD_ADMIN_PASSWORD": secrets.token_urlsafe(18),
    }
    # State lives inside a private directory and the login is written atomically.
    pending = path.with_suffix(".new")
    pending.write_text(json.dumps(values))
    pending.replace(path)
    return values


def stop_process(process, sig):
    if process.poll() is None:
        process.send_signal(sig)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def start_process(stack, name, args, state, *, env=None, stop_signal=signal.SIGTERM):
    stream = stack.enter_context((state / f"{name}.log").open("a"))
    process = subprocess.Popen(
        args,
        cwd=state,
        env=env,
        stdout=stream,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    stack.callback(stop_process, process, stop_signal)
    return process


def wait_for(process, check, log):
    deadline = time.monotonic() + 35
    while time.monotonic() < deadline and process.poll() is None:
        try:
            if check():
                return
        except (OSError, URLError, ValueError):
            pass
        time.sleep(0.2)
    raise RuntimeError(f"Startup did not become ready. Inspect {log}.")


def http_ready(url, headers=None, field=None):
    with urlopen(Request(url, headers=headers or {}), timeout=2) as response:
        return (
            json.load(response).get(field) is True
            if field
            else response.status == HTTPStatus.OK
        )


def prepare_tools(state, python):
    uv, npm, go = (command(name) for name in ("uv", "npm", "go"))
    if not python.exists():
        run([uv, "venv", "--python", sys.executable, str(python.parent.parent)])
    sdk = ROOT / "src" / "vllm-sr" / "sdk"
    run(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(python),
            "-r",
            str(ROOT / "src" / "vllm-sr" / "requirements.txt"),
            "psycopg[binary]>=3.2,<4",
            "-e",
            f"{sdk}[quickstart]",
        ]
    )
    if not (FRONTEND / "node_modules" / ".bin" / "vite").exists():
        run([npm, "ci", "--no-audit", "--no-fund"], cwd=FRONTEND)
    output = state / "frontend"
    if output.is_symlink():
        raise RuntimeError(
            f"Quickstart frontend output must be a local directory: {output}"
        )
    run(
        [npm, "run", "build", "--", "--outDir", str(output), "--emptyOutDir"],
        cwd=FRONTEND,
    )
    binary = state / "dashboard"
    run([go, "build", "-o", str(binary), "."], cwd=BACKEND)
    return binary


def prepare_database(stack, state):
    bin_dir = Path(
        subprocess.check_output([command("pg_config"), "--bindir"], text=True).strip()
    )
    for name in ("postgres", "initdb", "pg_isready"):
        if not (bin_dir / name).is_file():
            raise RuntimeError(
                "Install PostgreSQL server tools (postgres, initdb and pg_isready)."
            )
    data = state / "postgres"
    if not (data / "PG_VERSION").exists():
        run(
            [
                str(bin_dir / "initdb"),
                "-D",
                str(data),
                "-U",
                "workload",
                "--encoding=UTF8",
                "--locale=C",
                "--auth-local=trust",
                "--auth-host=reject",
            ]
        )
    socket_dir = stack.enter_context(
        tempfile.TemporaryDirectory(prefix="vsrpg-", dir="/tmp")
    )
    proc = start_process(
        stack,
        "postgres",
        [
            str(bin_dir / "postgres"),
            "-D",
            str(data),
            "-k",
            socket_dir,
            "-c",
            "listen_addresses=",
        ],
        state,
        stop_signal=signal.SIGINT,
    )

    def ready():
        result = subprocess.run(
            [str(bin_dir / "pg_isready"), "-h", socket_dir, "-U", "workload"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=2,
        )
        return result.returncode == 0

    wait_for(proc, ready, state / "postgres.log")
    dsn = "postgresql:///postgres?" + urlencode(
        {"host": socket_dir, "user": "workload"}
    )
    return dsn, proc


def serve(options, state, python):
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    if state.is_symlink() or state.stat().st_mode & 0o077:
        raise RuntimeError(f"Use a private state directory (mode 0700): {state}")
    with ExitStack() as stack:
        lock = stack.enter_context((state / "quickstart.lock").open("w"))
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"A quickstart already uses {state}.") from exc
        binary = prepare_tools(state, python)
        values = credentials(state)
        dsn, postgres = prepare_database(stack, state)
        bench = state / "bench"
        bench.mkdir(mode=0o700, exist_ok=True)
        registry = bench / "targets.json"
        fixture = targets(options.provider_port)
        configured = json.loads(registry.read_text()) if registry.exists() else []
        reserved_ids = {target["id"] for target in fixture}
        registry.write_text(
            json.dumps([t for t in configured if t["id"] not in reserved_ids] + fixture)
        )
        capture_origin = f"http://127.0.0.1:{options.capture_port}"
        dashboard_origin = f"http://127.0.0.1:{options.dashboard_port}"
        simulator = start_process(
            stack,
            "simulator",
            [
                str(python),
                str(HERE / "provider.py"),
                str(options.provider_port),
            ],
            state,
        )
        service = start_process(
            stack,
            "sr-bench",
            [
                str(python),
                "-m",
                "cli.sr_bench.service",
                "--port",
                str(options.capture_port),
                "--store",
                str(bench),
            ],
            state,
            env={
                **os.environ,
                "SR_BENCH_TOKEN": values["SR_BENCH_TOKEN"],
                "SR_BENCH_TOKEN_ENV": "SR_BENCH_TOKEN",
                "PYTHONPATH": str(ROOT / "src" / "vllm-sr"),
                "SR_WORKLOAD_DATABASE_URL": dsn,
                "SR_WORKLOAD_CAPTURE_ORIGIN": capture_origin,
            },
        )
        wait_for(
            service,
            lambda: http_ready(
                capture_origin + "/api/sr-bench/v1/workloads/status",
                {"Authorization": "Bearer " + values["SR_BENCH_TOKEN"]},
                "comparison_enabled",
            ),
            state / "sr-bench.log",
        )
        config = state / "config.yaml"
        if not config.exists():
            shutil.copyfile(ROOT / "config" / "config.yaml", config)
        dashboard = start_process(
            stack,
            "dashboard",
            [
                str(binary),
                "--port",
                str(options.dashboard_port),
                "--static",
                str(state / "frontend"),
                "--config",
                str(config),
                "--auth-db",
                str(state / "auth.db"),
            ],
            state,
            env={
                **os.environ,
                **values,
                "SR_BENCH_URL": capture_origin,
                "DASHBOARD_BIND_ADDRESS": "127.0.0.1",
                "SR_BENCH_TOKEN_ENV": "SR_BENCH_TOKEN",
                "VLLM_SR_CONFIG_BASE_DIR": str(ROOT),
                "TARGET_ROUTER_API_URL": "http://127.0.0.1:1",
                "TARGET_ENVOY_URL": "http://127.0.0.1:1",
            },
        )
        wait_for(
            dashboard,
            lambda: http_ready(dashboard_origin + "/healthz"),
            state / "dashboard.log",
        )
        if simulator.poll() is not None:
            raise RuntimeError(f"Simulator stopped. Inspect {state / 'simulator.log'}.")
        login = state / "login.txt"
        login.write_text(
            f"Email: {values['DASHBOARD_ADMIN_EMAIL']}\nPassword: {values['DASHBOARD_ADMIN_PASSWORD']}\n"
        )
        print(f"Dashboard: {dashboard_origin}/evaluation?view=workload")
        print(f"Login: {login}")
        print("Use Ctrl+C to stop. Project data and reports are preserved.")
        while all(
            proc.poll() is None for proc in (dashboard, service, simulator, postgres)
        ):
            time.sleep(0.5)
        raise RuntimeError(f"A service stopped. Inspect the logs under {state}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "sample"))
    parser.add_argument(
        "--state", type=Path, default=ROOT / ".agent-harness" / "workload-quickstart"
    )
    parser.add_argument("--dashboard-port", type=port, default=18710)
    parser.add_argument("--capture-port", type=port, default=18100)
    parser.add_argument("--provider-port", type=port, default=18101)
    options = parser.parse_args()
    state = options.state.expanduser().absolute()
    python = state / "venv" / "bin" / "python"
    os.umask(0o077)
    signal.signal(signal.SIGTERM, lambda *_: signal.raise_signal(signal.SIGINT))
    try:
        if options.action == "start":
            serve(options, state, python)
        elif not python.exists():
            raise RuntimeError("Start the quickstart once to install the SDK.")
        else:
            env = {
                **os.environ,
                "SR_EVAL_ENDPOINT": f"http://127.0.0.1:{options.capture_port}",
            }
            run(
                [str(python), str(HERE / "sample.py"), str(options.provider_port)],
                env=env,
            )
    except KeyboardInterrupt:
        print("\nLocal quickstart stopped.")
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
        parser.exit(1, f"Quickstart: {exc}\n")


if __name__ == "__main__":
    main()
