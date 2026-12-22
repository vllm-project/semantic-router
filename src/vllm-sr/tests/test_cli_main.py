import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

BootstrapResult = importlib.import_module("cli.bootstrap").BootstrapResult
runtime_commands = importlib.import_module("cli.commands.runtime")
runtime_config_mutation = importlib.import_module(
    "cli.commands.runtime_config_mutation"
)
config_schema = importlib.import_module("cli.config_schema")
serve_config = importlib.import_module("cli.commands.runtime_serve_config")
main = importlib.import_module("cli.main").main
recipe_package = importlib.import_module("cli.recipe_package")
runtime_config_lock = importlib.import_module("cli.runtime_config_lock")
runtime_lifecycle = importlib.import_module("cli.runtime_lifecycle")

_PYPROJECT_VERSION_PATTERN = re.compile(
    r'^version = "(?P<version>[^"]+)"$', re.MULTILINE
)


@pytest.fixture
def no_running_containers(monkeypatch):
    """Exercise config replacement without depending on a host Docker daemon."""
    monkeypatch.setattr(runtime_lifecycle, "get_container_runtime", lambda: "docker")
    monkeypatch.setattr(
        runtime_lifecycle, "container_status_strict", lambda _name: "not found"
    )


def _project_version() -> str:
    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    match = _PYPROJECT_VERSION_PATTERN.search(
        pyproject_path.read_text(encoding="utf-8")
    )
    assert match is not None
    return match.group("version")


def test_cli_help_lists_registered_commands():
    runner = CliRunner()

    result = runner.invoke(main, ["--help"])

    assert result.exit_code == 0
    for command_name in (
        "serve",
        "config",
        "route",
        "request",
        "benchmark",
        "optimize",
        "status",
        "logs",
        "stop",
        "dashboard",
        "recipe",
        "storage",
    ):
        assert command_name in result.output
    for retired_name in ("validate", "eval", "chat", "rag"):
        assert f"  {retired_name} " not in result.output
    assert " init" not in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["--help"],
        ["--version"],
        ["optimize", "recipe-learning", "--help"],
    ],
)
def test_cli_loads_with_malformed_port_offset(args):
    # A fresh interpreter, because the defect is evaluation at import time.
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(PROJECT_ROOT)
    environment["VLLM_SR_PORT_OFFSET"] = "x9"

    result = subprocess.run(
        [sys.executable, "-m", "cli.main", *args],
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_cli_version_matches_project_metadata():
    runner = CliRunner()

    result = runner.invoke(main, ["--version"])
    expected_version = _project_version()

    assert result.exit_code == 0
    assert result.output.strip() == f"vllm-sr version: {expected_version}"


def test_registered_serve_command_comes_from_cli_commands_runtime():
    registered_serve = main.commands["serve"]
    assert registered_serve is runtime_commands.serve
    assert registered_serve.name == "serve"
    assert importlib.util.find_spec("cli.commands.serve") is None
    assert importlib.util.find_spec("cli.models_memory") is None


def test_serve_materializes_active_config_under_custom_host_state_root(
    monkeypatch, tmp_path: Path, no_running_containers
):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    config_path = source_dir / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "version": "v0.5",
                "listeners": [
                    {"name": "http-8899", "address": "0.0.0.0", "port": 8899}
                ],
                "recipes": [
                    {
                        "name": "default",
                        "decisions": [{"name": "default", "priority": 0}],
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    state_root = tmp_path / "host-state"
    bootstrap = BootstrapResult(
        config_path=config_path,
        output_dir=source_dir / ".vllm-sr",
        setup_mode=False,
    )
    captured: dict[str, object] = {}

    class _StubBackend:
        def deploy(self, **kwargs):
            owned_lock = kwargs["runtime_config_lock"]
            assert owned_lock._closed is False
            with pytest.raises(
                runtime_config_lock.RuntimeConfigLockError,
                match="operation is in progress",
            ):
                runtime_config_lock.acquire_runtime_config_lock(
                    runtime_config_path=kwargs["runtime_config_file"],
                    state_root_dir=state_root,
                    stack_name="vllm-sr",
                    timeout_seconds=0,
                )
            captured.update(kwargs)

    monkeypatch.setenv("VLLM_SR_STATE_ROOT_DIR", str(state_root))
    monkeypatch.setattr(
        runtime_commands, "ensure_bootstrap_workspace", lambda _: bootstrap
    )
    monkeypatch.setattr(
        runtime_commands, "_build_backend", lambda *a, **kw: _StubBackend()
    )

    result = CliRunner().invoke(
        main,
        [
            "serve",
            "--config",
            str(config_path),
            "--image-pull-policy",
            "never",
        ],
    )

    assert result.exit_code == 0, result.output
    expected = state_root / ".vllm-sr" / "runtime-config.yaml"
    assert Path(captured["config_file"]) == expected
    assert Path(captured["runtime_config_file"]) == expected
    assert captured["runtime_config_lock"]._closed is True
    assert expected.is_file()
    assert not (source_dir / ".vllm-sr" / "runtime-config.yaml").exists()
    assert "VLLM_SR_STATE_ROOT_DIR" not in captured["env_vars"]


def test_serve_replace_active_config_reaches_runtime_materializer(
    monkeypatch, tmp_path: Path, no_running_containers
):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "version: v0.5\nrecipes:\n  - name: default\n    decisions: []\n",
        encoding="utf-8",
    )
    bootstrap = BootstrapResult(
        config_path=config_path,
        output_dir=tmp_path / ".vllm-sr",
        setup_mode=False,
    )
    captured: dict[str, object] = {}

    class _StubBackend:
        def deploy(self, **kwargs):
            captured.update(kwargs)

    def capture_materialization(source, effective, **kwargs):
        captured["materialize_source"] = source
        captured["materialize_effective"] = effective
        captured["materialize_options"] = kwargs
        return source

    monkeypatch.setattr(
        runtime_commands, "ensure_bootstrap_workspace", lambda _: bootstrap
    )
    monkeypatch.setattr(
        runtime_commands, "_build_backend", lambda *a, **kw: _StubBackend()
    )
    monkeypatch.setattr(
        serve_config, "materialize_runtime_config", capture_materialization
    )

    result = CliRunner().invoke(
        main,
        [
            "serve",
            "--config",
            str(config_path),
            "--replace-active-config",
            "--image-pull-policy",
            "never",
        ],
    )

    assert result.exit_code == 0, result.output
    assert captured["materialize_options"]["replace_active"] is True


def test_k8s_serve_keeps_non_persistent_effective_config_flow(
    monkeypatch, tmp_path: Path
):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "version": "v0.5",
                "listeners": [
                    {"name": "http-8899", "address": "0.0.0.0", "port": 8899}
                ],
                "recipes": [
                    {
                        "name": "default",
                        "decisions": [{"name": "default", "priority": 0}],
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    bootstrap = BootstrapResult(
        config_path=config_path,
        output_dir=tmp_path / ".vllm-sr",
        setup_mode=False,
    )
    captured: dict[str, object] = {}

    class _StubBackend:
        def router_tolerations(self):
            return []

        def deploy(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(
        runtime_commands, "ensure_bootstrap_workspace", lambda _: bootstrap
    )
    monkeypatch.setattr(
        runtime_commands, "_build_backend", lambda *a, **kw: _StubBackend()
    )
    monkeypatch.setattr(
        serve_config,
        "materialize_runtime_config",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("Kubernetes must not materialize persistent local state")
        ),
    )

    result = CliRunner().invoke(
        main,
        [
            "serve",
            "--target",
            "k8s",
            "--config",
            str(config_path),
            "--algorithm",
            "multi_factor",
        ],
    )

    assert result.exit_code == 0, result.output
    effective = Path(captured["config_file"])
    assert effective == config_path
    assert (
        captured["config_document"]["recipes"][0]["decisions"][0]["algorithm"]["type"]
        == "multi_factor"
    )
    assert "VLLM_SR_SOURCE_CONFIG_PATH" not in captured["env_vars"]
    assert "VLLM_SR_RUNTIME_CONFIG_PATH" not in captured["env_vars"]
    assert not (tmp_path / ".vllm-sr").exists()


def test_k8s_serve_rejects_replace_active_config(tmp_path: Path, caplog):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "version: v0.5\nrecipes:\n  - name: default\n    decisions: []\n",
        encoding="utf-8",
    )

    result = CliRunner().invoke(
        main,
        [
            "serve",
            "--target",
            "k8s",
            "--config",
            str(config_path),
            "--replace-active-config",
        ],
    )

    assert result.exit_code == 2
    assert "--replace-active-config applies to the docker target" in result.output


def test_serve_help_describes_docker_only_runtime():
    runner = CliRunner()

    result = runner.invoke(main, ["serve", "--help"])

    assert result.exit_code == 0
    assert "Local Docker deployment" in result.output
    assert "--replace-active-config" in result.output
    assert "Podman" not in result.output
    assert "--topology" not in result.output
    assert "--log-level" in result.output
    assert "multi_factor" in result.output
    assert "random" in result.output
    assert "session_aware" not in result.output
    assert "--sim-image" not in result.output
    assert "--recipe-env NAME" in result.output
    assert "router_r1" not in result.output
    assert "thompson" not in result.output


def test_source_config_keeps_legacy_env_passthrough_and_explicit_package_allowlist(
    monkeypatch, tmp_path: Path, caplog, no_running_containers
):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "version": "v0.5",
                "listeners": [
                    {"name": "http-8899", "address": "0.0.0.0", "port": 8899}
                ],
                "providers": {
                    "models": [
                        {
                            "name": "custom",
                            "backend_refs": [
                                {
                                    "endpoint": "127.0.0.1:8000",
                                    "api_key_env": "CUSTOM_API_KEY",
                                }
                            ],
                        }
                    ]
                },
            },
            sort_keys=False,
        )
    )
    bootstrap = BootstrapResult(
        config_path=config_path,
        output_dir=tmp_path / ".vllm-sr",
        setup_mode=False,
    )
    captured: dict[str, object] = {}

    class _StubBackend:
        def deploy(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(
        runtime_commands, "ensure_bootstrap_workspace", lambda _: bootstrap
    )
    monkeypatch.setattr(
        runtime_commands, "_build_backend", lambda *a, **kw: _StubBackend()
    )
    monkeypatch.setenv("CUSTOM_API_KEY", "never-print-this-value")

    legacy = CliRunner().invoke(main, ["serve", "--config", str(config_path)])
    assert legacy.exit_code == 0, legacy.output
    assert captured["env_vars"]["CUSTOM_API_KEY"] == "never-print-this-value"
    assert captured["env_vars"]["VLLM_SR_RECIPE_ENV_ALLOWLIST"] == ""
    assert "never-print-this-value" not in legacy.output
    captured.clear()

    store_dir = tmp_path / ".vllm-sr" / "recipe-store" / "vllm-sr"
    recipe_files = {
        "metadata.yaml": b"schema_version: vllm-sr/recipe-metadata/v1\nid: test\n",
        "config.yaml": config_path.read_bytes(),
        "probes.yaml": b"schema_version: vllm-sr/recipe-probes/v1\nname: test\n",
        "recipe.dsl": b'recipe "test" {}\n',
        "README.md": b"# Test\n",
    }
    recipe_digest = recipe_package.recipe_digest(recipe_files)
    object_dir = (
        store_dir / "objects" / "sha256" / recipe_digest.removeprefix("sha256:")
    )
    object_dir.mkdir(parents=True)
    for filename in recipe_package.RECIPE_FILES:
        (object_dir / filename).write_bytes(recipe_files[filename])
    runtime_bytes = (tmp_path / ".vllm-sr" / "runtime-config.yaml").read_bytes()
    store_dir.joinpath("active.json").write_text(
        json.dumps(
            {
                "schema_version": "vllm-sr/recipe-active/v1",
                "recipe_digest": recipe_digest,
                "config_digest": "sha256:"
                + hashlib.sha256(recipe_files["config.yaml"]).hexdigest(),
                "realized_config_digest": "sha256:"
                + hashlib.sha256(runtime_bytes).hexdigest(),
                "activated_at": "2026-08-12T04:01:00Z",
            }
        ),
        encoding="utf-8",
    )
    missing = CliRunner().invoke(main, ["serve", "--config", str(config_path)])
    assert missing.exit_code != 0
    assert "--recipe-env CUSTOM_API_KEY" in caplog.text
    assert "never-print-this-value" not in caplog.text
    assert captured == {}

    result = CliRunner().invoke(
        main,
        [
            "serve",
            "--config",
            str(config_path),
            "--recipe-env",
            "CUSTOM_API_KEY",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "never-print-this-value" not in result.output
    assert captured["env_vars"]["CUSTOM_API_KEY"] == "never-print-this-value"
    assert captured["env_vars"]["VLLM_SR_RECIPE_ENV_ALLOWLIST"] == "CUSTOM_API_KEY"


def test_active_package_is_validated_before_source_materialization(
    monkeypatch, tmp_path: Path, caplog, no_running_containers
):
    initial = yaml.safe_dump(
        {
            "version": "v0.5",
            "listeners": [{"name": "http-8899", "address": "0.0.0.0", "port": 8899}],
        },
        sort_keys=False,
    ).encode()
    source = tmp_path / "config.yaml"
    source.write_bytes(initial)
    active = serve_config.materialize_runtime_config(source, initial)
    recipe_files = {
        "metadata.yaml": b"schema_version: vllm-sr/recipe-metadata/v1\nid: test\n",
        "config.yaml": initial,
        "probes.yaml": b"schema_version: vllm-sr/recipe-probes/v1\nname: test\n",
        "recipe.dsl": b'recipe "test" {}\n',
        "README.md": b"# Test\n",
    }
    recipe_digest = recipe_package.recipe_digest(recipe_files)
    store = tmp_path / ".vllm-sr" / "recipe-store" / "vllm-sr"
    object_dir = store / "objects" / "sha256" / recipe_digest.removeprefix("sha256:")
    object_dir.mkdir(parents=True)
    for filename, data in recipe_files.items():
        (object_dir / filename).write_bytes(data)
    (store / "active.json").write_text(
        json.dumps(
            {
                "schema_version": "vllm-sr/recipe-active/v1",
                "recipe_digest": recipe_digest,
                "config_digest": "sha256:" + hashlib.sha256(initial).hexdigest(),
                "realized_config_digest": "sha256:"
                + hashlib.sha256(initial).hexdigest(),
                "activated_at": "2026-08-12T04:01:00Z",
            }
        ),
        encoding="utf-8",
    )
    source.write_text(
        "version: v0.5\nlisteners:\n  - name: changed\n    port: 9999\n",
        encoding="utf-8",
    )
    bootstrap = BootstrapResult(
        config_path=source,
        output_dir=tmp_path / ".vllm-sr",
        setup_mode=False,
    )
    captured: dict[str, object] = {}

    class _StubBackend:
        def deploy(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(
        runtime_commands, "ensure_bootstrap_workspace", lambda _: bootstrap
    )
    monkeypatch.setattr(
        runtime_commands, "_build_backend", lambda *a, **kw: _StubBackend()
    )
    monkeypatch.setattr(
        serve_config,
        "build_effective_config_bytes",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("active package must not rebuild from source")
        ),
    )

    result = CliRunner().invoke(main, ["serve", "--config", str(source)])

    assert result.exit_code == 0, result.output
    assert active.read_bytes() == initial
    assert Path(captured["runtime_config_file"]) == active

    captured.clear()
    rejected = CliRunner().invoke(
        main,
        ["serve", "--config", str(source), "--replace-active-config"],
    )
    assert rejected.exit_code != 0
    assert captured == {}
    assert "cannot replace an active Recipe package" in caplog.text


def test_serve_passes_host_runtime_controls_to_backend_env(
    monkeypatch, tmp_path: Path, no_running_containers
):
    monkeypatch.setenv("VLLM_SRUN_CPU_THREADS", "8")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "version": "v0.5",
                "listeners": [
                    {"name": "http-8899", "address": "0.0.0.0", "port": 8899}
                ],
                "recipes": [
                    {
                        "name": "default",
                        "decisions": [{"name": "default", "priority": 0}],
                    }
                ],
            },
            sort_keys=False,
        )
    )
    bootstrap = BootstrapResult(
        config_path=config_path,
        output_dir=tmp_path / ".vllm-sr",
        setup_mode=False,
    )
    captured: dict[str, object] = {}

    class _StubBackend:
        def deploy(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(
        runtime_commands, "ensure_bootstrap_workspace", lambda _: bootstrap
    )
    monkeypatch.setattr(
        runtime_commands, "_build_backend", lambda *a, **kw: _StubBackend()
    )

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "serve",
            "--config",
            str(config_path),
            "--log-level",
            "debug",
            "--image-pull-policy",
            "never",
        ],
    )

    assert result.exit_code == 0
    assert captured["env_vars"]["SR_LOG_LEVEL"] == "debug"
    assert captured["env_vars"]["VLLM_SRUN_CPU_THREADS"] == "8"


def test_serve_keeps_observability_enabled_in_setup_mode(
    monkeypatch, tmp_path: Path, no_running_containers
):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "version": "v0.5",
                "listeners": [
                    {"name": "http-8899", "address": "0.0.0.0", "port": 8899}
                ],
                "recipes": [
                    {
                        "name": "default",
                        "decisions": [{"name": "default", "priority": 0}],
                    }
                ],
                "setup": {"mode": True},
            },
            sort_keys=False,
        )
    )
    bootstrap = BootstrapResult(
        config_path=config_path,
        output_dir=tmp_path / ".vllm-sr",
        setup_mode=True,
    )
    captured: dict[str, object] = {}

    class _StubBackend:
        def deploy(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(
        runtime_commands, "ensure_bootstrap_workspace", lambda _: bootstrap
    )
    monkeypatch.setattr(
        runtime_commands, "_build_backend", lambda *a, **kw: _StubBackend()
    )

    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "serve",
            "--config",
            str(config_path),
            "--image-pull-policy",
            "never",
        ],
    )

    assert result.exit_code == 0
    assert captured["enable_observability"] is True


def test_serve_restart_uses_completed_runtime_instead_of_readonly_setup_source(
    monkeypatch, tmp_path: Path, no_running_containers
):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "version": "v0.5",
                "listeners": [
                    {"name": "http-8899", "address": "0.0.0.0", "port": 8899}
                ],
                "setup": {"mode": True},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    active = serve_config.materialize_runtime_config(
        config_path, config_path.read_bytes()
    )
    completed = yaml.safe_dump(
        {
            "version": "v0.5",
            "listeners": [{"name": "http-8899", "address": "0.0.0.0", "port": 8899}],
            "recipes": [
                {"name": "default", "decisions": [{"name": "default", "priority": 0}]}
            ],
        },
        sort_keys=False,
    )
    active.write_text(completed, encoding="utf-8")
    bootstrap = BootstrapResult(
        config_path=config_path,
        output_dir=tmp_path / ".vllm-sr",
        setup_mode=True,
    )
    captured: dict[str, object] = {}

    class _StubBackend:
        def deploy(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(
        runtime_commands, "ensure_bootstrap_workspace", lambda _: bootstrap
    )
    monkeypatch.setattr(
        runtime_commands, "_build_backend", lambda *a, **kw: _StubBackend()
    )

    result = CliRunner().invoke(
        main,
        [
            "serve",
            "--config",
            str(config_path),
            "--minimal",
            "--image-pull-policy",
            "never",
        ],
    )

    assert result.exit_code == 0, result.output
    expected = yaml.safe_load(completed)
    expected["global"] = {
        "services": {"observability": {"tracing": {"exporter": {}, "enabled": False}}}
    }
    assert yaml.safe_load(active.read_text(encoding="utf-8")) == expected
    assert yaml.safe_load(config_path.read_text(encoding="utf-8"))["setup"] == {
        "mode": True
    }
    assert "VLLM_SR_SETUP_MODE" not in captured["env_vars"]
    assert "DASHBOARD_SETUP_MODE" not in captured["env_vars"]
    assert captured["env_vars"]["DISABLE_DASHBOARD"] == "true"


def test_serve_recovers_pending_config_before_choosing_setup_mode(
    monkeypatch, tmp_path: Path, no_running_containers
):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "version": "v0.5",
                "listeners": [
                    {"name": "http-8899", "address": "0.0.0.0", "port": 8899}
                ],
                "recipes": [
                    {
                        "name": "default",
                        "decisions": [{"name": "default", "priority": 0}],
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    bootstrap = BootstrapResult(
        config_path=config_path,
        output_dir=tmp_path / ".vllm-sr",
        setup_mode=False,
    )
    captured: dict[str, object] = {}

    class _StubBackend:
        def deploy(self, **kwargs):
            captured.update(kwargs)

    def recover_to_setup(**kwargs):
        Path(kwargs["runtime_config_path"]).write_text(
            yaml.safe_dump(
                {
                    "version": "v0.5",
                    "listeners": [
                        {"name": "http-8899", "address": "0.0.0.0", "port": 8899}
                    ],
                    "setup": {"mode": True},
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        return True

    monkeypatch.setattr(
        runtime_commands, "ensure_bootstrap_workspace", lambda _: bootstrap
    )
    monkeypatch.setattr(
        serve_config,
        "recover_pending_recipe_activation_for_stack",
        recover_to_setup,
    )
    monkeypatch.setattr(
        runtime_commands, "_build_backend", lambda *a, **kw: _StubBackend()
    )

    result = CliRunner().invoke(
        main,
        [
            "serve",
            "--config",
            str(config_path),
            "--image-pull-policy",
            "never",
        ],
    )

    assert result.exit_code == 0, result.output
    assert captured["env_vars"]["VLLM_SR_SETUP_MODE"] == "true"
    assert captured["env_vars"]["DASHBOARD_SETUP_MODE"] == "true"


def test_inject_algorithm_into_config_updates_all_decisions(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "version": "v0.5",
                "recipes": [
                    {
                        "name": "default",
                        "decisions": [
                            {"name": "fast"},
                            {"name": "slow", "algorithm": {"type": "static"}},
                        ],
                    }
                ],
            },
            sort_keys=False,
        )
    )

    rewritten_path = runtime_commands.inject_algorithm_into_config(
        config_path, "multi_factor"
    )

    with rewritten_path.open() as handle:
        rewritten = yaml.safe_load(handle)

    assert rewritten_path != config_path
    assert [
        decision["algorithm"]["type"]
        for decision in rewritten["recipes"][0]["decisions"]
    ] == ["multi_factor", "multi_factor"]


def test_inject_algorithm_replaces_stale_type_specific_blocks(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "version": "v0.5",
                "recipes": [
                    {
                        "name": "default",
                        "decisions": [
                            {
                                "name": "fast",
                                "algorithm": {
                                    "type": "hybrid",
                                    "hybrid": {"cost_weight": 0.4},
                                },
                            },
                            {
                                "name": "slow",
                                "algorithm": {
                                    "type": "rl_driven",
                                    "rl_driven": {"storage_path": "/tmp/rl.json"},
                                    "gmtrouter": {"storage_path": "/tmp/gmt.json"},
                                    "bandit": {"strategy": "thompson"},
                                    "personalization": {"per_user": True},
                                },
                            },
                        ],
                    }
                ],
            },
            sort_keys=False,
        )
    )

    rewritten_path = runtime_commands.inject_algorithm_into_config(
        config_path, "multi_factor"
    )

    with rewritten_path.open() as handle:
        rewritten = yaml.safe_load(handle)

    algorithms = [
        decision["algorithm"] for decision in rewritten["recipes"][0]["decisions"]
    ]
    assert algorithms == [
        {"type": "multi_factor", "multi_factor": {}},
        {"type": "multi_factor", "multi_factor": {}},
    ]


def test_algorithm_mutation_consumes_generated_router_payload_inventory():
    algorithm_surfaces = config_schema.routing_surface_catalog()["algorithms"]
    expected_blocks = {
        surface["config_field"]
        for surface in algorithm_surfaces
        if surface.get("config_field")
    }

    assert set(runtime_config_mutation.ALGORITHM_CONFIG_BLOCKS) == expected_blocks
    assert set(runtime_config_mutation.EXPECTED_CONFIG_BLOCK_BY_ALGORITHM) == {
        surface["type"] for surface in algorithm_surfaces if surface.get("config_field")
    }


def test_inject_selector_drops_executor_settings(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "version": "v0.5",
                "listeners": [
                    {"name": "http-8899", "address": "0.0.0.0", "port": 8899}
                ],
                "recipes": [
                    {
                        "name": "default",
                        "decisions": [
                            {
                                "name": "panel",
                                "algorithm": {
                                    "type": "fusion",
                                    "on_error": "fail",
                                    "budget": {"deadline": "30s", "max_calls": 3},
                                    "fusion": {"model": "judge"},
                                },
                            }
                        ],
                    }
                ],
            },
            sort_keys=False,
        )
    )

    rewritten_path = runtime_commands.inject_algorithm_into_config(
        config_path, "random"
    )

    with rewritten_path.open() as handle:
        rewritten = yaml.safe_load(handle)

    assert rewritten["recipes"][0]["decisions"][0]["algorithm"] == {"type": "random"}


def test_inject_workflows_algorithm_keeps_matching_config_block(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "version": "v0.5",
                "recipes": [
                    {
                        "name": "default",
                        "decisions": [
                            {
                                "name": "flow",
                                "modelRefs": [{"model": "worker-a"}],
                                "algorithm": {
                                    "type": "hybrid",
                                    "hybrid": {"experience_weight": 0.6},
                                },
                            }
                        ],
                    }
                ],
            },
            sort_keys=False,
        )
    )

    rewritten_path = runtime_commands.inject_algorithm_into_config(
        config_path, "workflows"
    )

    with rewritten_path.open() as handle:
        rewritten = yaml.safe_load(handle)

    assert rewritten["recipes"][0]["decisions"][0]["algorithm"] == {
        "type": "workflows",
        "workflows": {
            "template": "micro_agent",
            "mode": "static",
            "roles": [{"name": "worker", "models": ["worker-a"]}],
        },
    }


_GUARDED_FCNTL_MODULES = (
    "cli.instance_controller",
    "cli.model_catalog",
    "cli.runtime_config_lock",
    "cli.runtime_lifecycle_lock",
    "cli.sr_bench.dataset_io",
    "cli.sr_bench.service",
    "cli.sr_bench_runtime",
)


def test_guarded_imports_survive_fcntl_absence():
    """Verify that guarded CLI modules survive fcntl absence in an isolated subprocess."""
    program = (
        "import importlib, sys; sys.modules['fcntl'] = None; "
        + "; ".join(
            f"m = importlib.reload(importlib.import_module('{name}')); "
            f"assert m.fcntl is None, '{name}'"
            for name in _GUARDED_FCNTL_MODULES
        )
        + "; import cli.main; assert hasattr(cli.main, 'main')"
    )
    subprocess.run([sys.executable, "-c", program], check=True, cwd=PROJECT_ROOT)


def test_instance_controller_run_rejects_non_posix_host_when_fcntl_missing(
    monkeypatch, tmp_path
):
    ic = importlib.import_module("cli.instance_controller")

    monkeypatch.setattr(ic, "fcntl", None)
    with pytest.raises(RuntimeError, match="POSIX"):
        ic.run(tmp_path)
