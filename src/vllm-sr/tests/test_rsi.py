"""Unified RSI control plane for agent-driven project optimization."""

from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
import threading
import time
from pathlib import Path

import pytest
import yaml
from cli.commands.rsi import rsi
from cli.main import main
from cli.rsi.agent_entry import RSI_AGENT_MODEL
from cli.rsi.digest import optional_digest
from cli.rsi.engine import EvaluationSession
from cli.rsi.identity import collect_identity
from cli.rsi.model.overlay import bind_runtime_config
from cli.rsi.session import RsiSession
from click.testing import CliRunner

TEMPLATE = (
    Path(__file__).resolve().parents[1] / "cli" / "templates" / "config.template.yaml"
)


def _project(tmp_path: Path) -> tuple[Path, Path, Path]:
    config = tmp_path / "config.yaml"
    config.write_text(TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8")
    intent = tmp_path / "intent.yaml"
    workdir = tmp_path / ".rsi"
    intent.write_text(
        yaml.safe_dump(
            {
                "name": "fixture-system",
                "layer": "system",
                "backend": "fixture",
                "objective": {"metric": "accuracy", "direction": "maximize"},
                "budget": {"rounds": 2},
                "measure": {"profile": "smoke"},
                "paths": {
                    "source_root": str(tmp_path),
                    "config": str(config),
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return config, intent, workdir


def _evaluation(
    tmp_path: Path, config: Path | None = None, **kwargs
) -> EvaluationSession:
    options = {
        "config_path": config or TEMPLATE,
        "source_root": tmp_path,
        "workdir": tmp_path / "state",
        "backend": "fixture",
        "stack_name": "rsi-test",
        "port_offset": 0,
        "startup_timeout": 10,
        "request_timeout": 5,
    }
    options.update(kwargs)
    return EvaluationSession(**options)


def _commit_all(root: Path) -> None:
    for args in (
        ("init", "-q"),
        ("add", "-A"),
        (
            "-c",
            "user.email=rsi@example.com",
            "-c",
            "user.name=rsi",
            "commit",
            "-qm",
            "x",
        ),
    ):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def _write_agent_package(artifact: Path, rows: list[dict[str, str]]) -> None:
    artifact.mkdir(parents=True, exist_ok=True)
    weights = artifact / "decision_lora.safetensors"
    weights.write_bytes(b"agent-lora")
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    (artifact / "adapter.json").write_text(
        json.dumps(
            {
                "schema": "vllm-sr.signal-adapter.v1",
                "adapter_name": "decision",
                "base_revision": "local",
                "weights_file": weights.name,
                "sha256": digest,
            }
        ),
        encoding="utf-8",
    )
    (artifact / "predictions.jsonl").write_text(
        "\n".join(
            json.dumps({"text": row["text"], "prediction": row["label"]})
            for row in rows
        )
        + "\n",
        encoding="utf-8",
    )


def test_cli_registers_unified_rsi():
    result = CliRunner().invoke(main, ["rsi", "--help"])
    assert result.exit_code == 0
    for command in (
        "init",
        "start",
        "baseline",
        "status",
        "round",
        "final",
        "rollback",
        "ledger",
        "adapter",
        "data",
        "agent-config",
    ):
        assert command in result.output
    source = Path(inspect.getfile(rsi.callback)).read_text(encoding="utf-8")
    assert "from recipe_lab" not in source
    assert "import recipe_lab" not in source
    assert "AGENT.md" in result.output
    missing = CliRunner().invoke(main, ["rsi-target", "--help"])
    assert missing.exit_code != 0


def test_init_writes_signal_model_objective(tmp_path):
    output = tmp_path / "intent.yaml"
    result = CliRunner().invoke(
        rsi,
        ["init", "--output", str(output), "--layer", "model", "--backend", "fixture"],
    )
    assert result.exit_code == 0
    body = json.loads(result.output)
    assert body["schema_version"] == "vllm-sr.rsi.v1"
    assert body["intent"]["layer"] == "model"
    assert body["intent"]["objective"]["metric"] == "accuracy"
    assert body["intent"]["measure"]["profile"] == "quick"


def test_native_init_requires_official_bench_plan(tmp_path):
    output = tmp_path / "intent.yaml"
    result = CliRunner().invoke(
        rsi,
        ["init", "--output", str(output), "--layer", "system", "--backend", "native"],
    )
    assert result.exit_code != 0
    body = json.loads(result.output)
    assert body["status"] == "candidate_failure"
    assert "vllm-sr benchmark plan" in body["reason"]


def test_fixture_baseline_round_and_final(tmp_path):
    _, intent, workdir = _project(tmp_path)
    session = RsiSession(workdir)
    started = session.start(intent)
    assert started["status"] == "completed"
    assert started["scope"]["layer"] == "system"
    baseline = session.baseline()
    assert baseline["status"] == "completed"
    assert baseline["metrics"]["accuracy"] == 1
    status = session.status()
    assert status["session_stage"] == "baselined"
    rejected = session.round()
    assert rejected["accepted"] is False
    final = session.final()
    assert final["status"] == "completed"
    assert final["retest"]["accuracy"] == 1
    ledger = session.show_ledger()
    events = [row["event"] for row in ledger["events"]]
    assert events[:3] == ["start", "baseline", "round"]


@pytest.mark.parametrize("tracked", [False, True])
def test_recipe_layer_measures_then_restores_rejected_config(tmp_path, tracked):
    config, intent, workdir = _project(tmp_path)
    payload = yaml.safe_load(intent.read_text(encoding="utf-8"))
    payload["layer"] = "recipe"
    intent.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    if tracked:
        _commit_all(tmp_path)
    session = RsiSession(workdir)
    assert session.start(intent)["status"] == "completed"
    assert session.baseline()["status"] == "completed"
    original = config.read_text(encoding="utf-8")
    config.write_text(original + "\n# candidate\n", encoding="utf-8")
    result = session.round()
    assert result["status"] == "completed"
    assert result["reason"] == "accuracy did not improve"
    assert result["accepted"] is False
    assert config.read_text(encoding="utf-8") == original


def test_model_layer_measures_an_adapter_loaded_from_the_project(tmp_path):
    _config, intent, workdir = _project(tmp_path)
    payload = yaml.safe_load(intent.read_text(encoding="utf-8"))
    payload["layer"] = "model"
    intent.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    session = RsiSession(workdir)
    assert session.start(intent)["status"] == "completed"
    assert session.baseline()["status"] == "completed"
    artifact = tmp_path / "adapter"
    _write_agent_package(artifact, [{"text": "route easy weather", "label": "fast"}])
    assert session.load_adapter(artifact)["status"] == "completed"
    result = session.round()
    assert result["status"] == "completed"
    assert result["reason"] == "accuracy did not improve"


def test_source_digest_follows_file_contents(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("version: v0.3\n", encoding="utf-8")
    source = tmp_path / "router.go"
    source.write_text("package router\n", encoding="utf-8")
    _commit_all(tmp_path)
    seen = {collect_identity(tmp_path, config).source_digest}
    for text in ("package router\n// one\n", "package router\n// two\n"):
        source.write_text(text, encoding="utf-8")
        seen.add(collect_identity(tmp_path, config).source_digest)
    plugin = tmp_path / "plugins" / "plugin.go"
    plugin.parent.mkdir()
    for text in ("package plugin\n", "package plugin\n// changed\n"):
        plugin.write_text(text, encoding="utf-8")
        seen.add(collect_identity(tmp_path, config).source_digest)
    assert len(seen) == 5


def test_source_digest_survives_committing_a_dirty_file(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("version: v0.3\n", encoding="utf-8")
    source = tmp_path / "router.go"
    source.write_text("package router\n", encoding="utf-8")
    _commit_all(tmp_path)
    source.write_text("package router\n// edited before start\n", encoding="utf-8")
    plugin = tmp_path / "plugins" / "plugin.go"
    plugin.parent.mkdir()
    plugin.write_text("package plugin\n", encoding="utf-8")
    frozen = collect_identity(tmp_path, config).source_digest
    _commit_all(tmp_path)
    assert collect_identity(tmp_path, config).source_digest == frozen
    plugin.unlink()
    removed = collect_identity(tmp_path, config).source_digest
    assert removed != frozen
    _commit_all(tmp_path)
    assert collect_identity(tmp_path, config).source_digest == removed
    source.write_text("package router\n", encoding="utf-8")
    assert collect_identity(tmp_path, config).source_digest not in (frozen, removed)


def test_source_digest_hashes_dirty_files_under_a_nested_source_root(tmp_path):
    source_root = tmp_path / "router"
    source_root.mkdir()
    config = source_root / "config.yaml"
    config.write_text("version: v0.3\n", encoding="utf-8")
    # The same name at the repository top catches a path resolved from there.
    (tmp_path / "router.go").write_text("package router\n", encoding="utf-8")
    source = source_root / "router.go"
    source.write_text("package router\n", encoding="utf-8")
    _commit_all(tmp_path)
    clean = collect_identity(source_root, config).source_digest
    source.write_text("package router\n// edited\n", encoding="utf-8")
    edited = collect_identity(source_root, config).source_digest
    assert edited != clean
    _commit_all(tmp_path)
    assert collect_identity(source_root, config).source_digest == edited


@pytest.mark.parametrize("tracked", [False, True])
def test_source_digest_leaves_the_campaign_files_out(tmp_path, tracked):
    config = tmp_path / "config.yaml"
    config.write_text("version: v0.3\n", encoding="utf-8")
    (tmp_path / "router.go").write_text("package router\n", encoding="utf-8")
    if tracked:
        _commit_all(tmp_path)
    workdir = tmp_path / "campaign"
    before = collect_identity(tmp_path, config, workdir=workdir)
    config.write_text("version: v0.3\n# candidate\n", encoding="utf-8")
    workdir.mkdir()
    (workdir / "state.json").write_text("{}\n", encoding="utf-8")
    after = collect_identity(tmp_path, config, workdir=workdir)
    assert after.source_digest == before.source_digest
    assert after.config_digest != before.config_digest
    if tracked:
        _commit_all(tmp_path)
        committed = collect_identity(tmp_path, config, workdir=workdir)
        assert committed.source_digest == before.source_digest


def test_artifacts_under_the_workdir_keep_their_own_digest(tmp_path):
    artifact = tmp_path / ".rsi" / "adapter"
    artifact.mkdir(parents=True)
    (artifact / "weights").write_bytes(b"one")
    first = optional_digest(artifact)
    (artifact / "weights").write_bytes(b"two")
    assert optional_digest(artifact) != first


def test_system_round_rejects_frozen_config_and_restores_source(tmp_path):
    config, intent, workdir = _project(tmp_path)
    source = tmp_path / "router.go"
    source.write_text("package router\n", encoding="utf-8")
    session = RsiSession(workdir)
    assert session.start(intent)["status"] == "completed"
    assert session.baseline()["status"] == "completed"
    original_config = config.read_text(encoding="utf-8")
    config.write_text(original_config + "\n# frozen\n", encoding="utf-8")
    source.write_text("package mutated\n", encoding="utf-8")
    rejected = session.round()
    assert rejected["accepted"] is False
    assert "froze config" in rejected["reason"]
    assert config.read_text(encoding="utf-8") == original_config
    assert source.read_text(encoding="utf-8") == "package router\n"


def test_evaluation_identity_and_precheck(tmp_path):
    session = _evaluation(tmp_path)
    identity = session.identity()
    assert identity["status"] == "completed"
    assert identity["identity"]["config_digest"]
    precheck = session.precheck()
    assert precheck["passed"] is True
    assert precheck["status"] == "completed"


def test_precheck_rejects_invalid_config(tmp_path):
    broken = tmp_path / "broken.yaml"
    broken.write_text("version: not-a-router-config\n", encoding="utf-8")
    session = _evaluation(tmp_path, broken)
    result = session.precheck()
    assert result["passed"] is False
    assert result["status"] == "candidate_failure"


def test_fixture_evaluation_lifecycle(tmp_path):
    session = _evaluation(tmp_path)
    assert session.precheck()["passed"] is True
    holder: dict[str, object] = {}

    def serve() -> None:
        holder["receipt"] = session.serve_forever()

    thread = threading.Thread(target=serve)
    thread.start()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        state = session.store.load()
        if state and state.get("stage") == "serving":
            break
        time.sleep(0.05)
    else:
        session.stop()
        thread.join(timeout=5)
        raise AssertionError("fixture service did not start")

    ready = session.ready()
    assert ready["ready"] is True
    assert ready["binding"]["config_digest"]
    warmup = session.warmup(None)
    assert warmup["protocol"] == "sr-bench"
    assert warmup["successes"] == 1
    measure = session.measure(None)
    assert measure["latency_p50_s"] is not None
    assert measure["latency_p50_s"] >= 0
    quality = session.quality(None)
    assert quality["scorer"] == "sr-bench"
    assert quality["accuracy"] == 1
    stop = session.stop()
    assert stop["cleanup_complete"] is True
    thread.join(timeout=5)
    assert not thread.is_alive()


def test_ready_before_service_is_inconclusive(tmp_path):
    session = _evaluation(tmp_path)
    session.precheck()
    result = session.ready()
    assert result["status"] == "inconclusive"


def test_agent_config_publishes_rsi_agent(tmp_path):
    output = tmp_path / "optimizer.yaml"
    session = RsiSession(tmp_path / ".rsi")
    payload = session.publish_agent_config(TEMPLATE, output)
    assert payload["model"] == RSI_AGENT_MODEL
    text = output.read_text(encoding="utf-8")
    assert RSI_AGENT_MODEL in text
    result = CliRunner().invoke(
        rsi,
        [
            "agent-config",
            "--config",
            str(TEMPLATE),
            "--output",
            str(tmp_path / "cli.yaml"),
        ],
    )
    assert result.exit_code == 0
    body = json.loads(result.output)
    assert body["model"] == RSI_AGENT_MODEL


def test_quality_can_reuse_sr_bench_report(tmp_path):
    session = _evaluation(tmp_path)
    session.precheck()
    thread = threading.Thread(target=session.serve_forever)
    thread.start()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        state = session.store.load()
        if state and state.get("stage") == "serving":
            break
        time.sleep(0.05)
    session.ready()
    session.measure(None)
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"accuracy": 0.75, "samples": 8}), encoding="utf-8")
    quality = session.quality(report)
    session.stop()
    thread.join(timeout=5)
    assert quality["scorer"] == "sr-bench"
    assert quality["accuracy"] == 0.75
    assert quality["samples"] == 8


def test_system_scope_freezes_config(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8")
    session = _evaluation(tmp_path, config, layer="system")
    declared = session.scope()
    assert declared["layer"] == "system"
    assert "source" in declared["mutable"]
    assert session.precheck()["passed"] is True
    config.write_text(
        config.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8"
    )
    rejected = session.precheck()
    assert rejected["status"] == "candidate_failure"
    assert "froze config" in rejected["reason"]


def test_model_layer_export_load_and_qualify(tmp_path):
    labels = tmp_path / "labels.jsonl"
    rows = [
        {"text": "route easy weather", "label": "fast"},
        {"text": "route easy clock", "label": "fast"},
        {"text": "prove hard theorem", "label": "strong"},
        {"text": "prove hard lemma", "label": "strong"},
    ]
    labels.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    session = RsiSession(tmp_path / ".rsi")
    snapshot = tmp_path / "snapshot"
    exported = session.export_data("labels", labels, snapshot)
    assert exported["samples"] == 4
    refused = session.train_adapter(
        adapter_name="decision",
        snapshot=snapshot,
        destination=tmp_path / "unused",
        base_revision="local",
    )
    assert refused["status"] == "candidate_failure"
    artifact = tmp_path / "adapter"
    _write_agent_package(artifact, rows)
    loaded = session.load_adapter(artifact)
    assert loaded["adapter_name"] == "decision"
    assert "runtime_model" not in loaded
    scored = session.qualify(snapshot, artifact)
    assert scored["samples"] == 4
    assert scored["accuracy"] == 1
    evaluation = _evaluation(tmp_path, layer="model")
    built = evaluation.build()
    assert built["builder"] == "fixture"


def test_load_adapter_overlays_signal_runtime_model(tmp_path):
    model_root = tmp_path / "signal-model"
    model_root.mkdir()
    (model_root / "signal_config.json").write_text(
        json.dumps({"adapters": {"decision": {"file": "decision_lora.safetensors"}}}),
        encoding="utf-8",
    )
    (model_root / "decision_lora.safetensors").write_bytes(b"baseline-lora")
    (model_root / "modeling_signal.py").write_text("# frozen\n", encoding="utf-8")
    artifact = tmp_path / "adapter"
    rows = [{"text": "hello", "label": "fast"}]
    _write_agent_package(artifact, rows)
    session = RsiSession(tmp_path / "state")
    loaded = session.load_adapter(artifact, model_root)
    overlay = Path(loaded["runtime_model"])
    assert overlay.is_dir()
    assert (overlay / "decision_lora.safetensors").read_bytes() == b"agent-lora"
    assert (overlay / "modeling_signal.py").read_text(encoding="utf-8") == "# frozen\n"
    assert (model_root / "decision_lora.safetensors").read_bytes() == b"baseline-lora"


def test_runtime_config_points_at_overlay_without_rewriting_project_config(tmp_path):
    model_root = tmp_path / "signal-model"
    model_root.mkdir()
    overlay = tmp_path / "runtime-model"
    overlay.mkdir()
    config = tmp_path / "config.yaml"
    original = (
        f"providers:\n  models:\n    - name: signal\n      artifact: {model_root}\n"
    )
    config.write_text(original, encoding="utf-8")
    runtime = bind_runtime_config(config, tmp_path / "state", model_root, overlay)
    assert str(overlay) in runtime.read_text(encoding="utf-8")
    assert config.read_text(encoding="utf-8") == original


def test_bench_holdout_export_is_rejected(tmp_path):
    export = tmp_path / "holdout.json"
    export.write_text(
        json.dumps({"kind": "training-matrix", "split": "holdout", "cases": []}),
        encoding="utf-8",
    )
    result = RsiSession(tmp_path / ".rsi").export_data(
        "bench", export, tmp_path / "snapshot"
    )
    assert result["status"] == "candidate_failure"


def test_legacy_adapter_schema_is_rejected(tmp_path):
    artifact = tmp_path / "adapter"
    artifact.mkdir()
    weights = artifact / "decision_lora.safetensors"
    weights.write_bytes(b"agent-lora")
    (artifact / "adapter.json").write_text(
        json.dumps(
            {
                "schema": "vllm-sr.vela-adapter.v1",
                "adapter_name": "decision",
                "base_revision": "local",
                "weights_file": weights.name,
                "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    result = RsiSession(tmp_path / ".rsi").load_adapter(artifact)
    assert result["status"] == "candidate_failure"
    assert "vllm-sr.signal-adapter.v1" in result["reason"]


def test_init_freezes_absolute_campaign_paths(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text(TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8")
    nested = tmp_path / "src" / "vllm-sr"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)
    output = tmp_path / "intent.yaml"
    result = CliRunner().invoke(
        rsi,
        [
            "init",
            "--output",
            str(output),
            "--layer",
            "system",
            "--backend",
            "fixture",
            "--source-root",
            str(tmp_path),
            "--config",
            "config.yaml",
        ],
    )
    assert result.exit_code == 0
    body = json.loads(result.output)
    paths = body["intent"]["paths"]
    assert Path(paths["source_root"]).is_absolute()
    assert Path(paths["config"]) == config.resolve()
    workdir = (tmp_path / ".rsi").resolve()
    assert Path(body["workdir"]) == workdir
    assert body["next_command"].endswith(f"--workdir {workdir}")
    assert "vllm-sr rsi start" in body["next_command"]


def test_start_from_the_init_receipt_keeps_the_project_clean(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text(TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    init = CliRunner().invoke(
        rsi,
        [
            "init",
            "--output",
            "intent.yaml",
            "--backend",
            "fixture",
            "--profile",
            "smoke",
        ],
    )
    assert init.exit_code == 0
    command = json.loads(init.output)["next_command"].split()
    assert command[:3] == ["vllm-sr", "rsi", "start"]
    start = CliRunner().invoke(rsi, command[2:])
    assert start.exit_code == 0, start.output
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        ".rsi",
        "config.yaml",
        "intent.yaml",
    ]


def test_workdir_inside_the_project_stays_out_of_its_snapshots(tmp_path):
    _, intent, _ = _project(tmp_path)
    source = tmp_path / "router.go"
    source.write_text("package router\n", encoding="utf-8")
    workdir = tmp_path / "campaign"
    session = RsiSession(workdir)
    assert session.start(intent)["status"] == "completed"
    assert not (workdir / "snapshots" / "baseline" / "source" / "campaign").exists()
    assert session.baseline()["status"] == "completed"
    source.write_text("package mutated\n", encoding="utf-8")
    assert session.round()["accepted"] is False
    assert source.read_text(encoding="utf-8") == "package router\n"
    events = [row["event"] for row in session.show_ledger()["events"]]
    assert events == ["start", "baseline", "round"]


def test_symlinked_campaign_dir_survives_rollback(tmp_path):
    _, intent, _ = _project(tmp_path)
    source = tmp_path / "router.go"
    source.write_text("package router\n", encoding="utf-8")
    store = tmp_path / "store"
    store.mkdir()
    link = tmp_path / "campaign"
    link.symlink_to(store)
    session = RsiSession(link)
    assert session.start(intent)["status"] == "completed"
    assert session.baseline()["status"] == "completed"
    source.write_text("package mutated\n", encoding="utf-8")
    assert session.round()["accepted"] is False
    assert link.is_symlink()
    assert source.read_text(encoding="utf-8") == "package router\n"
    assert len(session.show_ledger()["events"]) == 3


def test_start_rejects_a_workdir_that_contains_the_project(tmp_path):
    _, intent, _ = _project(tmp_path)
    result = RsiSession(tmp_path).start(intent)
    assert result["status"] == "candidate_failure"
    assert "must not contain" in result["reason"]
    assert not (tmp_path / "snapshots").exists()


def test_default_source_root_discovers_repository(tmp_path, monkeypatch):
    project = tmp_path / "project"
    (project / "src" / "semantic-router").mkdir(parents=True)
    (project / "src" / "vllm-sr").mkdir(parents=True)
    (project / "config.yaml").write_text("version: v0.5\n", encoding="utf-8")
    nested = project / "src" / "vllm-sr"
    monkeypatch.chdir(nested)
    output = project / "intent.yaml"
    result = CliRunner().invoke(
        rsi,
        ["init", "--output", str(output), "--backend", "fixture"],
    )
    assert result.exit_code == 0
    body = json.loads(result.output)
    assert Path(body["intent"]["paths"]["source_root"]) == project.resolve()
    assert (
        Path(body["intent"]["paths"]["config"]) == (project / "config.yaml").resolve()
    )


def test_status_finds_default_workdir_after_chdir(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    _, intent, workdir = _project(tmp_path)
    session = RsiSession(workdir)
    assert session.start(intent)["status"] == "completed"
    nested = tmp_path / "nested" / "dir"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)
    result = CliRunner().invoke(rsi, ["status"])
    assert result.exit_code == 0
    body = json.loads(result.output)
    assert body["session_stage"] == "started"
    assert Path(body["workdir"]) == workdir.resolve()


def test_empty_status_names_the_workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(rsi, ["status", "--workdir", str(tmp_path / ".rsi")])
    assert result.exit_code == 3
    body = json.loads(result.output)
    assert body["status"] == "inconclusive"
    assert str(tmp_path / ".rsi") in body["reason"]
    assert Path(body["workdir"]) == (tmp_path / ".rsi").resolve()
    assert "vllm-sr rsi start" in body["next_command"]


def test_agent_loop_needs_only_rsi_receipts(tmp_path):
    _, intent, workdir = _project(tmp_path)
    start = CliRunner().invoke(
        rsi, ["start", "--intent", str(intent), "--workdir", str(workdir)]
    )
    assert start.exit_code == 0
    started = json.loads(start.output)
    assert started["schema_version"] == "vllm-sr.rsi.v1"
    assert "vllm-sr rsi baseline" in started["next_command"]
    baseline = CliRunner().invoke(rsi, ["baseline", "--workdir", str(workdir)])
    assert baseline.exit_code == 0
    measured = json.loads(baseline.output)
    assert measured["metrics"]["accuracy"] == 1
    status = CliRunner().invoke(rsi, ["status", "--workdir", str(workdir)])
    assert json.loads(status.output)["session_stage"] == "baselined"
    final = CliRunner().invoke(rsi, ["final", "--workdir", str(workdir)])
    assert final.exit_code == 0
    assert json.loads(final.output)["retest"]["accuracy"] == 1
