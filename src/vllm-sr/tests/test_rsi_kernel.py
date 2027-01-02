"""Campaign-kernel ports, planes, gates, and source identity."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import yaml
from cli.commands.rsi import rsi
from cli.rsi.ceiling import analyze_routing_ceiling
from cli.rsi.digest import directory_digest
from cli.rsi.gate import accepts
from cli.rsi.identity import collect_identity
from cli.rsi.planes import describe_layer, plane_for_layer
from cli.rsi.session import RsiSession
from click.testing import CliRunner

TEMPLATE = (
    Path(__file__).resolve().parents[1] / "cli" / "templates" / "config.template.yaml"
)


def _project(tmp_path: Path, *, git: bool = False) -> tuple[Path, Path, Path]:
    config = tmp_path / "config.yaml"
    config.write_text(TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "router.go").write_text("package router\n", encoding="utf-8")
    if git:
        _git(tmp_path, ["init", "-q"])
        _git(tmp_path, ["add", "."])
        _git(
            tmp_path,
            [
                "-c",
                "user.email=rsi@example.com",
                "-c",
                "user.name=rsi",
                "commit",
                "-qm",
                "init",
            ],
        )
    intent = tmp_path / "intent.yaml"
    workdir = tmp_path / ".rsi"
    intent.write_text(
        yaml.safe_dump(
            {
                "name": "fixture-kernel",
                "layer": "system",
                "backend": "fixture",
                "objective": {"metric": "accuracy", "direction": "maximize"},
                "budget": {"rounds": 3},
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


def _git(root: Path, args: list[str]) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def test_planes_keep_cli_layers_and_name_the_three_rsi_planes():
    assert plane_for_layer("recipe") == "routing"
    assert plane_for_layer("system") == "system"
    assert plane_for_layer("model") == "model"
    assert describe_layer("recipe")["owner"] == "recipe-lab"
    assert describe_layer("system")["cadence"] == "episodic"


def test_quality_floor_rejects_a_faster_but_weaker_candidate():
    intent = {
        "objective": {"metric": "latency_p50_s", "direction": "minimize"},
        "constraints": {"quality": {"min_accuracy": 0.8}},
    }
    accepted, reason = accepts(
        intent,
        {"latency_p50_s": 1.2, "accuracy": 0.9},
        {"latency_p50_s": 0.8, "accuracy": 0.7},
    )
    assert accepted is False
    assert "min_accuracy" in reason


def test_min_improvement_and_pareto_reject_noise_level_gains():
    intent = {
        "objective": {
            "metric": "latency_p50_s",
            "direction": "minimize",
            "min_improvement_pct": 5,
            "pareto": True,
            "accuracy_slack_pp": 1,
        },
        "constraints": {"quality": {"min_accuracy": 0.1}},
    }
    accepted, reason = accepts(
        intent,
        {"latency_p50_s": 1.0, "accuracy": 0.50},
        {"latency_p50_s": 0.98, "accuracy": 0.50},
    )
    assert accepted is False
    assert "below min" in reason
    accepted, reason = accepts(
        intent,
        {"latency_p50_s": 1.0, "accuracy": 0.50},
        {"latency_p50_s": 0.90, "accuracy": 0.51},
    )
    assert accepted is True


def test_error_rate_cap_is_checked_before_the_primary_metric():
    intent = {
        "objective": {"metric": "accuracy", "direction": "maximize"},
        "constraints": {"reliability": {"max_error_rate": 0.02}},
    }
    accepted, reason = accepts(
        intent,
        {"accuracy": 0.7, "error_rate": 0.01},
        {"accuracy": 0.9, "error_rate": 0.05},
    )
    assert accepted is False
    assert "max_error_rate" in reason


def test_diagnose_propose_and_final_handoff_stay_on_receipts(tmp_path):
    _, intent, workdir = _project(tmp_path)
    session = RsiSession(workdir)
    assert session.start(intent)["status"] == "completed"
    assert session.baseline()["status"] == "completed"
    diagnosis = tmp_path / "diagnosis.json"
    diagnosis.write_text(
        json.dumps(
            {
                "summary": "selector latency dominates",
                "findings": [{"class": "selector", "detail": "p95 rose"}],
                "recommended_plane": "system",
            }
        ),
        encoding="utf-8",
    )
    diagnosed = session.diagnose(diagnosis_path=diagnosis)
    assert diagnosed["status"] == "completed"
    assert diagnosed["diagnosis"]["aligned"] is True
    proposed = session.propose()
    assert proposed["proposer"]["proposer"] == "workspace"
    rejected = session.round()
    assert rejected["accepted"] is False
    final = session.final()
    assert final["status"] == "completed"
    assert final["handoff"]["to_plane"] == "routing"
    assert "recipe_lab.rsi.cli" in final["next_command"]


def test_round_without_diagnose_still_runs(tmp_path):
    _, intent, workdir = _project(tmp_path)
    session = RsiSession(workdir)
    assert session.start(intent)["status"] == "completed"
    assert session.baseline()["status"] == "completed"
    assert session.round()["accepted"] is False


def test_command_proposer_reads_the_kernel_request(tmp_path, monkeypatch):
    _, intent, workdir = _project(tmp_path)
    script = tmp_path / "proposer.py"
    script.write_text(
        "import json, os, pathlib\n"
        "request = json.loads(pathlib.Path(os.environ['VLLM_SR_RSI_REQUEST']).read_text())\n"
        "pathlib.Path(os.environ['VLLM_SR_RSI_RESULT']).write_text(\n"
        "    json.dumps({'status': 'ready', 'layer': request['layer']})\n"
        ")\n",
        encoding="utf-8",
    )
    payload = yaml.safe_load(intent.read_text(encoding="utf-8"))
    payload["proposer"] = "command"
    intent.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    monkeypatch.setenv("VLLM_SR_RSI_PROPOSER", f"python3 {script}")
    session = RsiSession(workdir)
    assert session.start(intent)["status"] == "completed"
    assert session.baseline()["status"] == "completed"
    proposed = session.propose()
    assert proposed["status"] == "completed"
    assert proposed["proposer"]["layer"] == "system"


def test_recipe_layer_measures_config_edit_instead_of_freezing_source(tmp_path):
    config, intent, workdir = _project(tmp_path)
    payload = yaml.safe_load(intent.read_text(encoding="utf-8"))
    payload["layer"] = "recipe"
    intent.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    session = RsiSession(workdir)
    started = session.start(intent)
    assert started["scope"]["plane"] == "routing"
    assert session.baseline()["status"] == "completed"
    original = config.read_text(encoding="utf-8")
    config.write_text(original + "\n# candidate\n", encoding="utf-8")
    result = session.round()
    assert result["status"] == "completed"
    assert "froze source" not in str(result.get("reason") or "")
    assert result["accepted"] is False
    assert config.read_text(encoding="utf-8") == original


def test_source_digest_follows_file_contents_and_ignores_owned_files(tmp_path):
    config, _, workdir = _project(tmp_path, git=True)
    source = tmp_path / "router.go"
    first = collect_identity(tmp_path, config, workdir=workdir)
    source.write_text("package mutated\n", encoding="utf-8")
    dirty = collect_identity(tmp_path, config, workdir=workdir)
    assert dirty.source_digest != first.source_digest
    source.write_text("package mutated again\n", encoding="utf-8")
    dirtier = collect_identity(tmp_path, config, workdir=workdir)
    assert dirtier.source_digest != dirty.source_digest
    config.write_text(
        config.read_text(encoding="utf-8") + "\n# recipe\n", encoding="utf-8"
    )
    recipe = collect_identity(tmp_path, config, workdir=workdir)
    assert recipe.source_digest == dirtier.source_digest
    assert recipe.config_digest != dirtier.config_digest
    workdir.mkdir(exist_ok=True)
    (workdir / "noise.txt").write_text("campaign\n", encoding="utf-8")
    campaign = collect_identity(tmp_path, config, workdir=workdir)
    assert campaign.source_digest == recipe.source_digest


def test_source_digest_survives_committing_a_dirty_file(tmp_path):
    config, _, workdir = _project(tmp_path, git=True)
    source = tmp_path / "router.go"
    source.write_text("package dirty\n", encoding="utf-8")
    before = collect_identity(tmp_path, config, workdir=workdir).source_digest
    _git(tmp_path, ["add", "router.go"])
    _git(
        tmp_path,
        [
            "-c",
            "user.email=rsi@example.com",
            "-c",
            "user.name=rsi",
            "commit",
            "-qm",
            "dirty",
        ],
    )
    after = collect_identity(tmp_path, config, workdir=workdir).source_digest
    assert after == before


def test_nested_source_root_hashes_its_own_dirty_file(tmp_path):
    repo = tmp_path / "repo"
    nested = repo / "project"
    nested.mkdir(parents=True)
    (repo / "router.go").write_text("package top\n", encoding="utf-8")
    config = nested / "config.yaml"
    config.write_text(TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8")
    source = nested / "router.go"
    source.write_text("package nested\n", encoding="utf-8")
    _git(repo, ["init", "-q"])
    _git(repo, ["add", "."])
    _git(
        repo,
        [
            "-c",
            "user.email=rsi@example.com",
            "-c",
            "user.name=rsi",
            "commit",
            "-qm",
            "init",
        ],
    )
    workdir = nested / ".rsi"
    before = collect_identity(nested, config, workdir=workdir).source_digest
    source.write_text("package nested-dirty\n", encoding="utf-8")
    dirty = collect_identity(nested, config, workdir=workdir).source_digest
    assert dirty != before
    (repo / "router.go").write_text("package top-dirty\n", encoding="utf-8")
    assert collect_identity(nested, config, workdir=workdir).source_digest == dirty


def test_artifacts_under_the_workdir_keep_their_own_digest(tmp_path):
    adapter = tmp_path / ".rsi" / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter.json").write_text("{}", encoding="utf-8")
    digest = directory_digest(adapter)
    empty = directory_digest(tmp_path / "missing")
    assert digest != empty
    (adapter / "adapter.json").write_text('{"ok": true}', encoding="utf-8")
    assert directory_digest(adapter) != digest


def test_ceiling_recommends_an_inner_plane_from_a_recipe_lab_ledger(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    rows = [
        {
            "id": "f1",
            "kind": "finding",
            "payload": {
                "class": "signal",
                "handoff": True,
                "detail": "classifier quality stalled",
            },
            "ts": "2026-12-31T00:00:01Z",
        },
        {
            "id": "v1",
            "kind": "verdict",
            "payload": {"verdict": "FAIL"},
            "ts": "2026-12-31T00:00:02Z",
        },
        {
            "id": "v2",
            "kind": "verdict",
            "payload": {"verdict": "FAIL"},
            "ts": "2026-12-31T00:00:03Z",
        },
        {
            "id": "v3",
            "kind": "verdict",
            "payload": {"verdict": "FAIL"},
            "ts": "2026-12-31T00:00:04Z",
        },
    ]
    ledger.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    analysis = analyze_routing_ceiling(ledger, window=3)
    assert analysis["handoff"] is True
    assert analysis["recommended_plane"] == "model"
    result = CliRunner().invoke(
        rsi, ["ceiling", "--ledger", str(ledger), "--workdir", str(tmp_path / ".rsi")]
    )
    assert result.exit_code == 0
    body = json.loads(result.output)
    assert body["handoff"]["to_layer"] == "model"


def test_kernel_modules_do_not_import_recipe_lab():
    root = Path(__file__).resolve().parents[1] / "cli" / "rsi"
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "from recipe_lab" not in text
        assert "import recipe_lab" not in text


def test_campaign_kernel_does_not_import_model_overlay_or_service():
    root = Path(__file__).resolve().parents[1] / "cli" / "rsi"
    for name in ("session.py", "engine.py", "snapshot.py", "evaluate.py"):
        text = (root / name).read_text(encoding="utf-8")
        assert "from cli.rsi.model" not in text
        assert "import cli.rsi.model" not in text


def test_model_scope_freezes_the_base_model(tmp_path):
    _config, intent, workdir = _project(tmp_path)
    payload = yaml.safe_load(intent.read_text(encoding="utf-8"))
    payload["layer"] = "model"
    intent.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    started = RsiSession(workdir).start(intent)
    assert started["scope"]["mutable"] == ["adapter"]
    assert "model" in started["scope"]["frozen"]
    assert "source" in started["scope"]["frozen"]


def test_model_round_requires_an_adapter_change(tmp_path):
    _, intent, workdir = _project(tmp_path)
    payload = yaml.safe_load(intent.read_text(encoding="utf-8"))
    payload["layer"] = "model"
    intent.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    session = RsiSession(workdir)
    assert session.start(intent)["status"] == "completed"
    assert session.baseline()["status"] == "completed"
    rejected = session.round()
    assert rejected["accepted"] is False
    assert rejected["reason"] == "model candidate did not change the adapter"
