"""Offline learning must keep a decision in the recipe that selected it."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import yaml
from cli.commands.optimize import optimize
from cli.commands.recipe_learning import EvalCase, build_recipe_learning_artifact
from click.testing import CliRunner


def _config() -> dict:
    return {
        "version": "v0.5",
        "entrypoints": [
            {"model_names": ["vllm-sr/auto"], "recipe": "default", "default": True},
            {"model_names": ["vllm-sr/analysis"], "recipe": "analysis"},
        ],
        "recipes": [
            {"name": "default", "decisions": [{"name": "shared", "priority": 30}]},
            {
                "name": "analysis",
                "decisions": [
                    {"name": "shared", "priority": 70},
                    {"name": "focused", "priority": 65},
                ],
            },
        ],
    }


def _run_recipe_learning(
    tmp_path: Path, config: dict, records: list[dict], cases: list[dict], *args: str
) -> tuple[Path, str]:
    replay = tmp_path / "replay.json"
    evaluation = tmp_path / "cases.json"
    source = tmp_path / "config.yaml"
    report = tmp_path / "report"
    replay.write_text(json.dumps({"object": "router_replay.list", "data": records}))
    evaluation.write_text(json.dumps(cases))
    source.write_text(yaml.safe_dump(config))
    result = CliRunner().invoke(
        optimize,
        [
            "recipe-learning",
            "--replay-file",
            str(replay),
            "--cases-file",
            str(evaluation),
            "--recipe-file",
            str(source),
            "--output-dir",
            str(report),
            *args,
        ],
    )
    assert result.exit_code == 0, result.output
    assert yaml.safe_load(source.read_text()) == config
    return report, result.stdout


def _run_misses(tmp_path: Path, recipes: list[str], *args: str) -> Path:
    records = []
    cases = []
    for index, recipe in enumerate(recipes):
        key = f"miss-{index}"
        record = {"id": key, "decision": "shared"}
        if recipe:
            record["recipe"] = recipe
        records.append(record)
        cases.append({"replay_id": key, "expected_decision": "focused"})
    report, _ = _run_recipe_learning(tmp_path, _config(), records, cases, *args)
    return report


def test_reused_output_removes_stale_candidate_for_ambiguous_replay(
    tmp_path: Path,
) -> None:
    report = _run_misses(tmp_path, ["analysis"])
    candidate = report / "candidate_01.yaml"
    recipes = yaml.safe_load(candidate.read_text())["recipes"]
    assert recipes[1]["decisions"][0]["priority"] == 60
    user_file = report / "candidate_99.yaml"
    user_file.write_text("keep me")

    _run_misses(tmp_path, [""])

    (entry,) = json.loads((report / "summary.json").read_text())["candidate_recipes"]
    assert entry["recipe"] is None
    assert not candidate.exists()
    assert user_file.read_text() == "keep me"


def test_reused_output_tracks_fewer_candidates_and_report_only(tmp_path: Path) -> None:
    report = _run_misses(tmp_path, ["analysis", "default"])
    assert (report / "candidate_02.yaml").exists()

    _run_misses(tmp_path, ["default"])
    assert not (report / "candidate_02.yaml").exists()
    recipes = yaml.safe_load((report / "candidate_01.yaml").read_text())["recipes"]
    assert [r["decisions"][0]["priority"] for r in recipes] == [20, 70]

    _run_misses(tmp_path, ["default"], "--report-only")
    assert not list(report.glob("candidate_*.yaml"))


def test_reused_output_with_yaml_aliases(tmp_path: Path) -> None:
    config = _config()
    config["recipes"].append(
        {"name": "extra", "decisions": config["recipes"][0]["decisions"]}
    )
    cases = [{"replay_id": "miss", "expected_decision": "focused"}]
    record = {"id": "miss", "recipe": "analysis", "decision": "shared"}
    report, _ = _run_recipe_learning(tmp_path, config, [record], cases)
    assert (report / "candidate_01.yaml").exists()

    _run_recipe_learning(tmp_path, config, [record], cases, "--report-only")
    assert not (report / "candidate_01.yaml").exists()


@pytest.mark.parametrize("filename", ["candidate_01.yaml", "CANDIDATE_01.yaml"])
def test_reused_output_preserves_candidate_used_as_input(
    tmp_path: Path, filename: str
) -> None:
    report = _run_misses(tmp_path, ["analysis"])
    candidate = report / "candidate_01.yaml"
    source = report / filename
    if not source.exists():
        # Exercise the same file under two names on case-sensitive filesystems.
        source.hardlink_to(candidate)
    previous = source.read_bytes()
    result = CliRunner().invoke(
        optimize,
        [
            "recipe-learning",
            "--recipe-file",
            str(source),
            "--replay-file",
            str(tmp_path / "replay.json"),
            "--output-dir",
            str(report),
            "--report-only",
        ],
    )
    assert result.exit_code == 0, result.output
    assert source.read_bytes() == previous
    assert candidate.samefile(source)


def test_reused_output_keeps_private_report_permissions(tmp_path: Path) -> None:
    report = _run_misses(tmp_path, ["analysis"])
    for path in report.iterdir():
        path.chmod(0o600)

    _run_misses(tmp_path, ["default"])

    for path in report.iterdir():
        assert path.stat().st_mode & 0o077 == 0, path.name


@pytest.mark.parametrize("symlink", [False, True])
def test_reused_output_preserves_user_changes(tmp_path: Path, symlink: bool) -> None:
    report = _run_misses(tmp_path, ["analysis"])
    candidate = report / "candidate_01.yaml"
    if symlink:
        target = tmp_path / "mine.yaml"
        candidate.rename(target)
        candidate.symlink_to(target)
    else:
        candidate.write_text(candidate.read_text() + "# my edits\n")
    contents = candidate.read_bytes()

    _run_misses(tmp_path, [""])

    assert candidate.is_symlink() == symlink
    assert candidate.read_bytes() == contents


@pytest.mark.parametrize(
    "filename", ["candidate_01.yaml", "metrics.json", "summary.json"]
)
def test_report_collision_preserves_user_files(tmp_path: Path, filename: str) -> None:
    report = _run_misses(tmp_path, ["analysis"])
    (report / filename).write_text("my changes")
    previous = {p.name: p.read_bytes() for p in report.iterdir()}
    result = CliRunner().invoke(
        optimize,
        [
            "recipe-learning",
            "--replay-file",
            str(tmp_path / "replay.json"),
            "--cases-file",
            str(tmp_path / "cases.json"),
            "--recipe-file",
            str(tmp_path / "config.yaml"),
            "--output-dir",
            str(report),
        ],
    )

    assert result.exit_code != 0
    assert filename in result.output
    assert {p.name: p.read_bytes() for p in report.iterdir()} == previous


@pytest.mark.parametrize("recipe", ["default", "analysis"])
def test_unnamed_flat_recipe_writes_candidate(tmp_path: Path, recipe: str) -> None:
    config = {"decisions": [{"name": "shared", "priority": 70}]}
    report, _ = _run_recipe_learning(
        tmp_path,
        config,
        [{"id": "miss", "recipe": recipe, "decision": "shared"}],
        [{"replay_id": "miss", "expected_decision": "focused"}],
    )

    (patch,) = json.loads((report / "recipe_patch.json").read_text())["suggestions"]
    assert patch["recipe"] == recipe
    (candidate,) = report.glob("candidate_*.yaml")
    assert yaml.safe_load(candidate.read_text()) == {
        "decisions": [{"name": "shared", "priority": 60}]
    }


@pytest.mark.parametrize("include_default", [False, True])
def test_recipe_learning_targets_the_recorded_recipe(
    tmp_path: Path, include_default: bool
) -> None:
    config = _config()
    records = [
        {
            "id": "miss",
            "recipe": "analysis",
            "decision": "shared",
            "route_diagnostics": {"decision": "shared", "selected_model": "model-b"},
        }
    ]
    cases = [{"replay_id": "miss", "expected_decision": "focused"}]
    if include_default:
        records.append({"id": "hit", "recipe": "default", "decision": "shared"})
        cases.append({"replay_id": "hit", "expected_decision": "shared"})

    report, stdout = _run_recipe_learning(tmp_path, config, records, cases)
    assert "analysis/shared" in stdout

    metrics = json.loads((report / "metrics.json").read_text())
    routes = metrics["per_decision"]
    assert routes["analysis/shared"]["route_correctness"] == 0.0
    assert routes["analysis/shared"]["route_evaluated"] == 1
    assert "shared" not in routes
    if include_default:
        assert routes["default/shared"]["route_correctness"] == 1.0
        assert metrics["overall"]["route_correctness"] == 0.5

    findings = json.loads((report / "findings.json").read_text())
    (miss,) = [f for f in findings if f["type"] == "wrong_decision"]
    assert (miss["recipe"], miss["decision"]) == ("analysis", "shared")
    assert miss["evidence"]["replay_ids"] == ["miss"]
    assert len({f["id"] for f in findings}) == len(findings)
    (patch,) = json.loads((report / "recipe_patch.json").read_text())["suggestions"]
    assert patch["finding_id"] == miss["id"]
    assert patch["recipe"] == "analysis"
    assert patch["path"] == "/decisions/shared/priority"

    (candidate,) = report.glob("candidate_*.yaml")
    expected = deepcopy(config)
    expected["recipes"][1]["decisions"][0]["priority"] = 60
    assert yaml.safe_load(candidate.read_text()) == expected
    (experiment,) = json.loads((report / "experiment_results.json").read_text())[
        "candidates"
    ]
    deltas = experiment["deltas"]["per_decision"]
    assert deltas["analysis/shared"]["route_correctness"] > 0
    if include_default:
        assert deltas["default/shared"]["route_correctness"] == 0


@pytest.mark.parametrize(
    ("config", "recipe"),
    [
        pytest.param(_config(), "missing", id="unknown-recipe"),
        pytest.param(_config(), "", id="ambiguous-replay"),
        pytest.param(
            {"name": "analysis", "decisions": [{"name": "shared"}]},
            "default",
            id="different-flat-name",
        ),
        pytest.param(
            {"recipes": [{"decisions": [{"name": "shared"}]}]},
            "default",
            id="unnamed-list-entry",
        ),
        pytest.param(
            {"decisions": [{"name": "shared"}, {"name": "shared"}]},
            "default",
            id="duplicate-flat-decision",
        ),
    ],
)
def test_unresolved_recipe_keeps_only_the_suggestion(
    tmp_path: Path, config: dict, recipe: str
) -> None:
    record = {"id": "miss", "decision": "shared"}
    if recipe:
        record["recipe"] = recipe
    report, _ = _run_recipe_learning(
        tmp_path,
        config,
        [record],
        [{"replay_id": "miss", "expected_decision": "focused"}],
    )
    artifact = json.loads((report / "summary.json").read_text())
    (candidate,) = artifact["candidate_recipes"]
    assert candidate["recipe"] is None
    assert candidate["note"]
    assert artifact["recipe_patch"]["suggestions"]
    assert not list(report.glob("candidate_*.yaml"))


def test_model_outcomes_and_adaptation_patches_are_recipe_local() -> None:
    records = [
        {
            "recipe": recipe,
            "decision": "shared",
            "selected_model": "small",
            "outcomes": [{"target": "model", "verdict": verdict}],
        }
        for recipe, verdict in [("default", "good_fit"), ("analysis", "underpowered")]
    ]
    artifact = build_recipe_learning_artifact(records, recipe=_config())
    seeds = artifact["experience_seed_pack"]["records"]
    assert {s["recipe"]: s["quality_seed"] for s in seeds} == {
        "analysis": 0.0,
        "default": 1.0,
    }
    (candidate,) = artifact["candidate_recipes"]
    default, analysis = candidate["recipe"]["recipes"]
    assert default == _config()["recipes"][0]
    assert (
        analysis["decisions"][0]["adaptations"]["adaptation"]["candidate_set"] == "tier"
    )


def test_recipe_learning_detaches_aliased_decisions() -> None:
    config = yaml.safe_load(
        """
recipes:
  - name: default
    decisions: &routes
      - {name: shared, priority: 70}
      - {name: focused, priority: 65}
  - name: analysis
    decisions: *routes
"""
    )
    artifact = build_recipe_learning_artifact(
        [{"id": "miss", "recipe": "analysis", "decision": "shared"}],
        {"miss": EvalCase(expected_decision="focused")},
        config,
    )
    (candidate,) = artifact["candidate_recipes"]
    default, analysis = candidate["recipe"]["recipes"]
    assert default["decisions"][0]["priority"] == 70
    assert analysis["decisions"][0]["priority"] == 60
    assert config["recipes"][1]["decisions"][0]["priority"] == 70


def test_decision_names_with_path_separators_remain_distinct() -> None:
    decision = "shared/special~1"
    config = {"name": "analysis", "decisions": [{"name": decision, "priority": 70}]}
    artifact = build_recipe_learning_artifact(
        [
            {
                "id": "miss",
                "session_id": "one",
                "recipe": "analysis",
                "decision": decision,
            },
            {
                "id": "hit",
                "session_id": "two",
                "recipe": "analysis/shared",
                "decision": "special~1",
            },
        ],
        {"miss": EvalCase(expected_decision="focused")},
        config,
    )
    expected = {
        "analysis/shared~1special~01",
        "analysis~1shared/special~01",
    }
    assert set(artifact["metrics"]["per_decision"]) == expected
    assert set(artifact["metrics"]["runs"]["per_decision"]) == expected
    (candidate,) = artifact["candidate_recipes"]
    assert candidate["recipe"]["decisions"][0]["priority"] == 60
