"""Tests for the manifest-backed offline confidence calibration workflow."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pytest
import yaml

from tuning.confidence_calibration import (
    ConfidenceCalibrationError,
    ConfidenceRecord,
    build_artifact,
    evaluate_threshold,
    load_confidence_inputs,
    runtime_normalization,
    write_artifact,
)
from tuning.scenarios.confidence import (
    hybrid_confidence,
    normalize_logprob,
    normalize_margin,
)

FIXTURE_MANIFEST = (
    Path(__file__).parent / "fixtures" / "confidence_calibration_v1" / "manifest.json"
)
HYBRID_FIXTURE_DIR = (
    Path(__file__).parent / "fixtures" / "confidence_calibration_hybrid_v1"
)
HYBRID_FIXTURE_MANIFEST = HYBRID_FIXTURE_DIR / "manifest.json"
ESCALATE_FRAGMENT = (
    Path(__file__).parents[4]
    / "config"
    / "fragments"
    / "algorithm"
    / "looper"
    / "escalate.yaml"
)


def _avg_logprob(confidence: float) -> float:
    return 3.0 * confidence - 3.0


def _write_split(
    root: Path,
    split: str,
    rows: list[tuple[str, float, bool, bool]],
) -> None:
    small = []
    large = []
    for question_id, confidence, correct_small, correct_large in rows:
        small.append(
            {
                "question_id": question_id,
                "category": "math",
                "avg_logprob": _avg_logprob(confidence),
                "correct": correct_small,
            }
        )
        large.append(
            {
                "question_id": question_id,
                "category": "math",
                "predicted": "right" if correct_large else "wrong",
                "correct_answer": "right",
            }
        )
    (root / f"small-{split}.json").write_text(json.dumps(small), encoding="utf-8")
    (root / f"large-{split}.json").write_text(json.dumps(large), encoding="utf-8")


def _write_manifest(
    root: Path,
    *,
    calibration: list[tuple[str, float, bool, bool]],
    held_out: list[tuple[str, float, bool, bool]],
    train: list[tuple[str, float, bool, bool]] | None = None,
    max_escalation_rate: float = 0.5,
    min_net_uplift: int = 0,
) -> Path:
    _write_split(root, "train", train or [("train-1", 0.5, True, True)])
    _write_split(root, "calibration", calibration)
    _write_split(root, "held-out", held_out)
    manifest = {
        "schema_version": "confidence-calibration/v1",
        "name": "fixture-confidence-calibration",
        "method": "avg_logprob",
        "score_domain": {"min": 0.0, "max": 1.0},
        "normalization": {
            "type": "linear_clamped",
            "min_logprob": -3.0,
            "max_logprob": 0.0,
        },
        "dataset": {
            "name": "fixture",
            "version": "v1",
            "digest": "sha256:fixture",
        },
        "population": "Fixed paired fixture questions",
        "outcome": "Whether the model answer matches the answer key",
        "expected_impact": "Improve escalation quality within the declared budget",
        "models": {
            "small": {"id": "small-fixture", "version": "v1"},
            "large": {"id": "large-fixture", "version": "v1"},
        },
        "splits": {
            "train": {
                "small_results": "small-train.json",
                "large_results": "large-train.json",
            },
            "calibration": {
                "small_results": "small-calibration.json",
                "large_results": "large-calibration.json",
            },
            "held_out": {
                "small_results": "small-held-out.json",
                "large_results": "large-held-out.json",
            },
        },
        "objective": {
            "primary_metric": "accuracy",
            "max_escalation_rate": max_escalation_rate,
            "min_net_uplift": min_net_uplift,
        },
        "fallback": {"on_no_safe_threshold": "retain_current"},
        "policy": {
            "current_threshold": 0.72,
            "rollback_identity": "threshold-0.72",
        },
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def test_evaluate_threshold_reports_calibration_and_policy_metrics():
    records = [
        ConfidenceRecord("q1", "math", 0.9, True, True, "held_out"),
        ConfidenceRecord("q2", "math", 0.8, False, True, "held_out"),
        ConfidenceRecord("q3", "math", 0.2, True, True, "held_out"),
    ]

    metrics = evaluate_threshold(records, 0.85)

    assert metrics["accuracy"] == 1.0
    assert metrics["escalation_rate"] == pytest.approx(2 / 3)
    assert metrics["uplifts"] == 1
    assert metrics["regressions"] == 0
    assert metrics["calibration"]["brier"] == pytest.approx(0.43)
    assert metrics["calibration"]["ece_10"] == pytest.approx(17 / 30)
    assert metrics["uncertainty"]["accuracy_95_ci"] == pytest.approx(
        [0.4385, 1.0], abs=1e-4
    )


def test_artifact_selects_on_calibration_and_reports_held_out(tmp_path: Path):
    manifest_path = _write_manifest(
        tmp_path,
        calibration=[
            ("c1", 0.2, False, True),
            ("c2", 0.3, False, True),
            ("c3", 0.8, True, True),
            ("c4", 0.9, True, True),
        ],
        held_out=[
            ("h1", 0.2, True, False),
            ("h2", 0.3, True, False),
            ("h3", 0.8, True, True),
            ("h4", 0.9, True, True),
        ],
    )

    artifact = build_artifact(manifest_path)

    assert artifact["status"] == "candidate"
    assert artifact["selection"]["split"] == "calibration"
    assert artifact["selection"]["threshold"] == pytest.approx(0.55)
    assert artifact["baseline"]["threshold"] == 0.72
    assert artifact["baseline"]["metrics"]["held_out"]["n_items"] == 4
    assert artifact["metrics"]["train"]["n_items"] == 1
    assert artifact["metrics"]["calibration"]["accuracy"] == 1.0
    assert artifact["metrics"]["held_out"]["accuracy"] == 0.5
    assert artifact["candidate_config_diff"]["path"] == (
        "algorithm.escalate.accept.confidence.gte"
    )
    assert artifact["artifact_id"].startswith("sha256:")


def test_no_safe_threshold_uses_declared_fallback(tmp_path: Path):
    manifest_path = _write_manifest(
        tmp_path,
        calibration=[("c1", 0.2, False, True), ("c2", 0.8, True, True)],
        held_out=[("h1", 0.2, True, False), ("h2", 0.8, True, True)],
        max_escalation_rate=0.0,
        min_net_uplift=1,
    )

    artifact = build_artifact(manifest_path)

    assert artifact["status"] == "no_safe_threshold"
    assert artifact["selection"]["reason"] == "no_candidate_satisfies_constraints"
    assert artifact["fallback"]["effective_threshold"] == 0.72
    assert artifact["candidate_config_diff"] is None


def test_selection_uses_exact_rates_for_hard_constraints(tmp_path: Path):
    manifest_path = _write_manifest(
        tmp_path,
        calibration=[
            ("c1", 0.2, False, True),
            ("c2", 0.8, True, True),
            ("c3", 0.9, True, True),
        ],
        held_out=[
            ("h1", 0.2, False, True),
            ("h2", 0.8, True, True),
            ("h3", 0.9, True, True),
        ],
        max_escalation_rate=0.333,
        min_net_uplift=1,
    )

    artifact = build_artifact(manifest_path)

    assert artifact["status"] == "no_safe_threshold"
    assert artifact["selection"]["reason"] == "no_candidate_satisfies_constraints"


def test_manifest_rejects_question_id_overlap(tmp_path: Path):
    manifest_path = _write_manifest(
        tmp_path,
        train=[("same", 0.2, True, True)],
        calibration=[("same", 0.3, False, True)],
        held_out=[("held", 0.8, True, True)],
    )

    with pytest.raises(ConfidenceCalibrationError, match="appears in both"):
        load_confidence_inputs(manifest_path)


def test_candidate_path_exists_in_escalate_config():
    # Resolve the path in the maintained example, so that renaming the config
    # field fails here instead of leaving artifacts with a removed path.
    recipes = yaml.safe_load(ESCALATE_FRAGMENT.read_text(encoding="utf-8"))["recipes"]
    value = next(
        decision
        for recipe in recipes
        for decision in recipe["decisions"]
        if decision["name"] == "escalate-on-confidence"
    )
    path = build_artifact(FIXTURE_MANIFEST)["candidate_config_diff"]["path"]
    for key in path.split("."):
        value = value[key]

    assert isinstance(value, float)


def test_avg_logprob_fixture_artifact_is_unchanged():
    # The ID hashes the whole artifact. avg_logprob output must not
    # change when methods are added; update this only for an intended change.
    assert build_artifact(FIXTURE_MANIFEST)["artifact_id"] == (
        "sha256:994c5b48ed2f717496655251ad70849875690434771a5acae140a5d004981b04"
    )


def test_artifact_id_is_deterministic(tmp_path: Path):
    manifest_path = _write_manifest(
        tmp_path,
        calibration=[("c1", 0.2, False, True), ("c2", 0.8, True, True)],
        held_out=[("h1", 0.2, False, True), ("h2", 0.8, True, True)],
    )

    first = build_artifact(manifest_path)
    second = build_artifact(manifest_path)

    assert first == second


def test_checked_in_fixture_rebuilds_without_network():
    first = build_artifact(FIXTURE_MANIFEST)
    second = build_artifact(FIXTURE_MANIFEST)

    assert first == second
    assert first["artifact_schema_version"] == "confidence-calibration-artifact/v1"
    assert first["split_counts"] == {
        "train": 1,
        "calibration": 4,
        "held_out": 4,
    }
    assert first["selection"]["split"] == "calibration"
    assert first["selection"]["threshold"] == pytest.approx(0.55)
    assert first["collection"]["mode"] == "checked-in-fixture"


@pytest.mark.parametrize("lower", [0.500000001, 0.500000008])
def test_config_proposal_preserves_policy_after_json_round_trip(tmp_path, lower):
    manifest_path = _write_manifest(
        tmp_path,
        calibration=[
            ("c1", lower, False, True),
            ("c2", lower + 0.000000001, True, False),
        ],
        held_out=[
            ("h1", lower, False, True),
            ("h2", lower + 0.000000001, True, False),
        ],
        min_net_uplift=1,
    )
    artifact = build_artifact(manifest_path)
    output = tmp_path / "artifact.json"
    write_artifact(artifact, output)
    restored = json.loads(output.read_text(encoding="utf-8"))
    proposed = restored["candidate_config_diff"]["to"]
    selected = artifact["selection"]["threshold"]
    _, splits, _ = load_confidence_inputs(manifest_path)

    for split in ("calibration", "held_out"):
        records = splits[split]
        assert [r.question_id for r in records if r.confidence < proposed] == [
            r.question_id for r in records if r.confidence < selected
        ]
        metrics = evaluate_threshold(records, proposed)
        assert metrics == restored["metrics"][split]
        assert metrics["net_uplift"] == 1
        assert metrics["regressions"] == 0
    assert proposed == selected
    assert restored["fallback"]["effective_threshold"] == selected


def test_retained_and_baseline_thresholds_survive_json_round_trip(tmp_path):
    manifest_path = _write_manifest(
        tmp_path,
        calibration=[("c1", 0.500000001, False, True)],
        held_out=[("h1", 0.500000001, False, True)],
        max_escalation_rate=0.0,
        min_net_uplift=1,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    threshold = 0.5000000015
    manifest["policy"]["current_threshold"] = threshold
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    artifact = build_artifact(manifest_path)
    output = tmp_path / "artifact.json"
    write_artifact(artifact, output)
    restored = json.loads(output.read_text(encoding="utf-8"))
    _, splits, _ = load_confidence_inputs(manifest_path)

    assert restored["status"] == "no_safe_threshold"
    assert restored["candidate_config_diff"] is None
    for saved_threshold in (
        restored["baseline"]["threshold"],
        restored["fallback"]["effective_threshold"],
    ):
        metrics = evaluate_threshold(splits["held_out"], saved_threshold)
        assert metrics == restored["metrics"]["held_out"]
        assert metrics == restored["baseline"]["metrics"]["held_out"]
        assert metrics["escalated"] == 1
        assert saved_threshold == threshold


def test_manifest_cli_builds_artifact_from_outside_repository(tmp_path):
    import subprocess
    import sys

    command = Path(__file__).resolve().parents[1] / "build_confidence_artifact.py"
    output = tmp_path / "reports" / "artifact.json"
    result = subprocess.run(
        [
            sys.executable,
            str(command),
            "--manifest",
            str(FIXTURE_MANIFEST.resolve()),
            "--output",
            str(output),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    artifact = json.loads(output.read_text())
    assert artifact == build_artifact(FIXTURE_MANIFEST)
    assert artifact["artifact_id"] in result.stdout


def _copy_hybrid_fixture(tmp_path: Path, **changes) -> Path:
    """Copy the hybrid fixture and apply top-level manifest changes (None removes a key)."""
    root = tmp_path / "hybrid"
    shutil.copytree(HYBRID_FIXTURE_DIR, root)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if value is None:
            manifest.pop(key, None)
        else:
            manifest[key] = value
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path


@pytest.mark.parametrize(
    ("margin", "expected"),
    [
        (-1.0, 0.0),
        (0.0, 0.0),
        (3.0, 1.0 - math.exp(-1.0)),
        (30.0, 1.0 - math.exp(-10.0)),
    ],
)
def test_normalize_margin_matches_runtime(margin, expected):
    # pkg/looper/escalate.go normalizeMargin: 0 for margin <= 0, else 1 - exp(-margin/3).
    assert normalize_margin(margin) == pytest.approx(expected)


def test_hybrid_confidence_matches_runtime_weighted_sum():
    expected = 0.65 * 0.5 + 0.35 * (1.0 - math.exp(-1.0))
    assert hybrid_confidence(-1.5, 3.0, 0.65, 0.35) == pytest.approx(expected)
    assert hybrid_confidence(-1.5, 3.0) == pytest.approx(
        0.5 * normalize_logprob(-1.5) + 0.5 * normalize_margin(3.0)
    )


def test_hybrid_fixture_scores_with_declared_weights():
    _, splits, _ = load_confidence_inputs(HYBRID_FIXTURE_MANIFEST)
    small = json.loads(
        (HYBRID_FIXTURE_DIR / "small-calibration.json").read_text(encoding="utf-8")
    )
    expected = {
        item["question_id"]: hybrid_confidence(
            item["avg_logprob"], item["avg_margin"], 0.65, 0.35
        )
        for item in small
    }
    assert {r.question_id: r.confidence for r in splits["calibration"]} == (
        pytest.approx(expected)
    )


def test_hybrid_fixture_separates_answers_that_avg_logprob_cannot():
    artifact = build_artifact(HYBRID_FIXTURE_MANIFEST)

    assert artifact == build_artifact(HYBRID_FIXTURE_MANIFEST)
    assert artifact["method"] == "hybrid"
    assert artifact["normalization"] == runtime_normalization("hybrid")
    assert artifact["hybrid_weights"] == {"logprob_weight": 0.65, "margin_weight": 0.35}
    assert artifact["unsupported_regions"] == ["confidence methods other than hybrid"]
    assert artifact["status"] == "candidate"
    # c1 and c2 are the only wrong small answers; the threshold falls between
    # c2's and c3's hybrid scores and escalates exactly those two.
    low = hybrid_confidence(-0.2, 0.8, 0.65, 0.35)
    high = hybrid_confidence(-0.1, 6.0, 0.65, 0.35)
    assert low < artifact["selection"]["threshold"] < high
    assert artifact["metrics"]["calibration"]["escalated"] == 2
    assert artifact["metrics"]["calibration"]["accuracy"] == 1.0

    # Every answer has avg_logprob confidence >= 0.9, so avg_logprob with the
    # same data and the 0.72 policy escalates nothing.
    small = json.loads(
        (HYBRID_FIXTURE_DIR / "small-calibration.json").read_text(encoding="utf-8")
    )
    assert min(normalize_logprob(item["avg_logprob"]) for item in small) >= 0.9


def test_margin_method_reads_avg_margin(tmp_path: Path):
    manifest_path = _copy_hybrid_fixture(
        tmp_path,
        method="margin",
        normalization=runtime_normalization("margin"),
        hybrid_weights=None,
    )

    artifact = build_artifact(manifest_path)
    _, splits, _ = load_confidence_inputs(manifest_path)

    assert artifact["method"] == "margin"
    assert "hybrid_weights" not in artifact
    assert [r.confidence for r in splits["held_out"]] == pytest.approx(
        [normalize_margin(m) for m in (0.4, 0.8, 6.0, 9.0)]
    )


def test_hybrid_without_weights_uses_runtime_defaults(tmp_path: Path):
    manifest_path = _copy_hybrid_fixture(tmp_path, hybrid_weights=None)

    artifact = build_artifact(manifest_path)
    _, splits, _ = load_confidence_inputs(manifest_path)

    assert artifact["hybrid_weights"] == {"logprob_weight": 0.5, "margin_weight": 0.5}
    assert splits["calibration"][0].confidence == pytest.approx(
        hybrid_confidence(-0.3, 0.4)
    )


def test_margin_method_requires_avg_margin(tmp_path: Path):
    manifest_path = _copy_hybrid_fixture(tmp_path)
    small_path = manifest_path.parent / "small-calibration.json"
    small = json.loads(small_path.read_text(encoding="utf-8"))
    del small[0]["avg_margin"]
    small_path.write_text(json.dumps(small), encoding="utf-8")

    with pytest.raises(
        ConfidenceCalibrationError, match=r"c1\.avg_margin must be numeric"
    ):
        load_confidence_inputs(manifest_path)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"method": "self_verify"}, "method must be one of"),
        (
            {"normalization": runtime_normalization("avg_logprob")},
            "runtime hybrid transform",
        ),
        (
            {"method": "margin", "normalization": runtime_normalization("margin")},
            "hybrid_weights applies only to method 'hybrid'",
        ),
        (
            {"hybrid_weights": {"logprob_weight": 0.0, "margin_weight": 1.0}},
            "treats 0 as the 0.5 default",
        ),
        (
            {"hybrid_weights": {"logprob_weight": 0.6, "margin_weight": 0.6}},
            "must sum to 1",
        ),
        ({"hybrid_weights": {"logprob_weight": 1.0}}, "exactly logprob_weight"),
    ],
)
def test_manifest_rejects_inconsistent_method_settings(tmp_path, changes, message):
    manifest_path = _copy_hybrid_fixture(tmp_path, **changes)

    with pytest.raises(ConfidenceCalibrationError, match=message):
        load_confidence_inputs(manifest_path)
