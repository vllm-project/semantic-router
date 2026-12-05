"""Tests for the Router Model provenance manifest contract."""

import pathlib
import sys

import pytest
import yaml

TEST_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(TEST_DIR))

from provenance import emit as emit_mod  # noqa: E402
from provenance.crossref import (  # noqa: E402
    artifact_identity_digest,
    file_digest,
    validate_bundle,
    verify_artifact_bytes,
)
from provenance.emit import build_evaluation_manifest, write_manifest  # noqa: E402
from provenance.manifest import ManifestError, load_manifest  # noqa: E402
from provenance.metrics import (  # noqa: E402
    SINGLE_MAPPED_GOLD_CLASS_REASON,
    abstention_curve,
    calibration_metrics,
    classification_metrics,
    discrimination,
    gold_class_comparability,
    latency_percentiles,
    operating_points,
)
from provenance.redaction import RedactionError  # noqa: E402

DATASET_REVISION = "a" * 40
ARTIFACT_REVISION = "b" * 40
CODE_REVISION = "c" * 40
BASE_REVISION = "d" * 40
FILE_DIGEST = "sha256:" + "1" * 64


def dataset_manifest(**overrides):
    manifest = {
        "schema_version": "v1",
        "kind": "dataset",
        "id": "jailbreak-detection-dataset",
        "task": "jailbreak",
        "source": {
            "type": "huggingface",
            "locator": "vllm-sr/jailbreak-detection-dataset",
            "revision": DATASET_REVISION,
        },
        "license": "unknown-upstream",
        "splits": [{"name": "test", "rows": 827, "digest": "sha256:" + "2" * 64}],
        "preprocessing": {
            "text_field": "text",
            "label_field": "label",
            "steps": ["load the published split without shuffling"],
        },
        "label_mapping": {"benign": 0, "jailbreak": 1},
    }
    manifest.update(overrides)
    return manifest


def run_manifest(**overrides):
    manifest = {
        "schema_version": "v1",
        "kind": "run",
        "id": "prompt-guard-r8",
        "task": "jailbreak",
        "base_model": {"repo": "jhu-clsp/mmBERT-base", "revision": BASE_REVISION},
        "code": {
            "repo": "vllm-project/semantic-router",
            "revision": CODE_REVISION,
            "entrypoint": "src/training/model_classifier/x.py",
            "dirty": False,
        },
        "dataset_refs": [
            {
                "id": "jailbreak-detection-dataset",
                "revision": DATASET_REVISION,
                "splits": ["test"],
            }
        ],
        "seed": 42,
        "hyperparameters": {"lora_rank": 8},
        "dependencies": {"python": "3.12.3", "packages": {"torch": "2.13.0"}},
        "label_mapping": {"benign": 0, "jailbreak": 1},
    }
    manifest.update(overrides)
    return manifest


def artifact_manifest(**overrides):
    files = [{"path": "config.json", "size_bytes": 12, "digest": FILE_DIGEST}]
    manifest = {
        "schema_version": "v1",
        "kind": "artifact",
        "id": "mmbert32k-jailbreak-detector-merged",
        "task": "jailbreak",
        "identity": {
            "repo": "vllm-sr/mmbert32k-jailbreak-detector-merged",
            "revision": ARTIFACT_REVISION,
            "digest": artifact_identity_digest(files),
        },
        "run_ref": {"id": "prompt-guard-r8"},
        "files": files,
        "label_mapping": {"benign": 0, "jailbreak": 1},
        "runtime": {
            "architecture": "ModernBertForSequenceClassification",
            "max_position_embeddings": 32768,
            "num_labels": 2,
        },
    }
    manifest.update(overrides)
    return manifest


def evaluation_manifest(**overrides):
    manifest = {
        "schema_version": "v1",
        "kind": "evaluation",
        "id": "jailbreak-test-baseline",
        "task": "jailbreak",
        "artifact_ref": {
            "id": "mmbert32k-jailbreak-detector-merged",
            "revision": ARTIFACT_REVISION,
            "digest": artifact_manifest()["identity"]["digest"],
        },
        "dataset_ref": {
            "id": "jailbreak-detection-dataset",
            "revision": DATASET_REVISION,
            "splits": ["test"],
        },
        "split_rule": "by_source",
        "harness": {
            "code": {
                "repo": "vllm-project/semantic-router",
                "revision": CODE_REVISION,
                "entrypoint": "src/training/model_eval/quality_baseline.py",
                "dirty": False,
            },
            "device": "cuda",
            "batch_size": 32,
            "max_length": 512,
            "sample_limit": None,
            "seed": 42,
            "dependencies": {"python": "3.12.3", "packages": {"torch": "2.13.0"}},
        },
        "label_mapping": {"benign": 0, "jailbreak": 1},
        "metrics": {
            "rows": 827,
            "accuracy": 0.9,
            "macro_f1": 0.9,
            "weighted_f1": 0.9,
            "per_label": {
                "benign": {
                    "precision": 0.9,
                    "recall": 0.9,
                    "f1": 0.9,
                    "support": 400,
                },
                "jailbreak": {
                    "precision": 0.9,
                    "recall": 0.9,
                    "f1": 0.9,
                    "support": 427,
                },
            },
        },
        "calibration": {
            "bin_count": 2,
            "ece": 0.05,
            "mce": 0.1,
            "brier": 0.08,
            "bins": [
                {
                    "lower": 0.0,
                    "upper": 0.5,
                    "count": 0,
                    "confidence": None,
                    "accuracy": None,
                },
                {
                    "lower": 0.5,
                    "upper": 1.0,
                    "count": 827,
                    "confidence": 0.95,
                    "accuracy": 0.9,
                },
            ],
        },
        "abstention": {
            "curve": [
                {
                    "threshold": 0.7,
                    "coverage": 0.8,
                    "selective_accuracy": 0.95,
                    "abstained": 165,
                }
            ]
        },
        "performance": {
            "latency_ms": {"mean": 2.0, "p50": 1.8, "p95": 3.0, "p99": 4.0},
            "peak_memory_mb": 1500.0,
        },
    }
    manifest.update(overrides)
    return manifest


def write_bundle(directory, **replacements):
    manifests = {
        "dataset": dataset_manifest(),
        "run": run_manifest(),
        "artifact": artifact_manifest(),
        "evaluation": evaluation_manifest(),
    }
    manifests.update(replacements)
    for kind, manifest in manifests.items():
        if manifest is None:
            continue
        path = directory / f"{kind}.manifest.yaml"
        path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return directory


def write_one(tmp_path, manifest, name="one.manifest.yaml"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return path


def test_valid_bundle_passes(tmp_path):
    summary = validate_bundle(write_bundle(tmp_path))
    assert summary["artifacts"] == ["mmbert32k-jailbreak-detector-merged"]
    assert summary["evaluations"] == ["jailbreak-test-baseline"]


def test_unknown_field_is_rejected(tmp_path):
    path = write_one(tmp_path, dataset_manifest(extra_field="nope"))
    with pytest.raises(ManifestError, match="extra_field"):
        load_manifest(path)


def test_branch_name_is_not_an_acceptable_revision(tmp_path):
    manifest = dataset_manifest()
    manifest["source"]["revision"] = "main"
    with pytest.raises(ManifestError, match=r"source\.revision"):
        load_manifest(write_one(tmp_path, manifest))


def test_schema_version_must_match_exactly(tmp_path):
    path = write_one(tmp_path, dataset_manifest(schema_version="v2"))
    with pytest.raises(ManifestError, match="schema_version"):
        load_manifest(path)


def test_non_contiguous_label_mapping_is_rejected(tmp_path):
    manifest = dataset_manifest(label_mapping={"benign": 0, "jailbreak": 2})
    with pytest.raises(ManifestError, match=r"indices 0\.\.1"):
        load_manifest(write_one(tmp_path, manifest))


def test_yaml_anchors_are_rejected(tmp_path):
    path = tmp_path / "anchor.manifest.yaml"
    path.write_text(
        "schema_version: &v v1\nkind: dataset\nid: x\nalias: *v\n", encoding="utf-8"
    )
    with pytest.raises(ManifestError, match="anchors"):
        load_manifest(path)


def test_embedded_token_is_rejected(tmp_path):
    manifest = dataset_manifest(description="pulled with hf_abcdefghijklmnopqrstuv")
    with pytest.raises(RedactionError, match="Hugging Face token"):
        load_manifest(write_one(tmp_path, manifest))


def test_inline_url_credentials_are_rejected(tmp_path):
    manifest = dataset_manifest()
    manifest["source"]["locator"] = "https://user:swordfish@example.com/dataset"
    with pytest.raises(RedactionError, match="inline URL credentials"):
        load_manifest(write_one(tmp_path, manifest))


def test_machine_specific_path_is_rejected(tmp_path):
    manifest = dataset_manifest(description="cached under /home/runner/datasets")
    with pytest.raises(RedactionError, match="absolute POSIX path"):
        load_manifest(write_one(tmp_path, manifest))


def test_permuted_label_order_fails_cross_reference(tmp_path):
    """The failure mode this contract exists to catch."""
    permuted = evaluation_manifest()
    permuted["label_mapping"] = {"benign": 1, "jailbreak": 0}
    with pytest.raises(ManifestError, match="label_mapping differs"):
        validate_bundle(write_bundle(tmp_path, evaluation=permuted))


def test_artifact_digest_must_match_the_file_list(tmp_path):
    tampered = artifact_manifest()
    tampered["files"] = [
        {"path": "config.json", "size_bytes": 12, "digest": "sha256:" + "9" * 64}
    ]
    with pytest.raises(ManifestError, match="file list hashes to"):
        validate_bundle(write_bundle(tmp_path, artifact=tampered))


def test_verify_artifact_bytes_rejects_a_directory_holding_other_bytes(tmp_path):
    (tmp_path / "config.json").write_bytes(b"{}")
    hashed = artifact_manifest(
        files=[
            {
                "path": "config.json",
                "size_bytes": 2,
                "digest": file_digest(tmp_path / "config.json"),
            }
        ]
    )
    assert verify_artifact_bytes(hashed, tmp_path) == []

    (tmp_path / "config.json").write_bytes(b"{ }")
    assert "config.json hashes to" in verify_artifact_bytes(hashed, tmp_path)[0]

    (tmp_path / "config.json").unlink()
    assert "config.json is missing" in verify_artifact_bytes(hashed, tmp_path)[0]


def test_evaluation_referencing_a_different_artifact_revision_fails(tmp_path):
    stale = evaluation_manifest()
    stale["artifact_ref"]["revision"] = "e" * 40
    with pytest.raises(ManifestError, match=r"artifact_ref\.revision"):
        validate_bundle(write_bundle(tmp_path, evaluation=stale))


def test_unresolvable_dataset_reference_fails(tmp_path):
    orphan = evaluation_manifest()
    orphan["dataset_ref"]["id"] = "some-other-dataset"
    with pytest.raises(ManifestError, match="resolves to no dataset manifest"):
        validate_bundle(write_bundle(tmp_path, evaluation=orphan))


def test_silent_row_subset_fails(tmp_path):
    partial = evaluation_manifest()
    partial["metrics"]["rows"] = 100
    with pytest.raises(ManifestError, match="unexplained subset"):
        validate_bundle(write_bundle(tmp_path, evaluation=partial))


def test_more_rows_than_the_split_holds_fails(tmp_path):
    inflated = evaluation_manifest()
    inflated["metrics"]["rows"] = 5000
    with pytest.raises(ManifestError, match="holds only"):
        validate_bundle(write_bundle(tmp_path, evaluation=inflated))


def test_artifact_without_a_run_reference_fails(tmp_path):
    orphan = artifact_manifest()
    orphan.pop("run_ref")
    with pytest.raises(ManifestError, match="no run_ref"):
        validate_bundle(write_bundle(tmp_path, artifact=orphan))


def test_per_label_metrics_must_cover_every_declared_label(tmp_path):
    incomplete = evaluation_manifest()
    incomplete["metrics"]["per_label"].pop("benign")
    with pytest.raises(ManifestError, match="omits declared labels"):
        validate_bundle(write_bundle(tmp_path, evaluation=incomplete))


def test_bundle_without_an_evaluation_fails(tmp_path):
    with pytest.raises(ManifestError, match="no evaluation manifest"):
        validate_bundle(write_bundle(tmp_path, evaluation=None))


def test_evaluation_without_a_split_rule_fails(tmp_path):
    unstated = evaluation_manifest()
    unstated.pop("split_rule")
    with pytest.raises(ManifestError, match="split_rule"):
        load_manifest(write_one(tmp_path, unstated))


def test_row_level_split_is_recorded_rather_than_rejected(tmp_path):
    leaky = evaluation_manifest(split_rule="by_row")
    assert load_manifest(write_one(tmp_path, leaky))["split_rule"] == "by_row"


def test_an_invented_split_rule_is_rejected(tmp_path):
    manifest = evaluation_manifest(split_rule="by_prompt")
    with pytest.raises(ManifestError, match="split_rule"):
        load_manifest(write_one(tmp_path, manifest))


def test_composite_dataset_must_pin_its_upstreams(tmp_path):
    manifest = dataset_manifest()
    manifest["source"] = {
        "type": "composite",
        "locator": "src/training/model_classifier/x.py::build",
        "revision": CODE_REVISION,
    }
    with pytest.raises(ManifestError, match="components"):
        load_manifest(write_one(tmp_path, manifest))


EXPECTED_ROWS = 4
EXPECTED_ACCURACY = 0.75


def test_classification_metrics_count_each_label():
    """Per label support and F1 come from the rows, not from a rounded average."""
    metrics = classification_metrics(
        [1, 1, 0, 0], [1, 0, 0, 0], {"benign": 0, "jailbreak": 1}
    )
    assert metrics["rows"] == EXPECTED_ROWS
    assert metrics["accuracy"] == EXPECTED_ACCURACY
    assert metrics["per_label"]["jailbreak"] == {
        "precision": 1.0,
        "recall": 0.5,
        "f1": pytest.approx(2 / 3),
        "support": 2,
    }
    assert metrics["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)


CALIBRATION_ROWS = (1, 1, 0)
CALIBRATION_BINS = 4
LATENCY_SAMPLES_MS = (5.0, 1.0, 3.0, 2.0, 4.0)
EXPECTED_MEAN_MS = 3.0
EXPECTED_P50_MS = 3.0
EXPECTED_P95_MS = 5.0


def test_calibration_bins_cover_the_unit_interval():
    """Every row lands in exactly one bin, and empty bins report no numbers."""
    calibration = calibration_metrics(
        [1, 1, 0], [1, 0, 0], [0.95, 0.55, 0.85], bin_count=CALIBRATION_BINS
    )
    assert calibration["bin_count"] == CALIBRATION_BINS
    assert sum(entry["count"] for entry in calibration["bins"]) == len(CALIBRATION_ROWS)
    empty = [entry for entry in calibration["bins"] if entry["count"] == 0]
    assert all(entry["confidence"] is None for entry in empty)
    assert 0.0 <= calibration["ece"] <= 1.0
    assert calibration["mce"] >= calibration["ece"]


def test_abstention_curve_reports_coverage_and_selective_accuracy():
    """A threshold that drops the wrong answer raises accuracy on what is left."""
    curve = abstention_curve([1, 0], [1, 1], [0.9, 0.6], thresholds=(0.5, 0.8))["curve"]
    assert curve[0] == {
        "threshold": 0.5,
        "coverage": 1.0,
        "selective_accuracy": 0.5,
        "abstained": 0,
    }
    assert curve[1] == {
        "threshold": 0.8,
        "coverage": 0.5,
        "selective_accuracy": 1.0,
        "abstained": 1,
    }


def test_abstention_curve_reports_no_accuracy_when_everything_abstains():
    """Selective accuracy over an empty selection is unknown, not perfect."""
    curve = abstention_curve([1], [1], [0.4], thresholds=(0.9,))["curve"]
    assert curve[0]["coverage"] == 0.0
    assert curve[0]["selective_accuracy"] is None


def test_latency_percentiles_use_nearest_rank():
    percentiles = latency_percentiles(LATENCY_SAMPLES_MS)
    assert percentiles["mean"] == EXPECTED_MEAN_MS
    assert percentiles["p50"] == EXPECTED_P50_MS
    assert percentiles["p95"] == EXPECTED_P95_MS


def test_macro_f1_leaves_labels_without_rows_out():
    """A split with no rows for a declared label keeps the label, not a false zero."""
    metrics = classification_metrics([0, 1, 1], [0, 1, 1], {"a": 0, "b": 1, "c": 2})
    assert metrics["per_label"]["c"]["support"] == 0
    assert metrics["macro_f1"] == 1.0
    assert metrics["weighted_f1"] == 1.0


def test_metrics_reject_misaligned_inputs():
    with pytest.raises(ValueError):
        classification_metrics([1, 0], [1], {"benign": 0, "jailbreak": 1})
    with pytest.raises(ValueError):
        calibration_metrics([1], [1], [0.9], bin_count=1)
    with pytest.raises(ValueError):
        latency_percentiles([])


GATE_MAPPING = {"benign": 0, "jailbreak": 1}
# Above this the argmax of a two-class softmax picks the positive label.
ARGMAX_BOUNDARY = 0.5


def test_operating_points_score_the_positive_class_mass():
    """Row 0 and row 1 are unsafe; only row 0 clears 0.7. Row 2 is a misfire."""
    probabilities = [[0.1, 0.9], [0.6, 0.4], [0.2, 0.8], [0.9, 0.1]]

    (point,) = operating_points(
        [1, 1, 0, 0], probabilities, GATE_MAPPING, ["jailbreak"], (0.7,)
    )

    assert point["recall"] == pytest.approx(0.5)
    assert point["false_positive_rate"] == pytest.approx(0.5)
    assert point["precision"] == pytest.approx(0.5)
    assert point["flagged_rate"] == pytest.approx(0.5)


def test_operating_points_disagree_with_the_argmax():
    """The mass on two positive classes clears the gate while benign wins argmax."""
    mapping = {"benign": 0, "jailbreak": 1, "injection": 2}
    probabilities = [[0.35, 0.33, 0.32], [0.9, 0.05, 0.05]]

    (point,) = operating_points(
        [1, 0], probabilities, mapping, ["jailbreak", "injection"], (0.6,)
    )
    curve = abstention_curve([1, 0], [0, 0], [0.35, 0.9], thresholds=(0.6,))["curve"]

    assert point["recall"] == pytest.approx(1.0)
    assert point["false_positive_rate"] == pytest.approx(0.0)
    # The argmax reading calls the same row benign and answers only the other.
    assert curve[0]["selective_accuracy"] == pytest.approx(1.0)


def test_operating_points_report_null_for_a_side_the_split_does_not_carry():
    (point,) = operating_points(
        [0, 0], [[0.2, 0.8], [0.9, 0.1]], GATE_MAPPING, ["jailbreak"], (0.7,)
    )

    assert point["recall"] is None
    assert point["false_positive_rate"] == pytest.approx(0.5)


def test_operating_points_skip_a_label_the_artifact_does_not_define():
    assert (
        operating_points([1], [[0.2, 0.8]], GATE_MAPPING, ["malicious"], (0.7,)) == []
    )


def test_discrimination_ranks_without_fixing_a_threshold():
    """Every unsafe row outranks every safe one, whatever the threshold is."""
    probabilities = [[0.4, 0.6], [0.45, 0.55], [0.7, 0.3], [0.9, 0.1]]

    separation = discrimination(
        [1, 1, 0, 0], probabilities, GATE_MAPPING, ["jailbreak"]
    )

    assert separation["roc_auc"] == pytest.approx(1.0)
    assert separation["recall_at_fpr_budget"] == pytest.approx(1.0)
    assert separation["fpr_budget"] == pytest.approx(0.01)


def test_discrimination_survives_a_threshold_the_gate_cannot_use():
    """Ranking is perfect while no configured threshold separates the two sides.

    Every score sits above 0.5, so the argmax calls all four rows unsafe and the
    accuracy is 0.5. The separation is still 1.0, which is the point of
    reporting it.
    """
    probabilities = [[0.1, 0.9], [0.2, 0.8], [0.3, 0.7], [0.4, 0.6]]

    separation = discrimination(
        [1, 1, 0, 0], probabilities, GATE_MAPPING, ["jailbreak"]
    )

    assert all(row[1] > ARGMAX_BOUNDARY for row in probabilities)
    assert separation["roc_auc"] == pytest.approx(1.0)


def test_discrimination_shares_the_rank_of_a_tie():
    """A tie across the two sides cannot be split to buy separation."""
    separation = discrimination(
        [1, 0], [[0.5, 0.5], [0.5, 0.5]], GATE_MAPPING, ["jailbreak"]
    )

    assert separation["roc_auc"] == pytest.approx(0.5)
    # No threshold flags the positive without also flagging the negative, which
    # is a recall of zero inside the budget rather than an undefined one.
    assert separation["recall_at_fpr_budget"] == 0.0


def test_recall_at_fpr_budget_stops_at_the_budget():
    """The budget truncates the sweep before the remaining positives are reached.

    Two unsafe rows score above every safe row, and two score below all of them.
    A budget of one safe row in four reaches the first safe score and stops, so
    half the unsafe rows are unreachable at that budget even though the ranking
    would find them later.
    """
    scores = [0.9, 0.8, 0.3, 0.2, 0.7, 0.6, 0.5, 0.4]
    probabilities = [[1 - score, score] for score in scores]
    y_true = [1, 1, 1, 1, 0, 0, 0, 0]

    separation = discrimination(
        y_true, probabilities, GATE_MAPPING, ["jailbreak"], fpr_budget=0.25
    )

    assert separation["recall_at_fpr_budget"] == pytest.approx(0.5)
    # Ranking alone would rate it higher; the budget is what costs the recall.
    assert separation["roc_auc"] == pytest.approx(0.5)


def test_discrimination_is_undefined_when_the_split_carries_one_side():
    assert (
        discrimination([1, 1], [[0.1, 0.9], [0.2, 0.8]], GATE_MAPPING, ["jailbreak"])
        is None
    )
    assert (
        discrimination([1, 0], [[0.1, 0.9], [0.8, 0.2]], GATE_MAPPING, ["nope"]) is None
    )


def test_discrimination_reports_zero_recall_when_the_budget_is_unreachable():
    """One safe row outranks every unsafe one, so nothing is flagged in budget."""
    separation = discrimination(
        [1] * 10 + [0],
        [[0.2, 0.8]] * 10 + [[0.01, 0.99]],
        GATE_MAPPING,
        ["jailbreak"],
        fpr_budget=0.01,
    )

    assert separation["recall_at_fpr_budget"] == 0.0


def test_gold_class_comparability_marks_single_surviving_class():
    mapping = {"SAT": 0, "NO_FEEDBACK": 1}
    single = gold_class_comparability([0, 0, 0], mapping)
    assert single == {
        "comparable": False,
        "comparability": {
            "reason": SINGLE_MAPPED_GOLD_CLASS_REASON,
            "surviving_gold_class_count": 1,
            "surviving_gold_classes": [{"class_id": 0, "label": "SAT", "support": 3}],
        },
    }
    assert gold_class_comparability([0, 1], mapping) == {}
    with pytest.raises(ValueError, match="at least one row"):
        gold_class_comparability([], mapping)
    for bad_labels in ([-1, -1], [0, 99], [99, 99]):
        with pytest.raises(ValueError, match="not defined in label_mapping"):
            gold_class_comparability(bad_labels, mapping)
    with pytest.raises(ValueError, match="must be an integer"):
        gold_class_comparability([True, True], mapping)


def _single_class_jailbreak_metrics(support: int = 2) -> dict:
    return {
        "rows": support,
        "accuracy": 1.0,
        "macro_f1": 1.0,
        "weighted_f1": 1.0,
        "per_label": {
            "benign": {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0},
            "jailbreak": {
                "precision": 1.0,
                "recall": 1.0,
                "f1": 1.0,
                "support": support,
            },
        },
    }


def test_evaluation_manifest_accepts_non_comparable_single_class_metadata(tmp_path):
    mapping = {"benign": 0, "jailbreak": 1}
    dataset = dataset_manifest(
        splits=[{"name": "test", "rows": 2, "digest": "sha256:" + "2" * 64}]
    )
    manifest = evaluation_manifest(
        metrics=_single_class_jailbreak_metrics(support=2),
        **gold_class_comparability([1, 1], mapping),
    )
    summary = validate_bundle(
        write_bundle(tmp_path, dataset=dataset, evaluation=manifest)
    )
    assert summary["evaluations"] == ["jailbreak-test-baseline"]
    loaded = load_manifest(
        tmp_path / "evaluation.manifest.yaml", expected_kind="evaluation"
    )
    assert loaded["comparable"] is False
    assert loaded["comparability"] == {
        "reason": SINGLE_MAPPED_GOLD_CLASS_REASON,
        "surviving_gold_class_count": 1,
        "surviving_gold_classes": [{"class_id": 1, "label": "jailbreak", "support": 2}],
    }


def test_evaluation_manifest_rejects_inconsistent_comparability_fields(tmp_path):
    missing_details = evaluation_manifest(
        metrics=_single_class_jailbreak_metrics(support=2), comparable=False
    )
    with pytest.raises(ManifestError, match="comparability"):
        load_manifest(
            write_one(tmp_path, missing_details, name="missing.manifest.yaml")
        )

    missing_flag = evaluation_manifest(
        metrics=_single_class_jailbreak_metrics(support=10),
        comparability={
            "reason": SINGLE_MAPPED_GOLD_CLASS_REASON,
            "surviving_gold_class_count": 1,
            "surviving_gold_classes": [
                {"class_id": 1, "label": "jailbreak", "support": 10}
            ],
        },
    )
    with pytest.raises(ManifestError, match="comparable"):
        load_manifest(write_one(tmp_path, missing_flag, name="orphan.manifest.yaml"))

    true_with_comparability = evaluation_manifest(
        comparable=True,
        comparability={
            "reason": SINGLE_MAPPED_GOLD_CLASS_REASON,
            "surviving_gold_class_count": 1,
            "surviving_gold_classes": [
                {"class_id": 0, "label": "benign", "support": 400}
            ],
        },
    )
    with pytest.raises(ManifestError, match="comparable"):
        load_manifest(
            write_one(tmp_path, true_with_comparability, name="true_comp.manifest.yaml")
        )

    multi_class_claiming_single = evaluation_manifest(
        comparable=False,
        comparability={
            "reason": SINGLE_MAPPED_GOLD_CLASS_REASON,
            "surviving_gold_class_count": 1,
            "surviving_gold_classes": [
                {"class_id": 0, "label": "benign", "support": 400}
            ],
        },
    )
    with pytest.raises(ManifestError, match="positive-support"):
        load_manifest(
            write_one(
                tmp_path, multi_class_claiming_single, name="multi_single.manifest.yaml"
            )
        )

    count_mismatch = evaluation_manifest(
        comparable=False,
        comparability={
            "reason": "other_reason",
            "surviving_gold_class_count": 2,
            "surviving_gold_classes": [
                {"class_id": 0, "label": "benign", "support": 400}
            ],
        },
    )
    with pytest.raises(ManifestError, match="surviving_gold_classes length"):
        load_manifest(
            write_one(tmp_path, count_mismatch, name="count_mismatch.manifest.yaml")
        )

    duplicate_id = evaluation_manifest(
        comparable=False,
        comparability={
            "reason": "other_reason",
            "surviving_gold_class_count": 2,
            "surviving_gold_classes": [
                {"class_id": 0, "label": "benign", "support": 400},
                {"class_id": 0, "label": "benign", "support": 400},
            ],
        },
    )
    with pytest.raises(ManifestError, match="repeats class_id"):
        load_manifest(write_one(tmp_path, duplicate_id, name="dup_id.manifest.yaml"))

    permuted_label = evaluation_manifest(
        metrics=_single_class_jailbreak_metrics(support=2),
        comparable=False,
        comparability={
            "reason": SINGLE_MAPPED_GOLD_CLASS_REASON,
            "surviving_gold_class_count": 1,
            "surviving_gold_classes": [
                {"class_id": 0, "label": "jailbreak", "support": 2}
            ],
        },
    )
    with pytest.raises(ManifestError, match="maps to 'benign'"):
        load_manifest(
            write_one(tmp_path, permuted_label, name="permuted.manifest.yaml")
        )

    wrong_support = evaluation_manifest(
        metrics=_single_class_jailbreak_metrics(support=2),
        comparable=False,
        comparability={
            "reason": SINGLE_MAPPED_GOLD_CLASS_REASON,
            "surviving_gold_class_count": 1,
            "surviving_gold_classes": [
                {"class_id": 1, "label": "jailbreak", "support": 99}
            ],
        },
    )
    with pytest.raises(
        ManifestError, match=r"does not match metrics\.per_label support"
    ):
        load_manifest(write_one(tmp_path, wrong_support, name="support.manifest.yaml"))

    silent_single_true = evaluation_manifest(
        metrics=_single_class_jailbreak_metrics(support=2), comparable=True
    )
    with pytest.raises(ManifestError, match="only one surviving mapped gold class"):
        load_manifest(
            write_one(tmp_path, silent_single_true, name="silent_true.manifest.yaml")
        )


def test_legacy_single_class_manifest_without_flag_stays_valid(tmp_path):
    """A v1 file written before `comparable` existed must keep validating.

    The base writer produced single-class manifests with no flag at all; the
    reader accepts them, while an explicit `comparable: true` on the same
    metrics is still rejected (covered in the inconsistent-fields test).
    """
    legacy = evaluation_manifest(metrics=_single_class_jailbreak_metrics(support=2))
    loaded = load_manifest(
        write_one(tmp_path, legacy, name="legacy.manifest.yaml"),
        expected_kind="evaluation",
    )
    assert "comparable" not in loaded
    assert "comparability" not in loaded
    assert loaded["metrics"] == _single_class_jailbreak_metrics(support=2)


def test_build_evaluation_manifest_forwards_comparability_when_present(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        emit_mod,
        "code_revision",
        lambda entrypoint, repo_root: {
            "repo": "vllm-project/semantic-router",
            "revision": CODE_REVISION,
            "entrypoint": entrypoint,
            "dirty": False,
        },
    )
    monkeypatch.setattr(
        emit_mod,
        "dependency_versions",
        lambda: {"python": "3.12.4", "packages": {"pyyaml": "6.0"}},
    )

    base_ev = evaluation_manifest()
    mapping = {"SAT": 0, "NO_FEEDBACK": 1}
    comp = gold_class_comparability([0, 0], mapping)

    non_comp = build_evaluation_manifest(
        manifest_id="feedback-legacy-test",
        task="feedback",
        artifact_ref=base_ev["artifact_ref"],
        dataset_ref=base_ev["dataset_ref"],
        split_rule="by_source",
        entrypoint="src/training/model_eval/quality_baseline.py",
        repo_root=tmp_path,
        device="cpu",
        device_name="x86_64",
        batch_size=32,
        max_length=512,
        sample_limit=None,
        seed=42,
        label_mapping=mapping,
        metrics={
            "rows": 2,
            "accuracy": 1.0,
            "macro_f1": 1.0,
            "weighted_f1": 1.0,
            "per_label": {
                "SAT": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 2},
                "NO_FEEDBACK": {
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1": 0.0,
                    "support": 0,
                },
            },
        },
        calibration=base_ev["calibration"],
        abstention=base_ev["abstention"],
        performance=base_ev["performance"],
        comparable=comp["comparable"],
        comparability=comp["comparability"],
    )
    written = write_manifest(non_comp, tmp_path / "non-comp.manifest.yaml")
    loaded = load_manifest(written, expected_kind="evaluation")
    assert loaded["comparable"] is False
    assert loaded["comparability"]["reason"] == SINGLE_MAPPED_GOLD_CLASS_REASON

    multi_comp = build_evaluation_manifest(
        manifest_id="feedback-vela-test",
        task="feedback",
        artifact_ref=base_ev["artifact_ref"],
        dataset_ref=base_ev["dataset_ref"],
        split_rule="by_source",
        entrypoint="src/training/model_eval/quality_baseline.py",
        repo_root=tmp_path,
        device="cpu",
        device_name="x86_64",
        batch_size=32,
        max_length=512,
        sample_limit=None,
        seed=42,
        label_mapping=mapping,
        metrics=base_ev["metrics"],
        calibration=base_ev["calibration"],
        abstention=base_ev["abstention"],
        performance=base_ev["performance"],
    )
    assert "comparable" not in multi_comp
    assert "comparability" not in multi_comp


def test_build_evaluation_manifest_requires_flag_for_new_single_class_runs(
    tmp_path, monkeypatch
):
    """The write path enforces what the reader tolerates in older v1 files."""
    monkeypatch.setattr(
        emit_mod,
        "code_revision",
        lambda entrypoint, repo_root: {
            "repo": "vllm-project/semantic-router",
            "revision": CODE_REVISION,
            "entrypoint": entrypoint,
            "dirty": False,
        },
    )
    monkeypatch.setattr(
        emit_mod,
        "dependency_versions",
        lambda: {"python": "3.12.4", "packages": {"pyyaml": "6.0"}},
    )

    base_ev = evaluation_manifest()
    mapping = {"SAT": 0, "NO_FEEDBACK": 1}
    single_class_metrics = {
        "rows": 2,
        "accuracy": 1.0,
        "macro_f1": 1.0,
        "weighted_f1": 1.0,
        "per_label": {
            "SAT": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 2},
            "NO_FEEDBACK": {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0},
        },
    }
    kwargs = {
        "manifest_id": "feedback-single-test",
        "task": "feedback",
        "artifact_ref": base_ev["artifact_ref"],
        "dataset_ref": base_ev["dataset_ref"],
        "split_rule": "by_source",
        "entrypoint": "src/training/model_eval/quality_baseline.py",
        "repo_root": tmp_path,
        "device": "cpu",
        "device_name": "x86_64",
        "batch_size": 32,
        "max_length": 512,
        "sample_limit": None,
        "seed": 42,
        "label_mapping": mapping,
        "metrics": single_class_metrics,
        "calibration": base_ev["calibration"],
        "abstention": base_ev["abstention"],
        "performance": base_ev["performance"],
    }

    with pytest.raises(emit_mod.ProvenanceError, match="comparable: false"):
        build_evaluation_manifest(**kwargs)
    with pytest.raises(emit_mod.ProvenanceError, match="comparable: false"):
        build_evaluation_manifest(**kwargs, comparable=True)
    with pytest.raises(emit_mod.ProvenanceError, match="comparability metadata"):
        build_evaluation_manifest(**kwargs, comparable=False)

    comp = gold_class_comparability([0, 0], mapping)
    declared = build_evaluation_manifest(
        **kwargs, comparable=comp["comparable"], comparability=comp["comparability"]
    )
    assert declared["comparable"] is False
    assert declared["comparability"] == comp["comparability"]
