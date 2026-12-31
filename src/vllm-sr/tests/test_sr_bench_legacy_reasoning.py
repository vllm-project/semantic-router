from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from cli.sr_bench.adapters import get_adapter
from cli.sr_bench.canonical import digest
from cli.sr_bench.contracts import BENCHMARK_WEIGHTS, BENCHMARKS, catalog
from cli.sr_bench.external import HARNESSES
from cli.sr_bench.legacy_reasoning import case_identity
from cli.sr_bench.legacy_reasoning_export import export_manifest
from cli.sr_bench.setup import PACKAGES, setup

CONFIGURATIONS: tuple[str, ...] = (
    "arc",
    "arc-easy",
    "arc-challenge",
    "gpqa-main",
    "gpqa-extended",
    "gpqa-diamond",
    "gsm8k",
    "aqua-rat",
    "drop",
    "strategyqa",
    "sciq",
    "openbookqa",
    "truthfulqa",
    "commonsenseqa",
    "hellaswag",
    "mmlu",
)


def test_native_occurrences_keep_existing_case_identity() -> None:
    arguments: dict[str, Any] = {
        "benchmark": "legacy-hellaswag",
        "source_sha256": "a" * 64,
        "selection": {"dataset": "hellaswag", "seed": 42},
        "native_id": "hellaswag_4",
    }
    original = "legacy-hellaswag/" + digest(
        [arguments["source_sha256"], arguments["selection"], arguments["native_id"]]
    )
    assert case_identity(**arguments) == original
    assert case_identity(**arguments, native_occurrence=0) == original
    assert (
        len({case_identity(**arguments, native_occurrence=index) for index in range(3)})
        == 3
    )


def test_legacy_catalog_registers_distinct_opt_in_diagnostics() -> None:
    published = {row[0] for row in BENCHMARKS}
    entries = {row["id"]: row for row in catalog()["benchmarks"]}
    for configuration in CONFIGURATIONS:
        identity = "legacy-" + configuration
        adapter = get_adapter(identity)
        assert adapter.requires_answer
        assert adapter.version == "bench-reasoning-plain-v1"
        assert "legacy plain diagnostic" in entries[identity]["title"]
        assert identity not in published
        assert identity not in BENCHMARK_WEIGHTS
    assert "legacy-math" not in entries
    assert "legacy-openmathreasoning" not in entries


def test_catalog_does_not_import_native_library() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from cli.sr_bench.contracts import catalog; catalog(); "
            "assert 'reasoning' not in sys.modules; "
            "assert 'datasets' not in sys.modules; "
            "assert 'pandas' not in sys.modules; "
            "assert 'openai' not in sys.modules",
        ],
        env=dict(os.environ),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_default_setup_does_not_include_legacy_environment(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("SR_BENCH_HOME", str(tmp_path))
    names = {row["benchmark"] for row in setup(install=False)["benchmarks"]}
    assert not any(name.startswith("legacy-") for name in names)


def test_harness_preflight_names_have_trusted_package_specs() -> None:
    assert HARNESSES.keys() <= PACKAGES.keys()


def test_native_checks_require_explicit_collection(pytestconfig: pytest.Config) -> None:
    suite = Path(__file__).with_name("sr_bench_legacy_reasoning_native_checks.py")
    assert suite.is_file()
    assert not any(
        suite.match(pattern) for pattern in pytestconfig.getini("python_files")
    )


def test_standard_profile_cannot_claim_a_native_holdout(tmp_path) -> None:
    with pytest.raises(ValueError, match="do not establish a holdout"):
        export_manifest(
            manifest={"profile": "standard"},
            dataset="arc",
            source_bundle=tmp_path / "unavailable.json",
        )
    with pytest.raises(ValueError, match="do not establish a holdout"):
        get_adapter("legacy-arc").preflight(
            {"metadata": {"split": "holdout"}}, {"profile": "standard"}, {}
        )


@pytest.mark.parametrize("seed", [True, -1, 2**32])
def test_invalid_native_selection_seed_fails_before_preparation(seed, tmp_path) -> None:
    with pytest.raises(ValueError, match="unsigned 32-bit integer"):
        export_manifest(
            manifest={},
            dataset="arc",
            source_bundle=tmp_path / "unavailable.json",
            seed=seed,
        )
