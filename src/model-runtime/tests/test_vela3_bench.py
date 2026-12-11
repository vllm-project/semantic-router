"""The Vela 3 bench tool's workload: every family's runtime answers it (``tools/vela3_bench.py``)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from vllm_srun.testing import vela3, vela3_d3, vela3_pico

TOOL = Path(__file__).resolve().parents[1] / "tools" / "vela3_bench.py"


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("vela3_bench", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def package(kind: str, root: Path) -> tuple[Path, Path | None]:
    if kind == "vela3":
        return (
            vela3.write_encoder_package(root, seed=3, window=2048, max_len=8192),
            None,
        )
    if kind == "vela3_pico":
        return (
            vela3_pico.write_pico_package(root, seed=3, window=2048, max_len=8192),
            None,
        )
    written = vela3_d3.write_fixture(root, "text", 3)
    return written, written.parent / f"{written.name}-base"


@pytest.mark.parametrize("kind", ["vela3", "vela3_pico", "vela3_d3"])
def test_each_family_answers_the_workload(bench, tmp_path, monkeypatch, kind) -> None:
    root, base = package(kind, tmp_path / kind)
    schemas = json.loads((root / "vela3_config.json").read_text())["span"]["schemas"]
    asked = bench.questions(schemas)
    assert "safety" not in asked and asked["jailbreak"]["type"] == "choice"
    assert asked["pii"]["type"] == "span"
    monkeypatch.setattr(sys.modules["vela2_bench"], "ROUTER_QUESTIONS", asked)
    family = bench.family_of(root, base)
    assert family.name == kind
    call, _ = bench.runtime_side(
        bench.load_runtime(family, root, "cpu"), "alone", lambda work: work()
    )

    response = call("Please explain the quarterly revenue forecast. " * 20)

    assert bench.errors(response) == []
    assert set(asked) <= set(response["answers"]) | set(response["spans"])
