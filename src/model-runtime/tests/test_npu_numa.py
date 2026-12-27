"""Check the one-node launcher without a driver or model weights."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import npu_numa


def cpu(root: Path, number: int, node: int, siblings: str) -> None:
    path = root / f"cpu{number}"
    (path / f"node{node}").mkdir(parents=True)
    (path / "topology").mkdir()
    (path / "topology/thread_siblings_list").write_text(siblings + "\n")


@pytest.fixture
def topology(tmp_path):
    cpu(tmp_path, 0, 0, "0,4")
    cpu(tmp_path, 4, 0, "0,4")
    cpu(tmp_path, 1, 3, "1,5")
    cpu(tmp_path, 5, 3, "1,5")
    cpu(tmp_path, 8, 3, "8-9")
    return tmp_path


def test_one_cpu_per_allowed_core(topology):
    allowed = {0, 4, 5, 8}
    assert npu_numa.select_cpus(topology, allowed, 2, None) == (3, [5, 8])
    assert npu_numa.select_cpus(topology, allowed, 1, 3) == (3, [5])
    assert npu_numa.select_cpus(topology, allowed, 1, None) == (0, [0])


@pytest.mark.parametrize("cores,node", [(0, None), (1, -2), (1, 42), (2, 0), (3, None)])
def test_invalid_or_insufficient_single_node_fails(topology, cores, node):
    with pytest.raises(ValueError):
        npu_numa.select_cpus(topology, {0, 1, 4, 5, 8}, cores, node)


def test_unknown_topology_fails_closed(topology):
    with pytest.raises(ValueError, match="NUMA node"):
        npu_numa.select_cpus(topology, {12}, 1, None)
    (topology / "cpu5/topology/thread_siblings_list").write_text("")
    with pytest.raises(ValueError, match="SMT topology"):
        npu_numa.select_cpus(topology, {5}, 1, None)


def test_dry_run_does_not_apply_or_exec(topology, monkeypatch, capsys):
    monkeypatch.setattr(npu_numa, "CPU_ROOT", topology)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {5, 8}, raising=False)
    monkeypatch.setattr(
        os, "sched_setaffinity", lambda *_: pytest.fail(), raising=False
    )
    monkeypatch.setattr(os, "execvp", lambda *_: pytest.fail())
    npu_numa.main(["--cores", "2", "--dry-run", "--", "worker"])
    assert json.loads(capsys.readouterr().out) == {"node": 3, "cpus": [5, 8]}


def test_lost_cpu_prevents_launch(topology, monkeypatch, capsys):
    masks = iter([{5, 8}, {5, 8}, {8}])
    monkeypatch.setattr(npu_numa, "CPU_ROOT", topology)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: next(masks), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda *_: None, raising=False)
    monkeypatch.setattr(os, "execvp", lambda *_: pytest.fail())
    with pytest.raises(SystemExit) as error:
        npu_numa.main(["--cores", "2", "--", "worker"])
    assert error.value.code == 2
    assert "could not grant" in capsys.readouterr().err


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="requires Linux")
def test_exec_preserves_arguments_and_only_binds_the_worker(tmp_path):
    # Real exec in a subprocess with a fixture topology. The parent never binds.
    allowed = os.sched_getaffinity(0)
    for core in allowed:
        cpu(tmp_path, core, 3, str(core))
    selected = min(allowed)
    launcher = (
        "import npu_numa, pathlib, sys; "
        "npu_numa.CPU_ROOT = pathlib.Path(sys.argv[1]); "
        "npu_numa.main(sys.argv[2:])"
    )
    worker = (
        "import json, os, sys; "
        "print(json.dumps([sorted(os.sched_getaffinity(0)), sys.argv[1:]]))"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            launcher,
            str(tmp_path),
            "--cores",
            "1",
            "--",
            sys.executable,
            "-c",
            worker,
            "--node",
            "two words",
        ],
        cwd=Path(npu_numa.__file__).parent,
        text=True,
        capture_output=True,
        check=True,
        timeout=15,
    )
    assert json.loads(result.stderr) == {"node": 3, "cpus": [selected]}
    assert json.loads(result.stdout) == [[selected], ["--node", "two words"]]
    assert os.sched_getaffinity(0) == allowed
