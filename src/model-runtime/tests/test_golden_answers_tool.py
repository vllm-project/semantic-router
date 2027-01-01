"""Recording hardware goldens must retain a same-revision generic drift gate."""

import argparse
import copy
import importlib.util
import json
import logging
import sys
from pathlib import Path

import pytest
from vllm_srun.accel.cpu import CPUAccelerator
from vllm_srun.config import ModelConfig, ServeConfig
from vllm_srun.engines.native.engine import NativeEngine
from vllm_srun.errors import VerificationError
from vllm_srun.families.decision3.family import Decision3Family
from vllm_srun.plugins.decisions import compare_answers
from vllm_srun.runtime import Runtime
from vllm_srun.supervision.readiness import CPU_TOLERANCE, golden_check, qualified

spec = importlib.util.spec_from_file_location(
    "golden_answers_tool", Path(__file__).parents[1] / "tools/golden_answers.py"
)
recorder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recorder)


def values(noul):
    return {"q": {"type": "noul", "noul": noul}}


def entry(
    device,
    key,
    noul,
    revision="revision-1",
    repo="fixture/model",
    torch=None,
    generic=None,
    dtype=None,
):
    """A recording on ``device``: ``noul`` for the hardware ``key``, ``generic`` (default ``noul``) for its class."""
    produced = {
        "repo": repo,
        "revision": revision,
        "device": device,
        "golden_answers": {
            qualified(device.split(":")[0], dtype or "auto"): values(
                noul if generic is None else generic
            ),
            key: values(noul),
        },
    }
    if torch is not None:
        produced["torch"] = torch
    if dtype is not None:
        produced["dtype"] = dtype
    return produced


def recording_args(dtype="auto"):
    return argparse.Namespace(
        device="cpu",
        dtype=dtype,
        cache_dir=None,
        base_path=None,
        offline=True,
        autotune_cache=None,
    )


def shifted(answers):
    """``answers`` with every compared value moved past the CPU tolerance."""
    moved = copy.deepcopy(answers)
    for answer in moved.values():
        if answer["type"] == "noul":
            answer["noul"] += 2 * CPU_TOLERANCE
        else:
            answer["probabilities"] = {
                option: value + 2 * CPU_TOLERANCE
                for option, value in answer["probabilities"].items()
            }
    return moved


@pytest.mark.parametrize("key", [None, "cpu:fixture"])
def test_real_recording_seeds_the_generic_baseline(
    qwen3_package, tmp_path, monkeypatch, key
):
    """The recording host's hardware entry answers as the baseline it seeds, so only the baseline is kept."""
    monkeypatch.setattr(CPUAccelerator, "golden_reference", lambda self, device: key)
    produced = recorder.answers(recording_args(), str(qwen3_package), None)
    assert set(produced["golden_answers"]) == ({"cpu", key} if key else {"cpu"})
    path = tmp_path / "goldens.json"
    recorder.record(path, [produced])
    recorded = next(iter(json.loads(path.read_text()).values()))["answers"]
    assert recorded == {"cpu": produced["golden_answers"]["cpu"]}


@pytest.mark.parametrize(
    "device,key",
    [("cpu", "cpu:avx512"), ("cuda:0", "cuda:sm_89"), ("rocm:0", "rocm:gfx942")],
)
def test_later_hardware_recording_preserves_generic_and_updates_qualified(
    tmp_path, device, key
):
    path = tmp_path / "goldens.json"
    generic = device.split(":")[0]
    # A GPU keys its own architecture alone unless asked for the class baseline.
    baseline = generic != "cpu"
    recorder.record(path, [entry(device, key, 0.5)], baseline)
    recorder.record(
        path,
        [entry(device, key, 0.6), entry(device, "other-hardware", 0.7)],
        baseline,
    )
    expected = json.loads(path.read_text())["fixture/model"]["answers"]
    assert expected[generic] == values(0.5)
    assert expected[key] == values(0.6)
    assert expected["other-hardware"] == values(0.7)
    # An unrecorded host must still compare with the generic baseline and detect drift.
    result = golden_check(
        lambda surface, body: values(0.6),
        lambda surface, actual, reference, tolerance: compare_answers(
            actual, reference, tolerance
        ),
        [{"surface": "decisions", "body": {}, "expected": expected}],
        generic,
        "unrecorded-hardware",
    )
    assert result.status == "failed"
    assert result.reference == generic


def test_a_cpu_class_bf16_reference_is_kept_at_the_generic_values(tmp_path):
    """It is what lets ``--dtype auto`` hold BF16 on that class; an FP32 one adds nothing."""
    path = tmp_path / "goldens.json"
    amd = "cpu:x86_64:avx512:bf16_native:amd"
    recorder.record(path, [entry("cpu", f"{amd}@bfloat16", 0.6, dtype="bfloat16")])
    recorder.record(path, [entry("cpu", amd, 0.5)])
    answers = json.loads(path.read_text())["fixture/model"]["answers"]
    assert answers == {
        "cpu@bfloat16": values(0.6),
        f"{amd}@bfloat16": values(0.6),
        "cpu": values(0.5),
    }


def test_new_revision_replaces_old_references_and_keeps_other_models(tmp_path):
    path = tmp_path / "goldens.json"
    recorder.record(
        path,
        [
            entry("cpu", "old-hardware", 0.5, generic=0.4),
            entry("cpu", "other-model", 0.4, repo="fixture/other"),
        ],
    )
    other = json.loads(path.read_text())["fixture/other"]
    recorder.record(
        path, [entry("cpu", "new-hardware", 0.7, revision="revision-2", generic=0.6)]
    )
    table = json.loads(path.read_text())
    assert table["fixture/model"] == {
        "revision": "revision-2",
        "answers": {"cpu": values(0.6), "new-hardware": values(0.7)},
    }
    assert table["fixture/other"] == other


def test_generic_only_record_keeps_existing_baseline(tmp_path):
    path = tmp_path / "goldens.json"
    recorder.record(path, [entry("cpu", "cpu", 0.5)])
    recorder.record(path, [entry("cpu", "cpu", 0.6)])
    assert json.loads(path.read_text())["fixture/model"]["answers"] == {
        "cpu": values(0.5)
    }


def test_a_new_pytorch_starts_a_new_generic_baseline(tmp_path):
    path = tmp_path / "goldens.json"
    recorder.record(path, [entry("cpu", "cpu:avx512", 0.5, torch="2.10.0+cpu")])
    recorder.record(path, [entry("cpu", "cpu:avx512", 0.6, torch="2.14.1+cpu")])
    recorder.record(path, [entry("cpu", "cpu:avx2", 0.7, torch="2.14.1+cpu")])
    recorded = json.loads(path.read_text())["fixture/model"]
    assert recorded["answers"] == {"cpu": values(0.6), "cpu:avx2": values(0.7)}
    assert recorded["torch"] == dict.fromkeys(recorded["answers"], "2.14.1+cpu")


def test_a_hardware_entry_is_kept_only_while_it_differs_from_its_baseline(tmp_path):
    path = tmp_path / "goldens.json"
    recorder.record(path, [entry("cpu", "cpu:avx2", 0.5, torch="2.14.1+cpu")])
    assert json.loads(path.read_text())["fixture/model"]["answers"] == {
        "cpu": values(0.5)
    }
    recorder.record(path, [entry("cpu", "cpu:avx2", 0.6, torch="2.14.1+cpu")])
    recorded = json.loads(path.read_text())["fixture/model"]
    assert recorded["answers"] == {"cpu": values(0.5), "cpu:avx2": values(0.6)}
    # The class answers as its baseline again: its old entry would fail it.
    recorder.record(path, [entry("cpu", "cpu:avx2", 0.5, torch="2.14.1+cpu")])
    recorded = json.loads(path.read_text())["fixture/model"]
    assert recorded == {
        "revision": "revision-1",
        "answers": {"cpu": values(0.5)},
        "torch": {"cpu": "2.14.1+cpu"},
    }


def test_a_recording_at_another_dtype_keys_its_own_baseline(tmp_path):
    path = tmp_path / "goldens.json"
    recorder.record(path, [entry("cpu", "cpu:avx512", 0.5, torch="2.14.1+cpu")])
    bf16 = "cpu:avx512@bfloat16"
    recorder.record(
        path,
        [entry("cpu", bf16, 0.7, torch="2.14.1+cpu", generic=0.6, dtype="bfloat16")],
    )
    recorder.record(
        path,
        [entry("cpu", bf16, 0.8, torch="2.14.1+cpu", generic=0.9, dtype="bfloat16")],
    )
    recorded = json.loads(path.read_text())["fixture/model"]
    assert recorded["answers"] == {
        "cpu": values(0.5),
        "cpu@bfloat16": values(0.6),
        bf16: values(0.8),
    }
    assert recorded["torch"] == dict.fromkeys(recorded["answers"], "2.14.1+cpu")


def test_a_baseline_without_its_pytorch_is_replaced(tmp_path):
    path = tmp_path / "goldens.json"
    recorder.record(path, [entry("cpu", "cpu", 0.5)])
    recorder.record(path, [entry("cpu", "cpu", 0.6, torch="2.14.1+cpu")])
    assert json.loads(path.read_text())["fixture/model"] == {
        "revision": "revision-1",
        "answers": {"cpu": values(0.6)},
        "torch": {"cpu": "2.14.1+cpu"},
    }


def test_recording_replaces_references_the_model_no_longer_matches(
    d3_package, monkeypatch
):
    """A new PyTorch moved D3's BF16 CPU answers off their references: serving fails, recording records the new ones."""
    current = recorder.answers(recording_args(), str(d3_package), None)
    answered = current["golden_answers"]["cpu"]
    stale = shifted(answered)
    golden = Decision3Family.golden
    monkeypatch.setattr(
        Decision3Family,
        "golden",
        lambda self, package: [
            {**request, "expected": {"cpu": stale}} for request in golden(self, package)
        ],
    )
    runtime = Runtime(
        ServeConfig(models=(ModelConfig(model=str(d3_package), device="cpu"),))
    )
    try:
        with pytest.raises(VerificationError, match="differ from the reference"):
            runtime.load()
    finally:
        runtime.stop()
    produced = recorder.answers(recording_args(), str(d3_package), None)
    assert produced["golden_answers"]["cpu"] == answered
    assert produced["readiness"]["status"] == "unverified"
    assert produced["previous"]["cpu"]["checked"] > 0
    assert produced["previous"]["cpu"]["matched"] == 0


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("dtype", ["auto", "bfloat16"])
def test_d3_is_checked_against_the_references_recorded_at_its_dtype(
    d3_package, monkeypatch, dtype, native
):
    """At ``auto`` a CPU checks D3's one FP32 reference, or its class's BF16 one where it computes BF16 natively; ``--dtype bfloat16`` its class's BF16 one."""
    key = "cpu:fixture"
    monkeypatch.setattr(CPUAccelerator, "golden_reference", lambda self, device: key)
    monkeypatch.setattr("vllm_srun.accel.cpu.native_bf16", lambda: False)
    fp32 = recorder.answers(recording_args(), str(d3_package), None)
    bf16 = recorder.answers(recording_args("bfloat16"), str(d3_package), None)
    monkeypatch.setattr("vllm_srun.accel.cpu.native_bf16", lambda: native)
    assert set(fp32["golden_answers"]) == {"cpu", key}
    assert set(bf16["golden_answers"]) == {"cpu@bfloat16", f"{key}@bfloat16"}
    assert fp32["golden_answers"]["cpu"] != bf16["golden_answers"]["cpu@bfloat16"]
    expected = {
        "cpu": fp32["golden_answers"]["cpu"],
        "cpu@bfloat16": shifted(bf16["golden_answers"]["cpu@bfloat16"]),
        f"{key}@bfloat16": bf16["golden_answers"][f"{key}@bfloat16"],
    }
    golden = Decision3Family.golden
    monkeypatch.setattr(
        Decision3Family,
        "golden",
        lambda self, package: [
            {**request, "expected": expected} for request in golden(self, package)
        ],
    )
    runtime = Runtime(
        ServeConfig(
            models=(ModelConfig(model=str(d3_package), device="cpu", dtype=dtype),)
        )
    )
    try:
        runtime.load()
        result = runtime.lookup(None).health.golden
        assert result.status == "matched" and result.checked == result.matched > 0
        assert result.reference == (
            "cpu" if dtype == "auto" and not native else f"{key}@bfloat16"
        )
        held = runtime.lookup(None).card([])["dtype"]
        if dtype == "bfloat16":
            assert held == "bfloat16"
        elif native:
            assert held.startswith("bf16/")
        else:
            assert held == "fp32"
    finally:
        runtime.stop()


@pytest.mark.parametrize(
    "native,dtype,reference,attempts",
    [
        (False, "auto", "missing", [("float32", "no-native-bf16")]),
        (True, "auto", "missing", [("float32", "no-bf16-reference")]),
        (True, "auto", "matched", [("bfloat16", "bf16-reference")]),
        (True, "float32", "matched", [("float32", "explicit")]),
        (
            True,
            "auto",
            "mismatch",
            [("bfloat16", "bf16-reference"), ("float32", "golden-fallback")],
        ),
    ],
)
def test_d3_cpu_diagnostics_precede_each_weight_read(
    d3_package, monkeypatch, caplog, native, dtype, reference, attempts
):
    key = "cpu:fixture"
    monkeypatch.setattr(CPUAccelerator, "golden_reference", lambda self, device: key)
    monkeypatch.setattr("vllm_srun.accel.cpu.native_bf16", lambda: native)
    if reference != "missing":
        recorded = recorder.answers(recording_args("bfloat16"), str(d3_package), None)
        answers = recorded["golden_answers"][f"{key}@bfloat16"]
        expected = {
            f"{key}@bfloat16": shifted(answers) if reference == "mismatch" else answers
        }
        golden = Decision3Family.golden
        monkeypatch.setattr(
            Decision3Family,
            "golden",
            lambda self, package: [
                {**request, "expected": expected} for request in golden(self, package)
            ],
        )

    caplog.clear()
    caplog.set_level(logging.INFO, logger="vllm_srun")
    read = NativeEngine.read
    loads = []

    def observe_read(self, *args):
        loads.append([line for line in caplog.messages if "CPU load primary " in line])
        return read(self, *args)

    monkeypatch.setattr(NativeEngine, "read", observe_read)
    config = ModelConfig(
        name="primary", model=str(d3_package), device="cpu", dtype=dtype
    )
    runtime = Runtime(ServeConfig(models=(config,)))
    try:
        runtime.load()
        assert runtime.lookup(None).precision == attempts[-1][0]
        assert len(loads) == len(attempts)
        for index, (precision, reason) in enumerate(attempts):
            assert len(loads[index]) == index + 1
            line = loads[index][-1]
            assert f"requested={dtype} resolved={precision}" in line
            assert f"native_bf16={native} cpu_key={key}" in line
            assert f"reason={reason}" in line
            assert "estimated_gib=" in line and "free_gib=" in line
        assert caplog.text.count("CPU weights primary elapsed_s=") == len(attempts)
        assert caplog.text.count("CPU golden primary ") == len(attempts)
        if reference == "mismatch":
            assert f"status=failed reference={key}@bfloat16" in caplog.text
    finally:
        runtime.stop()


@pytest.mark.parametrize("free_gib,kept", [(1.9, True), (64, False)])
def test_d3_cpu_log_distinguishes_weight_storage_for_fp32(
    d3_package, monkeypatch, caplog, free_gib, kept
):
    monkeypatch.setattr("vllm_srun.accel.cpu.native_bf16", lambda: False)
    monkeypatch.setattr(
        "vllm_srun.accel.cpu.host_free_bytes", lambda total: int(free_gib * (1 << 30))
    )
    caplog.set_level(logging.INFO, logger="vllm_srun")
    config = ModelConfig(name="primary", model=str(d3_package), device="cpu")
    runtime = Runtime(ServeConfig(models=(config,)))
    try:
        runtime.load()
        receipt = runtime.lookup(None).model.engine_model.receipt()
        assert ("linear_weights" in receipt) == kept
        (line,) = (msg for msg in caplog.messages if "CPU load primary " in msg)
        assert "resolved=float32" in line
        assert f"kept_bf16={kept}" in line.split()
    finally:
        runtime.stop()


def test_diagnostic_key_failure_does_not_block_cpu_startup(
    d3_package, monkeypatch, caplog
):
    def unavailable(self, device):
        raise OSError("CPU information unavailable")

    # Only the diagnostic lookup fails. Keep the normal readiness lookup available.
    monkeypatch.setattr("vllm_srun.accel.cpu.native_bf16", lambda: False)
    monkeypatch.setattr(CPUAccelerator, "golden_reference", unavailable)
    monkeypatch.setattr(CPUAccelerator, "golden_references", lambda self, device: ())
    caplog.set_level(logging.INFO, logger="vllm_srun")
    config = ModelConfig(model=str(d3_package), device="cpu")
    runtime = Runtime(ServeConfig(models=(config,)))
    try:
        runtime.load()
        assert runtime.lookup(None).health.state == "ready"
        assert "cpu_key=unavailable" in caplog.text
    finally:
        runtime.stop()


def test_auto_serves_fp32_where_the_bf16_answers_differ_from_the_class_reference(
    d3_package, monkeypatch
):
    """A CPU that shares a class's key but rounds BF16 otherwise falls back to FP32 at ``auto``; ``--dtype bfloat16`` still fails."""
    key = "cpu:fixture"
    monkeypatch.setattr(CPUAccelerator, "golden_reference", lambda self, device: key)
    monkeypatch.setattr("vllm_srun.accel.cpu.native_bf16", lambda: False)
    fp32 = recorder.answers(recording_args(), str(d3_package), None)
    bf16 = recorder.answers(recording_args("bfloat16"), str(d3_package), None)
    monkeypatch.setattr("vllm_srun.accel.cpu.native_bf16", lambda: True)
    expected = {
        "cpu": fp32["golden_answers"]["cpu"],
        f"{key}@bfloat16": shifted(bf16["golden_answers"][f"{key}@bfloat16"]),
    }
    golden = Decision3Family.golden
    monkeypatch.setattr(
        Decision3Family,
        "golden",
        lambda self, package: [
            {**request, "expected": expected} for request in golden(self, package)
        ],
    )
    runtime = Runtime(
        ServeConfig(models=(ModelConfig(model=str(d3_package), device="cpu"),))
    )
    try:
        runtime.load()
        served = runtime.lookup(None)
        assert served.health.golden.status == "matched"
        assert served.health.golden.reference == "cpu"
        card = served.card([])
        assert card["dtype"] == "fp32"
        assert card["reason"] == (
            "BF16 golden answers differ from the reference "
            f"({key}@bfloat16); computes in FP32"
        )
    finally:
        runtime.stop()
    runtime = Runtime(
        ServeConfig(
            models=(ModelConfig(model=str(d3_package), device="cpu", dtype="bfloat16"),)
        )
    )
    try:
        with pytest.raises(VerificationError, match="differ from the reference"):
            runtime.load()
    finally:
        runtime.stop()


def test_auto_serves_fp32_where_the_bf16_answers_are_not_deterministic(
    d3_package, monkeypatch
):
    """A BF16 run whose two golden answers differ falls back to FP32 at ``auto``, and the reason says why."""
    key = "cpu:fixture"
    monkeypatch.setattr(CPUAccelerator, "golden_reference", lambda self, device: key)
    monkeypatch.setattr("vllm_srun.accel.cpu.native_bf16", lambda: False)
    fp32 = recorder.answers(recording_args(), str(d3_package), None)
    bf16 = recorder.answers(recording_args("bfloat16"), str(d3_package), None)
    monkeypatch.setattr("vllm_srun.accel.cpu.native_bf16", lambda: True)
    # The BF16 reference matches, so only the drift between runs fails the check.
    expected = {
        "cpu": fp32["golden_answers"]["cpu"],
        f"{key}@bfloat16": bf16["golden_answers"][f"{key}@bfloat16"],
    }
    golden = Decision3Family.golden
    monkeypatch.setattr(
        Decision3Family,
        "golden",
        lambda self, package: [
            {**request, "expected": expected} for request in golden(self, package)
        ],
    )

    def drifting(run, *args):
        """``golden_check`` whose BF16 runs answer differently each time."""
        if args[-1] != "bfloat16":
            return golden_check(run, *args)
        calls = iter(range(1_000_000))
        return golden_check(
            lambda surface, body: {**run(surface, body), "run": next(calls)}, *args
        )

    monkeypatch.setattr("vllm_srun.runtime.golden_check", drifting)
    runtime = Runtime(
        ServeConfig(models=(ModelConfig(model=str(d3_package), device="cpu"),))
    )
    try:
        runtime.load()
        served = runtime.lookup(None)
        assert served.health.golden.status == "matched"
        assert served.health.golden.reference == "cpu"
        card = served.card([])
        assert card["dtype"] == "fp32"
        reason = card["reason"]
        assert reason.startswith("BF16 golden answers are not deterministic (cpu:")
        assert reason.endswith("the most at run, 0 then 1; computes in FP32")
    finally:
        runtime.stop()


def zentorch_linear(monkeypatch):
    """zentorch's linear slot usable on this host, with its ops faked by ``F.linear``."""
    from types import SimpleNamespace

    import torch.nn.functional as F
    from vllm_srun.accel import zentorch

    monkeypatch.setattr(
        zentorch,
        "_ops",
        lambda: SimpleNamespace(
            zentorch_weight_prepack_for_linear=lambda weight: weight.clone(),
            zentorch_linear_unary=lambda x, w, b, is_weight_prepacked: F.linear(
                x, w, b
            ),
        ),
    )
    monkeypatch.setattr(
        zentorch, "_CACHE", {"available": True, "slots": frozenset({"linear"})}
    )
    monkeypatch.setattr(zentorch, "measured", lambda: True)
    monkeypatch.setenv("VLLM_SRUN_ZENTORCH", "1")


@pytest.mark.parametrize("named", [True, False])
def test_auto_keeps_zentorch_at_bf16_only_where_the_class_references_name_it(
    d3_package, monkeypatch, tmp_path, named
):
    """A BF16 reference holds one GEMM order: zentorch's linear runs at BF16 against the key naming it, else exact kernels against the plain key."""
    key = "cpu:fixture"
    monkeypatch.setattr(CPUAccelerator, "golden_reference", lambda self, device: key)
    monkeypatch.setattr("vllm_srun.accel.cpu.native_bf16", lambda: True)
    zentorch_linear(monkeypatch)
    library = argparse.Namespace(__version__="2.14.1.0")
    monkeypatch.setitem(sys.modules, "zentorch", library)
    fp32 = recorder.answers(recording_args(), str(d3_package), None)
    exact = recorder.answers(recording_args("bfloat16"), str(d3_package), None)
    args = recording_args()
    args.cpu_bf16 = True
    approximate = recorder.answers(args, str(d3_package), None)
    # Recorded under the key naming the kernel only, never as the generic baseline.
    tagged = f"{key}:zentorch@bfloat16"
    assert set(approximate["golden_answers"]) == {tagged}
    # With the kernel library's version: a new one can sum in another order.
    assert approximate["kernels"] == {"zentorch": "2.14.1.0"}
    path = tmp_path / "goldens.json"
    recorder.record(path, [exact, approximate])
    table = next(iter(json.loads(path.read_text()).values()))
    assert table["kernels"] == {tagged: {"zentorch": "2.14.1.0"}}
    expected = {
        "cpu": fp32["golden_answers"]["cpu"],
        # Each key's references pass only the kernels they were recorded with.
        f"{key}@bfloat16": (
            shifted(exact["golden_answers"][f"{key}@bfloat16"])
            if named
            else exact["golden_answers"][f"{key}@bfloat16"]
        ),
    }
    if named:
        expected[tagged] = approximate["golden_answers"][tagged]
    golden = Decision3Family.golden
    monkeypatch.setattr(
        Decision3Family,
        "golden",
        lambda self, package: [
            {**request, "expected": expected} for request in golden(self, package)
        ],
    )
    runtime = Runtime(
        ServeConfig(models=(ModelConfig(model=str(d3_package), device="cpu"),))
    )
    try:
        runtime.load()
        served = runtime.lookup(None)
        assert served.health.golden.status == "matched"
        assert served.health.golden.reference == (
            tagged if named else f"{key}@bfloat16"
        )
        assert served.card([])["dtype"].startswith("bf16/")
        assert served.bf16_refused is None
        kernels = served.model.engine_model.kernels.describe()
        assert (kernels["linear"] == "zentorch") is named
    finally:
        runtime.stop()


def test_family_sweep_records_every_pinned_model_the_image_package_included(
    monkeypatch,
):
    text = argparse.Namespace(repo_id="vllm-sr/vela3-fast", revision="r1")
    vision = argparse.Namespace(repo_id="vllm-sr/vela3-fast-vision", revision="r2")
    monkeypatch.setattr(recorder.builtin, "all_models", lambda family: (text, vision))
    seen: list[tuple[str, str | None]] = []

    def fake_answers(args, model, revision):
        seen.append((model, revision))
        return {"model": model}

    monkeypatch.setattr(recorder, "answers", fake_answers)
    monkeypatch.setattr(sys, "argv", ["golden_answers.py", "--family", "vela3"])
    recorder.main()
    assert seen == [("vllm-sr/vela3-fast", "r1"), ("vllm-sr/vela3-fast-vision", "r2")]


@pytest.mark.parametrize(
    "device,key", [("cuda:0", "cuda:sm_89"), ("rocm:0", "rocm:gfx942")]
)
def test_a_gpu_records_its_hardware_key_alone(tmp_path, device, key):
    """A class reference is compared with every other architecture of that class."""
    path = tmp_path / "goldens.json"
    recorder.record(path, [entry(device, key, 0.5)])
    recorded = json.loads(path.read_text())["fixture/model"]["answers"]
    assert set(recorded) == {key}


def test_a_gpu_re_recording_keeps_the_hardware_key_it_answers_as(tmp_path):
    """Its answers match the class baseline, which must not displace the entry again."""
    path = tmp_path / "goldens.json"
    recorder.record(path, [entry("cuda:0", "cuda:sm_89", 0.5)], True)
    assert set(json.loads(path.read_text())["fixture/model"]["answers"]) == {"cuda"}
    recorder.record(path, [entry("cuda:0", "cuda:sm_89", 0.5)])
    recorded = json.loads(path.read_text())["fixture/model"]["answers"]
    assert recorded == {"cuda": values(0.5), "cuda:sm_89": values(0.5)}
