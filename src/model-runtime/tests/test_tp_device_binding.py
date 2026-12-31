"""Host-only checks do not need a CUDA driver or a process group."""

from dataclasses import replace

import pytest
import torch
from vllm_srun.distributed.cuda import CUDADevices
from vllm_srun.distributed.ownership import DeviceClaim
from vllm_srun.engines.native.parallel.muse_cuda import MuseLimits, cuda_muse_executor
from vllm_srun.engines.native.parallel.muse_forward import _allow_packed
from vllm_srun.engines.native.parallel.muse_steps import MuseInput
from vllm_srun.execution.bootstrap import RankMemory
from vllm_srun.execution.protocol import ProtocolError

from .test_tp_muse import CONFIG, _checkpoint


@pytest.mark.parametrize("devices", [(), (0, 0), (True, 2), (0, -1), [0, 1]])
def test_ambiguous_device_order_is_rejected(devices):
    with pytest.raises(ValueError, match="ordinals"):
        CUDADevices(devices)


def test_cuda_packed_attention_stays_inside_each_questions_window():
    # Questions share the same fresh or cached prefix, never each other.
    assert _allow_packed(2048, 2000, [48, 42, 40])
    assert not _allow_packed(2048, 2001, [48, 42, 40])
    assert not _allow_packed(2048, 2048, [1])
    assert _allow_packed(None, 4096, [48])


def test_build_is_host_only(tmp_path, monkeypatch):
    with torch.random.fork_rng(devices=[]):
        _, _, index, _, _ = _checkpoint(tmp_path, False)

    def unexpected(*args, **kwargs):
        pytest.fail("touched CUDA while compiling the host plan")

    for name in ("set_device", "current_device", "device_count", "_lazy_init"):
        monkeypatch.setattr(torch.cuda, name, unexpected)

    def build(devices):
        return cuda_muse_executor(
            CONFIG,
            index,
            replica_id=2,
            size=2,
            output_rank=1,
            limits=MuseLimits(7, 4 << 30, 128 << 20),
            devices=devices,
        )

    with pytest.raises(ValueError, match="per rank"):
        build((0,))
    owner = build((1, 0))
    try:
        with pytest.raises(ValueError, match="CUDA"):
            owner.start(
                engine="native",
                accelerator="cpu",
                device_label="wrong",
                accelerator_validated=False,
                precision="float32",
            )
        assert not owner._group.pids
    finally:
        owner.close(float("inf"))


def test_memory_report_rejects_stale_or_invalid_values():
    report = RankMemory(0, 1, 10, 40, 12, 15, 16, 2, 0)
    assert RankMemory.parse(report.words(), 0, 1) == report
    for bad in (
        (),
        report.words()[1:],
        replace(report, rank=1).words(),
        replace(report, device=0).words(),
        replace(report, initialized_bytes=-1).words(),
        replace(report, peak_allocated=17).words(),
        replace(report, live_kv_bytes=3).words(),
    ):
        with pytest.raises(ProtocolError):
            RankMemory.parse(bad, 0, 1)


def test_routed_rows_follow_new_tokens_only():
    blocks = ((2,), (3, 4), (5,))
    step = MuseInput((1,), blocks, routes=(1, 0, 1))
    assert MuseInput.from_bytes(step.to_bytes()) == step
    resumed = replace(step, prefix=(), context_length=1)
    assert MuseInput.from_bytes(resumed.to_bytes()) == resumed
    cpu = torch.device("cpu")
    assert step.adapter_rows(("a",), cpu)["a"].tolist() == [1, 4]
    assert resumed.adapter_rows(("a",), cpu)["a"].tolist() == [0, 3]
    for bad in ((0,), (0, True, 0), (-1, 0, 0), (1 << 32, 0, 0)):
        with pytest.raises(ValueError):
            replace(step, routes=bad).to_bytes()
    with pytest.raises(ValueError):
        MuseInput.from_bytes(step.to_bytes()[:-1])


def test_claims_are_atomic_and_hold_physical_ids_across_reordering():
    first, second = DeviceClaim(), DeviceClaim()
    try:
        with pytest.raises(ValueError, match="distinct"):
            first.acquire("cuda", (1, 0), [(1, 4), (0, 4)])
        with pytest.raises(ValueError, match="device report"):
            first.acquire("cuda", (1, 0), [(0, 4), (1, 5)])
        first.acquire("cuda", (1, 0), [(1, 4), (0, 5)])
        with pytest.raises(RuntimeError, match="already held"):
            second.acquire("cuda", (3, 2), [(3, 6), (2, 4)])
        second.acquire("cuda", (3,), [(3, 6)])
        first.release()
        first.acquire("cuda", (0,), [(0, 4)])
    finally:
        first.release()
        second.release()
