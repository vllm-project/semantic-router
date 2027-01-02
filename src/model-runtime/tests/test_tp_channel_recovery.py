"""Fence an HCCL replica if one rank deviates after the BF16 step preflight."""

import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from vllm_srun.distributed.npu import NPUDevices
from vllm_srun.engines.native.parallel.npu import NPUBackend
from vllm_srun.execution.protocol import Phase
from vllm_srun.families.mobius.family import MobiusFamily
from vllm_srun.parallel.mobius import text_binding
from vllm_srun.plugins.base import PackageRef, SurfaceRequest
from vllm_srun.plugins.execution import BatchInput
from vllm_srun.testing.mobius import write_extensions, write_fixture

from .test_tp_mobius import REPEATED_SPAN

pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(
        os.environ.get("SR_TEST_NPU") != "1",
        reason="requires assigned NPUs",
    ),
]


@dataclass(frozen=True)
class _FaultBackend(NPUBackend):
    marker: Path
    fault: str

    def bind(self, replica, rank, group, weights, limit):
        device = super().bind(replica, rank, group, weights, limit)
        if rank != replica.output_rank:
            return device
        tp = device.tp
        gather = tp.gather_projection

        def inject(operation, value, project):
            if not self.marker.exists() or not operation.tag.endswith(".mlp.down_proj"):
                return gather(operation, value, project)
            if self.fault == "stall":
                self.marker.write_text("stalled")
                time.sleep(60)
            if self.fault == "order":
                wrong = replace(operation, tag="repeated.attention")
                try:
                    return gather(wrong, value, project)
                except RuntimeError:
                    self.marker.write_text("rejected")
                    raise

            def interrupt(_):
                self.marker.write_text("interrupted")
                raise RuntimeError("fault before channel output")

            return gather(operation, value, interrupt)

        tp.gather_projection = inject
        return device


@contextmanager
def _running(package, backend):
    owner = text_binding(
        package,
        backend,
        limits=(32 << 30,) * len(backend.placement.devices),
        reserve_bytes=1 << 20,
        output_rank=1,
        verify=pytest.fail,
        startup_timeout=120,
        step_timeout=30,
    ).executor
    try:
        owner.start(
            engine="native",
            accelerator="npu",
            device_label="npu",
            accelerator_validated=False,
            precision="bfloat16",
        )
        owner.begin_traffic()
        request = SurfaceRequest("decisions", REPEATED_SPAN, None, False, 0.0)
        items = owner.frontend.plan_surface("decisions", request).items
        owner.frontend.limit = max(len(item.ids) for item in items)
        batch = BatchInput(items, False, 0, "text", False)
        control = SimpleNamespace(nested=False, wrap=lambda fn: fn)
        yield owner, lambda: owner.run(batch, control)
    finally:
        owner.close(time.monotonic() + 20)
        assert not owner._group._children and owner._directory is None


def _interrupt_resume(owner, run, backend, monkeypatch):
    coordinator = owner._control
    frames = coordinator._frames
    phases = []

    def observe(phase, controls=None, payload=b""):
        phases.append(phase)
        replies = frames(phase, controls, payload)
        if phase == Phase.COMMIT:
            # Shorten only the next step's deadline, after all lazy startup.
            coordinator.timeout = 5
        if phase == Phase.PROBE:
            assert [r.data for r in replies] == [(1,)] * len(backend.placement.devices)
            backend.marker.touch()
        return replies

    with monkeypatch.context() as patch:
        patch.setattr(coordinator, "_frames", observe)
        if backend.fault == "stall":
            with pytest.raises(TimeoutError):
                run()
            assert backend.marker.read_text() == "stalled"
        else:
            with pytest.raises(RuntimeError, match=r"RUN on rank 1 \(execution\)"):
                run()
            expected = "interrupted" if backend.fault == "channels" else "rejected"
            assert backend.marker.read_text() == expected
    assert phases.count(Phase.COMMIT) == 1
    assert phases.count(Phase.RUN) == 2 and phases[-1] == Phase.RUN
    with pytest.raises(RuntimeError):
        owner.check_alive()
    owner.publish_cache(lambda: pytest.fail("failed replica published results"))


def test_cached_step_failure_fences_the_group_and_reloads(tmp_path, monkeypatch):
    root = write_extensions(
        write_fixture(tmp_path / "text"),
        kinds=("extract", "verify", "span", "relation"),
        fork_kinds=("extract", "span"),
        fork=2,
    )
    package = MobiusFamily().verify(PackageRef(root))
    size = int(os.environ.get("SR_TEST_TP_SIZE", "2"))
    assert size in (2, 4)
    placement = NPUDevices(tuple(reversed(range(size))))
    epochs = set()
    expected = None
    # A reload must reproduce the exact routed result with the same partition.
    # Finish each series with a clean backend after the final injected fault.
    for fault in ("order", "stall", "channels", None):
        backend = (
            _FaultBackend(placement, tmp_path / fault, fault)
            if fault
            else NPUBackend(placement)
        )
        with _running(package, backend) as (owner, run):
            assert owner.replica.epoch not in epochs
            epochs.add(owner.replica.epoch)
            assert all(not report.live_kv_bytes for report in owner.memory_stats())
            actual = run()
            assert actual
            if expected is None:
                expected = actual
            assert actual == expected
            if fault:
                _interrupt_resume(owner, run, backend, monkeypatch)
