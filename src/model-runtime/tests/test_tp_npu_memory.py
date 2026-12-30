"""NPU rank budgets with a simulated allocator, including non-output ranks."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm_srun.distributed.npu import NPUDevices
from vllm_srun.distributed.topology import Replica
from vllm_srun.engines.native.parallel import npu
from vllm_srun.execution.bootstrap import DeviceBudgetError, RankMemory


@pytest.fixture
def worker(monkeypatch):
    api = Mock()
    api.mem_get_info.return_value = (300, 1024)
    api.memory_allocated.return_value = 8
    api.memory_reserved.return_value = 16

    def reset_peaks(ordinal):
        api.max_memory_allocated.return_value = api.memory_allocated(ordinal)
        api.max_memory_reserved.return_value = api.memory_reserved(ordinal)

    reset_peaks(3)
    api.reset_peak_memory_stats.side_effect = reset_peaks
    device = Mock()
    group = Mock()
    tp = Mock()
    monkeypatch.setattr(npu, "torch", SimpleNamespace(npu=api, device=device))
    monkeypatch.setattr(npu, "HCCLTPGroup", tp)
    replica = Replica(5, 2, 1)
    backend = npu.NPUBackend(NPUDevices((3, 1)))
    rank = backend.bind(replica, 0, group, weights=160, limit=800)
    device.assert_called_once_with("npu", 3)
    tp.assert_called_once_with(replica, 0, group, device.return_value)
    return api, rank


def test_other_users_do_not_inflate_the_permanent_limit(worker):
    api, rank = worker
    assert rank.total_bytes == 1024
    assert rank.initialized == 8
    assert rank.free() == 76
    api.mem_get_info.return_value = (924, 1024)
    assert rank.free() == 700
    assert rank.monitor.available(700) == 700
    api.empty_cache.assert_not_called()


def test_reclaim_is_conditional_and_rechecks_driver_room(worker):
    api, rank = worker
    api.memory_reserved.return_value = 500
    api.memory_allocated.return_value = 300
    api.mem_get_info.return_value = (424, 1024)
    assert rank.monitor.available(401) == 200
    api.empty_cache.assert_not_called()
    api.mem_get_info.side_effect = [(424, 1024), (524, 1024)]
    assert rank.monitor.available(350) == 300
    api.empty_cache.assert_called_once_with()
    api.reset_peak_memory_stats.assert_not_called()


def test_non_output_worker_synchronizes_and_observes_peaks(worker):
    api, rank = worker
    monitor = rank.monitor
    api.memory_allocated.return_value = 168
    api.memory_reserved.return_value = 192
    api.max_memory_allocated.return_value = 220
    api.max_memory_reserved.return_value = 256
    monitor.loaded()
    assert monitor.available(20) == 76
    api.reset_peak_memory_stats.assert_called_once_with(3)
    monitor.completed(20)
    assert monitor.available(20) == 76
    monitor.completed(0)
    assert api.synchronize.call_count == 3
    api.synchronize.assert_called_with(3)
    report = monitor.report(0)
    assert RankMemory.parse(report.words(), 0, 3) == RankMemory(
        0, 3, 160, 724, 168, 220, 256, 20, 0
    )
    # A previous peak must not be added to new, unrelated driver pressure.
    api.mem_get_info.return_value = (244, 1024)
    assert monitor.available(20) == 20
    monitor.completed(0)
    # 780 - 192 = 588 outside the pool. A new peak of 272 takes us over 800.
    assert monitor.available(20) == 20
    api.max_memory_reserved.return_value = 272
    with pytest.raises(DeviceBudgetError, match="exceeded"):
        monitor.completed(0)


def test_lower_step_peak_can_exceed_budget_after_external_usage_rises(worker):
    api, rank = worker
    monitor = rank.monitor
    api.memory_allocated.return_value = 168
    api.memory_reserved.return_value = 192
    api.max_memory_allocated.return_value = 300
    api.max_memory_reserved.return_value = 350
    api.mem_get_info.return_value = (432, 1024)  # 400 outside the pool
    monitor.loaded()
    assert monitor.available(78) == 208
    # A smaller pool peak of 270 plus 560 outside the pool exceeds 800.
    # The transient scratch has already been released when the stream fences.
    api.max_memory_reserved.return_value = 270
    api.mem_get_info.return_value = (272, 1024)
    with pytest.raises(DeviceBudgetError, match="exceeded"):
        monitor.completed(0)
    report = monitor.report(0)
    assert (report.peak_allocated, report.peak_reserved) == (300, 350)


def test_new_peak_window_excludes_reclaimed_blocks(worker):
    api, rank = worker
    api.memory_allocated.return_value = 168
    api.memory_reserved.return_value = 400
    api.max_memory_allocated.return_value = 300
    api.max_memory_reserved.return_value = 400
    api.mem_get_info.return_value = (324, 1024)
    rank.monitor.loaded()

    def reclaim():
        api.memory_reserved.return_value = 192
        api.mem_get_info.return_value = (532, 1024)

    api.empty_cache.side_effect = reclaim
    assert rank.monitor.available(120) == 308
    # External usage grew to 560. The old pool of 400 is no longer resident.
    api.mem_get_info.return_value = (272, 1024)
    rank.monitor.completed(0)
    assert rank.monitor.report(0).peak_reserved == 400


def test_invalid_snapshot_and_asynchronous_errors_are_fatal(worker):
    api, rank = worker
    api.mem_get_info.return_value = (1025, 1024)
    with pytest.raises(DeviceBudgetError, match="snapshot"):
        rank.free()
    api.synchronize.side_effect = RuntimeError("stream failed")
    with pytest.raises(RuntimeError, match="stream failed"):
        rank.monitor.completed(20)
