"""Explicit opt-in. Only the two spawn workers initialize Ascend devices."""

import os

import pytest
import torch
import torch.multiprocessing as mp
from vllm_srun.distributed import hccl
from vllm_srun.distributed.hccl import HCCLTPGroup
from vllm_srun.distributed.npu import NPUDevices
from vllm_srun.distributed.topology import Replica


@pytest.mark.parametrize("size", [2, 4])
def test_startup_checks_native_fp32_even_when_small_sums_gather(monkeypatch, size):
    tp = object.__new__(HCCLTPGroup)
    tp.rank = 0
    tp.size = size
    tp._sequence = 0
    tp._device = torch.device("cpu")
    tp._group = object()
    tp._agree = lambda header: True
    calls = []

    def gather(out, part, *, group):
        assert group is tp._group
        out.view(size, -1).copy_(torch.eye(size))

    def reduce(value, *, op, group):
        assert group is tp._group and op == hccl.dist.ReduceOp.SUM
        calls.append(value.dtype)
        value.fill_(1)

    monkeypatch.setattr(hccl.dist, "all_gather_into_tensor", gather)
    monkeypatch.setattr(hccl.dist, "all_reduce", reduce)
    tp.check_reductions()
    assert calls == [torch.float32, torch.bfloat16]
    if size == 4:
        monkeypatch.setattr(hccl.dist, "all_reduce", lambda *args, **kwargs: None)
        with pytest.raises(RuntimeError, match="native SUM"):
            tp.check_reductions()


@pytest.mark.parametrize("size", [3, 4, 5])
def test_rank_order_and_bounded_reduction_scratch(monkeypatch, size):
    # Consecutive leaves cancel exactly. Summing the 1 into a large
    # contribution first would lose it.
    inputs = [1e10, -1e10, 1.0, 2.0, 3.0][:size]
    widths = []
    result = torch.full((7,), inputs[0])

    def gather(out, part, *, group):
        widths.append(part.numel())
        assert group is inputs
        assert torch.all(part == inputs[0])
        for row, value in zip(out.view(size, -1), inputs, strict=True):
            row.fill_(value)

    monkeypatch.setattr(hccl, "_SCRATCH_BYTES", size * result.nbytes)
    monkeypatch.setattr(hccl.dist, "all_gather_into_tensor", gather)
    tp = object.__new__(HCCLTPGroup)
    tp._group = inputs
    tp.size = size
    tp._sum(result)
    assert widths == [result.numel()]
    assert torch.all(result == sum(inputs))
    called = []
    monkeypatch.setattr(
        hccl.dist, "all_reduce", lambda x, **kw: called.append(x.numel())
    )
    tp._sum(torch.ones(result.numel() + 1))
    assert called == [result.numel() + 1]


def _exercise(rank, replica, store):
    placement = NPUDevices((1, 0))
    report = placement.discover(replica, rank)
    assert report[0] == 1 - rank and any(report[1:])
    device = torch.device("npu", report[0])
    with placement.open(replica, rank, store, 120) as group:
        with pytest.raises(ValueError, match="membership"):
            HCCLTPGroup(replica, 1 - rank, group, device)
        with pytest.raises(ValueError, match="device"):
            HCCLTPGroup(replica, rank, group, torch.device("npu", rank))
        tp = HCCLTPGroup(replica, rank, group, device)
        npu = torch.npu
        with torch.inference_mode(), npu.stream(npu.Stream(device=device)):
            x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
            for dtype in (torch.float32, torch.bfloat16):
                data = (x + rank).to(device=device, dtype=dtype).t()
                assert not data.is_contiguous()
                result = tp.all_reduce_sum(data, tag="projection")
                assert result.device == device and result.is_contiguous()
                torch.testing.assert_close((result + 1).cpu().float(), x.t() * 2 + 2)
                torch.testing.assert_close(data.cpu().float(), x.t() + rank)

            for value, tag in (
                (data, f"layer.{rank}"),
                (data if rank else data.t(), "shape"),
                (data if rank else data.float(), "dtype"),
                (data if rank else data.cpu(), "device"),
                (data.int(), "unsupported"),
                (data, ""),
            ):
                with pytest.raises(RuntimeError, match="collective metadata"):
                    tp.all_reduce_sum(value, tag=tag)
            # Standalone agreement refusals never enter a variable-size SUM.
            again = tp.all_reduce_sum(data, tag="valid")
            torch.testing.assert_close(again.cpu().float(), x.t() * 2 + 1)
            if rank == 0:
                tp = HCCLTPGroup(replica, rank, group, device)
            with pytest.raises(RuntimeError, match="collective metadata"):
                tp.all_reduce_sum(data, tag="sequence")
        npu.synchronize(device)


@pytest.mark.npu
@pytest.mark.skipif(
    os.environ.get("SR_TEST_NPU") != "1",
    reason="set SR_TEST_NPU=1 with two assigned NPUs for HCCL",
)
def test_checked_hccl_sum(tmp_path):
    mp.spawn(
        _exercise, args=(Replica(7, 2, 1), (tmp_path / "store").as_uri()), nprocs=2
    )
