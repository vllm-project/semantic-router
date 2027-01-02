"""Two real NCCL peers check metadata before reducing a variable-size tensor."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from vllm_srun.distributed.nccl import NCCLTPGroup
from vllm_srun.distributed.topology import Replica

pytestmark = pytest.mark.gpu


def _exercise(rank, directory):
    if torch.cuda.device_count() < 2:
        (directory / "insufficient-devices").touch()
        return
    # A logical rank need not be the visible GPU ordinal.
    device = torch.device("cuda", 1 - rank)
    torch.cuda.set_device(device)
    replica = Replica(7, 2, 1)
    dist.init_process_group(
        backend="nccl",
        rank=rank,
        world_size=replica.size,
        init_method=(directory / "store").as_uri(),
        timeout=timedelta(seconds=30),
    )
    try:
        group = dist.group.WORLD
        with pytest.raises(ValueError, match="membership"):
            NCCLTPGroup(replica, 1 - rank, group, device)
        for other in ("cpu", "cuda", f"cuda:{rank}"):
            with pytest.raises(ValueError, match="device"):
                NCCLTPGroup(replica, rank, group, torch.device(other))

        tp = NCCLTPGroup(replica, rank, group, device)
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream(device)):
            x = torch.arange(6, device=device, dtype=torch.float32).view(2, 3).t()
            value = (x.t() + rank).t()
            assert not value.is_contiguous()
            total = tp.all_reduce_sum(value, tag="down_proj")
            assert total.is_contiguous() and total.device == device
            torch.testing.assert_close(total + 1, x * 2 + 2)
            torch.testing.assert_close(value, x + rank)

            for source, tag in (
                (value, f"layer.{rank}"),
                (value if rank else value.t(), "shape"),
                (value if rank else value.half(), "precision"),
                (value if rank else value.cpu(), "placement"),
                (value, ""),
            ):
                with pytest.raises(RuntimeError, match="collective metadata"):
                    tp.all_reduce_sum(source, tag=tag)
            # Both ranks refused each invalid sum and can reach the next one.
            again = tp.all_reduce_sum(value, tag="o_proj")
            torch.testing.assert_close(again, x * 2 + 1)
            if rank == 0:
                tp = NCCLTPGroup(replica, rank, group, device)
            with pytest.raises(RuntimeError, match="collective metadata"):
                tp.all_reduce_sum(value, tag="sequence")
        torch.cuda.synchronize(device)
    finally:
        dist.destroy_process_group()


def test_checked_nccl_sum(tmp_path):
    if torch.version.hip is not None or not dist.is_nccl_available():
        pytest.skip("requires NCCL")
    mp.spawn(_exercise, args=(tmp_path,), nprocs=2)
    if (tmp_path / "insufficient-devices").exists():
        pytest.skip("requires two GPUs")
