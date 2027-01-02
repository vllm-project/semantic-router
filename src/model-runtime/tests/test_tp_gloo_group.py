"""Exercise collective refusal without leaving a real peer in a blocking sum."""

import pytest
import torch
import torch.distributed as dist
from vllm_srun.distributed.gloo import GlooTPGroup
from vllm_srun.distributed.topology import Replica

pytestmark = pytest.mark.skipif(
    not dist.is_gloo_available(), reason="requires CPU Gloo"
)


@pytest.fixture
def group(monkeypatch):
    handle = object()
    monkeypatch.setattr(dist, "get_backend", lambda group: "gloo")
    monkeypatch.setattr(dist, "get_rank", lambda group: 1)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 2)
    return handle


def test_group_membership(group, monkeypatch):
    replica = Replica(1, 2, 0)
    with pytest.raises(ValueError, match="membership"):
        GlooTPGroup(replica, 1, None)
    with pytest.raises(ValueError, match="membership"):
        GlooTPGroup(replica, 0, group)
    with pytest.raises(ValueError, match="membership"):
        GlooTPGroup(Replica(1, 4, 0), 1, group)
    monkeypatch.setattr(dist, "get_backend", lambda group: "other")
    with pytest.raises(ValueError, match="membership"):
        GlooTPGroup(replica, 1, group)


@pytest.mark.parametrize("mismatch", ["tag", "shape", "dtype", "sequence", "invalid"])
def test_checked_sum(group, monkeypatch, mismatch):
    handle = group
    replica = Replica(1, 2, 0)
    reports = []
    sums = []

    def gather(outputs, local, *, group):
        assert group is handle and len(outputs) == 2
        reports.append(local.clone())
        outputs[0].copy_(reports[0])
        outputs[1].copy_(local)

    def reduce(result, *, op, group):
        assert group is handle and op == dist.ReduceOp.SUM
        assert result.is_contiguous()
        sums.append(result.shape)
        result.add_(3)

    monkeypatch.setattr(dist, "all_gather", gather)
    monkeypatch.setattr(dist, "all_reduce", reduce)
    adapter = GlooTPGroup(replica, 1, group)
    assert adapter.rank == 1 and adapter.size == 2
    tag = "layer.1.down_proj"
    with torch.inference_mode():
        value = torch.arange(6, dtype=torch.float32).view(2, 3).t()
        out = adapter.all_reduce_sum(value, tag=tag)
        assert torch.equal(out, value + 3)
    # Replay the first peer descriptor against one disagreement at a time.
    if mismatch != "sequence":
        adapter = GlooTPGroup(replica, 1, group)
    if mismatch == "tag":
        tag = "layer.2.down_proj"
    elif mismatch == "shape":
        value = value.t()
    elif mismatch == "dtype":
        value = value.double()
    elif mismatch == "invalid":
        tag = "x" * 257
    with pytest.raises(RuntimeError, match="collective metadata"):
        adapter.all_reduce_sum(value, tag=tag)
    assert len(reports) == 2
    assert len(sums) == 1
