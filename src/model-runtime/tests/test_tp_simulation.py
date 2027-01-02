"""Exercise synchronization failures without starting worker processes."""

import threading

import pytest
import torch

from .tp_simulation import simulate


def test_fresh_outputs_in_rank_order():
    def run(group):
        x = torch.tensor([group.rank + 1.0])
        y = group.all_reduce_sum(x, tag="o")
        z = group.all_reduce_sum(y, tag="down")
        return x, y, z, group.calls

    results = simulate(4, run)
    for rank, (x, y, z, calls) in enumerate(results):
        assert (x.item(), y.item(), z.item()) == (rank + 1, 10, 40)
        assert calls == ["o", "down"]
    results[0][1].zero_()
    assert results[1][1].item() == 10


@pytest.mark.parametrize("problem", ["tag", "shape", "dtype", "count"])
def test_mismatched_collective(problem):
    def run(group):
        value = torch.ones(1)
        tag = "o"
        if group.rank:
            if problem == "count":
                return
            if problem == "shape":
                value = value.reshape(1, 1)
            if problem == "dtype":
                value = value.double()
            if problem == "tag":
                tag = "down"
        group.all_reduce_sum(value, tag=tag)

    with pytest.raises(RuntimeError, match="mismatch"):
        simulate(2, run)


def test_peer_error_releases_waiters():
    def run(group):
        if group.rank:
            raise ValueError("invalid input")
        group.all_reduce_sum(torch.ones(1), tag="o")

    with pytest.raises(ValueError, match="invalid input"):
        simulate(2, run)


def test_stalled_rank_has_a_deadline():
    release = threading.Event()
    try:
        with pytest.raises(TimeoutError):
            simulate(2, lambda group: release.wait(), timeout=0.05)
    finally:
        release.set()
