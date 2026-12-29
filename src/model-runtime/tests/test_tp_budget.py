"""Device capacity checks are independent for every TP member and every step."""

import pytest
from vllm_srun.engines.native.parallel.budget import RankBudget, StepMemory, kv_bytes


def test_peak_adds_concurrent_storage_but_not_sequential_phases():
    budget = RankBudget(resident_bytes=50, load_scratch_bytes=18, reserve_bytes=3)
    first = StepMemory(new_bytes=10, workspace_bytes=7)
    replace = StepMemory(live_bytes=10, new_bytes=11, workspace_bytes=9)
    assert budget.peak_bytes(first) == 71
    assert budget.peak_bytes(first, warmup_bytes=20) == 73
    assert budget.peak_bytes(first, replace, warmup_bytes=20) == 83


def test_group_space_is_already_deducted_from_free():
    budget = RankBudget(resident_bytes=50, load_scratch_bytes=7, reserve_bytes=3)
    assert budget.fits(free_bytes=60, initialized_bytes=10, limit_bytes=70)
    assert not budget.fits(free_bytes=60, initialized_bytes=10, limit_bytes=69)
    assert not budget.fits(free_bytes=59, initialized_bytes=10, limit_bytes=70)
    assert not budget.fits(free_bytes=None, limit_bytes=70)


def test_step_keeps_old_state_charged_only_against_total():
    budget = RankBudget(resident_bytes=50, load_scratch_bytes=20, reserve_bytes=3)
    step = StepMemory(live_bytes=10, new_bytes=8, workspace_bytes=4)
    assert budget.fits_step(step, free_bytes=15, initialized_bytes=5, limit_bytes=80)
    assert not budget.fits_step(
        step, free_bytes=14, initialized_bytes=5, limit_bytes=80
    )
    assert not budget.fits_step(
        step, free_bytes=15, initialized_bytes=5, limit_bytes=79
    )
    replay = StepMemory(new_bytes=8, workspace_bytes=15)
    assert not budget.fits_step(replay, free_bytes=25, limit_bytes=None)


def test_asymmetric_ranks_cannot_borrow_space_from_one_another():
    small = RankBudget(resident_bytes=5, load_scratch_bytes=0)
    large = RankBudget(resident_bytes=8, load_scratch_bytes=0)
    assert small.fits(free_bytes=6, limit_bytes=None)
    assert large.fits(free_bytes=10, limit_bytes=None)
    assert not large.fits(free_bytes=6, limit_bytes=None)


def test_kv_counts_local_heads_even_when_replicated():
    # Two KV heads, partitioned over two ranks or replicated over four.
    per_rank = kv_bytes(
        layers=52, tokens=65_536, kv_heads=1, head_dim=128, element_bytes=2
    )
    assert per_rank == 1_744_830_464
    assert kv_bytes(layers=52, tokens=0, kv_heads=1, head_dim=128, element_bytes=2) == 0


@pytest.mark.parametrize("bad", [-1, True, 1.5])
def test_invalid_estimates_cannot_reduce_required_capacity(bad):
    with pytest.raises(ValueError):
        RankBudget(resident_bytes=1, load_scratch_bytes=bad)
    with pytest.raises(ValueError):
        StepMemory(live_bytes=bad)
    with pytest.raises(ValueError):
        kv_bytes(layers=1, tokens=bad, kv_heads=1, head_dim=4, element_bytes=2)
