"""A branch LoRA applied only to the resumed question, on Gloo and NCCL."""

import logging
import time
from dataclasses import replace
from functools import partial

import pytest
import torch
import torch.distributed as dist
from vllm_srun.engines.native.parallel.muse_cpu import (
    CPULimits,
    MuseQuestion,
    cpu_muse_executor,
)
from vllm_srun.engines.native.parallel.muse_cuda import MuseLimits, cuda_muse_executor
from vllm_srun.execution.protocol import Access, Phase, RankStep

from .test_tp_muse import CONFIG, _checkpoint
from .test_tp_muse_gloo import reference, run
from .test_worker_group_gloo import requires_gloo


@pytest.mark.parametrize(
    "accelerator",
    [
        pytest.param("cpu", marks=requires_gloo),
        pytest.param("cuda", marks=pytest.mark.gpu),
    ],
)
def test_routed_block_reuses_plain_prefix(tmp_path, monkeypatch, accelerator):
    if accelerator == "cuda":
        if (
            torch.version.hip is not None
            or not dist.is_nccl_available()
            or torch.cuda.device_count() < 2
        ):
            pytest.skip("requires two CUDA devices and NCCL")
        build = partial(cuda_muse_executor, devices=(0, 1))
        limits = MuseLimits(7, 4 << 30, 256 << 20, max_batch_tokens=64)
    else:
        build = cpu_muse_executor
        limits = CPULimits(7, 64 << 20, 1 << 20, max_batch_tokens=64)

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(135)
        model, route, index, _, adapters = _checkpoint(tmp_path, True)
    prefix = (1, 2, 3, 4)
    first = MuseQuestion(prefix, (5, 6, 7))
    second = MuseQuestion(prefix, (7, 8, 9), adapter="a")
    plain = [first, replace(second, adapter=None)]
    base = reference(model, plain)
    # The independent CPU call recomputes the full seven tokens. Only rows
    # 4..6 route to adapter a. In the resumed call those same rows are 0..2.
    with route.on({"a": torch.arange(4, 7)}, 7):
        routed = reference(model, [second])
    assert not torch.allclose(routed, base[1:])
    expected = torch.cat((base[:1], routed))

    owner = build(
        CONFIG,
        index,
        replica_id=7,
        size=2,
        output_rank=1,
        limits=limits,
        adapters=tuple(adapters),
    )
    try:
        owner.start(
            engine="native",
            accelerator=accelerator,
            device_label=accelerator,
            accelerator_validated=False,
            precision="float32",
        )
        owner.begin_traffic()
        calls = []
        exchange = owner._control._exchange

        def capture(phase, controls=None, payload=b""):
            if phase == Phase.PREPARE:
                rank, _ = RankStep.unpack(controls[0], payload)
                calls.append((rank.access, rank.units))
            return exchange(phase, controls, payload)

        monkeypatch.setattr(owner._control, "_exchange", capture)
        actual = run(owner, [first, second])
        assert calls == [(Access.SAVE, 7), (Access.RELEASE, 3)]
        logging.getLogger(__name__).info(
            "%s routed max_abs=%g adapter_delta=%g",
            accelerator,
            (actual - expected).abs().max().item(),
            (routed - base[1:]).abs().max().item(),
        )
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        # The next batch uses the same tokens and slots without an adapter.
        torch.testing.assert_close(run(owner, plain), base, atol=1e-5, rtol=1e-5)
    finally:
        owner.close(time.monotonic() + 15)
        assert not owner._group._children and owner._directory is None
