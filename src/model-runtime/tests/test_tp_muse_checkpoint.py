"""Compare actual worker bindings with independently sliced package tensors."""

import json
import logging
import os
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from safetensors import safe_open
from vllm_srun.distributed.npu import NPUDevices
from vllm_srun.distributed.topology import Replica
from vllm_srun.engines.native.models.branch_lora import BranchLinear
from vllm_srun.engines.native.parallel.devices import CPUBackend, RankDevice
from vllm_srun.engines.native.parallel.muse import load_muse
from vllm_srun.engines.native.parallel.muse_checkpoint import load_budget, plan_muse
from vllm_srun.engines.native.parallel.muse_forward import MuseForward, MuseState
from vllm_srun.engines.native.parallel.muse_staging import MuseShard, stage_muse
from vllm_srun.engines.native.parallel.npu import NPUBackend
from vllm_srun.errors import PackageError
from vllm_srun.execution.bootstrap import DeviceBudgetError, Loaded
from vllm_srun.execution.multiproc import WorkerGroupExecutor
from vllm_srun.families.mobius import tp_weights
from vllm_srun.families.mobius.family import MobiusFamily
from vllm_srun.plugins.base import BranchBatch, PackageRef
from vllm_srun.testing.mobius import write_extensions, write_fixture

LOG = logging.getLogger(__name__)
NPU = pytest.mark.skipif(
    os.environ.get("SR_TEST_NPU") != "1", reason="requires two assigned Ascend devices"
)
LIMIT = 40 << 30
RESERVE = 1 << 30


@pytest.fixture
def package(tmp_path):
    root = write_extensions(
        write_fixture(tmp_path / "model"),
        kinds=("extract", "verify", "span", "relation"),
        fork=2,
    )
    return tp_weights.describe(MobiusFamily().verify(PackageRef(root)))


def _bindings(package, shard, full_kv):
    # Read the model's parameters rather than the loader's temporary target map.
    rank = shard.plan

    def projection(path):
        layer = shard.model.get_submodule(path)
        if full_kv and path.endswith(("k_proj", "v_proj")):
            return layer.projection
        return layer

    for key, file in package.backbone.items():
        path, field = key.removeprefix(package.prefix).rsplit(".", 1)
        layer = projection(path)
        if isinstance(layer, BranchLinear):
            layer = layer.base
        yield file, key, getattr(layer, field), path
    for adapter in package.adapters:
        for path in adapter.targets:
            layer = projection(path)
            assert layer.route is shard.route
            a, b, scale = layer.factors[adapter.name]
            assert scale == adapter.alpha / adapter.rank
            ak, bk = adapter.keys(path)
            yield adapter.file, ak, a, path
            yield adapter.file, bk, b, path
    if rank.rank != rank.output_rank:
        assert shard.readouts is None
        return
    for head in package.heads:
        if head.name == "heads.readout":
            value = shard.readouts.readout
        else:
            kind = head.name.split(".")[1]
            bound = shard.readouts.extensions[kind].heads
            attr = "readout" if head.key == "readout.weight" else head.key.split(".")[1]
            value = getattr(bound, attr)
        yield head.file, head.key, value, ""


def _offset(path, key, rank, config, shape, full_kv):
    # Explicit Muse reference, independent of the planner and its copy specs.
    axis = int(path.endswith(("o_proj", "down_proj")))
    if (
        not path.endswith("_proj")
        or (full_kv and path.endswith(("k_proj", "v_proj")))
        or (key.endswith(".lora_a") and not axis)
        or (key.endswith(".lora_b") and axis)
        or (key.endswith(".bias") and axis)
    ):
        return 0, 0, shape[0]
    count = rank.size
    if path.endswith(("k_proj", "v_proj")):
        count = min(count, config["num_key_value_heads"])
    length = shape[axis] // count
    return axis, (rank.rank * count // rank.size) * length, length


def _compare(tensor, view, path, key, rank, config, full_kv):
    shape = view.get_shape()
    axis, start, length = _offset(path, key, rank, config, shape, full_kv)
    shape[axis] = length
    assert tuple(tensor.shape) == tuple(shape)
    # Bound both CPU reference reads and device-to-host verification copies.
    rows = max(1, (4 << 20) // (tensor[0].numel() * tensor.element_size()))
    for first in range(0, shape[0], rows):
        last = min(first + rows, shape[0])
        if axis:
            expected = view[first:last, start : start + length]
        else:
            expected = view[first + start : last + start]
        expected = expected.contiguous()
        got = tensor[first:last].detach().cpu().contiguous()
        assert got.dtype == expected.dtype
        assert torch.equal(got.view(torch.uint8), expected.view(torch.uint8)), key


@dataclass
class _Inventory:
    """A load-only probe, never a model serving path."""

    shard: object
    capacity = 1

    def prepare(self, step):
        raise AssertionError("unexpected inference")

    def run(self, *args):
        raise AssertionError("unexpected inference")

    def memory(self, states):
        assert not states
        return self.shard.device.monitor.report(0)


@dataclass
class _Verify:
    package: tp_weights.TextPackage
    directory: Path
    full_kv: bool

    def __call__(self, shard, receipt):
        rank = shard.plan
        files = defaultdict(list)
        for file, key, tensor, path in _bindings(self.package, shard, self.full_kv):
            assert tensor.device == shard.device.device
            files[file].append((key, tensor, path))
        total = count = 0
        for file, items in files.items():
            with safe_open(
                self.package.files[file][0], framework="pt", device="cpu"
            ) as f:
                for key, tensor, path in items:
                    _compare(
                        tensor,
                        f.get_slice(key),
                        path,
                        key,
                        rank,
                        self.package.config,
                        self.full_kv,
                    )
                    total += tensor.numel() * tensor.element_size()
                    count += 1
        assert total == rank.budget().resident_bytes
        assert count == len(rank.weights)
        if shard.device.monitor:
            shard.device.monitor.completed(0)
        report = {"count": count, "verified_bytes": total, "files": len(files)}
        if shard.device.device.type == "npu":
            free, capacity = torch.npu.mem_get_info(shard.device.device.index)
            report["driver_used"] = capacity - free
            report["driver_total"] = capacity
            assert report["driver_used"] <= LIMIT - RESERVE
        if Path("/proc/self/status").exists():
            status = Path("/proc/self/status").read_text()
            report["peak_rss_kib"] = int(status.split("VmHWM:")[1].split()[0])
        (self.directory / f"{rank.rank}.json").write_text(json.dumps(report))
        runner = _Inventory(shard)
        return Loaded(runner, receipt, lambda *_: False, runner.memory)


def _exercise(tmp_path, package, size, backend, output=None, *, full_kv):
    output = size - 1 if output is None else output
    checkpoint = plan_muse(package, size, output_rank=output, full_kv=full_kv)
    logical = sum(
        torch.Size(t.shape).numel()
        for t in checkpoint.index.tensors
        if t.key in package.backbone or t.key == "readout"
    )
    assert logical == package.parameters
    load = stage_muse(
        checkpoint,
        backend,
        limits=(LIMIT,) * size,
        reserve_bytes=RESERVE,
        bind_runner=_Verify(package, tmp_path, full_kv),
        max_batch_rows=1,
    )
    owner = WorkerGroupExecutor(
        None, load, replica_id=5, size=size, output_rank=output, startup_timeout=480
    )
    accelerator = backend.placement.accelerator if backend.placement else "cpu"
    try:
        start = time.monotonic()
        owner.start(
            engine="native",
            accelerator=accelerator,
            device_label=accelerator,
            accelerator_validated=False,
            precision="bfloat16",
        )
        reports = owner.memory_stats()
        for rank in checkpoint.plan.ranks:
            data = json.loads((tmp_path / f"{rank.rank}.json").read_text())
            if reports:
                info = reports[rank.rank]
                assert info.weight_bytes == data["verified_bytes"]
                data.update(asdict(info))
            LOG.info("verified rank %s: %s", rank.rank, data)
        LOG.info("startup including byte comparisons %.3fs", time.monotonic() - start)
        if Path("/proc/self/status").exists():
            status = Path("/proc/self/status").read_text()
            LOG.info("parent peak RSS %s", status.split("VmHWM:")[1].splitlines()[0])
    finally:
        owner.close(time.monotonic() + 30)
    return checkpoint


@pytest.mark.parametrize("output", [0, 1])
@pytest.mark.parametrize("full_kv", [False, True])
def test_small_muse_staged_load(tmp_path, package, output, full_kv):
    _exercise(tmp_path, package, 2, CPUBackend(), output, full_kv=full_kv)


@pytest.mark.npu
@NPU
@pytest.mark.parametrize("full_kv", [False, True])
def test_small_muse_npu_load(tmp_path, package, full_kv):
    backend = NPUBackend(NPUDevices((1, 0)))
    _exercise(tmp_path, package, 2, backend, full_kv=full_kv)


@pytest.mark.npu
@pytest.mark.prod_weights
@NPU
def test_pinned_muse_npu_load(tmp_path):
    root = os.environ.get("SR_MOBIUS_PATH")
    if not root:
        pytest.skip("requires the pinned MOBIUS-1 release")
    package = tp_weights.read(Path(root))
    size = int(os.environ.get("SR_TEST_TP_SIZE", "2"))
    assert size in (2, 4)
    assert len(package.files) == 22
    LOG.info("release=%s package=%s", package.model_sha256, package.digest)
    backend = NPUBackend(NPUDevices(tuple(reversed(range(size)))))
    checkpoint = _exercise(tmp_path, package, size, backend, full_kv=True)
    assert len(checkpoint.index.tensors) == 3975
    assert len(checkpoint.plan.ranks[0].branches) == 1664
    single = plan_muse(package, 1, 0)
    with pytest.raises(DeviceBudgetError, match="rank 0"):
        stage_muse(
            single,
            CPUBackend(),
            limits=(LIMIT,),
            reserve_bytes=RESERVE,
            bind_runner=Mock(),
            max_batch_rows=1,
        )
    LOG.info(
        "single rank weight bytes %d", single.plan.ranks[0].budget().resident_bytes
    )


def test_output_only_budget_and_placement(package):
    checkpoint = plan_muse(package, 2, output_rank=1)
    other, output = checkpoint.plan.ranks
    limit = load_budget(other, RESERVE).peak_bytes()
    extra = sum(torch.Size(h.shape).numel() * 4 for h in package.heads)
    assert load_budget(output, RESERVE).peak_bytes() == limit + extra
    with pytest.raises(DeviceBudgetError, match="rank 1"):
        stage_muse(
            checkpoint,
            CPUBackend(),
            limits=(limit, limit + extra - 1),
            reserve_bytes=RESERVE,
            bind_runner=Mock(),
            max_batch_rows=1,
        )
    backend = Mock()
    monitor = Mock()
    device = RankDevice(
        torch.device("cpu"), Mock(rank=1, size=2), Mock(return_value=limit), 0, monitor
    )
    backend.bind.return_value = device
    stage = stage_muse(
        checkpoint,
        backend,
        limits=(limit, limit + extra),
        reserve_bytes=RESERVE,
        bind_runner=Mock(),
        max_batch_rows=1,
    )
    with pytest.raises(DeviceBudgetError, match="rank 1"):
        stage.inspect_rank(Replica(0, 2, 1), 1, None)
    device.free.return_value += extra
    monitor.available.return_value = RESERVE - 1
    candidate = stage.inspect_rank(Replica(0, 2, 1), 1, None)
    with pytest.raises(DeviceBudgetError, match="headroom"):
        candidate.load()


def test_peak_includes_other_saved_prefixes_and_output_pointer_rows(package):
    checkpoint = plan_muse(package, 2, output_rank=1)
    plan = checkpoint.plan.for_rank(1)
    monitor = Mock()
    monitor.workspace_bytes.side_effect = lambda n: n
    monitor.available.return_value = LIMIT
    device = RankDevice(torch.device("cpu"), Mock(rank=1, size=2), Mock(), 0, monitor)
    bound = load_muse(package.config, checkpoint.index, plan, device.device, device.tp)
    shard = MuseShard(plan, device, bound.model, bound.route, bound.outputs)
    engine = MuseForward(shard, LIMIT, RESERVE)

    def saved(length):
        context = bound.model.new_context(length, length, engine.dtype)
        context.reads = torch.empty((2, engine.workspace.hidden), dtype=engine.dtype)
        return MuseState(context, length, (0, 1), None)

    first, second = saved(4), saved(3)
    fresh = BranchBatch([[1, 2, 3]], [[4]], [0], state_reads=[(0, 1)])
    assert engine.admits(fresh, 0, True, {(1, 1): first}) is True
    engine.completed(second)
    monitor.completed.assert_called_once_with(
        first.context.nbytes + second.context.nbytes
    )
    # A RELEASE of the first prefix leaves only the second on the next read.
    hit = BranchBatch([[]], [[4]], [0], state_reads=[(0, 1)])
    assert engine.admits(hit, 3, False, {(2, 1): second}) is True
    engine.completed(None)
    monitor.completed.assert_called_with(second.context.nbytes)


def test_snapshot_and_ownership_checks(package):
    checkpoint = plan_muse(package, 2, 1)
    with pytest.raises(PackageError):
        plan_muse(replace(package, heads=package.heads[::-1]), 2, 1)
    path = package.files[package.adapters[0].file][0]
    with path.open("ab") as changed:
        changed.write(b"changed")
    stage = stage_muse(
        checkpoint,
        CPUBackend(),
        limits=(LIMIT, LIMIT),
        reserve_bytes=RESERVE,
        bind_runner=Mock(),
        max_batch_rows=1,
    )
    with pytest.raises(ValueError, match="file changed"):
        stage.inspect_rank(Replica(0, 2, 1), 0, None)


def test_same_shape_head_substitution_after_compilation(package):
    checkpoint = plan_muse(package, 2, 1)
    other, output = checkpoint.plan.ranks
    targets = {w.name: w for w in output.weights}
    first, second = (targets[f"heads.{k}.readout.weight"] for k in ("span", "verify"))
    assert first.shape == second.shape
    targets[first.name] = replace(first, copies=second.copies)
    targets[second.name] = replace(second, copies=first.copies)
    wrong = replace(output, weights=tuple(targets.values()))
    modified = replace(checkpoint.plan, ranks=(other, wrong))
    with pytest.raises(ValueError, match="shard plan changed"):
        stage_muse(
            replace(checkpoint, plan=modified),
            CPUBackend(),
            limits=(LIMIT, LIMIT),
            reserve_bytes=RESERVE,
            bind_runner=Mock(),
            max_batch_rows=1,
        )
