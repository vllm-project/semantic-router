"""GPU: a tree of segments in one static forward (``models/static_segments.py``) on random backbones at d3-edge's
dimensions (ROCm gfx942, gfx1201, gfx1151), through the native engine with its fused layers and graphs.

One forward must answer as the levels do within BF16 rounding, plain and looped, behind kept states and behind a
state of its own; a replayed graph must write the eager forward's bits; and keeping a state must change nothing.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from safetensors.torch import save_file  # noqa: E402
from vllm_srun.engines.native.engine import NativeEngine  # noqa: E402
from vllm_srun.engines.native.models.branch import PREFIX_BIDIR  # noqa: E402
from vllm_srun.families.decision3.family import CONV_VARIANT  # noqa: E402
from vllm_srun.plugins.base import (  # noqa: E402
    BackboneSpec,
    BranchAdapterSpec,
    BranchBatch,
    DtypePolicy,
    EngineOptions,
    ModelSpec,
    SegmentBatch,
)

from . import test_gpu_state_once as once  # noqa: E402

pytestmark = pytest.mark.gpu

LOOPS = {
    "plain": None,
    "looped": {"blocks": [[1, 4], [5, 8]], "steps": [0.5, 0.5], "scope": "all"},
}
RANK, ALPHA = 16, 32.0
ADAPTERS = ("first", "second")


def draw(length: int, seed: int) -> list[int]:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(10, 4000, (length,), generator=generator).tolist()


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """The random backbone's weights and two adapters over every projection of its layers."""
    accelerator, device = once._device()
    folder = tmp_path_factory.mktemp("static-segments")
    backbone = once.build(
        PREFIX_BIDIR, accelerator, device, fused=False, variants=False
    )
    weights = {
        name: value.cpu().contiguous()
        for name, value in backbone.state_dict().items()
        if not name.endswith("inv_freq")
    }
    save_file(weights, str(folder / "model.safetensors"))
    generator = torch.Generator().manual_seed(9)
    for adapter in ADAPTERS:
        factors = {}
        for name, layer in backbone.named_modules():
            if isinstance(layer, torch.nn.Linear):
                shapes = {
                    "lora_a": (RANK, layer.in_features),
                    "lora_b": (layer.out_features, RANK),
                }
                for part, shape in shapes.items():
                    factors[f"{name}.{part}"] = 0.01 * torch.randn(
                        shape, generator=generator
                    )
        save_file(factors, str(folder / f"{adapter}.safetensors"))
    return folder


def load(files, loop: str):
    accelerator, device = once._device()
    config = once.edge_config(PREFIX_BIDIR)
    if LOOPS[loop] is not None:
        config["recurrence"] = LOOPS[loop]
    adapters = {
        name: BranchAdapterSpec(files / f"{name}.safetensors", RANK, ALPHA, prefix="")
        for name in ADAPTERS
    }
    spec = ModelSpec(
        name="random",
        backbone=BackboneSpec(
            model_type="qwen3_5_text",
            config=config,
            weight_files=(files / "model.safetensors",),
            branch_adapters=adapters,
        ),
        dtype=DtypePolicy(
            weights="float32",
            autocast=None,
            gpu_weights="bfloat16",
            bf16_resident=False,
        ),
        max_input_tokens=8192,
        kernel_variants=CONV_VARIANT,
    )
    return NativeEngine().load(spec, accelerator, device, EngineOptions())


@pytest.fixture(scope="module", params=list(LOOPS))
def engine(files, request):
    loaded = load(files, request.param)
    yield loaded
    loaded.close()


CORE = BranchBatch([draw(700, 1)], [draw(60, 2), draw(45, 3)], [0, 0], keys=["state"])


def tree(own: int = 0) -> SegmentBatch:
    """Behind the kept state: a preamble with three branches, a one-token preamble with one, a branch; and, with
    ``own`` tokens, a state of its own on the first adapter with two branches."""
    ids = [CORE.states[0], draw(90, 4), draw(1, 5), draw(33, 6)]
    parents: list[int | None] = [None, 0, 0, 0]
    adapters: list[tuple[str, int] | None] = [None, ("second", 0), ("second", 0), None]
    ids += [draw(70, 7), draw(64, 8), draw(5, 9), draw(40, 10)]
    parents += [1, 1, 1, 2]
    adapters += [("second", 0)] * 4
    keys = ["state", *[None] * 7]
    if own:
        ids += [draw(own, 11), draw(50, 12), draw(66, 13)]
        parents += [None, 8, 8]
        adapters += [("first", 0)] * 3
        keys += [None] * 3
    reads = [(0, len(tokens) // 2, len(tokens) - 1) for tokens in ids]
    reads[0] = ()
    return SegmentBatch(ids, parents, reads, adapters, None, keys)


def flat(parts) -> torch.Tensor:
    return torch.cat([part.float() for part in parts if part.numel()])


@pytest.mark.parametrize("own", [0, 900], ids=["kept state", "and a state of its own"])
def test_one_forward_answers_as_the_levels_do(engine, own):
    engine.release(["state"])
    core = engine.branch(CORE)
    engine.static_trees = False
    levels = flat(engine.segments(tree(own)))
    engine.static_trees = True
    runs = [flat(engine.segments(tree(own))) for _ in range(4)]
    stats = engine.segment_graphs.stats
    assert stats["captures"] and stats["replays"] and not stats["failed"]
    # Eager, captured and replayed: the same layout and kernels, so the same bits.
    assert all(torch.equal(run, runs[0]) for run in runs[1:])
    gap = once.probabilities(runs[0]) - once.probabilities(levels)
    assert gap.abs().max() < once.BF16_TOLERANCE
    # The kept state's own questions answer the same bits whatever ran behind it.
    engine.release(["state"])
    assert torch.equal(engine.branch(CORE), core)


def test_graphs_of_several_shapes_share_their_memory(engine):
    """Trees behind states of several lengths in turn, each asked eagerly, captured and replayed after the others wrote
    their inputs and outputs in the same memory: the same bits every time."""
    engine.static_trees = True
    asked = []
    for number, length in enumerate((700, 90, 2100)):
        key = f"shared {number}"
        core = replace(CORE, states=[draw(length, 20 + number)], keys=[key])
        kept = engine.branch(core)
        shape = tree(300 * number)
        shape.ids[0], shape.keys[0] = core.states[0], key
        asked.append((core, kept, shape, flat(engine.segments(shape))))
    for _ in range(3):
        for core, kept, shape, want in asked:
            assert torch.equal(flat(engine.segments(shape)), want)
            engine.release(core.keys)
            assert torch.equal(engine.branch(core), kept)
    stats = engine.segment_graphs.stats
    assert stats["replays"] and not stats["failed"]
    assert not engine.branch_graphs.stats["failed"]
    engine.release([core.keys[0] for core, *_ in asked])


def test_a_clips_frames_attend_in_one_call(engine):
    """The vision tower's features of frames and images of several sizes: one variable-length call a block computes what a
    call a frame does."""
    from vllm_srun.engines.native.models.qwen3_5_vision import Qwen3_5VisionBackbone

    config = {
        "hidden_size": 288,
        "intermediate_size": 512,
        "num_heads": 4,
        "depth": 3,
        "patch_size": 16,
        "temporal_patch_size": 2,
        "in_channels": 3,
        "spatial_merge_size": 2,
        "out_hidden_size": 256,
        "num_position_embeddings": 48 * 48,
        "hidden_act": "gelu_pytorch_tanh",
        "rope_parameters": {"rope_type": "axial", "rope_theta": 10000.0},
    }
    torch.manual_seed(3)
    tower = Qwen3_5VisionBackbone(config).cuda()
    tower.kernels = engine.kernels
    grids = [(6, 18, 32), (1, 40, 26), (1, 12, 12)]
    pixels = torch.randn(sum(t * h * w for t, h, w in grids), 1536, device="cuda")
    exact = {}
    for dtype in (torch.float32, torch.bfloat16):
        tower = tower.to(dtype)
        with torch.inference_mode():
            alone = tower(pixels, grids).float()
            together = tower(pixels, grids, packed=True).float()
        far = (together - alone).norm(dim=-1) / alone.norm(dim=-1)
        exact[dtype] = far.max().item()
    assert exact[torch.float32] < 1e-3
    assert exact[torch.bfloat16] < 0.02


def test_the_update_kernels_add_what_the_products_do():
    """``accel/triton_lora.py`` against the adapter's formula in PyTorch: the same rows, BF16 rounding apart."""
    once._device()
    from vllm_srun.accel.triton_lora import TILE, add_update, take_rows

    generator = torch.Generator(device="cuda").manual_seed(3)

    def random(*shape, scale=1.0, dtype=torch.float32):
        drawn = torch.randn(shape, device="cuda", generator=generator)
        return (scale * drawn).to(dtype)

    x, y = (random(500, n, dtype=torch.bfloat16) for n in (1024, 3000))
    a, b = random(2, RANK, 1024, scale=0.02), random(2, 3000, RANK, scale=0.02)
    listed = torch.full((3 * TILE,), -1, dtype=torch.int64, device="cuda")
    listed[:40] = torch.arange(100, 140)
    listed[2 * TILE : 2 * TILE + 7] = torch.arange(300, 307)
    slots = torch.tensor([1, 1, 0], device="cuda")
    taken = take_rows(x, listed)
    real = listed >= 0
    assert torch.equal(taken[real], x[listed[real]].float()) and not taken[~real].any()
    per_row = slots.repeat_interleave(TILE)
    h = torch.einsum("lc,lrc->lr", taken, a[per_row])
    want = y.clone()
    update = torch.einsum("lr,lor->lo", h, b[per_row]).to(torch.bfloat16)
    want[listed[real]] += update[real]
    got = y.clone()
    add_update(got, h, b, listed, slots)
    untouched = torch.ones(500, dtype=torch.bool, device="cuda")
    untouched[listed[real]] = False
    assert torch.equal(got[untouched], y[untouched])
    changed = got[~untouched] != want[~untouched]
    assert (
        changed.float().mean() < 0.01
    )  # an FP32 sum in another order rarely rounds to another BF16 value
    assert (got.float() - want.float()).abs().max() < 0.05
