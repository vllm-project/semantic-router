"""Images on a MOBIUS package on Qwen3.5: the base's tower as a pack of its own, and box questions behind the core's read."""

from __future__ import annotations

import base64
import io
import json
import shutil
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer
from vllm_srun.config import ModelConfig, ServeConfig
from vllm_srun.families.decision3 import images as qwen
from vllm_srun.families.mobius import qwen_layout as layout
from vllm_srun.families.mobius.qwen_images import Zoom
from vllm_srun.plugins.base import SurfaceRequest
from vllm_srun.plugins.decisions import SURFACE
from vllm_srun.runtime import Runtime
from vllm_srun.testing.mobius import write_qwen_fixture, write_segment_extensions

from .test_mobius_images import mp4, pdf, png
from .test_mobius_qwen import LOOPS, batches, call, close

CORE = {
    "what": {
        "type": "choice",
        "instructions": "What is shown?",
        "criteria": {"cat": None, "dog": None},
    },
    "outdoor": {"type": "noul", "instructions": "Is it outdoors?"},
}
BOXES = {
    "left": {"type": "box", "instructions": "the cat on the left"},
    "right": {"type": "box", "instructions": "the dog"},
}
# The 65,536 pixels at least that the base reads, its sides multiples of 32 already: 4 x 16 tokens.
SIZE, TOKENS = (512, 128), 64


def picture(seed: int) -> dict:
    return {"type": "image", "data_base64": png(seed, *SIZE)}


def start(package: Path) -> Runtime:
    runtime = Runtime(
        ServeConfig(models=(ModelConfig(model=str(package), device="cpu"),))
    )
    runtime.start(background=False)
    return runtime


@pytest.fixture(scope="module")
def runtime(tmp_path_factory):
    root = tmp_path_factory.mktemp("qwen-images") / "pictures"
    write_qwen_fixture(root, LOOPS["all"], vision=True)
    write_segment_extensions(root, ("box", "verify", "extract", "track"))
    runtime = start(root)
    yield runtime
    runtime.stop()


def body(questions: dict, seed: int = 1, **more) -> dict:
    state = {"photo": "<0>", "answer": "A cat.", "context": "Two animals."}
    return {
        "state": state,
        "assets": {"<0>": picture(seed)},
        "questions": questions,
        **more,
    }


def test_an_image_stands_in_front_of_the_state_as_the_layout_writes_it(
    runtime, monkeypatch
) -> None:
    model = runtime.lookup(None).model
    branched, _ = batches(model, monkeypatch)
    answers = call(runtime, body(CORE))["answers"]
    (batch,) = branched
    text = model.encoder.layout
    state = '{"photo": "[image 1]", "answer": "A cat.", "context": "Two animals."}'
    want = text(state, list(CORE.values()), [TOKENS])
    assert batch.states == [want.state] and batch.blocks == want.blocks
    (inputs,) = batch.media
    assert inputs.grids == [(1, 8, 32)]
    assert batch.states[0].count(inputs.token_id) == TOKENS
    # Another picture, the same text: other answers.
    other = call(runtime, body(CORE, seed=2))["answers"]
    assert not close(other, answers, 1e-4)


def test_the_processor_is_the_bases_own(runtime) -> None:
    """Decision 3's arithmetic, at the base's pixel range instead of Decision 3's."""
    settings = runtime.lookup(None).model.images.settings
    assert (settings.min_pixels, settings.max_pixels) == (65_536, 16_777_216)
    assert settings == qwen.ProcessorSettings(
        16, 2, 2, (0.5,) * 3, (0.5,) * 3, 1 / 255, 65_536, 16_777_216
    )


def test_pixels_travel_as_levels_of_the_values_decision_3_computes(runtime) -> None:
    """Images of several sizes, some alike, one enlarged: the rows are uint8, and their levels its FP32 values."""
    processor = runtime.lookup(None).model.images
    sizes = [(640, 480), (640, 480), (300, 121), (512, 128)]
    images = [
        Image.open(io.BytesIO(base64.b64decode(png(seed, *size))))
        for seed, size in enumerate(sizes)
    ]
    zooms = [Zoom(), Zoom(), Zoom(1_600_000), Zoom()]
    rows, grids = processor(images, zooms)
    assert rows.dtype == torch.uint8
    want = []
    for image, zoom in zip(images, zooms, strict=True):
        least = max(processor.settings.min_pixels, zoom.least(*image.size))
        settings = replace(processor.settings, min_pixels=least)
        want.append(qwen.preprocess(image.convert("RGB"), "", settings))
    assert grids == [one.grid for one in want]
    values = torch.cat([one.pixel_values for one in want])
    assert torch.equal(processor.levels[rows.int()], values)
    # Two equal frames are the image they show.
    pair, _ = processor.moments([images[0], images[0]])
    assert torch.equal(pair, processor(images[:1])[0])


def test_boxes_continue_from_the_cores_own_read_of_the_image(
    runtime, monkeypatch
) -> None:
    model = runtime.lookup(None).model
    alone = call(runtime, body(CORE))["answers"]
    branched, segmented = batches(model, monkeypatch)
    mixed = call(runtime, body({**CORE, **BOXES}))["answers"]
    assert {k: mixed[k] for k in CORE} == alone
    (core,), (tree,) = branched, segmented
    assert core.keys == tree.keys[:1] and core.keys[0] is not None
    assert tree.parents == [None, 0, 0] and tree.adapters[0] is None
    assert [len(reads) for reads in tree.reads] == [0, 4, 4]
    for name in BOXES:
        box = mixed[name]["box"]
        assert 0 <= box["left"] <= box["right"] <= 1
        assert 0 <= box["top"] <= box["bottom"] <= 1
    # Without a core question a box reads the image itself, with no header and no adapter on the state.
    branched.clear(), segmented.clear()
    call(runtime, body(BOXES))
    assert not branched and segmented[0].parents == [None, 0, 0]
    assert segmented[0].adapters[0] is None and segmented[0].media[0] is not None


def test_a_state_that_is_only_an_image_says_so(runtime, monkeypatch) -> None:
    model = runtime.lookup(None).model
    branched, segmented = batches(model, monkeypatch)
    sent = {**body({**CORE, "left": BOXES["left"]}), "state": "<0>"}
    call(runtime, sent)
    want = model.encoder.layout("[image 1]", list(CORE.values()), [TOKENS])
    assert branched[0].states == [want.state] == segmented[0].ids[:1]


def test_small_images_are_enlarged_where_the_package_says_so(
    runtime, tmp_path, monkeypatch
) -> None:
    """A box package may ask for larger images than the core reads: it then reads the image itself. Where the core
    reads every image at that size, one read serves both."""
    package = tmp_path / "enlarged"
    shutil.copytree(runtime.lookup(None).config.model, package)
    path = package / "extensions" / "box" / "extension.json"
    spec = json.loads(path.read_text())
    spec["design"]["min_pixels"] = 4 * SIZE[0] * SIZE[1]
    path.write_text(json.dumps(spec))
    asked = body({**CORE, "left": BOXES["left"]})
    alone = call(runtime, body(CORE))["answers"]
    apart = start(package)
    try:
        branched, segmented = batches(apart.lookup(None).model, monkeypatch)
        answers = call(apart, asked)["answers"]
        assert {name: answers[name] for name in CORE} == alone
        assert branched[0].media[0].grids == [(1, 8, 32)]
        assert segmented[0].media[0].grids == [(1, 16, 64)]
        assert segmented[0].keys[0] is None
        # A caller's own cap bounds the enlargement too.
        branched.clear(), segmented.clear()
        call(apart, {**asked, "options": {"max_image_pixels": SIZE[0] * SIZE[1]}})
        assert branched[0].media[0].grids == segmented[0].media[0].grids == [(1, 8, 32)]
    finally:
        apart.stop()
    path = package / "decision_config.json"
    decision = {
        **json.loads(path.read_text()),
        "image_min_pixels": 4 * SIZE[0] * SIZE[1],
    }
    path.write_text(json.dumps(decision))
    shared = start(package)
    try:
        branched, segmented = batches(shared.lookup(None).model, monkeypatch)
        answers = call(shared, asked)["answers"]
        assert branched[0].media[0].grids == [(1, 16, 64)]
        assert segmented[0].keys[0] == branched[0].keys[0] is not None
        assert {name: answers[name] for name in CORE} == call(shared, body(CORE))[
            "answers"
        ]
        branched.clear(), segmented.clear()
        capped = {**asked, "options": {"max_image_pixels": SIZE[0] * SIZE[1]}}
        assert {k: call(shared, capped)["answers"][k] for k in CORE} == alone
        assert branched[0].media[0].grids == [(1, 8, 32)]
    finally:
        shared.stop()


def test_text_types_read_the_states_text_and_no_image(runtime, monkeypatch) -> None:
    model = runtime.lookup(None).model
    _, segmented = batches(model, monkeypatch)
    asked = {
        **CORE,
        "when": {
            "type": "extract",
            "instructions": "How many animals?",
            "value": "number",
        },
    }
    answers = call(runtime, body(asked))["answers"]
    assert "error" not in answers["when"]
    (tree,) = segmented
    image = model.encoder.layout.added[str(layout.IMAGE)]
    assert not any(image in ids for ids in tree.ids) and tree.media is None


def test_a_verify_judges_a_part_beside_a_picture_and_against_a_pdf(
    runtime, monkeypatch
) -> None:
    """The state keeps its parts: the judged one stands in the preamble, the PDF's text in the evidence."""
    pytest.importorskip("pypdfium2")
    model = runtime.lookup(None).model
    _, segmented = batches(model, monkeypatch)
    decode = Tokenizer.from_file(
        str(Path(runtime.lookup(None).config.model) / "tokenizer.json")
    ).decode
    asked = {"judged": {"type": "verify"}}
    roles = {"answer": "answer", "context": "context"}
    beside = call(runtime, body({**CORE, **asked}, roles=roles))["answers"]["judged"]
    invoice = {"type": "pdf", "data_base64": pdf("Invoice 42"), "read": "text"}
    against = call(
        runtime,
        {
            "state": {"context": "<0>", "answer": "It is invoice 42."},
            "assets": {"<0>": invoice},
            "questions": asked,
            "roles": roles,
        },
    )["answers"]["judged"]
    assert "error" not in beside and "error" not in against
    picture_tree, pdf_tree = segmented
    assert "A cat." in decode(picture_tree.ids[1])
    assert "invoice 42" in decode(pdf_tree.ids[1])
    assert "Invoice 42" in decode(pdf_tree.ids[0])


def test_a_package_without_the_pack_loads_no_tower(tmp_path) -> None:
    runtime = start(write_qwen_fixture(tmp_path / "text"))
    try:
        served = runtime.lookup(None)
        assert served.model.info.modalities == ("text",)
        assert served.model.engine_model.towers == {}
        with pytest.raises(AssertionError, match="reads no images"):
            call(runtime, body(CORE))
    finally:
        runtime.stop()


def test_the_tower_adds_its_weights_only(runtime, tmp_path) -> None:
    text = start(write_qwen_fixture(tmp_path / "text"))
    try:
        engine, plain = (r.lookup(None).model.engine_model for r in (runtime, text))
        tower = sum(p.numel() for p in engine.towers["vision"].parameters())
        assert engine.parameter_count() == plain.parameter_count() + tower
        assert torch.equal(
            engine.backbone.embed_tokens.weight, plain.backbone.embed_tokens.weight
        )
    finally:
        text.stop()


def video_body(clip: str, questions: dict, **state) -> dict:
    asset = {"type": "video", "data_base64": clip}
    return {
        "state": {"clip": "<0>", **state} if state else "<0>",
        "assets": {"<0>": asset},
        "questions": questions,
    }


def test_a_track_reads_a_window_once_and_every_moment_in_one_block(
    runtime, tmp_path, monkeypatch
) -> None:
    """Two seconds at two frames a second are two moments; both targets branch from the same window."""
    model = runtime.lookup(None).model
    branched, segmented = batches(model, monkeypatch)
    asked = {
        "cat": {"type": "track", "instructions": "the cat"},
        "dog": {"type": "track", "instructions": "the dog"},
    }
    clip = mp4(tmp_path / "clip.mp4")
    answers = call(runtime, video_body(clip, asked))["answers"]
    assert not branched
    (tree,) = segmented
    assert tree.parents == [None, 0, 0]
    assert [len(reads) for reads in tree.reads] == [0, 10, 10]
    (window, *_) = tree.media
    assert window.token_id == model.encoder.video_token() != model.image_token
    assert len(window.grids) == 2
    package = Path(runtime.lookup(None).config.model)
    decode = partial(
        Tokenizer.from_file(str(package / "tokenizer.json")).decode,
        skip_special_tokens=False,
    )
    count = window.grids[0][1] * window.grids[0][2] // 4
    pair = "<|vision_start|>" + "<|video_pad|>" * count + "<|vision_end|>"
    front = f"<0.2 seconds>{pair}<1.2 seconds>{pair}State:\n(empty)"
    assert decode(tree.ids[0]).replace(" ", "").endswith(front.replace(" ", ""))
    for name in asked:
        track = answers[name]["track"]
        assert [moment["time"] for moment in track] == [0.25, 1.25]
        assert all(0 <= moment["visible"] <= 1 for moment in track)
        assert all(m["box"]["left"] <= m["box"]["right"] for m in track)
    # What else the state says stays in it, without the key that names the video.
    segmented.clear()
    call(runtime, video_body(clip, {"cat": asked["cat"]}, note="A yard."))
    assert decode(segmented[0].ids[0]).endswith('State:\n{"note": "A yard."}')
    # A box at a time of the video reads its nearest moment through the same package.
    segmented.clear()
    at = {"type": "box", "instructions": "the cat", "at": 1.1}
    box = call(runtime, video_body(clip, {"box": at}))["answers"]["box"]
    assert box["time"] == 1.25 and "visible" in box
    assert [len(reads) for reads in segmented[0].reads] == [0, 5]
    # Twice the rate: twice the frames, twice the moments.
    segmented.clear()
    call(runtime, video_body(clip, {"cat": {**asked["cat"], "rate": 2}}))
    assert len(segmented[0].media[0].grids) == 4


def test_images_and_videos_answer_alike_in_the_static_layout(
    runtime, tmp_path, monkeypatch
) -> None:
    """The layout whose graphs a GPU replays, a segment at a time here: the same answers from one forward for the core
    and one for everything behind it, whether or not other questions share the request.
    """
    model = runtime.lookup(None).model
    engine = model.engine_model
    track = {"cat": {"type": "track", "instructions": "the cat"}}
    clip = mp4(tmp_path / "clip.mp4")
    text = {
        "judged": {"type": "verify"},
        "name": {"type": "extract", "instructions": "Which animal?"},
    }
    roles = {"answer": "answer", "context": "context"}
    asked = [
        body(CORE),
        body({**CORE, **BOXES}),
        body(BOXES),
        body({**CORE, **BOXES, **text}, roles=roles),
        video_body(clip, track),
    ]
    want = [call(runtime, one)["answers"] for one in asked]
    monkeypatch.setattr(engine, "static_branches", lambda: True)
    monkeypatch.setattr(engine, "static_trees", True, raising=False)
    levels = []
    monkeypatch.setattr(
        engine, "_segments_by_level", lambda *batch: levels.append(batch)
    )
    placed, tracked = engine._placed, []

    def seen(*args):
        tracked.append(not torch.is_inference_mode_enabled())
        return placed(*args)

    monkeypatch.setattr(engine, "_placed", seen)
    got = [call(runtime, one)["answers"] for one in asked]
    # The tower runs as every other forward does, in inference mode.
    assert tracked and not any(tracked)
    assert not levels
    assert all(close(g, w, 1e-3) for g, w in zip(got, want, strict=True))
    assert all({k: got[i][k] for k in CORE} == got[0] for i in (1, 3))


@pytest.mark.parametrize("layout", ["exact", "static"])
def test_pictures_and_clips_of_several_requests_share_a_forward(
    runtime, tmp_path, monkeypatch, layout
) -> None:
    """A picture and a clip's frames stand at placeholders of their own token: each request answers from its own media,
    whichever comes first, as it does alone."""
    model = runtime.lookup(None).model
    if layout == "static":
        monkeypatch.setattr(model.engine_model, "static_branches", lambda: True)
        monkeypatch.setattr(model.engine_model, "static_trees", True, raising=False)
    clip = mp4(tmp_path / "clip.mp4")
    asked = [
        video_body(clip, {"cat": {"type": "track", "instructions": "the cat"}}),
        body(BOXES, seed=2),
        body({**CORE, **BOXES}, seed=3),
    ]

    def items(one: dict) -> list:
        request = SurfaceRequest(SURFACE, one, None, False, 0.0)
        return model.plan_surface(SURFACE, request).items

    alone = [model.run(items(one)) for one in asked]
    for order in ([0, 1, 2], [2, 1, 0]):
        plans = [items(asked[k]) for k in order]
        reads = iter(model.run([item for plan in plans for item in plan]))
        for k, plan in zip(order, plans, strict=True):
            for got, want in zip((next(reads) for _ in plan), alone[k], strict=True):
                pairs = zip(got, want, strict=True)
                assert all(
                    torch.allclose(*map(torch.as_tensor, p), atol=1e-3) for p in pairs
                )


def test_a_video_is_not_read_for_the_core_unless_a_core_question_asks(
    runtime, tmp_path, monkeypatch
) -> None:
    model = runtime.lookup(None).model
    prepared = []
    patches = model._patches
    monkeypatch.setattr(
        model, "_patches", lambda *of: (prepared.append(of), patches(*of))[1]
    )
    clip = mp4(tmp_path / "clip.mp4")
    track = {"cat": {"type": "track", "instructions": "the cat"}}
    call(runtime, video_body(clip, track))
    assert not prepared
    call(runtime, video_body(clip, {**CORE, **track}))
    assert len(prepared) == 1
