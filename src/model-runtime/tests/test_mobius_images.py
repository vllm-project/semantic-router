"""The mobius family reads images: a tiny package with a vision pack, on the CPU."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from vllm_srun.config import ModelConfig, ServeConfig
from vllm_srun.errors import PackageError
from vllm_srun.families.mobius import family, images, mobius_media
from vllm_srun.families.mobius.images import lanczos_available
from vllm_srun.families.mobius.prompt import BOS, IMAGE, IMAGE_END, IMAGE_START
from vllm_srun.plugins.base import SurfaceRequest
from vllm_srun.plugins.decisions import SURFACE
from vllm_srun.runtime import Runtime
from vllm_srun.testing.mobius import write_fixture

pytestmark = pytest.mark.skipif(
    not lanczos_available(),
    reason="the mobius family reads images with PyTorch 2.12 or later",
)

QUESTIONS = {
    "what": {
        "type": "choice",
        "instructions": "What does the picture show?",
        "criteria": {"cat": None, "dog": None, "car": "a vehicle"},
    },
    "outdoor": {"type": "noul", "instructions": "Is it outdoors?"},
}
# A 20 x 12 image reads as a 6 x 10 patch grid under the tiny processor's cap: 15 soft tokens.
TOKENS = 15


def pdf(text: str) -> str:
    """A one-page PDF (200 x 100 points) whose text layer is ``text`` in Helvetica, as base64."""
    stream = f"BT /F1 18 Tf 20 40 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R"
        b" /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return base64.b64encode(bytes(out)).decode()


def mp4(path: Path, frames: int = 8, fps: int = 4) -> str:
    """A ``frames / fps``-second MP4 of flat grey frames that brighten, as base64."""
    cv2 = pytest.importorskip("cv2")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (32, 24))
    for index in range(frames):
        writer.write(np.full((24, 32, 3), 30 * index, dtype=np.uint8))
    writer.release()
    return base64.b64encode(path.read_bytes()).decode()


def png(seed: int, width: int = 20, height: int = 12) -> str:
    generator = torch.Generator().manual_seed(seed)
    pixels = torch.randint(
        0, 256, (height, width, 3), dtype=torch.uint8, generator=generator
    )
    buffer = io.BytesIO()
    Image.fromarray(pixels.numpy(), "RGB").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def assets(*seeds: int) -> dict[str, Any]:
    return {
        f"<{index}>": {"type": "image", "data_base64": png(seed)}
        for index, seed in enumerate(seeds)
    }


@pytest.fixture(scope="module")
def runtime(tmp_path_factory: pytest.TempPathFactory):
    package = write_fixture(
        tmp_path_factory.mktemp("mobius") / "mobius-vision", vision=True
    )
    runtime = Runtime(
        ServeConfig(models=(ModelConfig(model=str(package), device="cpu"),))
    )
    runtime.start(background=False)
    yield runtime
    runtime.stop()


def call(runtime: Runtime, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    return asyncio.run(runtime.call("decisions", body))


def first_row(runtime: Runtime, body: dict[str, Any]) -> list[int]:
    model = runtime.lookup(None).model
    request = SurfaceRequest(SURFACE, body, None, False, 0.0)
    return list(model.plan_surface(SURFACE, request).items[0].ids)


def close(mine: dict[str, Any], other: dict[str, Any]) -> bool:
    if mine.get("choice") != other.get("choice"):
        return False
    if "noul" in mine:
        return math.isclose(mine["noul"], other["noul"], abs_tol=1e-5)
    return all(
        math.isclose(p, other["probabilities"][key], abs_tol=1e-5)
        for key, p in mine["probabilities"].items()
    )


def test_images_lead_the_state_as_the_processor_expands_them(
    runtime: Runtime,
) -> None:
    tokenizer = runtime.lookup(None).model.encoder.tokenizer
    bos, image, start, end = (
        tokenizer.token_to_id(token) for token in (BOS, IMAGE, IMAGE_START, IMAGE_END)
    )
    ids = first_row(
        runtime, {"state": "<0> <1>", "questions": QUESTIONS, "assets": assets(1, 2)}
    )
    # The release's processor call adds a second <|begin_of_text|> in front of the template's.
    assert ids[:2] == [bos, bos]
    assert ids.count(start) == ids.count(end) == 2
    assert ids.count(image) == 2 * TOKENS
    # A state of image placeholders only reads as the empty object; any other text keeps its labels.
    assert "[image" not in tokenizer.decode(ids, skip_special_tokens=False)
    labelled = first_row(
        runtime,
        {"state": "Look at <0> please.", "questions": QUESTIONS, "assets": assets(1)},
    )
    assert "[image 1]" in tokenizer.decode(labelled, skip_special_tokens=False)


def test_answers_read_the_image(runtime: Runtime) -> None:
    body = {"state": "<0>", "questions": QUESTIONS, "assets": assets(1)}
    status, one = call(runtime, body)
    _, again = call(runtime, body)
    _, other = call(runtime, dict(body, assets=assets(3)))
    assert status == 200 and one["answers"] == again["answers"]
    assert set(one["answers"]) == set(QUESTIONS)
    assert (
        one["answers"]["what"]["probabilities"]
        != other["answers"]["what"]["probabilities"]
    )


def test_a_request_lowers_the_size_its_images_are_read_at(runtime: Runtime) -> None:
    """``options.max_image_pixels`` reads a picture as one its caller has shrunk; a value out of range and an option
    the model does not read are refused."""

    def body(picture: str, **options: Any) -> dict[str, Any]:
        asset = {"type": "image", "data_base64": picture}
        return {
            "state": "<0>",
            "questions": QUESTIONS,
            "assets": {"<0>": asset},
            "options": options,
        }

    large = png(1, 200, 120)
    with Image.open(io.BytesIO(base64.b64decode(large))) as image:
        buffer = io.BytesIO()
        mobius_media.cap(image, 3136, "PNG").save(buffer, format="PNG")
    shrunk = base64.b64encode(buffer.getvalue()).decode()
    status, lowered = call(runtime, body(large, max_image_pixels=3136))
    assert status == 200, lowered
    assert lowered["answers"] == call(runtime, body(shrunk))[1]["answers"]
    assert lowered["answers"] != call(runtime, body(large))[1]["answers"]
    for options in ({"max_image_pixels": 100}, {"max_image_pixel": 3136}):
        status, refused = call(runtime, body(large, **options))
        assert status == 400 and "max_image_pixels" in refused["error"]["message"]


def test_states_with_equal_text_and_other_images_stay_apart(runtime: Runtime) -> None:
    """Two entries whose text and token IDs are equal but whose images differ are two states in one forward."""
    shared = assets(1, 2)
    entries = {
        "a": {"state": "<0> <1>", "questions": QUESTIONS},
        "b": {"state": "<1> <0>", "questions": QUESTIONS},
    }
    status, batch = call(runtime, {"states": entries, "assets": shared})
    assert status == 200
    for name, entry in entries.items():
        _, alone = call(runtime, dict(entry, assets=shared))
        for qid, answer in alone["answers"].items():
            assert close(batch["states"][name]["answers"][qid], answer), (name, qid)
    assert (
        batch["states"]["a"]["answers"]["what"]["probabilities"]
        != batch["states"]["b"]["answers"]["what"]["probabilities"]
    )


def test_a_pdf_reads_its_pages_and_its_text(runtime: Runtime) -> None:
    pytest.importorskip("pypdfium2")
    tokenizer = runtime.lookup(None).model.encoder.tokenizer
    start = tokenizer.token_to_id(IMAGE_START)
    asset = {"type": "pdf", "data_base64": pdf("Invoice 42")}
    body = {"state": "<doc>", "questions": QUESTIONS, "assets": {"<doc>": asset}}
    ids = first_row(runtime, body)
    text = tokenizer.decode(ids, skip_special_tokens=False)
    # The page is an image in front of the state, and its text layer takes the placeholder's place.
    assert ids.count(start) == 1
    assert "[Page 1 of 1]" in text and "Invoice 42" in text
    status, answered = call(runtime, body)
    assert status == 200 and set(answered["answers"]) == set(QUESTIONS)
    only_text = {"<doc>": dict(asset, read="text")}
    ids = first_row(runtime, dict(body, assets=only_text))
    assert ids.count(start) == 0
    assert "Invoice 42" in tokenizer.decode(ids, skip_special_tokens=False)


def test_a_video_reads_its_frames_and_its_line(
    runtime: Runtime, tmp_path: Path
) -> None:
    tokenizer = runtime.lookup(None).model.encoder.tokenizer
    start = tokenizer.token_to_id(IMAGE_START)
    # Two seconds at 4 frames a second, read at 2 a second: 4 frames, the video's format left to its bytes.
    asset = {"type": "video", "data_base64": mp4(tmp_path / "clip.mp4")}
    body = {
        "state": "A clip: <clip>",
        "questions": QUESTIONS,
        "assets": {"<clip>": asset},
    }
    ids = first_row(runtime, body)
    assert ids.count(start) == 4
    assert "Video: images 1 to 4 are its frames in order, 2 per second" in (
        tokenizer.decode(ids, skip_special_tokens=False)
    )
    status, answered = call(runtime, body)
    assert status == 200 and set(answered["answers"]) == set(QUESTIONS)


def test_front_images_and_videos_read_as_the_router_places_them(
    runtime: Runtime, tmp_path: Path
) -> None:
    """A request's images, then its videos, are assets in front of its state, named past its own assets."""
    clip = mp4(tmp_path / "clip.mp4")
    own = {"⟦vsr-image-1⟧": {"type": "image", "data_base64": png(2)}}
    front = {
        "state": "Compare ⟦vsr-image-1⟧ with these.",
        "questions": QUESTIONS,
        "assets": own,
        "images": [f"data:image/png;base64,{png(1)}"],
        "videos": [f"data:video/mp4;base64,{clip}"],
    }
    placed = {
        "state": ["⟦vsr-image-2⟧", "⟦vsr-video-1⟧", front["state"]],
        "questions": QUESTIONS,
        "assets": {
            **own,
            "⟦vsr-image-2⟧": {"type": "image", "format": "png", "data_base64": png(1)},
            "⟦vsr-video-1⟧": {"type": "video", "format": "mp4", "data_base64": clip},
        },
    }
    assert first_row(runtime, front) == first_row(runtime, placed)
    status, answered = call(runtime, front)
    _, again = call(runtime, placed)
    assert status == 200 and answered["answers"] == again["answers"]
    status, refused = call(runtime, dict(front, images=["data:image/gif;base64,R0lG"]))
    assert status == 400 and "image_format" in json.dumps(refused)


def test_the_card_lists_images(runtime: Runtime) -> None:
    info = runtime.lookup(None).model.info
    assert "image" in info.modalities and info.image_placements == ("state",)


@pytest.mark.parametrize("missing", [0, 1])
def test_without_lanczos_the_model_loads_its_text_and_still_counts_its_weights(
    runtime: Runtime,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    missing: int,
) -> None:
    package = runtime.lookup(None).config.model
    pinned = runtime.lookup(None).model.info.parameters + missing
    verify = family.MobiusFamily.verify
    monkeypatch.setattr(
        family.MobiusFamily,
        "verify",
        lambda *args, **kwargs: replace(
            verify(*args, **kwargs), loaded_parameters=pinned
        ),
    )
    monkeypatch.setattr(images, "lanczos_available", lambda: False)
    text = Runtime(ServeConfig(models=(ModelConfig(model=package, device="cpu"),)))
    if missing:
        with pytest.raises(PackageError, match="without its vision tower"):
            text.start(background=False)
        return
    text.start(background=False)
    try:
        body = {"state": "The cat sat.", "questions": QUESTIONS}
        status, answered = call(text, body)
        assert status == 200
        assert answered["answers"] == call(runtime, body)[1]["answers"]
        assert call(text, dict(body, assets=assets(1)))[0] == 400
        assert text.lookup(None).model.info.modalities == ("text",)
        assert "reads no images" in caplog.text
    finally:
        text.stop()
