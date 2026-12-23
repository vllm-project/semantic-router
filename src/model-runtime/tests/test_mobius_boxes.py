"""Box and track packages on the mobius family: the vendored release code, box rows and their edges, answers."""

from __future__ import annotations

import ast
import asyncio
import base64
import hashlib
import io
import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from vllm_srun.accel.cpu import on_device_thread
from vllm_srun.config import ModelConfig, ServeConfig
from vllm_srun.families.mobius import mobius_box_release, mobius_boxes, mobius_media
from vllm_srun.families.mobius.images import lanczos_available
from vllm_srun.plugins.base import SurfaceRequest
from vllm_srun.plugins.decisions import SURFACE
from vllm_srun.runtime import Runtime
from vllm_srun.testing.mobius import write_extensions, write_fixture

pytestmark = pytest.mark.skipif(
    not lanczos_available(),
    reason="the mobius family reads images with PyTorch 2.12 or later",
)

# The release's remote code at vllm-sr/mobius-1@ab55407e: two files whole, and each definition copied from the others.
VENDORED_FILES = {
    "mobius_boxes.py": "69998399f46b74bf2c4e54133b414a757c802ba0db4c2aff5b7c3e8d58eecbc5",
    "mobius_ordinal.py": "7bbfa86936d7e93b1ff6317d2b3b065cf4c7e60c8295b04dbcf57a3ec0ad58be",
}
VENDORED_DEFINITIONS = {
    "EXTS": "2c3d7f605d9fec9db0d9c5f3febdae393a61b466d94a13aa87ea5e153e17aa2e",
    "RATES": "2cb38c52b987791900be541a9e2d7f0aa4243f9359848c82c2cab3563292211c",
    "WINDOW_FRAMES": "e976ac073c58e4ab90929e15308d436156c2ff6103f4d6ef25688ee14e74505e",
    "PAIR": "010bba1b238630d9707ba62c25fd09f53077bc130ff94ddd4f4dacf00cb960f9",
    "BOX_PIXELS": "d14e43f59182d0d1f5b9f636d2f1a1db01ac820edb59693cc1c2d4213f63bfc7",
    "FRAME_PIXELS": "f7b84a7e3479cafae6d8b6b266afd2e6f9731f3855814300ce466650d216f8be",
    "PRESENT_CRITERIA": "95329acd060d35d9c7bc5f2ba53f44a120a5e7a1ec4d83ffc054a3db10086af3",
    "clock": "063f6c33d638290eb569d75551ffbf9aea6e440cc75bc84e6c1f91ed090ae394",
    "windows": "f9e8d71efa216e090ce5fbd9280136fb0331217b40ee0d58bec433ea9909e0a5",
    "pad_pairs": "4a62d07a0bc112dbfc899ca87bc2fbb418c116e580b44ce48b5f7fb0c51d1450",
    "video_line": "5198e5a1a5de68590a07bb9d03e40f8cbe8b9797a1d3799a41376c598d0a8421",
    "video_state": "15384516eed2c7463aa60c695df3fdbf7b67c84bd12896a46d4cc41557d8ac5d",
    "moments": "68a535c6f3bd15ea70c6c12267c246dd0c7553736ecacdbe485aa31ca5114fba",
    "moment_text": "3b14da9703915539f0933d2415c9b57c5af24dd2a52eb6c2143586cc26b89893",
    "box_question": "2214256752cfefd91633286a7687f3a927cb8205e7ad33b2bae8fc41204ec29c",
    "presence_question": "078a569b1499d60cb1bf55ca99be598256cc1bfd7478b4bfe69512177b9dfdd9",
    "branches": "6b32454fcdb22bb295fdd467486972ba1d83b087462b7eea26fe224c2b239455",
    "BoxRequest": "ae7f4ff8b385a6227fda4d61072452f35d7930b6d54791f0e522c94bb3cf6419",
    "cap_image": "afc4351aa5de6bace0a29c6459c78b65c1fd67769885543209f1acb1de556e88",
    "knots_of": "41dae3db493a0cdf0b4f476aafecf4e0426301b74e468469861728affc3db74d",
    "decide": "d2faf5f8cde92f0a869b905ee3a5cd6d6c9a6db37599da2ce131909098cc3502",
    # modeling_mobius.py at 76755262, the six-extension release, which reads a box at a time of a video through track.
    "VIDEO_LINE": "819fe9d39fd29e7d85ff5a976f2431a403ee1c683f1d5d7081fdc599f87fb258",
}
CORE = {
    "what": {
        "type": "choice",
        "instructions": "What does the picture show?",
        "criteria": {"cat": None, "dog": None, "car": "a vehicle"},
    },
    "outdoor": {"type": "noul", "instructions": "Is it outdoors?"},
}
BOXES = {
    "save": {"type": "box", "instructions": "The button that saves the document"},
    "close": {"type": "box", "instructions": "The button that closes it"},
}


def png(seed: int, width: int = 40, height: int = 24) -> str:
    generator = torch.Generator().manual_seed(seed)
    pixels = torch.randint(
        0, 256, (height, width, 3), dtype=torch.uint8, generator=generator
    )
    buffer = io.BytesIO()
    Image.fromarray(pixels.numpy(), "RGB").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def mp4(path: Path, frames: int, fps: int = 4) -> str:
    """A ``frames / fps``-second MP4 of 32 x 24 frames whose grey level changes, as base64."""
    cv2 = pytest.importorskip("cv2")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (32, 24))
    for index in range(frames):
        writer.write(np.full((24, 32, 3), (37 * index) % 256, dtype=np.uint8))
    writer.release()
    return base64.b64encode(path.read_bytes()).decode()


def image_body(questions: dict[str, Any]) -> dict[str, Any]:
    return {
        "state": "A dialog on the screen: <screen>",
        "questions": questions,
        "assets": {"<screen>": {"type": "image", "data_base64": png(1)}},
    }


def video_body(path: Path, questions: dict[str, Any], frames: int) -> dict[str, Any]:
    return {
        "state": "A rocket launch: <clip>",
        "questions": questions,
        "assets": {"<clip>": {"type": "video", "data_base64": mp4(path, frames)}},
    }


@pytest.fixture(scope="module")
def package(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = write_fixture(
        tmp_path_factory.mktemp("mobius") / "mobius-boxes", vision=True
    )
    return write_extensions(root, kinds=("box", "track"))


@pytest.fixture(scope="module")
def runtime(package: Path):
    runtime = Runtime(
        ServeConfig(models=(ModelConfig(model=str(package), device="cpu"),))
    )
    runtime.start(background=False)
    yield runtime
    runtime.stop()


def call(runtime: Runtime, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    return asyncio.run(runtime.call("decisions", body))


def plan_of(runtime: Runtime, body: dict[str, Any]) -> Any:
    model = runtime.lookup(None).model
    return model.plan_surface(SURFACE, SurfaceRequest(SURFACE, body, None, False, 0.0))


def test_the_vendored_files_are_the_releases() -> None:
    folder = Path(mobius_media.__file__).parent
    for name, digest in VENDORED_FILES.items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest


def test_the_vendored_definitions_are_the_releases() -> None:
    source = Path(mobius_box_release.__file__).read_text()
    lines = source.splitlines()
    found = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            first = min([d.lineno for d in node.decorator_list] + [node.lineno])
            found[node.name] = "\n".join(lines[first - 1 : node.end_lineno])
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            found[node.targets[0].id] = ast.get_source_segment(source, node)
    assert sorted(found) == sorted(VENDORED_DEFINITIONS)
    for name, digest in VENDORED_DEFINITIONS.items():
        assert hashlib.sha256(found[name].encode()).hexdigest() == digest, name


def test_box_rows_end_with_their_edges(runtime: Runtime) -> None:
    """A box row asks for its edges and ends with their markers; its readouts are the tokens that end the top,
    bottom and left markers, back from the last one (right)."""
    model = runtime.lookup(None).model
    tokenizer = model.encoder.tokenizer
    plan = plan_of(runtime, image_body(BOXES)).state
    boxes = [item for item in plan.items if item.extension == "box"]
    assert [item.question_id for item in boxes] == list(BOXES)
    for item in boxes:
        text = tokenizer.decode(item.ids, skip_special_tokens=False)
        assert (
            text.endswith(mobius_boxes.SUFFIX) and "Reply with the edge codes." in text
        )
        assert len(item.readouts) == 3
        last = len(item.ids) - 1
        for offset, edge in zip((*item.readouts, 0), mobius_boxes.EDGES, strict=True):
            upto = tokenizer.decode(
                item.ids[: last - offset + 1], skip_special_tokens=False
            )
            assert upto.endswith(f"{edge}:"), edge
    # Both box rows read one state: the image, no header, and the core questions' state text.
    (state,) = {item.state for item in boxes}
    assert state.media is not None
    header = "Questions in this request:"
    assert header not in tokenizer.decode(list(state.ids), skip_special_tokens=False)


def test_box_answers(runtime: Runtime) -> None:
    status, body = call(runtime, image_body({**CORE, **BOXES}))
    assert status == 200, body
    assert list(body["answers"]) == [*CORE, *BOXES]
    for name in BOXES:
        answer = body["answers"][name]
        assert answer["type"] == "box" and set(answer) == {"type", "box", "confidence"}
        box = answer["box"]
        assert set(box) == set(mobius_boxes.EDGES)
        assert (
            0 <= box["top"] < box["bottom"] <= 1
            and 0 <= box["left"] < box["right"] <= 1
        )
        assert 0.1 <= answer["confidence"] <= 0.9
    # Box branches read a state of their own, so the core answers are the core-only request's.
    _, alone = call(runtime, image_body(CORE))
    for name in CORE:
        for key, value in alone["answers"][name].items():
            if isinstance(value, float):
                assert math.isclose(body["answers"][name][key], value, abs_tol=1e-5)
            elif key != "probabilities":
                assert body["answers"][name][key] == value


def test_a_box_answers_as_the_release_decides_its_edges(runtime: Runtime) -> None:
    """The answer is ``mobius_ext_boxes.decide`` on the four edge distributions the box head reads.

    The reference forward runs on the CPU device thread, as served forwards do.
    """
    model = runtime.lookup(None).model
    body = image_body({"save": BOXES["save"]})
    plan = plan_of(runtime, body).state
    (read,) = plan.boxes
    results = on_device_thread(lambda: model.run(plan.items))
    edges = results[read.first]
    assert len(edges) == 4 and all(e.shape == (mobius_boxes.BINS,) for e in edges)
    knots = model.extensions["box"].package.spec["box_calibration"]
    decided = mobius_boxes.answer([e.tolist() for e in edges], knots)
    _, answered = call(runtime, body)
    assert answered["answers"]["save"]["box"] == decided["box"]
    assert answered["answers"]["save"]["confidence"] == decided["confidence"]


def test_a_large_image_is_capped_before_the_processor(runtime: Runtime) -> None:
    """A box reads its image capped at BOX_PIXELS (Lanczos, aspect kept), as ``predict_box`` reads it."""
    image = Image.new("RGB", (1600, 1200), (200, 30, 30))
    capped = mobius_box_release.cap_image(image, mobius_box_release.BOX_PIXELS)
    assert capped.size == (1478, 1108)
    assert mobius_box_release.cap_image(capped, mobius_box_release.BOX_PIXELS) is capped


def test_track_reads_its_windows(runtime: Runtime, tmp_path: Path) -> None:
    """Ten seconds at rate 2: 40 frames, in windows of 32 and 8, each a state led by its video line, each
    moment a presence and a box branch, the moments' times in order."""
    question = {"type": "track", "instructions": "The rocket", "rate": 2}
    body = video_body(tmp_path / "clip.mp4", {"rocket": question, **CORE}, 40)
    tokenizer = runtime.lookup(None).model.encoder.tokenizer
    plan = plan_of(runtime, body).state
    assert [len(read.request.kinds) for read in plan.boxes] == [32, 8]
    first = plan.boxes[0]
    texts = [
        tokenizer.decode(
            list(plan.items[read.first].state.ids), skip_special_tokens=False
        )
        for read in plan.boxes
    ]
    assert (
        "Video: images 1 to 32 are its frames in order, 4 per second, from 00:00.00."
        in texts[0]
    )
    assert (
        "Video: images 1 to 8 are its frames in order, 4 per second, from 00:08.00."
        in texts[1]
    )
    assert texts[0].count("A rocket launch:") == 1
    assert first.request.kinds[:2] == ["present", "box"]
    status, answered = call(runtime, body)
    assert status == 200, answered
    track = answered["answers"]["rocket"]
    assert track["type"] == "track" and len(track["track"]) == 20
    times = [moment["time"] for moment in track["track"]]
    assert times == [round(0.125 + 0.5 * k, 4) for k in range(20)]
    for moment in track["track"]:
        assert set(moment) == {"time", "box", "confidence", "visible"}
        assert 0.0 <= moment["visible"] <= 1.0


def test_a_box_at_a_time_reads_its_moment(runtime: Runtime, tmp_path: Path) -> None:
    question = {"type": "box", "instructions": "The rocket", "at": 1.3}
    body = video_body(tmp_path / "clip.mp4", {"rocket": question}, 12)
    plan = plan_of(runtime, body).state
    (read,) = plan.boxes
    assert read.kind == "track" and read.at == 1.3 and len(read.request.kinds) == 2
    status, answered = call(runtime, body)
    assert status == 200, answered
    answer = answered["answers"]["rocket"]
    assert answer["type"] == "box" and answer["time"] == 1.25
    assert set(answer) == {"type", "box", "confidence", "time", "visible"}


def test_box_and_track_fail_alone(package: Path, tmp_path: Path) -> None:
    copy = tmp_path / "no-track"
    shutil.copytree(package, copy)
    shutil.rmtree(copy / "extensions" / "track")
    other = Runtime(ServeConfig(models=(ModelConfig(model=str(copy), device="cpu"),)))
    other.start(background=False)
    try:
        assert "track" not in other.lookup(None).model.info.question_types
        questions = {
            "rocket": {"type": "track", "instructions": "The rocket"},
            "then": {"type": "box", "instructions": "The rocket", "at": 0.5},
            **CORE,
        }
        status, body = call(other, video_body(tmp_path / "clip.mp4", questions, 8))
        assert status == 200, body
        assert body["answers"]["rocket"]["reason"] == "track_unsupported"
        assert body["answers"]["then"]["type"] == "box"
        assert body["answers"]["then"]["reason"] == "track_unsupported"
        assert all("error" not in body["answers"][name] for name in CORE)
    finally:
        other.stop()


def test_a_box_needs_an_image(runtime: Runtime) -> None:
    body = {"state": "No picture here.", "questions": {"save": BOXES["save"], **CORE}}
    status, answered = call(runtime, body)
    assert status == 200
    assert answered["answers"]["save"]["reason"] == "box_needs_image"
    assert all("error" not in answered["answers"][name] for name in CORE)


def test_the_card_lists_box_and_track(runtime: Runtime, package: Path) -> None:
    info = runtime.lookup(None).model.info
    assert {"box", "track"} <= set(info.question_types)
    spec = json.loads((package / "extensions" / "box" / "extension.json").read_text())
    assert spec["layout"]["bins"] == mobius_boxes.BINS
