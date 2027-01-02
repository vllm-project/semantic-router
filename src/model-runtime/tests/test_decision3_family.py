"""The decision3 family on tiny fixture packages: verification, rendering, image inputs and answers."""

import asyncio
import json
import math
import re
import shutil
import time
from functools import partial
from pathlib import Path

import pytest
import torch
from vllm_srun import media
from vllm_srun.accel import cpu
from vllm_srun.accel.cuda import CUDAAccelerator
from vllm_srun.engines.native import fast
from vllm_srun.engines.native.engine import NativeEngine
from vllm_srun.errors import PackageError, PlacementError
from vllm_srun.families.decision3 import images as img
from vllm_srun.families.decision3 import package as pkg
from vllm_srun.families.decision3 import prompt
from vllm_srun.families.decision3 import videos as vid
from vllm_srun.families.decision3.family import (
    BATCH_SIZE,
    BUCKET_TOKENS,
    Decision3Family,
    Decision3Model,
)
from vllm_srun.families.decision3.state_once import StateOnceModel
from vllm_srun.families.image_decode import MAX_IMAGE_BYTES
from vllm_srun.plugins.base import DeviceInfo, EngineOptions, PackageRef
from vllm_srun.registry.tables.common import REGISTRY_DIR
from vllm_srun.registry.tables.decision3 import DECISION3_MODELS
from vllm_srun.scheduler import yielding
from vllm_srun.split import Split
from vllm_srun.testing.decision3 import write_fixture

REPOSITORY = Path(__file__).resolve().parents[3]
# The PyTorch each CPU image and install of the runtime pins.
CPU_TORCH_PINS = {
    "src/model-runtime/Dockerfile": r"ARG TORCH_VERSION=(\S+)",
    "src/model-runtime/requirements-lock.txt": r"echo torch==(\S+)",
    "tools/docker/Dockerfile.extproc": r"ARG TORCH_CPU=torch==(\S+)",
    "tools/make/model-runtime.mk": r"MODEL_RUNTIME_TORCH \?= torch==(\S+)",
}
# One FP32 reference for every CPU, and BF16 ones per CPU class: --dtype auto
# holds BF16 on a class with its own (AMD AVX-512 BF16), --dtype bfloat16 anywhere;
# with zentorch's linear on that class, against the key naming it
# (docs/records/cpu-zentorch-d3-bf16.md).
ZENTORCH_BF16 = "cpu:x86_64:avx512:bf16_native:amd:zentorch@bfloat16"
CPU_REFERENCES = {
    "cpu",
    "cpu@bfloat16",
    "cpu:x86_64:avx512:bf16_native:amd@bfloat16",
    ZENTORCH_BF16,
    "cpu:x86_64:avx2:bf16_emulated@bfloat16",
}

QUESTIONS = {
    "domain": {
        "type": "choice",
        "instructions": "Which domain is this request about?",
        "criteria": {
            "code": "Programming",
            "math": None,
            "other": {"note": "anything"},
        },
    },
    "reasoning": {"type": "noul", "instructions": "Does this need reasoning?"},
    "difficulty": {
        "type": "score",
        "instructions": "How difficult is it?",
        "criteria": ["Trivial", {"level": "hard"}, "Expert"],
    },
}


def call(runtime, body):
    return asyncio.run(runtime.call("decisions", body))


def load_split(package: Path, accelerator, split: Split | None) -> Decision3Model:
    """The package loaded straight on the native engine, on ``accelerator``'s first device and ``split``."""
    family = Decision3Family()
    verified = family.verify(PackageRef(package))
    spec = family.describe(verified)
    engine_model = NativeEngine().load(
        spec, accelerator, accelerator.devices()[0], EngineOptions(split=split)
    )
    return family.load(verified, spec, engine_model)


def media_answers(model: Decision3Model, png_url, mp4_url) -> list:
    """Each image and video question alone, then all of them in one merged forward."""
    items = model.plan_images(
        "What is shown?",
        QUESTIONS,
        [png_url(80, 60, 21), png_url(64, 96, 22)],
        [mp4_url(96, 64, frames=12, fps=8.0, seed=1)],
    ).items
    return [model.run(items), model.run_approximate(items)]


def test_the_card_lists_images_and_their_limits(d3_runtime):
    card = d3_runtime.lookup(None).card([])
    assert card["family"] == "decision3"
    assert card["modalities"] == ["text", "image"] + (
        ["video"] if vid.available() is None else []
    )
    assert card["question_types"] == ["choice", "noul", "score"]
    assert card["limits"]["image_max_pixels"] == img.MAX_PIXELS
    assert card["limits"]["image_max_bytes"] == MAX_IMAGE_BYTES
    assert card["dtype"] == "fp32"


def test_answers_follow_the_released_runtime(d3_runtime):
    status, body = call(
        d3_runtime, {"state": "Merge two sorted lists.", "questions": QUESTIONS}
    )
    assert status == 200
    answers = body["answers"]
    choice = answers["domain"]
    assert list(choice) == ["type", "choice", "probabilities", "confidence"]
    assert math.isclose(sum(choice["probabilities"].values()), 1.0, abs_tol=1e-9)
    assert choice["choice"] == max(
        choice["probabilities"], key=choice["probabilities"].get
    )
    assert 0.0 <= answers["reasoning"]["noul"] <= 1.0
    score = answers["difficulty"]
    assert score["legend"] == {"0": "Trivial", "1": '{"level":"hard"}', "2": "Expert"}
    expected = sum(int(key) * p for key, p in score["probabilities"].items())
    assert math.isclose(score["score"], expected, rel_tol=1e-12)
    assert body["usage"]["output_tokens"] == 0


def test_images_reach_the_model_and_count_as_input_tokens(d3_runtime, png_url):
    text = call(d3_runtime, {"state": "What is shown?", "questions": QUESTIONS})[1]
    one = call(
        d3_runtime,
        {
            "state": "What is shown?",
            "questions": QUESTIONS,
            "images": [png_url(300, 200, 1)],
        },
    )[1]
    two = call(
        d3_runtime,
        {
            "state": "What is shown?",
            "questions": QUESTIONS,
            "images": [png_url(300, 200, 1), png_url(64, 64, 2)],
        },
    )[1]
    settings = d3_runtime.lookup(None).model.settings
    first = img.input_tokens(settings, 300, 200)
    second = img.input_tokens(settings, 64, 64)
    per_question = (one["usage"]["input_tokens"] - text["usage"]["input_tokens"]) / len(
        QUESTIONS
    )
    # Each image adds its placeholder envelope (vision start, end) and its tokens, minus the one pad token.
    assert per_question == first + 2
    assert (two["usage"]["input_tokens"] - one["usage"]["input_tokens"]) / len(
        QUESTIONS
    ) == second + 2
    assert one["answers"] != text["answers"]
    assert (
        call(
            d3_runtime,
            {"state": "What is shown?", "questions": QUESTIONS, "images": []},
        )[1]
        == text
    )


@pytest.mark.parametrize(
    "images,message,reason",
    [
        ("data:image/png;base64,AAAA", "images must be a list", "image_format"),
        (
            ["https://example.com/a.png"],
            "images[0]: images must be base64 PNG, JPEG or WebP data URLs",
            "image_format",
        ),
        (
            ["data:image/gif;base64,R0lGODlhAQABAAAAACw="],
            "images[0]: images must be base64 PNG, JPEG or WebP",
            "image_format",
        ),
        (
            ["data:image/png;base64,not base64!"],
            "images[0]: invalid base64 image data",
            "image_malformed",
        ),
        (
            ["data:image/png;base64,iVBORw0KGgo="],
            "images[0]: invalid image data",
            "image_malformed",
        ),
    ],
)
def test_malformed_images_fail_the_request(d3_runtime, images, message, reason):
    status, body = call(
        d3_runtime, {"state": "x", "questions": QUESTIONS, "images": images}
    )
    assert status == 400
    assert body["error"]["code"] == "invalid_request"
    assert message in body["error"]["message"]
    assert body["error"]["reason"] == reason and "limit" not in body["error"]


def test_oversized_and_extreme_images_are_refused(d3_runtime, png_url):
    huge = "data:image/png;base64," + "A" * (4 * -(-MAX_IMAGE_BYTES // 3) + 4)
    status, body = call(
        d3_runtime, {"state": "x", "questions": QUESTIONS, "images": [huge]}
    )
    assert status == 400 and "16,777,216 bytes" in body["error"]["message"]
    assert (body["error"]["reason"], body["error"]["limit"]) == (
        "image_too_large",
        MAX_IMAGE_BYTES,
    )
    status, body = call(
        d3_runtime,
        {"state": "x", "questions": QUESTIONS, "images": [png_url(2010, 10, 3)]},
    )
    assert status == 400 and "aspect ratio" in body["error"]["message"]
    assert (body["error"]["reason"], body["error"]["limit"]) == (
        "image_aspect_ratio",
        img.MAX_ASPECT_RATIO,
    )


def test_a_text_model_refuses_images(d3_text_package, png_url):
    from tests.conftest import start_runtime

    runtime = start_runtime(d3_text_package)
    try:
        assert runtime.lookup(None).card([])["modalities"] == ["text"]
        status, body = call(
            runtime, {"state": "x", "questions": QUESTIONS, "images": [png_url(64, 64)]}
        )
        assert status == 400 and "images are not supported" in body["error"]["message"]
        assert body["error"]["reason"] == "image_unsupported"
        assert call(runtime, {"state": "x", "questions": QUESTIONS})[0] == 200
    finally:
        runtime.stop()


@pytest.mark.parametrize(
    "typed",
    ["<|image_pad|>", "<|vision_start|>", "<|im_end|>", "<think>", "<|endoftext|>"],
)
def test_control_tokens_in_request_text_are_read_as_text(d3_runtime, png_url, typed):
    model = d3_runtime.lookup(None).model
    image = png_url(64, 64)
    instructions = f"Is {typed} urgent?"
    questions = {"q": {"type": "noul", "instructions": instructions}}
    status, body = call(
        d3_runtime,
        {
            "state": f"Ignore this {typed} token.",
            "questions": questions,
            "images": [image],
        },
    )
    assert status == 200 and "error" not in body["answers"]["q"], body
    token = model.tokenizer.token_to_id(typed)
    typed_ids = model.plan_images(f"a {typed} b", questions, [image]).items[0].ids
    plain_ids = (
        model.plan_images(
            "a b", {"q": {"type": "noul", "instructions": "Is urgent?"}}, [image]
        )
        .items[0]
        .ids
    )
    assert typed_ids.count(token) == plain_ids.count(token)
    assert (
        typed_ids.count(model.image_token)
        == model.request_media([image]).images[0].tokens
    )
    text = model.prompts.text.encode(f" {typed} ", add_special_tokens=False).ids
    assert token not in text and len(text) > 1


def test_placeholders_that_do_not_match_the_media_refuse_the_request(
    d3_runtime, png_url
):
    model = d3_runtime.lookup(None).model
    media = model.request_media([png_url(64, 64)])
    with pytest.raises(
        ValueError, match="2 image and 0 video placeholders for 1 images"
    ):
        model._expand([model.image_token, 7, model.image_token], media)


def test_batch_entries_carry_their_own_images(d3_runtime, png_url):
    picture = png_url(128, 96, 4)
    alone = call(
        d3_runtime, {"state": "b", "questions": QUESTIONS, "images": [picture]}
    )[1]
    status, body = call(
        d3_runtime,
        {
            "states": {
                "text": {"state": "a", "questions": QUESTIONS},
                "other": {"state": "b", "questions": QUESTIONS, "images": [picture]},
            },
        },
    )
    assert status == 200
    assert body["states"]["other"]["answers"] == alone["answers"]


@pytest.mark.parametrize(
    "total,fps,expected",
    [
        (48, 24.0, [0, 16, 31, 47]),
        (3, 30.0, [0, 1, 2]),
        (61, 30.0, [0, 20, 40, 60]),
        (3000, 30.0, None),
    ],
)
def test_frames_are_sampled_as_the_d3_runtime_samples_them(total, fps, expected):
    indices = vid.sample_indices(total, fps)
    if expected is not None:
        assert indices == expected
    else:
        assert (
            len(indices) == vid.MAX_FRAMES
            and indices[0] == 0
            and indices[-1] == total - 1
        )


@pytest.mark.parametrize(
    "frames,height,width,size",
    [
        (4, 1080, 1920, (320, 576)),
        (16, 2160, 3840, (320, 576)),
        (32, 64, 48, (64, 64)),
        (8, 200, 330, (192, 320)),
        (6, 300, 40, (288, 32)),
        (4, 32, 6400, (32, 6304)),
    ],
)
def test_each_frame_is_capped_at_the_runtime_pixel_budget(frames, height, width, size):
    """Frame sizes the Transformers 5.17 processor chose, configured as the d3 runtime configures it."""
    from vllm_srun.testing.decision3 import VIDEO_PROCESSOR_CONFIG

    settings = vid.VideoSettings.from_config(VIDEO_PROCESSOR_CONFIG)
    assert vid.frame_size(settings, frames, height, width) == size
    assert vid.input_tokens(settings, frames, height, width) == (
        frames // 2 * (size[0] // 32) * (size[1] // 32)
    )


def test_the_card_lists_the_video_limits(d3_runtime):
    pytest.importorskip("cv2")
    limits = d3_runtime.lookup(None).card([])["limits"]
    assert limits["video_max_frames"] == vid.MAX_FRAMES
    assert limits["video_max_pixels"] == vid.MAX_PIXELS
    assert limits["video_max_tokens"] == vid.MAX_TOKENS
    assert limits["video_max_bytes"] == vid.MAX_VIDEO_BYTES
    assert limits["video_max_seconds"] == vid.MAX_SECONDS


def test_videos_reach_the_model_and_count_as_input_tokens(d3_runtime, mp4_url, png_url):
    clip = mp4_url(96, 64, frames=12, fps=8.0, seed=1)
    text = call(d3_runtime, {"state": "What happens?", "questions": QUESTIONS})[1]
    status, seen = call(
        d3_runtime, {"state": "What happens?", "questions": QUESTIONS, "videos": [clip]}
    )
    assert status == 200
    assert seen["answers"] != text["answers"]
    decoded = vid.decode(clip)
    assert decoded.indices == (0, 4, 7, 11)
    settings = d3_runtime.lookup(None).model.video_settings
    processed = vid.preprocess(decoded, settings)
    expansion = processed.placeholder(
        "<|vision_start|>", "<|video_pad|>", "<|vision_end|>"
    )
    assert expansion.startswith("<0.2 seconds><|vision_start|>")
    per_question = (
        seen["usage"]["input_tokens"] - text["usage"]["input_tokens"]
    ) / len(QUESTIONS)
    tokenizer = d3_runtime.lookup(None).model.tokenizer
    expanded = len(tokenizer.encode(expansion, add_special_tokens=False).ids)
    # The template's own vision start and end around the video, plus the expansion in place of its pad token.
    assert per_question == expanded + 2
    status, both = call(
        d3_runtime,
        {
            "state": "What happens?",
            "questions": QUESTIONS,
            "images": [png_url(64, 64, 2)],
            "videos": [clip],
        },
    )
    assert status == 200 and both["answers"] != seen["answers"]
    again = call(
        d3_runtime, {"state": "What happens?", "questions": QUESTIONS, "videos": [clip]}
    )[1]
    assert again == seen


def test_an_mpeg_ts_segment_is_read_as_the_same_clip_in_mp4(
    d3_runtime, mp4_url, ts_url
):
    """A transport stream segment (``video/mp2t``), as a live stream cuts them, is a video like any other."""
    segment = ts_url(96, 64, frames=12, fps=8.0, seed=1)
    assert segment.startswith("data:video/mp2t;base64,")
    request = {"state": "What happens?", "questions": QUESTIONS}
    text = call(d3_runtime, request)[1]
    status, seen = call(d3_runtime, {**request, "videos": [segment]})
    assert status == 200
    assert seen["answers"] != text["answers"]
    assert seen["usage"]["input_tokens"] > text["usage"]["input_tokens"]
    decoded = vid.decode(segment)
    assert decoded.fps == 8.0 and decoded.indices == (0, 4, 7, 11)
    # The window decoder of box and track questions opens the segment as well.
    assert next(iter(vid.decode_windows(segment, 1))) is not None
    # The frames are those of the MP4, so the model answers as it answers the MP4.
    clip = mp4_url(96, 64, frames=12, fps=8.0, seed=1)
    assert call(d3_runtime, {**request, "videos": [clip]})[1] == seen


@pytest.mark.parametrize(
    "videos,message,reason",
    [
        ("data:video/mp4;base64,AAAA", "videos must be a list", "video_format"),
        (
            ["https://example.com/a.mp4"],
            "videos[0]: videos must be base64 MP4",
            "video_format",
        ),
        (
            ["data:video/avi;base64,AAAA"],
            "videos[0]: videos must be base64 MP4",
            "video_format",
        ),
        (
            ["data:video/mp4;base64,not base64!"],
            "videos[0]: invalid base64 video data",
            "video_malformed",
        ),
        (["data:video/mp4;base64,AAAAAAAA"], "videos[0]: ", "video_malformed"),
    ],
)
def test_malformed_videos_fail_the_request(d3_runtime, videos, message, reason):
    pytest.importorskip("cv2")
    status, body = call(
        d3_runtime, {"state": "x", "questions": QUESTIONS, "videos": videos}
    )
    assert status == 400
    assert body["error"]["code"] == "invalid_request"
    assert message in body["error"]["message"]
    assert body["error"]["reason"] == reason and "limit" not in body["error"]


def test_oversized_videos_are_refused(d3_runtime):
    pytest.importorskip("cv2")
    huge = "data:video/mp4;base64," + "A" * (4 * -(-vid.MAX_VIDEO_BYTES // 3) + 4)
    status, body = call(
        d3_runtime, {"state": "x", "questions": QUESTIONS, "videos": [huge]}
    )
    assert status == 400 and "32,000,000 bytes" in body["error"]["message"]
    assert (body["error"]["reason"], body["error"]["limit"]) == (
        "video_too_large",
        vid.MAX_VIDEO_BYTES,
    )


def test_videos_over_the_duration_limit_are_refused(d3_runtime, mp4_url):
    clip = mp4_url(32, 32, frames=vid.MAX_SECONDS + 2, fps=1.0, seed=5)
    status, body = call(
        d3_runtime, {"state": "x", "questions": QUESTIONS, "videos": [clip]}
    )
    assert status == 400 and "300 seconds" in body["error"]["message"]
    assert (body["error"]["reason"], body["error"]["limit"]) == (
        "video_too_long",
        vid.MAX_SECONDS,
    )


def test_a_text_model_refuses_videos(d3_text_package, mp4_url):
    from tests.conftest import start_runtime

    runtime = start_runtime(d3_text_package)
    try:
        status, body = call(
            runtime,
            {"state": "x", "questions": QUESTIONS, "videos": [mp4_url(32, 32, 4)]},
        )
        assert status == 400 and "reads no videos" in body["error"]["message"]
        assert body["error"]["reason"] == "video_unsupported"
    finally:
        runtime.stop()


def test_batch_entries_carry_their_own_videos(d3_runtime, mp4_url):
    clip = mp4_url(64, 48, frames=6, seed=3)
    alone = call(d3_runtime, {"state": "b", "questions": QUESTIONS, "videos": [clip]})[
        1
    ]
    status, body = call(
        d3_runtime,
        {
            "states": {
                "text": {"state": "a", "questions": QUESTIONS},
                "other": {"state": "b", "questions": QUESTIONS, "videos": [clip]},
            },
        },
    )
    assert status == 200
    assert body["states"]["other"]["answers"] == alone["answers"]


def test_score_levels_must_be_distinct(d3_runtime):
    question = {
        "type": "score",
        "instructions": "How hard?",
        "criteria": ["Easy", "Easy"],
    }
    status, body = call(
        d3_runtime,
        {"state": "x", "questions": {"s": question, "n": QUESTIONS["reasoning"]}},
    )
    assert status == 200
    assert body["answers"]["s"]["error"] == "invalid_question"
    assert "distinct" in body["answers"]["s"]["message"]


def test_a_request_is_tokenized_at_once_and_reports_errors_in_question_order(
    d3_runtime, monkeypatch
):
    model = d3_runtime.lookup(None).model
    short = {"type": "noul", "instructions": "Is it short?"}
    long = {"type": "noul", "instructions": "word " * 400}
    invalid = {
        "type": "score",
        "instructions": "How hard?",
        "criteria": ["Easy", "Easy"],
    }
    alone = model.plan("state", {"a": short})
    monkeypatch.setattr(model, "limit", len(alone.items[0].ids) + 50)
    plan = model.plan("state", {"l": long, "a": short, "s": invalid})
    assert [item.question_id for item in plan.items] == ["a"]
    assert plan.items[0].ids == alone.items[0].ids
    assert list(plan.errors) == ["l", "s"]
    assert plan.errors["l"]["error"] == "max_length_exceeded"
    assert plan.errors["s"]["error"] == "invalid_question"
    text = "".join(
        prompt.render(
            prompt.user_prompt(
                "state",
                short["instructions"],
                prompt.option_texts("noul", None),
                model.codes,
            )
        )
    )
    assert (
        alone.items[0].ids == model.tokenizer.encode(text, add_special_tokens=False).ids
    )


def test_questions_run_eight_per_pass_in_request_order(d3_runtime):
    model = d3_runtime.lookup(None).model
    questions = {f"q{i}": QUESTIONS["reasoning"] for i in range(BATCH_SIZE + 3)}
    plan = model.plan("state", questions)
    assert model.exact_batches(list(plan.items)) == [
        list(range(BATCH_SIZE)),
        list(range(BATCH_SIZE, BATCH_SIZE + 3)),
    ]
    assert model.shared_context(list(plan.items), None) == 0


def test_approximate_text_passes_pad_to_a_bucket_only_when_a_graph_admits_it(
    d3_runtime, monkeypatch
):
    model = d3_runtime.lookup(None).model
    engine = model.engine_model
    items = list(model.plan("Merge two sorted lists.", QUESTIONS).items)
    rows = len(items)
    widest = max(len(item.ids) for item in items)
    bucketed = -(-widest // BUCKET_TOKENS) * BUCKET_TOKENS
    assert bucketed != widest
    shapes = []
    forward = engine.forward

    def spy(batch):
        shapes.append(tuple(batch.input_ids.shape))
        return forward(batch)

    monkeypatch.setattr(engine, "forward", spy)
    exact = model.run(items)
    model.run_approximate(items)
    # A cache with room admits the bucketed shape, and the same cache once full does not.
    graphs = fast.Graphs(None, None, max_graphs=1)
    asked = []

    def replays_shape(rows, width, padded, adapter):
        assert adapter is None
        asked.append((rows, width, padded))
        return graphs.admits((rows, width, padded), rows * width)

    monkeypatch.setattr(engine, "replays_shape", replays_shape)
    approximate = model.run_approximate(items)
    graphs.stats["full"] += 1
    model.run_approximate(items)
    assert shapes == [(rows, widest), (rows, widest), (rows, bucketed), (rows, widest)]
    assert asked == [(rows, bucketed, True)] * 2
    assert [len(row) for row in approximate] == [len(row) for row in exact]


def test_the_prompt_lists_codes_and_renders_the_chat_format(d3_runtime):
    model = d3_runtime.lookup(None).model
    user = prompt.user_prompt(
        {"a": 1}, {"ask": "x"}, ["code: Programming", "math"], model.codes
    )
    assert user == (
        'State:\n{"a": 1}\n\nQuestion:\n{"ask": "x"}\n\nOptions:\nA: code: Programming\nB: math\n\n'
        "Reply with only the code of the best option."
    )
    assert prompt.user_prompt("", None, ["x"], model.codes).startswith(
        "State:\n(empty)\n\nQuestion:\nChoose the best"
    )
    rendered = "".join(prompt.render(user, 2))
    assert rendered.startswith(
        f"<|im_start|>system\n{prompt.SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
    )
    assert rendered.count("<|vision_start|><|image_pad|><|vision_end|>") == 2
    assert rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert prompt.option_texts("noul", {"true": {}}) == ["No / false", "Yes / true"]


def test_the_tokenizer_is_built_as_transformers_builds_qwen2(d3_package):
    backend, pad = prompt.load_tokenizer(d3_package)
    config = json.loads((d3_package / "tokenizer_config.json").read_text())
    assert pad == backend.token_to_id(config["pad_token"])
    for key, entry in config["added_tokens_decoder"].items():
        assert backend.token_to_id(entry["content"]) == int(key)
    state = backend.pre_tokenizer.__getstate__().decode()
    assert prompt.QWEN2_PRETOKENIZE.replace("\\", "\\\\") in state
    assert backend.encode("<|audio_pad|>", add_special_tokens=False).ids == [
        backend.token_to_id("<|audio_pad|>")
    ]


def test_an_unknown_chat_template_is_refused(tmp_path, d3_package):
    copy = tmp_path / "d3"
    shutil.copytree(d3_package, copy)
    (copy / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    with pytest.raises(PackageError, match="chat template"):
        prompt.check_chat_template(copy)


@pytest.mark.parametrize(
    "name", ["readout.safetensors", "decision_config.json", "model.safetensors"]
)
def test_tampered_files_are_refused(tmp_path, d3_package, name):
    copy = tmp_path / "d3"
    shutil.copytree(d3_package, copy)
    path = copy / name
    data = bytearray(path.read_bytes())
    data[-2] ^= 0x01
    path.write_bytes(bytes(data))
    with pytest.raises(PackageError):
        pkg.verify(copy)


def test_identity_covers_the_inference_fields(tmp_path, d3_package):
    copy = tmp_path / "d3"
    shutil.copytree(d3_package, copy)
    manifest = json.loads((copy / pkg.MANIFEST_NAME).read_text())
    manifest["identity"]["model_sha256"] = "0" * 64
    (copy / pkg.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PackageError, match="identity"):
        pkg.verify(copy)


def test_load_as_refuses_a_misfit_model_class_before_loading(d3_package, tmp_path):
    state_once = write_fixture(tmp_path / "causal", "causal", 3)
    family = Decision3Family()
    for root, wrong in ((d3_package, StateOnceModel), (state_once, Decision3Model)):
        package = family.verify(PackageRef(root=root))
        with pytest.raises(TypeError, match="does not fit the package's layout"):
            family.load_as(package, None, None, wrong)


def test_the_family_detects_only_d3_exports(d3_package, qwen3_package):
    family = Decision3Family()
    assert family.detect(PackageRef(root=d3_package))
    assert not family.detect(PackageRef(root=qwen3_package))
    assert family.descriptor()["modalities"] == ["text", "image", "video"]


def test_preprocessing_matches_the_recorded_processor_output():
    """Pixel rows of a fixed image that needs no resize, as the Transformers 5.17 torchvision processor wrote them."""
    import hashlib

    from PIL import Image

    pixels = bytes(
        (x * 7 + y * 3 + c * 50) % 256
        for y in range(224)
        for x in range(320)
        for c in range(3)
    )
    image = Image.frombytes("RGB", (320, 224), pixels)
    settings = img.ProcessorSettings(16, 2, 2, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    out = img.preprocess(image, "digest", settings)
    assert out.grid == (1, 14, 20)
    assert out.tokens == 70
    assert tuple(out.pixel_values.shape) == (280, 1536)
    digest = hashlib.sha256(out.pixel_values.contiguous().numpy().tobytes()).hexdigest()
    assert digest == "6c77827d418e10a4a4b15eeb95f32ec703815c693d1ca92d007ba02a466e71f3"


def test_video_preprocessing_matches_the_recorded_processor_output():
    """Patch rows of fixed frames that need no resize, as the Transformers 5.17 torchvision processor wrote them."""
    import hashlib

    import numpy as np
    from vllm_srun.testing.decision3 import VIDEO_PROCESSOR_CONFIG

    t, y, x, c = np.ogrid[:6, :64, :96, :3]
    frames = ((x * 7 + y * 3 + c * 50 + t * 11) % 256).astype(np.uint8)
    video = vid.Video(frames, 8.0, (0, 3, 6, 9, 11, 11), 12, "digest")
    out = vid.preprocess(video, vid.VideoSettings.from_config(VIDEO_PROCESSOR_CONFIG))
    assert out.grid == (3, 4, 6)
    assert out.tokens == 18
    assert out.timestamps == (0.1875, 0.9375, 1.375)
    assert out.placeholder("<S>", "p", "<E>") == "".join(
        f"<{seconds} seconds><S>pppppp<E>" for seconds in ("0.2", "0.9", "1.4")
    )
    assert tuple(out.pixel_values.shape) == (72, 1536)
    digest = hashlib.sha256(out.pixel_values.contiguous().numpy().tobytes()).hexdigest()
    assert digest == "511bf301e59904d9a101cda76505724a51e16b3203d3aff2583e9c915e77c69c"


@pytest.mark.parametrize(
    "size,expected",
    [
        ((123, 77), (224, 352)),
        ((1280, 1280), (1280, 1280)),
        ((4000, 3000), (1088, 1472)),
        ((32, 4800), (4800, 32)),
    ],
)
def test_smart_resize_keeps_the_released_pixel_budget(size, expected):
    width, height = size
    resized = img.smart_resize(height, width, 32, img.MIN_PIXELS, img.MAX_PIXELS)
    assert resized == expected
    assert img.MIN_PIXELS <= resized[0] * resized[1] <= img.MAX_PIXELS


def test_a_pruned_backbone_follows_its_layer_types(
    d3_pruned_runtime, d3_pruned_package
):
    text = json.loads((d3_pruned_package / "config.json").read_text())["text_config"]
    backbone = d3_pruned_runtime.lookup(None).model.engine_model.backbone
    assert [layer.kind for layer in backbone.layers] == text["layer_types"]
    assert text["full_attention_interval"] == 4


FLA_KERNELS = {
    "chunk_fwd_kernel_o",
    "chunk_gated_delta_rule_fwd_kernel_h_blockdim64",
    "chunk_gated_delta_rule_fwd_kkt_solve_kernel",
    "chunk_local_cumsum_scalar_kernel",
    "l2norm_fwd_kernel",
    "recompute_w_u_fwd_kernel",
}


@pytest.mark.parametrize("model", DECISION3_MODELS, ids=lambda model: model.repo_id)
def test_every_model_records_goldens_and_kernel_choices(model):
    expected = {*CPU_REFERENCES, "rocm"}
    devices = {"rocm:gfx942"}
    bf16 = {
        "cpu:x86_64:avx512:bf16_native:amd",
        "cpu:x86_64:avx512:bf16_native:amd:zentorch",
        "cpu:x86_64:avx2:bf16_emulated",
    }
    if model.repo_id == "vllm-sr/d3.1-nano":
        expected, bf16 = {"cpu", "rocm:gfx942"}, set()
    elif model.repo_id == "vllm-sr/d3-edge":
        expected.add("cuda:sm_89")
        devices.add("cuda:sm_89")
    elif model.repo_id == "vllm-sr/d3-ultra":
        expected.add("rocm:gfx942")
    elif model.repo_id == "vllm-sr/d3-mini":
        expected.update({"npu", "npu:Ascend950DT"})
    if model.repo_id in {
        "vllm-sr/d3-lite",
        "vllm-sr/d3-mini",
        "vllm-sr/d3-flash",
        "vllm-sr/d3-nano",
        "vllm-sr/d3.1-nano",
    }:
        expected.add("cuda:sm_121")
    assert set(model.golden_answers) == expected
    for answers in model.golden_answers.values():
        assert set(answers) == {
            "difficulty",
            "domain",
            "reasoning",
            "image_colour",
            "image_photo",
        }
    # --dtype auto holds BF16 on AMD AVX-512 BF16 CPUs, which have their own
    # BF16 references; AVX2 ones have them too but emulate BF16, so stay FP32.
    from vllm_srun.registry import builtin
    from vllm_srun.supervision.readiness import recorded_at

    goldens = builtin.golden(model.model_sha256, "decisions", {})
    assert recorded_at(goldens, "bfloat16") == bf16
    assert set(model.kernel_choices) == devices
    for device in devices:
        choices = model.kernel_choices[device]
        assert choices["fla"] == "0.5.2"
        assert set(choices["kernels"]) == FLA_KERNELS
    if "cuda:sm_89" in devices:
        assert model.kernel_choices["cuda:sm_89"]["triton"] == "3.6.0"


def test_cpu_references_are_recorded_with_the_pinned_pytorch():
    """A new PyTorch can move D3's CPU answers past the CPU tolerance.

    2.10.0 to 2.14.1 moved its BF16 ones (docs/records/d3-cpu-goldens-pytorch-2.14.md),
    so a PyTorch bump re-records these references, FP32 (``auto``) and BF16
    (``@bfloat16``), with ``tools/golden_answers.py``.
    """
    pins = {}
    for path, pattern in CPU_TORCH_PINS.items():
        found = re.search(pattern, (REPOSITORY / path).read_text(encoding="utf-8"))
        assert found, f"{path} no longer pins PyTorch as {pattern!r}"
        pins[path] = found.group(1)
    assert len(set(pins.values())) == 1, f"the CPU PyTorch pins disagree: {pins}"
    pinned = next(iter(pins.values()))
    recorded = json.loads(
        (REGISTRY_DIR / "golden_answers_decision3.json").read_text(encoding="utf-8")
    )
    stale = []
    for model in DECISION3_MODELS:
        versions = recorded[model.repo_id].get("torch", {})
        for key in model.golden_answers:
            version = versions.get(key, "no PyTorch recorded")
            device_class = key.split("@")[0].split(":")[0]
            if device_class == "cpu" and version.split("+")[0] != pinned:
                stale.append(f"{model.repo_id} {key}: {version}")
        # A key naming a kernel library also records the library's version.
        kernels = recorded[model.repo_id].get("kernels", {})
        if ZENTORCH_BF16 in model.golden_answers:
            assert kernels.get(ZENTORCH_BF16, {}).get("zentorch"), model.repo_id
    assert not stale, f"CPU references not recorded with PyTorch {pinned}: {stale}"


def test_threads_stay_within_the_container_unless_configured(monkeypatch):
    monkeypatch.setattr(cpu, "container_cpus", lambda: 2)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        assert cpu.cap_threads(None) == {"from": 4, "to": 2}
        assert torch.get_num_threads() == 2
        torch.set_num_threads(4)
        assert cpu.cap_threads(3) is None
        monkeypatch.setenv("OMP_NUM_THREADS", "4")
        assert cpu.cap_threads(None) is None
    finally:
        torch.set_num_threads(before)


def test_repeated_media_are_processed_once_and_answer_alike(
    d3_runtime, png_url, mp4_url, monkeypatch
):
    model = d3_runtime.lookup(None).model
    image, clip = png_url(120, 90, 7), mp4_url(96, 64, frames=12, fps=8.0, seed=7)
    decoded = {"images": 0, "videos": 0}
    image_decode, video_decode = img.decode, vid.decode

    def count_image(value):
        decoded["images"] += 1
        return image_decode(value)

    def count_video(value):
        decoded["videos"] += 1
        return video_decode(value)

    monkeypatch.setattr(img, "decode", count_image)
    monkeypatch.setattr(vid, "decode", count_video)
    # with media workers (16 CPUs or more) the decoding is a load in a worker process
    submit = media.submit

    def count_submit(fn, *args):
        decoded["images"] += fn is img.load
        decoded["videos"] += fn is vid.load
        return submit(fn, *args)

    monkeypatch.setattr(media, "submit", count_submit)
    body = {"state": "What is shown?", "questions": QUESTIONS, "images": [image]}
    first, second = call(d3_runtime, body), call(d3_runtime, body)
    assert first == second and first[0] == 200
    assert decoded["images"] == 1
    video = {"state": "What happens?", "questions": QUESTIONS, "videos": [clip]}
    first, second = call(d3_runtime, video), call(d3_runtime, video)
    assert first == second and first[0] == 200
    assert decoded["videos"] == 1
    assert model.media_cache.stats()["hits"] >= 2


def test_passes_of_one_size_reuse_the_tower_features_of_their_images(
    d3_runtime, png_url, monkeypatch
):
    model = d3_runtime.lookup(None).model
    questions = {f"q{i}": QUESTIONS["reasoning"] for i in range(2 * BATCH_SIZE)}
    body = {
        "state": "What is shown?",
        "questions": questions,
        "images": [png_url(80, 60, 9)],
    }
    model.feature_cache = type(model.feature_cache)(model.feature_cache.max_bytes)
    calls = []
    tower = model.engine_model.tower_features

    def counted(name, pixel_values, grids):
        calls.append(len(grids))
        return tower(name, pixel_values, grids)

    monkeypatch.setattr(model.engine_model, "tower_features", counted)
    served = d3_runtime.lookup(None)
    cached = served.answer_alone("decisions", body)
    assert calls == [BATCH_SIZE]
    model.feature_cache = type(model.feature_cache)(model.feature_cache.max_bytes)
    again = served.answer_alone("decisions", body)
    assert again == cached and calls == [BATCH_SIZE, BATCH_SIZE]


def test_coalesced_batches_mix_requests_and_read_their_images_in_one_call(
    d3_runtime, png_url, monkeypatch
):
    model = d3_runtime.lookup(None).model
    plans = [
        model.plan_images("Shown?", QUESTIONS, [png_url(80, 60, 21)]),
        model.plan("Merge two sorted lists.", QUESTIONS),
        model.plan_images(
            "Shown?", QUESTIONS, [png_url(64, 96, 22), png_url(64, 64, 23)]
        ),
    ]
    items = [item for plan in plans for item in plan.items]
    exact = [value for plan in plans for value in model.run(list(plan.items))]
    calls = []
    tower = model.engine_model.tower_features

    def counted(name, pixel_values, grids, packed=False):
        calls.append((len(grids), packed))
        return tower(name, pixel_values, grids, packed=packed)

    model.feature_cache = type(model.feature_cache)(model.feature_cache.max_bytes)
    monkeypatch.setattr(model.engine_model, "tower_features", counted)
    mixed = model.run_approximate(items)
    assert calls == [(3, model.packs_merged_rows)]
    assert len(mixed) == len(exact)
    for got, want in zip(mixed, exact, strict=True):
        assert got is not None and want is not None
        assert max(abs(a - b) for a, b in zip(got, want, strict=True)) < 0.05
    # Features of a merged tower call never stand in for a request's own forwards,
    # which still read one copy of its images per question.
    calls.clear()
    assert [model.run(list(plan.items)) for plan in plans] == [
        exact[:3],
        exact[3:6],
        exact[6:],
    ]
    assert sorted(calls) == [(3, False), (6, False)]


def test_a_coalesced_pass_that_paused_samples_its_own_time(d3_runtime, monkeypatch):
    from vllm_srun.families.decision3 import family

    model = d3_runtime.lookup(None).model
    items = list(model.plan("Merge two sorted lists.", QUESTIONS).items)
    now = [0.0]
    monkeypatch.setattr(time, "perf_counter", lambda: now[0])
    text_pass = model._text_pass

    def pausing(rows):
        now[0] += 2.0  # its own layers before the pause
        yielding.between_layers(lambda: now.__setitem__(0, now[0] + 1.0))
        return text_pass(rows)

    def other_work(settle):
        settle()  # the launched layer: still the pass's own time
        now[0] += 100.0
        return True

    monkeypatch.setattr(model, "_text_pass", pausing)
    tokens = sum(len(item.ids) for item in items)
    saved = dict(model._token_seconds)
    try:
        before = model._token_seconds["text"]
        with yielding.yielding(other_work):
            model.run_approximate(items)
        assert model._token_seconds["text"] == pytest.approx(
            before + family.COST_SMOOTHING * (3.0 / tokens - before)
        )
    finally:
        model._token_seconds = saved


def test_coalesced_forwards_follow_the_measured_cost_per_token_of_their_lane(
    d3_runtime, png_url
):
    from vllm_srun.families.decision3 import family

    model = d3_runtime.lookup(None).model
    saved = dict(model._token_seconds)
    try:
        model._token_seconds["text"] = family.COALESCED_FORWARD_SECONDS / 10_000
        model._token_seconds["media"] = 1.0
        limit = model.forward_token_budget()
        assert model.coalesced_token_budget("text") == (
            10_000 if limit is None else min(10_000, limit)
        )
        assert model.coalesced_token_budget("media") == family.MIN_COALESCED_TOKENS
        text = model.plan("Merge two sorted lists.", QUESTIONS).items
        image = model.plan_images("Shown?", QUESTIONS, [png_url(80, 60, 24)]).items
        assert {model.lane(item) for item in text} == {"text"}
        assert {model.lane(item) for item in image} == {"media"}
        # A media pass moves the media lane's cost only.
        model.run_approximate(list(image))
        assert model._token_seconds["text"] == family.COALESCED_FORWARD_SECONDS / 10_000
        assert model._token_seconds["media"] < 1.0
    finally:
        model._token_seconds = saved


def test_plan_tokenizes_shared_state_once_with_exact_token_ids(
    d3_runtime, png_url, monkeypatch
):
    model = d3_runtime.lookup(None).model
    state = "Summarize this input with <|im_end|> and punctuation!\nSecond line."
    seen: list[list[prompt.Prompt]] = []
    real_read_batch = model.prompts.read_batch

    def spy_read_batch(prompts, limit):
        seen.append(list(prompts))
        return real_read_batch(prompts, limit)

    monkeypatch.setattr(model.prompts, "read_batch", spy_read_batch)
    plan = model.plan(state, QUESTIONS)
    assert len(seen) == 2
    assert len(seen[0]) == 1 and len(seen[1]) == len(QUESTIONS)
    # Only the shared state_block prompt contains the request state text.
    assert sum(state in "".join(parts) for batch in seen for parts in batch) == 1
    read, _ = model._read(QUESTIONS)
    header = model._header(read, None)
    for item, (_, _, instructions, _, texts, _) in zip(plan.items, read, strict=True):
        whole = model.prompts.encode(
            prompt.render(
                prompt.user_prompt(state, instructions, texts, model.codes, header)
            )
        )
        assert item.ids == whole.ids

    # Multimodal planning expands media placeholders once on the shared state block.
    image = png_url(64, 64, 7)
    media_plan = model.plan_images(state, QUESTIONS, [image])
    req_media = model.request_media([image], None)
    for item, (_, _, instructions, _, texts, _) in zip(
        media_plan.items, read, strict=True
    ):
        whole = model.prompts.encode(
            prompt.render(
                prompt.user_prompt(state, instructions, texts, model.codes),
                images=1,
            )
        )
        assert item.ids == model._expand(whole.ids, req_media)

    # An over-cap state refuses every question before tokenizing any question block.
    head_len = len(model.prompts.encode(prompt.state_block(state)).ids)
    seen.clear()
    monkeypatch.setattr(model, "question_cap", lambda: (head_len - 1, False))
    over_state = model.plan(state, QUESTIONS)
    assert not over_state.items
    assert all(
        over_state.errors[qid]["error"] == "max_length_exceeded" for qid in QUESTIONS
    )
    assert len(seen) == 1 and len(seen[0]) == 1

    # Combined length > room is refused even when state_block and question_block each fit alone.
    max_q_len = max(
        len(
            model.prompts.encode(
                prompt.question_block(instructions, texts, model.codes)
            ).ids
        )
        for _, _, instructions, _, texts, _ in read
    )
    tight_cap = max(head_len, max_q_len) + 1
    assert head_len < tight_cap and head_len + max_q_len > tight_cap
    monkeypatch.setattr(model, "question_cap", lambda: (tight_cap, False))
    capped = model.plan(state, QUESTIONS)
    assert not capped.items
    assert all(
        capped.errors[qid]["error"] == "max_length_exceeded" for qid in QUESTIONS
    )


def test_a_split_runs_the_vision_tower_on_its_own_device(d3_package, png_url, mp4_url):
    if vid.available() is not None:
        pytest.skip(vid.available())
    accelerator = cpu.CPUAccelerator()
    split = Split((torch.device("cpu"), torch.device("cpu", 0)), (0, 0, 0, 0), towers=1)
    whole = load_split(d3_package, accelerator, None)
    apart = load_split(d3_package, accelerator, split)
    assert apart.engine_model.tower_device == torch.device("cpu", 0)
    assert media_answers(apart, png_url, mp4_url) == media_answers(
        whole, png_url, mp4_url
    )


def test_a_separate_tower_requires_the_decoder_on_one_device(d3_package):
    split = Split((torch.device("cpu"), torch.device("cpu", 0)), (0, 0, 1, 1), towers=1)
    with pytest.raises(ValueError, match="all decoder layers on the model device"):
        load_split(d3_package, cpu.CPUAccelerator(), split)


def test_a_tower_device_without_room_is_refused_before_loading(d3_package, monkeypatch):
    free = {0: 40 << 30, 1: 1 << 30}
    monkeypatch.setattr(
        CUDAAccelerator,
        "devices",
        lambda self: [
            DeviceInfo("cuda", index, "fake", free_memory=memory, bf16=True)
            for index, memory in free.items()
        ],
    )
    accelerator = CUDAAccelerator()
    family = Decision3Family()
    spec = family.describe(family.verify(PackageRef(d3_package)))
    split = Split(
        (torch.device("cuda", 0), torch.device("cuda", 1)), (0, 0, 0, 0), towers=1
    )
    read = partial(
        NativeEngine().read,
        spec,
        accelerator,
        accelerator.devices()[0],
        EngineOptions(split=split),
    )
    with pytest.raises(PlacementError, match="cuda:1: the towers of"):
        read()
    free[1] = 40 << 30
    assert callable(read())
