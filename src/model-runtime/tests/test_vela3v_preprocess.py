"""vela3-fast-vision's decision inputs against what the package's own runtime computed.

``data/vela3v_decision_cases.json`` holds the package's FP32 frame digests and
image prompts for ``pattern_image`` cases and, per question, its input IDs and
option spans. The sequences are rebuilt from the recorded tokenizer IDs of each
text they tokenize, so the release's 3.5 MB tokenizer is not needed.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from importlib import resources
from typing import Any

import pytest
import torch
from torch.torch_version import TorchVersion
from vllm_srun import media
from vllm_srun.errors import INVALID_QUESTION, MAX_LENGTH_EXCEEDED, QuestionError
from vllm_srun.families.vela3 import vision_images, vision_render
from vllm_srun.families.vela3.vision_images import ImageSettings, LoadedImage
from vllm_srun.families.vela3.vision_package import verify
from vllm_srun.families.vela3.vision_render import (
    DecisionQuestion,
    Specials,
    VisionTokenizer,
    image_prefix,
    read_decision,
    sequence,
    state_ids,
    state_text,
)
from vllm_srun.testing.vela3v import (
    MAX_STATE_TOKENS,
    data_url,
    pattern_image,
    write_vision_package,
)

CASES = json.loads(
    resources.files("vllm_srun.testing")
    .joinpath("data/vela3v_decision_cases.json")
    .read_text(encoding="utf-8")
)
IMAGES = {case["name"]: case for case in CASES["images"]}
SETTINGS = ImageSettings(
    edge=1024,
    tile=512,
    image_seq_len=64,
    image_mean=(0.5, 0.5, 0.5),
    image_std=(0.5, 0.5, 0.5),
    rescale_factor=0.00392156862745098,
)
RELEASE_SPECIALS = Specials(
    sep=CASES["special_ids"]["<|sep|>"],
    question_mark=CASES["special_ids"]["?"],
    base_vocab=49152,
)
LIMIT = 32768
# test_lanczos_needs_pytorch_2_12 checks the refusal these tests skip on.
needs_lanczos = pytest.mark.skipif(
    not vision_images.has_lanczos(),
    reason="the image path needs PyTorch 2.12 or newer",
)


def _url(name: str) -> str:
    case = IMAGES[name]
    return data_url(
        pattern_image(case["width"], case["height"], case["mode"], case["salt"])
    )


def _digests(image: LoadedImage) -> list[str]:
    pixels = vision_images.normalized(image.pixels, SETTINGS)
    assert pixels.dtype == torch.float32
    assert pixels.shape[1:] == (3, 512, 512)
    return [hashlib.sha256(frame.numpy().tobytes()).hexdigest() for frame in pixels]


@pytest.fixture(scope="module")
def loaded() -> dict[str, LoadedImage]:
    return {name: vision_images.load(_url(name), SETTINGS) for name in IMAGES}


@needs_lanczos
@pytest.mark.parametrize("name", sorted(IMAGES))
def test_every_frame_matches_the_package_bit_for_bit(loaded, name) -> None:
    image = loaded[name]
    assert _digests(image) == IMAGES[name]["tile_sha256"]
    assert (
        vision_images.prompt([(image.rows, image.cols)], 64) == IMAGES[name]["prompt"]
    )


@needs_lanczos
@pytest.mark.parametrize("case", CASES["multi"], ids=lambda case: str(case["names"]))
def test_several_images_follow_request_order(loaded, case) -> None:
    images = [loaded[name] for name in case["names"]]
    digests = [digest for image in images for digest in _digests(image)]
    assert digests == case["tile_sha256"]
    grids = [(image.rows, image.cols) for image in images]
    assert vision_images.prompt(grids, 64) == case["prompt"]


@needs_lanczos
def test_a_worker_result_crosses_processes_unchanged() -> None:
    url = _url("odd_777x333")
    image = media.outcome(
        media.submit(vision_images.load, url, SETTINGS),
        vision_images.load,
        url,
        SETTINGS,
    )
    assert image.pixels.dtype == torch.uint8
    copied = pickle.loads(pickle.dumps(image))
    assert _digests(copied) == IMAGES["odd_777x333"]["tile_sha256"]


def test_lanczos_needs_pytorch_2_12(monkeypatch) -> None:
    monkeypatch.setattr(vision_images.torch, "__version__", TorchVersion("2.10.0"))
    with pytest.raises(RuntimeError, match=r"needs PyTorch 2\.12 or newer"):
        vision_images.load(_url("tiny_7x5"), SETTINGS)


class RecordedEncoder:
    """The release tokenizer's IDs for exactly the texts the package tokenized; any other text fails."""

    def __init__(self, case: dict[str, Any]):
        self.texts = dict(case["segments"])
        self.prompt = (case["prompt"], case["input_ids"][: case["prefix_length"]])

    def encode(self, value: str, special: bool) -> list[int]:
        if special:
            assert (
                value == self.prompt[0]
            ), "the image prompt differs from the package's"
            return list(self.prompt[1])
        assert value in self.texts, f"the package never tokenizes {value!r}"
        return list(self.texts[value])

    def surely_over(self, value: str, limit: int) -> bool:
        return False


def _request_question(question: dict[str, Any]) -> dict[str, Any]:
    """A recorded question in the request API's shape: listed options become undescribed criteria."""
    criteria = question.get("criteria")
    if isinstance(criteria, list):
        criteria = dict.fromkeys(criteria)
    if isinstance(criteria, dict):
        criteria = {name: value or None for name, value in criteria.items()}
    return {**question, **({"criteria": criteria} if criteria is not None else {})}


@needs_lanczos
@pytest.mark.parametrize("case", CASES["decisions"])
def test_a_question_reads_the_packages_sequence(loaded, case) -> None:
    encoder = RecordedEncoder(case)
    question = read_decision(_request_question(case["question"]))
    assert list(question.names) == case["names"]
    assert list(question.options) == case["options"]
    grids = [(loaded[name].rows, loaded[name].cols) for name in case["images"]]
    prefix = image_prefix(encoder, grids, 64)
    state = state_ids(encoder, RELEASE_SPECIALS, state_text(case["state"]), LIMIT)
    built = sequence(encoder, RELEASE_SPECIALS, prefix, state, question, LIMIT)
    assert built.input_ids == case["input_ids"]
    assert [list(span) for span in built.spans] == case["spans"]


def test_an_empty_state_renders_as_nothing() -> None:
    assert state_text(None) == state_text({}) == state_text([]) == ""


@pytest.mark.parametrize(
    "question, reason",
    [
        ({"type": "span", "criteria": {"name": None}}, "type_unsupported"),
        ({"type": "box", "instructions": "Where is the table?"}, "type_unsupported"),
        ({"type": "score", "criteria": ["bad", "good"]}, "type_unsupported"),
        ({"preset": "pii"}, "preset_unknown"),
        (
            {"type": "noul", "criteria": {"true": "a grid", "false": None}},
            "question_malformed",
        ),
        (
            {"type": "choice", "criteria": {"a": {"x": 1}, "b": None}},
            "question_malformed",
        ),
        ({"type": "choice", "criteria": {"a": None}}, "question_malformed"),
        (
            {
                "type": "choice",
                "criteria": {"a": None, "b": None},
                "overflow": "truncate",
            },
            "question_malformed",
        ),
    ],
)
def test_questions_outside_choice_and_noul_are_invalid(question, reason) -> None:
    with pytest.raises(QuestionError) as failed:
        read_decision(question)
    assert (failed.value.code, failed.value.reason) == (INVALID_QUESTION, reason)


def test_listed_choices_and_absent_instructions_render_as_the_package_does() -> None:
    listed = read_decision(
        {
            "type": "choice",
            "choices": [{"key": "invoice", "description": "a bill"}, {"key": "other"}],
        }
    )
    assert listed == DecisionQuestion(
        "choice", "", ("invoice", "other"), ("invoice: a bill", "other")
    )


@pytest.fixture(scope="module")
def tiny(tmp_path_factory) -> tuple[VisionTokenizer, Specials]:
    root = write_vision_package(tmp_path_factory.mktemp("vela3v-tiny") / "vision")
    return VisionTokenizer(root / "tokenizer.json"), verify(root, None).specials


def _state_of(tokenizer: VisionTokenizer, specials: Specials, tokens: int) -> str:
    """A state whose ``"Input: " + state`` is exactly ``tokens`` tokens on the tiny tokenizer."""

    def length(words: str) -> int:
        return len(vision_render.text_ids(tokenizer, specials, "Input: " + words))

    words = "a"
    while length(words + " a") <= tokens:
        words += " a"
    assert length(words) == tokens
    return words


def test_a_state_over_the_task_limit_fails_untruncated(tiny) -> None:
    tokenizer, specials = tiny
    fits = _state_of(tokenizer, specials, MAX_STATE_TOKENS)
    assert len(state_ids(tokenizer, specials, fits, MAX_STATE_TOKENS)) == (
        MAX_STATE_TOKENS
    )
    with pytest.raises(QuestionError, match="never truncates") as over:
        state_ids(tokenizer, specials, fits + " a", MAX_STATE_TOKENS)
    assert (over.value.code, over.value.reason) == (
        MAX_LENGTH_EXCEEDED,
        "question_tokens",
    )


def test_a_state_surely_over_the_limit_is_refused_without_tokenizing_it(tiny) -> None:
    _, specials = tiny

    class Refusing:
        def encode(self, value: str, special: bool) -> list[int]:
            raise AssertionError("the state must not be tokenized")

        def surely_over(self, value: str, limit: int) -> bool:
            return True

    with pytest.raises(QuestionError, match="more tokens"):
        state_ids(Refusing(), specials, "x" * 10_000, MAX_STATE_TOKENS)


def test_a_sequence_over_the_positions_fails_untruncated(tiny) -> None:
    tokenizer, specials = tiny
    question = read_decision({"type": "noul", "instructions": "Is there a table?"})
    prefix = image_prefix(tokenizer, [(2, 2), (2, 2), (2, 2)], 64)
    assert prefix.count(tokenizer.token_id("<image>")) == 3 * 5 * 64
    exact = len(sequence(tokenizer, specials, prefix, [], question, LIMIT).input_ids)
    sequence(tokenizer, specials, prefix, [], question, exact)
    with pytest.raises(QuestionError) as over:
        sequence(tokenizer, specials, prefix, [], question, exact - 1)
    assert (over.value.code, over.value.reason) == (
        MAX_LENGTH_EXCEEDED,
        "question_tokens",
    )
