"""The base models a mobius package sits on, and what differs between them.

Everything else is shared: the request spec, the state-once forward, the
FP32 code readout, the answers and the extension packages.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import torch
from PIL import Image
from tokenizers import Tokenizer

from ...errors import PackageError
from . import images as muse_images
from . import qwen_layout
from .prompt import IMAGE, LISTED_QUESTIONS, PromptEncoder, Rows, chat_template
from .qwen_images import QwenImageProcessor
from .qwen_prompt import QwenPromptEncoder, check_template

# The approximate kernels a record covers for Muse Glimmer: gfx942's branch_attention, transposed linear and
# sandwich norm (docs/records/rocm-mobius-1-many-questions.md), and Ascend 910B's FIA branch_attention, Gemma
# centered_rmsnorm and head_prep (docs/records/npu-mobius-1-ascend910b2.md).
APPROXIMATE = frozenset(
    {"branch_attention", "linear", "norm_add_rmsnorm", "centered_rmsnorm", "head_prep"}
)


class Encoder(Protocol):
    """How a base turns questions into rows (``prompt.PromptEncoder``, ``qwen_prompt.QwenPromptEncoder``)."""

    def listed(self, questions: Sequence[dict[str, Any]]) -> Sequence[Any]:
        """The header that lists ``questions``, as ``rows`` takes it."""
        ...

    def rows(
        self,
        state: str,
        questions: Sequence[dict[str, Any]],
        lines: Any,
        images: Sequence[int] = (),
    ) -> Rows: ...

    def state_spans(
        self, state: str, question: dict[str, Any]
    ) -> list[tuple[int, int, int]]: ...

    def readouts(
        self, state: str, question: dict[str, Any], lines: Any
    ) -> tuple[int, ...]: ...

    def code_ids(self) -> list[int]: ...


@dataclass(frozen=True)
class QuestionList:
    """How a package reads a request's questions in front of its state: up to ``most`` of them listed; more either
    without a list (``groups`` False) or in groups of ``most``, each with its list and its own read of the state.
    """

    most: int = LISTED_QUESTIONS
    groups: bool = False

    @classmethod
    def of(cls, value: Any, groups: bool) -> QuestionList:
        """``decision_config.json``'s ``question_list`` (``most``, and ``beyond``: ``none`` or ``groups``), or the
        base's own rule where it has none."""
        if value is None:
            return cls(groups=groups)
        most, beyond = value.get("most"), value.get("beyond")
        if not isinstance(most, int) or not 0 <= most <= LISTED_QUESTIONS:
            raise PackageError(f"question_list lists 0 to {LISTED_QUESTIONS} questions")
        if beyond not in ("none", "groups") or (beyond == "groups" and not most):
            raise PackageError("question_list reads more in groups or with none listed")
        return cls(most, beyond == "groups")


class Images(Protocol):
    """How a base turns images into its tower's patch rows (``images.ImageProcessor``)."""

    def tokens(self, grid: tuple[int, int, int]) -> int: ...

    def __call__(
        self, images: Sequence[Image.Image]
    ) -> tuple[torch.Tensor, list[tuple[int, int, int]]]: ...


@dataclass(frozen=True)
class Vision:
    """A base's vision tower as its packages hold it, in a pack of its own (``vision/``)."""

    model_type: str
    prefix: str
    # The token an image's features stand in for.
    token: str
    # The tower's config, from the package's config.json.
    config: Callable[[Mapping[str, Any]], dict[str, Any]]
    images: Callable[[Mapping[str, Any]], Images]
    # Whether this PyTorch can prepare its images.
    available: Callable[[], bool] = lambda: True


@dataclass(frozen=True)
class Base:
    """``name`` is the config's ``model_type`` and the decision config's ``base_family``."""

    name: str
    backbone: str
    encoder: Callable[[Path, Sequence[str]], Encoder]
    check_template: Callable[[Path], object]
    # The layout a package names in ``decision_config.json``; None for the packages that name none.
    layout: str | None = None
    # Whether a request whose text holds a control token's string is refused, where the encoder would read the token.
    refuses_control_tokens: bool = True
    # What a state that is image placeholders only reads as; None: its text, ``[image 1]``.
    images_only: str | None = None
    # Whether its packages were trained with a list of the questions in every request, one question or many: a
    # longer request than the package lists (``QuestionList``) is then read in groups.
    always_lists: bool = False
    recurrence: bool = False
    # Whether its extension packages say where their rows stand (``d4-ext/2``): the backbone runs segments.
    segments: bool = False
    kernel_variants: Mapping[str, str] = field(default_factory=dict)
    # The approximate kernels a record on ROCm covers, by slot.
    approximate_kernels: frozenset[str] = frozenset()
    vision: Vision | None = None


def _muse_glimmer_tower(config: Mapping[str, Any]) -> dict[str, Any]:
    text = config["text_config"]
    return {
        **config["vision_config"],
        "out_hidden_size": config["out_hidden_size"],
        "projector_hidden_size": config["projector_hidden_size"],
        "projector_hidden_act": config["projector_hidden_act"],
        "text_hidden_size": text["hidden_size"],
        "text_rms_norm_eps": text["rms_norm_eps"],
    }


def _resizes_lanczos() -> bool:
    return muse_images.lanczos_available()


def _qwen_tower(config: Mapping[str, Any]) -> dict[str, Any]:
    # The base's config.json leaves the tower's rotary settings to Transformers' defaults.
    rope = {"rope_type": "axial", "rope_theta": 10000.0}
    return {"rope_parameters": rope, **config["vision_config"]}


def _muse_glimmer(root: Path, codes: Sequence[str]) -> PromptEncoder:
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    return PromptEncoder(tokenizer, chat_template(root), codes)


BASES = {
    base.name: base
    for base in (
        Base(
            "muse_glimmer",
            "muse_glimmer_text",
            _muse_glimmer,
            chat_template,
            images_only="{}",
            kernel_variants={"linear": "transposed"},
            approximate_kernels=APPROXIMATE,
            vision=Vision(
                "muse_glimmer_vision",
                "model.",
                IMAGE,
                _muse_glimmer_tower,
                muse_images.ImageProcessor.from_config,
                _resizes_lanczos,
            ),
        ),
        Base(
            "qwen3_5",
            "qwen3_5_text",
            QwenPromptEncoder,
            check_template,
            layout=qwen_layout.LAYOUT,
            refuses_control_tokens=False,
            always_lists=True,
            recurrence=True,
            segments=True,
            # ``F.conv1d``, which training and Transformers run. Both slots name it: the fused preparation runs only
            # where it fuses the convolution the model runs, else the gated-delta layers run eager.
            kernel_variants={"causal_conv1d": "fp64_naive", "gdn_prep": "fp64_naive"},
            vision=Vision(
                "qwen3_5_vision",
                "model.visual.",
                str(qwen_layout.IMAGE),
                _qwen_tower,
                QwenImageProcessor.from_config,
            ),
        ),
    )
}
