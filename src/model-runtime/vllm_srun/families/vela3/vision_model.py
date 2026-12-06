"""vela3-fast-vision's decisions (``vela3v-encoder/1``): Choice and Noul over a state and up to three images.

The family verifies the package for its decision task (``vision_package``),
describes the UltraVBERT backbone to the engine as a vision tower
(``ultravbert_vision``: the SigLIP trunk and the pixel-shuffle connector)
beside the UltraBERT text stack (``ultrabert`` over ``text_model.``), and reads
each question out with the package's decision head, as ``uvb_core``'s
``TaskNet.logits`` and ``vela3v_encoder.decision`` do:

1. A request's images decode and cut into frames once (``vision_images``), in
   the media workers when the process has them. Every question sees all of
   them, in request order, ahead of the state.
2. Each question is its own forward of one unpadded row, the released split.
   The first of a request's questions to run computes the tower's features
   for all of its frames, and every other question of the request reads them:
   each question's vision batch would be the same frames in the same order.
3. Per option, the mean of the final hidden states over its span, then the
   head ``Linear``, exact ``GELU``, ``LayerNorm`` and ``Linear``, in FP32.
4. The probabilities are ``exp(l - max) / sum`` over the float32 logits; a
   Noul is the second, a Choice the first maximum.

A request with more than the task's ``max_images`` images, the state's assets
included, fails before any image is decoded (``image_count``). The package
answers each of its questions with ``invalid_question`` instead; the runtime
rejects images at request level for every media reason. Nothing is truncated.
The SigLIP pooling head is loaded, as the release loads it, and never run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from ... import media as workers
from ...errors import (
    DEADLINE_EXCEEDED,
    INVALID_MODEL_OUTPUT,
    MediaError,
    PackageError,
    QuestionError,
    question_error,
)
from ...plugins.base import (
    DEADLINE,
    BackboneSpec,
    DtypePolicy,
    EncoderBatch,
    EngineModel,
    Expired,
    ImageInputs,
    ModelFamily,
    ModelInfo,
    ModelSpec,
    PackageRef,
    SurfacePlan,
    VerifiedPackage,
)
from ...plugins.decisions import DecisionModel, RequestPlan
from ...registry import builtin, policy
from ...registry.artifacts import read_json
from ...registry.tables.common import BuiltinModel
from ...systemone import MAX_OPTIONS, MIN_OPTIONS, choice_confidence
from ..image_decode import MAX_IMAGE_BYTES, MAX_SOURCE_PIXELS
from . import vision_images
from .package import VELA3V_CONFIG_FILE
from .vision_package import (
    SLIDING,
    TOKENIZER_FILE,
    Vela3VPackage,
)
from .vision_package import (
    verify as verify_package,
)
from .vision_render import (
    DecisionQuestion,
    VisionTokenizer,
    image_prefix,
    read_decision,
    sequence,
    state_ids,
    state_text,
)

VISION_TOWER = "vision"
QUESTION_TYPES = ("choice", "noul")
# What a decisions request may carry. The Router's decision catalog reads this and
# QUESTION_TYPES (dashboard/frontend/scripts/generate-decision-runtime-catalog.py).
MODALITIES = ("text", "image")
# The model card's licence (huggingface.co/vllm-sr/vela3-fast-vision).
LICENCE = {"spdx": "mit"}
HEAD_PREFIX = "head.net."
# The text config's fields the native UltraBERT reads, besides its windows and rotary bases.
TEXT_KEYS = (
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "vocab_size",
    "rms_norm_eps",
    "hidden_act",
    "attention_bias",
    "mlp_bias",
)
GOLDEN_STATE = "Invoice #4417 from Acme Corp, due 2026-12-01. Total: $1,250.00"
GOLDEN_QUESTIONS = {
    "document": {
        "type": "choice",
        "instructions": "Which document type does this show?",
        "criteria": {"invoice": "a bill to pay", "contract": None, "other": None},
    },
    "overdue": {"type": "noul", "instructions": "Is the payment overdue?"},
}
# A 96 x 64 PNG: a red bar and a blue disc on white. The image golden request reads it.
GOLDEN_IMAGE = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAGAAAABACAIAAABqVuVZAAABGklEQVR42u3cSxLCIAyAYZvpPThGV57eVY/BSXDhToXyKNUk"
    "f7aVMP0moWIZl5TSjciHQAAQQAABBBBAVmPNXdhDmD33FiMVRIsBxBpkIcJ9z12Kj80vUMHl8zN9Uqthmq9DWpnEiU73WHGl"
    "05FBvOm05hGHOk3ZxKdOfU5xq1OZWTzr1ORnq6G8xWaXz+EsVBC7ecNA1/RXeS4qiBYDCCCAAAIIIID+MAbf2JwyFxVEi9kG"
    "uqbLCrNQQfpbbHYRlfPrqKB5RoeZ1bTYDKOanJrWoHONKrMpW6TPMqrPo+8pNm7UlEHlY37EqHWs1gNUr/ts+lXf1wmzt3vm"
    "jOLPviix1QAIIIAAAgggs7HwxwJUEEAAAQQQQFbjCQ5ZVmIXK6mWAAAAAElFTkSuQmCC"
)
GOLDEN_IMAGE_QUESTIONS = {
    "image_colour": {
        "type": "choice",
        "instructions": "Which colour dominates the image?",
        "criteria": {"red": None, "green": None, "blue": None, "other": None},
    },
    "image_photo": {"type": "noul", "instructions": "Is the image a photograph?"},
}


def native_config(text: dict[str, Any]) -> dict[str, Any]:
    """The text config in the native UltraBERT's spelling: per layer its window and rotary base.

    A sliding layer's window is ``sliding_window`` (Transformers' SDPA band
    ``|i - j| <= sliding_window``) and a full layer has none; each layer's
    base is its type's ``rope_parameters`` entry. ``check_config`` refused
    anything else.
    """
    kinds = text["layer_types"]
    return {
        **{key: text[key] for key in TEXT_KEYS if key in text},
        "attention_windows": [
            int(text["sliding_window"]) if kind == SLIDING else None for kind in kinds
        ],
        "rope_theta": [
            float(text["rope_parameters"][kind]["rope_theta"]) for kind in kinds
        ],
    }


def decision_head(hidden: int) -> nn.Sequential:
    """``uvb_core``'s head: ``Linear``, exact ``GELU``, ``LayerNorm`` (eps 1e-5) and ``Linear`` to one logit."""
    return nn.Sequential(
        nn.Linear(hidden, hidden),
        nn.GELU(),
        nn.LayerNorm(hidden),
        nn.Linear(hidden, 1),
    )


def verify(
    family: ModelFamily, package: PackageRef, pinned: BuiltinModel | None
) -> VerifiedPackage:
    """The PyTorch floor, the decision files, the pinned identity and the licence."""
    try:
        vision_images.require_lanczos()
    except RuntimeError as exc:
        raise PackageError(f"{package.repo_id or package.root.name}: {exc}") from None
    details = verify_package(package.root, dict(pinned.files) if pinned else None)
    if pinned and details.model_sha256 != pinned.model_sha256:
        raise PackageError(
            f"{package.repo_id}@{package.revision} differs from the built-in identity"
        )
    licence = policy.check({"licence": LICENCE}, family.options.accept_licences)
    named = read_json(package.root / VELA3V_CONFIG_FILE, mapping=True).get("name")
    name = (
        package.repo_id
        or (named if isinstance(named, str) else None)
        or package.root.name
    ).split("/")[-1]
    return VerifiedPackage(
        ref=package,
        family=family.name,
        model_name=name,
        manifest={},
        manifest_sha256="",
        model_sha256=details.model_sha256,
        max_input_tokens=details.max_input_tokens,
        licence=licence,
        loaded_parameters=pinned.loaded_parameters if pinned else None,
        details={"vision": details},
    )


def describe(package: VerifiedPackage) -> ModelSpec:
    """The UltraBERT text stack as the backbone and the SigLIP trunk with its connector as the vision tower.

    Both read ``backbone_h2.safetensors``: the backbone under ``text_model.``,
    the tower the rest (``vision_model.``, pooling head included, and
    ``connector.``). FP32 on every device, with exact kernels.
    """
    details: Vela3VPackage = package.details["vision"]
    weights = (details.root / details.task.backbone_file,)
    return ModelSpec(
        name=package.model_name,
        backbone=BackboneSpec(
            model_type="ultrabert",
            config=native_config(details.config["text_config"]),
            weight_files=weights,
            weight_prefix="text_model.",
        ),
        dtype=DtypePolicy(autocast=None, bf16_resident=False),
        max_input_tokens=details.max_input_tokens,
        encoder=True,
        towers={
            VISION_TOWER: BackboneSpec(
                model_type="ultravbert_vision",
                config=details.config,
                weight_files=weights,
            )
        },
    )


def load(
    family: ModelFamily,
    package: VerifiedPackage,
    engine_model: EngineModel,
) -> Vela3VModel:
    """The decision head beside the engine model; the loaded count must be the header's and the pin's."""
    from safetensors.torch import load_file

    details: Vela3VPackage = package.details["vision"]
    hidden = int(details.config["text_config"]["hidden_size"])
    head = decision_head(hidden)
    tensors = load_file(str(details.root / details.task.file))
    head.load_state_dict(
        {name.removeprefix(HEAD_PREFIX): tensor for name, tensor in tensors.items()},
        strict=True,
    )
    head = engine_model.place(head.eval())
    parameters = engine_model.parameter_count() + sum(
        parameter.numel() for parameter in head.parameters()
    )
    for expected, what in (
        (details.parameters, "the package's weight files hold"),
        (package.loaded_parameters, "the pinned revision has"),
    ):
        if expected is not None and parameters != expected:
            raise PackageError(f"loaded {parameters:,} parameters; {what} {expected:,}")
    info = ModelInfo(
        id=package.model_name,
        family=family.name,
        repo=package.ref.repo_id,
        revision=package.ref.revision,
        model_sha256=package.model_sha256,
        manifest_sha256=package.manifest_sha256,
        surfaces=("decisions",),
        question_types=QUESTION_TYPES,
        limits={
            "max_input_tokens": package.max_input_tokens,
            "min_options": MIN_OPTIONS,
            "max_options": MAX_OPTIONS,
            "max_images": details.task.max_images,
            "image_source_max_pixels": MAX_SOURCE_PIXELS,
            "image_max_bytes": MAX_IMAGE_BYTES,
        },
        licence=package.licence,
        parameters=parameters,
        dtype="fp32",
        modalities=MODALITIES,
        image_placements=("state",),
    )
    return Vela3VModel(info, engine_model, details, head)


def golden(package: VerifiedPackage) -> list[dict[str, Any]]:
    """Two readiness requests: text alone, and one inline image with a Choice and a Noul."""
    return builtin.golden(
        package.model_sha256,
        "decisions",
        {"state": GOLDEN_STATE, "questions": GOLDEN_QUESTIONS},
    ) + builtin.golden(
        package.model_sha256,
        "decisions",
        {
            "state": "Describe the attached image.",
            "questions": GOLDEN_IMAGE_QUESTIONS,
            "images": [GOLDEN_IMAGE],
        },
    )


@dataclass
class RequestImages:
    """A request's frames, which all its questions read: uint8 tiles and global views, images in order.

    ``features`` holds the tower's output once the request's first question ran.
    """

    pixels: torch.Tensor
    grids: list[tuple[int, int, int]]
    features: torch.Tensor | None = None


@dataclass
class Vela3VItem:
    """One question's row: its IDs, each option's ``[start, end)`` span and its request's images."""

    question_id: str
    question: DecisionQuestion
    ids: list[int]
    spans: tuple[tuple[int, int], ...]
    images: RequestImages | None


def answer(question: DecisionQuestion, logits: Any) -> dict[str, Any]:
    """The package's probabilities over float32 logits, in the runtime's Choice and Noul shapes."""
    values = np.asarray(logits, dtype=np.float32)
    if values.shape != (len(question.names),) or not np.all(np.isfinite(values)):
        return {"type": question.kind, "error": INVALID_MODEL_OUTPUT}
    exponent = np.exp(values - values.max())
    probabilities = exponent / exponent.sum()
    if question.kind == "noul":
        return {"type": "noul", "noul": float(probabilities[1])}
    floats = [float(p) for p in probabilities]
    return {
        "type": "choice",
        "choice": question.names[int(np.argmax(probabilities))],
        "confidence": choice_confidence(floats),
        "probabilities": dict(zip(question.names, floats, strict=True)),
    }


class Vela3VModel(DecisionModel[Vela3VItem, list[float]]):
    """A vela3-fast-vision package bound to an engine model."""

    image_inputs = True

    def __init__(
        self,
        info: ModelInfo,
        engine_model: EngineModel,
        package: Vela3VPackage,
        head: nn.Module,
    ):
        self.info = info
        self.engine_model = engine_model
        self.package = package
        self.head = head
        self.tokenizer = VisionTokenizer(package.root / TOKENIZER_FILE)
        self.settings = package.images
        self.specials = package.specials
        self.max_images = package.task.max_images
        self.max_state_tokens = package.task.max_state_tokens
        self.max_len = package.max_input_tokens
        self.image_token = int(package.config["image_token_id"])
        vision = package.config["vision_config"]
        side = int(vision["image_size"]) // int(vision["patch_size"])
        self.frame_grid = (1, side, side)
        workers.start()

    # -- batching ------------------------------------------------------------

    def exact_batches(self, items: list[Any]) -> list[list[int]]:
        """Each question alone, unpadded: the released split."""
        return [[index] for index in range(len(items))]

    def shared_context(self, items: list[Any], token_budget: int | None) -> int:
        """Never: each row runs alone, so nothing is shared between them."""
        return 0

    def lane(self, item: Vela3VItem) -> str:
        """Rows that read images run apart from text rows when requests merge."""
        return "text" if item.images is None else "media"

    # -- planning ------------------------------------------------------------

    def plan(
        self, state: Any, questions: dict[str, Any], scan: int | None = None
    ) -> RequestPlan[Vela3VItem]:
        return self._plan(state, questions, [])

    def plan_images(
        self,
        state: Any,
        questions: dict[str, Any],
        images: list[Any],
        videos: list[Any] | None = None,
    ) -> RequestPlan[Vela3VItem]:
        """``plan`` with the state's images; ``plan_surface`` refuses videos, which this model never reads."""
        return self._plan(state, questions, images)

    def _plan(
        self, state: Any, questions: dict[str, Any], images: list[Any]
    ) -> RequestPlan[Vela3VItem]:
        if len(images) > self.max_images:
            raise MediaError(
                "image_count",
                f"model {self.info.id} reads at most {self.max_images} images a request,"
                f" the state's assets included; this request has {len(images)}",
                self.max_images,
            )
        shared, tiles = self._images(images)
        plan: RequestPlan[Vela3VItem] = RequestPlan(
            question_ids=list(questions), items=[], errors={}, input_tokens=0
        )
        parsed: dict[str, DecisionQuestion] = {}
        for question_id, question in questions.items():
            kind = question.get("type") if isinstance(question, dict) else None
            try:
                parsed[question_id] = read_decision(question)
            except QuestionError as exc:
                plan.errors[question_id] = question_error(kind, exc)
        if not parsed:
            return plan
        try:
            state_tokens = state_ids(
                self.tokenizer,
                self.specials,
                state_text(state),
                self.max_state_tokens,
            )
        except QuestionError as exc:
            for question_id, question in parsed.items():
                plan.errors[question_id] = question_error(question.kind, exc)
            return plan
        prefix = image_prefix(self.tokenizer, tiles, self.settings.image_seq_len)
        items: list[Vela3VItem] = []
        for question_id, question in parsed.items():
            try:
                rendered = sequence(
                    self.tokenizer,
                    self.specials,
                    prefix,
                    state_tokens,
                    question,
                    self.max_len,
                )
            except QuestionError as exc:
                plan.errors[question_id] = question_error(question.kind, exc)
                continue
            items.append(
                Vela3VItem(
                    question_id, question, rendered.input_ids, rendered.spans, shared
                )
            )
        plan.items = items
        plan.input_tokens = sum(len(item.ids) for item in items)
        plan.complete_inputs = frozenset(
            key
            for key, question in questions.items()
            if isinstance(question, dict)
            and question.get("require_full_input") is True
            and key not in plan.errors
        )
        return plan

    def _images(
        self, images: list[Any]
    ) -> tuple[RequestImages | None, list[tuple[int, int]]]:
        """Every image decoded and cut into frames, in the media workers when there are any; each one's tiles."""
        if not images:
            return None, []
        pending = (
            {
                number: workers.submit(vision_images.load, value, self.settings)
                for number, value in enumerate(images)
            }
            if workers.workers() > 0
            else {}
        )
        loaded = []
        try:
            for number, value in enumerate(images):
                try:
                    loaded.append(
                        workers.outcome(
                            pending[number], vision_images.load, value, self.settings
                        )
                        if number in pending
                        else vision_images.load(value, self.settings)
                    )
                except MediaError as exc:
                    raise exc.at(f"images[{number}]") from exc
                except ValueError as exc:
                    raise ValueError(f"images[{number}]: {exc}") from exc
        finally:
            for future in pending.values():
                future.cancel()
        pixels = torch.cat([image.pixels for image in loaded])
        return RequestImages(pixels, [self.frame_grid] * pixels.shape[0]), [
            (image.rows, image.cols) for image in loaded
        ]

    # -- forwards ------------------------------------------------------------

    def run(self, items: list[Vela3VItem]) -> list[list[float]]:
        """Each item's option logits, from its own forward of one unpadded row."""
        return [self._logits(item) for item in items]

    def _logits(self, item: Vela3VItem) -> list[float]:
        engine = self.engine_model
        images = None
        if item.images is not None:
            shared = item.images
            if shared.features is None:
                shared.features = engine.tower_features(
                    VISION_TOWER,
                    vision_images.normalized(shared.pixels, self.settings),
                    shared.grids,
                )
            images = ImageInputs(
                None, shared.grids, self.image_token, features=shared.features
            )
        ids = torch.tensor([item.ids], dtype=torch.long)
        output = engine.encode(EncoderBatch(ids, torch.ones_like(ids), images=images))
        hidden = output.hidden[max(output.hidden)]
        with torch.inference_mode():
            means = torch.stack(
                [hidden[0, start:end].mean(0) for start, end in item.spans]
            )
            logits = self.head(means.float())[:, 0]
        values: list[float] = logits.cpu().tolist()
        return values

    # -- answers -------------------------------------------------------------

    def finish_surface(
        self, plan: SurfacePlan[Vela3VItem], results: Any
    ) -> dict[str, Any]:
        """Answers in request order: each question's error, its deadline, or its Choice or Noul.

        ``plan_surface`` may rebuild the plan with its own failures, so the
        answers find each question's row by the rows' own question IDs. Nothing
        is truncated, so an answered question that requires its full input
        read all of it (``input_coverage: complete``).
        """
        state: RequestPlan[Vela3VItem] = plan.state
        expired = results is DEADLINE or isinstance(results, Expired)
        rows = {item.question_id: index for index, item in enumerate(state.items)}
        answers: dict[str, Any] = {}
        for question_id in state.question_ids:
            if question_id in state.errors:
                answers[question_id] = state.errors[question_id]
                continue
            index = rows[question_id]
            item = state.items[index]
            result = None if expired else results[index]
            if result is None or isinstance(result, Expired):
                answers[question_id] = {
                    "type": item.question.kind,
                    "error": DEADLINE_EXCEEDED,
                }
            else:
                answers[question_id] = answer(item.question, result)
                if (
                    question_id in state.complete_inputs
                    and "error" not in answers[question_id]
                ):
                    answers[question_id]["input_coverage"] = "complete"
        return {
            "answers": answers,
            "usage": {"input_tokens": plan.input_tokens, "output_tokens": 0},
        }
