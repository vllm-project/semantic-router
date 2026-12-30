"""The MOBIUS family (``vllm-sr/mobius-1``): open decision models read state-once, on Muse Glimmer 1.5 or Qwen3.5.

A package (``decision_config.json`` format ``d4-code-readout-v1``) is a
Transformers checkpoint of a base in ``bases.py`` (the text model under
``model.language_model.``), its FP32 255-code readout
(``readout.safetensors``), the tokenizer and the chat template. Requests are
spec ``mobius/1.0`` (System One's standard plus the ``mobius/1.0`` extension):
``mobius_media.py``, the shared preprocessing the remote code and the API run
too, reads the state, assets and questions; the family renders the core
questions (``prompt.py``), encodes the state once and branches every question
from it (``EngineModel.branch``, the package's ``attention_mode``), and reads
each question's codes at its block's last token through the readout, the
base's fixed logit transform (output multiplier, soft-cap) and a softmax over
its own options. The code shipped in a package (remote code, the Jev engine)
is never fetched or imported.

A request over the batcher's token budget runs in several forwards. The first
encodes its state, whose keys and values the engine keeps, and each reads the
next questions from it, so a request of thousands of questions costs what one
forward would and other requests run in between (``context_split``).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import math
import os
import re
from collections import Counter
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

import torch
from tokenizers import Tokenizer

from ... import quantization
from ...errors import (
    DEADLINE_EXCEEDED,
    INVALID_QUESTION,
    PackageError,
    QuestionError,
    RequestError,
    question_error,
    with_reason,
)
from ...errors import MediaError as RuntimeMediaError
from ...plugins.base import (
    BackboneSpec,
    BranchAdapterSpec,
    BranchBatch,
    DtypePolicy,
    EngineModel,
    Expired,
    ImageInputs,
    ModelFamily,
    ModelInfo,
    ModelSpec,
    PackageRef,
    SegmentBatch,
    SurfacePlan,
    SurfaceRequest,
    UnsupportedSurfaceError,
    VerifiedPackage,
)
from ...plugins.decisions import SURFACE, DecisionModel, RequestPlan
from ...recurrence import Recurrence
from ...registry import builtin
from ...registry.artifacts import (
    named_files,
    read_json,
    safetensors_elements,
    sha256_json,
)
from ...systemone import GOLDEN_STATE, golden_questions
from . import extensions as ext
from . import mobius_box_release as BX
from . import mobius_boxes as boxes
from . import mobius_media as media
from .answers import answer, tempered
from .bases import BASES, Base, Encoder, Images, QuestionList
from .prompt import Rows, describe, options, set_branches
from .qwen_images import QwenImageProcessor, Zoom
from .qwen_prompt import MARKS, QwenPromptEncoder

__all__ = ["MobiusFamily", "MobiusModel"]

log = logging.getLogger("vllm_srun")

FORMAT = "d4-code-readout-v1"
LAYOUTS = ("prefix_bidir", "causal")
# The state plus its longest question block; the state plus every block of a request.
MAX_POSITIONS = 65_536
MAX_TOKENS = 524_288
MAX_QUESTIONS = 4096
# The tokens one forward of ``run`` holds when nobody split its items: what bounds its device memory.
RUN_TOKENS = 32_768
# The readout's answer codes, one token each.
CODE_COUNT = 255
PREFIX = "model.language_model."
CONFIG_FILES = (
    "config.json",
    "decision_config.json",
    "tokenizer.json",
    "chat_template.jinja",
)
GOLDEN_QUESTIONS = golden_questions("Anything else")
CORE_TYPES = ("noul", "choice", "score")
SET_THRESHOLD = 0.5
VISION_TOWER = "vision"
_NPU_APPROXIMATE_ENV = "NPU_MOBIUS_APPROXIMATE"
_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})
# A release's vision pack: the image modules' tensors and their record (``mobius_mg_vision.write_pack``).
VISION_FILES = ("vision/model.safetensors", "vision/VISION.json")
# A state whose text is image placeholders only reads as the empty object, images in front: the release's guard.
IMAGES_ONLY = re.compile(r"\[image \d+\](?:\s+\[image \d+\])*")
# A request's front images and videos as the Router's codec carries them to a server that reads assets
# (``systemonecodec.placeMedia``): each data URL's media type, and the asset format it gives.
FRONT_MEDIA: dict[str, dict[str, str | None]] = {
    "image": {
        "image/png": "png",
        "image/jpeg": "jpeg",
        "image/jpg": "jpeg",
        "image/webp": None,
    },
    "video": {
        "video/mp4": "mp4",
        "video/webm": "webm",
        "video/quicktime": "mov",
        "video/x-matroska": "mkv",
        "video/mp2t": "ts",
    },
}
FRONT_REFUSALS = {
    "image": "an image must be a PNG, JPEG or WebP data URL",
    "video": "a video must be an MP4, WebM, QuickTime, Matroska or MPEG-TS data URL",
}


def place_media(body: Mapping[str, Any]) -> dict[str, Any]:
    """``body`` with its front ``images``, then its ``videos``, as assets in front of its state, as the
    Router's codec places them: the state becomes ``[placeholders..., state]``, each placeholder naming its
    asset, numbered past the names the request's own assets take."""
    assets = dict(body.get("assets") or {})
    placeholders: list[str] = []
    for kind, formats in FRONT_MEDIA.items():
        urls = body.get(f"{kind}s") or []
        if not isinstance(urls, list):
            raise RuntimeMediaError(
                f"{kind}_format", f"{kind}s must be a list of {kind} data URLs"
            )
        for index, url in enumerate(urls):
            header, comma, data = (
                url.partition(",") if isinstance(url, str) else ("", "", "")
            )
            if not (
                comma and header.startswith("data:") and header.endswith(";base64")
            ):
                raise RuntimeMediaError(
                    f"{kind}_format",
                    f"{kind}s[{index}]: a medium must be a base64 data URL",
                )
            mime = header.removeprefix("data:").removesuffix(";base64").lower()
            if mime not in formats:
                raise RuntimeMediaError(
                    f"{kind}_format", f"{kind}s[{index}]: {FRONT_REFUSALS[kind]}"
                )
            asset: dict[str, Any] = {"type": kind}
            if formats[mime] is not None:
                asset["format"] = formats[mime]
            asset["data_base64"] = data
            n = index + 1
            while f"⟦vsr-{kind}-{n}⟧" in assets:
                n += 1
            assets[f"⟦vsr-{kind}-{n}⟧"] = asset
            placeholders.append(f"⟦vsr-{kind}-{n}⟧")
    rest = {
        key: value for key, value in body.items() if key not in ("images", "videos")
    }
    return {**rest, "state": [*placeholders, body["state"]], "assets": assets}


@dataclass(frozen=True)
class MobiusPackage:
    root: Path
    config: dict[str, Any]
    decision: dict[str, Any]
    weights: tuple[Path, ...]
    files: dict[str, str]
    # The vision pack's tensors and processor_config.json, when the package reads images.
    vision: Path | None = None
    processor: dict[str, Any] | None = None
    extensions: dict[str, ext.Package] = field(default_factory=dict)


def _decision_config(root: Path) -> dict[str, Any]:
    decision = read_json(root / "decision_config.json", mapping=True)
    if decision.get("format_id") != FORMAT:
        raise PackageError(f"decision_config.json is not {FORMAT}")
    base = BASES.get(str(decision.get("base_family")))
    if base is None or decision.get("mode") not in LAYOUTS:
        raise PackageError(
            f"a mobius package is a {' or '.join(BASES)} checkpoint in a state-once layout"
        )
    if base.layout is not None and decision.get("layout") != base.layout:
        raise PackageError(f"a {base.name} package reads the {base.layout} layout")
    if decision.get("recurrence") is not None and not base.recurrence:
        raise PackageError(f"a {base.name} package runs no recurrent depth")
    if decision.get("header") != "light" or decision.get("readout_dtype") != "float32":
        raise PackageError(
            "a mobius package reads with the light header and an FP32 readout"
        )
    codes = decision.get("codes")
    if (
        not isinstance(codes, list)
        or len(codes) != CODE_COUNT
        or len(decision.get("code_token_ids") or []) != CODE_COUNT
    ):
        raise PackageError("decision_config.json needs 255 codes and their token IDs")
    return cast(dict[str, Any], decision)


def _core(root: Path, base: Base) -> str | None:
    """The fingerprint an extension package's core must have: MOBIUS-1's, or the one the package's own
    ``FINGERPRINT.json`` records (``core``)."""
    if base.name == "muse_glimmer":
        return ext.CORE_FINGERPRINT
    path = root / "FINGERPRINT.json"
    found = read_json(path, mapping=True).get("core") if path.exists() else None
    return None if found is None else str(found)


def _zoom(decision: Mapping[str, Any]) -> Zoom:
    """What the package enlarges a request's small images to: ``image_min_pixels`` pixels (none: as they are), at
    most ``image_max_zoom`` times a side."""
    pixels, sides = decision.get("image_min_pixels"), decision.get("image_max_zoom")
    zoom = Zoom(int(pixels or 0), float(sides or Zoom.sides))
    if not 0 <= zoom.pixels <= media.IMAGE_PIXELS or zoom.sides < 1:
        raise PackageError(
            f"decision_config.json's image_min_pixels is not 0 to {media.IMAGE_PIXELS:,}, or image_max_zoom under 1"
        )
    return zoom


def _recurrence(decision: Mapping[str, Any], text: Mapping[str, Any]) -> Any:
    """The package's recurrent depth (``models/recurrence.py``), checked against its layers."""
    value = decision.get("recurrence")
    try:
        Recurrence.read(value, int(text["num_hidden_layers"]))
    except (TypeError, ValueError) as exc:
        raise PackageError(f"decision_config.json's {exc}") from exc
    return value


# Option-count buckets of a calibrated temperature, as the release's engines name them.
BUCKETS = (("2", 2, 2), ("3-4", 3, 4), ("5-9", 5, 9), ("10+", 10, None))
Temperature = float | dict[str, float]


def _positive(name: str, value: Any) -> float:
    try:
        temperature = float(value)
    except (TypeError, ValueError):
        temperature = math.nan
    if not math.isfinite(temperature) or temperature <= 0:
        raise PackageError(f"decision_config.json's {name} must be a positive number")
    return temperature


def _temperatures(configured: Any) -> dict[str, Temperature]:
    """``decision_config.json``'s ``temperature`` as the release's engines read it: absent (1), one
    number for every type, or ``{"default": t, "choice": x, "noul": x, "score": x}``, where a type
    left out takes ``default`` and each ``x`` is a number or option-count buckets
    ``{"2": t, "3-4": t, "5-9": t, "10+": t}`` (a bucket left out takes the buckets' own
    ``default``, else 1). Other keys, such as ``fitted_on``, are ignored."""
    if configured is None:
        return dict.fromkeys(CORE_TYPES, 1.0)
    if not isinstance(configured, Mapping):
        return dict.fromkeys(CORE_TYPES, _positive("temperature", configured))
    default = _positive("temperature.default", configured.get("default", 1.0))
    temperatures: dict[str, Temperature] = {}
    for kind in CORE_TYPES:
        value = configured.get(kind, default)
        if not isinstance(value, Mapping):
            temperatures[kind] = _positive(f"temperature.{kind}", value)
            continue
        unknown = sorted(set(value) - {name for name, _, _ in BUCKETS} - {"default"})
        if unknown:
            raise PackageError(
                f"decision_config.json's temperature.{kind} has unknown option-count buckets {unknown}"
            )
        temperatures[kind] = {
            name: _positive(f"temperature.{kind}.{name}", t)
            for name, t in value.items()
        }
    return temperatures


def _bucket(options: int) -> str:
    """A question's option-count bucket; one option falls in the first (its probability is 1 at any temperature)."""
    for name, low, high in BUCKETS:
        if options >= low and (high is None or options <= high):
            return name
    return BUCKETS[0][0]


def _weights(root: Path) -> tuple[Path, ...]:
    index = read_json(root / "model.safetensors.index.json", mapping=True)
    shards = sorted(set(index["weight_map"].values()))
    names = [n for n in index["weight_map"] if n.startswith(PREFIX)]
    if not names:
        raise PackageError("the checkpoint holds no text model")
    return tuple(root / shard for shard in shards)


class MobiusFamily(ModelFamily):
    name = "mobius"
    surfaces = frozenset({"decisions"})
    builtin_table = "vllm_srun.registry.tables.mobius"
    fixture_writer = "vllm_srun.testing.mobius"

    @classmethod
    def descriptor(cls) -> dict[str, Any]:
        return {
            "surfaces": sorted(cls.surfaces),
            "formats": [FORMAT],
            "question_types": ["choice", "noul", "score", "set"],
            "modalities": ["text", "image", "video"],
        }

    def detect(self, package: PackageRef) -> bool:
        root = package.root
        try:
            decision = read_json(root / "decision_config.json", mapping=True)
            config = read_json(root / "config.json", mapping=True)
        except (OSError, ValueError, PackageError):
            return False
        return bool(
            decision.get("format_id") == FORMAT and config.get("model_type") in BASES
        )

    def verify(self, package: PackageRef) -> VerifiedPackage:
        root = package.root
        decision = _decision_config(root)
        config = read_json(root / "config.json", mapping=True)
        weights = _weights(root)
        base = BASES[decision["base_family"]]
        if config.get("model_type") != base.name:
            raise PackageError(f"config.json is not a {base.name} checkpoint's")
        text = config.get("text_config", config)
        packages = ext.read(
            root,
            int(text["num_hidden_layers"]),
            _core(root, base),
            segmented=base.segments,
        )
        placed = next((p for p in packages.values() if p.design), None)
        if placed is not None and decision["mode"] != LAYOUTS[0]:
            raise PackageError(
                f"extensions/{placed.name} continues a state read in both directions, and the core's mode is {decision['mode']}"
            )
        loaded = [*CONFIG_FILES, "model.safetensors.index.json", "readout.safetensors"]
        loaded += [path.name for path in weights]
        loaded += [name for package in packages.values() for name in package.files()]
        if (root / "FINGERPRINT.json").exists():
            loaded.append("FINGERPRINT.json")
        reads_images = (
            all((root / name).exists() for name in VISION_FILES)
            and (root / "processor_config.json").exists()
        )
        if reads_images:
            loaded += [*VISION_FILES, "processor_config.json"]
        files = named_files(root, loaded)
        if reads_images:
            pack = read_json(root / VISION_FILES[1], mapping=True)
            if pack.get("file_sha256") != files[VISION_FILES[0]]:
                raise PackageError(
                    f"{VISION_FILES[0]} is not the file {VISION_FILES[1]} records"
                )
        known = builtin.lookup(package.repo_id) if package.repo_id else None
        if known is not None and known.revision == package.revision:
            mismatched = sorted(
                name
                for name, digest in known.files.items()
                if files.get(name) != digest
            )
            if mismatched:
                raise PackageError(
                    f"{package.repo_id}@{package.revision}: {mismatched[0]} differs from the pinned digest"
                )
        base.check_template(root)
        identity = sha256_json(files)
        if (
            known is not None
            and known.revision == package.revision
            and known.model_sha256 != identity
        ):
            raise PackageError(
                f"{package.repo_id}@{package.revision} differs from its pinned identity"
            )
        name = package.repo_id.rsplit("/", 1)[-1] if package.repo_id else root.name
        return VerifiedPackage(
            ref=package,
            family=self.name,
            model_name=name,
            manifest={},
            manifest_sha256="",
            model_sha256=identity,
            max_input_tokens=MAX_POSITIONS,
            licence="apache-2.0",
            loaded_parameters=known.loaded_parameters if known is not None else None,
            details={
                "package": MobiusPackage(
                    root,
                    config,
                    decision,
                    weights,
                    files,
                    vision=root / VISION_FILES[0] if reads_images else None,
                    processor=(
                        read_json(root / "processor_config.json", mapping=True)
                        if reads_images
                        else None
                    ),
                    extensions=packages,
                )
            },
        )

    def describe(self, package: VerifiedPackage) -> ModelSpec:
        details: MobiusPackage = package.details["package"]
        base = BASES[details.decision["base_family"]]
        text = dict(details.config.get("text_config", details.config))
        text["attention_mode"] = details.decision["mode"]
        if base.recurrence:
            text["recurrence"] = _recurrence(details.decision, text)
        quantized = quantization.parse(details.config)
        # Without the pack, or where this PyTorch cannot prepare the images, no tower is held.
        vision = base.vision
        reads_images = (
            vision is not None and details.vision is not None and vision.available()
        )
        adapters = {}
        for extension in details.extensions.values():
            if extension.kind in ext.BOXES and not reads_images:
                continue
            if extension.adapter is not None:
                options = extension.spec["adapter_spec"]
                adapters[extension.adapter] = BranchAdapterSpec(
                    extension.root / "adapter.safetensors",
                    int(options["rank"]),
                    float(options["alpha"]),
                    prefix=ext.ADAPTER_PREFIX,
                )
        backbone = BackboneSpec(
            model_type=base.backbone,
            config=text,
            weight_files=details.weights,
            weight_prefix=PREFIX,
            quantized=quantized,
            branch_adapters=adapters,
        )
        towers = {}
        if vision is not None and details.vision is not None and reads_images:
            towers[VISION_TOWER] = BackboneSpec(
                model_type=vision.model_type,
                config=vision.config(details.config),
                weight_files=(details.vision,),
                weight_prefix=vision.prefix,
            )
        approximate_accelerators = {"rocm"}
        npu_override = os.environ.get(_NPU_APPROXIMATE_ENV, "").strip().lower()
        # Default npu:ascend910b consent covers only the measured unquantized BF16 text-only
        # configuration (reads_images=False); vision-enabled and quantized packages require opt-in.
        if base.name == "muse_glimmer" and (
            (quantized is None and not reads_images and npu_override not in _FALSY)
            or npu_override in _TRUTHY
        ):
            approximate_accelerators.add("npu:ascend910b")
        unloaded = (
            safetensors_elements(details.vision)
            if details.vision is not None and not reads_images
            else 0
        )
        return ModelSpec(
            name=package.model_name,
            backbone=backbone,
            towers=towers,
            # The release reads BF16 weights without autocast and its readout in FP32.
            # A quantized package (FP8 or INT4 projections, compressed-tensors) keeps BF16 activations everywhere.
            dtype=DtypePolicy(
                weights="float32",
                autocast=None,
                gpu_weights="bfloat16",
                cpu_weights=None if quantized is None else "bfloat16",
                bf16_resident=False,
                approximate_kernels=base.approximate_kernels,
                approximate_accelerators=frozenset(approximate_accelerators),
            ),
            max_input_tokens=MAX_POSITIONS,
            kernel_variants=base.kernel_variants,
            requires=backbone.requires,
            static_media=base.segments,
            unloaded_parameters=unloaded,
        )

    def load(
        self, package: VerifiedPackage, spec: ModelSpec, engine_model: EngineModel
    ) -> MobiusModel:
        from safetensors.torch import load_file

        details: MobiusPackage = package.details["package"]
        decision = details.decision
        base = BASES[decision["base_family"]]
        temperatures = _temperatures(decision.get("temperature"))
        readout = load_file(str(details.root / "readout.safetensors"))[
            "readout"
        ].float()
        hidden = int(spec.backbone.config["hidden_size"])
        if tuple(readout.shape) != (255, hidden):
            raise PackageError(
                f"the readout is {tuple(readout.shape)}, not (255, {hidden})"
            )
        fingerprint = details.root / "FINGERPRINT.json"
        if fingerprint.exists():
            expected = read_json(fingerprint, mapping=True).get("readout")
            digest = hashlib.sha256(readout.contiguous().numpy().tobytes()).hexdigest()
            if expected and digest != expected:
                raise PackageError(
                    f"the readout's sha256 {digest[:12]} is not FINGERPRINT.json's"
                )
        tokenizer = Tokenizer.from_file(str(details.root / "tokenizer.json"))
        encoder = base.encoder(details.root, decision["codes"])
        if encoder.code_ids() != list(decision["code_token_ids"]):
            raise PackageError(
                "decision_config.json's code token IDs are not the tokenizer's"
            )
        images: Images | None = None
        image_token = -1
        if (
            VISION_TOWER in spec.towers
            and base.vision is not None
            and details.processor is not None
        ):
            images = base.vision.images(details.processor)
            image_token = int(details.config["image_token_id"])
            if tokenizer.token_to_id(base.vision.token) != image_token:
                raise PackageError(
                    f"config.json's image_token_id is not the tokenizer's {base.vision.token}"
                )
        transform = decision["logit_transform"]
        multiplier, softcap = float(transform["multiplier"]), transform.get("softcap")
        loaded: dict[str, Extension] = {}
        for extension in details.extensions.values():
            if extension.kind in ext.BOXES and images is None:
                # A load that reads no images leaves box and track unanswered, as their packages read images.
                continue
            tensors = load_file(str(extension.root / "heads.safetensors"))
            unknown = sorted(set(tensors) - set(ext.HEADS))
            if unknown:
                raise PackageError(
                    f"extensions/{extension.name}'s heads hold {unknown[0]}"
                )
            heads = ext.Heads(
                tensors,
                multiplier,
                softcap,
                extension.spec.get("temperature"),
                engine_model.device,
                points=extension.kind not in ext.BOXES,
            )
            if tuple(heads.readout.shape) != (255, hidden):
                raise PackageError(
                    f"extensions/{extension.name}'s readout is {tuple(heads.readout.shape)}, not (255, {hidden})"
                )
            layers = int(spec.backbone.config["num_hidden_layers"])
            loaded[extension.kind] = Extension(
                extension,
                heads,
                layers - extension.fork if extension.fork else None,
            )
        parameters = engine_model.parameter_count() + readout.numel()
        expected, without = package.loaded_parameters, ""
        if details.vision is not None and images is None:
            log.warning(
                "%s reads no images, video or PDF pages, and answers no box or track question: "
                "their resize needs PyTorch 2.12 or later, and this is %s",
                package.model_name,
                torch.__version__,
            )
            if expected is not None:
                expected -= safetensors_elements(details.vision)
                without = " without its vision tower"
        if expected is not None and parameters != expected:
            raise PackageError(
                f"loaded {parameters:,} parameters; the pinned revision has {expected:,}{without}"
            )
        info = ModelInfo(
            id=package.model_name,
            family=self.name,
            repo=package.ref.repo_id,
            revision=package.ref.revision,
            model_sha256=package.model_sha256,
            manifest_sha256=package.manifest_sha256,
            surfaces=tuple(sorted(self.surfaces)),
            question_types=("noul", "choice", "score", "set", *sorted(loaded)),
            limits={
                "max_input_tokens": MAX_POSITIONS,
                "max_request_tokens": MAX_TOKENS,
                "max_questions": MAX_QUESTIONS,
                "min_options": 1,
                "max_options": media.MAX_OPTIONS,
                "min_levels": 1,
                "max_levels": media.MAX_LEVELS,
            },
            licence=package.licence,
            parameters=parameters,
            dtype="bf16/fp32-readout" if engine_model.device.type != "cpu" else "fp32",
            modalities=("text", "image", "video") if images else ("text",),
            image_placements=("state",) if images else (),
            usage="state_once",
        )
        added = [
            token.content for token in tokenizer.get_added_tokens_decoder().values()
        ]
        return MobiusModel(
            info,
            engine_model,
            readout.to(engine_model.device),
            multiplier,
            softcap,
            encoder,
            temperatures,
            frozenset(added if base.refuses_control_tokens else ()),
            extensions=loaded,
            images=images,
            image_token=image_token,
            question_list=QuestionList.of(
                decision.get("question_list"), base.always_lists
            ),
            lists_lines=base.always_lists,
            images_only=base.images_only,
            zoom=_zoom(decision),
        )

    def golden(self, package: VerifiedPackage) -> list[dict[str, Any]]:
        return builtin.golden(
            package.model_sha256,
            SURFACE,
            {"state": GOLDEN_STATE, "questions": GOLDEN_QUESTIONS},
        )


@dataclass(frozen=True)
class Extension:
    """A loaded extension package, its heads, and the first layer whose state rows a forked package adapts."""

    package: ext.Package
    heads: ext.Heads
    fork_from: int | None = None


@dataclass
class ExtensionRead:
    """One type's extension questions of a request; their branches are the plan's items from ``first`` on."""

    kind: str
    names: list[str]
    questions: list[dict[str, Any]]
    encoded: ext.Encoded
    first: int


@dataclass
class BoxRead:
    """One read of box or track questions: ``predict_box``'s request, or one of ``predict_track``'s windows (a box
    ``at`` a time of a video: its one moment). ``request`` is the release's record ``decide`` reads; the read's
    branches are the plan's items from ``first`` on."""

    kind: str
    names: list[str]
    request: BX.BoxRequest
    items: list[tuple[str, dict[str, Any], Any]]
    first: int
    at: float | None = None
    # Whether one block reads every moment, five readouts each (a ``d4-ext/2`` track package), not two blocks a moment.
    joined: bool = False

    def reads(self, results: Sequence[Any]) -> list[Any]:
        """What each branch of ``request`` read: a result each, or their shares of the one block's."""
        if not self.joined:
            return list(results[self.first : self.first + len(self.request.kinds)])
        found = results[self.first]
        if found is None:
            return [None]
        size = len(MARKS)
        return [
            part
            for at in range(0, len(found), size)
            for part in (found[at : at + 1], found[at + 1 : at + size])
        ]


@dataclass
class MobiusPlan(RequestPlan["MobiusItem"]):
    """A request's plan, with each ``set`` question's labels and threshold, and its extension reads."""

    sets: dict[str, tuple[list[str], float]] = field(default_factory=dict)
    extensions: list[ExtensionRead] = field(default_factory=list)
    boxes: list[BoxRead] = field(default_factory=list)
    # The extensions' state text, and its map back to the request's strings (when it is the state's text).
    body: str = ""
    locate: Callable[[int, int], dict[str, Any] | None] | None = None
    # A span or verify question's spans kept to the parts it reads (``MobiusModel._span_part``), by question name.
    span_part: Callable[[list[dict[str, Any]], str], list[dict[str, Any]]] | None = None


@dataclass(frozen=True)
class MobiusState:
    """A state block: its token IDs (shared by every question that reads it), the positions of its state-text
    tokens a pointer head scores, a forked state's adapter and first adapted layer, and its images; ``blocks``
    is how many blocks the request branches from it."""

    ids: tuple[int, ...]
    reads: tuple[int, ...] = ()
    fork: tuple[str, int] | None = None
    media: ImageInputs | None = field(default=None, compare=False)
    blocks: int = field(default=0, compare=False)
    # Core questions and extension branches both continue from it, in forwards of their own: the engine keeps it between them.
    kept: bool = field(default=False, compare=False)
    serial: int = field(default_factory=itertools.count().__next__, compare=False)

    @property
    def key(self) -> Hashable:
        """What lets two requests share one encoding of the state: an equal record, no images, and nothing left to
        read behind it in a later forward, for which the engine keeps it under the request's own ``serial``.
        """
        return self if self.media is None and not self.kept else self.serial


@dataclass(frozen=True)
class Preamble:
    """A segment between a state and the branches of one package, which all continue from it: its token IDs, its
    package's adapter and the positions in it a pointer reads."""

    ids: tuple[int, ...]
    adapter: str | None
    reads: tuple[int, ...] = ()


@dataclass(frozen=True)
class MobiusItem:
    """One branch: its state, its block's token IDs and how its answer reads. A core question's
    item has no ``extension``; an extension branch names its package type, its adapter and whether it points.
    A box branch's ``readouts`` are its top, bottom and left edges' offsets back from its last token. With a
    ``preamble`` the row is the state's, the preamble's and the block's.
    """

    question_id: str
    task_type: str
    block: list[int]
    keys: list[str]
    descriptions: list[Any]
    state: MobiusState
    cost: int
    extension: str | None = None
    adapter: str | None = None
    pointer: bool = False
    readouts: tuple[int, ...] = ()
    preamble: Preamble | None = None
    # How many codes each readout is over, where they differ (a track block's).
    codes: tuple[int, ...] = ()

    @property
    def ids(self) -> list[int]:
        """Its row alone: the state's token IDs, its preamble's, then its block's."""
        front = self.preamble.ids if self.preamble is not None else ()
        return [*self.state.ids, *front, *self.block]


@dataclass
class Tree:
    """The segments of a forward as they are added (``SegmentBatch``)."""

    ids: list[list[int]] = field(default_factory=list)
    parents: list[int | None] = field(default_factory=list)
    reads: list[tuple[int, ...]] = field(default_factory=list)
    adapters: list[tuple[str, int] | None] = field(default_factory=list)
    media: list[ImageInputs | None] = field(default_factory=list)
    keys: list[Hashable | None] = field(default_factory=list)

    def add(
        self,
        ids: Sequence[int],
        reads: Sequence[int],
        adapter: tuple[str, int] | None,
        parent: int | None = None,
        media: ImageInputs | None = None,
        key: Hashable | None = None,
    ) -> int:
        """One more segment; its number, for the segments that continue from it."""
        self.ids.append(list(ids))
        self.parents.append(parent)
        self.reads.append(tuple(reads))
        self.adapters.append(adapter)
        self.media.append(media)
        self.keys.append(key)
        return len(self.ids) - 1

    def batch(self) -> SegmentBatch:
        shown = any(entry is not None for entry in self.media)
        return SegmentBatch(
            self.ids,
            self.parents,
            self.reads,
            self.adapters,
            self.media if shown else None,
            self.keys,
        )


# A core question's option probabilities; a text extension branch's, with its pointer's token probabilities; a box
# or track branch's distribution per readout (a box's four edges in ``mobius_boxes.EDGES`` order).
Read = list[float] | tuple[list[float], list[float] | None] | list[torch.Tensor] | None


class MobiusModel(DecisionModel[MobiusItem, Read]):
    # ``run`` encodes each state of a batch once, so the batcher packs whole requests into forwards (Decision
    # 3.0's state-once batching). Rows lie back to back, so a forward costs the sum of its rows. A request past
    # the batcher's token budget is split where its state can be kept between forwards (``context_split``), so
    # it is still encoded once; an engine that keeps none runs it as one forward.
    shared_context_default = True
    merges_shared_batches = True
    splits_forwards = True
    packs_merged_rows = True
    # mobius_media reads the request's images, videos and PDFs itself, by the spec's rules, and a request may lower
    # the size it reads them at.
    reads_assets = True
    request_options = frozenset({"max_image_pixels"})

    def __init__(
        self,
        info: ModelInfo,
        engine_model: EngineModel,
        readout: torch.Tensor,
        multiplier: float,
        softcap: float | None,
        encoder: Encoder,
        temperatures: dict[str, Temperature],
        control_tokens: frozenset[str],
        extensions: Mapping[str, Extension] | None = None,
        images: Images | None = None,
        image_token: int = -1,
        question_list: QuestionList | None = None,
        lists_lines: bool = False,
        images_only: str | None = None,
        zoom: Zoom | None = None,
    ) -> None:
        self.info = info
        self.engine_model = engine_model
        self.readout = readout
        self.multiplier = multiplier
        self.softcap = softcap
        self.encoder = encoder
        self.temperatures = temperatures
        self.control_tokens = control_tokens
        self.extensions = dict(extensions or {})
        self.images = images
        self.image_token = image_token
        self.question_list = question_list or QuestionList()
        # Whether its limit counts the list's lines, a set's labels each, or the request's questions.
        self.lists_lines = lists_lines
        self.images_only = images_only
        # What a request's small images are enlarged to (``image_min_pixels``, ``image_max_zoom``).
        self.zoom = zoom or Zoom()
        # Whether the packages say themselves where their rows stand (``d4-ext/2``, ``extension_layout.py``).
        self.segmented = any(e.package.design for e in self.extensions.values())
        self.batch_invariant = False

    def forward_token_budget(self) -> int | None:
        return self.engine_model.max_forward_tokens()

    def plan_surface(
        self, surface: str, request: SurfaceRequest
    ) -> SurfacePlan[MobiusItem]:
        """A spec ``mobius/1.0`` request read by ``mobius_media`` and its core questions rendered; its front
        images and videos are assets in front of its state (``place_media``)."""
        if surface != SURFACE:
            raise UnsupportedSurfaceError(surface, self.info.id)
        body = request.body
        if "state" not in body:
            raise ValueError("state is required")
        if body.get("images") or body.get("videos"):
            body = place_media(body)
        try:
            prepared = media.prepare(
                body["state"],
                body.get("questions"),
                body.get("assets"),
                body.get("roles"),
                self.control_tokens,
                max_image_pixels=request.options.get("max_image_pixels"),
                max_questions=MAX_QUESTIONS,
            )
        except media.MediaError as exc:
            if exc.reason in (
                "asset_malformed",
                "asset_unreferenced",
                "asset_reference",
            ):
                raise RequestError(exc.reason, exc.message, exc.limit) from exc
            raise ValueError(exc.message) from exc
        state_text = prepared.state.text
        counts: list[int] = []
        inputs = None
        most: int | None = request.options.get("max_image_pixels")
        if prepared.visuals:
            if self.images is None:
                raise RuntimeMediaError(
                    "image_unsupported",
                    f"model {self.info.id} reads no images in this runtime: its package has no vision pack, "
                    "or PyTorch is older than 2.12",
                )
            # Box and track questions prepare what they read, unless a core question has the state read already.
            if any(
                question["type"] not in media.EXTENSION_TYPES
                for question in prepared.questions.values()
            ):
                # A video's frames keep their size: they are many, and a track reads them as they are.
                pixels, grids = self._patches(
                    [visual.image for visual in prepared.visuals],
                    [
                        self.zoom.within(most) if visual.time is None else Zoom()
                        for visual in prepared.visuals
                    ],
                )
                counts = [self.images.tokens(grid) for grid in grids]
                inputs = self._shown(pixels, grids, self.image_token)
            if (
                self.images_only is not None
                and all(
                    visual.page is None and visual.time is None
                    for visual in prepared.visuals
                )
                and IMAGES_ONLY.fullmatch(state_text.strip())
            ):
                state_text = self.images_only
        plan = self._plan(
            prepared, body["questions"], body["state"], state_text, counts, inputs, most
        )
        return self._surface(request, plan, {})

    def plan(
        self, state: Any, questions: dict[str, Any], scan: int | None = None
    ) -> RequestPlan[MobiusItem]:
        prepared = media.prepare(
            state,
            questions,
            control_tokens=self.control_tokens,
            max_questions=MAX_QUESTIONS,
        )
        return self._plan(prepared, questions, state)

    def _unsupported(self, kind: str, package: str | None = None) -> dict[str, Any]:
        """A question whose package is not loaded (a box ``at`` a time of a video reads the track package)."""
        package = package or kind
        reason = (
            f"{package}_unsupported"
            if package in ("box", "track")
            else "type_unsupported"
        )
        message = f"model {self.info.id} has no {package} package"
        if package != kind:
            message += f", which reads a {kind} on a video"
        return question_error(kind, QuestionError(INVALID_QUESTION, message, reason))

    def _plan(
        self,
        prepared: media.Prepared,
        questions: Mapping[str, Any],
        state: Any,
        state_text: str | None = None,
        images: Sequence[int] = (),
        inputs: ImageInputs | None = None,
        most: int | None = None,
    ) -> MobiusPlan:
        """``_render``, whose encoder reads what several question types show alike once (``qwen_prompt.py``)."""
        remembering = getattr(self.encoder, "remembering", nullcontext)
        with remembering():
            return self._render(
                prepared, questions, state, state_text, images, inputs, most
            )

    def _render(
        self,
        prepared: media.Prepared,
        questions: Mapping[str, Any],
        state: Any,
        state_text: str | None = None,
        images: Sequence[int] = (),
        inputs: ImageInputs | None = None,
        most: int | None = None,
    ) -> MobiusPlan:
        """Every core question of the request rendered state-once; a ``set`` becomes one yes/no branch per
        label (spec section 4.2), answered under ``<id>.<label>``; a type without its package fails alone,
        before anything else about it is checked. Extension questions are read by their packages
        (``_extension_plan``).

        The state lists the core questions in front of its text (``prompt.header``) in a request of up to
        ``LISTED_QUESTIONS`` questions. A longer request has no list: its questions are answered each on
        its own, as accurately as a list that long answers them and at three quarters of the tokens
        (docs/records/rocm-mobius-1-many-questions.md). On a base whose packages were only ever trained with the
        list (``Base.always_lists``) a longer request is read in groups of that many questions instead, each
        with its own list and its own read of the state; and a package may say either (``question_list``). A
        list that would take the request past what the model reads is left out.
        """
        errors = dict(prepared.errors)
        entries: list[tuple[str, dict[str, Any]]] = []
        question_ids: list[str] = []
        sets: dict[str, tuple[list[str], float]] = {}
        asked_extensions: dict[str, list[str]] = {}
        for qid, asked in questions.items():
            kind = asked.get("type") if isinstance(asked, Mapping) else None
            question = prepared.questions.get(qid)
            if kind in media.EXTENSION_TYPES:
                question_ids.append(qid)
                package = (
                    "track" if kind == "box" and asked.get("at") is not None else kind
                )
                if package not in self.extensions:
                    errors[qid] = self._unsupported(kind, package)
                elif question is not None:
                    asked_extensions.setdefault(package, []).append(qid)
                continue
            if question is None:
                question_ids.append(qid)
                continue
            kind = question["type"]
            if kind == "set":
                labels = list(question["criteria"])
                sets[qid] = (labels, float(question.get("threshold", SET_THRESHOLD)))
                for label, branch in set_branches(question):
                    entries.append((f"{qid}.{label}", branch))
                    question_ids.append(f"{qid}.{label}")
                continue
            question_ids.append(qid)
            if kind in CORE_TYPES:
                entries.append((qid, question))
            else:
                errors[qid] = self._unsupported(kind)
        rule = self.question_list
        size = rule.most if rule.groups else max(1, len(entries))
        groups = [entries[at : at + size] for at in range(0, len(entries), size)]
        asked_lines = len(entries) if self.lists_lines else len(questions)
        lists = rule.groups or asked_lines <= rule.most
        text = prepared.state.text if state_text is None else state_text
        whole: Rows | None = None
        if groups and lists and not rule.groups:
            # A list that would take the request past what the model reads is left out.
            core = [question for _, question in groups[0]]
            whole = self.encoder.rows(text, core, self.encoder.listed(core), images)
            lists = _fits(whole)
        listed = [question for _, question in groups[0]] if groups and lists else []
        items: list[MobiusItem] = []
        tokens = 0
        for group in groups:
            core = [question for _, question in group]
            lines = self.encoder.listed(core if lists else [])
            rows = (
                whole
                if whole is not None and lists
                else self.encoder.rows(text, core, lines, images)
            )
            tokens += _check_tokens(
                len(rows.state), [len(b) for b in rows.blocks], tokens
            )
            core_state = MobiusState(rows.state, media=inputs, blocks=len(rows.blocks))
            share = len(rows.state) // len(rows.blocks)
            for (rid, question), block in zip(group, rows.blocks, strict=True):
                keys, _ = options(question)
                legend = (
                    list(question["criteria"]) if question["type"] == "score" else []
                )
                items.append(
                    MobiusItem(
                        rid,
                        question["type"],
                        block,
                        keys,
                        legend,
                        core_state,
                        len(block) + share,
                    )
                )
        plan = MobiusPlan(
            question_ids=question_ids,
            items=items,
            errors=errors,
            input_tokens=tokens,
            complete_inputs=frozenset(
                qid
                for qid in questions
                if qid in prepared.questions
                and qid not in sets
                and prepared.questions[qid].get("require_full_input") is True
                and qid not in errors
            ),
            sets=sets,
        )
        text_kinds = {k: v for k, v in asked_extensions.items() if k not in ext.BOXES}
        if text_kinds and self.segmented:
            order = [name for name in questions if name in prepared.questions]
            read = (listed, items[0].state) if items and inputs is None else None
            self._segment_plan(plan, prepared, state, text_kinds, order, read)
        elif text_kinds:
            self._extension_plan(plan, prepared, state, text_kinds)
        box_kinds = {k: v for k, v in asked_extensions.items() if k in ext.BOXES}
        if box_kinds:
            shared = (
                (listed, images, items[0].state) if items and self.segmented else None
            )
            self._box_plan(plan, prepared, text, box_kinds, state, shared, most)
        if self.segmented and asked_extensions:
            plan.items = _counted(plan.items)
        return plan

    def _extension_plan(
        self,
        plan: MobiusPlan,
        prepared: media.Prepared,
        state: Any,
        asked: Mapping[str, list[str]],
    ) -> None:
        """Each type's questions as its package reads them (``modeling_mobius._extensions``): their branches over
        the extensions' state (the request's state, or its text when it shows an image or holds a PDF's text),
        rendered without a header and encoded once for every unforked type; a question its package cannot read
        fails alone, and so does every question of a type when the request cannot be rendered for it.
        """
        # a PDF read as text adds no visuals, but its text layer is in the state text all the same
        reads_pdf = any(kind == "pdf" for kind, _ in prepared.state.sources)
        text_state = prepared.state.text if prepared.visuals or reads_pdf else state
        plan.body = describe(text_state)
        plan.locate = (
            prepared.state.locate if plan.body == prepared.state.text else None
        )
        reads: list[tuple[str, list[str], list[dict[str, Any]], ext.Encoded]] = []
        for kind, names in asked.items():
            extension = self.extensions[kind]
            spec = extension.package.spec
            questions: list[dict[str, Any]] = []
            keep: list[str] = []
            for name in names:
                question = ext.question(
                    kind, prepared.questions[name], prepared.role_keys, spec
                )
                if isinstance(question, str):
                    plan.errors[name] = media.question_error(
                        kind, "question_malformed", question
                    )
                    continue
                questions.append(question)
                keep.append(name)
            if not questions:
                continue
            try:
                encoded = ext.encode(
                    self.encoder,
                    text_state,
                    questions,
                    word_targets=bool(spec.get("word_targets")),
                )
            except ValueError as exc:
                for name in keep:
                    plan.errors[name] = media.question_error(
                        kind,
                        "question_malformed",
                        f"the {kind} extension could not read this request: {exc}",
                    )
                continue
            reads.append((kind, keep, questions, encoded))
        if not reads:
            return
        state_ids = reads[0][3].state_ids
        if any(encoded.state_ids != state_ids for *_, encoded in reads):
            raise RuntimeError(
                "the extension types of one request read different states"
            )
        positions = next(
            (tuple(e.text.span_pos) for *_, e in reads if e.text.span_pos), ()
        )
        items = list(plan.items)
        # Every unforked type reads one encoding of the state; a forked type encodes its own, its adapter on the
        # state's rows from its fork's layer up.
        branches: dict[tuple[str, int] | None, int] = {}
        forks: list[tuple[str, int] | None] = []
        for kind, _, _, encoded in reads:
            extension = self.extensions[kind]
            adapter = extension.package.adapter
            fork = (
                (adapter, extension.fork_from)
                if adapter is not None and extension.fork_from is not None
                else None
            )
            forks.append(fork)
            branches[fork] = branches.get(fork, 0) + len(encoded.branches)
        states = {
            fork: MobiusState(state_ids, positions, fork=fork, blocks=count)
            for fork, count in branches.items()
        }
        for (kind, names, questions, encoded), fork in zip(reads, forks, strict=True):
            adapter = self.extensions[kind].package.adapter
            plan.extensions.append(
                ExtensionRead(kind, names, questions, encoded, len(items))
            )
            share = len(state_ids) // max(1, len(encoded.branches))
            for branch in encoded.branches:
                _check_tokens(len(state_ids), [len(branch.block)])
                items.append(
                    MobiusItem(
                        names[branch.item],
                        branch.question["type"],
                        branch.block,
                        ext.option_keys(branch.question),
                        [],
                        states[fork],
                        len(branch.block) + share,
                        extension=kind,
                        adapter=adapter,
                        pointer=branch.pointer,
                    )
                )
        plan.items = items
        plan.input_tokens += len(states) * len(state_ids) + sum(
            len(item.block) for item in items if item.extension is not None
        )
        if "span" in asked or "verify" in asked:
            plan.span_part = lambda spans, name: ext.span_part(
                spans, prepared.questions[name], prepared, state
            )

    def _segment_plan(
        self,
        plan: MobiusPlan,
        prepared: media.Prepared,
        state: Any,
        asked: Mapping[str, list[str]],
        order: Sequence[str],
        core: tuple[Sequence[dict[str, Any]], MobiusState] | None,
    ) -> None:
        """``_extension_plan`` for packages that say where their rows stand (``extension_layout.py``): behind the
        core's own read of the state (``core``: the questions it lists and its block), which every such type
        shares, or behind a read of their own, which every type with the same adapter and design shares. ``order``
        is the request's, which a header follows.
        """
        reads_pdf = any(kind == "pdf" for kind, _ in prepared.state.sources)
        text_state = state
        if prepared.visuals or reads_pdf:
            text_state = _as_shown(state, prepared.state.text)
        plan.body = describe(text_state)
        if plan.body == prepared.state.text:
            plan.locate = prepared.state.locate
        else:
            core = None
        wanted: dict[str, tuple[list[str], list[dict[str, Any]]]] = {}
        # What a shared read's header lists: every branch question of its types, in request order.
        headers: dict[Hashable, list[dict[str, Any]]] = {}
        kinds = {name: kind for kind, names in asked.items() for name in names}
        for name in (n for n in order if n in kinds):
            kind = kinds[name]
            package = self.extensions[kind].package
            question = ext.question(
                kind, prepared.questions[name], prepared.role_keys, package.spec
            )
            if isinstance(question, str):
                plan.errors[name] = media.question_error(
                    kind, "question_malformed", question
                )
                continue
            names, questions = wanted.setdefault(kind, ([], []))
            names.append(name)
            questions.append(question)
            headers.setdefault(package.read_key, []).extend(
                branch for *_, branch in ext.plan_of(text_state, [question])
            )
        states = {} if core is None else {core[1].key: core[1]}
        # The types behind the core's read come first, next to its questions.
        for kind, (names, questions) in sorted(
            wanted.items(), key=lambda entry: self.extensions[entry[0]].package.fork
        ):
            extension = self.extensions[kind]
            listed = headers[extension.package.read_key]
            behind = core if not extension.package.fork else None
            try:
                read = ext.segments(
                    cast(QwenPromptEncoder, self.encoder).layout,
                    extension.package,
                    text_state,
                    questions,
                    () if behind is None else behind[0],
                    listed,
                )
            except ValueError as exc:
                for name in names:
                    plan.errors[name] = media.question_error(
                        kind,
                        "question_malformed",
                        f"the {kind} extension could not read this request: {exc}",
                    )
                continue
            self._add_segments(plan, extension, names, questions, read, behind, states)
        if "span" in asked or "verify" in asked:
            plan.span_part = lambda spans, name: ext.span_part(
                spans, prepared.questions[name], prepared, state
            )

    @staticmethod
    def _add_segments(
        plan: MobiusPlan,
        extension: Extension,
        names: list[str],
        questions: list[dict[str, Any]],
        read: ext.Encoded,
        behind: tuple[Sequence[dict[str, Any]], MobiusState] | None,
        states: dict[Hashable, MobiusState],
    ) -> None:
        """One type's branches as items: behind the core's state, or a state of their own, which types that read it
        alike share (``states``)."""
        package, units = extension.package, read.units
        design, adapter = package.design, package.adapter
        assert design is not None
        reads = units.reads if units is not None else ()
        if behind is not None:
            root = behind[1]
            if root.ids != read.state_ids:
                raise RuntimeError(
                    "an extension's questions do not share the core's state block"
                )
        elif adapter is not None and extension.fork_from is not None:
            root = MobiusState(read.state_ids, reads, (adapter, extension.fork_from))
        else:
            root = MobiusState(read.state_ids)
        if root.key not in states:
            states[root.key] = root
            plan.input_tokens += len(root.ids)
        root = states[root.key]
        preamble = None
        if read.preamble:
            preamble = Preamble(
                read.preamble, adapter, reads if design.read == "pre" else ()
            )
        plan.extensions.append(
            ExtensionRead(package.kind, names, questions, read, len(plan.items))
        )
        front = len(root.ids) + len(read.preamble)
        share = front // max(1, len(read.branches))
        plan.input_tokens += len(read.preamble)
        items = list(plan.items)
        for branch in read.branches:
            _check_tokens(front, [len(branch.block)])
            plan.input_tokens += len(branch.block)
            items.append(
                MobiusItem(
                    names[branch.item],
                    branch.question["type"],
                    branch.block,
                    ext.option_keys(branch.question),
                    [],
                    root,
                    len(branch.block) + share,
                    extension=package.kind,
                    adapter=adapter,
                    pointer=branch.pointer,
                    preamble=preamble,
                )
            )
        plan.items = items

    def _box_plan(
        self,
        plan: MobiusPlan,
        prepared: media.Prepared,
        state_text: str,
        asked: Mapping[str, list[str]],
        state: Any,
        core: tuple[Sequence[dict[str, Any]], Sequence[int], MobiusState] | None = None,
        most: int | None = None,
    ) -> None:
        """Box and track questions as their packages read them (``modeling_mobius._extensions``,
        ``mobius_ext_serve.predict_box`` and ``predict_track``), each read in a state of its own, with no header
        (a box package that says where its rows stand continues from the core's own read of the images instead,
        ``core``: its questions, its images' tokens and its block):

        - a request's box questions over its image capped at ``BOX_PIXELS``, with the core questions' state text;
        - a track question over its video's frames sampled at twice its rate a second, in windows of
          ``WINDOW_FRAMES`` frames capped at ``FRAME_PIXELS``, each window's video line leading the state's text,
          each moment a presence and a box branch; a box ``at`` a time of a video is its window's nearest moment.

        Every question of a type fails alone when the request cannot be read for that type.
        """
        items = list(plan.items)
        for kind, names in asked.items():
            try:
                if kind == "box":
                    pictures = [
                        BX.cap_image(visual.image, BX.BOX_PIXELS)
                        for visual in prepared.visuals
                    ]
                    part = [
                        (
                            "box",
                            {
                                "type": "box",
                                "instructions": prepared.questions[name][
                                    "instructions"
                                ],
                            },
                            None,
                        )
                        for name in names
                    ]
                    # The core's read serves the boxes too where it reads the images at the size they need.
                    forked = self.extensions[kind].fork_from is not None
                    zoom = self._box_zoom(kind).within(most)
                    same = zoom.pixels == self.zoom.within(most).pixels
                    behind = core if same and not forked else None
                    reads = [
                        self._box_read(
                            kind,
                            names,
                            state_text,
                            pictures,
                            part,
                            behind=behind,
                            zoom=zoom,
                        )
                    ]
                elif self.segmented:
                    reads = self._video_reads(prepared, state, names)
                else:
                    reads = [
                        read
                        for name in names
                        for read in self._track_reads(prepared, name)
                    ]
            except (ValueError, OSError) as exc:
                for name in names:
                    plan.errors[name] = media.question_error(
                        kind,
                        "question_malformed",
                        f"the {kind} extension could not read this request: {exc}",
                    )
                continue
            for read, branches, tokens in reads:
                read.first += len(items)
                plan.boxes.append(read)
                items += branches
                plan.input_tokens += tokens
        plan.items = items

    def _track_reads(
        self, prepared: media.Prepared, name: str
    ) -> list[tuple[BoxRead, list[MobiusItem], int]]:
        """A track question's windows, or the one window of a box ``at`` a time of a video
        (``modeling_mobius._track``, ``mobius_ext_serve.predict_track``)."""
        question = prepared.questions[name]
        asset = prepared.assets[prepared.targets[name].asset]
        rate = question.get("rate", 1) if question["type"] == "track" else 1
        frames = media.video_frames(asset, media.sample_times(asset.duration, rate))
        return self._track_windows(
            name,
            question["instructions"],
            BX.VIDEO_LINE.sub("", prepared.state.text).strip(),
            frames,
            media.PAIR * rate,
            0.0,
            float(question["at"]) if question["type"] == "box" else None,
        )

    def _track_windows(
        self,
        name: str,
        target: str,
        base: str,
        frames: Sequence[Any],
        fps: float,
        start: float,
        at: float | None = None,
    ) -> list[tuple[BoxRead, list[MobiusItem], int]]:
        """``mobius_ext_serve.predict_track``'s reads of ``frames`` (``fps`` a second from ``start``): a window of
        ``WINDOW_FRAMES`` frames each, its video line leading ``base``, a moment per frame pair; with ``at``, the
        window holding that time and its nearest moment only."""
        reads = []
        for chunk, moments, marks in _windows(frames, fps, start, at):
            asked = {"type": "track", "instructions": target, "moments": marks}
            first = moments[0]["t"] - (BX.PAIR - 1) / 2 / fps
            state = BX.video_state(base, 1, len(chunk), fps, first)
            reads.append(
                self._box_read(
                    "track", [name], state, chunk, [("track", asked, None)], at
                )
            )
        return reads

    def _video_reads(
        self, prepared: media.Prepared, state: Any, names: Sequence[str]
    ) -> list[tuple[BoxRead, list[MobiusItem], int]]:
        """Track questions, and boxes ``at`` a time of a video, as a ``d4-ext/2`` package reads them: the windows and
        moments of ``_track_windows``, a window in the base's own video form and without a header, and one block a
        target that reads every moment. Tracks of one video at one rate share its windows.
        """
        encoder = cast(QwenPromptEncoder, self.encoder)
        images = cast(QwenImageProcessor, self.images)
        package = self.extensions["track"]
        shared: dict[tuple[str, int, float | None], list[str]] = {}
        for name in names:
            question = prepared.questions[name]
            at = float(question["at"]) if question["type"] == "box" else None
            rate = question.get("rate", 1) if at is None else 1
            key = (prepared.targets[name].asset, int(rate), at)
            shared.setdefault(key, []).append(name)
        out = []
        for (reference, rate, at), group in shared.items():
            asset, fps = prepared.assets[reference], media.PAIR * rate
            rest = _beside(state, reference, prepared.state.text)
            frames = media.video_frames(asset, media.sample_times(asset.duration, rate))
            for chunk, marks, wanted in _windows(frames, fps, 0.0, at):
                pixels, grids = images.moments(chunk)
                rows, readouts = encoder.tracks(
                    rest,
                    [mark["t"] for mark in marks],
                    [images.tokens(grid) for grid in grids],
                    [
                        (
                            prepared.questions[name]["instructions"],
                            [mark["t"] for mark in wanted],
                        )
                        for name in group
                    ],
                )
                adapter, first = package.package.adapter, package.fork_from
                read = MobiusState(
                    rows.state,
                    fork=(adapter, first) if adapter and first is not None else None,
                    media=self._shown(pixels, grids, encoder.video_token()),
                )
                _check_tokens(len(rows.state), [len(block) for block in rows.blocks])
                tokens = len(rows.state)
                for name, block, offsets in zip(
                    group, rows.blocks, readouts, strict=True
                ):
                    asked = {
                        "type": "track",
                        "instructions": prepared.questions[name]["instructions"],
                        "moments": wanted,
                    }
                    entries = BX.branches("track", asked)
                    request = BX.BoxRequest(
                        "serve#track",
                        list(rows.state),
                        [block],
                        [],
                        ["track"] * len(entries),
                        [entry["kind"] for entry in entries],
                        [None] * len(entries),
                        [],
                        plan=[
                            {"item": 0, "moment": entry["moment"]} for entry in entries
                        ],
                    )
                    item = MobiusItem(
                        name,
                        "track",
                        block,
                        [],
                        [],
                        read,
                        len(block) + len(rows.state) // len(group),
                        extension="track",
                        adapter=adapter,
                        readouts=offsets,
                        codes=(2, *[boxes.BINS] * len(boxes.EDGES)) * len(wanted),
                    )
                    items = [("track", asked, None)]
                    out.append(
                        (
                            BoxRead("track", [name], request, items, 0, at, True),
                            [item],
                            len(block) + tokens,
                        )
                    )
                    tokens = 0
        return out

    def _patches(
        self, images: Sequence[Any], zooms: Sequence[Zoom]
    ) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
        """The images' patch rows and grids, the small ones enlarged where the package says so."""
        assert self.images is not None
        if not any(zoom.pixels for zoom in zooms):
            return self.images(list(images))
        return cast(QwenImageProcessor, self.images)(list(images), zooms)

    def _shown(
        self, pixels: torch.Tensor, grids: list[tuple[int, int, int]], token: int
    ) -> ImageInputs:
        """The tower's input for rows of ``_patches`` or of a video's moments, at the placeholders ``token``."""
        levels = getattr(self.images, "levels", None)
        return ImageInputs(pixels, grids, token, VISION_TOWER, levels=levels)

    def _box_zoom(self, kind: str) -> Zoom:
        """What a box package reads small images at (``Design.min_pixels``)."""
        design = self.extensions[kind].package.design
        return Zoom(design.min_pixels if design is not None and kind == "box" else 0)

    def _box_read(
        self,
        kind: str,
        names: Sequence[str],
        state: str,
        pictures: Sequence[Any],
        part: list[tuple[str, dict[str, Any], Any]],
        at: float | None = None,
        behind: (
            tuple[Sequence[dict[str, Any]], Sequence[int], MobiusState] | None
        ) = None,
        zoom: Zoom | None = None,
    ) -> tuple[BoxRead, list[MobiusItem], int]:
        """One read (``mobius_ext_boxes.encode`` with no core questions): its pictures in front of ``state``, a
        row per branch (``mobius_ext_boxes.branches``), its branches as items on the package's adapter, and the
        tokens it takes. ``names``: the question of each of ``part``'s items. ``behind``: the core questions, image
        tokens and state block its branches continue from instead of a read of their own. ``zoom``: what its small
        pictures are enlarged to.
        """
        if self.images is None:
            raise ValueError("this load of the model reads no images")
        listed: Sequence[dict[str, Any]] = ()
        inputs = None
        if behind is None:
            pixels, grids = self._patches(pictures, [zoom or Zoom()] * len(pictures))
            counts: Sequence[int] = [self.images.tokens(grid) for grid in grids]
            inputs = self._shown(pixels, grids, self.image_token)
        else:
            listed, counts, _ = behind
        entries = [
            {"ext": name, **branch, "item": index}
            for index, (name, question, gold) in enumerate(part)
            for branch in BX.branches(name, question, gold)
        ]
        rows = self.encoder.rows(
            state,
            [e["question"] for e in entries],
            self.encoder.listed(listed),
            counts,
        )
        tokens = _check_tokens(len(rows.state), [len(b) for b in rows.blocks])
        adapter = self.extensions[kind].package.adapter
        first = self.extensions[kind].fork_from
        if behind is not None:
            shared = behind[2]
            if shared.ids != rows.state:
                raise RuntimeError(
                    "the box questions do not share the core's state block"
                )
            tokens -= len(rows.state)
        else:
            fork = (adapter, first) if adapter and first is not None else None
            shared = MobiusState(
                rows.state,
                fork=fork if self.segmented else None,
                media=inputs,
                blocks=len(rows.blocks),
            )
        share = len(rows.state) // len(rows.blocks)
        items = []
        for entry, block in zip(entries, rows.blocks, strict=True):
            question = entry["question"]
            box = question["type"] == "box"
            items.append(
                MobiusItem(
                    names[entry["item"]],
                    question["type"],
                    block,
                    [] if box else options(question)[0],
                    [],
                    shared,
                    len(block) + share,
                    extension=kind,
                    adapter=adapter,
                    readouts=self.encoder.readouts(state, question, []) if box else (),
                )
            )
        request = BX.BoxRequest(
            f"serve#{kind}",
            list(rows.state),
            rows.blocks,
            [len(item.keys) or boxes.BINS for item in items],
            [entry["ext"] for entry in entries],
            [entry["kind"] for entry in entries],
            [entry["gold"] for entry in entries],
            [
                (index, offset, boxes.BINS)
                for index, item in enumerate(items)
                for offset in item.readouts
            ],
            plan=[{"item": e["item"], "moment": e["moment"]} for e in entries],
        )
        return BoxRead(kind, list(names), request, part, 0, at), items, tokens

    def finish_surface(
        self, plan: SurfacePlan[MobiusItem], results: Any
    ) -> dict[str, Any]:
        """The standard answers, each ``set``'s ``sets`` and ``thresholds`` from its label branches, the text
        extension questions' answers, ``spans`` and ``thresholds`` (``mobius_ext_serve.answers_of``), and the box
        and track answers (``_finish_boxes``).
        """
        request_plan = cast(MobiusPlan, plan.state)
        groups = request_plan.extensions
        if not groups and not request_plan.boxes:
            return self._finish_core(plan, results)
        named = {name for group in groups for name in group.names}
        named |= {name for read in request_plan.boxes for name in read.names}
        core = [
            i for i, item in enumerate(request_plan.items) if item.extension is None
        ]
        core_plan = replace(
            request_plan,
            items=[request_plan.items[i] for i in core],
            question_ids=[q for q in request_plan.question_ids if q not in named],
        )
        expired = isinstance(results, Expired)
        body = self._finish_core(
            replace(plan, items=list(core_plan.items), state=core_plan),
            results if expired else [results[i] for i in core],
        )
        answered: dict[str, dict[str, Any]] = {}
        spans: dict[str, list[dict[str, Any]]] = {}
        thresholds: dict[str, float] = {}
        for group in groups:
            reads = (
                []
                if expired
                else [
                    results[group.first + k] for k in range(len(group.encoded.branches))
                ]
            )
            if expired or any(read is None for read in reads):
                error = DEADLINE_EXCEEDED if expired else "invalid_model_output"
                for name in group.names:
                    answered[name] = with_reason({"type": group.kind, "error": error})
                continue
            package = self.extensions[group.kind].package
            spec = package.spec
            preds = ext.predictions(
                group.kind,
                group.questions,
                group.encoded,
                cast(list[tuple[list[float], list[float] | None]], reads),
                spec.get("decode"),
                spec.get("returns", ext.RETURNS[0]),
                gates=package.design is not None,
            )
            got, found, levels = ext.answers(
                group.kind,
                group.questions,
                preds,
                request_plan.body,
                request_plan.locate,
            )
            if group.kind == "span" and package.design is not None:
                levels = [ext.span_gate(q, spec.get("decode")) for q in group.questions]
            for name, answer_, found_, threshold in zip(
                group.names, got, found, levels, strict=True
            ):
                if name in request_plan.complete_inputs:
                    answer_["input_coverage"] = "complete"
                answered[name] = answer_
                kept = found_
                if (
                    kept is not None
                    and group.kind in ("span", "verify")
                    and request_plan.span_part
                ):
                    kept = request_plan.span_part(kept, name)
                if kept is not None:
                    spans[name] = kept
                if threshold is not None:
                    thresholds[name] = threshold
        for name, answer_ in self._finish_boxes(request_plan, results, expired).items():
            if name in request_plan.complete_inputs:
                answer_["input_coverage"] = "complete"
            answered[name] = answer_
        answers = body["answers"]
        body["answers"] = {
            qid: answers[qid] if qid in answers else answered[qid]
            for qid in request_plan.question_ids
        }
        if spans:
            body["spans"] = spans
        if thresholds:
            body["thresholds"] = {**body.get("thresholds", {}), **thresholds}
        return body

    def _finish_boxes(
        self, plan: MobiusPlan, results: Any, expired: bool
    ) -> dict[str, dict[str, Any]]:
        """The box and track answers of a request's box reads, as ``predict_box``, ``predict_track`` and
        ``modeling_mobius._track`` give them: a box's box and confidence; a track's moments, every window's in
        order; a box ``at`` a time of a video, its moment's box, confidence, time and visibility.
        """
        answered: dict[str, dict[str, Any]] = {}
        moments: dict[str, list[dict[str, Any]]] = {}
        asked: dict[str, str] = {}
        for read in plan.boxes:
            for name in read.names:
                asked[name] = (
                    "track" if read.kind == "track" and read.at is None else "box"
                )
            reads = [] if expired else read.reads(results)
            if expired or any(found is None for found in reads):
                error = DEADLINE_EXCEEDED if expired else "invalid_model_output"
                for name in read.names:
                    answered[name] = with_reason({"type": asked[name], "error": error})
                continue
            knots = {
                read.kind: self.extensions[read.kind].package.spec.get(
                    "box_calibration"
                )
            }
            decided = BX.decide(read.request, dict(enumerate(reads)), read.items, knots)
            if read.kind == "box":
                for name, found in zip(read.names, decided, strict=True):
                    answered[name] = (
                        {
                            "type": "box",
                            "box": found["box"],
                            "confidence": found["confidence"],
                        }
                        if found is not None
                        else media.question_error(
                            "box",
                            "question_malformed",
                            "the box question could not be read",
                        )
                    )
                continue
            moments.setdefault(read.names[0], []).extend(
                {
                    "time": moment["time"],
                    "box": moment["box"],
                    "confidence": moment["confidence"],
                    "visible": moment["visible"],
                }
                for moment in (decided[0] or {}).get("track", [])
            )
        for name, read_moments in moments.items():
            if name in answered:
                continue
            if asked[name] == "track":
                answered[name] = {"type": "track", "track": read_moments}
            elif read_moments:
                moment = read_moments[0]
                answered[name] = {
                    "type": "box",
                    "box": moment["box"],
                    "confidence": moment["confidence"],
                    "time": moment["time"],
                    "visible": moment["visible"],
                }
            else:
                answered[name] = media.question_error(
                    "box", "question_malformed", "the box question could not be read"
                )
        return answered

    def _finish_core(
        self, plan: SurfacePlan[MobiusItem], results: Any
    ) -> dict[str, Any]:
        """The core questions' answers, and each ``set``'s ``sets`` and ``thresholds`` from its label branches."""
        body = super().finish_surface(plan, results)
        sets: dict[str, tuple[list[str], float]] = getattr(plan.state, "sets", {})
        if sets:
            answers = body["answers"]
            body["sets"], body["thresholds"] = {}, {}
            for qid, (labels, threshold) in sets.items():
                nouls = [answers.get(f"{qid}.{label}", {}) for label in labels]
                if any("noul" not in noul for noul in nouls):
                    continue
                probabilities = {
                    label: noul["noul"]
                    for label, noul in zip(labels, nouls, strict=True)
                }
                selected = [
                    label for label in labels if probabilities[label] > threshold
                ]
                body["sets"][qid] = {
                    "selected": selected,
                    "probabilities": probabilities,
                }
                body["thresholds"][qid] = threshold
        return body

    def run(self, items: list[MobiusItem]) -> list[Read]:
        out: list[Read] = [None] * len(items)
        limit = min(self.forward_token_budget() or RUN_TOKENS, RUN_TOKENS)
        split = self.context_split(items, limit) or [(list(range(len(items))), 0)]
        for indices, _ in split:
            self._forward(items, indices, out)
        return out

    def run_shared(self, items: list[MobiusItem], shared_prefix: int) -> list[Read]:
        return self.run(items)

    def shared_context(self, items: list[MobiusItem], token_budget: int | None) -> int:
        """A request's questions always branch from its states: the tokens of its largest, so they share it."""
        return max((len(item.state.ids) for item in items), default=0)

    def context_split(
        self, items: list[MobiusItem], token_budget: int
    ) -> list[tuple[list[int], int]] | None:
        """The items and tokens of each forward when ``items`` take more than ``token_budget`` tokens: in order, each
        within the budget, a state counted in the forward that reads it first and kept for the others. A state
        larger than the budget goes with its first block.

        On a backbone with segments, whose first forward over a state is its
        fastest, a state that fits a forward with all its blocks gets one.
        """
        if not self.engine_model.keeps_contexts:
            return None
        whole: Counter[Hashable] = Counter()
        if self.engine_model.supports_segments:
            whole.update(_tokens_by_state(items))
        forwards: list[tuple[list[int], int]] = []
        members: list[int] = []
        seen: set[Hashable] = set()
        fronts: set[tuple[Hashable, Preamble]] = set()
        size = 0
        for index, item in enumerate(items):
            key, front = item.state.key, item.preamble
            own = len(item.block) + (0 if key in seen else len(item.state.ids))
            behind = 0 if front is None or (key, front) in fronts else len(front.ids)
            tokens = own + behind
            if key not in seen and whole[key] <= token_budget:
                tokens = max(tokens, whole[key])
            if members and size + tokens > token_budget:
                forwards.append((members, size))
                members, size = [], 0
                fronts.clear()
                behind = 0 if front is None else len(front.ids)
            members.append(index)
            seen.add(key)
            if front is not None:
                fronts.add((key, front))
            size += own + behind
        forwards.append((members, size))
        return forwards if len(forwards) > 1 else None

    def packing_key(self, item: MobiusItem) -> Hashable | None:
        """The state's key, which ``run`` groups on: over-budget rows pack together only when it encodes their
        state once."""
        return item.state.key

    def _forward(
        self, items: list[MobiusItem], indices: Sequence[int], out: list[Read]
    ) -> None:
        """One forward over the items at ``indices``, grouped by state; their reads go to ``out``."""
        groups = self._groups(items, indices)
        if self.segmented and any(items[i].extension is not None for i in indices):
            self._segmented(items, groups, out)
            return
        picked = [index for members in groups.values() for index in members]
        states = [items[members[0]].state for members in groups.values()]
        batch = BranchBatch(
            [list(state.ids) for state in states],
            [items[index].block for index in picked],
            [owner for owner, members in enumerate(groups.values()) for _ in members],
        )
        if any(state.media is not None for state in states):
            batch.media = [state.media for state in states]
        # A state whose blocks are not all here has others in another forward: the engine keeps it for them.
        batch.keys = [
            self._kept_key(state) if len(members) < state.blocks else None
            for members, state in zip(groups.values(), states, strict=True)
        ]
        # Each block's readouts, its last token last: a box branch's four edges, any other block its last token.
        readouts = [(*items[i].readouts, 0) for i in picked]
        boxed = any(len(offsets) > 1 for offsets in readouts)
        if boxed:
            batch.readouts = readouts
        reads: list[torch.Tensor | None] = [None] * len(states)
        if any(items[i].adapter is not None for i in picked) or any(
            state.reads or state.fork for state in states
        ):
            batch.adapters = [items[i].adapter for i in picked]
            batch.forks = [state.fork for state in states]
            batch.state_reads = [state.reads or None for state in states]
            got = self.engine_model.branch_reads(batch)
            hidden, reads = got.blocks, got.states
        else:
            hidden = self.engine_model.branch(batch)
        edges = hidden
        ends = list(itertools.accumulate(len(offsets) for offsets in readouts))
        if boxed:
            hidden = edges[torch.tensor([end - 1 for end in ends], device=edges.device)]
        core = [k for k, i in enumerate(picked) if items[i].extension is None]
        if core:
            rows = hidden if len(core) == len(picked) else hidden[core]
            for k, probabilities in zip(
                core,
                self.probabilities(rows, [items[picked[k]] for k in core]),
                strict=True,
            ):
                out[picked[k]] = probabilities
        for k, index in enumerate(picked):
            item = items[index]
            if item.extension is None:
                continue
            heads = self.extensions[item.extension].heads
            if item.extension in ext.BOXES:
                count = len(readouts[k])
                rows = edges[ends[k] - count : ends[k]] if boxed else hidden[k : k + 1]
                codes = [boxes.BINS] * count if item.readouts else [len(item.keys)]
                out[index] = heads.distributions(rows, codes)
                continue
            tokens = None
            found = reads[batch.owners[k]]
            if item.pointer and found is not None and found.shape[0]:
                tokens = heads.pointer(found, hidden[k])
            out[index] = (heads.probabilities(hidden[k], len(item.keys)), tokens)

    def _groups(
        self, items: Sequence[MobiusItem], indices: Sequence[int]
    ) -> dict[Hashable, list[int]]:
        """The items at ``indices`` by the encoding of a state they share. A request whose blocks are not all here shares
        its state with no other: the engine keeps it for the rest under a key of the request's own (``_kept_key``).
        """
        here = Counter(items[index].state.serial for index in indices)
        groups: dict[Hashable, list[int]] = {}
        for index in indices:
            state = items[index].state
            whole = here[state.serial] >= state.blocks
            key = state.key if whole else self._kept_key(state)
            groups.setdefault(key, []).append(index)
        return groups

    def _kept_key(self, state: MobiusState) -> Hashable:
        """What the engine keeps a state under between the forwards of a request. Rows behind a kept state run as
        segments on a backbone that has those, which rounds otherwise than the state's own forward: its key is the
        request's alone there, so that asking twice gives the same bits."""
        return state.serial if self.engine_model.supports_segments else state.key

    def _segmented(
        self,
        items: list[MobiusItem],
        groups: Mapping[Hashable, list[int]],
        out: list[Read],
    ) -> None:
        """The core questions in a forward of their own, as if no extension question were there, then every
        extension branch in segments behind the states that forward left with the engine, or behind states of
        their own (``EngineModel.segments``)."""
        core = [
            i for members in groups.values() for i in members if not items[i].extension
        ]
        if core:
            self._forward(items, core, out)
        tree = Tree()
        reads: list[tuple[int, int, int | None]] = []
        for members in groups.values():
            mine = [i for i in members if items[i].extension]
            if not mine:
                continue
            state = items[mine[0]].state
            root = tree.add(
                state.ids,
                state.reads,
                state.fork,
                media=state.media,
                key=self._kept_key(state) if len(mine) < state.blocks else None,
            )
            fronts: dict[Preamble, int] = {}
            for i in mine:
                item = items[i]
                parent, text = root, root if state.reads else None
                front = item.preamble
                if front is not None:
                    if front not in fronts:
                        fronts[front] = tree.add(
                            front.ids,
                            front.reads,
                            None if front.adapter is None else (front.adapter, 0),
                            root,
                        )
                    parent = fronts[front]
                    text = parent if front.reads else text
                last = len(item.block) - 1
                own = tree.add(
                    item.block,
                    [last - offset for offset in (*item.readouts, 0)],
                    None if item.adapter is None else (item.adapter, 0),
                    parent,
                )
                reads.append((i, own, text))
        found = self.engine_model.segments(tree.batch())
        # A state whose blocks all ran here has none left to wait for.
        states = [items[members[0]].state for members in groups.values()]
        self.engine_model.release(
            [
                self._kept_key(state)
                for state, members in zip(states, groups.values(), strict=True)
                if len(members) >= state.blocks
            ]
        )
        by_kind: dict[str, list[tuple[int, int, int | None]]] = {}
        for entry in reads:
            by_kind.setdefault(cast(str, items[entry[0]].extension), []).append(entry)
        for kind, entries in by_kind.items():
            self._read_branches(kind, items, entries, found, out)

    def _read_branches(
        self,
        kind: str,
        items: Sequence[MobiusItem],
        entries: Sequence[tuple[int, int, int | None]],
        found: Sequence[torch.Tensor],
        out: list[Read],
    ) -> None:
        """What one type's branches answer, from the hidden states ``found`` of the segments: ``entries`` name an item,
        its branch's segment and the one its pointer reads. The type's heads read them together.
        """
        heads = self.extensions[kind].heads
        rows = [found[own] for _, own, _ in entries]
        if kind in ext.BOXES:
            codes = []
            for (i, _, _), read in zip(entries, rows, strict=True):
                item = items[i]
                plain = [boxes.BINS] * len(read) if item.readouts else [len(item.keys)]
                codes.append(list(item.codes or plain))
            together = heads.read(torch.cat(rows), [n for own in codes for n in own])
            start = 0
            for (i, _, _), own in zip(entries, codes, strict=True):
                out[i] = [together[start + k, :n] for k, n in enumerate(own)]
                start += len(own)
            return
        lasts = torch.stack([read[-1] for read in rows])
        counts = [len(items[i].keys) for i, _, _ in entries]
        options = heads.read(lasts, counts).tolist()
        tokens: dict[int, list[float]] = {}
        by_text: dict[int, list[int]] = {}
        for k, (i, _, text) in enumerate(entries):
            if items[i].pointer and text is not None:
                by_text.setdefault(text, []).append(k)
        for text, members in by_text.items():
            together = lasts if len(members) == len(entries) else lasts[members]
            scores = heads.points(found[text], together)
            tokens |= dict(zip(members, scores, strict=True))
        for k, (i, _, _) in enumerate(entries):
            out[i] = (options[k][: counts[k]], tokens.get(k))

    def probabilities(
        self, hidden: torch.Tensor, items: Sequence[MobiusItem]
    ) -> list[list[float]]:
        """Each question's option probabilities from its last token's hidden state (the FP32 readout).

        Questions with as many options take one softmax, and the host reads them all at once.
        """
        counts = [len(item.keys) for item in items]
        with torch.inference_mode():
            logits = torch.nn.functional.linear(hidden.float(), self.readout)
            if self.multiplier != 1.0:
                logits = logits * self.multiplier
            if self.softcap:
                logits = torch.tanh(logits / self.softcap) * self.softcap
            by_count: dict[int, list[int]] = {}
            for row, count in enumerate(counts):
                by_count.setdefault(count, []).append(row)
            for count, members in by_count.items():
                at = torch.tensor(members, device=logits.device)
                logits[at, :count] = torch.softmax(logits[at, :count], -1)
            rows = logits.double().cpu().tolist()
        return [
            tempered(row[:count], self.temperature(item))
            for row, count, item in zip(rows, counts, items, strict=True)
        ]

    def temperature(self, item: MobiusItem) -> float:
        """The package's temperature for this question's type, or its option-count bucket's."""
        value = self.temperatures[item.task_type]
        if not isinstance(value, dict):
            return value
        return value.get(_bucket(len(item.keys)), value.get("default", 1.0))

    def answer(self, item: Any, logits: Read) -> dict[str, Any]:
        if logits is None or not isinstance(logits, list):
            return {"type": item.task_type, "error": "invalid_model_output"}
        return answer(
            item.task_type, item.keys, item.descriptions, cast(list[float], logits)
        )


def _as_shown(state: Any, text: str) -> Any:
    """A state as its rendered ``text`` shows it: an object keeps its parts, each with the text its images, videos and
    PDFs have there, so that a question can name one of them; any other state is that text.
    """
    if isinstance(state, Mapping):
        shown = json.loads(text)
        if describe(shown) == text:
            return shown
    return text


def _beside(state: Any, video: str, text: str) -> Any:
    """What a request's state (its rendered ``text``) says beside its ``video``: an object without the keys that
    only name it, or None where nothing is left."""
    if isinstance(state, Mapping) and all(isinstance(v, str) for v in state.values()):
        said = {k: v.replace(video, "").strip() for k, v in state.items()}
        return {k: v for k, v in said.items() if v or state[k] == ""} or None
    return BX.VIDEO_LINE.sub("", text).strip() or None


def _windows(
    frames: Sequence[Any], fps: float, start: float, at: float | None
) -> Iterator[tuple[list[Any], list[dict[str, Any]], list[dict[str, Any]]]]:
    """A video's windows of ``WINDOW_FRAMES`` frames (``fps`` a second from ``start``), each capped at
    ``FRAME_PIXELS``: its frames, its moments, and those that are asked for: all, or with ``at`` the nearest one of
    the window that holds that time."""
    spans = BX.windows(len(frames))
    if at is not None:
        k = min(len(frames) - 1, max(0, math.floor((at - start) * fps + 1e-6)))
        spans = [spans[k // BX.WINDOW_FRAMES]]
    for a, b in spans:
        chunk = [
            BX.cap_image(frame, BX.FRAME_PIXELS)
            for frame in BX.pad_pairs(list(frames[a:b]))
        ]
        marks = BX.moments(1, len(chunk), fps, start + a / fps)
        wanted = marks
        if at is not None:
            when = at
            wanted = [min(marks, key=lambda mark: abs(mark["t"] - when))]
        yield chunk, marks, wanted


def _counted(items: Sequence[MobiusItem]) -> list[MobiusItem]:
    """``items`` whose states know how many blocks branch from them, whichever types those answer, and whether core
    questions and extension branches both do (``MobiusState.kept``)."""
    counts = Counter(item.state.key for item in items)
    core = {item.state.key for item in items if item.extension is None}
    extended = {item.state.key for item in items if item.extension is not None}
    states = {item.state.key: item.state for item in items}
    states = {
        key: replace(state, blocks=counts[key], kept=key in core and key in extended)
        for key, state in states.items()
    }
    return [replace(item, state=states[item.state.key]) for item in items]


def _tokens_by_state(items: Sequence[MobiusItem]) -> Counter[Hashable]:
    """The tokens each state takes in a forward that holds all its blocks."""
    tokens: Counter[Hashable] = Counter()
    seen: set[tuple[Hashable, Preamble | None]] = set()
    for item in items:
        key, front = item.state.key, item.preamble
        tokens[key] += len(item.block)
        if (key, None) not in seen:
            tokens[key] += len(item.state.ids)
        if front is not None and (key, front) not in seen:
            tokens[key] += len(front.ids)
        seen |= {(key, None), (key, front)}
    return tokens


def _fits(rows: Rows) -> bool:
    """Whether the model reads a state with its blocks (``_check_tokens``)."""
    blocks = [len(block) for block in rows.blocks]
    longest, tokens = len(rows.state) + max(blocks), len(rows.state) + sum(blocks)
    return longest <= MAX_POSITIONS and tokens <= MAX_TOKENS


def _check_tokens(state: int, blocks: Sequence[int], before: int = 0) -> int:
    """The tokens a state and its blocks take, refused past the model's positions or, with those the request
    takes ``before`` them, its tokens."""
    longest = state + max(blocks)
    tokens = state + sum(blocks)
    if longest > MAX_POSITIONS or before + tokens > MAX_TOKENS:
        raise RequestError(
            "request_tokens",
            f"the request takes {before + tokens:,} tokens ({longest:,} positions); the model reads at most "
            f"{MAX_TOKENS:,} ({MAX_POSITIONS:,} positions)",
            MAX_TOKENS if before + tokens > MAX_TOKENS else MAX_POSITIONS,
        )
    return tokens
