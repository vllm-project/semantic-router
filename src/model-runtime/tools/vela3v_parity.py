"""Compare vela3-fast-vision's served decisions with a stock-Transformers reference, question by question.

    <ref-venv>/bin/python -I tools/vela3v_parity.py --package DIR --output OUT.json \\
        [--threads N] [--device cpu|cuda:0|rocm:0]

Run it with the package's requirements (Transformers 5.20.2), torchvision 0.27
or newer and the runtime's PyTorch (2.12 or newer). ``DIR`` is the pinned
revision's snapshot; every file the decision task reads must match the pin.

The reference never imports or runs the package's Python. Its inputs come from
Transformers' own Idefics3 processor and tokenizer, set up as ``uvb_core``
sets them up, and its sequences as ``uvb_core.decision_example`` builds them
(``vela3v_decision_cases.py``). Its forward is ``SiglipVisionModel``,
``ModernVBertConnector`` with UltraBERT's RMSNorm, and ``UltrabertModel`` over
the merged embeddings, run through ``ModernVBertModel``'s own image methods as
the package's ``modeling_ultravbert.py`` composes them, all loaded strictly from
``backbone_h2.safetensors``. The head is ``uvb_core``'s, and the probabilities
are ``vela3v_encoder.decision``'s float32 softmax. Each question runs alone,
as the release runs it.

The runtime side verifies the snapshot as the pinned revision through
``Vela3Family``, loads it on the native engine and answers each request
through ``plan_surface``, the model's exact split and ``finish_surface``.

Both sides run in FP32 on ``--device`` (the CPU by default). For every question
the tool compares the input IDs and option spans, the logits, the probabilities
and the choice or Noul, and for every request the usage. For the requests marked
``stages`` it also compares the FP32 frames, the tower features and the final
hidden states, and runs the native text stack under the reference's own
attention masks, so a difference points to the stage that made it. On the CPU
every comparison must be identical; on GPUs the input IDs, spans, usage and
choices must be, and max |dp| <= 0.02. The reference, the runtime and the pin
must count the same parameters; otherwise the tool writes the record and exits
with status 1 (``failures``). It refuses a run where Transformers fell back from
Lanczos to bicubic, where a frame is padded, or where a module from the package
directory was imported.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

CPU_BAR, GPU_BAR = 0.0, 0.02
# The cases' images: pattern_image's width, height, mode and salt.
SQUARE = (800, 800, "RGB", 1)
WIDE = (1600, 500, "RGB", 2)
TALL = (420, 900, "RGB", 3)
LANDSCAPE = (1280, 720, "RGB", 4)
PORTRAIT = (600, 900, "RGB", 5)
STRIP = (1200, 40, "RGB", 8)
POLE = (30, 1000, "RGB", 9)
TINY = (7, 5, "RGB", 10)
SMALL = (300, 300, "RGB", 3)
RGBA = (640, 480, "RGBA", 12)
PALETTE = (256, 200, "P", 13)
DOCUMENT = {
    "type": "choice",
    "instructions": "Which document type does this show?",
    "criteria": {"invoice": "a bill to pay", "contract": None, "other": None},
}
TABLE = {"type": "noul", "instructions": "Does the image contain a table?"}
# The package's own spelling of a decision question: list criteria are names alone.
COLOUR = {
    "type": "choice",
    "instructions": "Which colour dominates?",
    "criteria": ["red", "green", "blue"],
}
LAYOUT = {
    "type": "choice",
    "instructions": {"task": "classify the layout", "labels": ["single", "grid"]},
    "criteria": {"single": "one panel", "grid": None},
}
# (name, images, state, questions, stages); a state given as (tokens,) is that many tokens of text.
CASES: list[tuple[str, list[tuple[Any, ...]], Any, list[dict[str, Any]], bool]] = [
    ("text, short", [], "Invoice #4417, due 2026-12-01.", [DOCUMENT], False),
    ("text, 600-token state", [], (600,), [TABLE], False),
    ("1 square image (2 x 2)", [SQUARE], "Scanned page.", [DOCUMENT, TABLE], True),
    ("1 wide image (1 x 2), undescribed choice", [WIDE], "", [COLOUR], False),
    (
        "3 images",
        [SQUARE, TALL, WIDE],
        {"user": "Which one is the invoice?"},
        [DOCUMENT, TABLE],
        True,
    ),
    ("1 image, 2,500-token state", [TALL], (2500,), [DOCUMENT], False),
    ("2 images, 8,000-token state", [WIDE, SQUARE], (8000,), [TABLE], True),
    ("landscape 1280 x 720", [LANDSCAPE], "A slide.", [TABLE, DOCUMENT], False),
    ("portrait 600 x 900", [PORTRAIT], "", [COLOUR], False),
    ("extreme aspect ratios", [STRIP, POLE], "Two strips.", [TABLE], False),
    ("tiny 7 x 5, upscaled", [TINY], "An icon.", [TABLE], False),
    ("RGBA and palette, blank state", [RGBA, PALETTE], "   ", [COLOUR], False),
    (
        "2 images, 4 questions in order, JSON state and instructions",
        [LANDSCAPE, PORTRAIT],
        {"user": "What is in these scans?", "answer": "Two receipts."},
        [DOCUMENT, TABLE, COLOUR, LAYOUT],
        False,
    ),
    (
        "markers typed in the state",
        [SMALL],
        "  Résumé — 東京 <image> <|sep|> <row_1_col_1> <global-img> ok?  ",
        [COLOUR],
        False,
    ),
    ("no image, blank state", [], "", [TABLE], False),
]


def runtime_question(question: dict[str, Any]) -> dict[str, Any]:
    """The runtime's spelling: list criteria are null-described criteria, which render the same.

    The package also reads an empty description as none; System One refuses one
    (``question_malformed``), so the cases spell it null.
    """
    criteria = question.get("criteria")
    if isinstance(criteria, list):
        return {**question, "criteria": dict.fromkeys(criteria)}
    return question


# -- reference: stock Transformers classes ------------------------------------------------------


def reference_classes() -> SimpleNamespace:
    from transformers import (
        SiglipVisionConfig,
        SiglipVisionModel,
        UltrabertConfig,
        UltrabertModel,
    )
    from transformers.models.modernvbert.modeling_modernvbert import (
        ModernVBertConnector,
        ModernVBertModel,
    )
    from transformers.models.ultrabert.modeling_ultrabert import UltrabertRMSNorm

    return SimpleNamespace(
        SiglipVisionConfig=SiglipVisionConfig,
        SiglipVisionModel=SiglipVisionModel,
        UltrabertConfig=UltrabertConfig,
        UltrabertModel=UltrabertModel,
        ModernVBertConnector=ModernVBertConnector,
        ModernVBertModel=ModernVBertModel,
        UltrabertRMSNorm=UltrabertRMSNorm,
    )


def reference_model(config: dict[str, Any], stock: SimpleNamespace) -> nn.Module:
    """UltraVBertModel's modules, run through ModernVBertModel's own image methods (modeling_ultravbert)."""

    class RefConnector(stock.ModernVBertConnector):  # type: ignore[misc, name-defined]
        """``ModernVBertConnector`` followed by UltraBERT's RMSNorm when ``connector_norm``."""

        def __init__(self, settings: Any):
            super().__init__(settings)
            text = settings.text_config
            self.norm = (
                stock.UltrabertRMSNorm(text.hidden_size, eps=text.rms_norm_eps)
                if settings.connector_norm
                else nn.Identity()
            )

        def forward(self, image_hidden_states: torch.Tensor) -> torch.Tensor:
            return self.norm(super().forward(image_hidden_states))

    class RefModel(nn.Module):
        get_image_features = stock.ModernVBertModel.get_image_features
        inputs_merger = stock.ModernVBertModel.inputs_merger

        def __init__(self) -> None:
            super().__init__()
            vision = stock.SiglipVisionConfig(**config["vision_config"])
            text = stock.UltrabertConfig(**config["text_config"])
            vision._attn_implementation = "sdpa"
            text._attn_implementation = "sdpa"
            self.config = SimpleNamespace(
                vision_config=vision,
                text_config=text,
                image_token_id=config["image_token_id"],
                pixel_shuffle_factor=config["pixel_shuffle_factor"],
                connector_norm=config["connector_norm"],
                return_dict=True,
                use_return_dict=True,
            )
            self.vision_model = stock.SiglipVisionModel(vision)
            self.connector = RefConnector(self.config)
            self.text_model = stock.UltrabertModel(text)

        @property
        def dtype(self) -> torch.dtype:
            return torch.float32

        def features(self, pixels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            out = self.get_image_features(
                pixel_values=pixels, pixel_attention_mask=mask
            )
            return torch.cat(out.pooler_output, dim=0)

        def forward(
            self,
            input_ids: torch.Tensor,
            features: torch.Tensor | None,
        ) -> torch.Tensor:
            """ModernVBertModel.forward for one unpadded row (uvb_core's collate of one example)."""
            embeds = self.text_model.get_input_embeddings()(input_ids)
            if features is not None:
                embeds = self.inputs_merger(
                    input_ids=input_ids,
                    inputs_embeds=embeds,
                    image_hidden_states=features.to(embeds.dtype),
                )
            hidden: torch.Tensor = self.text_model(
                inputs_embeds=embeds, attention_mask=torch.ones_like(input_ids)
            ).last_hidden_state
            return hidden

    return RefModel()


def head_module(hidden: int) -> nn.Module:
    """uvb_core's ``Head.net``; the adapter file's keys are ``head.net.*``."""
    return nn.Sequential(
        nn.Linear(hidden, hidden), nn.GELU(), nn.LayerNorm(hidden), nn.Linear(hidden, 1)
    )


def probabilities(logits: np.ndarray) -> np.ndarray:
    """``vela3v_encoder.decision``: float32 logits, ``exp(l - max) / sum``."""
    values = logits.astype(np.float32)
    exponent = np.exp(values - values.max())
    return exponent / exponent.sum()


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return (
        float((a.float() - b.float()).abs().max())
        if a.shape == b.shape
        else float("inf")
    )


def long_state(tokens: int, tokenizer: Any) -> str:
    from vllm_srun.testing.vela3v import TEXT

    text = ""
    for line in TEXT * 2000:
        text = f"{text} {line}".strip()
        if len(tokenizer(text, add_special_tokens=False)["input_ids"]) >= tokens:
            return text
    raise SystemExit(f"could not build a {tokens}-token state")


# -- runtime side --------------------------------------------------------------------------------


def runtime_model(package: Path, pin: Any, threads: int, device: str = "cpu") -> Any:
    """The package verified as the pinned revision, described, placed and loaded as ``vllm-srun serve`` does."""
    from vllm_srun.engines.native.engine import NativeEngine
    from vllm_srun.families.vela3.family import Vela3Family
    from vllm_srun.placement import place
    from vllm_srun.plugins.base import EngineOptions, PackageRef

    family = Vela3Family()
    verified = family.verify(
        PackageRef(root=package, repo_id=pin.repo_id, revision=pin.revision)
    )
    spec = family.describe(verified)
    placement = place(spec, device, verified.loaded_parameters or 0)
    engine_model = NativeEngine().load(
        spec, placement.accelerator, placement.device, EngineOptions(threads=threads)
    )
    return family.load(verified, spec, engine_model)


def answer_request(model: Any, body: dict[str, Any]) -> tuple[Any, list[Any], dict]:
    """``plan_surface``, the model's exact split and ``finish_surface``, as the scheduler runs one request alone."""
    from vllm_srun.plugins.base import SurfaceRequest

    plan = model.plan_surface(
        "decisions", SurfaceRequest("decisions", body, None, False, time.time())
    )
    results: list[Any] = [None] * len(plan.items)
    for batch in model.exact_batches(plan.items):
        for index, value in zip(
            batch, model.run([plan.items[i] for i in batch]), strict=True
        ):
            results[index] = value
    return plan, results, model.finish_surface(plan, results)


def native_layout_diagnostic(
    model: Any, ids: list[int], features: torch.Tensor | None, window: int
) -> torch.Tensor:
    """The native text stack under the reference's own SDPA masks for one unpadded row.

    No mask on full layers; on sliding layers none below the window and the dense
    boolean band ``|i - j| <= window`` from it on, as Transformers builds them.
    """
    from vllm_srun.engines.native.models.modernbert import SLIDING, Group, Layout

    backbone = model.engine_model.backbone
    device = model.engine_model.device
    row = torch.tensor([ids], device=device)
    width = row.shape[1]
    masks: dict[str, torch.Tensor | None] = {}
    if width >= window:
        positions = torch.arange(width, device=device)
        masks[SLIDING] = ((positions[None, :] - positions[:, None]).abs() <= window)[
            None, None
        ]
    images = None if features is None else (features, model.image_token)
    with torch.inference_mode():
        embeds = backbone.embed(row, images)
        out = backbone.encode(
            row, Layout((Group(1, width, masks),)), inputs_embeds=embeds
        )
    hidden: torch.Tensor = out[backbone.num_layers]
    return hidden


# -- the verdict ---------------------------------------------------------------------------------

QUESTION_CHECKS = ("input_ids_identical", "logits_identical", "answer_identical")
STAGE_CHECKS = ("hidden_identical", "reference_masks_hidden_identical")
IMAGE_STAGE_CHECKS = ("frames_identical", "features_identical")


def failures(
    questions: list[dict[str, Any]],
    requests: list[dict[str, Any]],
    parameters: dict[str, int],
    bar: float = CPU_BAR,
) -> list[str]:
    """Every comparison that fails ``bar``'s criterion; a row missing one it must have raises ``KeyError``."""
    found = []
    for row in questions:
        checks = (
            ["input_ids_identical", "answer_identical"]
            if bar
            else list(QUESTION_CHECKS)
        )
        if row["staged"] and not bar:
            checks += STAGE_CHECKS
            if row["frames"]:
                checks += IMAGE_STAGE_CHECKS
        where = f"{row['case']}, {row['question']}"
        found += [f"{where}: not {check}" for check in checks if not row[check]]
        if row["probabilities_max_abs"] > bar:
            found.append(f"{where}: max |dp| {row['probabilities_max_abs']}")
    found += [
        f"{request['case']}: usage differs"
        for request in requests
        if not request["usage_identical"]
    ]
    if len(set(parameters.values())) != 1:
        found.append(f"parameter counts differ: {parameters}")
    return found


# -- the run -------------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    bar = CPU_BAR if args.device == "cpu" else GPU_BAR
    package = args.package.resolve()
    torch.set_num_threads(args.threads)

    import PIL
    import tokenizers
    import torchvision
    import transformers
    from safetensors.torch import load_file
    from vela3v_decision_cases import (
        decision_example,
        image_prefix,
        load_image,
        processor,
        reference_strings,
    )
    from vllm_srun.families.vela3 import vision_images
    from vllm_srun.families.vela3.vision_package import verify
    from vllm_srun.plugins.base import EncoderBatch, ImageInputs
    from vllm_srun.registry import builtin
    from vllm_srun.testing.vela3v import data_url, pattern_image

    warnings: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            warnings.append(record.getMessage())

    transformers.logging.set_verbosity_warning()
    transformers.logging.get_logger().addHandler(Capture())

    pin = builtin.lookup("vllm-sr/vela3-fast-vision")
    assert pin is not None
    details = verify(package, dict(pin.files))
    if details.model_sha256 != pin.model_sha256:
        raise SystemExit("the package is not the pinned revision")
    config = details.config
    task = details.task

    stock = reference_classes()
    reference = reference_model(config, stock).eval()
    tensors = load_file(str(package / task.backbone_file))
    reference.load_state_dict({k: v.float() for k, v in tensors.items()}, strict=True)
    head = head_module(config["text_config"]["hidden_size"]).eval()
    head.load_state_dict(
        {
            k.removeprefix("head.net."): v.float()
            for k, v in load_file(str(package / task.file)).items()
        },
        strict=True,
    )
    model = runtime_model(package, pin, args.threads, args.device)
    device = model.engine_model.device
    reference.to(device)
    head.to(device)
    parameters = {
        "reference": sum(p.numel() for p in reference.parameters())
        + sum(p.numel() for p in head.parameters()),
        "runtime": model.info.parameters,
        "pin": pin.loaded_parameters,
    }
    print(f"parameters: {parameters}")
    proc = processor(package, task.edge)
    tokenizer = proc.tokenizer
    window = int(config["text_config"]["sliding_window"])

    rows: list[dict[str, Any]] = []
    requests: list[dict[str, Any]] = []
    for name, shapes, given, questions, stages in CASES:
        state = long_state(given[0], tokenizer) if isinstance(given, tuple) else given
        urls = [data_url(pattern_image(*shape)) for shape in shapes]
        pictures = [load_image(url) for url in urls]
        body = {
            "state": state,
            "questions": {
                f"q{number}": runtime_question(question)
                for number, question in enumerate(questions)
            },
            "images": urls,
        }
        plan, results, answered = answer_request(model, body)
        positions = {item.question_id: i for i, item in enumerate(plan.items)}
        reference_features = None
        pixels = mask = None
        with torch.inference_mode():
            if pictures:
                _, pixels, mask = image_prefix(proc, pictures)
                if not bool(mask.bool().all()):
                    raise SystemExit(
                        "a frame is padded; the runtime reads only whole tiles"
                    )
                reference_features = reference.features(
                    pixels[None].to(device), mask[None].to(device)
                )
        request: dict[str, Any] = {"case": name, "images": len(urls)}
        total = 0
        for number, question in enumerate(questions):
            question_id = f"q{number}"
            st, ins, names, options = reference_strings(state, question)
            example = decision_example(
                proc, pictures, st, ins, options, task.max_state_tokens
            )
            ids = example["input_ids"]
            total += len(ids)
            row = torch.tensor([ids], device=device)
            with torch.inference_mode():
                hidden = reference(row, reference_features)
                means = torch.stack(
                    [hidden[0, a:b].mean(0) for a, b in example["spans"]]
                )
                reference_logits = head(means.float())[:, 0].cpu().numpy()
            if question_id not in positions:
                raise SystemExit(
                    f"{name}: the runtime refused {question_id}: {answered['answers'][question_id]}"
                )
            item = plan.items[positions[question_id]]
            logits = np.asarray(results[positions[question_id]], dtype=np.float32)
            p_reference = probabilities(reference_logits)
            answer = answered["answers"][question_id]
            if question["type"] == "noul":
                compared = np.array([answer["noul"]])
                expected = p_reference[1:]
                same_answer = abs(answer["noul"] - float(p_reference[1])) <= bar
            else:
                compared = np.array([answer["probabilities"][key] for key in names])
                expected = p_reference
                same_answer = answer["choice"] == names[int(p_reference.argmax())]
            result: dict[str, Any] = {
                "case": name,
                "question": question_id,
                "type": question["type"],
                "tokens": len(ids),
                "frames": 0 if pixels is None else int(pixels.shape[0]),
                "staged": stages,
                "input_ids_identical": item.ids == ids
                and [list(span) for span in item.spans]
                == [list(span) for span in example["spans"]],
                "logits_identical": bool(np.array_equal(logits, reference_logits)),
                "logits_max_abs": float(np.abs(logits - reference_logits).max()),
                "probabilities_max_abs": float(np.abs(compared - expected).max()),
                "answer_identical": bool(same_answer),
            }
            if stages:
                features = None
                if item.images is not None:
                    frames = vision_images.normalized(
                        item.images.pixels, model.settings
                    )
                    assert pixels is not None and reference_features is not None
                    result["frames_identical"] = bool(torch.equal(frames, pixels))
                    result["frames_max_abs"] = max_abs(frames, pixels)
                    features = model.engine_model.tower_features(
                        "vision", frames, item.images.grids
                    )
                    result["features_identical"] = bool(
                        torch.equal(features, reference_features)
                    )
                    result["features_max_abs"] = max_abs(features, reference_features)
                row_ids = torch.tensor([item.ids], device=device)
                images = (
                    None
                    if features is None
                    else ImageInputs(
                        None, item.images.grids, model.image_token, features=features
                    )
                )
                native = model.engine_model.encode(
                    EncoderBatch(row_ids, torch.ones_like(row_ids), images=images)
                )
                native_hidden = native.hidden[max(native.hidden)]
                result["hidden_identical"] = bool(torch.equal(native_hidden, hidden))
                result["hidden_max_abs"] = max_abs(native_hidden, hidden)
                masked = native_layout_diagnostic(model, item.ids, features, window)
                result["reference_masks_hidden_identical"] = bool(
                    torch.equal(masked, hidden)
                )
                result["reference_masks_hidden_max_abs"] = max_abs(masked, hidden)
            rows.append(result)
        request["usage_identical"] = answered["usage"]["input_tokens"] == total
        request["input_tokens"] = total
        requests.append(request)
        print(
            json.dumps(
                {
                    "case": name,
                    "questions": len(questions),
                    "tokens": [r["tokens"] for r in rows if r["case"] == name],
                    "identical": all(
                        r["logits_identical"] and r["answer_identical"]
                        for r in rows
                        if r["case"] == name
                    ),
                }
            )
        )
    if any("Falling back to BICUBIC" in message for message in warnings):
        raise SystemExit(
            "Transformers fell back from Lanczos to bicubic; install torchvision 0.27 or newer"
        )
    loaded = sorted(
        name
        for name, module in list(sys.modules.items())
        if getattr(module, "__file__", None)
        and Path(module.__file__).resolve().is_relative_to(package)
    )
    if loaded:
        raise SystemExit(f"package code was imported: {loaded}")

    staged = [r for r in rows if r["staged"]]
    found = failures(rows, requests, parameters, bar)
    summary = {
        "questions": len(rows),
        "requests": len(requests),
        "input_ids_identical": sum(r["input_ids_identical"] for r in rows),
        "logits_identical": sum(r["logits_identical"] for r in rows),
        "answers_identical": sum(r["answer_identical"] for r in rows),
        "usage_identical": sum(r["usage_identical"] for r in requests),
        "max_logit_abs": max(r["logits_max_abs"] for r in rows),
        "max_probability_abs": max(r["probabilities_max_abs"] for r in rows),
        "staged_questions": len(staged),
        "frames_identical": sum(r["frames_identical"] for r in staged if r["frames"]),
        "features_identical": sum(
            r["features_identical"] for r in staged if r["frames"]
        ),
        "hidden_identical": sum(r["hidden_identical"] for r in staged),
        "reference_masks_hidden_identical": sum(
            r["reference_masks_hidden_identical"] for r in staged
        ),
        "longest_row": max(r["tokens"] for r in rows),
        "failures": len(found),
    }
    output = {
        "about": (
            "vllm-sr/vela3-fast-vision decision answers, the runtime against a stock-Transformers "
            "reference, recorded by tools/vela3v_parity.py."
        ),
        "package": f"{pin.repo_id}@{pin.revision}",
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "torchvision": torchvision.__version__,
            "pillow": PIL.__version__,
            "tokenizers": tokenizers.__version__,
            "numpy": np.__version__,
        },
        "machine": {
            "machine": platform.machine(),
            "system": platform.platform(),
            "processor": platform.processor(),
            "device": args.device,
            "threads": args.threads,
            "dtype": "float32",
        },
        "bar": bar,
        "parameters": parameters,
        "summary": summary,
        "failures": found,
        "requests": requests,
        "questions": rows,
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if found:
        print("\n".join(found), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
