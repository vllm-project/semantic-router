"""Record vela3-fast-vision's decision preprocessing on fixed inputs, for the bit-level tests of the runtime's port.

    python3 -I tools/vela3v_decision_cases.py --package DIR \\
        --output vllm_srun/testing/data/vela3v_decision_cases.json

Run it with the package's requirements (Transformers 5.20.2) and a torchvision
of 0.27 or newer, on a CPU: an older torchvision makes Transformers fall back
from Lanczos to bicubic, and the tool refuses to record such a run. Like the
runtime, it never imports or runs the package's Python: it reads ``DIR`` as
data, sets Transformers' own Idefics3 processor up as the package does and
builds each sequence as ``uvb_core.decision_example`` does. No model runs.
The output holds, per ``vllm_srun.testing.vela3v.pattern_image`` case (alone or
several in order), the SHA-256 of every FP32 frame and the image prompt text;
per question, the input IDs, option spans and the tokenizer's IDs of every text
the sequence tokenizes; and the release's configs and weight layout digests.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

IMAGES = [
    {"name": "square_1024", "width": 1024, "height": 1024, "mode": "RGB", "salt": 1},
    {"name": "square_512", "width": 512, "height": 512, "mode": "RGB", "salt": 2},
    {"name": "small_300", "width": 300, "height": 300, "mode": "RGB", "salt": 3},
    {
        "name": "landscape_1280x720",
        "width": 1280,
        "height": 720,
        "mode": "RGB",
        "salt": 4,
    },
    {"name": "portrait_600x900", "width": 600, "height": 900, "mode": "RGB", "salt": 5},
    {"name": "odd_777x333", "width": 777, "height": 333, "mode": "RGB", "salt": 6},
    {"name": "half_1024x512", "width": 1024, "height": 512, "mode": "RGB", "salt": 7},
    {"name": "wide_1200x40", "width": 1200, "height": 40, "mode": "RGB", "salt": 8},
    {"name": "tall_30x1000", "width": 30, "height": 1000, "mode": "RGB", "salt": 9},
    {"name": "tiny_7x5", "width": 7, "height": 5, "mode": "RGB", "salt": 10},
    {
        "name": "large_2000x1500",
        "width": 2000,
        "height": 1500,
        "mode": "RGB",
        "salt": 11,
    },
    {"name": "rgba_640x480", "width": 640, "height": 480, "mode": "RGBA", "salt": 12},
    {"name": "palette_256x200", "width": 256, "height": 200, "mode": "P", "salt": 13},
]
MULTI = [
    ["square_1024", "landscape_1280x720"],
    ["portrait_600x900", "small_300", "rgba_640x480"],
    ["wide_1200x40", "wide_1200x40"],
]
DECISIONS: list[dict[str, Any]] = [
    {
        "images": [],
        "state": "Invoice #4417 from Acme Corp, due 2026-12-01. Total: $1,250.00",
        "question": {
            "type": "choice",
            "instructions": "Which document type does this show?",
            "criteria": {
                "invoice": "a bill asking for payment",
                "contract": "an agreement",
                "other": None,
            },
        },
    },
    {
        "images": ["square_1024"],
        "state": "",
        "question": {"type": "noul", "instructions": "Does the image contain a table?"},
    },
    {
        "images": ["landscape_1280x720", "portrait_600x900"],
        "state": "  Résumé — 東京 <image> <|sep|> <row_1_col_1> <global-img> ok?  ",
        "question": {
            "type": "choice",
            "instructions": "Pick one.",
            "criteria": ["first", "second"],
        },
    },
    {
        "images": ["small_300"],
        "state": {"user": "What is in this scan?", "answer": "A receipt for 3 items."},
        "question": {
            "type": "choice",
            "instructions": {"task": "classify", "labels": ["receipt", "letter"]},
            "criteria": {"receipt": "", "letter": "a written message"},
        },
    },
    {
        "images": ["rgba_640x480"],
        "state": "   ",
        "question": {"type": "noul", "instructions": "  Is it blank?  "},
    },
    {
        "images": ["square_512", "half_1024x512", "tiny_7x5"],
        "state": "Three pages.\nPage one has a header.\n\tPage two\u00a0has a footer.",
        "question": {
            "type": "choice",
            "instructions": "How many pages show a table?",
            "criteria": {"0": None, "1": "exactly one", "2": None, "3": "all three"},
        },
    },
]
SPECIALS = ("<|sep|>", "<image>", "?")


def reference_strings(
    state: Any, question: dict[str, Any]
) -> tuple[str, str, list[str], list[str]]:
    """``Vela3VEncoder.decision``'s state, instructions, answer names and option texts (vela3v_encoder.py)."""
    crit = question.get("criteria")
    if question["type"] == "noul":
        names, opts = ["no", "yes"], ["No / false", "Yes / true"]
    elif isinstance(crit, dict) and crit:
        names = [str(k) for k in crit]
        opts = [f"{k}: {v}" if v else str(k) for k, v in crit.items()]
    elif isinstance(crit, (list, tuple)) and crit:
        names = [str(k) for k in crit]
        opts = names
    else:
        raise ValueError("choice questions need criteria")
    st = (
        state
        if isinstance(state, str)
        else (
            ""
            if not state
            else json.dumps(state, ensure_ascii=False, separators=(",", ":"))
        )
    )
    ins = question.get("instructions") or ""
    ins = (
        ins
        if isinstance(ins, str)
        else json.dumps(ins, ensure_ascii=False, separators=(",", ":"))
    )
    return st, ins, names, opts


def layout_digest(path: Path) -> str:
    """SHA-256 of a weight file's tensor layout (``{name: {dtype, shape}}``) as canonical JSON."""
    from vllm_srun.registry.artifacts import safetensors_header, sha256_json

    header = {k: v for k, v in safetensors_header(path).items() if k != "__metadata__"}
    return sha256_json(
        {
            name: {"dtype": meta["dtype"], "shape": meta["shape"]}
            for name, meta in header.items()
        }
    )


# UltraVBertImageProcessor is Idefics3ImageProcessor plus a cap that lowers the
# longest edge until an image fits in max_image_tiles; ``processor`` refuses a
# package where that cap could act at the decision edge.
PACKAGE_PROCESSOR = "UltraVBertImageProcessor"
PACKAGE_TOKENIZER = "GPT2Tokenizer"
BASE_VOCAB = 49152
MAX_INPUT_TOKENS = 32768


def processor(package: Path, edge: int) -> Any:
    """The package's processor at ``edge``, set up as ``uvb_core.Proc.get`` does, from stock Transformers classes."""
    from transformers import GPT2Tokenizer
    from transformers.models.idefics3.image_processing_idefics3 import (
        Idefics3ImageProcessor,
    )
    from transformers.models.idefics3.processing_idefics3 import Idefics3Processor

    config = json.loads((package / "processor_config.json").read_text(encoding="utf-8"))
    released = config["image_processor"]
    settings = {
        key: value
        for key, value in released.items()
        if key not in ("image_processor_type", "auto_map", "max_image_tiles")
    }
    tile = settings["max_image_size"]["longest_edge"]
    if (
        released.get("image_processor_type") != PACKAGE_PROCESSOR
        or math.ceil(edge / tile) ** 2 > released["max_image_tiles"]
    ):
        raise SystemExit(
            f"the package's image processor may differ from Idefics3's at edge {edge}"
        )
    tokenizer_config = json.loads(
        (package / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    if (
        tokenizer_config.get("tokenizer_class") != PACKAGE_TOKENIZER
        or tokenizer_config.get("vocab_size") != BASE_VOCAB
    ):
        raise SystemExit(
            f"the package's tokenizer is not a {PACKAGE_TOKENIZER} of {BASE_VOCAB} base tokens"
        )
    image_processor = Idefics3ImageProcessor(**settings)
    image_processor.size = {"longest_edge": edge}
    if edge <= tile:
        image_processor.do_image_splitting = False
    return Idefics3Processor(
        image_processor=image_processor,
        tokenizer=GPT2Tokenizer.from_pretrained(str(package)),
        image_seq_len=config["image_seq_len"],
    )


def load_image(url: str) -> Any:
    """``uvb_core.load_image`` for a data URL: the bytes PIL opens, converted to RGB unless already RGB."""
    from PIL import Image

    image = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    return image if image.mode == "RGB" else image.convert("RGB")


def text_ids(tok: Any, text: str) -> list[int]:
    """``uvb_core.Text.ids``: the tokenizer's IDs without special tokens, an added token read as ``?``."""
    question_mark = tok.convert_tokens_to_ids("?")
    return [
        question_mark if token >= BASE_VOCAB else token
        for token in tok(text, add_special_tokens=False)["input_ids"]
    ]


def image_prefix(proc: Any, pictures: list[Any]) -> tuple[list[int], Any, Any]:
    """``uvb_core.image_prefix``: the processor's IDs, FP32 frames and pixel mask for the images in order."""
    inputs = proc(
        text="<image>" * len(pictures), images=[pictures], return_tensors="pt"
    )
    pixels = inputs["pixel_values"][0]
    flat = (pixels == 0).flatten(1).all(1)
    if flat.any():
        pixels[flat, 0, 0, 0] = 1e-3
    return inputs["input_ids"][0].tolist(), pixels, inputs["pixel_attention_mask"][0]


def decision_example(
    proc: Any,
    pictures: list[Any],
    state: str,
    instructions: str,
    options: list[str],
    max_state_tokens: int,
) -> dict[str, Any]:
    """``uvb_core.decision_example``: <image>* "Input: {state}" " Question: {instructions}" (<sep> " {option}")* <sep>, never cut."""
    tok = proc.tokenizer
    prefix = image_prefix(proc, pictures)[0] if pictures else [0]
    state_ids = (
        text_ids(tok, "Input: " + state.strip()) if state and state.strip() else []
    )
    if len(state_ids) > max_state_tokens:
        raise ValueError(f"state {len(state_ids)} > {max_state_tokens} tokens")
    sequence = prefix + state_ids + text_ids(tok, " Question: " + instructions.strip())
    spans = []
    for option in options:
        sequence.append(tok.sep_token_id)
        start = len(sequence)
        sequence += text_ids(tok, " " + str(option))
        spans.append((start, len(sequence)))
    sequence.append(tok.sep_token_id)
    if len(sequence) > MAX_INPUT_TOKENS:
        raise ValueError(f"sequence {len(sequence)} > {MAX_INPUT_TOKENS} tokens")
    return {"input_ids": sequence, "spans": spans}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--package", type=Path, required=True, help="the vela3-fast-vision snapshot"
    )
    parser.add_argument(
        "--revision", default="1e13154c1c2137654c79c4a08b912f0085bf9fe8"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    package = args.package.resolve()

    import numpy as np
    import PIL
    import tokenizers
    import torch
    import torchvision
    import transformers
    from vllm_srun.testing.vela3v import data_url, pattern_image

    warnings: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            warnings.append(record.getMessage())

    transformers.logging.set_verbosity_warning()
    transformers.logging.get_logger().addHandler(Capture())
    vela3v = json.loads((package / "vela3v_config.json").read_text(encoding="utf-8"))
    task = vela3v["tasks"]["decision"]
    proc = processor(package, task["edge"])
    tok = proc.tokenizer
    prompts: list[str] = []
    tokenizer_type = type(tok)
    original = tokenizer_type.__call__

    def recording(self: Any, text: Any = None, *rest: Any, **kwargs: Any) -> Any:
        prompts.extend(text if isinstance(text, list) else [text])
        return original(self, text, *rest, **kwargs)

    def prefix(images: list[Any]) -> dict[str, Any]:
        del prompts[:]
        tokenizer_type.__call__ = recording
        try:
            ids, pixels, mask = image_prefix(proc, images)
        finally:
            tokenizer_type.__call__ = original
        if not bool(mask.bool().all()):
            raise SystemExit("a frame is padded; the runtime reads only whole tiles")
        return {
            "prompt": prompts[0],
            "prefix_ids": ids,
            "tile_sha256": [
                hashlib.sha256(
                    frame.contiguous().numpy().astype("<f4").tobytes()
                ).hexdigest()
                for frame in pixels
            ],
        }

    loaded = {
        case["name"]: load_image(
            data_url(
                pattern_image(case["width"], case["height"], case["mode"], case["salt"])
            )
        )
        for case in IMAGES
    }
    images = []
    for case in IMAGES:
        shown = prefix([loaded[case["name"]]])
        shown.pop("prefix_ids")
        images.append({**case, **shown})
    multi = []
    for names in MULTI:
        shown = prefix([loaded[name] for name in names])
        shown.pop("prefix_ids")
        multi.append({"names": names, **shown})
    decisions = []
    for case in DECISIONS:
        st, ins, names, opts = reference_strings(case["state"], case["question"])
        pictures = [loaded[name] for name in case["images"]]
        example = decision_example(
            proc, pictures, st, ins, opts, task["max_state_tokens"]
        )
        shown = prefix(pictures) if pictures else {"prompt": "", "prefix_ids": [0]}
        if example["input_ids"][: len(shown["prefix_ids"])] != shown["prefix_ids"]:
            raise SystemExit(
                "the decision sequence does not start with its image prefix"
            )
        segments = (["Input: " + st.strip()] if st and st.strip() else []) + [
            " Question: " + ins.strip()
        ]
        segments += [" " + str(option) for option in opts]
        decisions.append(
            {
                **case,
                "names": names,
                "options": opts,
                "prompt": shown["prompt"],
                "prefix_length": len(shown["prefix_ids"]),
                "segments": {
                    s: tok(s, add_special_tokens=False)["input_ids"] for s in segments
                },
                "input_ids": example["input_ids"],
                "spans": [list(span) for span in example["spans"]],
            }
        )
    if any("Falling back to BICUBIC" in message for message in warnings):
        raise SystemExit(
            "Transformers fell back from Lanczos to bicubic; install torchvision 0.27 or newer"
        )

    def config(name: str) -> Any:
        return json.loads((package / name).read_text(encoding="utf-8"))

    record = {
        "about": (
            f"vllm-sr/vela3-fast-vision@{args.revision[:8]} decision preprocessing (its processor from "
            "Transformers' Idefics3 classes and uvb_core.decision_example's sequences, CPU) on "
            "vllm_srun.testing.vela3v.pattern_image PNGs, recorded by tools/vela3v_decision_cases.py."
        ),
        "reference": {
            "package": f"vllm-sr/vela3-fast-vision@{args.revision}",
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "pillow": PIL.__version__,
            "tokenizers": tokenizers.__version__,
            "numpy": np.__version__,
            "device": "cpu",
        },
        "package": {
            "config": config("config.json"),
            "vela3v_config": vela3v,
            "processor_config": config("processor_config.json"),
            "tokenizer_config": config("tokenizer_config.json"),
            "backbone_layout_sha256": layout_digest(package / task["backbone_file"]),
            "head_layout_sha256": layout_digest(package / task["file"]),
        },
        "special_ids": {name: tok.convert_tokens_to_ids(name) for name in SPECIALS},
        "images": images,
        "multi": multi,
        "decisions": decisions,
    }
    args.output.write_text(
        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote {len(images)} images, {len(multi)} image sets and {len(decisions)} questions to {args.output}"
    )


if __name__ == "__main__":
    main()
