"""The vela3-fast-vision package read for its decision task: what is verified, refused and pinned."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from importlib import resources
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from vllm_srun.errors import PackageError
from vllm_srun.families.vela3 import vision_package
from vllm_srun.families.vela3.family import Vela3Family
from vllm_srun.families.vela3.vision_images import ImageSettings
from vllm_srun.families.vela3.vision_package import (
    DecisionTask,
    backbone_layout,
    check_config,
    decision_task,
    head_layout,
    image_settings,
    verify,
)
from vllm_srun.plugins.base import PackageRef
from vllm_srun.registry.artifacts import sha256_file, sha256_json
from vllm_srun.testing.vela3v import write_sums, write_vision_package

CASES = json.loads(
    resources.files("vllm_srun.testing")
    .joinpath("data/vela3v_decision_cases.json")
    .read_text(encoding="utf-8")
)
RELEASE = CASES["package"]


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> Path:
    return write_vision_package(tmp_path_factory.mktemp("vela3v") / "vision")


@pytest.fixture
def package(built, tmp_path) -> Path:
    copy = tmp_path / "vision"
    shutil.copytree(built, copy)
    return copy


def _edit_json(root: Path, name: str, change: Callable[[dict], None]) -> None:
    path = root / name
    value = json.loads(path.read_text(encoding="utf-8"))
    change(value)
    path.write_text(json.dumps(value), encoding="utf-8")
    write_sums(root)


def _edit_tensors(root: Path, name: str, change: Callable[[dict], None]) -> None:
    tensors = load_file(str(root / name))
    change(tensors)
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(root / name))
    write_sums(root)


def test_the_decision_files_are_verified(package) -> None:
    verified = verify(package, None)
    assert verified.task == DecisionTask(
        file="decision_adapter.safetensors",
        backbone_file="backbone_h2.safetensors",
        edge=1024,
        max_images=3,
        max_state_tokens=64,
    )
    assert sorted(verified.files) == [
        "backbone_h2.safetensors",
        "config.json",
        "decision_adapter.safetensors",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vela3v_config.json",
    ]
    assert verified.model_sha256 == sha256_json(
        {
            name: sha256_file(package / name)
            for name in ("backbone_h2.safetensors", "decision_adapter.safetensors")
        }
    )
    tensors = {
        **load_file(str(package / "backbone_h2.safetensors")),
        **load_file(str(package / "decision_adapter.safetensors")),
    }
    assert verified.parameters == sum(t.numel() for t in tensors.values())
    assert verified.max_input_tokens == 2048
    (package / "processor_config.json").unlink()
    with pytest.raises(PackageError, match="package file is missing"):
        verify(package, None)


def test_the_family_refuses_pytorch_older_than_2_12_before_hashing(
    package, monkeypatch
) -> None:
    def hashed(*args):
        raise AssertionError("a file was hashed")

    monkeypatch.setattr(vision_package, "named_files", hashed)
    monkeypatch.setattr(torch, "__version__", "2.10.0+cu126")
    with pytest.raises(
        PackageError, match=r"PyTorch 2\.12 or newer \(this is 2\.10\.0\+cu126\)"
    ):
        Vela3Family().verify(PackageRef(package))


def test_the_package_code_and_other_tasks_are_never_read(package) -> None:
    """The span task names a file the fixture lacks and the package's Python raises on import."""
    assert not (package / "span_adapter.safetensors").exists()
    verified = verify(package, None)
    assert not any(name.endswith(".py") for name in verified.files)


def _set(name: str, path: tuple, value) -> Callable[[Path], None]:
    def change(root: Path) -> None:
        def apply(document: dict) -> None:
            target = document
            for key in path[:-1]:
                target = target[key]
            if value is _DELETE:
                del target[path[-1]]
            else:
                target[path[-1]] = value

        _edit_json(root, name, apply)

    return change


_DELETE = object()
DECISION = ("tasks", "decision")


def _extra_head_tensor(root: Path) -> None:
    _edit_tensors(
        root,
        "decision_adapter.safetensors",
        lambda t: t.update(
            {"enc.text_model.layers.0.self_attn.q_proj.lora_A": torch.zeros(4, 32)}
        ),
    )


def _wrong_head_shape(root: Path) -> None:
    _edit_tensors(
        root,
        "decision_adapter.safetensors",
        lambda t: t.update({"head.net.3.weight": torch.zeros(2, 32)}),
    )


def _half_precision_head(root: Path) -> None:
    _edit_tensors(
        root,
        "decision_adapter.safetensors",
        lambda t: t.update({"head.net.3.bias": t["head.net.3.bias"].half()}),
    )


def _missing_backbone_tensor(root: Path) -> None:
    _edit_tensors(
        root, "backbone_h2.safetensors", lambda t: t.pop("connector.norm.weight")
    )


def _stale_sums(root: Path) -> None:
    path = root / "processor_config.json"
    path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")


def _missing_processor(root: Path) -> None:
    (root / "processor_config.json").unlink()


REFUSALS = {
    "lora rank": (
        _set("vela3v_config.json", (*DECISION, "lora_rank"), 4),
        "rank-0 head",
    ),
    "unsafe head path": (
        _set("vela3v_config.json", (*DECISION, "file"), "../head.safetensors"),
        "must name a file",
    ),
    "no edge": (
        _set("vela3v_config.json", (*DECISION, "edge"), _DELETE),
        "edge must be an integer",
    ),
    "image limit": (
        _set("vela3v_config.json", (*DECISION, "max_images"), 0),
        "max_images must be an integer",
    ),
    "edge within a tile": (
        _set("vela3v_config.json", (*DECISION, "edge"), 512),
        "larger than one tile",
    ),
    "edge over Idefics3's bound": (
        _set("vela3v_config.json", (*DECISION, "edge"), 4608),
        "at most 4096",
    ),
    "tile limit": (
        _set("processor_config.json", ("image_processor", "max_image_tiles"), 3),
        "must allow the decision edge's 2 x 2 tiles",
    ),
    "head with LoRA": (_extra_head_tensor, "does not hold the expected tensors"),
    "head shape": (_wrong_head_shape, r"head.net.3.weight must be F32 \[1, 32\]"),
    "head dtype": (_half_precision_head, "head.net.3.bias must be F32"),
    "backbone tensor": (_missing_backbone_tensor, "does not hold the expected tensors"),
    "stale SHA256SUMS": (_stale_sums, "differ from SHA256SUMS"),
    "no processor": (
        _missing_processor,
        "package file is missing: processor_config.json",
    ),
    "no splitting": (
        _set("processor_config.json", ("image_processor", "do_image_splitting"), False),
        "unsupported image processor settings",
    ),
    "bicubic": (
        _set("processor_config.json", ("image_processor", "resample"), 3),
        "Lanczos",
    ),
    "processor class": (
        _set("processor_config.json", ("processor_class",), "SiglipProcessor"),
        "must be Idefics3Processor",
    ),
    "image tokens": (
        _set("processor_config.json", ("image_seq_len",), 81),
        "image_seq_len does not match",
    ),
    "tile size": (
        _set(
            "processor_config.json",
            ("image_processor", "max_image_size", "longest_edge"),
            384,
        ),
        "the tile must be",
    ),
    "mean": (
        _set("processor_config.json", ("image_processor", "image_mean"), [0.5, 0.5]),
        "image_mean must hold",
    ),
    "image token": (
        _set("config.json", ("image_token_id",), 5),
        "is not config.json's image_token_id",
    ),
    "four channels": (
        _set("config.json", ("vision_config", "num_channels"), 4),
        "RGB",
    ),
    "backbone type": (
        _set("config.json", ("model_type",), "modernvbert"),
        "UltraVBERT backbone",
    ),
    "layer type": (
        _set("config.json", ("text_config", "layer_types", 1), "chunked_attention"),
        "full_attention or sliding_attention",
    ),
    "layer count": (
        _set("config.json", ("text_config", "layer_types"), ["full_attention"]),
        "must give every layer",
    ),
    "window": (
        _set("config.json", ("text_config", "sliding_window"), 4.5),
        "sliding_window must be an integer",
    ),
    "no rotary bases": (
        _set("config.json", ("text_config", "rope_parameters"), _DELETE),
        "rope_parameters must be an object",
    ),
    "rotary base for a layer type": (
        _set(
            "config.json",
            ("text_config", "rope_parameters", "sliding_attention"),
            _DELETE,
        ),
        "rope_parameters.sliding_attention must be an object",
    ),
    "scaled rotary": (
        _set(
            "config.json",
            ("text_config", "rope_parameters", "full_attention", "rope_type"),
            "yarn",
        ),
        "must be default rotary embeddings",
    ),
    "rotary base": (
        _set(
            "config.json",
            ("text_config", "rope_parameters", "full_attention", "rope_theta"),
            0,
        ),
        "rope_theta must be a positive number",
    ),
    "activation": (
        _set("config.json", ("text_config", "hidden_act"), "gelu"),
        "must use SiLU",
    ),
    "grouped keys": (
        _set("config.json", ("text_config", "num_key_value_heads"), 1),
        "as many key and value heads",
    ),
    "no pooling head": (
        _set("config.json", ("vision_config", "vision_use_head"), False),
        "attention pooling head",
    ),
    "text biases": (
        _set("config.json", ("text_config", "attention_bias"), True),
        "no biases",
    ),
    "shuffle": (
        _set("config.json", ("pixel_shuffle_factor",), 3),
        "pixel shuffle must divide",
    ),
    "separator": (
        _set("tokenizer_config.json", ("sep_token",), "<|nosuch|>"),
        "no separator token",
    ),
    "base vocabulary": (
        _set("tokenizer_config.json", ("vocab_size",), 49152),
        "base vocabulary",
    ),
    "beginning of text": (
        _set("tokenizer_config.json", ("bos_token",), "<|sep|>"),
        "beginning-of-text",
    ),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_a_package_outside_the_decision_contract_is_refused(package, case) -> None:
    change, message = REFUSALS[case]
    change(package)
    with pytest.raises(PackageError, match=message):
        verify(package, None)


def test_an_unpinned_package_lists_every_decision_file_in_its_sums(package) -> None:
    sums = package / "SHA256SUMS"
    listed = sums.read_text(encoding="utf-8").splitlines()
    sums.write_text(
        "".join(f"{line}\n" for line in listed if "processor_config.json" not in line),
        encoding="utf-8",
    )
    with pytest.raises(
        PackageError, match=r"does not list \['processor_config.json'\]"
    ):
        verify(package, None)
    sums.unlink()
    with pytest.raises(PackageError, match="has no SHA256SUMS"):
        verify(package, None)


def test_a_pinned_package_needs_no_sums(package) -> None:
    """A Hub snapshot of a pinned revision holds only the pinned files."""
    pins = verify(package, None).files
    (package / "SHA256SUMS").unlink()
    assert verify(package, pins).files == pins


def test_a_file_that_differs_from_the_pin_is_refused(package) -> None:
    pins = verify(package, None).files
    with pytest.raises(PackageError, match="differ from the pinned revision"):
        verify(package, {**pins, "processor_config.json": "0" * 64})
    with pytest.raises(PackageError, match="differ from the pinned revision"):
        verify(package, {**pins, "model.safetensors": "0" * 64})


def test_the_released_configs_describe_the_decision_contract() -> None:
    """The release's own configs, recorded with the reference cases, pass every check and give its settings."""
    config = RELEASE["config"]
    check_config(config)
    task = decision_task(RELEASE["vela3v_config"])
    assert task == DecisionTask(
        file="decision_adapter.safetensors",
        backbone_file="backbone_h2.safetensors",
        edge=1024,
        max_images=3,
        max_state_tokens=32768,
    )
    assert image_settings(RELEASE["processor_config"], task, config) == ImageSettings(
        edge=1024,
        tile=512,
        image_seq_len=64,
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
        rescale_factor=0.00392156862745098,
    )
    assert config["image_token_id"] == CASES["special_ids"]["<image>"]
    assert RELEASE["tokenizer_config"]["sep_token"] == "<|sep|>"


def test_the_released_weight_layouts_are_the_ones_config_json_implies() -> None:
    """The release's backbone_h2 and decision head headers, by digest, against the layouts derived from config.json."""

    def digest(layout: dict[str, list[int]]) -> str:
        return sha256_json(
            {name: {"dtype": "F32", "shape": shape} for name, shape in layout.items()}
        )

    config = RELEASE["config"]
    assert digest(backbone_layout(config)) == RELEASE["backbone_layout_sha256"]
    assert (
        digest(head_layout(config["text_config"]["hidden_size"]))
        == RELEASE["head_layout_sha256"]
    )
    assert len(backbone_layout(config)) == 428
    total = sum(torch.Size(shape).numel() for shape in backbone_layout(config).values())
    assert total == 254_088_960
    assert sum(torch.Size(s).numel() for s in head_layout(768).values()) == 592_897
