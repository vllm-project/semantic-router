from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any

import torch

from ...errors import PackageError
from ...plugins.base import PackageRef, RegistryOptions
from ...registry import builtin
from ...registry.artifacts import named_files, read_json, sha256_json
from ...registry.resolve import download_base, fetch
from ...registry.tables.common import REGISTRY_DIR
from . import package as pkg
from . import prompt

REPO = "vllm-sr/d3-nano-GGUF"
REVISION = "56a4b83f62b792430b36cfb3a02d47fe328068de"
WEIGHT = "d3-nano-Q8_0.gguf"
PROJECTOR = "mmproj-d3-nano-F16.gguf"
PROJECTOR_SHA256 = "e216b720fa749f3c5d6208779bb6be18dbfef3f1887c9e7f3a6b98b7350fb58e"
DIGESTS = {
    "d3-nano-BF16.gguf": "24498d201c770ff1fd7b152611b54c8e59273b2a933bb410e72740ec296db528",
    "d3-nano-Q8_0.gguf": "fd4fac76e7b139d4afc4806f18df23a9fe585a03e02df77e671cd1840846d61b",
    "d3-nano-Q4_K_M.gguf": "165f110ef26848093d8744b8c45c373744bb4cfe295168e400309a2fc7e9d39f",
}
SOURCE_FILES = [
    "config.json",
    "decision_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
]


def detects(ref: PackageRef) -> bool:
    return ref.repo_id == REPO or (
        ref.repo_id is None and any((ref.root / name).is_file() for name in DIGESTS)
    )


def weight_name(ref: PackageRef, options: RegistryOptions) -> str:
    fmt = options.model_options.get("gguf_format")
    if fmt is not None:
        name = f"d3-nano-{fmt}.gguf"
        if name not in DIGESTS:
            raise PackageError("gguf_format must be BF16, Q8_0 or Q4_K_M")
        return name
    if ref.repo_id:
        return WEIGHT
    names = [name for name in DIGESTS if (ref.root / name).is_file()]
    if len(names) != 1:
        raise PackageError("set options.gguf_format or supply a single d3-nano GGUF")
    return names[0]


def weights(ref: PackageRef, options: RegistryOptions) -> list[str]:
    vision = options.model_options.get("gguf_vision", False)
    if not isinstance(vision, bool):
        raise PackageError("gguf_vision must be a boolean")
    names = [weight_name(ref, options)]
    if vision:
        names.append(PROJECTOR)
    return names


def fetch_weights(ref: PackageRef, options: RegistryOptions) -> PackageRef:
    if ref.repo_id and ref.revision != REVISION:
        raise PackageError(f"{REPO} needs revision {REVISION}")
    return fetch(
        ref,
        weights(ref, options),
        cache_dir=options.cache_dir,
        offline=options.offline,
    )


def verify(
    ref: PackageRef, options: RegistryOptions
) -> tuple[pkg.Decision3Package, str]:
    selected = weights(ref, options)
    name = selected[0]
    verified = named_files(ref.root, selected)
    vision = PROJECTOR in verified
    if vision and verified[PROJECTOR] != PROJECTOR_SHA256:
        raise PackageError(f"{PROJECTOR} differs from the pinned d3-nano projector")
    if verified[name] != DIGESTS[name]:
        raise PackageError(f"{name} differs from the pinned GGUF")
    source = builtin.lookup("vllm-sr/d3-nano")
    if source is None:
        raise PackageError("missing d3-nano source revision")
    embedded = options.model_options.get("gguf_readout", False)
    if not isinstance(embedded, bool):
        raise PackageError("gguf_readout must be a boolean")
    names = SOURCE_FILES if embedded else [*SOURCE_FILES, "readout.safetensors"]
    if vision:
        names = [*names, *pkg.IMAGE_FILES]
    root = (
        Path(options.base_path)
        if options.base_path
        else download_base(
            source.repo_id,
            source.revision,
            [pkg.MANIFEST_NAME, *names],
            cache_dir=options.cache_dir,
            offline=options.offline,
        )
    )
    if (
        named_files(root, [pkg.MANIFEST_NAME])[pkg.MANIFEST_NAME]
        != source.manifest_sha256
    ):
        raise PackageError("the GGUF needs the pinned d3-nano source manifest")
    manifest, _ = pkg.read_manifest(root)
    files = pkg.verify_files(root, manifest, names)
    config = pkg.check_config(read_json(root / "config.json"))
    decision = pkg.check_decision_config(read_json(root / "decision_config.json"))
    text = config["text_config"]
    hidden = text["hidden_size"]
    if decision["attention_mode"] != pkg.NONCAUSAL or (
        not embedded
        and pkg.readout_shape(root)
        != [
            pkg.MAX_OPTIONS,
            hidden,
        ]
    ):
        raise PackageError(
            "d3-nano GGUF needs a matching noncausal backbone and readout"
        )
    prompt.check_chat_template(root)
    tokenizer, _ = prompt.load_tokenizer(root)
    prompt.check_codes(tokenizer, decision["codes"], decision["token_ids"])
    files.update(verified)
    parameters = manifest["parameters"]
    loaded = parameters["text"] + text["vocab_size"] * hidden + parameters["readout"]
    processor = None
    if vision:
        processor = pkg.check_processor(read_json(root / pkg.IMAGE_FILES[0]))
        loaded += parameters["vision"]
    identity = sha256_json(files)
    return (
        pkg.Decision3Package(
            root=root,
            manifest={
                "model_name": Path(name).stem,
                "gguf_readout": embedded,
                "licence": manifest["licence"],
                "parameters": {
                    "loaded": loaded,
                    "vision": parameters["vision"] if vision else 0,
                },
                "files_sha256": files,
            },
            decision_config=decision,
            config=config,
            weights=tuple(selected),
            text_prefix="",
            vision_prefix="" if vision else None,
            processor_config=processor,
            video_config=None,
            model_sha256=identity,
            max_input_tokens=pkg.input_limit(decision, config),
        ),
        identity,
    )


def readout(path: Path, ids: list[int], vocab: int, hidden: int) -> torch.Tensor:
    if (
        len(ids) != pkg.MAX_OPTIONS
        or len(set(ids)) != pkg.MAX_OPTIONS
        or min(ids) < 0
        or max(ids) >= vocab
    ):
        raise PackageError("invalid GGUF answer token IDs")
    try:
        gguf = import_module("gguf")
    except ImportError as exc:
        raise PackageError("install the runtime's gguf extra for gguf_readout") from exc
    head = next(
        (
            tensor
            for tensor in gguf.GGUFReader(str(path)).tensors
            if tensor.name == "output.weight"
        ),
        None,
    )
    if (
        head is None
        or list(head.shape[:2]) != [hidden, vocab]
        or any(dim != 1 for dim in head.shape[2:])
    ):
        raise PackageError("GGUF output.weight does not match the backbone")
    rows = gguf.dequantize(head.data.reshape(vocab, -1)[ids], head.tensor_type)
    if rows.shape != (pkg.MAX_OPTIONS, hidden):
        raise PackageError("GGUF output.weight has incompatible answer rows")
    return torch.from_numpy(rows).float()


def golden(identity: str, weight: str, *, images: bool = False) -> dict[str, Any]:
    records = read_json(
        REGISTRY_DIR / "golden_answers_decision3_gguf.json", mapping=True
    )
    record = records.get(identity)
    if not record or record["revision"] != REVISION or record["file"] != weight:
        return {}
    return dict(record.get("images" if images else "answers", {}))
