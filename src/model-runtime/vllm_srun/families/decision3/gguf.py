from __future__ import annotations

from pathlib import Path

from ...errors import PackageError
from ...plugins.base import PackageRef, RegistryOptions
from ...registry import builtin
from ...registry.artifacts import named_files, read_json, sha256_json
from ...registry.resolve import download_base, fetch
from . import package as pkg
from . import prompt

REPO = "vllm-sr/d3-nano-GGUF"
REVISION = "56a4b83f62b792430b36cfb3a02d47fe328068de"
WEIGHT = "d3-nano-Q8_0.gguf"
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
    "readout.safetensors",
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


def fetch_weights(ref: PackageRef, options: RegistryOptions) -> PackageRef:
    if ref.repo_id and ref.revision != REVISION:
        raise PackageError(f"{REPO} needs revision {REVISION}")
    return fetch(
        ref,
        [weight_name(ref, options)],
        cache_dir=options.cache_dir,
        offline=options.offline,
    )


def verify(
    ref: PackageRef, options: RegistryOptions
) -> tuple[pkg.Decision3Package, str]:
    name = weight_name(ref, options)
    if named_files(ref.root, [name])[name] != DIGESTS[name]:
        raise PackageError(f"{name} differs from the pinned GGUF")
    source = builtin.lookup("vllm-sr/d3-nano")
    if source is None:
        raise PackageError("missing d3-nano source revision")
    root = (
        Path(options.base_path)
        if options.base_path
        else download_base(
            source.repo_id,
            source.revision,
            [pkg.MANIFEST_NAME, *SOURCE_FILES],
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
    files = pkg.verify_files(root, manifest, SOURCE_FILES)
    config = pkg.check_config(read_json(root / "config.json"))
    decision = pkg.check_decision_config(read_json(root / "decision_config.json"))
    text = config["text_config"]
    hidden = text["hidden_size"]
    if decision["attention_mode"] != pkg.NONCAUSAL or pkg.readout_shape(root) != [
        pkg.MAX_OPTIONS,
        hidden,
    ]:
        raise PackageError(
            "d3-nano GGUF needs a matching noncausal backbone and readout"
        )
    prompt.check_chat_template(root)
    tokenizer, _ = prompt.load_tokenizer(root)
    prompt.check_codes(tokenizer, decision["codes"], decision["token_ids"])
    files[name] = DIGESTS[name]
    parameters = manifest["parameters"]
    loaded = parameters["text"] + text["vocab_size"] * hidden + parameters["readout"]
    identity = sha256_json(files)
    return (
        pkg.Decision3Package(
            root=root,
            manifest={
                "model_name": Path(name).stem,
                "licence": manifest["licence"],
                "parameters": {"loaded": loaded},
                "files_sha256": files,
            },
            decision_config=decision,
            config=config,
            weights=(name,),
            text_prefix="",
            vision_prefix=None,
            processor_config=None,
            video_config=None,
            model_sha256=identity,
            max_input_tokens=pkg.input_limit(decision, config),
        ),
        identity,
    )
