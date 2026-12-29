"""Describe the verified MOBIUS-1 text weights without initializing an accelerator.

The release identity includes the vision tower and media extensions. Only the
text tensors enter the execution inventory. The output worker binds its heads
from the same planned storage as the backbone, without reopening their files.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch

from ...errors import PackageError
from ...plugins.base import PackageRef, VerifiedPackage
from ...registry import builtin
from ...registry.artifacts import (
    named_files,
    read_json,
    safetensors_elements,
    sha256_json,
)
from . import extensions as ext
from .bases import BASES
from .family import (
    CODE_COUNT,
    PREFIX,
    Extension,
    MobiusFamily,
    MobiusPackage,
    _temperatures,
)
from .runner import Temperature

_TEXT = ("extract", "span", "verify", "relation")


@dataclass(frozen=True)
class Adapter:
    name: str
    file: str
    rank: int
    alpha: float
    targets: tuple[str, ...]

    def keys(self, projection: str) -> tuple[str, str]:
        stem = f"{ext.ADAPTER_PREFIX}{projection}"
        return f"{stem}.lora_a", f"{stem}.lora_b"


@dataclass(frozen=True)
class Head:
    name: str
    file: str
    key: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class Readouts:
    readout: torch.Tensor
    extensions: dict[str, Extension]


@dataclass(frozen=True)
class TextPackage:
    """Picklable CPU metadata. The tokenizer stays in the service process."""

    config: dict[str, Any]
    repo_id: str | None
    revision: str | None
    model_sha256: str
    files: dict[str, tuple[Path, str]]
    backbone: dict[str, str]
    parameters: int
    adapters: tuple[Adapter, ...]
    heads: tuple[Head, ...]
    extensions: tuple[ext.Package, ...]
    multiplier: float
    softcap: float | None
    temperatures: dict[str, Temperature]
    fingerprint: str | None
    digest: str
    prefix = PREFIX

    def _identity(self) -> str:
        # A placement-independent identity covers logical destinations too.
        # Swapping two same-shaped extension heads must change this digest.
        return sha256_json(
            {
                "model": self.model_sha256,
                "repo": self.repo_id,
                "revision": self.revision,
                "config": self.config,
                "files": {name: sha for name, (_, sha) in self.files.items()},
                "backbone": self.backbone,
                "parameters": self.parameters,
                "adapters": [asdict(a) for a in self.adapters],
                "heads": [asdict(h) for h in self.heads],
                "extensions": [(p.name, p.kind, p.spec) for p in self.extensions],
                "transform": (self.multiplier, self.softcap, self.temperatures),
                "fingerprint": self.fingerprint,
            }
        )

    def validate(self) -> None:
        """Check serialized bindings before inspecting or allocating a rank."""
        if self._identity() != self.digest:
            raise PackageError("MOBIUS text weight bindings changed after verification")

    def bind_heads(
        self, targets: Mapping[str, torch.Tensor], device: torch.device
    ) -> Readouts:
        """Only the output rank receives this exact subset of FP32 targets."""
        self.validate()
        if set(targets) != {h.name for h in self.heads}:
            raise PackageError("wrong MOBIUS readout target set")
        for head in self.heads:
            value = targets[head.name]
            if (
                value.dtype != torch.float32
                or value.device != device
                or tuple(value.shape) != head.shape
            ):
                raise PackageError(f"incompatible readout target: {head.name}")
        readout = targets["heads.readout"]
        if self.fingerprint is not None:
            data = readout.detach().cpu().contiguous().numpy().tobytes()
            if hashlib.sha256(data).hexdigest() != self.fingerprint:
                raise PackageError("readout differs from FINGERPRINT.json")
        loaded = {}
        layers = int(self.config["num_hidden_layers"])
        for package in self.extensions:
            tensors = {key: targets[f"heads.{package.kind}.{key}"] for key in ext.HEADS}
            heads = ext.Heads(
                tensors,
                self.multiplier,
                self.softcap,
                package.spec.get("temperature"),
                device,
            )
            loaded[package.kind] = Extension(
                package, heads, layers - package.fork if package.fork else None
            )
        return Readouts(readout, loaded)


def _adapter(package: ext.Package, targets: tuple[str, ...]) -> Adapter:
    options = package.spec.get("adapter_spec")
    name = package.adapter
    if not name or not isinstance(options, dict):
        raise PackageError(f"missing text adapter for {package.name}")
    rank = options["rank"]
    alpha = float(options["alpha"])
    if type(rank) is not int or rank <= 0 or not math.isfinite(alpha):
        raise PackageError(f"invalid text adapter for {package.name}")
    declared = package.spec.get("targets")
    if not isinstance(declared, list) or set(declared) != {
        path.rsplit(".", 1)[-1] for path in targets
    }:
        raise PackageError(f"incomplete projection targets for {package.name}")
    return Adapter(
        name, f"extensions/{package.name}/adapter.safetensors", rank, alpha, targets
    )


def _heads(hidden: int, extensions: tuple[ext.Package, ...]) -> tuple[Head, ...]:
    code = (CODE_COUNT, hidden)
    result = [Head("heads.readout", "readout.safetensors", "readout", code)]
    for package in extensions:
        rank = package.spec.get("pointer_rank")
        if type(rank) is not int or rank <= 0:
            raise PackageError(f"invalid pointer rank for {package.name}")
        file = f"extensions/{package.name}/heads.safetensors"
        shapes = {
            "readout.weight": code,
            "pointer.U": (hidden, rank),
            "pointer.V": (hidden, rank),
            "pointer.s": (1,),
            "pointer.b": (1,),
        }
        for key, shape in shapes.items():
            result.append(Head(f"heads.{package.kind}.{key}", file, key, shape))
    return tuple(result)


def _backbone(details: MobiusPackage) -> dict[str, str]:
    index = read_json(details.root / "model.safetensors.index.json", mapping=True)
    mapping = index.get("weight_map")
    if (
        not isinstance(mapping, dict)
        or any(not key.startswith(PREFIX) for key in mapping)
        or set(mapping.values()) != {p.name for p in details.weights}
    ):
        raise PackageError("inconsistent MOBIUS text weight index")
    return dict(mapping)


def validate_metadata(details: MobiusPackage) -> None:
    """Check files reopened by the host against the original release inventory."""
    metadata = {
        k: v for k, v in details.files.items() if not k.endswith(".safetensors")
    }
    if named_files(details.root, metadata) != metadata:
        raise PackageError("MOBIUS metadata changed after verification")


def describe(package: VerifiedPackage) -> TextPackage:
    """Select the dense Muse text path independently of installed image support."""
    details: MobiusPackage = package.details["package"]
    decision = details.decision
    if (
        decision["base_family"] != "muse_glimmer"
        or details.config.get("quantization_config") is not None
    ):
        raise PackageError("expected unquantized MOBIUS-1")
    text = dict(details.config["text_config"], attention_mode=decision["mode"])
    encoder = BASES["muse_glimmer"].encoder(details.root, decision["codes"])
    if encoder.code_ids() != list(decision["code_token_ids"]):
        raise PackageError("MOBIUS code token IDs differ from the tokenizer")
    by_kind = {p.kind: p for p in details.extensions.values()}
    if any(kind not in by_kind for kind in _TEXT):
        raise PackageError("missing MOBIUS-1 text extension")
    extensions = tuple(by_kind[kind] for kind in _TEXT)
    backbone = _backbone(details)
    targets = tuple(
        sorted(
            key.removeprefix(PREFIX).removesuffix(".weight")
            for key in backbone
            if key.endswith("_proj.weight")
        )
    )
    adapters = tuple(_adapter(p, targets) for p in extensions)
    hidden = int(text["hidden_size"])
    heads = _heads(hidden, extensions)
    names = (
        set(backbone.values()) | {a.file for a in adapters} | {h.file for h in heads}
    )
    files = {name: (details.root / name, details.files[name]) for name in sorted(names)}
    # The registry counts the vision tower, backbone and core readout once
    # each. Replicated tensors, adapters and extension heads do not enter it.
    parameters = sum(safetensors_elements(path) for path in details.weights)
    parameters += CODE_COUNT * hidden
    expected = package.loaded_parameters
    if expected is not None:
        if details.vision is not None:
            expected -= safetensors_elements(details.vision)
        if parameters != expected:
            raise PackageError("MOBIUS text parameter count differs from the release")
    fingerprint = None
    if "FINGERPRINT.json" in details.files:
        record = read_json(details.root / "FINGERPRINT.json", mapping=True)
        fingerprint = record.get("readout")
    # The encoder, index and optional fingerprint were reopened above. Make
    # sure they still belong to the verified release. The tensor inventory
    # checks the large files separately when reading their headers.
    validate_metadata(details)
    transform = decision["logit_transform"]
    selected = TextPackage(
        config=text,
        repo_id=package.ref.repo_id,
        revision=package.ref.revision,
        model_sha256=package.model_sha256,
        files=files,
        backbone=backbone,
        parameters=parameters,
        adapters=adapters,
        heads=heads,
        extensions=extensions,
        multiplier=float(transform["multiplier"]),
        softcap=transform.get("softcap"),
        temperatures=_temperatures(decision.get("temperature")),
        fingerprint=fingerprint,
        digest="",
    )
    return replace(selected, digest=selected._identity())


def read(root: Path) -> TextPackage:
    """Require the pinned release, including files excluded from execution."""
    known = builtin.lookup("vllm-sr/mobius-1")
    if known is None:
        raise PackageError("missing MOBIUS-1 registry entry")
    ref = PackageRef(root, known.repo_id, known.revision)
    return describe(MobiusFamily().verify(ref))
