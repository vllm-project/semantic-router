"""Unmerged PEFT LoRA over native Linear layers.

``result = base(x) + B(A(x)) * scaling`` in the adapter's dtype, cast back
to the base result's dtype, exactly as PEFT's LoRA Linear computes it in
evaluation mode (dropout is the identity). Merging into BF16 weights changes
answers, so the adapter always stays separate on the exact path; the
``merge_lora`` engine argument merges the adapter networks it names in FP32 on
a CPU (``merge_into_weights``).
"""

from __future__ import annotations

import math

import torch
from torch import nn

PEFT_PREFIX = "base_model.model."


def adapter_dtype_of(factor: nn.Module) -> torch.dtype:
    """A LoRA factor's dtype: its weight's, or a laid-out layer's first tensor (packed weights are buffers)."""
    weight = getattr(factor, "weight", None)
    if isinstance(weight, torch.Tensor):
        return weight.dtype
    tensor = next(iter((*factor.parameters(), *factor.buffers())), None)
    if tensor is None:
        raise TypeError(f"{type(factor).__name__} holds no tensor to take a dtype from")
    return tensor.dtype


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, scaling: float):
        super().__init__()
        self.base_layer = base
        self.lora_A = nn.Linear(base.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False)
        self.scaling = scaling

    @property
    def in_features(self) -> int:
        return self.base_layer.in_features

    @property
    def out_features(self) -> int:
        return self.base_layer.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result: torch.Tensor = self.base_layer(x)
        result_dtype = result.dtype
        adapter_dtype = adapter_dtype_of(self.lora_A)
        if x.dtype != adapter_dtype and x.is_floating_point():
            x = x.to(adapter_dtype)
        update: torch.Tensor = self.lora_B(self.lora_A(x))
        if self.scaling != 1:
            update = update * self.scaling
        result = result + update
        return result.to(result_dtype)


def fold_scaling(module: nn.Module) -> int:
    """Fold each power-of-two LoRA scaling into its B factor; returns the layers folded.

    Scaling by a power of two commutes with every rounding of the B product
    and of the multiply that follows it, so ``B'(A(x))`` with ``B' = B * s``
    equals ``B(A(x)) * s`` bit for bit and the multiply is dropped. A factor
    the scaling would overflow or push into subnormals keeps its multiply.
    """
    folded = 0
    for layer in module.modules():
        if not isinstance(layer, LoRALinear) or layer.scaling == 1:
            continue
        scaling = float(layer.scaling)
        if scaling <= 0 or not math.log2(scaling).is_integer():
            continue
        weight = layer.lora_B.weight
        with torch.no_grad():
            scaled = weight * scaling
            if not torch.equal(scaled / scaling, weight):
                continue
            weight.data = scaled
        layer.scaling = 1.0
        folded += 1
    return folded


def merge_into_weights(module: nn.Module) -> int:
    """Replace every LoRA layer with a Linear of its own weight ``W + s * B @ A``; returns the layers merged.

    The bias stays the base layer's object; the base weight is left as it was,
    for the networks that share it.
    """
    merged = 0
    for name, layer in list(module.named_modules()):
        if not isinstance(layer, LoRALinear):
            continue
        base, factors = layer.base_layer, (layer.lora_A, layer.lora_B)
        if not all(type(m) is nn.Linear for m in (base, *factors)):
            raise TypeError(f"{name}: only plain Linear LoRA layers merge")
        with torch.no_grad():
            weight = base.weight + layer.scaling * (
                layer.lora_B.weight @ layer.lora_A.weight
            ).to(base.weight.dtype)
        linear = nn.Linear(
            base.in_features,
            base.out_features,
            bias=False,
            device=weight.device,
            dtype=weight.dtype,
        )
        linear.weight = nn.Parameter(weight, requires_grad=False)
        linear.bias = base.bias
        parent, _, child = name.rpartition(".")
        setattr(module.get_submodule(parent), child, linear)
        merged += 1
    return merged


def attach(
    backbone: nn.Module, targets: list[str], rank: int, scaling: float
) -> list[str]:
    """Wrap each target Linear in place; returns the wrapped module names."""
    modules = dict(backbone.named_modules())
    wrapped = []
    for name in targets:
        module = modules.get(name)
        if not isinstance(module, nn.Linear):
            raise ValueError(
                f"LoRA target {name!r} is not a Linear layer of the backbone"
            )
        parent_name, _, child = name.rpartition(".")
        parent = modules[parent_name] if parent_name else backbone
        setattr(parent, child, LoRALinear(module, rank, scaling))
        wrapped.append(name)
    return wrapped


def adapter_key(name: str) -> tuple[str, str]:
    """``base_model.model.<module>.lora_A.weight`` -> (module, ``lora_A``)."""
    if not name.startswith(PEFT_PREFIX) or not name.endswith(".weight"):
        raise ValueError(f"unexpected adapter tensor {name!r}")
    stem = name[len(PEFT_PREFIX) : -len(".weight")]
    module, _, factor = stem.rpartition(".")
    if factor not in ("lora_A", "lora_B"):
        raise ValueError(f"unexpected adapter tensor {name!r}")
    return module, factor
