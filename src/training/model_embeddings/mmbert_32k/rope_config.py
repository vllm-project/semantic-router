"""Fail-closed ModernBERT YaRN configuration helpers.

The pinned Transformers 5.25.0 implementation constructs one shared rotary
module from per-layer-type ``config.rope_parameters``.  A reproducible YaRN run
must use the SDPA or eager attention path and validate that shared module,
including both ModernBERT attention types.
"""

from __future__ import annotations

from typing import Any

SUPPORTED_ATTENTION_IMPLEMENTATIONS = frozenset({"eager", "sdpa"})
MODERNBERT_LAYER_TYPES = ("full_attention", "sliding_attention")
YARN_FIELDS = (
    "rope_type",
    "factor",
    "original_max_position_embeddings",
    "beta_fast",
    "beta_slow",
)


def build_yarn_rope_scaling(
    *,
    original_max_position_embeddings: int,
    target_max_position_embeddings: int,
    beta_fast: float,
    beta_slow: float,
) -> dict[str, float | int | str]:
    """Build the official Transformers YaRN fields used by both layer types."""
    if original_max_position_embeddings <= 0:
        raise ValueError("original_max_position_embeddings must be positive")
    if target_max_position_embeddings <= original_max_position_embeddings:
        raise ValueError("YaRN target context must exceed the original context")
    if beta_slow <= 0 or beta_fast <= beta_slow:
        raise ValueError("YaRN requires beta_fast > beta_slow > 0")

    factor = target_max_position_embeddings / original_max_position_embeddings
    return {
        "rope_type": "yarn",
        "factor": float(factor),
        "original_max_position_embeddings": original_max_position_embeddings,
        "beta_fast": float(beta_fast),
        "beta_slow": float(beta_slow),
    }


def _layer_types(config: Any) -> tuple[str, ...]:
    declared = getattr(config, "layer_types", None)
    if declared:
        return tuple(dict.fromkeys(declared))
    return MODERNBERT_LAYER_TYPES


def _rope_parameters(config: Any) -> dict[str, Any]:
    parameters = getattr(config, "rope_parameters", None)
    if not isinstance(parameters, dict) or not parameters:
        raise RuntimeError("model config is missing ModernBERT rope_parameters")
    return parameters


def configure_modernbert_yarn(
    config: Any,
    *,
    original_max_position_embeddings: int,
    target_max_position_embeddings: int,
    beta_fast: float,
    beta_slow: float,
    attention_implementation: str,
) -> Any:
    """Mutate a loaded ModernBERT config before model construction."""
    if getattr(config, "model_type", None) != "modernbert":
        raise TypeError(
            "the mmBERT-32K recipe requires a ModernBERT config, got "
            f"{getattr(config, 'model_type', None)!r}"
        )
    if attention_implementation not in SUPPORTED_ATTENTION_IMPLEMENTATIONS:
        raise ValueError(
            "ModernBERT YaRN requires an attention implementation that consumes "
            "config.rope_parameters; choose one of "
            f"{sorted(SUPPORTED_ATTENTION_IMPLEMENTATIONS)}"
        )
    observed_native_length = getattr(config, "max_position_embeddings", None)
    if observed_native_length != original_max_position_embeddings:
        raise ValueError(
            "base config context does not match the declared original context: "
            f"{observed_native_length!r} != {original_max_position_embeddings}"
        )

    yarn = build_yarn_rope_scaling(
        original_max_position_embeddings=original_max_position_embeddings,
        target_max_position_embeddings=target_max_position_embeddings,
        beta_fast=beta_fast,
        beta_slow=beta_slow,
    )
    existing = getattr(config, "rope_parameters", None)
    nested: dict[str, dict[str, Any]] = {}
    for layer_type in MODERNBERT_LAYER_TYPES:
        current = {}
        if isinstance(existing, dict) and isinstance(existing.get(layer_type), dict):
            current = dict(existing[layer_type])
        current.update(yarn)
        nested[layer_type] = current
    config.max_position_embeddings = target_max_position_embeddings
    config.rope_parameters = nested
    standardize = getattr(config, "standardize_rope_params", None)
    if callable(standardize):
        standardize()
    return config


def assert_yarn_config(
    config: Any,
    *,
    original_max_position_embeddings: int,
    target_max_position_embeddings: int,
    beta_fast: float,
    beta_slow: float,
) -> None:
    """Require the complete YaRN state that must survive ``save_pretrained``."""
    expected = build_yarn_rope_scaling(
        original_max_position_embeddings=original_max_position_embeddings,
        target_max_position_embeddings=target_max_position_embeddings,
        beta_fast=beta_fast,
        beta_slow=beta_slow,
    )
    if (
        getattr(config, "max_position_embeddings", None)
        != target_max_position_embeddings
    ):
        raise RuntimeError("model config did not retain the target context length")
    parameters = _rope_parameters(config)
    missing = [
        layer_type
        for layer_type in _layer_types(config)
        if not isinstance(parameters.get(layer_type), dict)
    ]
    if missing:
        raise RuntimeError(
            "model config is missing YaRN parameters for attention types: "
            + ", ".join(missing)
        )
    for layer_type in _layer_types(config):
        observed = parameters[layer_type]
        mismatched = {
            field: observed.get(field)
            for field in YARN_FIELDS
            if observed.get(field) != expected[field]
        }
        if mismatched:
            raise RuntimeError(
                "model config did not retain the exact Transformers YaRN "
                f"configuration for {layer_type}: {mismatched}"
            )


def _shared_rotary(model: Any) -> Any:
    rotary = getattr(model, "rotary_emb", None)
    if rotary is not None:
        return rotary
    inner = getattr(model, "model", None)
    rotary = getattr(inner, "rotary_emb", None) if inner is not None else None
    if rotary is None:
        raise RuntimeError("no ModernBERT shared rotary module was instantiated")
    return rotary


def _expected_yarn_inv_freq(config: Any, layer_type: str, device: Any) -> Any:
    from transformers.modeling_rope_utils import (  # noqa: PLC0415
        ROPE_INIT_FUNCTIONS,
    )

    init_fn = ROPE_INIT_FUNCTIONS["yarn"]
    inv_freq, _attention_scaling = init_fn(config, device, layer_type=layer_type)
    return inv_freq


def verify_loaded_modernbert_yarn(
    model: Any,
    *,
    original_max_position_embeddings: int,
    target_max_position_embeddings: int,
    beta_fast: float,
    beta_slow: float,
    attention_implementation: str,
) -> int:
    """Verify the shared ModernBERT rotary module uses config-driven YaRN."""
    if attention_implementation not in SUPPORTED_ATTENTION_IMPLEMENTATIONS:
        raise RuntimeError(
            "unsupported attention implementation reached model validation"
        )

    assert_yarn_config(
        model.config,
        original_max_position_embeddings=original_max_position_embeddings,
        target_max_position_embeddings=target_max_position_embeddings,
        beta_fast=beta_fast,
        beta_slow=beta_slow,
    )
    observed_implementation = getattr(model.config, "_attn_implementation", None)
    if observed_implementation != attention_implementation:
        raise RuntimeError(
            "loaded model changed attention implementation: "
            f"{observed_implementation!r} != {attention_implementation!r}"
        )

    failures: list[str] = []
    try:
        rotary = _shared_rotary(model)
    except RuntimeError as error:
        raise RuntimeError(
            "ModernBERT YaRN validation failed: " + str(error)
        ) from error

    rotary_class = rotary.__class__.__name__
    if "Unpadded" in rotary_class:
        failures.append(f"rotary_emb={rotary_class} does not use config-driven YaRN")

    rope_types = getattr(rotary, "rope_type", None)
    if not isinstance(rope_types, dict):
        failures.append("shared rotary_emb does not expose per-layer-type rope_type")
        rope_types = {}

    rotary_config = getattr(rotary, "config", None)
    if rotary_config is None:
        failures.append("rotary_emb has no retained config")
    else:
        try:
            assert_yarn_config(
                rotary_config,
                original_max_position_embeddings=original_max_position_embeddings,
                target_max_position_embeddings=target_max_position_embeddings,
                beta_fast=beta_fast,
                beta_slow=beta_slow,
            )
        except RuntimeError as error:
            failures.append(f"rotary_emb: {error}")

    layer_types = _layer_types(model.config)
    for layer_type in layer_types:
        if rope_types.get(layer_type) != "yarn":
            failures.append(
                f"rotary_emb.rope_type[{layer_type!r}] does not use config-driven YaRN"
            )
            continue
        inv_freq = getattr(rotary, f"{layer_type}_inv_freq", None)
        if inv_freq is None:
            failures.append(
                f"rotary_emb did not instantiate official YaRN frequencies for {layer_type}"
            )
            continue
        if rotary_config is None:
            continue
        if not (
            getattr(rotary_config, "hidden_size", None)
            and getattr(rotary_config, "num_attention_heads", None)
        ):
            continue
        try:
            expected = _expected_yarn_inv_freq(
                rotary_config, layer_type, getattr(inv_freq, "device", None)
            )
        except ImportError:
            continue
        except Exception as error:
            failures.append(
                f"rotary_emb could not recompute YaRN frequencies for {layer_type}: {error}"
            )
            continue
        try:
            import torch  # noqa: PLC0415
        except ImportError:
            torch = None
        if torch is None or not isinstance(inv_freq, torch.Tensor):
            if getattr(inv_freq, "shape", None) != getattr(expected, "shape", None):
                failures.append(
                    f"rotary_emb YaRN frequencies for {layer_type} have the wrong shape"
                )
            continue
        if not torch.allclose(inv_freq.float(), expected.float()):
            failures.append(
                f"rotary_emb YaRN frequencies for {layer_type} do not match the configured scaling"
            )

    if failures:
        raise RuntimeError("ModernBERT YaRN validation failed: " + "; ".join(failures))
    return len(getattr(model.config, "layer_types", None) or layer_types)
