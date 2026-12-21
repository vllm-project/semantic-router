"""The MoM built-in recipes this release removed, and what replaced them.

A config, bundle or recipe link that names one is refused with the replacement,
as the Router refuses such a config (pkg/catalog/retired.go).
"""

from __future__ import annotations

MIGRATION = "https://vllm-sr.ai/docs/installation/upgrade-rollback#built-in-recipes"
RETIRED_BUNDLE = "mom-v1"
RETIRED_MODELS = frozenset(
    f"vllm-sr/mom-v1-{tier}" for tier in ("blend", "lite", "flash", "ultra", "vault")
)


def retired_model_message(name: str) -> str:
    return (
        f"{name} was a MoM built-in model, removed with the old built-in recipes in"
        " this release; the built-in models are now the routing recipes,"
        " vllm-sr/<recipe> such as vllm-sr/software-engineering"
        f" (https://recipes.vllm-sr.ai; migration: {MIGRATION})"
    )


def retired_name_message(name: str) -> str | None:
    """The refusal for a removed bundle, recipe or model name, or None."""
    if name in RETIRED_MODELS:
        return retired_model_message(name)
    if f"vllm-sr/{name}" in RETIRED_MODELS:
        return retired_model_message(f"vllm-sr/{name}")
    if name == RETIRED_BUNDLE:
        return (
            f"{name} was the MoM built-in bundle, removed with the old built-in"
            " recipes in this release; the built-in bundles are now the routing"
            " recipes, such as software-engineering (vllm-sr recipe builtin list;"
            f" migration: {MIGRATION})"
        )
    return None
