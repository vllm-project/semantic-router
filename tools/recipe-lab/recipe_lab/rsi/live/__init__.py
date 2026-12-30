"""Run the RSI loop on a live router from one short intent file.

``build_orchestrator`` is the only entry point most callers need: it reads the
intent, picks adapters by kind from small registries, and returns a ready
orchestrator whose proposers include the d3 + BO + evolution hybrid.
"""

from __future__ import annotations

from typing import Any

__all__ = ["LiveSettings", "build_orchestrator"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from recipe_lab.rsi.live import factory

        return getattr(factory, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
