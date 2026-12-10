"""Run the RSI loop on a live router from one short intent file.

``build_orchestrator`` is the only entry point most callers need: it reads the
intent, picks adapters by kind from small registries, and returns a ready
orchestrator whose proposers include the d3 + BO + evolution hybrid.
"""

from recipe_lab.rsi.live.factory import LiveSettings, build_orchestrator

__all__ = ["LiveSettings", "build_orchestrator"]
