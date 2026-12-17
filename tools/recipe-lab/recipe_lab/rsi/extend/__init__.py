"""Extension layer: new proposers written by an agent or a user, admitted by benchmark.

The contract is one function in one file::

    def propose(request: dict) -> list[dict]:
        # request = {"document": recipe document, "stats": {...}, "max_candidates": int}
        # return  [{"document": new document, "summary": "why"}, ...]

A plugin never evaluates, applies or gates anything. It only suggests documents.
The host measures them on replay, admits the plugin only if it helps on held-out
data, runs it in a sandbox, and every suggestion still goes through the same
statistical gate and redlines as any other candidate.
"""

from recipe_lab.rsi.extend.admission import AdmissionReport, admit, perturbed_scenarios
from recipe_lab.rsi.extend.proposer import PluginProposer
from recipe_lab.rsi.extend.sandbox import SandboxError, run_plugin
from recipe_lab.rsi.extend.store import PluginStore
from recipe_lab.rsi.extend.writer import PluginWriter

__all__ = [
    "AdmissionReport",
    "PluginProposer",
    "PluginStore",
    "PluginWriter",
    "SandboxError",
    "admit",
    "perturbed_scenarios",
    "run_plugin",
]
