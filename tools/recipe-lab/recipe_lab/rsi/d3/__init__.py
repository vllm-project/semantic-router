"""Strict-RSI proposer: a System One decision model judges the config item by item."""

from recipe_lab.rsi.d3.baselines import CountingBackend, RandomSpaceProposer
from recipe_lab.rsi.d3.client import (
    D3Client,
    D3Error,
    NullClient,
    RandomClient,
    ScriptedClient,
)
from recipe_lab.rsi.d3.policy import Policy, apply_policy, policy_from_doc
from recipe_lab.rsi.d3.proposer import D3ItemProposer
from recipe_lab.rsi.d3.trust import TrustBook

__all__ = [
    "CountingBackend",
    "RandomSpaceProposer",
    "D3Client",
    "D3Error",
    "D3ItemProposer",
    "TrustBook",
    "Policy",
    "NullClient",
    "RandomClient",
    "ScriptedClient",
    "apply_policy",
    "policy_from_doc",
]
