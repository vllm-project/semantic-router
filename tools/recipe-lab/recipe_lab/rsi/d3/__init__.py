"""Strict-RSI proposer: a System One decision model judges the config item by item."""

from recipe_lab.rsi.d3.baselines import CountingBackend, RandomSpaceProposer
from recipe_lab.rsi.d3.client import (
    D3Client,
    D3Error,
    DecisionClient,
    LLMDecisionClient,
    NullClient,
    RandomClient,
    ScriptedClient,
    build_decision_client,
)
from recipe_lab.rsi.d3.policy import Policy, apply_policy, policy_from_doc
from recipe_lab.rsi.d3.proposer import D3ItemProposer
from recipe_lab.rsi.d3.trust import TrustBook

__all__ = [
    "CountingBackend",
    "RandomSpaceProposer",
    "D3Client",
    "D3Error",
    "DecisionClient",
    "LLMDecisionClient",
    "build_decision_client",
    "D3ItemProposer",
    "TrustBook",
    "Policy",
    "NullClient",
    "RandomClient",
    "ScriptedClient",
    "apply_policy",
    "policy_from_doc",
]
