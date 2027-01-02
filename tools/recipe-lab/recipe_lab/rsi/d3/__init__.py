"""Strict-RSI proposer: a System One decision model judges the config item by item."""

from recipe_lab.rsi.d3.baselines import CountingBackend, RandomSpaceProposer
from recipe_lab.rsi.d3.client import (
    D3Client,
    D3Error,
    DecisionClient,
    LLMDecisionClient,
    LocalSystemOneClient,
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
    "D3Client",
    "D3Error",
    "D3ItemProposer",
    "DecisionClient",
    "LLMDecisionClient",
    "LocalSystemOneClient",
    "NullClient",
    "Policy",
    "RandomClient",
    "RandomSpaceProposer",
    "ScriptedClient",
    "TrustBook",
    "apply_policy",
    "build_decision_client",
    "policy_from_doc",
]
