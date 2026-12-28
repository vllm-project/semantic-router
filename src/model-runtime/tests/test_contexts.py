"""The states an engine keeps between forwards: a byte limit, least recently used first."""

from __future__ import annotations

import torch
from vllm_srun.engines.native.contexts import Contexts, byte_limit
from vllm_srun.engines.native.models.branch import Context


def context(tokens: int) -> Context:
    held = torch.zeros(2, 3, tokens, 2, 4)
    return Context(held[0], held[1], tokens)


def test_the_oldest_unused_state_goes_first() -> None:
    size = context(10).nbytes
    assert size == 2 * 3 * 10 * 2 * 4 * 4
    contexts = Contexts(2 * size)
    a, b, c = context(10), context(10), context(10)
    contexts.put("a", a)
    contexts.put("b", b)
    assert contexts.get("a") is a
    contexts.put("c", c)
    assert contexts.get("b") is None
    assert contexts.get("a") is a and contexts.get("c") is c
    assert contexts.bytes == 2 * size and len(contexts) == 2


def test_a_state_past_the_limit_is_not_kept() -> None:
    contexts = Contexts(context(10).nbytes)
    contexts.put("small", context(5))
    contexts.put("large", context(11))
    assert contexts.get("large") is None and contexts.get("small") is not None
    contexts.put("small", context(3))
    assert contexts.bytes == context(3).nbytes
    contexts.clear()
    assert len(contexts) == 0 and contexts.bytes == 0


def test_the_cpu_keeps_a_gibibyte() -> None:
    assert byte_limit(torch.device("cpu")) == 1 << 30
