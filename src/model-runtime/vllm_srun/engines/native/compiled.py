"""Whole-encoder CPU Inductor execution with eager reference isolation.

The public CPU policy resolves to typed EngineOptions. The engine owns precision;
``autocast`` here only describes it in diagnostics. Compilation is lazy and starts
after golden verification. Original modules, methods and weights remain intact.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable
from itertools import count
from types import FunctionType, MethodType
from typing import Any, cast

import torch

from ...plugins.execution import is_reference

_ENTRY_IDS = count()
_REGION_LIMIT = 32


def unavailable_reason() -> str | None:
    """Check the compiler APIs we use, without imposing a torch version floor."""
    try:
        from torch._dynamo import config as dynamo_config
        from torch._dynamo import exc
        from torch._inductor import config
    except ImportError as error:
        return str(error)
    required = (
        (torch, "compile"),
        # Require Dynamo's fail-closed fullgraph limit behavior: propagate the
        # error rather than retrying with a fresh code cache.
        (exc, "FailOnRecompileLimitHit"),
        (dynamo_config, "patch"),
        (dynamo_config, "specialize_float"),
        (config, "patch"),
        (config, "freezing"),
        (config, "freezing_discard_parameters"),
        (config, "cpp_cache_precompile_headers"),
    )
    for module, name in required:
        if not hasattr(module, name):
            return f"missing {module.__name__}.{name}"
    return None


def _encode_entry(
    stack: Any,
    input_ids: torch.Tensor,
    layout: Any,
    exits: tuple[int, ...],
    normalize: bool,
) -> dict[int, torch.Tensor]:
    # Exit IDs are dictionary keys, not dynamic dimensions. Force them to be
    # constants during capture: older Dynamo (2.11) otherwise mis-traces tuple
    # membership in the layer loop and can return an empty output dictionary.
    exits = tuple(dict.fromkeys(exits))
    return cast(
        dict[int, torch.Tensor], stack.encode(input_ids, layout, exits, normalize)
    )


def _isolated_entry(stack: Any) -> Callable[..., Any]:
    # Give each entry a distinct code object to isolate Dynamo guards,
    # preserving source locations.
    code = _encode_entry.__code__.replace(co_name=f"_encode_entry_{next(_ENTRY_IDS)}")
    return MethodType(FunctionType(code, globals(), code.co_name), stack)


class CompiledEncoders:
    """Bounded per-stack LRU of dynamic chunk-region/semantic variants.

    Region dispatch separates Python loop topologies before capture, not after
    exhausting Dynamo's guard budget. Lengths within a region share an entry;
    Dynamo still guards all tensor, layout, module and precision assumptions.
    The bound covers semantic variants too, not just attention chunk counts.
    """

    def __init__(self, autocast: str | None = None) -> None:
        self.autocast = autocast
        self.started = False
        self.functions: dict[int, OrderedDict[tuple[Any, ...], Callable[..., Any]]] = {}
        self.stats: dict[str, dict[str, Any]] = {}

    def _compile(self, stack: Any) -> Callable[..., Any]:
        return torch.compile(
            _isolated_entry(stack),
            backend="inductor",
            fullgraph=True,
            dynamic=True,
            # Avoid GCC 12 crashes in AArch64 SVE headers with precompiled headers.
            options={"cpp_cache_precompile_headers": False},
        )

    def encode(
        self,
        stack: Any,
        branch: str | None,
        input_ids: torch.Tensor,
        layout: Any,
        exits: tuple[int, ...],
        normalize: bool,
    ) -> dict[int, torch.Tensor]:
        if not self.started or is_reference():
            return cast(
                dict[int, torch.Tensor],
                stack.encode(input_ids, layout, exits, normalize),
            )
        key = id(stack)
        label = branch if branch is not None else "backbone"
        record = self.stats.get(label)
        if record is None:
            record = self.stats[label] = {
                "calls": 0,
                "failures": 0,
                "entries": 0,
                "evictions": 0,
            }
        cache = self.functions.setdefault(key, OrderedDict())
        first = record["calls"] == 0
        started = time.perf_counter() if first else 0.0
        try:
            from torch._dynamo import config as dynamo_config
            from torch._inductor import config

            region = getattr(stack, "compile_region", None)
            signature = (
                tuple(min(size, 2) for size in input_ids.shape),
                exits,
                normalize,
                layout.compile_region() if layout is not None else None,
                region(layout) if region is not None else (),
            )
            compiled = cache.get(signature)

            with (
                torch.no_grad(),
                dynamo_config.patch(specialize_float=True),
                config.patch(freezing=True, freezing_discard_parameters=False),
            ):
                if compiled is None:
                    compiled = self._compile(stack)
                output: dict[int, torch.Tensor] = compiled(
                    input_ids, layout, exits, normalize
                )
            if output.keys() != set(exits):
                raise RuntimeError("compiled encoder returned incorrect layer exits")
            cache[signature] = compiled
            cache.move_to_end(signature)
            if len(cache) > _REGION_LIMIT:
                cache.popitem(last=False)
                record["evictions"] += 1
            record["entries"] = len(cache)
        except Exception:
            record["failures"] += 1
            raise  # Never silently count eager fallback as compiled execution.
        if first:
            record["first_call_seconds"] = time.perf_counter() - started
        record["calls"] += 1
        return output

    def receipt(self) -> dict[str, Any]:
        return {
            "backend": "inductor",
            "fullgraph": True,
            "dynamic": True,
            "freezing": True,
            "autocast": self.autocast,
            "started": self.started,
            "reference": "eager",
            "dispatch": "chunk_region",
            "region_limit": _REGION_LIMIT,
            "stacks": {name: dict(stats) for name, stats in tuple(self.stats.items())},
        }

    def close(self) -> None:
        self.functions.clear()
        for record in self.stats.values():
            record["entries"] = 0
