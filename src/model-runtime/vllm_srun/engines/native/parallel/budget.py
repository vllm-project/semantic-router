"""Per-member device memory, independent of scheduler tokens and transport limits."""

from __future__ import annotations

from dataclasses import dataclass


def _check_bytes(*values: int) -> None:
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError("expected nonnegative integer byte counts")


def kv_bytes(
    *, layers: int, tokens: int, kv_heads: int, head_dim: int, element_bytes: int
) -> int:
    """Keys and values for one state, using the local head count including replicas."""
    dimensions = (layers, kv_heads, head_dim, element_bytes)
    if any(type(n) is not int or n <= 0 for n in dimensions):
        raise ValueError("invalid KV dimensions")
    if type(tokens) is not int or tokens < 0:
        raise ValueError("invalid KV token count")
    return 2 * layers * tokens * kv_heads * head_dim * element_bytes


@dataclass(frozen=True, slots=True, kw_only=True)
class StepMemory:
    """The old and pending states coexist until commit, even when replacing a state.

    Include all retained storage in live_bytes. Workspace covers activations,
    temporaries and communication scratch needed alongside the new states.
    """

    live_bytes: int = 0
    new_bytes: int = 0
    workspace_bytes: int = 0

    def __post_init__(self) -> None:
        _check_bytes(self.live_bytes, self.new_bytes, self.workspace_bytes)

    @property
    def peak_bytes(self) -> int:
        return self.live_bytes + self.new_bytes + self.workspace_bytes


@dataclass(frozen=True, slots=True, kw_only=True)
class RankBudget:
    """One local plan's distinct weight and buffer storage plus temporary bounds.

    reserve_bytes is unallocated headroom. Charge initialized device and group
    storage against the total limit once. The free reading already excludes it.
    """

    resident_bytes: int
    load_scratch_bytes: int
    reserve_bytes: int = 0

    def __post_init__(self) -> None:
        _check_bytes(self.resident_bytes, self.load_scratch_bytes, self.reserve_bytes)

    def peak_bytes(self, *steps: StepMemory, warmup_bytes: int = 0) -> int:
        """Additional capacity required after group initialization, before loading."""
        _check_bytes(warmup_bytes)
        scratch = max(
            self.load_scratch_bytes, warmup_bytes, *(step.peak_bytes for step in steps)
        )
        return self.resident_bytes + self.reserve_bytes + scratch

    def fits(
        self,
        *steps: StepMemory,
        free_bytes: int | None,
        limit_bytes: int | None,
        initialized_bytes: int = 0,
        warmup_bytes: int = 0,
    ) -> bool:
        """Check the startup envelope against this rank's post-group free snapshot."""
        peak = self.peak_bytes(*steps, warmup_bytes=warmup_bytes)
        return _fits(peak, initialized_bytes, free_bytes, limit_bytes)

    def growth_bytes(self, step: StepMemory) -> int:
        """Space needed in addition to weights and already-live state."""
        return self.reserve_bytes + step.new_bytes + step.workspace_bytes

    def fits_step(
        self,
        step: StepMemory,
        *,
        free_bytes: int | None,
        limit_bytes: int | None,
        initialized_bytes: int = 0,
    ) -> bool:
        """Recheck before each step with free sampled after weights and live states."""
        _check_bytes(initialized_bytes)
        held = initialized_bytes + self.resident_bytes + step.live_bytes
        extra = self.growth_bytes(step)
        return _fits(extra, held, free_bytes, limit_bytes)


def _fits(
    extra: int, held: int, free_bytes: int | None, limit_bytes: int | None
) -> bool:
    _check_bytes(held)
    if limit_bytes is not None:
        _check_bytes(limit_bytes)
    if free_bytes is None:
        return False
    _check_bytes(free_bytes)
    return extra <= free_bytes and (limit_bytes is None or held + extra <= limit_bytes)
