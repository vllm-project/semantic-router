"""The CANN soc_version an NPU device's kernels are compiled for.

The kernel gates key on the soc_version, not on the device name's family:
CANN resolves a name to a soc_version and loads that version's compiled
kernels, so two names of one family can be different binary targets
(``Ascend910B1`` is ``ascend910b``; ``Ascend910_9362`` is ``ascend910_93``).
``npu_fused.soc_name`` trims a name at ``_`` for labels and recorded
references and merges those two, so it cannot gate kernels.

Unrecorded names resolve to ``None``: the gates then keep the reference
kernels instead of guessing a family. A name is recorded only after its
kernels were measured (``docs/records/``), the same rule the gates' sets
follow.
"""

from __future__ import annotations

# Board series whose reported names all share one soc_version (any suffix).
SERIES: tuple[tuple[str, str], ...] = (("Ascend950DT", "ascend950dt"),)

# Single names whose soc_version differs from their family's. ``Ascend910_9362``
# is Ascend 910B3-class silicon CANN compiles as ``ascend910_93``; trimming it
# at ``_`` would claim ``Ascend910`` and with it every other 910 variant.
EXACT: dict[str, str] = {
    "Ascend910B1": "ascend910b",
    "Ascend910B2": "ascend910b",
    "Ascend910_9362": "ascend910_93",
}


def of(name: str | None) -> str | None:
    """The soc_version ``name``'s kernels are compiled for; None when unrecorded."""
    if not name:
        return None
    if name in EXACT:
        return EXACT[name]
    for prefix, soc in SERIES:
        if name.startswith(prefix):
            return soc
    return None
